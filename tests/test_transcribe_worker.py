"""Unit tests for Audio-First Whisper + WavLM transcription, custom SRT AutoSub translation, and JobStore support."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))

from autosub_client import AutosubClient
from job_store import JobStore
from llm_cast_tagger import tag_cues_with_llm
from srt_utils import parse_subtitles
from transcribe_worker import (
    clean_whisper_hallucination,
    ensure_cuda12_shims,
    find_uncovered_vad_stretches,
    group_speech_spans_to_clips,
    load_whisper_audio_16k,
    parse_whisper_timestamp_tokens,
    snap_cues_to_vad_and_edges,
    split_whisper_segments_to_cues,
    write_srt,
)
from vps_run_colab import _build_metadata_hints


class TestAudioFirstTranscribe(unittest.TestCase):
    def test_split_whisper_segments_breaks_on_pauses_and_sentences(self) -> None:
        segments = [
            {
                "start": 1.0,
                "end": 4.2,
                "text": "Wait! Let me explain.",
                "words": [
                    {"start": 1.0, "end": 1.35, "word": "Wait!"},
                    {"start": 1.9, "end": 2.2, "word": " Let"},
                    {"start": 2.2, "end": 2.4, "word": " me"},
                    {"start": 2.4, "end": 2.9, "word": " explain."},
                ],
            }
        ]
        cues = split_whisper_segments_to_cues(segments)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].text, "Wait!")
        self.assertEqual((cues[0].start_ms, cues[0].end_ms), (1000, 1350))
        self.assertEqual(cues[1].text, "Let me explain.")
        self.assertEqual((cues[1].start_ms, cues[1].end_ms), (1900, 2900))

        with tempfile.TemporaryDirectory() as tmp:
            srt_p = Path(tmp) / "out.srt"
            write_srt(cues, srt_p)
            reparsed = parse_subtitles(srt_p.read_text(encoding="utf-8"))
            self.assertEqual([c.text for c in reparsed], ["Wait!", "Let me explain."])

    def test_autosub_uploads_custom_transcribed_srt_with_story(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        with (
            patch.object(
                client,
                "_post_json",
                return_value=b'{"id":"asr_job1","state":"QUEUED"}',
            ) as mocked_post,
            patch.object(
                client,
                "_get",
                return_value=b'{"id":"asr_job1","state":"COMPLETED","progress":2,"result":"k_asr_sub"}',
            ),
        ):
            key = client.ensure_khmer_subtitle(
                media_id="tt12042730",
                media_type="movie",
                poll_interval=0.0,
                srt_text="1\n00:00:01,000 --> 00:00:02,000\nHello!\n",
                story="Project Hail Mary starring Ryan Gosling",
                skip_cache=True,
            )

        self.assertEqual(key, "k_asr_sub")
        payload = mocked_post.call_args[0][1]
        self.assertEqual(payload["media"], "tt12042730")
        self.assertIn("Hello!", payload["text"])
        self.assertIn("Ryan Gosling", payload["story"])

    def test_llm_cast_receives_acoustic_voice_hints_and_job_store_persists_subtitle_source(self) -> None:
        cues = parse_subtitles("1\n00:00:01,000 --> 00:00:02,500\nសួស្តី!\n")
        diarize = {
            "cues": [{"start_ms": 1000, "end_ms": 2500, "text": "Hello!"}],
            "speakers": ["SPK_1"],
            "speaker_to_archetype": {"SPK_1": "female_warrior"},
        }
        seen_prompts = []

        def _fake(_b, _k, _m, messages, **_kw):
            seen_prompts.append(messages[1]["content"])
            return json.dumps([{"id": 1, "speaker": "Eva_Stratt", "voice": "female_warrior", "delivery": "normal"}])

        with patch("llm_cast_tagger.call_chat_completion", side_effect=_fake):
            _c, spks, _smap, _d = tag_cues_with_llm(
                cues,
                base_url="http://127.0.0.1:4041/v1",
                api_key="test",
                model="gemini-3.1-flash-lite-preview",
                acoustic_diarize=diarize,
                batch_delay_s=0.0,
            )
        self.assertIn("[audio=SPK_1/female_warrior]", seen_prompts[0])
        self.assertEqual(spks, ["Eva_Stratt"])

        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db")
            job = store.enqueue(
                title="Audio First Movie",
                autosub_key="",
                video_url="https://example.com/movie.mkv",
                subtitle_source="transcribe",
            )
            self.assertEqual(job["subtitle_source"], "transcribe")

    def test_load_whisper_audio_16k_uses_ffmpeg_and_bypasses_pyav(self) -> None:
        class _FakeArr:
            def __init__(self, vals):
                self.vals = vals
                self.ndim = 2 if vals and isinstance(vals[0], list) else 1

            def mean(self, axis=0):
                return _FakeArr([sum(r) / len(r) for r in self.vals])

        class _FakeNp:
            float32 = "float32"

            def asarray(self, x, dtype=None):
                return _FakeArr(x) if not isinstance(x, _FakeArr) else x

            def ascontiguousarray(self, x, dtype=None):
                return (x.vals, dtype)

        class _FakeSf:
            def read(self, path, dtype="float32"):
                self.last_read = (path, dtype)
                return [[0.25, -0.25], [0.5, 0.5]], 16000

        fake_np = _FakeNp()
        fake_sf = _FakeSf()
        cmds = []

        def _fake_run_cmd(cmd):
            cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"RIFF0000WAVE")

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            src = work_dir / "vocals.wav"
            src.write_bytes(b"fake-48k")
            with (
                patch.dict(sys.modules, {"numpy": fake_np, "soundfile": fake_sf}),
                patch("media_utils.run_cmd", side_effect=_fake_run_cmd),
            ):
                arr, dt = load_whisper_audio_16k(src, work_dir)
                arr2, _ = load_whisper_audio_16k(src, work_dir)

        self.assertEqual(dt, "float32")
        self.assertEqual(arr, [0.0, 0.5])
        self.assertEqual(arr2, [0.0, 0.5])
        self.assertEqual(len(cmds), 1)
        self.assertIn("-ar", cmds[0])
        self.assertIn("16000", cmds[0])
        self.assertIn("-ac", cmds[0])
        self.assertIn("1", cmds[0])
        src_text = (Path(__file__).resolve().parents[1] / "colab" / "transcribe_worker.py").read_text(encoding="utf-8")
        self.assertIn("model.transcribe(\n                    audio_16k,", src_text)
        self.assertNotIn("model.transcribe(\n        str(vocals_wav)", src_text)

    def test_parse_whisper_timestamp_tokens_and_vad_clip_grouping(self) -> None:
        decoded = (
            "<|startoftranscript|><|en|><|transcribe|>"
            "<|0.20|> Hang on! Don't move!<|1.60|>"
            "<|2.10|> Wait for the wave.<|4.00|><|endoftext|>"
        )
        segs = parse_whisper_timestamp_tokens(decoded, clip_start_s=100.0, clip_dur_s=5.0)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0]["start"], 100.20, places=2)
        self.assertAlmostEqual(segs[0]["end"], 101.60, places=2)
        self.assertEqual(segs[0]["text"], "Hang on! Don't move!")
        self.assertAlmostEqual(segs[1]["start"], 102.10, places=2)
        self.assertAlmostEqual(segs[1]["end"], 104.00, places=2)
        self.assertEqual(segs[1]["text"], "Wait for the wave.")

        # No-timestamp fallback cleanly strips special control tokens
        plain = parse_whisper_timestamp_tokens("<|startoftranscript|> Still breathing.<|endoftext|>", 10.0, 2.5)
        self.assertEqual(len(plain), 1)
        self.assertEqual(plain[0]["text"], "Still breathing.")
        self.assertAlmostEqual(plain[0]["end"], 12.5, places=2)

        # Close speech spans merge cleanly up to max_clip_s and pads never overlap neighbors
        sr = 16000
        clips = group_speech_spans_to_clips(
            [(2 * sr, 4 * sr), (int(4.4 * sr), 6 * sr), (70 * sr, 100 * sr)],
            total_samples=110 * sr,
            sr=sr,
            max_clip_s=26.0,
            merge_gap_s=0.8,
            pad_s=0.15,
        )
        self.assertEqual(clips[0], (int(1.85 * sr), int(6.15 * sr)))
        for lo, hi in clips:
            self.assertLessEqual((hi - lo) / sr, 26.35)
        for a, b in zip(clips, clips[1:]):
            self.assertLessEqual(a[1], b[0])

        # Long no-word segments split cleanly at sentence boundaries
        cues = split_whisper_segments_to_cues(
            [
                {
                    "start": 10.0,
                    "end": 18.0,
                    "text": (
                        "First long underwater sentence with enough distinct English words to exceed limit. "
                        "Second clear sentence continues with completely fresh maritime phrasing right here."
                    ),
                }
            ],
            max_chars=84,
        )
        self.assertEqual(len(cues), 2)
        self.assertTrue(cues[0].text.endswith("."))
        self.assertGreater(cues[1].start_ms, cues[0].start_ms)

    def test_clean_whisper_hallucination_drops_oh_and_laugh_loops_keeps_speech(self) -> None:
        self.assertEqual(clean_whisper_hallucination("Oh, " * 50 + "oh."), "")
        self.assertEqual(clean_whisper_hallucination("Ha " * 80 + "ha"), "")
        self.assertEqual(clean_whisper_hallucination("Ah! Oh! Oh! Ah! Ah!"), "")
        self.assertEqual(clean_whisper_hallucination("Ho ho ho ho."), "")
        self.assertEqual(clean_whisper_hallucination("Oh!"), "")
        self.assertEqual(clean_whisper_hallucination("."), "")
        self.assertEqual(clean_whisper_hallucination("Uh-oh."), "Uh-oh.")
        self.assertEqual(clean_whisper_hallucination("No, no, no!"), "No, no, no!")
        self.assertEqual(
            clean_whisper_hallucination("Oh, oh, oh, oh, wait for the wave!"),
            "Oh, wait for the wave!",
        )
        self.assertEqual(
            clean_whisper_hallucination(
                "Look, you and me. You and me. You and me. We're supposed to be a team. We're supposed to be a team."
            ),
            "Look, you and me. We're supposed to be a team.",
        )
        # Adjacent stutters merge cleanly and clip timestamp overshoot never overlaps neighbors
        segs = parse_whisper_timestamp_tokens("<|0.50|> Hold on.<|9.50|>", clip_start_s=10.0, clip_dur_s=3.0)
        self.assertAlmostEqual(segs[0]["end"], 13.0, places=2)
        filtered = split_whisper_segments_to_cues(
            [
                {"start": 1.0, "end": 6.0, "text": "Oh, " * 40 + "oh."},
                {"start": 6.2, "end": 7.0, "text": "Oh!"},
                {"start": 7.0, "end": 8.0, "text": "Hold your breath!"},
                {"start": 8.0, "end": 8.8, "text": "Hold your breath!"},
            ]
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].text, "Hold your breath!")
        self.assertEqual(filtered[0].end_ms, 8800)

    def test_word_timing_merges_fast_filler_sentences_and_clean_asr_prompt(self) -> None:
        # Fast single-speaker phrase (<0.22s gap, <28 chars) stays one cue; 0.30s Q&A pause splits cleanly
        cues = split_whisper_segments_to_cues(
            [
                {
                    "start": 10.0,
                    "end": 14.0,
                    "text": "Yeah. Just crazy. You okay? I'm good.",
                    "words": [
                        {"start": 10.0, "end": 10.25, "word": "Yeah."},
                        {"start": 10.32, "end": 10.60, "word": " Just"},
                        {"start": 10.60, "end": 11.00, "word": " crazy."},
                        {"start": 11.40, "end": 11.65, "word": " You"},
                        {"start": 11.65, "end": 11.95, "word": " okay?"},
                        {"start": 12.25, "end": 12.50, "word": " I'm"},
                        {"start": 12.50, "end": 12.90, "word": " good."},
                    ],
                }
            ]
        )
        self.assertEqual([c.text for c in cues], ["Yeah. Just crazy.", "You okay?", "I'm good."])

        fake_meta = {
            "title": "Whalefall",
            "description": "Diver trapped inside a sperm whale.",
            "cast": [
                {"character": "Jay Gardiner (voice)", "actor": "Austin Abrams"},
                {"character": "Mitt Gardiner", "actor": "Josh Brolin"},
            ],
        }
        with patch("vps_run_colab.StremioAddonClient.get_media_metadata", return_value=fake_meta):
            prompt, story = _build_metadata_hints("tt28535715", "Whalefall")
        self.assertEqual(prompt, "Jay Gardiner, Mitt Gardiner.")
        self.assertNotIn("Austin Abrams", prompt)
        self.assertIn("Austin Abrams", story)

        with patch("transcribe_worker.has_cuda12_cublas", return_value=True):
            self.assertTrue(ensure_cuda12_shims(Path("/tmp/unused_cuda12")))

    def test_dub_anything_cherrypicks_vad_snap_end_dip_stock_filter_and_recovery(self) -> None:
        # Stock Whisper hallucinations and recovered isolated "Thank you." are dropped cleanly
        self.assertEqual(clean_whisper_hallucination("Thanks for watching!"), "")
        self.assertEqual(clean_whisper_hallucination("Subtitles by Amara.org"), "")
        self.assertEqual(clean_whisper_hallucination("Thank you.", recovered=False), "Thank you.")
        self.assertEqual(clean_whisper_hallucination("Thank you.", recovered=True), "")

        # Uncovered VAD stretch recovery finds genuinely skipped speech gaps >= 700ms
        sr = 16000
        existing = split_whisper_segments_to_cues(
            [{"start": 1.0, "end": 2.0, "text": "Hello."}]
        )
        vad_spans = [(1 * sr, 2 * sr), (5 * sr, int(6.2 * sr)), (int(6.4 * sr), int(7.5 * sr))]
        missed = find_uncovered_vad_stretches(existing, vad_spans, sr=sr)
        self.assertEqual(missed, [(5000, 7500)])

        # VAD snap + energy end-dip nudges boundary between two adjacent turns to silent dip
        # Build 4s fake audio: speech at 0.5..1.4s, deep 150ms silence around 1.5s, speech at 1.6..2.8s
        audio = [0.0] * (4 * sr)
        for i in range(int(0.5 * sr), int(1.42 * sr)):
            audio[i] = 0.25 if i % 2 else -0.25
        for i in range(int(1.60 * sr), int(2.80 * sr)):
            audio[i] = 0.25 if i % 2 else -0.25
        cues = split_whisper_segments_to_cues(
            [
                {"start": 0.65, "end": 1.58, "text": "Turn A"},
                {"start": 1.58, "end": 2.70, "text": "Turn B"},
            ]
        )
        snapped = snap_cues_to_vad_and_edges(cues, audio, [(int(0.5 * sr), int(1.42 * sr)), (int(1.60 * sr), int(2.80 * sr))], sr=sr)
        self.assertEqual(len(snapped), 2)
        self.assertLessEqual(snapped[0].start_ms, 550)
        self.assertLessEqual(snapped[0].end_ms, snapped[1].start_ms)
        self.assertGreaterEqual(snapped[0].end_ms, 1420)
        self.assertLessEqual(snapped[0].end_ms, 1600)


if __name__ == "__main__":
    unittest.main()
