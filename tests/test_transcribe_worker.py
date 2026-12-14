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
from transcribe_worker import split_whisper_segments_to_cues, write_srt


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


if __name__ == "__main__":
    unittest.main()
