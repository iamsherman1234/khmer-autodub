"""Unit tests for 9-delivery scene emotion, inline reaction blending, and WavLM voice fit."""

import base64
import json
import math
import random
import struct
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "colab"))

from autosub_client import AutosubClient

import diarizer
import dub_worker
import khmer_text
import llm_cast_tagger
from srt_utils import SubtitleCue


def _synth_tone(f0_hz: float, sr: int = 8000, dur_sec: float = 1.0, amp: float = 0.2) -> list[float]:
    n = int(sr * dur_sec)
    two_pi = 2.0 * math.pi
    return [
        amp * (
            0.70 * math.sin(two_pi * f0_hz * i / sr)
            + 0.22 * math.sin(two_pi * 2.0 * f0_hz * i / sr)
            + 0.08 * math.sin(two_pi * 3.0 * f0_hz * i / sr)
        )
        for i in range(n)
    ]


class TestStageTagsAndReactions(unittest.TestCase):
    def test_stage_directions_stripped_without_marking_whisper_speech_nonverbal(self) -> None:
        self.assertFalse(khmer_text.is_nonverbal_vocal_cue("[whispers]"))
        self.assertFalse(khmer_text.is_nonverbal_vocal_cue("(ខ្សឹប) កុំប្រាប់អ្នកណា"))
        self.assertEqual(
            khmer_text.normalize_khmer_for_tts("[whispers] កុំប្រាប់អ្នកណា!"),
            "កុំប្រាប់អ្នកណា!",
        )
        self.assertEqual(
            khmer_text.normalize_khmer_for_tts("(angrily) ឈប់ភ្លាម (ខ្សឹប)"),
            "ឈប់ភ្លាម",
        )
        self.assertTrue(khmer_text.is_nonverbal_vocal_cue("[laughs]"))

    def test_extract_inline_reactions_and_delivery_hints(self) -> None:
        rx_lead = khmer_text.extract_inline_reactions("[laughs] ពិតមែនហ្អែស?")
        self.assertEqual(rx_lead["lead"], "laugh")
        self.assertEqual(rx_lead["trail"], "")
        self.assertEqual(rx_lead["emotion_hint"], "laugh")

        rx_trail = khmer_text.extract_inline_reactions("មិនអីទេ... (sighs)")
        self.assertEqual(rx_trail["lead"], "")
        self.assertEqual(rx_trail["trail"], "sigh")

        rx_src = khmer_text.extract_inline_reactions("កុំនិយាយឮ", source_hint="[en: [whispers] Don't speak loud]")
        self.assertEqual(rx_src["emotion_hint"], "whisper")

        self.assertIn("angry", llm_cast_tagger.VALID_DELIVERIES)
        self.assertIn("whisper", llm_cast_tagger.VALID_DELIVERIES)
        self.assertIn("laugh", llm_cast_tagger.VALID_DELIVERIES)
        self.assertEqual(llm_cast_tagger.infer_text_delivery_hint("កុំនិយាយឮពេក"), "whisper")
        self.assertEqual(llm_cast_tagger.infer_text_delivery_hint("[growls] ប្រយ័ត្ន!"), "angry")
        self.assertEqual(llm_cast_tagger.infer_text_delivery_hint("ហាហា ពិតមែន!"), "laugh")


class TestDiarizerShapingAndEmbeddings(unittest.TestCase):
    def test_decode_f16_embedding_and_cosine_similarity(self) -> None:
        raw_a = struct.pack("<4e", 0.5, 0.5, 0.5, 0.5)
        raw_b = struct.pack("<4e", 0.5, 0.5, -0.5, -0.5)
        b64_a = base64.b64encode(raw_a).decode("ascii")
        b64_b = base64.b64encode(raw_b).decode("ascii")

        vec_a = diarizer.decode_f16_embedding_b64(b64_a)
        vec_b = diarizer.decode_f16_embedding_b64(b64_b)
        self.assertAlmostEqual(diarizer.cosine_similarity(vec_a, vec_a), 1.0, places=3)
        self.assertAlmostEqual(diarizer.cosine_similarity(vec_a, vec_b), 0.0, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            cdir = bdir / "candidates"
            cdir.mkdir()
            (cdir / "embeddings.json").write_text(
                json.dumps({"dtype": "float16_le_b64", "embeddings": {"male_adult__test.wav": b64_a}}),
                encoding="utf-8",
            )
            loaded = diarizer.load_candidate_embeddings(bdir)
            self.assertIn("male_adult__test.wav", loaded)
            self.assertEqual(len(loaded["male_adult__test.wav"]), 4)

    def test_shape_reference_for_delivery_differentiates_rms_and_preserves_f0(self) -> None:
        tone = _synth_tone(130.0, sr=8000, dur_sec=0.8, amp=0.25)
        wh = diarizer.shape_reference_for_delivery(tone, 8000, "whisper")
        ang = diarizer.shape_reference_for_delivery(tone, 8000, "angry")
        sh = diarizer.shape_reference_for_delivery(tone, 8000, "shout")

        def _rms(vals) -> float:
            xs = [float(x) for x in vals]
            return math.sqrt(sum(x * x for x in xs) / max(1, len(xs)))

        self.assertLess(_rms(wh), 0.06)
        self.assertGreater(_rms(ang), _rms(wh) * 2.2)
        self.assertGreater(_rms(sh), _rms(ang))
        self.assertLess(abs((diarizer.estimate_voice_f0(wh, 8000) or 0.0) - 130.0), 10.0)
        self.assertLess(abs((diarizer.estimate_voice_f0(ang, 8000) or 0.0) - 130.0), 10.0)

    def test_build_cast_bank_creates_shaped_variants_for_candidates(self) -> None:
        class _NoGenModel:
            def generate(self, **_kw):
                raise AssertionError("Should not invoke generative TTS for cand:* delivery shaping")

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bank"
            (bdir / "candidates").mkdir(parents=True)
            cast_dir = Path(tmp) / "cast"
            diarizer._write_wav_mono(
                bdir / "candidates" / "female_warm__c1.wav",
                _synth_tone(240.0, sr=8000, dur_sec=0.8),
                8000,
            )
            cand = "cand:female_warm__c1.wav"
            with patch.object(diarizer, "VOICE_BANK_DIR", bdir):
                bank = diarizer.build_khmer_cast_bank(
                    model=_NoGenModel(),
                    sr=8000,
                    cast_requests={(cand, "normal"), (cand, "whisper"), (cand, "angry")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            p_norm, _ = bank[(cand, "normal")]
            p_wh, _ = bank[(cand, "whisper")]
            p_ang, _ = bank[(cand, "angry")]
            self.assertEqual(len({p_norm, p_wh, p_ang}), 3)
            self.assertTrue(Path(p_wh).is_file())
            self.assertTrue(Path(p_ang).is_file())


class TestRealEmbeddingsAndWorkerEmotion(unittest.TestCase):
    def test_real_candidate_embeddings_json_loads_all_vectors(self) -> None:
        bank_dir = ROOT_DIR / "colab" / "voice_bank"
        embs = diarizer.load_candidate_embeddings(bank_dir)
        manifest = json.loads((bank_dir / "candidates" / "manifest.json").read_text(encoding="utf-8"))
        expected = {str(v["local_file"]) for v in (manifest.get("voices") or []) if v.get("local_file")}
        self.assertEqual(len(embs), 57)
        self.assertEqual(expected - set(embs.keys()), set())
        sels = json.loads((bank_dir / "active_selections.json").read_text(encoding="utf-8"))
        for arch, fn in sels.items():
            self.assertIn(fn, expected)
            self.assertTrue(fn.startswith(f"{arch}__"), f"slot {arch} mapped to wrong archetype {fn}")
        aliases = json.loads((bank_dir / "candidates" / "aliases.json").read_text(encoding="utf-8"))
        for old_fn, target_fn in aliases.items():
            self.assertIn(target_fn, expected, f"broken alias {old_fn} -> {target_fn}")
        first_vec = next(iter(embs.values()))
        self.assertEqual(len(first_vec), 512)
        self.assertAlmostEqual(diarizer.cosine_similarity(first_vec, first_vec), 1.0, places=3)

    def test_wavlm_timbre_tie_breaker_and_audio_emotion_detection(self) -> None:
        rng = random.Random(42)

        def _noise_whisper(sr: int = 8000, dur_sec: float = 0.8, amp: float = 0.04) -> list[float]:
            return [amp * rng.uniform(-1.0, 1.0) for _ in range(int(sr * dur_sec))]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            norm1 = _synth_tone(130.0, sr=sr, dur_sec=0.8, amp=0.14)
            norm2 = _synth_tone(128.0, sr=sr, dur_sec=0.8, amp=0.14)
            whisp = _noise_whisper(sr=sr, dur_sec=0.8, amp=0.04)
            angry = _synth_tone(152.0, sr=sr, dur_sec=0.8, amp=0.25)
            shout = _synth_tone(175.0, sr=sr, dur_sec=0.8, amp=0.38)

            samples = sil + norm1 + sil + norm2 + sil + whisp + sil + angry + sil + shout + sil
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, samples, sr)

            cues = [
                SubtitleCue(1, 100, 900, "សួស្តី"),
                SubtitleCue(2, 1000, 1800, "ទៅផ្ទះវិញ"),
                SubtitleCue(3, 1900, 2700, "កុំមាត់ឮ"),
                SubtitleCue(4, 2800, 3600, "ឈប់ភ្លាម"),
                SubtitleCue(5, 3700, 4500, "រត់ឡើង"),
            ]
            spks = ["Hero"] * 5
            refined = dub_worker.refine_deliveries_from_original_audio(
                cues, spks, ["normal"] * 5, voc_p
            )
            self.assertEqual(refined[0], "normal")
            self.assertEqual(refined[2], "whisper")
            self.assertIn(refined[3], {"angry", "shout"})
            self.assertEqual(refined[4], "shout")

            # Verify WavLM cosine similarity breaks F0/ZCR/age ties cleanly
            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn in ("male_adult__a.wav", "male_adult__b.wav"):
                diarizer._write_wav_mono(cdir / fn, _synth_tone(132.0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_adult", "local_file": "male_adult__a.wav", "f0_hz": 132.0, "zcr_hz": 390.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "male_adult", "local_file": "male_adult__b.wav", "f0_hz": 132.0, "zcr_hz": 390.0, "age_group": "adult", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            emb_a = [1.0, 0.0, 0.0, 0.0]
            emb_b = [0.0, 1.0, 0.0, 0.0]
            (cdir / "embeddings.json").write_text(
                json.dumps(
                    {
                        "dtype": "float16_le_b64",
                        "embeddings": {
                            "male_adult__a.wav": base64.b64encode(struct.pack("<4e", *emb_a)).decode("ascii"),
                            "male_adult__b.wav": base64.b64encode(struct.pack("<4e", *emb_b)).decode("ascii"),
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(dub_worker, "extract_speaker_wavlm_embeddings", return_value={"Hero": [0.05, 0.99, 0.0, 0.0]}):
                _, spk_map = dub_worker.resolve_voices_from_original_audio(
                    cues=cues,
                    cue_speakers=spks,
                    spk_to_arch={"Hero": "auto_match"},
                    vocals_wav=voc_p,
                    voice_bank_dir=root / "bank",
                    work_dir=root / "w1",
                )
            self.assertEqual(spk_map["Hero"], "cand:male_adult__b.wav")

            # Verify clone-actors builds emotion buckets and cue-specific hybrid refs
            base_ref = root / "actor_Hero.wav"
            diarizer._write_wav_mono(base_ref, _synth_tone(130.0, sr=sr, dur_sec=2.5, amp=0.15), sr)
            emo_bank, cue_refs = dub_worker.build_actor_emotion_references(
                cues=cues,
                cue_speakers=spks,
                cue_deliveries=refined,
                spk_to_arch={"Hero": f"ref:{base_ref}"},
                vocals_wav=voc_p,
                work_dir=root / "w2",
            )
            self.assertIn(("Hero", "whisper"), emo_bank)
            self.assertIn(("Hero", "shout"), emo_bank)
            self.assertTrue(Path(emo_bank[("Hero", "whisper")]).is_file())

            # Verify inline edge reaction extraction and delivery polish
            react_arr, react_ms = dub_worker.extract_cue_edge_reaction(
                voc_p, cues[0].start_ms, cues[0].end_ms, is_trailing=False, target_sr=sr
            )
            self.assertIsNotNone(react_arr)
            self.assertGreaterEqual(react_ms, 180)
            wh_pol = dub_worker.apply_scene_delivery_polish(_synth_tone(130.0, sr=sr, dur_sec=0.3, amp=0.2), sr, "whisper")
            ang_pol = dub_worker.apply_scene_delivery_polish(_synth_tone(130.0, sr=sr, dur_sec=0.3, amp=0.2), sr, "angry")
            self.assertLess(max(abs(float(x)) for x in wh_pol), max(abs(float(x)) for x in ang_pol))

    def test_child_speaker_ignores_subharmonic_rumble_f0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            rumble = _synth_tone(92.0, sr=sr, dur_sec=1.2, amp=0.16)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + rumble + sil, sr)

            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn in ("male_deep__bass.wav", "male_boy__kid.wav"):
                diarizer._write_wav_mono(cdir / fn, _synth_tone(130.0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_deep", "local_file": "male_deep__bass.wav", "f0_hz": 86.7, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "male_boy", "local_file": "male_boy__kid.wav", "f0_hz": 240.0, "zcr_hz": 560.0, "age_group": "child", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            cues = [SubtitleCue(1, 100, 1300, "ម៉ាក់!")]
            _, spk_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["Kevin"],
                spk_to_arch={"Kevin": "male_boy"},
                vocals_wav=voc_p,
                speaker_ages={"Kevin": 10},
                voice_bank_dir=root / "bank",
                work_dir=root / "work",
            )
            self.assertEqual(spk_map["Kevin"], "cand:male_boy__kid.wav")

    def test_ensure_khmer_subtitle_skips_whisper_cache_for_retail_imdb_movie(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="")
        non_retail_row = [{"cache_key": "old_whisper_key", "media_id": "tt0099785", "release_json": "{}"}]
        with (
            patch.object(client, "list_cache", return_value=non_retail_row),
            patch.object(client, "start_prewarm", return_value={"id": "job_retail_1", "state": "QUEUED"}),
            patch.object(client, "get_translation_job", return_value={"state": "COMPLETED", "result": "new_retail_key"}),
        ):
            key = client.ensure_khmer_subtitle("tt0099785", "movie", poll_interval=0.0)
        self.assertEqual(key, "new_retail_key")

        # Fallback gracefully if OpenSubtitles has no retail source (404)
        with (
            patch.object(client, "list_cache", return_value=non_retail_row),
            patch.object(
                client,
                "start_prewarm",
                side_effect=urllib.error.HTTPError("http://127.0.0.1:7205/api/prewarm", 404, "Not Found", {}, None),
            ),
        ):
            fallback_key = client.ensure_khmer_subtitle("tt0099785", "movie", poll_interval=0.0)
        self.assertEqual(fallback_key, "old_whisper_key")

    def test_verified_male_speakers_keep_male_voice_during_high_pitch_shouting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            shout_hi = _synth_tone(240.0, sr=sr, dur_sec=1.2, amp=0.20)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + shout_hi + sil + shout_hi + sil, sr)

            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn in ("male_adult__man.wav", "female_warm__lady.wav"):
                diarizer._write_wav_mono(cdir / fn, _synth_tone(130.0 if "male" in fn else 240.0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_adult", "local_file": "male_adult__man.wav", "f0_hz": 125.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "female_warm", "local_file": "female_warm__lady.wav", "f0_hz": 240.0, "zcr_hz": 650.0, "age_group": "adult", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            cues = [
                SubtitleCue(1, 100, 1300, "អាល្អិត!"),
                SubtitleCue(2, 1400, 2600, "ប្រយ័ត្ន!"),
            ]
            _, spk_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["Harry", "Uncle_Frank"],
                spk_to_arch={"Harry": "male_brisk", "Uncle_Frank": "male_deep"},
                vocals_wav=voc_p,
                speaker_genders={"Harry": "male"},
                voice_bank_dir=root / "bank",
                work_dir=root / "work",
            )
            self.assertTrue(spk_map["Harry"].startswith("cand:male_"), spk_map)
            self.assertTrue(spk_map["Uncle_Frank"].startswith("cand:male_"), spk_map)

    def test_global_speaker_counts_keeps_priority_order_and_respects_gender(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            # Both Ransom and Elliott sound identical (~135Hz) and shout slightly, plus we test priority order via global_speaker_counts
            tone = _synth_tone(135.0, sr=sr, dur_sec=1.0, amp=0.18)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + tone + sil + tone + sil + tone + sil, sr)

            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn, f0 in (("male_adult__best.wav", 135.0), ("male_adult__alt.wav", 175.0)):
                diarizer._write_wav_mono(cdir / fn, _synth_tone(f0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_adult", "local_file": "male_adult__best.wav", "f0_hz": 135.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "male_adult", "local_file": "male_adult__alt.wav", "f0_hz": 175.0, "zcr_hz": 410.0, "age_group": "adult", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # In this shard slice, Elliott has 2 cues and Ransom has 1 cue,
            # but movie-wide Ransom leads (40 vs 5). global_speaker_counts must give Ransom the best match.
            cues = [
                SubtitleCue(1, 100, 1100, "តោះ"),
                SubtitleCue(2, 1200, 2200, "បាទ"),
                SubtitleCue(3, 2300, 3300, "ទៅ"),
            ]
            _, spk_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["Lieutenant_Elliott", "Lieutenant_Elliott", "Ransom_Drysdale"],
                spk_to_arch={"Lieutenant_Elliott": "male_adult", "Ransom_Drysdale": "male_adult"},
                vocals_wav=voc_p,
                speaker_genders={"Ransom_Drysdale": "male", "Lieutenant_Elliott": "male"},
                global_speaker_counts={"Ransom_Drysdale": 40, "Lieutenant_Elliott": 5},
                voice_bank_dir=root / "bank",
                work_dir=root / "work",
            )
            self.assertEqual(spk_map["Ransom_Drysdale"], "cand:male_adult__best.wav")
            self.assertEqual(spk_map["Lieutenant_Elliott"], "cand:male_adult__alt.wav")

    def test_explicit_male_role_tokens_never_flip_or_pick_child(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            high_tone = _synth_tone(225.0, sr=sr, dur_sec=1.2, amp=0.18)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + high_tone + sil + high_tone + sil + high_tone + sil, sr)

            cues = [
                SubtitleCue(1, 100, 1300, "ឈប់!"),
                SubtitleCue(2, 1400, 2600, "បិទទ្វារ!"),
                SubtitleCue(3, 2700, 3900, "ដំណឹងថ្មី"),
            ]
            # Even with high-pitched vocals, Male_Officer / Male_Guard / Male_Announcer stay male
            _, reconciled = dub_worker.reconcile_cast_with_vocal_pitch(
                cues=cues,
                cue_speakers=["Male_Officer", "Male_Guard", "Male_Announcer"],
                spk_to_arch={"Male_Officer": "male_brisk", "Male_Guard": "male_brisk", "Male_Announcer": "male_adult"},
                vocals_wav=voc_p,
            )
            self.assertTrue(reconciled["Male_Officer"].startswith("male_"), reconciled)
            self.assertTrue(reconciled["Male_Guard"].startswith("male_"), reconciled)
            self.assertTrue(reconciled["Male_Announcer"].startswith("male_"), reconciled)

            # llm_cast_tagger also keeps explicit male/female tokens consistent
            self.assertEqual(llm_cast_tagger.enforce_speaker_gender_consistency("Male_Officer", "female_young"), "male_young")
            self.assertEqual(llm_cast_tagger.enforce_speaker_gender_consistency("Female_Guard", "male_brisk"), "female_warm")

    def test_low_snr_music_never_flips_gender_and_adult_role_never_picks_child(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            # Loud background bed (amp 0.35) vs vocals (amp 0.18) -> negative SNR (< 4.5 dB)
            voc = _synth_tone(240.0, sr=sr, dur_sec=1.3, amp=0.18)
            bed = _synth_tone(240.0, sr=sr, dur_sec=1.3, amp=0.35)
            voc_p = root / "vocals.wav"
            bed_p = root / "no_vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + voc + sil + voc + sil, sr)
            diarizer._write_wav_mono(bed_p, sil + bed + sil + bed + sil, sr)

            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn in ("male_adult__r1.wav", "female_child__c1.wav"):
                diarizer._write_wav_mono(cdir / fn, _synth_tone(130.0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_adult", "local_file": "male_adult__r1.wav", "f0_hz": 130.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "female_child", "local_file": "female_child__c1.wav", "f0_hz": 250.0, "zcr_hz": 600.0, "age_group": "child", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cues = [
                SubtitleCue(1, 100, 1400, "ព័ត៌មាន"),
                SubtitleCue(2, 1500, 2800, "បន្ត"),
            ]
            _, matched = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["News_Reporter", "Crowd_Member"],
                spk_to_arch={"News_Reporter": "male_adult", "Crowd_Member": "male_adult"},
                vocals_wav=voc_p,
                no_vocals_wav=bed_p,
                voice_bank_dir=root / "bank",
                work_dir=root / "work",
            )
            self.assertEqual(matched["News_Reporter"], "cand:male_adult__r1.wav")
            self.assertNotIn("child", matched["News_Reporter"])
            self.assertNotIn("child", matched["Crowd_Member"])

    def test_scene_partner_reassignment_fixes_swapped_tmdb_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            male_v = _synth_tone(115.0, sr=sr, dur_sec=1.2, amp=0.20)
            fem_v = _synth_tone(245.0, sr=sr, dur_sec=1.2, amp=0.20)
            # Cues: 0=Ray(115Hz), 1=Roz(115Hz mis-tagged!), 2=Roz(245Hz), 3=Ray(245Hz mis-tagged!)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + male_v + sil + male_v + sil + fem_v + sil + fem_v + sil, sr)
            cues = [
                SubtitleCue(1, 100, 1300, "ទៅណា?"),
                SubtitleCue(2, 1400, 2600, "ទៅផ្ទះ"),
                SubtitleCue(3, 2700, 3900, "ចាំសិន"),
                SubtitleCue(4, 4000, 5200, "អរគុណ"),
            ]
            new_spks, new_map = dub_worker.reconcile_cast_with_vocal_pitch(
                cues=cues,
                cue_speakers=["Ray_Gunn", "Roz_Dexler", "Roz_Dexler", "Ray_Gunn"],
                spk_to_arch={"Ray_Gunn": "male_adult", "Roz_Dexler": "female_warm"},
                vocals_wav=voc_p,
                speaker_genders={"Ray_Gunn": "male", "Roz_Dexler": "female"},
            )
            self.assertEqual(new_map["Ray_Gunn"], "male_adult")
            self.assertEqual(new_map["Roz_Dexler"], "female_warm")
            self.assertEqual(new_spks, ["Ray_Gunn", "Ray_Gunn", "Roz_Dexler", "Roz_Dexler"])

    def test_candidate_octave_outlier_f0_sanitized_in_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            actor = _synth_tone(115.0, sr=sr, dur_sec=1.2, amp=0.18)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + actor + sil, sr)

            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn in ("male_gruff__oct.wav", "male_adult__other.wav"):
                diarizer._write_wav_mono(cdir / fn, _synth_tone(115.0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_gruff", "local_file": "male_gruff__oct.wav", "f0_hz": 255.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "male_adult", "local_file": "male_adult__other.wav", "f0_hz": 120.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cues = [SubtitleCue(1, 100, 1300, "ឈប់!")]
            _, matched = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["Tough_Guy"],
                spk_to_arch={"Tough_Guy": "male_gruff"},
                vocals_wav=voc_p,
                voice_bank_dir=root / "bank",
                work_dir=root / "work",
            )
            self.assertEqual(matched["Tough_Guy"], "cand:male_gruff__oct.wav")

    def test_real_voice_bank_age_groups_match_archetypes(self) -> None:
        mp = ROOT_DIR / "colab" / "voice_bank" / "candidates" / "manifest.json"
        if not mp.is_file():
            self.skipTest("manifest.json absent")
        doc = json.loads(mp.read_text(encoding="utf-8"))
        voices = doc.get("voices") or []
        self.assertEqual(len(voices), 57)
        for v in voices:
            self.assertTrue(v.get("verified") is True, f"Unverified voice: {v.get('local_file')}")
            self.assertEqual(v.get("clips_used"), 1, f"Non-single-take voice: {v.get('local_file')}")
            arch = str(v.get("archetype") or "")
            age_g = v.get("age_group")
            self.assertIn(age_g, {"child", "young", "adult", "elder"}, f"{v.get('local_file')} invalid age_group={age_g}")
            if arch not in {"male_boy", "female_child"}:
                self.assertNotEqual(age_g, "child", f"{v.get('local_file')} ({arch}) marked child")
            if arch in {"male_elder", "female_mature"}:
                self.assertEqual(age_g, "elder", f"{v.get('local_file')} ({arch}) has age_group={age_g}")
            if arch == "male_boy":
                self.assertEqual(age_g, "child", f"{v.get('local_file')} ({arch}) has age_group={age_g}")
        bank_root = ROOT_DIR / "colab" / "voice_bank"
        sels = json.loads((bank_root / "active_selections.json").read_text(encoding="utf-8"))
        for arch, fn in sels.items():
            master_p = bank_root / f"cast_{arch}__normal.wav"
            cand_p = bank_root / "candidates" / fn
            self.assertTrue(master_p.is_file(), f"Missing master {master_p}")
            self.assertEqual(master_p.read_bytes(), cand_p.read_bytes(), f"Stale master {master_p.name} != {fn}")

    def test_quiet_cinema_dialogue_pitch_not_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            # Quiet -42 dB cinema dialogue (amp=0.008 -> rms~0.0042, previously dropped by rms < 0.008/0.012!)
            quiet_male = _synth_tone(115.0, sr=sr, dur_sec=1.3, amp=0.008)
            quiet_fem = _synth_tone(240.0, sr=sr, dur_sec=1.3, amp=0.008)
            f0_m = diarizer.estimate_voice_f0(quiet_male, sr)
            f0_f = diarizer.estimate_voice_f0(quiet_fem, sr)
            self.assertIsNotNone(f0_m)
            self.assertIsNotNone(f0_f)
            assert f0_m is not None and f0_f is not None
            self.assertLess(abs(f0_m - 115.0), 8.0)
            self.assertLess(abs(f0_f - 240.0), 10.0)

            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + quiet_male + sil + quiet_fem + sil, sr)
            cues = [
                SubtitleCue(1, 100, 1400, "សួស្តី"),
                SubtitleCue(2, 1500, 2800, "ចាស"),
            ]
            # Unverified male speaker on quiet 240 Hz female vocal should be detected and flipped
            _, out_map = dub_worker.reconcile_cast_with_vocal_pitch(
                cues=cues,
                cue_speakers=["M_Spk", "F_Spk"],
                spk_to_arch={"M_Spk": "male_adult", "F_Spk": "male_adult"},
                vocals_wav=voc_p,
            )
            self.assertTrue(out_map["M_Spk"].startswith("male_"), out_map)
            self.assertTrue(out_map["F_Spk"].startswith("female_"), out_map)

    def test_elder_threshold_animation_age_and_neural_gender_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.1 * sr)
            male_mid = _synth_tone(125.0, sr=sr, dur_sec=1.2, amp=0.18)
            male_shout = _synth_tone(235.0, sr=sr, dur_sec=1.2, amp=0.18)
            voc_p = root / "vocals.wav"
            diarizer._write_wav_mono(voc_p, sil + male_mid + sil + male_mid + sil + male_shout + sil, sr)

            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            for fn in ("male_adult__mid.wav", "male_elder__old.wav", "female_warm__fem.wav"):
                f0 = 240.0 if "female" in fn else 125.0
                diarizer._write_wav_mono(cdir / fn, _synth_tone(f0, sr=sr, dur_sec=0.8), sr)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_adult", "local_file": "male_adult__mid.wav", "f0_hz": 125.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "male_elder", "local_file": "male_elder__old.wav", "f0_hz": 125.0, "zcr_hz": 400.0, "age_group": "elder", "source_kind": "human"},
                            {"archetype": "female_warm", "local_file": "female_warm__fem.wav", "f0_hz": 240.0, "zcr_hz": 650.0, "age_group": "adult", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            cues = [
                SubtitleCue(1, 100, 1300, "សួស្តី"),
                SubtitleCue(2, 1400, 2600, "ទៅណា"),
                SubtitleCue(3, 2700, 3900, "អាល្អិត!"),
            ]
            # Live-action 57yo -> adult (not elder), 68yo -> elder, unlisted shouting male with neural gender -> stays male
            _, live_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["Lead_57", "Grand_68", "Shout_Guy"],
                spk_to_arch={"Lead_57": "male_adult", "Grand_68": "male_elder", "Shout_Guy": "male_adult"},
                vocals_wav=voc_p,
                speaker_ages={"Lead_57": 57, "Grand_68": 68},
                speaker_audio_genders={"Shout_Guy": "male"},
                voice_profile="human",
                voice_bank_dir=root / "bank",
                work_dir=root / "work_live",
            )
            self.assertEqual(live_map["Lead_57"], "cand:male_adult__mid.wav")
            self.assertEqual(live_map["Grand_68"], "cand:male_elder__old.wav")
            self.assertTrue(live_map["Shout_Guy"].startswith("cand:male_"), live_map)

            # Animation ignores 68yo actor birthday and uses neural audio age (28 -> adult)
            _, anim_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues[:1],
                cue_speakers=["Toon_Hero"],
                spk_to_arch={"Toon_Hero": "male_adult"},
                vocals_wav=voc_p,
                speaker_ages={"Toon_Hero": 68},
                speaker_audio_ages={"Toon_Hero": 28},
                voice_profile="animation",
                voice_bank_dir=root / "bank",
                work_dir=root / "work_anim",
            )
            self.assertEqual(anim_map["Toon_Hero"], "cand:male_adult__mid.wav")

    def test_human_profile_excludes_animation_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir = root / "bank" / "candidates"
            cdir.mkdir(parents=True)
            manifest = {
                "voices": [
                    {
                        "local_file": "male_adult__toon.wav",
                        "archetype": "male_adult",
                        "age_group": "adult",
                        "source_kind": "animation",
                        "style_region": "animation",
                        "f0_hz": 125.0,
                        "zcr_hz": 500.0,
                    },
                    {
                        "local_file": "male_adult__real.wav",
                        "archetype": "male_adult",
                        "age_group": "adult",
                        "source_kind": "human",
                        "style_region": "western",
                        "f0_hz": 132.0,
                        "zcr_hz": 520.0,
                    },
                ]
            }
            (cdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            sr = 8000
            diarizer._write_wav_mono(cdir / "male_adult__toon.wav", _synth_tone(125.0, sr=sr, dur_sec=0.8), sr)
            diarizer._write_wav_mono(cdir / "male_adult__real.wav", _synth_tone(132.0, sr=sr, dur_sec=0.8), sr)

            voc_p = root / "voc.wav"
            sil = [0.0] * int(0.1 * sr)
            tone = _synth_tone(125.0, sr=sr, dur_sec=1.0, amp=0.2)
            diarizer._write_wav_mono(voc_p, sil + tone + sil + tone + sil, sr)
            cues = [
                SubtitleCue(index=1, start_ms=0, end_ms=1000, text="one"),
                SubtitleCue(index=2, start_ms=1200, end_ms=2200, text="two"),
            ]
            _, out_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=["Actor_A", "Actor_B"],
                spk_to_arch={"Actor_A": "male_adult", "Actor_B": "male_adult"},
                vocals_wav=voc_p,
                voice_profile="human",
                voice_bank_dir=root / "bank",
                work_dir=root / "work",
            )
            self.assertEqual(out_map["Actor_A"], "cand:male_adult__real.wav")
            self.assertEqual(out_map["Actor_B"], "cand:male_adult__real.wav")


if __name__ == "__main__":
    unittest.main()
