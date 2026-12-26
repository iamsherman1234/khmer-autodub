"""Tests for F0 pitch verification and gender-locked cast bank synthesis."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "colab"))

import diarizer
import dub_worker
from diarizer import (
    _read_wav_mono,
    _write_wav_mono,
    build_khmer_cast_bank,
    estimate_voice_f0,
    is_cue_f0_out_of_gender,
    select_better_take,
)


def _synth_tone(f0_hz: float, sr: int = 24000, dur_sec: float = 0.5) -> list[float]:
    n = int(sr * dur_sec)
    two_pi = 2.0 * math.pi
    return [
        0.35 * math.sin(two_pi * f0_hz * (i / sr))
        + 0.15 * math.sin(two_pi * (2.0 * f0_hz) * (i / sr))
        for i in range(n)
    ]


class _StubModel:
    def __init__(self, f0_sequence: list[float]) -> None:
        self._seq = list(f0_sequence)
        self.calls: list[dict] = []

    def generate(self, **kwargs) -> list[float]:
        self.calls.append(kwargs)
        f0 = self._seq.pop(0) if self._seq else 120.0
        return _synth_tone(f0)


class TestVoiceBankGenderGuard(unittest.TestCase):
    def test_estimate_voice_f0_distinguishes_male_and_female(self) -> None:
        male_f0 = estimate_voice_f0(_synth_tone(115.0), 24000)
        female_f0 = estimate_voice_f0(_synth_tone(220.0), 24000)
        self.assertIsNotNone(male_f0)
        self.assertIsNotNone(female_f0)
        self.assertLess(male_f0, 145.0)
        self.assertGreater(female_f0, 190.0)

    def test_build_cast_bank_rejects_female_sample_for_male_adult(self) -> None:
        model = _StubModel([225.0, 210.0, 118.0, 128.0])
        with tempfile.TemporaryDirectory() as tmp:
            cast_dir = Path(tmp) / "cast"
            empty_bank = Path(tmp) / "empty_bank"
            with patch.object(diarizer, "VOICE_BANK_DIR", empty_bank):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={("male_adult", "normal"), ("male_adult", "urgent")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            norm_wav, _ = bank[("male_adult", "normal")]
            urg_wav, _ = bank[("male_adult", "urgent")]
            saved_norm, sr = _read_wav_mono(Path(norm_wav))
            saved_urg, sr2 = _read_wav_mono(Path(urg_wav))
            self.assertLess(estimate_voice_f0(saved_norm, sr), 150.0)
            self.assertLess(estimate_voice_f0(saved_urg, sr2), 150.0)
            self.assertEqual(len(model.calls), 4)
            self.assertEqual(model.calls[3].get("reference_wav_path"), norm_wav)

    def test_cached_wrong_gender_prototype_is_regenerated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cast_dir = Path(tmp) / "cast"
            cast_dir.mkdir(parents=True, exist_ok=True)
            empty_bank = Path(tmp) / "empty_bank"
            stale_path = cast_dir / "cast_male_adult__normal.wav"
            _write_wav_mono(stale_path, _synth_tone(235.0), 24000)
            model = _StubModel([112.0])
            with patch.object(diarizer, "VOICE_BANK_DIR", empty_bank):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={("male_adult", "normal")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            wav_path, _ = bank[("male_adult", "normal")]
            data, sr = _read_wav_mono(Path(wav_path))
            self.assertLess(estimate_voice_f0(data, sr), 140.0)
            self.assertEqual(len(model.calls), 1)

    def test_uses_master_voice_bank_and_cue_gender_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "voice_bank"
            bank_dir.mkdir()
            cast_dir = Path(tmp) / "work_cast"
            _write_wav_mono(bank_dir / "cast_male_adult__normal.wav", _synth_tone(120.0), 24000)
            model = _StubModel([])
            with patch.object(diarizer, "VOICE_BANK_DIR", bank_dir):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={("male_adult", "normal")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            self.assertEqual(len(model.calls), 0)
            self.assertTrue((cast_dir / "cast_male_adult__normal.wav").exists())
            self.assertIn("male_adult", str(bank[("male_adult", "normal")][0]))

        # Explicitly picked Studio UI selection overrides F0 band rejection (e.g. 185 Hz male voice)
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "voice_bank"
            bank_dir.mkdir()
            cast_dir = Path(tmp) / "work_cast"
            _write_wav_mono(bank_dir / "cast_male_adult__normal.wav", _synth_tone(185.0), 24000)
            (bank_dir / "active_selections.json").write_text(
                json.dumps({"male_adult": "male_adult__khdv4_human3.wav"}),
                encoding="utf-8",
            )
            model = _StubModel([])
            with patch.object(diarizer, "VOICE_BANK_DIR", bank_dir):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={("male_adult", "normal")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            self.assertEqual(len(model.calls), 0)
            self.assertTrue((cast_dir / "cast_male_adult__normal.wav").exists())

        # Direct per-character candidate ("cand:<file>.wav") bypasses TTS synthesis & gender rejection
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "voice_bank"
            (bank_dir / "candidates").mkdir(parents=True)
            cast_dir = Path(tmp) / "work_cast"
            _write_wav_mono(bank_dir / "candidates" / "male_boy__cand2.wav", _synth_tone(215.0), 24000)
            model = _StubModel([])
            cand_arch = "cand:male_boy__cand2.wav"
            with patch.object(diarizer, "VOICE_BANK_DIR", bank_dir):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={(cand_arch, "normal"), (cand_arch, "urgent")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            self.assertEqual(len(model.calls), 0)
            self.assertNotEqual(bank[(cand_arch, "normal")][0], bank[(cand_arch, "urgent")][0])
            self.assertEqual(bank[(cand_arch, "normal")][1], bank[(cand_arch, "urgent")][1])
            self.assertTrue(str(bank[(cand_arch, "urgent")][0]).endswith("__urgent.wav"))
            self.assertFalse(is_cue_f0_out_of_gender(cand_arch, 215.0))

        sys.path.insert(0, str(ROOT_DIR / "src"))
        import vps_run_colab
        with tempfile.TemporaryDirectory() as tmp_ov:
            with patch.object(vps_run_colab, "ROOT_DIR", Path(tmp_ov)):
                merged_plan = vps_run_colab._apply_cast_overrides(
                    {"speaker_to_archetype": {"Rowlf": "male_commander"}, "cues": []},
                    {"Rowlf_the_Dog_/_Dr._Teeth": "cand:male_boy__cand2.wav"},
                )
        self.assertEqual(merged_plan["speaker_to_archetype"]["Rowlf"], "cand:male_boy__cand2.wav")

        self.assertTrue(is_cue_f0_out_of_gender("male_adult", 215.0))
        self.assertFalse(is_cue_f0_out_of_gender("male_adult", 125.0))
        self.assertTrue(is_cue_f0_out_of_gender("female_warm", 115.0))
        self.assertFalse(is_cue_f0_out_of_gender("male_boy", 220.0))

        chosen, f0 = select_better_take("male_adult", "bad", 215.0, "good", 122.0)
        self.assertEqual((chosen, f0), ("good", 122.0))

        # Direct cand: voices enforce both gender bounds and >=24% drift relative to ref_f0
        deep_cand = "cand:male_deep__khddir_chineseb2.wav"
        self.assertTrue(is_cue_f0_out_of_gender(deep_cand, 188.6, ref_f0=122.0))
        self.assertTrue(is_cue_f0_out_of_gender(deep_cand, 156.0, ref_f0=122.0))
        self.assertFalse(is_cue_f0_out_of_gender(deep_cand, 128.0, ref_f0=122.0))
        chosen_c, f0_c = select_better_take(deep_cand, "drifted", 165.0, "locked", 126.0, ref_f0=122.0)
        self.assertEqual((chosen_c, f0_c), ("locked", 126.0))

    def test_smart_bed_preserves_singing_vocals_in_songs_while_muting_dialogue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 8000
            total_s = 10
            # Build 10s track: orig = loud 440Hz "vocal/singing" + 0.1 noise; no_vocals = quiet 0.05 instrumental
            t = [i / sr for i in range(sr * total_s)]
            orig = [0.8 * math.sin(2.0 * math.pi * 440.0 * x) for x in t]
            no_vocals = [0.05 * math.sin(2.0 * math.pi * 220.0 * x) for x in t]
            orig_p = tmp_dir / "orig.wav"
            nv_p = tmp_dir / "no_vocals.wav"
            out_p = tmp_dir / "smart_bed.wav"
            _write_wav_mono(orig_p, orig, sr)
            _write_wav_mono(nv_p, no_vocals, sr)

            # Speech at 1.0s-2.0s and 8.0s-9.0s; 3.5s-6.5s is a song / lyric cue (3.0s gap > merge_gap_ms)
            dub_worker.build_smart_bed_wav(
                orig_wav=orig_p,
                no_vocals_wav=nv_p,
                dubbed_spans_ms=[(1000, 2000), (8000, 9000)],
                music_lyric_spans_ms=[(3500, 6500)],
                bed_gain=1.30,
                fade_ms=100,
                out_wav=out_p,
                work_dir=tmp_dir,
            )
            mixed, _ = _read_wav_mono(out_p)
            speech_rms = math.sqrt(sum(x * x for x in mixed[int(1.2 * sr) : int(1.8 * sr)]) / (0.6 * sr))
            song_rms = math.sqrt(sum(x * x for x in mixed[int(4.0 * sr) : int(6.0 * sr)]) / (2.0 * sr))
            self.assertLess(speech_rms, 0.08)
            self.assertGreater(song_rms, 0.35)

    def test_smart_bed_preserves_mid_pause_laughter_and_carved_reactions(self) -> None:
        # 1.5s pause between 2000 and 3500 exceeds 600ms bridge gap -> two separate mute spans,
        # leaving 2180..3320 open for natural actor laughs/sighs between dialogue lines!
        spans = dub_worker.compute_dialogue_mute_spans(
            dubbed_spans_ms=[(1000, 2000), (3500, 4500)],
        )
        self.assertEqual(len(spans), 2)
        self.assertLess(spans[0][1], 2300)
        self.assertGreater(spans[1][0], 3200)

        # Explicit reaction cue inside a closer pause carves out an unmuted window cleanly
        carved = dub_worker.compute_dialogue_mute_spans(
            dubbed_spans_ms=[(1000, 2000), (2500, 3500)],
            music_lyric_spans_ms=[(2050, 2450)],
        )
        self.assertEqual(len(carved), 2)
        self.assertLessEqual(carved[0][1], 2050)
        self.assertGreaterEqual(carved[1][0], 2450)

    def test_reconcile_cast_with_vocal_pitch_flips_gender_and_splits_mixed_bucket(self) -> None:
        from srt_utils import SubtitleCue

        with tempfile.TemporaryDirectory() as tmp:
            sr = 8000
            # Build 5s mono wav: 0.2..1.4s male 115Hz, 1.6..2.8s female 235Hz, 3.0..4.5s female 235Hz
            male_seg = _synth_tone(115.0, sr=sr, dur_sec=1.2)
            fem_seg1 = _synth_tone(235.0, sr=sr, dur_sec=1.2)
            fem_seg2 = _synth_tone(235.0, sr=sr, dur_sec=1.5)
            sil_02 = [0.0] * int(0.2 * sr)
            sil_05 = [0.0] * int(0.5 * sr)
            samples = sil_02 + male_seg + sil_02 + fem_seg1 + sil_02 + fem_seg2 + sil_05
            voc_p = Path(tmp) / "vocals.wav"
            _write_wav_mono(voc_p, samples, sr)

            cues = [
                SubtitleCue(index=1, start_ms=200, end_ms=1400, text="សួស្តី"),
                SubtitleCue(index=2, start_ms=1600, end_ms=2800, text="អរគុណ"),
                SubtitleCue(index=3, start_ms=3000, end_ms=4500, text="ឈប់សិន"),
                SubtitleCue(index=4, start_ms=3000, end_ms=4500, text="ចាស"),
            ]
            spks = ["Scientist", "Scientist", "Red_Guard_Leader", "Locked_Role"]
            s2a = {
                "Scientist": "male_adult",
                "Red_Guard_Leader": "male_commander",
                "Locked_Role": "male_adult",
            }
            new_spks, new_map = dub_worker.reconcile_cast_with_vocal_pitch(
                cues=cues,
                cue_speakers=spks,
                spk_to_arch=s2a,
                vocals_wav=voc_p,
                locked_speakers={"Locked_Role"},
            )
        # Mixed Scientist bucket keeps male cue #1 as male_adult and splits high-pitch cue #2 to female_warm
        self.assertEqual(new_spks[0], "Scientist")
        self.assertEqual(new_map["Scientist"], "male_adult")
        self.assertEqual(new_spks[1], "Scientist_female")
        self.assertEqual(new_map["Scientist_female"], "female_warm")
        # Unlocked female character mislabeled male_commander flips cleanly to female_warrior
        self.assertEqual(new_map["Red_Guard_Leader"], "female_warrior")
        # User-locked character keeps explicit override untouched
        self.assertEqual(new_map["Locked_Role"], "male_adult")

    def test_estimate_voice_f0_resists_strong_second_harmonic_octave_doubling(self) -> None:
        sr = 24000
        n = int(sr * 0.5)
        two_pi = 2.0 * math.pi
        sig = [
            0.30 * math.sin(two_pi * 120.0 * (i / sr))
            + 0.65 * math.sin(two_pi * 240.0 * (i / sr))
            for i in range(n)
        ]
        f0 = estimate_voice_f0(sig, sr)
        self.assertIsNotNone(f0)
        assert f0 is not None
        self.assertGreaterEqual(f0, 115.0)
        self.assertLessEqual(f0, 125.0)

    def test_build_cast_bank_resolves_candidate_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "voice_bank"
            cand_dir = bank_dir / "candidates"
            cand_dir.mkdir(parents=True)
            cast_dir = Path(tmp) / "work_cast"
            _write_wav_mono(cand_dir / "male_adult__khdv7_human7.wav", _synth_tone(125.0), 24000)
            (cand_dir / "aliases.json").write_text(
                json.dumps({"female_warrior__khdv7_human7.wav": "male_adult__khdv7_human7.wav"}),
                encoding="utf-8",
            )
            model = _StubModel([])
            legacy_arch = "cand:female_warrior__khdv7_human7.wav"
            with patch.object(diarizer, "VOICE_BANK_DIR", bank_dir):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={(legacy_arch, "normal")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            self.assertEqual(len(model.calls), 0)
            wav_path, _ = bank[(legacy_arch, "normal")]
            data, sr = _read_wav_mono(Path(wav_path))
            self.assertLess(estimate_voice_f0(data, sr) or 999.0, 140.0)

            with patch.object(diarizer, "VOICE_BANK_DIR", bank_dir):
                urgent_only_bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={(legacy_arch, "urgent")},
                    cast_dir=Path(tmp) / "work_cast_urgent",
                    trim_fn=lambda wav, _sr: wav,
                )
            self.assertIn((legacy_arch, "urgent"), urgent_only_bank)
            self.assertNotIn((legacy_arch, "normal"), urgent_only_bank)

    def test_master_voice_bank_reuses_anchor_for_urgent_and_reads_manifest_spoken_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "voice_bank"
            bank_dir.mkdir(parents=True)
            cast_dir = Path(tmp) / "work_cast"
            _write_wav_mono(bank_dir / "cast_male_adult__normal.wav", _synth_tone(122.0), 24000)
            (bank_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "archetype": "male_adult",
                                "file": "cast_male_adult__normal.wav",
                                "spoken_text": "ប្រយោគពិត",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            model = _StubModel([])
            with patch.object(diarizer, "VOICE_BANK_DIR", bank_dir):
                bank = build_khmer_cast_bank(
                    model=model,
                    sr=24000,
                    cast_requests={("male_adult", "normal"), ("male_adult", "urgent")},
                    cast_dir=cast_dir,
                    trim_fn=lambda wav, _sr: wav,
                )
            self.assertEqual(len(model.calls), 0)
            norm_path, norm_txt = bank[("male_adult", "normal")]
            urg_path, urg_txt = bank[("male_adult", "urgent")]
            self.assertNotEqual(norm_path, urg_path)
            self.assertEqual(norm_txt, "ប្រយោគពិត")
            self.assertEqual(urg_txt, "ប្រយោគពិត")
            urg_data, urg_sr = _read_wav_mono(Path(urg_path))
            self.assertLess(estimate_voice_f0(urg_data, urg_sr) or 999.0, 150.0)

    def test_resolve_voices_from_original_audio_auto_match_and_clone_actors(self) -> None:
        from srt_utils import SubtitleCue

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            sil = [0.0] * int(0.2 * sr)
            child_seg = _synth_tone(235.0, sr=sr, dur_sec=1.2)
            adult_seg = _synth_tone(132.0, sr=sr, dur_sec=1.2)
            elder_seg = _synth_tone(95.0, sr=sr, dur_sec=1.2)
            fem_seg = _synth_tone(255.0, sr=sr, dur_sec=1.2)
            short_adult_seg = _synth_tone(132.0, sr=sr, dur_sec=0.4)

            samples = (
                sil
                + child_seg
                + sil
                + adult_seg
                + sil
                + elder_seg
                + sil
                + fem_seg
                + sil
                + short_adult_seg
                + sil
            )
            voc_p = root / "vocals.wav"
            _write_wav_mono(voc_p, samples, sr)

            bank_dir = root / "voice_bank"
            cand_dir = bank_dir / "candidates"
            cand_dir.mkdir(parents=True)
            for fn in (
                "male_boy__c1.wav",
                "male_adult__c2.wav",
                "male_elder__c3.wav",
                "female_warm__c4.wav",
                "female_child__c5.wav",
            ):
                _write_wav_mono(cand_dir / fn, _synth_tone(130.0, sr=sr, dur_sec=0.5), sr)
            (cand_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_boy", "local_file": "male_boy__c1.wav", "f0_hz": 230.0, "zcr_hz": 550.0, "age_group": "child", "source_kind": "human"},
                            {"archetype": "male_adult", "local_file": "male_adult__c2.wav", "f0_hz": 135.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "male_elder", "local_file": "male_elder__c3.wav", "f0_hz": 96.0, "zcr_hz": 320.0, "age_group": "elder", "source_kind": "human"},
                            {"archetype": "female_warm", "local_file": "female_warm__c4.wav", "f0_hz": 250.0, "zcr_hz": 600.0, "age_group": "adult", "source_kind": "human"},
                            {"archetype": "female_child", "local_file": "female_child__c5.wav", "f0_hz": 265.0, "zcr_hz": 650.0, "age_group": "child", "source_kind": "human"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            cues = [
                SubtitleCue(index=1, start_ms=200, end_ms=1400, text="កូន"),
                SubtitleCue(index=2, start_ms=1600, end_ms=2800, text="បង"),
                SubtitleCue(index=3, start_ms=3000, end_ms=4200, text="តា"),
                SubtitleCue(index=4, start_ms=4400, end_ms=5600, text="ម៉ាក់"),
                SubtitleCue(index=5, start_ms=5800, end_ms=6200, text="បាទ"),
            ]
            spks = ["Boy_Hero", "Lead_Man", "Grandpa", "Locked_Mom", "Lead_Man"]
            s2a = {
                "Boy_Hero": "auto_match",
                "Lead_Man": "auto_match",
                "Grandpa": "auto_match",
                "Locked_Mom": "cand:female_warm__c4.wav",
            }
            _, matched = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=spks,
                spk_to_arch=s2a,
                vocals_wav=voc_p,
                work_dir=root / "work_match",
                locked_speakers={"Locked_Mom"},
                speaker_ages={"Boy_Hero": 11, "Lead_Man": 38, "Grandpa": 68},
                voice_bank_dir=bank_dir,
            )
            self.assertEqual(matched["Boy_Hero"], "cand:male_boy__c1.wav")
            self.assertEqual(matched["Lead_Man"], "cand:male_adult__c2.wav")
            self.assertEqual(matched["Grandpa"], "cand:male_elder__c3.wav")
            self.assertEqual(matched["Locked_Mom"], "cand:female_warm__c4.wav")
            self.assertEqual(len({matched["Boy_Hero"], matched["Lead_Man"], matched["Grandpa"]}), 3)

            new_spks_clone, cloned_map = dub_worker.resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=spks,
                spk_to_arch={"Boy_Hero": "male_boy", "Lead_Man": "male_adult", "Grandpa": "male_elder", "Locked_Mom": "cand:female_warm__c4.wav"},
                vocals_wav=voc_p,
                work_dir=root / "work_clone",
                locked_speakers={"Locked_Mom"},
                clone_actors=True,
                voice_bank_dir=bank_dir,
            )
            self.assertTrue(cloned_map["Lead_Man"].startswith("ref:"))
            self.assertTrue(cloned_map["Boy_Hero"].startswith("ref:"))
            self.assertEqual(cloned_map["Locked_Mom"], "cand:female_warm__c4.wav")
            ref_samples, _ = _read_wav_mono(Path(cloned_map["Lead_Man"][4:]))
            rms = math.sqrt(sum(x * x for x in ref_samples) / len(ref_samples))
            self.assertGreater(rms, 0.05)
            self.assertLess(rms, 0.16)
            self.assertEqual(new_spks_clone[1], new_spks_clone[4])

    def test_style_region_aware_auto_casting_and_emotion_tiebreak(self) -> None:
        from srt_utils import SubtitleCue

        self.assertEqual(dub_worker.resolve_preferred_style_region("human", "kor"), "korean")
        self.assertEqual(dub_worker.resolve_preferred_style_region("human", "zho"), "chinese")
        self.assertEqual(dub_worker.resolve_preferred_style_region("human", "hin"), "indian")
        self.assertEqual(dub_worker.resolve_preferred_style_region("human", "jpn"), "asian")
        self.assertEqual(dub_worker.resolve_preferred_style_region("human", "eng"), "western")
        self.assertEqual(dub_worker.resolve_preferred_style_region("animation", "kor"), "animation")
        self.assertEqual(dub_worker.resolve_preferred_style_region("human", "auto"), "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 8000
            voc_p = root / "vocals.wav"
            _write_wav_mono(voc_p, _synth_tone(132.0, sr=sr, dur_sec=1.2), sr)
            bank_dir = root / "voice_bank"
            cand_dir = bank_dir / "candidates"
            cand_dir.mkdir(parents=True)
            for fn in (
                "male_adult__west.wav",
                "male_adult__kr.wav",
                "male_adult__cn.wav",
                "male_adult__asian_emo.wav",
            ):
                _write_wav_mono(cand_dir / fn, _synth_tone(132.0, sr=sr, dur_sec=0.5), sr)
            (cand_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "male_adult", "local_file": "male_adult__west.wav", "f0_hz": 132.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human", "style_region": "western"},
                            {"archetype": "male_adult", "local_file": "male_adult__kr.wav", "f0_hz": 132.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human", "style_region": "korean"},
                            {"archetype": "male_adult", "local_file": "male_adult__cn.wav", "f0_hz": 132.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human", "style_region": "chinese"},
                            {"archetype": "male_adult", "local_file": "male_adult__asian_emo.wav", "f0_hz": 132.0, "zcr_hz": 400.0, "age_group": "adult", "source_kind": "human", "style_region": "asian", "emotions": ["urgent", "soft"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cues = [SubtitleCue(1, 0, 1200, "សួស្តី")]
            _, m_kor = dub_worker.resolve_voices_from_original_audio(cues, ["Lead"], {"Lead": "male_adult"}, voc_p, audio_lang="kor", voice_bank_dir=bank_dir)
            _, m_zho = dub_worker.resolve_voices_from_original_audio(cues, ["Lead"], {"Lead": "male_adult"}, voc_p, audio_lang="zho", voice_bank_dir=bank_dir)
            _, m_eng = dub_worker.resolve_voices_from_original_audio(cues, ["Lead"], {"Lead": "male_adult"}, voc_p, audio_lang="eng", voice_bank_dir=bank_dir)
            _, m_auto = dub_worker.resolve_voices_from_original_audio(cues, ["Lead"], {"Lead": "male_adult"}, voc_p, audio_lang="auto", voice_bank_dir=bank_dir)
            self.assertEqual(m_kor["Lead"], "cand:male_adult__kr.wav")
            self.assertEqual(m_zho["Lead"], "cand:male_adult__cn.wav")
            self.assertEqual(m_eng["Lead"], "cand:male_adult__west.wav")
            self.assertEqual(m_auto["Lead"], "cand:male_adult__asian_emo.wav")


if __name__ == "__main__":
    unittest.main()
