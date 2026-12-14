"""Tests for F0 pitch verification and gender-locked cast bank synthesis."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "colab"))

import diarizer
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

        self.assertTrue(is_cue_f0_out_of_gender("male_adult", 215.0))
        self.assertFalse(is_cue_f0_out_of_gender("male_adult", 125.0))
        self.assertTrue(is_cue_f0_out_of_gender("female_warm", 115.0))
        self.assertFalse(is_cue_f0_out_of_gender("male_boy", 220.0))

        chosen, f0 = select_better_take("male_adult", "bad", 215.0, "good", 122.0)
        self.assertEqual((chosen, f0), ("good", 122.0))


if __name__ == "__main__":
    unittest.main()
