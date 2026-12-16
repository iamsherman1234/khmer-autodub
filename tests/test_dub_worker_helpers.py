"""Unit tests for dub_worker GPU acceleration, prompt caching, and in-memory audio fitting."""

import builtins
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))

import dub_worker
from diarizer import _read_wav_mono, _write_wav_mono


def _make_fake_torch(
    *,
    available: bool,
    cc: tuple[int, int] = (8, 0),
    vram_gb: float = 80.0,
    name: str = "NVIDIA A100-SXM4-80GB",
):
    matmul = types.SimpleNamespace(allow_tf32=False)
    cudnn = types.SimpleNamespace(benchmark=False, allow_tf32=False)
    backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=matmul), cudnn=cudnn)
    props = types.SimpleNamespace(name=name, total_memory=int(vram_gb * (1024 ** 3)))
    cuda = types.SimpleNamespace(
        is_available=lambda: available,
        get_device_capability=lambda _idx=0: cc,
        get_device_properties=lambda _idx=0: props,
    )
    prec_calls: list[str] = []

    def set_float32_matmul_precision(val: str) -> None:
        prec_calls.append(val)

    return types.SimpleNamespace(
        cuda=cuda,
        backends=backends,
        set_float32_matmul_precision=set_float32_matmul_precision,
        _prec_calls=prec_calls,
    )


class TestDubWorkerHelpers(unittest.TestCase):
    def test_configure_cuda_acceleration_by_gpu_capability(self) -> None:
        a100_torch = _make_fake_torch(available=True, cc=(8, 0), vram_gb=79.25)
        cfg = dub_worker.configure_cuda_acceleration(a100_torch, optimize_arg=None)
        self.assertTrue(cfg["tf32"])
        self.assertTrue(cfg["optimize"])
        self.assertEqual(cfg["major"], 8)
        self.assertTrue(a100_torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(a100_torch.backends.cudnn.allow_tf32)
        self.assertTrue(a100_torch.backends.cudnn.benchmark)
        self.assertEqual(a100_torch._prec_calls, ["high"])

        cfg_no_opt = dub_worker.configure_cuda_acceleration(a100_torch, optimize_arg=False)
        self.assertTrue(cfg_no_opt["tf32"])
        self.assertFalse(cfg_no_opt["optimize"])

        t4_torch = _make_fake_torch(available=True, cc=(7, 5), vram_gb=15.0, name="Tesla T4")
        cfg_t4 = dub_worker.configure_cuda_acceleration(t4_torch, optimize_arg=None)
        self.assertFalse(cfg_t4["tf32"])
        self.assertFalse(cfg_t4["optimize"])
        self.assertTrue(t4_torch.backends.cudnn.benchmark)
        self.assertEqual(t4_torch._prec_calls, [])

        cfg_t4_forced = dub_worker.configure_cuda_acceleration(t4_torch, optimize_arg=True)
        self.assertTrue(cfg_t4_forced["optimize"])

        cpu_torch = _make_fake_torch(available=False)
        cfg_cpu = dub_worker.configure_cuda_acceleration(cpu_torch, optimize_arg=None)
        self.assertFalse(cfg_cpu["tf32"])
        self.assertFalse(cfg_cpu["optimize"])

    def test_voxcpm_speaker_cache_reuses_prompt_cache_and_falls_back(self) -> None:
        build_calls: list[str] = []
        gen_calls: list[tuple[str, str, float, int]] = []

        class _FakeTensor:
            def __init__(self, vals: list[float]) -> None:
                self._vals = vals

            def __iter__(self):
                return iter(self._vals)

        class _FakeTTSModel:
            def build_prompt_cache(self, *, reference_wav_path: str):
                build_calls.append(reference_wav_path)
                return {"mode": "reference", "ref": reference_wav_path}

            def generate_with_prompt_cache(
                self,
                *,
                target_text: str,
                prompt_cache: dict,
                cfg_value: float,
                inference_timesteps: int,
                **_kwargs,
            ):
                gen_calls.append((target_text, prompt_cache["ref"], cfg_value, inference_timesteps))
                return _FakeTensor([0.1, 0.2]), None, None

        model_with_cache = types.SimpleNamespace(
            tts_model=_FakeTTSModel(),
            generate=lambda **_kw: (_ for _ in ()).throw(AssertionError("should use prompt_cache")),
        )
        cache = dub_worker.VoxCPMSpeakerCache(model_with_cache)
        out1 = cache.generate(text="សួស្តី\nបង", reference_wav_path="/tmp/a.wav", inference_timesteps=8)
        out2 = cache.generate(text="សុខសប្បាយទេ", reference_wav_path="/tmp/a.wav", inference_timesteps=8)
        out3 = cache.generate(text="បាទ", reference_wav_path="/tmp/b.wav", cfg_value=2.4, inference_timesteps=6)

        self.assertEqual(build_calls, ["/tmp/a.wav", "/tmp/b.wav"])
        self.assertEqual(
            gen_calls,
            [
                ("សួស្តី បង", "/tmp/a.wav", 2.0, 8),
                ("សុខសប្បាយទេ", "/tmp/a.wav", 2.0, 8),
                ("បាទ", "/tmp/b.wav", 2.4, 6),
            ],
        )
        self.assertEqual([round(x, 2) for x in out1], [0.1, 0.2])
        self.assertEqual(len(out2), 2)
        self.assertEqual(len(out3), 2)

        fallback_calls: list[dict] = []

        class _BasicModel:
            def generate(self, **kwargs):
                fallback_calls.append(kwargs)
                return [0.3, 0.4]

        basic_cache = dub_worker.VoxCPMSpeakerCache(_BasicModel())
        out_fb = basic_cache.generate(text="hello", reference_wav_path="/tmp/c.wav", inference_timesteps=8)
        self.assertEqual(fallback_calls, [{"text": "hello", "cfg_value": 2.0, "inference_timesteps": 8, "reference_wav_path": "/tmp/c.wav"}])
        self.assertEqual([round(x, 2) for x in out_fb], [0.3, 0.4])

    def test_fit_cue_audio_array_skips_raw_write_unless_atempo_needed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_p = root / "cue_0001_raw.wav"
            fit_p = root / "cue_0001_fit.wav"
            sr = 1000
            samples_fit = [0.5] * 900  # 900ms inside 1000ms window -> no ffmpeg, no raw file
            with patch("dub_worker.run_cmd") as mock_cmd:
                res = dub_worker.fit_cue_audio_array(
                    samples_fit,
                    sr=sr,
                    window_ms=1000,
                    fit_path=fit_p,
                    raw_path=raw_p,
                )
            mock_cmd.assert_not_called()
            self.assertFalse(raw_p.exists())
            self.assertTrue(fit_p.exists())
            self.assertEqual(len(res), 900)

            # 1015ms on 1000ms window (ratio 1.015 <= 1.02) -> caps/fades in memory without ffmpeg
            samples_cap = [0.5] * 1015
            with patch("dub_worker.run_cmd") as mock_cmd:
                capped = dub_worker.fit_cue_audio_array(
                    samples_cap,
                    sr=sr,
                    window_ms=1000,
                    fit_path=fit_p,
                    raw_path=raw_p,
                )
            mock_cmd.assert_not_called()
            self.assertEqual(len(capped), 1000)
            self.assertAlmostEqual(capped[-1], 0.0, places=4)

            # 1400ms on 1000ms window (ratio 1.40 > 1.02) -> writes raw_p and invokes ffmpeg atempo
            raw_slow = root / "cue_0002_raw.wav"
            fit_slow = root / "cue_0002_fit.wav"
            seen_cmds: list[list[str]] = []

            def fake_run_cmd(cmd):
                seen_cmds.append(cmd)
                _write_wav_mono(fit_slow, [0.4] * 1000, sr)

            with patch("dub_worker.run_cmd", side_effect=fake_run_cmd):
                sped = dub_worker.fit_cue_audio_array(
                    [0.4] * 1400,
                    sr=sr,
                    window_ms=1000,
                    fit_path=fit_slow,
                    raw_path=raw_slow,
                )
            self.assertTrue(raw_slow.exists())
            self.assertEqual(len(seen_cmds), 1)
            self.assertIn("atempo=1.4000", seen_cmds[0])
            loaded, loaded_sr = _read_wav_mono(fit_slow)
            self.assertEqual(loaded_sr, sr)
            self.assertEqual(len(loaded), 1000)
            self.assertEqual(len(sped), 1000)

    def test_ensure_deps_prefers_uv_and_demucs_chunk_scales_by_vram(self) -> None:
        a100_torch = _make_fake_torch(available=True, cc=(8, 0), vram_gb=80.0)
        t4_torch = _make_fake_torch(available=True, cc=(7, 5), vram_gb=15.0)
        with patch.dict(sys.modules, {"torch": a100_torch}):
            self.assertEqual(dub_worker._default_demucs_chunk_sec(), 1800)
        with patch.dict(sys.modules, {"torch": t4_torch}):
            self.assertEqual(dub_worker._default_demucs_chunk_sec(), 600)

        seen_uv: list[list[str]] = []

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name in {"voxcpm", "soundfile"}:
                return types.SimpleNamespace()
            if name == "demucs":
                raise ImportError("missing demucs")
            return real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=fake_import),
            patch("dub_worker.shutil.which", return_value="/usr/local/bin/uv"),
            patch(
                "dub_worker.subprocess.run",
                side_effect=lambda cmd, **_kw: seen_uv.append(cmd) or subprocess.CompletedProcess(cmd, 0),
            ),
            patch("dub_worker.subprocess.check_call", side_effect=AssertionError("should not fall back to pip")),
        ):
            dub_worker.ensure_deps(need_demucs=True)
        self.assertEqual(seen_uv, [["/usr/local/bin/uv", "pip", "install", "--system", "demucs"]])


if __name__ == "__main__":
    unittest.main()
