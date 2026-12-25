"""Unit tests for pure KHDiamond VoxCPM2 LoRA training, direct references, and AutoDub LoRA wiring."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
TRAINING_DIR = ROOT_DIR / "training"
for p in (str(SRC_DIR), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import harvest_khdiamond_pure as hkp  # noqa: E402
import prepare_voxcpm_khmer_dataset as pvds  # noqa: E402
import push_and_train_voxcpm_colab as ptc  # noqa: E402
import remote_train_voxcpm as rtv  # noqa: E402
import vps_run_colab as vrc  # noqa: E402


class TestVoxCPMTrainingPipeline(unittest.TestCase):
    def test_pure_dataset_text_hygiene(self) -> None:
        cleaned, reason = pvds.clean_and_validate_khmer_text("បងយល់ហើយ អូនកុំបារម្ភអី!")
        self.assertEqual(reason, "ok")
        self.assertIsNotNone(cleaned)

        bad_lat, r_lat = pvds.clean_and_validate_khmer_text("Hello បងយល់ហើយ")
        self.assertIsNone(bad_lat)
        self.assertEqual(r_lat, "contains_latin")

        norm_num, r_num = pvds.clean_and_validate_khmer_text("ម៉ោង 12 ហើយ")
        self.assertIsNotNone(norm_num)
        self.assertEqual(r_num, "ok")
        self.assertNotIn("12", norm_num or "")

        bad_music, r_mus = pvds.clean_and_validate_khmer_text("♪ បទភ្លេង ♪")
        self.assertIsNone(bad_music)
        self.assertEqual(r_mus, "music_marker")

    def test_pure_dataset_wavlm_cluster_ref_pairing_and_no_leak(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_khd_pure_") as td:
            root = Path(td)
            pure_root = root / "khd_pure"
            movie_dir = pure_root / "ironman3"
            clips_dir = movie_dir / "clips_16k"
            clips_dir.mkdir(parents=True)
            texts = [
                "បងយល់ហើយ អូនកុំបារម្ភអី ពួកយើងនឹងដោះស្រាយរឿងនេះ។",
                "តើឯងចង់ទៅជាមួយខ្ញុំឥឡូវនេះឬទេ សូមប្រាប់មក។",
                "អរគុណច្រើនណាស់ ដែលបានជួយខ្ញុំក្នុងពេលលំបាកនេះ។",
                "កុំភ័យអី ខ្ញុំនៅទីនេះការពារឯងជានិច្ច មិនទៅណាទេ។",
            ]
            segs = []
            for i in range(32):
                fn = f"im3_{i:04d}.wav"
                spk = f"ironman3_spk_{i // 8}"  # 4 distinct WavLM actors, 8 clips each
                pvds._make_sine_wav(clips_dir / fn, 120.0 + (i // 8) * 40.0, 2.5 + (i % 3) * 0.4)
                segs.append(
                    {
                        "clip_16k": fn,
                        "speaker_cluster_id": spk,
                        "snr_db": 22.0,
                        "speech_ratio": 0.80,
                        "f0_hz": 120.0 + (i // 8) * 40.0,
                        "clean_km": texts[i % len(texts)],
                        "kept": True,
                    }
                )
            (movie_dir / "segments_transcribed.json").write_text(
                json.dumps({"slug": "ironman3", "kind": "human", "segments": segs}, ensure_ascii=False),
                encoding="utf-8",
            )
            stats = pvds.build_dataset(
                khd_dirs=[],
                khd_pure_root=pure_root,
                vb_dir=None,
                out_dir=root / "out",
                package_tar=True,
            )
            self.assertEqual(stats["sample_rate"], 16000)
            self.assertEqual(stats["out_sample_rate"], 48000)
            self.assertEqual(list(stats["source_counts"].keys()), ["khdiamond_pure"])
            self.assertGreater(stats["train_count"], 0)
            self.assertGreater(stats["val_count"], 0)
            train_rows = [json.loads(l) for l in (root / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            val_rows = [json.loads(l) for l in (root / "out" / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            all_rows = train_rows + val_rows
            self.assertTrue(all(r["ref_audio"] is None or r["ref_audio"].startswith("clips/") for r in all_rows))
            self.assertTrue(any(r["ref_audio"] is None for r in all_rows))
            self.assertTrue(any(r["ref_audio"] is not None for r in all_rows))

    def test_gpu_ranking_and_r64_hparams(self) -> None:
        self.assertEqual(
            ptc.pick_best_browser_gpu(
                {
                    "acc11": [{"endpoint": "l4", "accelerator": "L4"}],
                    "acc12": [{"endpoint": "a100", "accelerator": "A100"}],
                }
            ),
            ("acc12", {"endpoint": "a100", "accelerator": "A100"}),
        )
        self.assertEqual(
            ptc.pick_best_browser_gpu(
                {
                    "acc11": [{"endpoint": "a100", "accelerator": "A100"}],
                    "pro_chumlayan": [{"endpoint": "g4", "accelerator": "G4"}],
                }
            ),
            ("pro_chumlayan", {"endpoint": "g4", "accelerator": "G4"}),
        )
        self.assertIsNone(ptc.pick_best_browser_gpu({"acc4": [{"endpoint": "t4", "accelerator": "T4"}]}))

        hp_g4 = rtv.compute_gpu_hparams(94.9, 600)
        hp_a80 = rtv.compute_gpu_hparams(79.2, 600)
        hp_a40 = rtv.compute_gpu_hparams(39.6, 600)
        hp_l4 = rtv.compute_gpu_hparams(22.5, 600)
        self.assertEqual(hp_g4["batch_size"], 8)
        self.assertEqual(hp_g4["grad_accum_steps"], 2)
        self.assertEqual(hp_g4["max_batch_tokens"], 20480)
        self.assertEqual(hp_a80["batch_size"], 4)
        self.assertEqual(hp_a40["batch_size"], 2)
        self.assertEqual(hp_l4["batch_size"], 1)
        cfg = rtv.build_lora_yaml(
            pretrained_path="/tmp/m",
            train_manifest="/tmp/t.jsonl",
            val_manifest="/tmp/v.jsonl",
            save_path="/tmp/s",
            hp=hp_g4,
        )
        self.assertEqual(cfg["sample_rate"], 16000)
        self.assertEqual(cfg["out_sample_rate"], 48000)
        self.assertEqual(cfg["lora"]["r"], 64)
        self.assertEqual(cfg["lora"]["alpha"], 64)

    def test_harvest_remote_worker_syntax_and_line_parser(self) -> None:
        compile(hkp.REMOTE_WORKER_SOURCE, "remote_khd_pure_worker.py", "exec")
        parsed = hkp._parse_indexed_lines("[1] សួស្តី\n[2] [SKIP]")
        self.assertEqual(parsed, {1: "សួស្តី", 2: "[SKIP]"})

    def test_vps_lora_resolution_and_digest_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_lora_dir_") as td:
            ld = Path(td)
            (ld / "lora_config.json").write_text('{"lora_config":{"r":64,"alpha":64}}', encoding="utf-8")
            (ld / "lora_weights.safetensors").write_bytes(b"0" * 2048)

            resolved = vrc.resolve_active_lora_dir(str(ld), no_lora=False)
            self.assertEqual(resolved, ld)
            self.assertIsNone(vrc.resolve_active_lora_dir(str(ld), no_lora=True))

            fp_lora = vrc.compute_lora_fingerprint(ld)
            fp_base = vrc.compute_lora_fingerprint(None)
            self.assertNotEqual(fp_lora, fp_base)

            d_base = vrc.compute_dub_cache_digest(
                vid_digest="abc",
                cast_mode_tag="llm-cast",
                steps=8,
                bed_volume=1.3,
                separate=True,
                resolved_profile="human",
                global_total_cues=100,
                plan_obj_full=None,
                lora_fingerprint=fp_base,
            )
            d_lora = vrc.compute_dub_cache_digest(
                vid_digest="abc",
                cast_mode_tag="llm-cast",
                steps=8,
                bed_volume=1.3,
                separate=True,
                resolved_profile="human",
                global_total_cues=100,
                plan_obj_full=None,
                lora_fingerprint=fp_lora,
            )
            self.assertNotEqual(d_base, d_lora)

    def test_real_emotion_ref_lookup_and_bundle_and_enable_proj(self) -> None:
        import tarfile

        colab_dir = str(ROOT_DIR / "colab")
        if colab_dir not in sys.path:
            sys.path.insert(0, colab_dir)
        import diarizer  # noqa: E402

        with tempfile.TemporaryDirectory(prefix="test_emo_vb_") as td:
            bank = Path(td)
            cand_dir = bank / "candidates"
            emo_dir = cand_dir / "emotions"
            emo_dir.mkdir(parents=True)
            (cand_dir / "male_commander__khddir_chineseb1.wav").write_bytes(b"RIFF" + b"0" * 2048)
            emo_wav = emo_dir / "male_commander__khddir_chineseb1__angry.wav"
            emo_wav.write_bytes(b"RIFF" + b"1" * 2048)
            (cand_dir / "manifest.json").write_text('{"voices":[]}', encoding="utf-8")

            hit = diarizer.resolve_real_candidate_emotion_wav("male_commander__khddir_chineseb1.wav", "angry", bank)
            self.assertEqual(hit, emo_wav)
            fb_hit = diarizer.resolve_real_candidate_emotion_wav("male_commander__khddir_chineseb1.wav", "shout", bank)
            self.assertEqual(fb_hit, emo_wav)
            self.assertIsNone(diarizer.resolve_real_candidate_emotion_wav("male_commander__khddir_chineseb1.wav", "normal", bank))

            bundle = vrc.build_voice_bank_bundle(bank, bank, bank / "cache")
            self.assertIsNotNone(bundle)
            assert bundle is not None
            with tarfile.open(bundle, "r") as tf:
                names = set(tf.getnames())
            self.assertIn("candidates/emotions/male_commander__khddir_chineseb1__angry.wav", names)

        hp = rtv.compute_gpu_hparams(94.9, 1000)
        cfg_proj = rtv.build_lora_yaml(
            pretrained_path="/tmp/m",
            train_manifest="/tmp/t.jsonl",
            val_manifest="/tmp/v.jsonl",
            save_path="/tmp/s",
            hp=hp,
            enable_proj=True,
        )
        self.assertTrue(cfg_proj["lora"]["enable_proj"])

    def test_resume_consistency_check_and_batch_lock(self) -> None:
        # 1. Explicit batch_size + grad_accum_steps lock overrides GPU tier defaults
        hp_g4 = rtv.compute_gpu_hparams(94.9, 3817)
        hp_locked = rtv.apply_step_overrides(
            hp_g4,
            360,
            lr=5e-5,
            schedule_steps=360,
            valid_interval=30,
            batch_size=1,
            grad_accum_steps=16,
        )
        self.assertEqual(hp_locked["batch_size"], 1)
        self.assertEqual(hp_locked["grad_accum_steps"], 16)
        self.assertEqual(hp_locked["effective_batch_size"], 16)

        # 2. Cosine resume LR matches HF schedule
        self.assertAlmostEqual(ptc.expected_resume_lr(5e-5, 120, 30, 360), 4.137e-5, delta=1e-6)
        self.assertAlmostEqual(ptc.expected_resume_lr(5e-5, 240, 30, 360), 1.460e-5, delta=1e-6)

        # 3. parse_first_train_lr handles decimal and scientific notation
        self.assertEqual(
            ptc.parse_first_train_lr("[train] step 240: loss/diff: 0.91, lr: 0.000014, epoch: 1.006\n"),
            (240, 0.000014),
        )
        self.assertEqual(
            ptc.parse_first_train_lr("[train] step 120: loss/diff: 1.21, lr: 4.1e-05, grad_norm: 0.12\n"),
            (120, 4.1e-5),
        )

        # 4. validate_resume_consistency falls back to sibling training_summary.json and catches drift
        with tempfile.TemporaryDirectory(prefix="test_resume_check_") as td:
            chunk = Path(td)
            latest = chunk / "latest_state"
            latest.mkdir()
            (chunk / "training_summary.json").write_text(
                json.dumps(
                    {
                        "hparams": {
                            "batch_size": 1,
                            "grad_accum_steps": 16,
                            "effective_batch_size": 16,
                            "learning_rate": 5e-5,
                            "max_steps": 360,
                            "warmup_steps": 30,
                        }
                    }
                ),
                encoding="utf-8",
            )
            ok = ptc.validate_resume_consistency(latest, 240, lr=5e-5, schedule_steps=360)
            self.assertEqual(ok["batch_size"], 1)
            self.assertEqual(ok["grad_accum_steps"], 16)
            self.assertAlmostEqual(ok["expected_lr"], 1.460e-5, delta=1e-6)

            for kwargs in (
                {"batch_size": 2},
                {"grad_accum_steps": 8},
                {"lr": 2e-5},
                {"schedule_steps": 480},
            ):
                with self.assertRaises(ValueError):
                    ptc.validate_resume_consistency(latest, 240, **kwargs)

    def test_resume_state_checkpoint_and_schedule_steps(self) -> None:
        import tarfile

        with tempfile.TemporaryDirectory(prefix="test_resume_state_") as td:
            root = Path(td)
            res_dir = root / "resume_src"
            res_dir.mkdir()
            (res_dir / "lora_weights.safetensors").write_bytes(b"W" * 128)
            (res_dir / "lora_config.json").write_text(
                json.dumps({"lora_config": {"r": 64, "alpha": 64, "enable_proj": True}}),
                encoding="utf-8",
            )
            (res_dir / "optimizer.pth").write_bytes(b"OPT" * 32)
            (res_dir / "scheduler.pth").write_bytes(b"SCHED" * 16)
            (res_dir / "training_state.json").write_text('{"step": 120}', encoding="utf-8")

            # 1. Valid resume seeds all 5 files and returns step 120
            run_dir = root / "run"
            step = rtv.seed_resume_state_checkpoint(res_dir, run_dir, lora_r=64, lora_alpha=64, enable_proj=True)
            self.assertEqual(step, 120)
            latest = run_dir / "latest"
            for fname in rtv.RESUME_REQUIRED_FILES:
                self.assertTrue((latest / fname).is_file(), f"Missing {fname} in seeded latest/")

            # 2. Missing optimizer.pth raises RuntimeError
            bad_missing = root / "missing_opt"
            bad_missing.mkdir()
            for fname in rtv.RESUME_REQUIRED_FILES:
                if fname != "optimizer.pth":
                    (bad_missing / fname).write_bytes((res_dir / fname).read_bytes())
            with self.assertRaises(RuntimeError):
                rtv.seed_resume_state_checkpoint(bad_missing, root / "run_bad1", lora_r=64, lora_alpha=64, enable_proj=True)

            # 3. Config mismatch raises RuntimeError
            with self.assertRaises(RuntimeError):
                rtv.seed_resume_state_checkpoint(res_dir, root / "run_bad2", lora_r=32, lora_alpha=64, enable_proj=True)
            with self.assertRaises(RuntimeError):
                rtv.seed_resume_state_checkpoint(res_dir, root / "run_bad3", lora_r=64, lora_alpha=64, enable_proj=False)

            # 4. apply_step_overrides supports schedule_steps + valid_interval while keeping old behavior intact
            hp = rtv.apply_step_overrides(
                rtv.compute_gpu_hparams(15.0, 3817),
                240,
                lr=5e-5,
                schedule_steps=360,
                valid_interval=30,
            )
            self.assertEqual(hp["num_iters"], 240)
            self.assertEqual(hp["max_steps"], 360)
            self.assertEqual(hp["warmup_steps"], 30)
            self.assertEqual(hp["valid_interval"], 30)
            self.assertEqual(hp["save_interval"], 30)
            self.assertEqual(hp["log_interval"], 10)
            self.assertEqual(hp["learning_rate"], 5e-5)

            # 5. select_best_checkpoint strips optimizer.pth/scheduler.pth from best_lora/
            step_dir = run_dir / "step_0000120"
            step_dir.mkdir()
            for fname in rtv.RESUME_REQUIRED_FILES:
                (step_dir / fname).write_bytes((res_dir / fname).read_bytes())
            best_out = root / "best_lora"
            rtv.select_best_checkpoint(run_dir, best_out)
            self.assertTrue((best_out / "lora_weights.safetensors").is_file())
            self.assertFalse((best_out / "optimizer.pth").exists())
            self.assertFalse((best_out / "scheduler.pth").exists())

            # 6. _write_and_pack_outputs includes latest_state/ when provided
            out_tar = root / "out_resume.tar.gz"
            rtv._write_and_pack_outputs(
                out_tar,
                best_out,
                {"resumed_from_step": 0},
                run_dir,
                root / "ab_eval",
                work_root=root,
                latest_state=latest,
            )
            with tarfile.open(out_tar, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("best_lora/lora_weights.safetensors", names)
            self.assertNotIn("best_lora/optimizer.pth", names)
            self.assertIn("latest_state/optimizer.pth", names)
            self.assertIn("latest_state/scheduler.pth", names)
            self.assertIn("latest_state/training_state.json", names)

    def test_seed_init_lora_checkpoint_and_lr_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_init_lora_") as td:
            root = Path(td)
            init_dir = root / "v3"
            run_dir = root / "run"
            init_dir.mkdir()
            (init_dir / "lora_weights.safetensors").write_bytes(b"W" * 128)
            (init_dir / "lora_config.json").write_text(
                json.dumps({"lora_config": {"r": 64, "alpha": 64, "enable_proj": True}}),
                encoding="utf-8",
            )
            (init_dir / "optimizer.pth").write_bytes(b"OPT")
            (init_dir / "training_state.json").write_text('{"step": 200}', encoding="utf-8")

            ok = rtv.seed_init_lora_checkpoint(init_dir, run_dir, lora_r=64, lora_alpha=64, enable_proj=True)
            self.assertTrue(ok)
            latest = run_dir / "latest"
            self.assertTrue((latest / "lora_weights.safetensors").is_file())
            self.assertTrue((latest / "lora_config.json").is_file())
            self.assertFalse((latest / "optimizer.pth").exists())
            self.assertFalse((latest / "scheduler.pth").exists())
            self.assertFalse((latest / "training_state.json").exists())

            bad = rtv.seed_init_lora_checkpoint(init_dir, root / "run2", lora_r=32, lora_alpha=64, enable_proj=True)
            self.assertFalse(bad)
            self.assertFalse((root / "run2" / "latest").exists())

            bad_proj = rtv.seed_init_lora_checkpoint(init_dir, root / "run3", lora_r=64, lora_alpha=64, enable_proj=False)
            self.assertFalse(bad_proj)

            hp_t4 = rtv.compute_gpu_hparams(15.0, 1200)
            hp_t4["learning_rate"] = 2.5e-5
            cfg = rtv.build_lora_yaml(
                pretrained_path="/tmp/m",
                train_manifest="/tmp/t.jsonl",
                val_manifest="/tmp/v.jsonl",
                save_path="/tmp/s",
                hp=hp_t4,
                enable_proj=True,
            )
            self.assertEqual(cfg["learning_rate"], 2.5e-5)
            self.assertEqual(cfg["batch_size"], 1)
            self.assertEqual(cfg["grad_accum_steps"], 16)
            self.assertEqual(cfg["num_workers"], 0)
            self.assertEqual(cfg["preprocessing_num_workers"], 1)
            self.assertEqual(hp_t4["max_batch_tokens"], 2560)

    def test_embeddings_schema_merge_and_full_coverage(self) -> None:
        import base64
        import struct

        colab_dir = str(ROOT_DIR / "colab")
        if colab_dir not in sys.path:
            sys.path.insert(0, colab_dir)
        import diarizer  # noqa: E402

        fake_b64 = base64.b64encode(struct.pack("<512e", *([1.0 / (512.0 ** 0.5)] * 512))).decode("ascii")
        with tempfile.TemporaryDirectory(prefix="test_emb_merge_") as td:
            bdir = Path(td)
            cdir = bdir / "candidates"
            cdir.mkdir(parents=True)
            (cdir / "embeddings.json").write_text(
                json.dumps(
                    {
                        "model": "microsoft/wavlm-base-plus-sv",
                        "dim": 512,
                        "dtype": "float16_le_b64",
                        "embeddings": {"a.wav": fake_b64},
                        "vectors": {"b.wav": fake_b64},
                    }
                ),
                encoding="utf-8",
            )
            loaded = diarizer.load_candidate_embeddings(bdir)
            self.assertEqual(set(loaded.keys()), {"a.wav", "b.wav"})
            self.assertEqual(len(loaded["a.wav"]), 512)
            self.assertEqual(len(loaded["b.wav"]), 512)

        for script_name in ("harvest_khdiamond_pure.py", "harvest_khdiamond_g4_blitz.py"):
            src = (TRAINING_DIR / script_name).read_text(encoding="utf-8")
            self.assertIn('embs_doc["embeddings"][dst_name]', src)
            self.assertNotIn('embs_doc["vectors"][dst_name]', src)

        real_bank = ROOT_DIR / "colab" / "voice_bank"
        real_emb_p = real_bank / "candidates" / "embeddings.json"
        if real_emb_p.is_file():
            doc = json.loads(real_emb_p.read_text(encoding="utf-8"))
            self.assertNotIn("vectors", doc)
            wav_names = {p.name for p in (real_bank / "candidates").glob("*.wav")}
            emb_names = set(doc.get("embeddings", {}).keys())
            self.assertEqual(wav_names - emb_names, set())

    def test_colab_config_args_isolation(self) -> None:
        from colab_pool import colab_config_args

        self.assertEqual(
            colab_config_args({"COLAB_CLI_CONFIG_PATH": "/tmp/x/sessions.json"}),
            ["--config", "/tmp/x/sessions.json"],
        )

    def test_separate_subprocess_ab_eval_and_pre_ab_packaging_and_override_steps(self) -> None:
        import tarfile
        from unittest.mock import patch

        # 1. override_steps=60 uses fine-grained 15-step val/save cadence
        hp_60 = rtv.apply_step_overrides(rtv.compute_gpu_hparams(15.0, 1079), 60, lr=2.0e-5)
        self.assertEqual(hp_60["num_iters"], 60)
        self.assertEqual(hp_60["save_interval"], 15)
        self.assertEqual(hp_60["valid_interval"], 15)
        self.assertEqual(hp_60["log_interval"], 10)
        self.assertEqual(hp_60["learning_rate"], 2.0e-5)

        # 2. run_ab_eval launches two separate subprocesses (base then lora)
        calls: list[tuple[str, str | None]] = []

        def _fake_single(base_p, lora_p, label, vb_d, ab_d):
            calls.append((label, lora_p))
            return {"load_s": 1.0, "sr": 48000, "items": []}

        with tempfile.TemporaryDirectory(prefix="test_ab_pack_") as td:
            root = Path(td)
            best = root / "best_lora"
            best.mkdir()
            (best / "lora_weights.safetensors").write_bytes(b"W" * 64)
            run_d = root / "run"
            run_d.mkdir()
            ab_d = root / "ab_eval"
            with patch.object(rtv, "_run_ab_eval_single", side_effect=_fake_single):
                ab = rtv.run_ab_eval("/tmp/base", best, root / "vb", ab_d)
            self.assertEqual(calls, [("base", None), ("lora", str(best))])
            self.assertIn("base", ab)
            self.assertIn("lora", ab)

            # 3. _write_and_pack_outputs writes summary + best_lora even before ab_eval exists
            out_tar = root / "out.tar.gz"
            rtv._write_and_pack_outputs(out_tar, best, {"load_verify": {"loaded": 392, "skipped": 0}}, run_d, ab_d, work_root=root)
            self.assertTrue(out_tar.is_file())
            with tarfile.open(out_tar, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("best_lora/lora_weights.safetensors", names)
            self.assertIn("training_summary.json", names)

        # 4. Source guard: main() packs outputs before try/except run_ab_eval()
        src = (TRAINING_DIR / "remote_train_voxcpm.py").read_text(encoding="utf-8")
        compile(src, "remote_train_voxcpm.py", "exec")
        main_src = src.split("def main() -> None:", 1)[1]
        pre_pack_idx = main_src.index("_write_and_pack_outputs(")
        ab_idx = main_src.index("run_ab_eval(")
        self.assertLess(pre_pack_idx, ab_idx)
        self.assertIn("except Exception as exc:", main_src[max(0, ab_idx - 100):ab_idx + 200])
        ptc_src = (TRAINING_DIR / "push_and_train_voxcpm_colab.py").read_text(encoding="utf-8")
        compile(ptc_src, "push_and_train_voxcpm_colab.py", "exec")
        self.assertIn("SALVAGE_READY:", ptc_src)

    def test_parse_val_loss_events(self) -> None:
        import push_and_train_voxcpm_colab as ptc

        sample = (
            "[train] step 40: loss/diff: 1.007038\n"
            "[val] step 50: loss/total: 1.014505, loss/diff: 0.970475, loss/stop: 0.044030\n"
            "[val] step 100: loss/total: 1.000921, loss/diff: 0.975749, loss/stop: 0.025172\n"
        )
        self.assertEqual(ptc.parse_val_loss_events(sample), [(50, 1.014505), (100, 1.000921)])
        self.assertEqual(ptc.parse_val_loss_events("no val lines here"), [])

    def test_bootstrap_compiles_and_ckpt_forward_matches_grads(self) -> None:
        import ast

        src = (TRAINING_DIR / "remote_train_voxcpm.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        bs = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "tf32_bootstrap" for t in node.targets):
                bs = ast.literal_eval(node.value)
                break
        self.assertIsNotNone(bs)
        assert bs is not None
        compile(bs, "tf32_bootstrap.py", "exec")
        self.assertIn("_ckpt_mcpm_fwd", bs)
        self.assertIn("use_reentrant=False", bs)

        try:
            import torch
            import torch.nn as nn
            from torch.utils.checkpoint import checkpoint as grad_ckpt
        except ImportError:
            self.skipTest("torch not installed locally")

        class _LoRALayer(nn.Module):
            def __init__(self, d: int = 8, r: int = 2) -> None:
                super().__init__()
                self.base = nn.Linear(d, d, bias=False)
                self.base.weight.requires_grad = False
                self.lora_A = nn.Parameter(torch.randn(r, d) * 0.1)
                self.lora_B = nn.Parameter(torch.randn(d, r) * 0.1)

            def forward(self, x, pos_emb, is_causal):
                h = self.base(x) + (x @ self.lora_A.t()) @ self.lora_B.t()
                return torch.tanh(h), (h, h)

        class _MockMiniCPM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.rope_emb = None
                self.layers = nn.ModuleList([_LoRALayer() for _ in range(3)])
                self.norm = nn.Identity()

            def forward_ref(self, x):
                h = x
                caches = []
                for layer in self.layers:
                    h, c = layer(h, None, True)
                    caches.append(c)
                return self.norm(h), caches

            def forward_ckpt(self, x):
                h = x
                for layer in self.layers:
                    def _run(inp, _l=layer):
                        out, _ = _l(inp, None, True)
                        return out
                    h = grad_ckpt(_run, h, use_reentrant=False)
                return self.norm(h), []

        torch.manual_seed(0)
        m1 = _MockMiniCPM()
        m2 = _MockMiniCPM()
        m2.load_state_dict(m1.state_dict())
        x = torch.randn(1, 5, 8, requires_grad=False)
        y1, c1 = m1.forward_ref(x)
        y2, c2 = m2.forward_ckpt(x)
        self.assertEqual(len(c1), 3)
        self.assertEqual(len(c2), 0)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-6))
        y1.sum().backward()
        y2.sum().backward()
        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            if p1.requires_grad:
                self.assertEqual(n1, n2)
                self.assertIsNotNone(p2.grad)
                self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-6), f"Grad mismatch on {n1}")

    def test_dub_worker_loads_lora_config_and_frees_memory_on_fallback(self) -> None:
        import dataclasses
        import types
        from unittest.mock import patch

        colab_dir = str(ROOT_DIR / "colab")
        if colab_dir not in sys.path:
            sys.path.insert(0, colab_dir)
        import dub_worker  # noqa: E402

        @dataclasses.dataclass
        class _FakeLoRAConfig:
            enable_lm: bool = False
            enable_dit: bool = False
            enable_proj: bool = False
            r: int = 8
            alpha: int = 16
            dropout: float = 0.0

        fake_mod = types.SimpleNamespace(LoRAConfig=_FakeLoRAConfig)

        with tempfile.TemporaryDirectory(prefix="test_lora_cfg_") as td:
            ld = Path(td)
            (ld / "lora_config.json").write_text(
                json.dumps(
                    {
                        "base_model": "ravuthz/VoxCPM2-khmer",
                        "lora_config": {
                            "enable_lm": True,
                            "enable_dit": True,
                            "enable_proj": True,
                            "r": 64,
                            "alpha": 64,
                            "dropout": 0.05,
                            "unknown_future_field": 123,
                        },
                    }
                ),
                encoding="utf-8",
            )

            real_import = __import__

            def _fake_import(name, *args, **kwargs):
                if name == "voxcpm.model.voxcpm2":
                    return fake_mod
                return real_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=_fake_import):
                cfg_obj = dub_worker.load_lora_config_from_dir(str(ld))

            self.assertIsInstance(cfg_obj, _FakeLoRAConfig)
            self.assertEqual(cfg_obj.r, 64)
            self.assertEqual(cfg_obj.alpha, 64)
            self.assertTrue(cfg_obj.enable_proj)

            events: list[tuple[str, object]] = []

            class _FakeCuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def empty_cache() -> None:
                    events.append(("empty_cache", None))

            fake_torch = types.SimpleNamespace(cuda=_FakeCuda())

            class _FakeVoxCPM:
                @classmethod
                def from_pretrained(cls, model_id, **kw):
                    events.append(("load", (model_id, kw.get("optimize"), kw.get("lora_weights_path"), kw.get("lora_config"))))
                    if kw.get("lora_weights_path"):
                        raise RuntimeError("boom")
                    return "base_model_obj"

            model, opt_out, lora_out = dub_worker.load_voxcpm_with_fallback(
                _FakeVoxCPM,
                fake_torch,
                "ravuthz/VoxCPM2-khmer",
                "cuda",
                False,
                str(ld),
                lora_cfg=cfg_obj,
            )
            self.assertEqual(model, "base_model_obj")
            self.assertFalse(opt_out)
            self.assertIsNone(lora_out)
            self.assertEqual(
                events,
                [
                    ("load", ("ravuthz/VoxCPM2-khmer", False, str(ld), cfg_obj)),
                    ("empty_cache", None),
                    ("load", ("ravuthz/VoxCPM2-khmer", False, None, None)),
                ],
            )


if __name__ == "__main__":
    unittest.main()
