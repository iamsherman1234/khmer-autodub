#!/usr/bin/env python3
"""Remote Colab GPU worker for VoxCPM2-khmer LoRA fine-tuning & A/B evaluation.

Runs strictly inside a Colab G4 / A100 (or L4 fallback) runtime:
  1. Verifies CUDA GPU VRAM and auto-scales LoRA batch size / max_batch_tokens.
  2. Installs OpenBMB/VoxCPM + pinned `datasets>=2.18,<4.0` (avoids torchcodec breakage on Py3.13/CU13).
  3. Extracts the curated 16 kHz dataset archive (`train.jsonl`, `val.jsonl`, `clips/`).
  4. Runs a fast 2-step LoRA preflight smoke check + load_lora_weights() verification before full training.
  5. Runs full LoRA fine-tuning via `scripts/train_voxcpm_finetune.py` (native 16 kHz AudioVAE input).
  6. Selects the lowest validation-loss checkpoint (`best_lora/`) and runs an A/B Khmer dubbing benchmark
     comparing base `ravuthz/VoxCPM2-khmer` vs `ravuthz/VoxCPM2-khmer + best_lora`.
  7. Packages `best_lora/`, `training_summary.json`, and A/B sample WAVs into `voxcpm2_khmer_dub_lora.tar.gz`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import yaml  # pyyaml is preinstalled on Colab; fallback writer below if missing


BASE_MODEL_ID = "ravuthz/VoxCPM2-khmer"
WORK_ROOT = Path("/content/voxcpm_train")
VOXCPM_REPO_DIR = Path("/content/VoxCPM")
DATASET_DIR = WORK_ROOT / "dataset"
RUN_DIR = WORK_ROOT / "run"
PREFLIGHT_DIR = WORK_ROOT / "preflight"
AB_DIR = WORK_ROOT / "ab_eval"

AB_TEST_UTTERANCES = [
    ("male_dialogue", "male_adult", "បងយល់ហើយ អូនកុំបារម្ភអី ពួកយើងនឹងដោះស្រាយរឿងនេះជាមួយគ្នា។"),
    ("female_warm", "female_warm", "កូនសម្លាញ់ ចូលមកខាងក្នុងមក ថ្ងៃនេះម៉ាក់ធ្វើម្ហូបដែលកូនចូលចិត្ត។"),
    ("child_curious", "male_boy", "ពូៗ មើលទៅខាងនោះមើល តើមានអ្វីកើតឡើងនៅលើមេឃហ្នឹង?"),
    ("wuxia_command", "male_commander", "បញ្ឈប់ភ្លាម! ថ្ងៃនេះខ្ញុំនឹងសងសឹកឱ្យគ្រូរបស់ខ្ញុំ!"),
    ("kdrama_soft", "female_soft", "បង... តើបងពិតជាចង់ទៅចោលអូនម្នាក់ឯងមែនទេ?"),
    ("spoken_particles", "female_young", "ម៉េចក៏ឯងមិនប្រាប់ខ្ញុំតាំងពីដំបូងអ៊ីចឹង? អ្ហ៎... ហ្នឹងហើយ!"),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def compute_gpu_hparams(vram_gb: float, num_train: int) -> dict[str, Any]:
    """Scale VoxCPM2 LoRA training hyperparameters safely to detected GPU VRAM."""
    if vram_gb >= 85.0:
        tier = "g4_blackwell_96gb"
        batch_size = 8
        grad_accum = 2
        max_batch_tokens = 20480
    elif vram_gb >= 70.0:
        tier = "a100_80gb"
        batch_size = 4
        grad_accum = 4
        max_batch_tokens = 12288
    elif vram_gb >= 35.0:
        tier = "a100_40gb"
        batch_size = 2
        grad_accum = 8
        max_batch_tokens = 8192
    elif vram_gb >= 20.0:
        tier = "l4_24gb"
        batch_size = 1
        grad_accum = 16
        max_batch_tokens = 5120
    else:
        tier = "t4_16gb"
        batch_size = 1
        grad_accum = 16
        max_batch_tokens = 2560

    eff_batch = batch_size * grad_accum
    steps_per_epoch = max(1, math.ceil(max(1, num_train) / eff_batch))
    # Target ~10 epochs clamped into [800, 1600] steps (or smaller for tiny datasets).
    raw_steps = steps_per_epoch * 10
    total_steps = max(800, min(1600, raw_steps))
    total_steps = int(round(total_steps / 200.0) * 200)
    total_steps = max(800, min(1600, total_steps))
    warmup_steps = min(100, max(20, total_steps // 10))
    return {
        "tier": tier,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": eff_batch,
        "max_batch_tokens": max_batch_tokens,
        "num_iters": total_steps,
        "max_steps": total_steps,
        "warmup_steps": warmup_steps,
        "valid_interval": 50 if total_steps <= 400 else 100,
        "save_interval": 50 if total_steps <= 400 else 100,
        "log_interval": 20,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
    }


def write_yaml_config(path: Path, cfg: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log(f"[cmd] {' '.join(cmd)}")
    return subprocess.run(cmd, env=env, check=check)


def install_deps() -> None:
    if not VOXCPM_REPO_DIR.is_dir():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/OpenBMB/VoxCPM.git", str(VOXCPM_REPO_DIR)])
    else:
        log(f"[deps] Reusing existing {VOXCPM_REPO_DIR}")

    fast_check = (
        "import datasets, soundfile, librosa, tensorboardX, argbind, torch, voxcpm; "
        "assert datasets.__version__.startswith('3.'), datasets.__version__; "
        "print('deps_warm_ok', 'torch=' + torch.__version__, 'datasets=' + datasets.__version__)"
    )
    if subprocess.run([sys.executable, "-c", fast_check], capture_output=True, text=True).returncode == 0:
        log("[deps] Warm environment detected (voxcpm + datasets 3.x ready); skipping pip install.")
        return

    has_uv = shutil.which("uv") is not None
    if has_uv:
        pip_base = ["uv", "pip", "install", "--system", "--quiet"]
    else:
        pip_base = [sys.executable, "-m", "pip", "install", "-q"]

    # Pin datasets<4.0 to avoid torchcodec failures on Colab Python 3.13 / CUDA 13.
    pkgs = [
        "datasets>=2.18,<4.0",
        "argbind",
        "tensorboardX",
        "safetensors",
        "soundfile",
        "librosa",
        "pyyaml",
        "huggingface_hub",
        "einops",
        "inflect",
        "wetext",
        "modelscope",
        "addict",
        "simplejson",
        "sortedcontainers",
        "pydantic",
        "tqdm",
    ]
    run_cmd(pip_base + pkgs, check=True)
    # Install VoxCPM editable with --no-deps so Colab's torch/torchaudio CUDA 13 wheels stay intact.
    res = run_cmd(pip_base + ["--no-deps", "-e", str(VOXCPM_REPO_DIR)], check=False)
    if res.returncode != 0:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(VOXCPM_REPO_DIR)], check=True)
    # Sanity check imports
    check_code = (
        "import datasets, soundfile, librosa, torch, voxcpm; "
        "print('deps_ok', 'torch=' + torch.__version__, 'cuda=' + str(torch.cuda.is_available()), "
        "'datasets=' + datasets.__version__)"
    )
    run_cmd([sys.executable, "-c", check_code], check=True)


def extract_archive(archive_path: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    log(f"[data] Extracting {archive_path} -> {dst_dir}")
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(dst_dir)


def build_lora_yaml(
    *,
    pretrained_path: str,
    train_manifest: str,
    val_manifest: str,
    save_path: str,
    hp: dict[str, Any],
    lora_r: int = 64,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    enable_proj: bool = False,
    hf_model_id: str = BASE_MODEL_ID,
) -> dict[str, Any]:
    return {
        "pretrained_path": pretrained_path,
        "train_manifest": train_manifest,
        "val_manifest": val_manifest or "",
        "sample_rate": 16000,
        "out_sample_rate": 48000,
        "batch_size": int(hp["batch_size"]),
        "grad_accum_steps": int(hp["grad_accum_steps"]),
        "num_workers": 4 if int(hp["batch_size"]) >= 4 else (2 if int(hp["batch_size"]) >= 2 else 0),
        "preprocessing_num_workers": 8 if int(hp["batch_size"]) >= 4 else (2 if int(hp["batch_size"]) >= 2 else 1),
        "num_iters": int(hp["num_iters"]),
        "log_interval": int(hp["log_interval"]),
        "valid_interval": int(hp["valid_interval"]),
        "save_interval": int(hp["save_interval"]),
        "learning_rate": float(hp["learning_rate"]),
        "weight_decay": float(hp["weight_decay"]),
        "warmup_steps": int(hp["warmup_steps"]),
        "max_steps": int(hp["max_steps"]),
        "max_batch_tokens": int(hp["max_batch_tokens"]),
        "max_grad_norm": float(hp["max_grad_norm"]),
        "save_path": save_path,
        "tensorboard": str(Path(save_path) / "logs"),
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "lora": {
            "enable_lm": True,
            "enable_dit": True,
            "enable_proj": bool(enable_proj),
            "r": int(lora_r),
            "alpha": int(lora_alpha),
            "dropout": float(lora_dropout),
        },
        "hf_model_id": hf_model_id,
        "distribute": True,
    }


def _find_lora_dir(root: Path) -> Path | None:
    if (root / "latest").is_dir() and any((root / "latest").glob("lora_weights.*")):
        return root / "latest"
    step_dirs = sorted(p for p in root.glob("step_*") if p.is_dir() and any(p.glob("lora_weights.*")))
    if step_dirs:
        return step_dirs[-1]
    if any(root.glob("lora_weights.*")):
        return root
    return None


def verify_lora_loads(local_base_path: str, lora_dir: Path) -> dict[str, Any]:
    """Verify VoxCPM.from_pretrained loads the saved LoRA adapter with >0 keys and 0 skipped."""
    log(f"[verify] Checking VoxCPM.from_pretrained(..., lora_weights_path={lora_dir})")
    check_script = f"""
import json, sys
from pathlib import Path
from voxcpm import VoxCPM

base = {local_base_path!r}
lora = {str(lora_dir)!r}
cfg_p = Path(lora) / "lora_config.json"
assert cfg_p.is_file(), f"Missing {{cfg_p}}"
model = VoxCPM.from_pretrained(base, lora_weights_path=lora, load_denoiser=False, optimize=False, device="cuda")
# Verify direct load_lora_weights report
loaded, skipped = model.tts_model.load_lora_weights(lora)
print("VERIFY_JSON:" + json.dumps({{"loaded": len(loaded), "skipped": len(skipped), "lora_cfg": json.loads(cfg_p.read_text())}}))
assert len(loaded) > 0, "Expected >0 LoRA weights loaded"
assert len(skipped) == 0, f"Unexpected skipped LoRA weights: {{skipped[:5]}}"
"""
    res = subprocess.run([sys.executable, "-c", check_script], capture_output=True, text=True, check=False)
    log(res.stdout[-1500:])
    if res.stderr:
        log(res.stderr[-1500:])
    if res.returncode != 0:
        raise RuntimeError(f"LoRA load verification failed (rc={res.returncode})")
    for line in res.stdout.splitlines():
        if line.startswith("VERIFY_JSON:"):
            return json.loads(line.split("VERIFY_JSON:", 1)[1])
    return {"loaded": -1, "skipped": -1}


def parse_val_losses(log_path: Path) -> list[tuple[int, float]]:
    if not log_path.is_file():
        return []
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pairs: list[tuple[int, float]] = []
    cur_step = 0
    for line in txt.splitlines():
        ms = re.search(r"step[=:\s]+(\d+)", line, re.IGNORECASE)
        if ms:
            cur_step = int(ms.group(1))
        if "[val]" in line.lower() or "val" in line.lower() or "valid" in line.lower():
            ml = re.search(r"(?:loss/total|total[_\s/]?loss|val[_\s/]?loss|loss)[=:\s]+([0-9]+\.[0-9]+)", line, re.IGNORECASE)
            if ml and cur_step >= 0:
                pairs.append((cur_step, float(ml.group(1))))
    return pairs


def select_best_checkpoint(run_dir: Path, best_out: Path) -> dict[str, Any]:
    step_dirs = sorted(p for p in run_dir.glob("step_*") if p.is_dir() and any(p.glob("lora_weights.*")))
    if not step_dirs:
        latest = _find_lora_dir(run_dir)
        if latest is None:
            raise RuntimeError(f"No LoRA checkpoint found under {run_dir}")
        step_dirs = [latest]

    val_pairs = parse_val_losses(run_dir / "train.log")
    chosen = step_dirs[-1]
    chosen_step = -1
    chosen_val_loss = None

    avail_by_step: dict[int, Path] = {}
    for sd in step_dirs:
        m = re.search(r"step_(\d+)", sd.name)
        if m:
            avail_by_step[int(m.group(1))] = sd

    matched_vals = [(st, loss) for st, loss in val_pairs if st in avail_by_step]
    if matched_vals:
        best_step, best_loss = min(matched_vals, key=lambda x: x[1])
        chosen = avail_by_step[best_step]
        chosen_step = best_step
        chosen_val_loss = best_loss
    else:
        m = re.search(r"step_(\d+)", chosen.name)
        chosen_step = int(m.group(1)) if m else -1

    if best_out.exists():
        shutil.rmtree(best_out)
    shutil.copytree(chosen, best_out, ignore=shutil.ignore_patterns("optimizer.pth", "scheduler.pth"))
    log(f"[ckpt] Selected best checkpoint: {chosen.name} (step={chosen_step}, val_loss={chosen_val_loss}) -> {best_out}")
    return {
        "chosen_dir": chosen.name,
        "chosen_step": chosen_step,
        "chosen_val_loss": chosen_val_loss,
        "all_val_losses": val_pairs,
        "all_step_dirs": [p.name for p in step_dirs],
    }


def _run_ab_eval_single(
    local_base_path: str,
    lora_path: str | None,
    label: str,
    vb_dir: Path,
    ab_dir: Path,
) -> dict[str, Any]:
    """Run one model (base OR lora) in an isolated subprocess so OS frees 100% RAM/VRAM between models."""
    eval_code = f"""
import json, math, time
from pathlib import Path
import numpy as np
import soundfile as sf
from voxcpm import VoxCPM

base = {local_base_path!r}
lora = {lora_path!r}
label = {label!r}
vb = Path({str(vb_dir)!r})
out_dir = Path({str(ab_dir)!r})
cases = {AB_TEST_UTTERANCES!r}

def stats(wav, sr):
    w = np.asarray(wav, dtype=np.float32).flatten()
    if w.size == 0:
        return {{"dur_s": 0.0, "rms_db": -120.0, "peak": 0.0, "clip_frac": 0.0, "f0_hz": 0.0}}
    rms = float(np.sqrt(np.mean(w * w)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak = round(float(np.max(np.abs(w))), 4)
    clip = round(float(np.mean(np.abs(w) >= 0.99)), 5)
    f0 = 0.0
    try:
        import librosa
        f0_arr = librosa.yin(w, fmin=65, fmax=450, sr=sr)
        voiced = f0_arr[(f0_arr > 70) & (f0_arr < 430) & np.isfinite(f0_arr)]
        if voiced.size > 0:
            f0 = round(float(np.median(voiced)), 1)
    except Exception:
        pass
    return {{"dur_s": round(w.size / float(sr), 3), "rms_db": rms_db, "peak": peak, "clip_frac": clip, "f0_hz": f0}}

print(f"[ab] Loading {{label}}...", flush=True)
t0 = time.perf_counter()
model = VoxCPM.from_pretrained(base, lora_weights_path=lora, load_denoiser=False, optimize=False, device="cuda")
load_s = round(time.perf_counter() - t0, 2)
sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)
items = []
for cid, arch, txt in cases:
    khddir_matches = sorted(vb.glob(f"{{arch}}__khddir_*.wav"))
    if khddir_matches:
        ref = khddir_matches[0]
    else:
        ref = vb / f"cast_{{arch}}__normal.wav"
    ref_arg = str(ref) if ref.is_file() else None
    gt0 = time.perf_counter()
    wav = model.generate(
        text=txt,
        reference_wav_path=ref_arg,
        cfg_value=2.0,
        inference_timesteps=8,
    )
    gen_s = round(time.perf_counter() - gt0, 3)
    out_wav = out_dir / f"{{label}}__{{cid}}.wav"
    sf.write(str(out_wav), wav, sr)
    st = stats(wav, sr)
    st.update({{"case": cid, "arch": arch, "text": txt, "gen_s": gen_s, "wav": out_wav.name, "ref_used": ref.name if ref_arg else None, "sr": sr}})
    items.append(st)
print("AB_MODEL_JSON:" + json.dumps({{"load_s": load_s, "sr": sr, "items": items}}, ensure_ascii=False))
"""
    proc = subprocess.run([sys.executable, "-c", eval_code], capture_output=True, text=True, check=False)
    log(proc.stdout[-2500:])
    if proc.stderr:
        log(proc.stderr[-1500:])
    if proc.returncode != 0:
        raise RuntimeError(f"A/B evaluation ({label}) failed (rc={proc.returncode})")
    for line in proc.stdout.splitlines():
        if line.startswith("AB_MODEL_JSON:"):
            return json.loads(line.split("AB_MODEL_JSON:", 1)[1])
    return {}


def run_ab_eval(local_base_path: str, best_lora: Path, vb_dir: Path, ab_dir: Path) -> dict[str, Any]:
    """Synthesize base vs LoRA Khmer dubbing test utterances in separate subprocesses and measure acoustic stats."""
    if ab_dir.exists():
        shutil.rmtree(ab_dir)
    ab_dir.mkdir(parents=True, exist_ok=True)
    base_res = _run_ab_eval_single(local_base_path, None, "base", vb_dir, ab_dir)
    lora_res = _run_ab_eval_single(local_base_path, str(best_lora), "lora", vb_dir, ab_dir)
    return {"base": base_res, "lora": lora_res}


def apply_step_overrides(
    hp: dict[str, Any],
    override_steps: int,
    lr: float = 0.0,
    schedule_steps: int = 0,
    valid_interval: int = 0,
    batch_size: int = 0,
    grad_accum_steps: int = 0,
) -> dict[str, Any]:
    """Apply explicit step-count, schedule-horizon, checkpoint-interval, batch/accum lock, and LR overrides."""
    out = dict(hp)
    if batch_size > 0:
        out["batch_size"] = int(batch_size)
    if grad_accum_steps > 0:
        out["grad_accum_steps"] = int(grad_accum_steps)
    out["effective_batch_size"] = int(out["batch_size"]) * int(out["grad_accum_steps"])
    if override_steps > 0:
        out["num_iters"] = override_steps
        out["max_steps"] = override_steps
        out["warmup_steps"] = min(out["warmup_steps"], max(5, override_steps // 10))
        if override_steps <= 80:
            out["save_interval"] = 15
            out["valid_interval"] = 15
            out["log_interval"] = 10
        elif override_steps <= 120:
            out["save_interval"] = 25
            out["valid_interval"] = 25
            out["log_interval"] = 10
        elif override_steps <= 400:
            out["save_interval"] = 50
            out["valid_interval"] = 50
        else:
            out["save_interval"] = 100
            out["valid_interval"] = 100
    if schedule_steps > 0:
        out["max_steps"] = int(schedule_steps)
        out["warmup_steps"] = min(100, max(10, int(schedule_steps) // 12))
    if valid_interval > 0:
        out["valid_interval"] = int(valid_interval)
        out["save_interval"] = int(valid_interval)
        out["log_interval"] = min(10, int(valid_interval))
    if lr > 0:
        out["learning_rate"] = float(lr)
    return out


def _write_and_pack_outputs(
    out_tar: Path,
    best_lora: Path,
    summary: dict[str, Any],
    run_dir: Path,
    ab_dir: Path,
    work_root: Path | None = None,
    latest_state: Path | None = None,
) -> Path:
    """Persist training_summary.json, train_log_tail.txt, and pack outputs atomically-ish."""
    root = work_root if work_root is not None else WORK_ROOT
    summary_p = root / "training_summary.json"
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    train_log = run_dir / "train.log"
    train_log_tail = root / "train_log_tail.txt"
    if train_log.is_file():
        lines = train_log.read_text(encoding="utf-8", errors="replace").splitlines()
        train_log_tail.write_text("\n".join(lines[-200:]) + "\n", encoding="utf-8")
    tmp_tar = out_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        tf.add(best_lora, arcname="best_lora")
        if latest_state is not None and (latest_state / "lora_weights.safetensors").is_file():
            tf.add(latest_state, arcname="latest_state")
        tf.add(summary_p, arcname="training_summary.json")
        if train_log_tail.is_file():
            tf.add(train_log_tail, arcname="train_log_tail.txt")
        if ab_dir.is_dir() and any(ab_dir.iterdir()):
            tf.add(ab_dir, arcname="ab_eval")
    tmp_tar.replace(out_tar)
    return out_tar


RESUME_REQUIRED_FILES = (
    "lora_weights.safetensors",
    "lora_config.json",
    "optimizer.pth",
    "scheduler.pth",
    "training_state.json",
)


def seed_resume_state_checkpoint(
    resume_dir: Path,
    run_dir: Path,
    *,
    lora_r: int,
    lora_alpha: int,
    enable_proj: bool,
) -> int:
    """Seed run_dir/latest/ with full resumable LoRA + AdamW + scheduler state.

    Raises RuntimeError on missing files, config mismatch, or invalid step.
    """
    missing = [name for name in RESUME_REQUIRED_FILES if not (resume_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Resume checkpoint in {resume_dir} missing required files: {missing}")

    src_cfg = resume_dir / "lora_config.json"
    try:
        raw = json.loads(src_cfg.read_text(encoding="utf-8"))
        lc = raw.get("lora_config") if isinstance(raw.get("lora_config"), dict) else raw
        cfg_r = int(lc.get("r", -1))
        cfg_alpha = int(lc.get("alpha", -1))
        cfg_proj = bool(lc.get("enable_proj", False))
    except Exception as exc:
        raise RuntimeError(f"Could not parse resume lora_config.json ({src_cfg}): {exc}") from exc
    if cfg_r != int(lora_r) or cfg_alpha != int(lora_alpha) or cfg_proj != bool(enable_proj):
        raise RuntimeError(
            f"Resume config mismatch (resume r={cfg_r}/alpha={cfg_alpha}/proj={cfg_proj} vs "
            f"target r={lora_r}/alpha={lora_alpha}/proj={enable_proj})"
        )

    src_state = resume_dir / "training_state.json"
    try:
        step = int(json.loads(src_state.read_text(encoding="utf-8")).get("step", 0))
    except Exception as exc:
        raise RuntimeError(f"Could not parse resume training_state.json ({src_state}): {exc}") from exc
    if step <= 0:
        raise RuntimeError(f"Invalid resume step={step} in {src_state}; expected > 0")

    latest_dir = run_dir / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    latest_dir.mkdir(parents=True, exist_ok=True)
    for name in RESUME_REQUIRED_FILES:
        shutil.copy2(resume_dir / name, latest_dir / name)
    log(f"[resume] Seeded full training state into {latest_dir} (step={step}, AdamW + scheduler preserved).")
    return step


def seed_init_lora_checkpoint(
    init_dir: Path,
    run_dir: Path,
    *,
    lora_r: int,
    lora_alpha: int,
    enable_proj: bool,
) -> bool:
    """Seed run_dir/latest/ with LoRA weights only (no optimizer/state) for continual fine-tuning from step 0."""
    src_w = init_dir / "lora_weights.safetensors"
    if not src_w.is_file():
        log(f"[init-lora] Missing {src_w}; training from scratch.")
        return False
    src_cfg = init_dir / "lora_config.json"
    if src_cfg.is_file():
        try:
            raw = json.loads(src_cfg.read_text(encoding="utf-8"))
            lc = raw.get("lora_config") if isinstance(raw.get("lora_config"), dict) else raw
            cfg_r = int(lc.get("r", lora_r))
            cfg_alpha = int(lc.get("alpha", lora_alpha))
            cfg_proj = bool(lc.get("enable_proj", False))
            if cfg_r != int(lora_r) or cfg_alpha != int(lora_alpha) or cfg_proj != bool(enable_proj):
                log(
                    f"[init-lora] Config mismatch (init r={cfg_r}/alpha={cfg_alpha}/proj={cfg_proj} vs "
                    f"target r={lora_r}/alpha={lora_alpha}/proj={enable_proj}); skipping warm-start."
                )
                return False
        except Exception as exc:
            log(f"[init-lora] Could not parse {src_cfg} ({exc}); skipping warm-start.")
            return False
    latest_dir = run_dir / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    latest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_w, latest_dir / "lora_weights.safetensors")
    if src_cfg.is_file():
        shutil.copy2(src_cfg, latest_dir / "lora_config.json")
    log(f"[init-lora] Seeded warm-start weights into {latest_dir} (fresh AdamW + step=0).")
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-tar", required=True)
    p.add_argument("--vb-tar", default="")
    p.add_argument("--init-lora-tar", default="", help="Optional .tar.gz with lora_weights.safetensors to warm-start from")
    p.add_argument("--resume-state-tar", default="", help="Optional .tar.gz with full resumable LoRA + optimizer + scheduler + training_state.json")
    p.add_argument("--output-tar", default="/content/voxcpm2_khmer_dub_lora.tar.gz")
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--enable-proj", action="store_true", help="Include projection layers in LoRA (auto-falls back if skipped>0 in preflight)")
    p.add_argument("--lr", type=float, default=0.0, help="Optional learning rate override (>0)")
    p.add_argument("--override-steps", type=int, default=0)
    p.add_argument("--schedule-steps", type=int, default=0, help="Optional cosine scheduler horizon max_steps (>0)")
    p.add_argument("--valid-interval", type=int, default=0, help="Optional explicit validation/save interval (>0)")
    p.add_argument("--batch-size", type=int, default=0, help="Optional explicit batch_size lock (>0)")
    p.add_argument("--grad-accum-steps", type=int, default=0, help="Optional explicit grad_accum_steps lock (>0)")
    p.add_argument("--pack-latest-state", action="store_true", help="Include RUN_DIR/latest (with optimizer/scheduler) in output tar")
    p.add_argument("--skip-ab-eval", action="store_true", help="Skip A/B evaluation (for intermediate resumable chunks)")
    args = p.parse_args()

    if args.init_lora_tar and args.resume_state_tar:
        raise ValueError("--init-lora-tar and --resume-state-tar are mutually exclusive")

    t_start = time.perf_counter()
    install_deps()

    import torch
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on Colab runtime")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    log(f"[gpu] {gpu_name} ({vram_gb:.2f} GB VRAM)")

    extract_archive(Path(args.dataset_tar), DATASET_DIR)
    train_manifest = DATASET_DIR / "train.jsonl"
    val_manifest = DATASET_DIR / "val.jsonl"
    train_rows = [json.loads(l) for l in train_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in val_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    log(f"[data] Loaded train={len(train_rows)} val={len(val_rows)}")

    vb_dir = WORK_ROOT / "voice_bank"
    if args.vb_tar and Path(args.vb_tar).is_file():
        extract_archive(Path(args.vb_tar), vb_dir)

    log(f"[model] Downloading base checkpoint {BASE_MODEL_ID}...")
    local_base = snapshot_download(repo_id=BASE_MODEL_ID)
    log(f"[model] Snapshot ready at {local_base}")

    hp = apply_step_overrides(
        compute_gpu_hparams(vram_gb, len(train_rows)),
        args.override_steps,
        lr=args.lr,
        schedule_steps=args.schedule_steps,
        valid_interval=args.valid_interval,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
    )
    log(f"[hparams] {json.dumps(hp)}")

    env = dict(os.environ)
    env["TOKENIZERS_PARALLELISM"] = "false"
    train_script = str(VOXCPM_REPO_DIR / "scripts" / "train_voxcpm_finetune.py")
    tf32_bootstrap = (
        "import gc, runpy, sys, torch\n"
        "from torch.utils.checkpoint import checkpoint as _grad_ckpt\n"
        "torch.backends.cuda.matmul.allow_tf32 = True\n"
        "torch.backends.cudnn.allow_tf32 = True\n"
        "torch.backends.cuda.enable_math_sdp(True)\n"
        "torch.set_float32_matmul_precision('high')\n"
        "from voxcpm.model.voxcpm2 import VoxCPM2Model\n"
        "from voxcpm.modules.minicpm4.model import MiniCPMModel\n"
        "_orig_fl = VoxCPM2Model.from_local\n"
        "def _lean_fl(cls, *a, **kw):\n"
        "    m = _orig_fl(*a, **kw)\n"
        "    if kw.get('training') and kw.get('lora_config') is not None:\n"
        "        for n, p in m.named_parameters():\n"
        "            if (not p.requires_grad) and ('audio_vae' not in n) and p.dtype == torch.float32:\n"
        "                p.data = p.data.to(torch.bfloat16)\n"
        "        gc.collect()\n"
        "    return m\n"
        "VoxCPM2Model.from_local = classmethod(_lean_fl)\n"
        "_orig_mcpm_fwd = MiniCPMModel.forward\n"
        "def _ckpt_mcpm_fwd(self, inputs_embeds, is_causal=True):\n"
        "    if not self.training:\n"
        "        return _orig_mcpm_fwd(self, inputs_embeds, is_causal=is_causal)\n"
        "    if self.rope_emb is not None:\n"
        "        pids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long, device=inputs_embeds.device)\n"
        "        pos_emb = self.rope_emb(pids)\n"
        "    else:\n"
        "        pos_emb = None\n"
        "    h = inputs_embeds\n"
        "    for layer in self.layers:\n"
        "        def _run_layer(x, _l=layer):\n"
        "            out, _ = _l(x, pos_emb, is_causal)\n"
        "            return out\n"
        "        h = _grad_ckpt(_run_layer, h, use_reentrant=False)\n"
        "    return self.norm(h), []\n"
        "MiniCPMModel.forward = _ckpt_mcpm_fwd\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )

    enable_proj = bool(args.enable_proj)
    if args.resume_state_tar:
        log("[preflight] Skipping 2-step smoke check (resuming verified checkpoint).")
    else:
        # 1. Preflight 2-step smoke check (2 with ref_audio, 2 without ref_audio)
        if PREFLIGHT_DIR.exists():
            shutil.rmtree(PREFLIGHT_DIR)
        PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)
        with_ref = [r for r in train_rows if r.get("ref_audio")][:2]
        no_ref = [r for r in train_rows if not r.get("ref_audio")][:2]
        mini_rows = with_ref + no_ref
        if len(mini_rows) < 2:
            mini_rows = train_rows[:4]
        # Ensure relative paths inside mini manifest resolve cleanly from DATASET_DIR
        mini_manifest = DATASET_DIR / "preflight_mini.jsonl"
        mini_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mini_rows) + "\n", encoding="utf-8")
        mini_hp = dict(hp, batch_size=1, grad_accum_steps=1, num_iters=2, max_steps=2, warmup_steps=1, log_interval=1, valid_interval=10, save_interval=2)
        pre_cfg = build_lora_yaml(
            pretrained_path=local_base,
            train_manifest=str(mini_manifest),
            val_manifest="",
            save_path=str(PREFLIGHT_DIR),
            hp=mini_hp,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            enable_proj=enable_proj,
        )
        pre_yaml = PREFLIGHT_DIR / "preflight.yaml"
        write_yaml_config(pre_yaml, pre_cfg)
        log(f"[preflight] Running 2-step LoRA smoke training (enable_proj={enable_proj})...")
        run_cmd([sys.executable, "-c", tf32_bootstrap, train_script, "--config_path", str(pre_yaml)], env=env, check=True)
        pre_lora = _find_lora_dir(PREFLIGHT_DIR)
        if pre_lora is None:
            raise RuntimeError("Preflight did not save any lora_weights file")
        try:
            pre_verify = verify_lora_loads(local_base, pre_lora)
        except Exception as exc:
            if not enable_proj:
                raise
            log(f"[preflight] Warning: enable_proj=True load verify failed ({exc}); falling back to enable_proj=False!")
            enable_proj = False
            shutil.rmtree(PREFLIGHT_DIR, ignore_errors=True)
            PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)
            pre_cfg = build_lora_yaml(
                pretrained_path=local_base,
                train_manifest=str(mini_manifest),
                val_manifest="",
                save_path=str(PREFLIGHT_DIR),
                hp=mini_hp,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                enable_proj=False,
            )
            write_yaml_config(pre_yaml, pre_cfg)
            run_cmd([sys.executable, "-c", tf32_bootstrap, train_script, "--config_path", str(pre_yaml)], env=env, check=True)
            pre_lora = _find_lora_dir(PREFLIGHT_DIR)
            if pre_lora is None:
                raise RuntimeError("Preflight fallback did not save any lora_weights file")
            pre_verify = verify_lora_loads(local_base, pre_lora)
        log(f"[preflight] PASSED! enable_proj={enable_proj} {pre_verify}")
        shutil.rmtree(PREFLIGHT_DIR, ignore_errors=True)
        mini_manifest.unlink(missing_ok=True)

    # 2. Full LoRA Fine-Tuning
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    seeded_ok = False
    resume_step = 0
    if args.resume_state_tar:
        resume_tar_p = Path(args.resume_state_tar)
        if not resume_tar_p.is_file():
            raise FileNotFoundError(f"Resume state tar not found: {resume_tar_p}")
        resume_dir = WORK_ROOT / "resume_state"
        extract_archive(resume_tar_p, resume_dir)
        resume_step = seed_resume_state_checkpoint(
            resume_dir,
            RUN_DIR,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            enable_proj=enable_proj,
        )
        if int(hp["num_iters"]) <= resume_step:
            raise RuntimeError(f"Target num_iters={hp['num_iters']} must be > resume_step={resume_step}")
    elif args.init_lora_tar and Path(args.init_lora_tar).is_file():
        init_dir = WORK_ROOT / "init_lora"
        extract_archive(Path(args.init_lora_tar), init_dir)
        seeded_ok = seed_init_lora_checkpoint(
            init_dir,
            RUN_DIR,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            enable_proj=enable_proj,
        )
    train_cfg = build_lora_yaml(
        pretrained_path=local_base,
        train_manifest=str(train_manifest),
        val_manifest=str(val_manifest) if val_rows else "",
        save_path=str(RUN_DIR),
        hp=hp,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        enable_proj=enable_proj,
    )
    train_yaml = RUN_DIR / "train_lora.yaml"
    write_yaml_config(train_yaml, train_cfg)
    log("[train] Launching full VoxCPM2-khmer LoRA fine-tuning...")
    t_train = time.perf_counter()
    run_cmd([sys.executable, "-c", tf32_bootstrap, train_script, "--config_path", str(train_yaml)], env=env, check=True)
    train_minutes = round((time.perf_counter() - t_train) / 60.0, 2)

    # 3. Best Checkpoint Selection + Load Verification
    best_lora = WORK_ROOT / "best_lora"
    ckpt_info = select_best_checkpoint(RUN_DIR, best_lora)
    best_verify = verify_lora_loads(local_base, best_lora)

    # 4. Pre-A/B Summary & Packaging (guarantees verified best_lora is always packed before A/B eval)
    out_tar = Path(args.output_tar)
    latest_state = (RUN_DIR / "latest") if args.pack_latest_state else None
    if latest_state is not None and latest_state.is_dir():
        saved_step = int(hp["num_iters"])
        ts_p = latest_state / "training_state.json"
        if ts_p.is_file():
            try:
                saved_step = int(json.loads(ts_p.read_text(encoding="utf-8")).get("step", saved_step))
            except Exception:
                pass
        resume_meta = {
            "step": saved_step,
            "batch_size": int(hp["batch_size"]),
            "grad_accum_steps": int(hp["grad_accum_steps"]),
            "effective_batch_size": int(hp["effective_batch_size"]),
            "max_batch_tokens": int(hp["max_batch_tokens"]),
            "learning_rate": float(hp["learning_rate"]),
            "max_steps": int(hp["max_steps"]),
            "warmup_steps": int(hp["warmup_steps"]),
            "lora_r": int(args.lora_r),
            "lora_alpha": int(args.lora_alpha),
            "enable_proj": bool(enable_proj),
        }
        (latest_state / "resume_meta.json").write_text(
            json.dumps(resume_meta, indent=2) + "\n",
            encoding="utf-8",
        )
    summary = {
        "base_model": BASE_MODEL_ID,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "hparams": hp,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "enable_lm": True, "enable_dit": True, "enable_proj": enable_proj},
        "warm_started_from_init_lora": seeded_ok,
        "resumed_from_step": resume_step,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_minutes": train_minutes,
        "total_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
        "checkpoint": ckpt_info,
        "load_verify": best_verify,
        "ab_eval": {"skipped": True} if args.skip_ab_eval else {},
    }
    _write_and_pack_outputs(out_tar, best_lora, summary, RUN_DIR, AB_DIR, latest_state=latest_state)
    if args.skip_ab_eval:
        log(f"[done] Packaged {out_tar} ({out_tar.stat().st_size / (1024*1024):.1f} MB, A/B skipped) in {summary['total_minutes']} min")
        return
    log(f"[pack] Pre-A/B bundle saved -> {out_tar} ({out_tar.stat().st_size / (1024*1024):.1f} MB)")

    # 5. A/B Khmer Dubbing Benchmark (isolated subprocesses, non-fatal)
    try:
        ab_results = run_ab_eval(local_base, best_lora, vb_dir, AB_DIR)
    except Exception as exc:
        log(f"[ab] WARNING: A/B evaluation failed but verified best_lora is already packaged: {exc}")
        ab_results = {"error": str(exc)}

    # 6. Final Summary & Re-package with A/B outputs
    summary["ab_eval"] = ab_results
    summary["total_minutes"] = round((time.perf_counter() - t_start) / 60.0, 2)
    _write_and_pack_outputs(out_tar, best_lora, summary, RUN_DIR, AB_DIR, latest_state=latest_state)
    log(f"[done] Packaged {out_tar} ({out_tar.stat().st_size / (1024*1024):.1f} MB) in {summary['total_minutes']} min")


if __name__ == "__main__":
    main()
