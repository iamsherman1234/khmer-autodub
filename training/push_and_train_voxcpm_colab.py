#!/usr/bin/env python3
"""VPS orchestrator: adopt a browser-connected G4 or A100 Colab runtime and fine-tune VoxCPM2-khmer LoRA.

Key guarantees:
  - Scans `acc11`, `acc12`, and `pro_chumlayan` (or explicit `--account`) for browser-connected GPUs.
  - Ranks active runtimes: `G4` > `A100` > `H100` > `L4` (never allocates paid runtimes via `colab new`).
  - Adopts browser runtime with `keep_backend=True` by default so the user stays in control of disconnect.
  - Uploads the curated 16 kHz dataset archive + `colab/voice_bank/` anchors + `remote_train_voxcpm.py`.
  - Streams live progress, downloads `voxcpm2_khmer_dub_lora.tar.gz`, extracts `best_lora/`, summary,
    and A/B WAV samples to `training/artifacts/voxcpm2_khmer_dub_lora/`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
TRAINING_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_pool import ColabPool, _ADOPT_SCRIPT, colab_config_args, safe_stop_colab_session  # noqa: E402
from env_utils import read_env_value  # noqa: E402
from vps_run_colab import (  # noqa: E402
    DEFAULT_COLAB_BIN,
    DEFAULT_ENV_PATH,
    download_file_chunked,
    run_colab,
    upload_file_chunked,
)

DEFAULT_CANDIDATE_ACCOUNTS = ("acc11", "acc12", "pro_chumlayan")
DEFAULT_DATASET_TAR = ROOT_DIR / "training" / "dataset" / "voxcpm_bundle" / "voxcpm_khmer_dub_dataset.tar.gz"
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "training" / "artifacts" / "voxcpm2_khmer_dub_lora"
DEFAULT_REMOTE_WORKER = TRAINING_DIR / "remote_train_voxcpm.py"
COLAB_PY = "/home/ubuntu/sandbox/colab-cli-test/bin/python3"
REMOTE_WORK_DIR = "/content/voxcpm_train_job"

GPU_RANK = {
    "G4": 400,
    "A100": 300,
    "H100": 250,
    "L4": 150,
    "T4": 50,
}


def rank_gpu_session(session: dict[str, str], allow_t4: bool = False) -> int:
    accel = str(session.get("accelerator") or session.get("gpu") or "").upper()
    for key, score in GPU_RANK.items():
        if key in accel:
            if key == "T4" and not allow_t4:
                return -1
            return score
    return -1


def pick_best_browser_gpu(
    sessions_by_account: dict[str, list[dict[str, str]]],
    *,
    allow_t4: bool = False,
) -> tuple[str, dict[str, str]] | None:
    """Pick the highest-ranked active browser GPU runtime across candidate accounts."""
    best: tuple[int, str, dict[str, str]] | None = None
    for acct, sess_list in sessions_by_account.items():
        for sess in sess_list:
            score = rank_gpu_session(sess, allow_t4=allow_t4)
            if score < 0:
                continue
            cand = (score, acct, sess)
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        return None
    return best[1], best[2]


def discover_browser_gpu(
    pool: ColabPool,
    accounts: tuple[str, ...],
    colab_bin: str,
    *,
    allow_t4: bool = False,
) -> tuple[str, dict[str, str]] | None:
    found: dict[str, list[dict[str, str]]] = {}
    for acct in accounts:
        try:
            sess = pool.list_active_sessions(acct, colab_bin, timeout_s=12.0)
        except Exception:
            sess = []
        if sess:
            found[acct] = sess
    return pick_best_browser_gpu(found, allow_t4=allow_t4)


def adopt_session(profile, session_name: str, endpoint: str, accelerator: str) -> None:
    env = profile.build_env(include_proxy=False)
    cmd = [COLAB_PY, "-c", _ADOPT_SCRIPT, session_name, accelerator.strip().upper()]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=45, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed adopting {endpoint} ({accelerator}) on {profile.name}: {res.stderr or res.stdout}")
    print(f"[colab] Adopted {accelerator} endpoint={endpoint} on '{profile.name}' as session '{session_name}'", flush=True)


def build_voice_bank_anchors_tar(dst_tar: Path) -> Path:
    vb_dir = ROOT_DIR / "colab" / "voice_bank"
    cand_dir = vb_dir / "candidates"
    with tarfile.open(dst_tar, "w:gz") as tf:
        for p in sorted(vb_dir.glob("cast_*__normal.wav")):
            tf.add(p, arcname=p.name)
        if cand_dir.is_dir():
            for p in sorted(cand_dir.glob("*__khddir_*.wav"))[:8]:
                tf.add(p, arcname=p.name)
    return dst_tar


def _exec_py(colab_bin: str, env: dict[str, str], session: str, code: str, timeout: int = 120) -> str:
    b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
    wrapper = f"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))"
    last_err = ""
    for attempt in range(3):
        try:
            res = subprocess.run(
                [colab_bin, *colab_config_args(env), "exec", "-s", session, "--timeout", str(timeout)],
                input=wrapper,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout + 30,
                check=False,
            )
            if res.returncode == 0:
                return res.stdout or ""
            last_err = (res.stderr or res.stdout or f"rc={res.returncode}")[-400:]
        except Exception as exc:
            last_err = str(exc)
        if attempt < 2:
            time.sleep(3)
    raise RuntimeError(f"colab exec failed on '{session}': {last_err}")


def extract_artifact_tar(tar_path: Path, artifacts_dir: Path) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(artifacts_dir)
    summary_p = artifacts_dir / "training_summary.json"
    if summary_p.is_file():
        return json.loads(summary_p.read_text(encoding="utf-8"))
    return {}


_VAL_LOSS_RE = re.compile(r"\[val\]\s+step\s+(\d+):\s+loss/total:\s*([0-9]+(?:\.[0-9]+)?)")
_TRAIN_LR_RE = re.compile(
    r"\[train\]\s+step\s+(\d+):.*?\blr:\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)",
    re.IGNORECASE,
)


def parse_val_loss_events(text: str) -> list[tuple[int, float]]:
    """Extract (step, val_loss) pairs from streamed VoxCPM training logs."""
    return [(int(m.group(1)), float(m.group(2))) for m in _VAL_LOSS_RE.finditer(text or "")]


def parse_first_train_lr(text: str) -> tuple[int, float] | None:
    """Extract the first (step, lr) pair from streamed [train] log lines."""
    m = _TRAIN_LR_RE.search(text or "")
    if not m:
        return None
    return int(m.group(1)), float(m.group(2))


def expected_resume_lr(base_lr: float, step: int, warmup_steps: int, max_steps: int) -> float:
    """Compute exact HF get_cosine_schedule_with_warmup LR at a given optimizer step."""
    if max_steps <= 0:
        return float(base_lr)
    if step < warmup_steps:
        return float(base_lr) * float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return float(base_lr) * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def load_prev_chunk_hparams(resume_state_dir: Path) -> dict[str, Any]:
    """Load previous chunk's hyperparameters from resume_meta.json or sibling training_summary.json."""
    meta_p = resume_state_dir / "resume_meta.json"
    if meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    summ_p = resume_state_dir.parent / "training_summary.json"
    if summ_p.is_file():
        summ = json.loads(summ_p.read_text(encoding="utf-8"))
        hp = summ.get("hparams")
        if isinstance(hp, dict):
            return hp
    return {}


def validate_resume_consistency(
    resume_state_dir: Path,
    resume_step: int,
    *,
    batch_size: int = 0,
    grad_accum_steps: int = 0,
    lr: float = 0.0,
    schedule_steps: int = 0,
    allow_hparams_drift: bool = False,
) -> dict[str, Any]:
    """Verify batch_size, grad_accum_steps, LR, and schedule horizon match previous chunk before launch."""
    prev_hp = load_prev_chunk_hparams(resume_state_dir)
    if not prev_hp:
        raise ValueError(
            f"[pre-launch-check] MISMATCH: could not locate resume_meta.json or sibling training_summary.json for {resume_state_dir}"
        )
    prev_bs = int(prev_hp.get("batch_size", 0))
    prev_ga = int(prev_hp.get("grad_accum_steps", 0))
    prev_lr = float(prev_hp.get("learning_rate", 0.0))
    prev_max = int(prev_hp.get("max_steps", 0))
    prev_warmup = int(prev_hp.get("warmup_steps", 0))

    eff_bs = int(batch_size) if batch_size > 0 else prev_bs
    eff_ga = int(grad_accum_steps) if grad_accum_steps > 0 else prev_ga
    mismatches: list[str] = []
    if batch_size > 0 and prev_bs > 0 and int(batch_size) != prev_bs:
        mismatches.append(f"batch_size={batch_size} vs prev={prev_bs}")
    if grad_accum_steps > 0 and prev_ga > 0 and int(grad_accum_steps) != prev_ga:
        mismatches.append(f"grad_accum_steps={grad_accum_steps} vs prev={prev_ga}")
    if lr > 0 and prev_lr > 0 and abs(float(lr) - prev_lr) > 1e-12:
        mismatches.append(f"learning_rate={lr} vs prev={prev_lr}")
    if schedule_steps > 0 and prev_max > 0 and int(schedule_steps) != prev_max:
        mismatches.append(f"schedule_steps={schedule_steps} vs prev_max_steps={prev_max}")

    base_lr = prev_lr if prev_lr > 0 else float(lr)
    exp_lr = expected_resume_lr(base_lr, resume_step, prev_warmup, prev_max)
    if mismatches:
        msg = "[pre-launch-check] MISMATCH: " + "; ".join(mismatches)
        if allow_hparams_drift:
            print(msg + " (continuing due to --allow-hparams-drift)", flush=True)
        else:
            raise ValueError(msg)
    else:
        print(
            f"[pre-launch-check] OK: batch_size={eff_bs}, grad_accum_steps={eff_ga}, "
            f"effective_batch_size={eff_bs * eff_ga}, base_lr={base_lr}, schedule_steps={prev_max}, "
            f"expected_resume_lr@step_{resume_step}={exp_lr:.6g}",
            flush=True,
        )
    return {
        "batch_size": eff_bs,
        "grad_accum_steps": eff_ga,
        "expected_lr": exp_lr,
        "base_lr": base_lr,
        "prev_max_steps": prev_max,
        "prev_warmup": prev_warmup,
    }


def _pull_live_best_checkpoint(
    colab_bin: str,
    env: dict[str, str],
    session_name: str,
    step: int,
    val_loss: float,
    live_best_dir: Path,
) -> bool:
    """Pack and download a new best validation step dir to local live_best_dir."""
    pack_code = f"""
import pathlib, tarfile
step_dir = pathlib.Path('/content/voxcpm_train/run/step_{int(step):07d}')
latest_dir = pathlib.Path('/content/voxcpm_train/run/latest')
src = step_dir if (step_dir / 'lora_weights.safetensors').is_file() else latest_dir
if not (src / 'lora_weights.safetensors').is_file():
    print('LIVE_MISSING')
else:
    dst = pathlib.Path('/content/voxcpm_train/live_best.tar.gz')
    tmp = dst.with_suffix('.tar.gz.tmp')
    with tarfile.open(tmp, 'w:gz') as tf:
        tf.add(src / 'lora_weights.safetensors', arcname='lora_weights.safetensors')
        cfg = src / 'lora_config.json'
        if cfg.is_file():
            tf.add(cfg, arcname='lora_config.json')
    tmp.replace(dst)
    print('LIVE_READY:' + str(src))
"""
    pout = _exec_py(colab_bin, env, session_name, pack_code, timeout=120)
    if "LIVE_READY:" not in pout:
        return False
    with tempfile.TemporaryDirectory(prefix="voxcpm_live_") as td:
        td_p = Path(td)
        tar_p = td_p / "live_best.tar.gz"
        download_file_chunked(
            colab_bin,
            session_name,
            "/content/voxcpm_train/live_best.tar.gz",
            tar_p,
            td_p,
            env=env,
        )
        stage_dir = live_best_dir.parent / ".live_best_stage"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "r:gz") as tf:
            tf.extractall(stage_dir)
        if not (stage_dir / "lora_weights.safetensors").is_file():
            shutil.rmtree(stage_dir, ignore_errors=True)
            return False
        (stage_dir / "live_best_meta.json").write_text(
            json.dumps({"step": int(step), "val_loss": float(val_loss)}, indent=2) + "\n",
            encoding="utf-8",
        )
        if live_best_dir.exists():
            shutil.rmtree(live_best_dir)
        stage_dir.replace(live_best_dir)
    return True


def run_remote_training(
    *,
    accounts: tuple[str, ...],
    dataset_tar: Path,
    artifacts_dir: Path,
    colab_bin: str,
    lora_r: int = 64,
    lora_alpha: int = 64,
    enable_proj: bool = False,
    init_lora_dir: Path | None = None,
    resume_state_dir: Path | None = None,
    lr: float = 0.0,
    override_steps: int = 0,
    schedule_steps: int = 0,
    valid_interval: int = 0,
    batch_size: int = 0,
    grad_accum_steps: int = 0,
    allow_hparams_drift: bool = False,
    pack_latest_state: bool = False,
    skip_ab_eval: bool = False,
    allow_t4: bool = False,
    pool_free: bool = False,
    pool_offset: int = 0,
    disconnect_on_finish: bool = False,
    session_name: str = "voxcpm_kh_lora",
) -> dict[str, Any]:
    if not dataset_tar.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {dataset_tar}")
    if init_lora_dir is not None and resume_state_dir is not None:
        raise ValueError("--init-lora and --resume-state are mutually exclusive")
    resume_required_files = (
        "lora_weights.safetensors",
        "lora_config.json",
        "optimizer.pth",
        "scheduler.pth",
        "training_state.json",
    )
    resume_step = 0
    resume_check: dict[str, Any] | None = None
    eff_batch_size = int(batch_size)
    eff_grad_accum = int(grad_accum_steps)
    if resume_state_dir is not None:
        missing = [f for f in resume_required_files if not (resume_state_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Resume state dir {resume_state_dir} missing required files: {missing}")
        resume_step = int(json.loads((resume_state_dir / "training_state.json").read_text(encoding="utf-8"))["step"])
        if override_steps > 0 and override_steps <= resume_step:
            raise ValueError(f"--override-steps ({override_steps}) must be > resume_step ({resume_step})")
        print(f"[resume] Validated local resume state at {resume_state_dir} (step={resume_step})", flush=True)
        resume_check = validate_resume_consistency(
            resume_state_dir,
            resume_step,
            batch_size=eff_batch_size,
            grad_accum_steps=eff_grad_accum,
            lr=lr,
            schedule_steps=schedule_steps,
            allow_hparams_drift=allow_hparams_drift,
        )
        eff_batch_size = int(resume_check["batch_size"])
        eff_grad_accum = int(resume_check["grad_accum_steps"])
    pool = ColabPool()
    picked = discover_browser_gpu(pool, accounts, colab_bin, allow_t4=allow_t4)
    endpoint = ""
    accel = "GPU"
    keep_backend = not disconnect_on_finish
    if picked is not None:
        acct, sess = picked
        endpoint = str(sess.get("endpoint") or "")
        accel = str(sess.get("accelerator") or "GPU").upper()
        profile = pool.get_profile(acct, resolve_email=False)
        env = profile.build_env(include_proxy=False)
        adopt_session(profile, session_name, endpoint, accel)
    elif pool_free:
        profile = pool.allocate_session(
            colab_bin,
            session_name,
            gpu="T4",
            wait_cycles=2,
            cooldown_s=20.0,
            start_offset=pool_offset,
            allow_free_fallback=False,
            account="",
        )
        env = profile.build_env(include_proxy=False)
        accel = "T4"
        keep_backend = False
    else:
        raise RuntimeError(
            f"No browser-connected G4/A100/L4 runtime found across {list(accounts)}. "
            "Connect G4 (or A100) in Google Colab browser first, or pass --pool-free."
        )
    hf_token = read_env_value("HF_TOKEN", DEFAULT_ENV_PATH) or ""
    has_init_lora = False
    has_resume_state = False
    try:
        with tempfile.TemporaryDirectory(prefix="voxcpm_push_") as td:
            td_p = Path(td)
            vb_tar = build_voice_bank_anchors_tar(td_p / "vb_anchors.tar.gz")
            try:
                _exec_py(
                    colab_bin,
                    env,
                    session_name,
                    f"import os, shutil; shutil.rmtree({REMOTE_WORK_DIR!r}, ignore_errors=True); os.makedirs({REMOTE_WORK_DIR!r}, exist_ok=True); print('READY')",
                )
            except Exception as init_exc:
                if "not found" in str(init_exc).lower():
                    adopt_session(profile, session_name, endpoint or "pool", accel)
                    _exec_py(
                        colab_bin,
                        env,
                        session_name,
                        f"import os, shutil; shutil.rmtree({REMOTE_WORK_DIR!r}, ignore_errors=True); os.makedirs({REMOTE_WORK_DIR!r}, exist_ok=True); print('READY')",
                    )
                else:
                    raise
            print(f"[upload] Uploading dataset ({dataset_tar.stat().st_size / (1024*1024):.1f} MB)...", flush=True)
            upload_file_chunked(colab_bin, session_name, dataset_tar, f"{REMOTE_WORK_DIR}/dataset.tar.gz", td_p, env=env)
            upload_file_chunked(colab_bin, session_name, vb_tar, f"{REMOTE_WORK_DIR}/vb_anchors.tar.gz", td_p, env=env)
            if resume_state_dir is not None:
                resume_tar = td_p / "resume_state.tar.gz"
                with tarfile.open(resume_tar, "w:gz") as tf:
                    for fname in resume_required_files:
                        tf.add(resume_state_dir / fname, arcname=fname)
                print(
                    f"[upload] Uploading full resume state ({resume_tar.stat().st_size / (1024*1024):.1f} MB, step={resume_step}) from {resume_state_dir}...",
                    flush=True,
                )
                upload_file_chunked(colab_bin, session_name, resume_tar, f"{REMOTE_WORK_DIR}/resume_state.tar.gz", td_p, env=env)
                has_resume_state = True
            elif init_lora_dir is not None and (init_lora_dir / "lora_weights.safetensors").is_file():
                init_tar = td_p / "init_lora.tar.gz"
                with tarfile.open(init_tar, "w:gz") as tf:
                    tf.add(init_lora_dir / "lora_weights.safetensors", arcname="lora_weights.safetensors")
                    cfg_p = init_lora_dir / "lora_config.json"
                    if cfg_p.is_file():
                        tf.add(cfg_p, arcname="lora_config.json")
                print(f"[upload] Uploading warm-start init LoRA ({init_tar.stat().st_size / (1024*1024):.1f} MB) from {init_lora_dir}...", flush=True)
                upload_file_chunked(colab_bin, session_name, init_tar, f"{REMOTE_WORK_DIR}/init_lora.tar.gz", td_p, env=env)
                has_init_lora = True
            upload_file_chunked(colab_bin, session_name, DEFAULT_REMOTE_WORKER, f"{REMOTE_WORK_DIR}/remote_train_voxcpm.py", td_p, env=env)

        # Launch remote trainer detached so kernel WebSocket blips never kill GPU training.
        extra_flags = ""
        if enable_proj:
            extra_flags += "--enable-proj "
        if has_resume_state:
            extra_flags += f"--resume-state-tar {REMOTE_WORK_DIR}/resume_state.tar.gz "
        elif has_init_lora:
            extra_flags += f"--init-lora-tar {REMOTE_WORK_DIR}/init_lora.tar.gz "
        if lr > 0:
            extra_flags += f"--lr {float(lr)} "
        if schedule_steps > 0:
            extra_flags += f"--schedule-steps {int(schedule_steps)} "
        if valid_interval > 0:
            extra_flags += f"--valid-interval {int(valid_interval)} "
        if eff_batch_size > 0:
            extra_flags += f"--batch-size {int(eff_batch_size)} "
        if eff_grad_accum > 0:
            extra_flags += f"--grad-accum-steps {int(eff_grad_accum)} "
        if pack_latest_state:
            extra_flags += "--pack-latest-state "
        if skip_ab_eval:
            extra_flags += "--skip-ab-eval "
        launch_code = f"""
import os, subprocess, pathlib
w = pathlib.Path({REMOTE_WORK_DIR!r})
log_p = w / "train_driver.log"
rc_p = w / "train_driver.rc"
pid_p = w / "train_driver.pid"
env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
if {hf_token!r}:
    env["HF_TOKEN"] = {hf_token!r}
    env["HUGGING_FACE_HUB_TOKEN"] = {hf_token!r}
cmd = (
    f"python3 -u {{w}}/remote_train_voxcpm.py "
    f"--dataset-tar {{w}}/dataset.tar.gz "
    f"--vb-tar {{w}}/vb_anchors.tar.gz "
    f"--output-tar /content/voxcpm2_khmer_dub_lora.tar.gz "
    f"--lora-r {int(lora_r)} --lora-alpha {int(lora_alpha)} {extra_flags}--override-steps {int(override_steps)} "
    f"> {{log_p}} 2>&1; echo $? > {{rc_p}}"
)
proc = subprocess.Popen(["bash", "-lc", cmd], env=env, start_new_session=True)
pid_p.write_text(str(proc.pid))
print("LAUNCHED_PID=" + str(proc.pid))
"""
        out = _exec_py(colab_bin, env, session_name, launch_code, timeout=60)
        print(out.strip(), flush=True)

        # Poll remote log incrementally until train_driver.rc appears.
        offset = 0
        deadline = time.time() + 4 * 3600
        rc_val: int | None = None
        live_best_val: float | None = None
        live_best_step: int = -1
        live_best_dir = artifacts_dir / "live_best"
        not_found_streak = 0
        session_dead = False
        resume_lr_checked = False
        while time.time() < deadline:
            time.sleep(20)
            poll_code = f"""
import json, pathlib, subprocess
w = pathlib.Path({REMOTE_WORK_DIR!r})
log_p = w / "train_driver.log"
rc_p = w / "train_driver.rc"
pid_p = w / "train_driver.pid"
data = ""
new_off = {offset}
if log_p.is_file():
    raw = log_p.read_bytes()
    if len(raw) > {offset}:
        data = raw[{offset}:].decode("utf-8", errors="replace")
        new_off = len(raw)
rc = rc_p.read_text().strip() if rc_p.is_file() else None
alive = False
if pid_p.is_file():
    pid = pid_p.read_text().strip()
    if pid.isdigit():
        p = subprocess.run(["bash", "-lc", f"kill -0 {{pid}} 2>/dev/null"], check=False)
        alive = (p.returncode == 0)
print("POLL_JSON:" + json.dumps({{"off": new_off, "rc": rc, "alive": alive, "text": data[-6000:]}}))
"""
            try:
                pout = _exec_py(colab_bin, env, session_name, poll_code, timeout=90)
                not_found_streak = 0
            except Exception as exc:
                msg = str(exc)
                if "not found" in msg.lower():
                    not_found_streak += 1
                    if not_found_streak <= 2:
                        try:
                            adopt_session(profile, session_name, endpoint or "pool", accel)
                        except Exception:
                            pass
                    if not_found_streak >= 3:
                        try:
                            live_sess = pool.list_active_sessions(profile.name, colab_bin, timeout_s=12.0)
                        except Exception:
                            live_sess = []
                        if not live_sess:
                            print(
                                f"[poll] Colab VM for '{profile.name}' is gone (preempted/reclaimed); stopping poll loop.",
                                flush=True,
                            )
                            session_dead = True
                            break
                print(f"[poll] transient warning: {exc}", flush=True)
                continue
            for line in pout.splitlines():
                if line.startswith("POLL_JSON:"):
                    info = json.loads(line.split("POLL_JSON:", 1)[1])
                    offset = int(info["off"])
                    chunk_text = str(info["text"] or "")
                    if chunk_text:
                        print(chunk_text, end="" if chunk_text.endswith("\n") else "\n", flush=True)
                        if resume_step > 0 and not resume_lr_checked and resume_check is not None:
                            first_lr = parse_first_train_lr(chunk_text)
                            if first_lr is not None:
                                obs_step, obs_lr = first_lr
                                exp_lr = float(resume_check["expected_lr"])
                                tol = max(2e-6, float(resume_check["base_lr"]) * 0.05)
                                if abs(obs_lr - exp_lr) <= tol:
                                    print(
                                        f"[resume-lr-check] OK: step {obs_step} observed lr={obs_lr:.6g} matches expected {exp_lr:.6g}",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        f"[resume-lr-check] ALERT: step {obs_step} observed lr={obs_lr:.6g} differs from expected {exp_lr:.6g} (tol={tol:.6g})!",
                                        flush=True,
                                    )
                                resume_lr_checked = True
                        for v_step, v_loss in parse_val_loss_events(chunk_text):
                            if v_step > 0 and (live_best_val is None or v_loss < live_best_val):
                                try:
                                    if _pull_live_best_checkpoint(
                                        colab_bin, env, session_name, v_step, v_loss, live_best_dir
                                    ):
                                        live_best_val = v_loss
                                        live_best_step = v_step
                                        print(
                                            f"[live-backup] Saved new best step {v_step} (val_loss={v_loss:.6f}) to {live_best_dir}",
                                            flush=True,
                                        )
                                except Exception as lb_exc:
                                    print(f"[live-backup] warning (non-fatal): {lb_exc}", flush=True)
                    if info["rc"] is not None and info["rc"] != "":
                        rc_val = int(info["rc"])
                        break
                    if not info["alive"] and info["rc"] in (None, ""):
                        raise RuntimeError("Remote VoxCPM training driver exited without writing train_driver.rc")
            if rc_val is not None:
                break
        if session_dead:
            if (live_best_dir / "lora_weights.safetensors").is_file():
                artifacts_dir.mkdir(parents=True, exist_ok=True)
                best_dst = artifacts_dir / "best_lora"
                if best_dst.exists():
                    shutil.rmtree(best_dst)
                shutil.copytree(live_best_dir, best_dst)
                summary = {
                    "salvaged_from_live_best": True,
                    "checkpoint": {
                        "chosen_step": live_best_step,
                        "chosen_val_loss": live_best_val,
                        "chosen_dir": f"step_{live_best_step:07d}",
                    },
                    "gpu": accel,
                }
                (artifacts_dir / "training_summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[salvage] Returned live-backed-up best_lora (step {live_best_step}, val_loss={live_best_val:.6f}).",
                    flush=True,
                )
                return summary
            raise RuntimeError(
                f"Colab VM on '{profile.name}' was reclaimed before any best checkpoint was backed up."
            )
        salvaged = False
        if rc_val != 0:
            salvage_code = """
import pathlib, tarfile
out = pathlib.Path('/content/voxcpm2_khmer_dub_lora.tar.gz')
best = pathlib.Path('/content/voxcpm_train/best_lora')
summ = pathlib.Path('/content/voxcpm_train/training_summary.json')
ab = pathlib.Path('/content/voxcpm_train/ab_eval')
if out.is_file() and out.stat().st_size > 1024:
    print('SALVAGE_READY:TAR')
elif (best / 'lora_weights.safetensors').is_file():
    tmp = out.with_suffix('.tar.gz.salvage')
    with tarfile.open(tmp, 'w:gz') as tf:
        tf.add(best, arcname='best_lora')
        if summ.is_file():
            tf.add(summ, arcname='training_summary.json')
        if ab.is_dir() and any(ab.iterdir()):
            tf.add(ab, arcname='ab_eval')
    tmp.replace(out)
    print('SALVAGE_READY:BEST_LORA')
else:
    print('SALVAGE_NONE')
"""
            try:
                sout = _exec_py(colab_bin, env, session_name, salvage_code, timeout=120)
                if "SALVAGE_READY:" in sout:
                    print(f"[salvage] Found verified best_lora on Colab despite rc={rc_val}; downloading...", flush=True)
                    salvaged = True
            except Exception as salvage_exc:
                print(f"[salvage] Remote salvage check failed: {salvage_exc}", flush=True)
            if not salvaged:
                raise RuntimeError(f"Remote VoxCPM training failed with exit code {rc_val}")

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        local_tar = artifacts_dir / "voxcpm2_khmer_dub_lora.tar.gz"
        print("[download] Pulling trained LoRA bundle from Colab...", flush=True)
        with tempfile.TemporaryDirectory(prefix="voxcpm_dl_") as dl_td:
            try:
                download_file_chunked(
                    colab_bin,
                    session_name,
                    "/content/voxcpm2_khmer_dub_lora.tar.gz",
                    local_tar,
                    Path(dl_td),
                    env=env,
                )
            except Exception as dl_exc:
                if "not found" in str(dl_exc).lower():
                    adopt_session(profile, session_name, endpoint or "pool", accel)
                    download_file_chunked(
                        colab_bin,
                        session_name,
                        "/content/voxcpm2_khmer_dub_lora.tar.gz",
                        local_tar,
                        Path(dl_td),
                        env=env,
                    )
                else:
                    raise
        summary = extract_artifact_tar(local_tar, artifacts_dir)
        print(f"[done] Extracted artifacts to {artifacts_dir}", flush=True)
        if salvaged:
            lv = summary.get("load_verify") if isinstance(summary, dict) else None
            if isinstance(lv, dict) and lv.get("skipped") == 0 and int(lv.get("loaded", 0)) > 0:
                print("[salvage] Salvaged verified best_lora successfully.", flush=True)
                return summary
            raise RuntimeError(f"Remote VoxCPM training failed with exit code {rc_val} (salvaged bundle lacks clean load_verify)")
        return summary
    finally:
        safe_stop_colab_session(
            colab_bin,
            session_name,
            env=env,
            keep_backend=keep_backend,
        )


def run_self_test() -> None:
    # 1. GPU ranking prefers G4 > A100 > H100 > L4 and rejects T4 unless allow_t4=True
    picked = pick_best_browser_gpu(
        {
            "acc11": [{"endpoint": "e_l4", "accelerator": "L4"}],
            "acc12": [{"endpoint": "e_a100", "accelerator": "A100"}],
        }
    )
    assert picked == ("acc12", {"endpoint": "e_a100", "accelerator": "A100"}), picked
    picked_g4 = pick_best_browser_gpu(
        {
            "acc11": [{"endpoint": "e_a100", "accelerator": "A100"}],
            "pro_chumlayan": [{"endpoint": "e_g4", "accelerator": "G4"}],
        }
    )
    assert picked_g4 == ("pro_chumlayan", {"endpoint": "e_g4", "accelerator": "G4"}), picked_g4
    assert pick_best_browser_gpu({"acc4": [{"endpoint": "e_t4", "accelerator": "T4"}]}) is None
    assert pick_best_browser_gpu({"acc4": [{"endpoint": "e_t4", "accelerator": "T4"}]}, allow_t4=True) is not None

    # 2. Remote hparams scaling check
    sys.path.insert(0, str(TRAINING_DIR))
    import remote_train_voxcpm as rtv

    hp_g4 = rtv.compute_gpu_hparams(94.9, 900)
    assert hp_g4["batch_size"] == 8 and hp_g4["grad_accum_steps"] == 2 and hp_g4["max_batch_tokens"] == 20480, hp_g4
    hp_a80 = rtv.compute_gpu_hparams(79.2, 900)
    assert hp_a80["batch_size"] == 4 and hp_a80["grad_accum_steps"] == 4 and hp_a80["max_batch_tokens"] == 12288, hp_a80
    hp_a40 = rtv.compute_gpu_hparams(39.6, 900)
    assert hp_a40["batch_size"] == 2 and hp_a40["grad_accum_steps"] == 8 and hp_a40["max_batch_tokens"] == 8192, hp_a40
    hp_l4 = rtv.compute_gpu_hparams(22.5, 900)
    assert hp_l4["batch_size"] == 1 and hp_l4["grad_accum_steps"] == 16 and hp_l4["max_batch_tokens"] == 5120, hp_l4

    cfg = rtv.build_lora_yaml(
        pretrained_path="/tmp/base",
        train_manifest="/tmp/train.jsonl",
        val_manifest="/tmp/val.jsonl",
        save_path="/tmp/out",
        hp=hp_g4,
    )
    assert cfg["sample_rate"] == 16000 and cfg["out_sample_rate"] == 48000
    assert cfg["lora"]["enable_lm"] is True and cfg["lora"]["enable_dit"] is True
    assert cfg["distribute"] is True and cfg["hf_model_id"] == "ravuthz/VoxCPM2-khmer"
    print("push_and_train_voxcpm_colab self-test PASSED")


def main() -> None:
    p = argparse.ArgumentParser(description="Adopt browser G4/A100 Colab runtime and train VoxCPM2-khmer LoRA")
    p.add_argument("--account", default="", help="Optional single account override (default scans acc11,acc12,pro_chumlayan)")
    p.add_argument("--probe-only", action="store_true", help="List detected browser GPU sessions and exit")
    p.add_argument("--dataset-tar", default=str(DEFAULT_DATASET_TAR))
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    p.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--enable-proj", action="store_true")
    p.add_argument("--init-lora", default="", help="Optional local LoRA dir to warm-start continual fine-tuning")
    p.add_argument("--resume-state", default="", help="Optional local latest_state dir for full optimizer/scheduler resume")
    p.add_argument("--lr", type=float, default=0.0, help="Optional learning rate override (>0)")
    p.add_argument("--override-steps", type=int, default=0)
    p.add_argument("--schedule-steps", type=int, default=0, help="Optional cosine scheduler horizon max_steps (>0)")
    p.add_argument("--valid-interval", type=int, default=0, help="Optional validation/save interval (>0)")
    p.add_argument("--batch-size", type=int, default=0, help="Optional explicit batch_size lock (>0)")
    p.add_argument("--grad-accum-steps", type=int, default=0, help="Optional explicit grad_accum_steps lock (>0)")
    p.add_argument("--allow-hparams-drift", action="store_true", help="Warn instead of blocking if resumed chunk hparams differ")
    p.add_argument("--pack-latest-state", action="store_true", help="Download latest_state/ with optimizer/scheduler for chunked resume")
    p.add_argument("--skip-ab-eval", action="store_true", help="Skip A/B evaluation on intermediate chunks")
    p.add_argument("--allow-t4", action="store_true")
    p.add_argument("--pool-free", action="store_true", help="Allocate a Free-tier T4 from ColabPool if no browser G4/A100/L4 is attached")
    p.add_argument("--pool-offset", type=int, default=0, help="Starting account offset for --pool-free")
    p.add_argument("--disconnect-on-finish", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    accounts = (args.account.strip(),) if args.account.strip() else DEFAULT_CANDIDATE_ACCOUNTS
    if args.probe_only:
        pool = ColabPool()
        found = {}
        for acct in accounts:
            try:
                found[acct] = pool.list_active_sessions(acct, args.colab_bin, timeout_s=12.0)
            except Exception as exc:
                found[acct] = [{"error": str(exc)}]
        picked = discover_browser_gpu(pool, accounts, args.colab_bin, allow_t4=args.allow_t4)
        print(json.dumps({"sessions": found, "picked": picked}, indent=2))
        return

    summary = run_remote_training(
        accounts=accounts,
        dataset_tar=Path(args.dataset_tar),
        artifacts_dir=Path(args.artifacts_dir),
        colab_bin=args.colab_bin,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        enable_proj=bool(args.enable_proj),
        init_lora_dir=Path(args.init_lora) if args.init_lora.strip() else None,
        resume_state_dir=Path(args.resume_state) if args.resume_state.strip() else None,
        lr=args.lr,
        override_steps=args.override_steps,
        schedule_steps=args.schedule_steps,
        valid_interval=args.valid_interval,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        allow_hparams_drift=bool(args.allow_hparams_drift),
        pack_latest_state=bool(args.pack_latest_state),
        skip_ab_eval=bool(args.skip_ab_eval),
        allow_t4=args.allow_t4,
        pool_free=bool(args.pool_free),
        pool_offset=args.pool_offset,
        disconnect_on_finish=args.disconnect_on_finish,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
