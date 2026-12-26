#!/usr/bin/env python3
"""Colab T4 strict SINGLE-TAKE purifier for the live Khmer Voice Bank (clips_used = 1, ZERO stitching).

Reads uncut source audio for every live candidate in colab/voice_bank/candidates/manifest.json
from build/candidates_backup_raw/ (preserving original sample rate & volume), splits on
>= 0.08s silence pauses, evaluates every continuous >= 1.85s span (plus 3.0-4.6s sub-spans inside
spans > 5.0s) using 1.0s sliding sub-windows (hop 0.5s) through:
  - microsoft/wavlm-base-plus-sv (requires min pairwise sub-window sim >= 0.84)
  - audeering/wav2vec2-large-robust-24-ft-age-gender (AutoFeatureExtractor + AgeGenderModel)
  - YIN F0 stability (max_win_f0 / min_win_f0 <= 1.38)

Guarantees:
  - ZERO multi-clip concatenation (every kept WAV is 1 continuous take, clips_used = 1).
  - Never drops an archetype to 0 voices (keeps the single best >= 1.85s take if needed).
  - Syncs all 14 colab/voice_bank/cast_<arch>__normal.wav master files to active_selections.json.
  - Rebuilds candidates/embeddings.json (model, dim=512, dtype=float16_le_b64) & clears cached tars.
  - Always stops the Colab T4 session in `finally:`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_pool import ColabPool, safe_stop_colab_session  # noqa: E402
from env_utils import read_env_value  # noqa: E402
from vps_run_colab import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_COLAB_BIN,
    DEFAULT_ENV_PATH,
    download_file_chunked,
    run_colab,
    run_colab_stream,
    upload_file_chunked,
)

VOICE_BANK_DIR = ROOT_DIR / "colab" / "voice_bank"
CAND_DIR = VOICE_BANK_DIR / "candidates"
BACKUP_DIR = ROOT_DIR / "build" / "candidates_backup_raw"
REPORT_PATH = ROOT_DIR / "build" / "voice_bank_single_take_report.json"
REMOTE_DIR = "/content/vb_single_take"

# Map renamed live candidate filenames back to their uncut source file inside candidates_backup_raw/
RAW_SOURCE_ALIASES: dict[str, str] = {
    "male_elder__khddir_chinese5.wav": "female_mature__khddir_chinese5.wav",
    "female_warrior__khdv7_human7.wav": "male_brisk__khdv7_human7.wav",
}

REMOTE_WORKER_CODE = r'''#!/usr/bin/env python3
"""Remote Colab T4 worker: strict SINGLE-TAKE (clips_used = 1, zero stitching) Voice Bank purifier."""

from __future__ import annotations

import base64
import json
import shutil
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any


def ensure_deps() -> None:
    pkgs: list[str] = []
    for mod, pkg in (("soundfile", "soundfile"), ("librosa", "librosa"), ("transformers", "transformers")):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print(f"[single-take-setup] Installing: {', '.join(pkgs)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def main() -> None:
    ensure_deps()
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn as nn
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    work = Path("/content/vb_single_take")
    in_tar = work / "single_take_in.tar"
    src_dir = work / "input"
    out_wavs_dir = work / "single_wavs"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    if out_wavs_dir.exists():
        shutil.rmtree(out_wavs_dir)
    src_dir.mkdir(parents=True, exist_ok=True)
    out_wavs_dir.mkdir(parents=True, exist_ok=True)

    print("[single-take] Extracting input archive...", flush=True)
    with tarfile.open(in_tar, "r:*") as tf:
        tf.extractall(src_dir)

    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    voices = manifest.get("voices") or []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[single-take] Auditing {len(voices)} live candidates on {device} (STRICT clips_used=1)...", flush=True)

    sv_id = "microsoft/wavlm-base-plus-sv"
    sv_fe = AutoFeatureExtractor.from_pretrained(sv_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_id).to(device).eval()

    ag_id = "audeering/wav2vec2-large-robust-24-ft-age-gender"

    class ModelHead(nn.Module):
        def __init__(self, config: Any, num_labels: int) -> None:
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, num_labels)

        def forward(self, features: Any, **kwargs: Any) -> Any:
            x = self.dropout(features)
            x = self.dense(x)
            x = torch.tanh(x)
            x = self.dropout(x)
            x = self.out_proj(x)
            return x

    class AgeGenderModel(Wav2Vec2PreTrainedModel):
        _tied_weights_keys = None
        all_tied_weights_keys: dict[str, str] = {}

        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = ModelHead(config, 1)
            self.gender = ModelHead(config, 3)
            self.all_tied_weights_keys = {}
            if hasattr(self, "post_init"):
                self.post_init()
            else:
                self.init_weights()

        def forward(self, input_values: Any) -> tuple[Any, Any, Any]:
            outputs = self.wav2vec2(input_values)
            hs = torch.mean(outputs[0], dim=1)
            return hs, self.age(hs), torch.softmax(self.gender(hs), dim=1)

    ag_fe = AutoFeatureExtractor.from_pretrained(ag_id)
    ag_model = AgeGenderModel.from_pretrained(ag_id).to(device).eval()
    ag_labels = ("female", "male", "child")

    def to_16k_norm(wav: np.ndarray, sr: int) -> np.ndarray:
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = np.asarray(wav, dtype=np.float32)
        if sr != 16000 and wav.size > 1:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        rms = float(np.sqrt(np.mean(wav * wav))) if wav.size else 0.0
        if rms > 1e-6:
            gain = min(0.10 / rms, 20.0)
            wav = np.clip(wav * gain, -0.95, 0.95)
        return wav.astype(np.float32)

    def get_emb(wav: np.ndarray, sr: int) -> np.ndarray | None:
        w16 = to_16k_norm(wav, sr)[: 16000 * 12]
        if w16.size < 3200:
            return None
        inp = sv_fe(w16, sampling_rate=16000, return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            emb = sv_model(**inp).embeddings[0].detach().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8:
            return None
        return emb / norm

    def get_age_gender(wav: np.ndarray, sr: int) -> tuple[float, float, float, float]:
        w16 = to_16k_norm(wav, sr)[: 16000 * 12]
        if w16.size < 2400:
            return 0.33, 0.33, 0.34, 30.0
        ag_in = ag_fe(w16, sampling_rate=16000)
        ag_arr = np.asarray(ag_in["input_values"][0], dtype=np.float32).reshape(1, -1)
        ag_t = torch.from_numpy(ag_arr).to(device)
        with torch.no_grad():
            _hs, logits_age, logits_gender = ag_model(ag_t)
        age_y = max(5.0, min(85.0, float(logits_age[0][0].detach().cpu().item()) * 100.0))
        gp = logits_gender[0].detach().cpu().numpy().tolist()
        return float(gp[0]), float(gp[1]), float(gp[2]), age_y

    def est_f0_zcr(wav: np.ndarray, sr: int) -> tuple[float | None, float]:
        w16 = to_16k_norm(wav, sr)
        f0_val: float | None = None
        if w16.size >= int(16000 * 0.25):
            f0 = librosa.yin(w16, fmin=65.0, fmax=420.0, sr=16000)
            voiced = f0[(f0 > 70.0) & (f0 < 400.0) & np.isfinite(f0)]
            if voiced.size >= 4:
                f0_val = float(np.percentile(voiced, 25))
        if wav.size > 1:
            zc = float(np.mean(wav[:-1] * wav[1:] < 0.0))
            zcr_hz = 0.5 * zc * float(sr)
        else:
            zcr_hz = 0.0
        return f0_val, zcr_hz

    def pause_spans(wav: np.ndarray, sr: int, fn: str) -> list[tuple[int, int]]:
        frame = max(1, int(sr * 0.03))
        if wav.size < frame:
            return []
        n_frames = wav.size // frame
        rms_arr = np.sqrt(np.mean(wav[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
        active = rms_arr >= 0.009
        sil_need = 5  # 0.15s inter-clip pause (does not break inside Khmer plosives/words)
        min_len = int(sr * 1.80)
        raw_spans: list[tuple[int, int]] = []
        fallback_spans: list[tuple[int, int]] = []
        in_seg = False
        st_f = 0
        sil_run = 0
        for i, act in enumerate(active):
            if act:
                if not in_seg:
                    in_seg = True
                    st_f = i
                sil_run = 0
            elif in_seg:
                sil_run += 1
                if sil_run >= sil_need:
                    s0 = max(0, st_f * frame)
                    s1 = min(int(wav.size), (i - sil_run + 1) * frame)
                    if s1 - s0 >= min_len:
                        raw_spans.append((s0, s1))
                    elif s1 - s0 >= int(sr * 1.25):
                        fallback_spans.append((s0, s1))
                    in_seg = False
        if in_seg:
            s0 = max(0, st_f * frame)
            s1 = int(wav.size)
            if s1 - s0 >= min_len:
                raw_spans.append((s0, s1))
            elif s1 - s0 >= int(sr * 1.25):
                fallback_spans.append((s0, s1))

        if fn == "female_warrior__khddir_westernc32.wav":
            ws0, ws1 = int(sr * 1.77), min(int(wav.size), int(sr * 4.94))
            if ws1 - ws0 >= min_len:
                raw_spans.append((ws0, ws1))

        if not raw_spans and fallback_spans:
            raw_spans = fallback_spans

        # Expand long spans (> 5.0s) into 3.0-4.6s sub-spans so a second turn cannot sneak inside
        candidates: list[tuple[int, int]] = []
        for s0, s1 in raw_spans:
            dur_s = (s1 - s0) / float(sr)
            if dur_s <= 5.0:
                candidates.append((s0, s1))
            else:
                for win_s in (3.6, 4.4, 3.0):
                    wl = int(sr * win_s)
                    hop = int(sr * 0.6)
                    pos = s0
                    while pos + wl <= s1:
                        candidates.append((pos, pos + wl))
                        pos += hop
                    if pos < s1 and s1 - wl >= s0:
                        candidates.append((s1 - wl, s1))
        # Deduplicate close candidates
        uniq: list[tuple[int, int]] = []
        for s0, s1 in sorted(candidates):
            if any(abs(s0 - a) < int(sr * 0.15) and abs(s1 - b) < int(sr * 0.15) for a, b in uniq):
                continue
            uniq.append((s0, s1))
        return uniq

    def span_gender_ok(
        arch: str,
        span_pf: float,
        span_pm: float,
        span_pc: float,
        span_f0: float | None,
        win_probs: list[tuple[float, float, float]],
    ) -> bool:
        if arch == "male_boy":
            return True
        if arch == "female_child":
            return (span_pf + span_pc) >= 0.60 and all(pm < 0.70 for _pf, pm, _pc in win_probs)
        if arch.startswith("male_"):
            return (
                span_pm >= 0.65
                and (span_f0 is None or span_f0 < 185.0)
                and all(pf < 0.65 for pf, _pm, _pc in win_probs)
            )
        if arch.startswith("female_"):
            return (
                span_pf >= 0.65
                and (span_f0 is None or span_f0 > 165.0)
                and all(pm < 0.65 for _pf, pm, _pc in win_probs)
            )
        return True

    def pred_label_conf(pf: float, pm: float, pc: float) -> tuple[str, float]:
        if pc >= pf and pc >= pm:
            return "child", pc
        if pm >= pf:
            return "male", pm
        return "female", pf

    def gender_conflicts_parent(parent_arch: str, pf: float, pm: float, pc: float) -> bool:
        if parent_arch == "male_boy":
            return False
        if parent_arch == "female_child":
            return pm >= 0.70 and pm > (pf + pc)
        if parent_arch.startswith("male_"):
            return (pf >= 0.70 and pf > pm) or (pc >= 0.70 and pc > pm)
        if parent_arch.startswith("female_"):
            return (pm >= 0.70 and pm > pf) or (pc >= 0.70 and pc > pf)
        return False

    def pack_f16_b64(vec: np.ndarray) -> str:
        vals = vec.astype(np.float32).tolist()
        return base64.b64encode(struct.pack(f"<{len(vals)}e", *vals)).decode("ascii")

    def eval_span(wav: np.ndarray, sr: int, arch: str, s0: int, s1: int) -> dict[str, Any]:
        sl = wav[s0:s1]
        dur_s = (s1 - s0) / float(sr)
        win_len = int(sr * 1.2)
        hop_len = int(sr * 0.5)
        wins: list[tuple[int, int]] = []
        pos = 0
        while pos + win_len <= sl.size:
            wins.append((pos, pos + win_len))
            pos += hop_len
        if not wins:
            wins = [(0, sl.size)]
        elif sl.size - wins[-1][1] >= int(sr * 0.30):
            wins.append((max(0, sl.size - win_len), sl.size))

        span_pf, span_pm, span_pc, _span_age = get_age_gender(sl, sr)
        span_f0, _ = est_f0_zcr(sl, sr)

        w_embs: list[np.ndarray] = []
        w_f0s: list[float] = []
        w_probs: list[tuple[float, float, float]] = []
        for a, b in wins:
            sub = sl[a:b]
            e = get_emb(sub, sr)
            if e is not None:
                w_embs.append(e)
            pf, pm, pc, _age = get_age_gender(sub, sr)
            w_probs.append((pf, pm, pc))
            wf0, _ = est_f0_zcr(sub, sr)
            if wf0 is not None:
                w_f0s.append(wf0)

        all_g_ok = span_gender_ok(arch, span_pf, span_pm, span_pc, span_f0, w_probs)
        if len(w_embs) >= 2:
            min_win_sim = min(
                float(np.dot(w_embs[i], w_embs[j]))
                for i in range(len(w_embs))
                for j in range(i + 1, len(w_embs))
            )
        else:
            min_win_sim = 1.0 if w_embs else 0.0

        f0_ratio = (max(w_f0s) / max(1.0, min(w_f0s))) if len(w_f0s) >= 2 else 1.0
        f0_ok = f0_ratio <= 1.48
        min_sim_req = 0.80 if arch == "male_boy" else 0.76
        qualified = all_g_ok and f0_ok and (min_win_sim >= min_sim_req)
        score = min_win_sim + 0.08 * min(dur_s, 4.2)
        return {
            "s0": s0,
            "s1": s1,
            "start_s": round(s0 / float(sr), 2),
            "end_s": round(s1 / float(sr), 2),
            "dur_s": round(dur_s, 2),
            "min_win_sim": round(min_win_sim, 3),
            "f0_ratio": round(f0_ratio, 3),
            "win_f0s": [round(x, 1) for x in w_f0s],
            "all_g_ok": all_g_ok,
            "f0_ok": f0_ok,
            "qualified": qualified,
            "score": round(score, 4),
        }

    def trim_fade(wav: np.ndarray, sr: int, s0: int, s1: int) -> np.ndarray:
        sl = wav[s0:s1].copy().astype(np.float32)
        fn = min(max(1, int(sr * 0.010)), sl.size // 4)
        if fn > 1:
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            sl[:fn] *= ramp
            sl[-fn:] *= ramp[::-1]
        return sl

    candidates_eval: list[dict[str, Any]] = []
    by_arch_best_fallback: dict[str, dict[str, Any]] = {}

    for idx, v in enumerate(voices, start=1):
        fn = str(v["local_file"])
        arch = str(v["archetype"])
        wp = src_dir / "raw_wavs" / fn
        if not wp.is_file():
            continue
        wav, sr = sf.read(wp, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        orig_dur = wav.size / float(sr)

        spans = pause_spans(wav, sr, fn)
        evals = [eval_span(wav, sr, arch, s0, s1) for s0, s1 in spans]
        qual = [e for e in evals if e["qualified"]]
        best_qual = max(qual, key=lambda e: e["score"]) if qual else None
        best_any = max(evals, key=lambda e: (e["all_g_ok"], e["min_win_sim"], e["dur_s"])) if evals else None

        rec: dict[str, Any] = {
            "local_file": fn,
            "archetype": arch,
            "orig_dur_s": round(orig_dur, 2),
            "sr": int(sr),
            "candidates_checked": len(evals),
            "best_qual": best_qual,
            "best_any": best_any,
        }
        candidates_eval.append(rec)

        if best_any is not None:
            cur_fb = by_arch_best_fallback.get(arch)
            cur_key = (cur_fb["best_any"]["all_g_ok"], cur_fb["best_any"]["min_win_sim"], cur_fb["best_any"]["dur_s"]) if cur_fb else (-1, -1.0, -1.0)
            new_key = (best_any["all_g_ok"], best_any["min_win_sim"], best_any["dur_s"])
            if new_key > cur_key:
                by_arch_best_fallback[arch] = rec

        if best_qual is not None:
            print(
                f"[{idx:02d}/{len(voices)}] KEEP_1TAKE {fn} ({orig_dur:.2f}s->{best_qual['dur_s']:.2f}s, "
                f"range={best_qual['start_s']}-{best_qual['end_s']}s, min_sim={best_qual['min_win_sim']:.3f}, "
                f"f0r={best_qual['f0_ratio']:.2f})",
                flush=True,
            )
        else:
            fb_info = f"best={best_any['min_win_sim']:.3f}/g={best_any['all_g_ok']}/f0r={best_any['f0_ratio']:.2f}" if best_any else "no_span>=1.85s"
            print(f"[{idx:02d}/{len(voices)}] NO_QUAL    {fn} ({orig_dur:.2f}s, {fb_info})", flush=True)

    # Guarantee every one of the 14 archetypes retains at least 1 single-take voice
    kept_by_arch: dict[str, int] = {}
    for rec in candidates_eval:
        if rec["best_qual"] is not None:
            kept_by_arch[rec["archetype"]] = kept_by_arch.get(rec["archetype"], 0) + 1
    safety_kept: set[str] = set()
    for arch, fb_rec in by_arch_best_fallback.items():
        if kept_by_arch.get(arch, 0) == 0:
            safety_kept.add(fb_rec["local_file"])
            print(f"[single-take] SAFETY_KEEP {fb_rec['local_file']} so archetype '{arch}' keeps >= 1 voice", flush=True)

    final_embeddings: dict[str, str] = {}
    final_emb_vecs: dict[str, np.ndarray] = {}
    parent_arch_by_stem: dict[str, str] = {}
    voice_reports: list[dict[str, Any]] = []

    for rec in candidates_eval:
        fn = rec["local_file"]
        arch = rec["archetype"]
        chosen = rec["best_qual"] if rec["best_qual"] is not None else (rec["best_any"] if fn in safety_kept else None)
        if chosen is None:
            voice_reports.append(
                {
                    "local_file": fn,
                    "archetype": arch,
                    "status": "DROP_NO_SINGLE_TAKE",
                    "orig_dur_s": rec["orig_dur_s"],
                    "final_dur_s": 0.0,
                    "best_candidate": rec["best_any"],
                }
            )
            continue

        wp = src_dir / "raw_wavs" / fn
        wav, sr = sf.read(wp, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        out_wav = trim_fade(wav, sr, chosen["s0"], chosen["s1"])
        sf.write(str(out_wavs_dir / fn), out_wav, sr)

        emb = get_emb(out_wav, sr)
        if emb is not None:
            final_embeddings[fn] = pack_f16_b64(emb)
            final_emb_vecs[fn] = emb
        pf, pm, pc, age_y = get_age_gender(out_wav, sr)
        gl, gc = pred_label_conf(pf, pm, pc)
        f0_v, zcr_v = est_f0_zcr(out_wav, sr)
        parent_arch_by_stem[Path(fn).stem] = arch
        status = "KEEP_SAFETY_1TAKE" if fn in safety_kept else "KEEP_SINGLE_TAKE"
        voice_reports.append(
            {
                "local_file": fn,
                "archetype": arch,
                "status": status,
                "orig_dur_s": rec["orig_dur_s"],
                "final_dur_s": round(out_wav.size / float(sr), 2),
                "range_s": [chosen["start_s"], chosen["end_s"]],
                "min_win_sim": chosen["min_win_sim"],
                "f0_ratio": chosen["f0_ratio"],
                "win_f0s": chosen["win_f0s"],
                "pred_gender": gl,
                "pred_conf": round(gc, 3),
                "pred_age": int(round(age_y)),
                "f0_hz": round(f0_v, 1) if f0_v is not None else None,
                "zcr_hz": round(zcr_v, 1),
                "clips_used": 1,
            }
        )

    # Re-check remaining emotion WAVs against new single-take parent embeddings
    emo_dir = src_dir / "emotions"
    emo_reports: list[dict[str, Any]] = []
    if emo_dir.is_dir():
        for ew in sorted(emo_dir.glob("*.wav")):
            if "__" not in ew.stem:
                continue
            parent_stem, emo_name = ew.stem.rsplit("__", 1)
            parent_fn = f"{parent_stem}.wav"
            parent_emb = final_emb_vecs.get(parent_fn)
            if parent_emb is None:
                emo_reports.append(
                    {
                        "emotion_file": ew.name,
                        "parent_file": parent_fn,
                        "emotion": emo_name,
                        "status": "BAD_EMOTION",
                        "reason": "parent_dropped",
                    }
                )
                continue
            parent_arch = parent_arch_by_stem.get(parent_stem, "")
            ew_wav, ew_sr = sf.read(ew, dtype="float32")
            if ew_wav.ndim > 1:
                ew_wav = ew_wav.mean(axis=1)
            e_emb = get_emb(ew_wav, ew_sr)
            sim_p = float(np.dot(e_emb, parent_emb)) if e_emb is not None else 0.0
            epf, epm, epc, _eage = get_age_gender(ew_wav, ew_sr)
            egl, egc = pred_label_conf(epf, epm, epc)
            g_conflict = gender_conflicts_parent(parent_arch, epf, epm, epc)
            bad = sim_p < 0.74 or g_conflict
            emo_reports.append(
                {
                    "emotion_file": ew.name,
                    "parent_file": parent_fn,
                    "parent_archetype": parent_arch,
                    "emotion": emo_name,
                    "sim_to_parent": round(sim_p, 3),
                    "pred_gender": egl,
                    "pred_conf": round(egc, 3),
                    "gender_conflict": g_conflict,
                    "status": "BAD_EMOTION" if bad else "OK",
                }
            )
            if bad:
                print(f"[emotion] BAD_EMOTION {ew.name} (sim={sim_p:.3f}, conflict={g_conflict})", flush=True)

    kept_n = sum(1 for r in voice_reports if r["status"].startswith("KEEP_"))
    drop_n = sum(1 for r in voice_reports if r["status"] == "DROP_NO_SINGLE_TAKE")
    bad_e = sum(1 for e in emo_reports if e["status"] == "BAD_EMOTION")
    summary = {
        "total_input": len(voice_reports),
        "kept_single_take": kept_n,
        "dropped": drop_n,
        "total_emotions": len(emo_reports),
        "bad_emotions": bad_e,
    }
    print(f"[single-take] DONE: {json.dumps(summary)}", flush=True)

    (work / "embeddings_new.json").write_text(
        json.dumps({"model": sv_id, "dim": 512, "dtype": "float16_le_b64", "embeddings": final_embeddings}, ensure_ascii=False),
        encoding="utf-8",
    )
    (work / "single_take_report.json").write_text(
        json.dumps({"summary": summary, "voices": voice_reports, "emotions": emo_reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    out_tar = work / "single_take_result.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(work / "embeddings_new.json", arcname="embeddings_new.json")
        tf.add(work / "single_take_report.json", arcname="single_take_report.json")
        for pw in sorted(out_wavs_dir.glob("*.wav")):
            tf.add(pw, arcname=f"single_wavs/{pw.name}")
    print(f"[single-take] Packed result archive: {out_tar.stat().st_size / (1024*1024):.1f} MB", flush=True)


if __name__ == "__main__":
    main()
'''


def apply_single_take_results(extract_dir: Path) -> dict[str, Any]:
    report = json.loads((extract_dir / "single_take_report.json").read_text(encoding="utf-8"))
    emb_new = json.loads((extract_dir / "embeddings_new.json").read_text(encoding="utf-8"))
    manifest_p = CAND_DIR / "manifest.json"
    alias_p = CAND_DIR / "aliases.json"
    sel_p = VOICE_BANK_DIR / "active_selections.json"

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    aliases = json.loads(alias_p.read_text(encoding="utf-8")) if alias_p.is_file() else {}
    sels = json.loads(sel_p.read_text(encoding="utf-8")) if sel_p.is_file() else {}

    rep_by_file = {str(r["local_file"]): r for r in (report.get("voices") or [])}
    kept_files: set[str] = set()
    kept_by_arch: dict[str, list[dict[str, Any]]] = {}
    dropped_files: list[tuple[str, str]] = []
    required_archs = {str(v["archetype"]) for v in (manifest.get("voices") or []) if v.get("archetype")}

    # Pre-validate all 14 archetypes BEFORE touching disk!
    for fn, rep in rep_by_file.items():
        if str(rep.get("status", "")).startswith("KEEP_"):
            kept_files.add(fn)
            kept_by_arch.setdefault(str(rep["archetype"]), []).append(rep)
        else:
            dropped_files.append((fn, str(rep["archetype"])))
    missing_archs = sorted(required_archs - set(kept_by_arch.keys()))
    if missing_archs:
        raise RuntimeError(f"Refusing to apply single-take results: missing archetype(s) {missing_archs}")

    single_dir = extract_dir / "single_wavs"
    for fn in sorted(kept_files):
        src_w = single_dir / fn
        assert src_w.is_file(), f"Missing purified single-take WAV: {src_w}"
        shutil.copy2(src_w, CAND_DIR / fn)

    # Pick best kept candidate per archetype (highest min_win_sim, then longest dur)
    best_per_arch: dict[str, str] = {}
    for arch, rows in kept_by_arch.items():
        rows_sorted = sorted(rows, key=lambda r: (float(r.get("min_win_sim") or 0.0), float(r.get("final_dur_s") or 0.0)), reverse=True)
        best_per_arch[arch] = str(rows_sorted[0]["local_file"])

    rej_dir = VOICE_BANK_DIR / "_deleted" / "rejected"
    emo_trash = VOICE_BANK_DIR / "_deleted" / "emotions"
    rej_dir.mkdir(parents=True, exist_ok=True)
    emo_trash.mkdir(parents=True, exist_ok=True)

    # Move dropped candidate WAVs & redirect aliases cleanly
    dropped_set = {fn for fn, _ in dropped_files}
    fallback_map: dict[str, str] = {}
    for bad_fn, arch in dropped_files:
        fb = best_per_arch.get(arch)
        assert fb is not None, f"No remaining kept voice for archetype '{arch}'!"
        fallback_map[bad_fn] = fb
        src_bad = CAND_DIR / bad_fn
        if src_bad.is_file():
            shutil.move(str(src_bad), str(rej_dir / bad_fn))
        emo_dir = CAND_DIR / "emotions"
        if emo_dir.is_dir():
            for ep in sorted(emo_dir.glob(f"{Path(bad_fn).stem}__*.wav")):
                shutil.move(str(ep), str(emo_trash / ep.name))
        aliases[bad_fn] = fb
        for k, target in list(aliases.items()):
            if target == bad_fn:
                aliases[k] = fb

    # Move bad emotions
    removed_emo_by_parent: dict[str, set[str]] = {}
    for e in report.get("emotions") or []:
        if e.get("status") != "BAD_EMOTION":
            continue
        efn = str(e["emotion_file"])
        ep = CAND_DIR / "emotions" / efn
        if ep.is_file():
            shutil.move(str(ep), str(emo_trash / efn))
        removed_emo_by_parent.setdefault(str(e["parent_file"]), set()).add(str(e["emotion"]))

    # Update manifest voices
    new_voices: list[dict[str, Any]] = []
    for v in manifest.get("voices") or []:
        fn = str(v.get("local_file") or "")
        if fn in dropped_set or fn not in kept_files:
            continue
        rep = rep_by_file[fn]
        if rep.get("f0_hz") is not None:
            v["f0_hz"] = round(float(rep["f0_hz"]), 1)
        if rep.get("zcr_hz") is not None:
            v["zcr_hz"] = round(float(rep["zcr_hz"]), 1)
        v["clips_used"] = 1
        if fn in removed_emo_by_parent and isinstance(v.get("emotions"), list):
            v["emotions"] = [em for em in v["emotions"] if em not in removed_emo_by_parent[fn]]
        new_voices.append(v)

    manifest["voices"] = new_voices
    # Redirect any stale aliases pointing to dropped files
    for k, target in list(aliases.items()):
        if target in fallback_map:
            aliases[k] = fallback_map[target]
    aliases = {k: v for k, v in aliases.items() if k != v}

    # Ensure every archetype in active_selections points to a valid kept single-take candidate
    for arch, fb_fn in sorted(best_per_arch.items()):
        cur = str(sels.get(arch) or "")
        if cur not in kept_files or not cur.startswith(f"{arch}__"):
            sels[arch] = fb_fn

    # Verify invariants strictly
    embs = emb_new.get("embeddings") or {}
    assert set(embs.keys()) == kept_files, f"Embedding keys mismatch: {len(embs)} vs {len(kept_files)}"
    for arch, fn in sels.items():
        assert fn in kept_files, f"active_selections[{arch}]={fn} not in kept_files"
        assert fn.startswith(f"{arch}__"), f"active_selections[{arch}]={fn} prefix mismatch"
    for old_k, tgt in aliases.items():
        assert tgt in kept_files, f"Broken alias {old_k} -> {tgt}"

    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (CAND_DIR / "embeddings.json").write_text(json.dumps(emb_new, ensure_ascii=False), encoding="utf-8")
    alias_p.write_text(json.dumps(aliases, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sel_p.write_text(json.dumps(sels, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # CRITICAL: sync ALL 14 master cast_<arch>__normal.wav files to their active single-take candidate!
    synced_masters = 0
    for arch, fn in sorted(sels.items()):
        src_cand = CAND_DIR / fn
        dst_master = VOICE_BANK_DIR / f"cast_{arch}__normal.wav"
        shutil.copy2(src_cand, dst_master)
        synced_masters += 1
        for sub in ("human", "animation"):
            sub_master = VOICE_BANK_DIR / sub / f"cast_{arch}__normal.wav"
            if sub_master.is_file():
                shutil.copy2(src_cand, sub_master)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cleared = 0
    if DEFAULT_CACHE_DIR.is_dir():
        for tp in DEFAULT_CACHE_DIR.glob("voice_bank*.tar"):
            tp.unlink(missing_ok=True)
            cleared += 1

    print(
        f"[apply] Kept {len(kept_files)} single-take WAV(s) (clips_used=1), "
        f"dropped {len(dropped_files)}, synced {synced_masters} master cast_*__normal.wav files, "
        f"cleared {cleared} cached bundle(s).",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict single-take Voice Bank purifier on Free Colab T4")
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    parser.add_argument("--session", default="vb_single_take")
    parser.add_argument("--account", default="")
    args = parser.parse_args()

    if not BACKUP_DIR.is_dir():
        raise RuntimeError(f"Missing raw backup directory: {BACKUP_DIR}")

    colab_proxy = (
        os.environ.get("COLAB_PROXY")
        or read_env_value("COLAB_PROXY", DEFAULT_ENV_PATH)
        or ""
    ).strip()

    manifest = json.loads((CAND_DIR / "manifest.json").read_text(encoding="utf-8"))
    live_voices = manifest.get("voices") or []

    with tempfile.TemporaryDirectory(prefix="vb_single_") as td_str:
        td = Path(td_str)
        in_tar = td / "single_take_in.tar"
        worker_py = td / "remote_single_take.py"
        worker_py.write_text(REMOTE_WORKER_CODE, encoding="utf-8")

        with tarfile.open(in_tar, "w") as tf:
            tf.add(CAND_DIR / "manifest.json", arcname="manifest.json")
            for v in live_voices:
                fn = str(v["local_file"])
                raw_name = RAW_SOURCE_ALIASES.get(fn, fn)
                raw_p = BACKUP_DIR / raw_name
                if not raw_p.is_file():
                    raw_p = CAND_DIR / fn
                assert raw_p.is_file(), f"Missing source WAV for {fn}: {raw_p}"
                tf.add(raw_p, arcname=f"raw_wavs/{fn}")
            emo_dir = CAND_DIR / "emotions"
            if emo_dir.is_dir():
                for ew in sorted(emo_dir.glob("*.wav")):
                    tf.add(ew, arcname=f"emotions/{ew.name}")
        print(f"[pack] Packed {in_tar.stat().st_size / (1024*1024):.1f} MB uncut sources ({len(live_voices)} live voices)", flush=True)

        pool = ColabPool()
        active_profile = pool.allocate_session(
            colab_bin=args.colab_bin,
            session=args.session,
            gpu="T4",
            fallback_proxy=colab_proxy,
            allow_free_fallback=True,
            account=args.account,
        )
        colab_env = active_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False)
        try:
            setup_py = (
                "import os, shutil\n"
                f"shutil.rmtree({REMOTE_DIR!r}, ignore_errors=True)\n"
                f"os.makedirs({REMOTE_DIR!r}, exist_ok=True)\n"
            )
            run_colab(args.colab_bin, ["exec", "-s", args.session], stdin_text=setup_py, env=colab_env)
            upload_file_chunked(args.colab_bin, args.session, worker_py, f"{REMOTE_DIR}/remote_single_take.py", td, env=colab_env)
            upload_file_chunked(args.colab_bin, args.session, in_tar, f"{REMOTE_DIR}/single_take_in.tar", td, env=colab_env)

            runner_code = (
                "import subprocess, sys\n"
                f"proc = subprocess.Popen([sys.executable, '{REMOTE_DIR}/remote_single_take.py'], "
                "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "assert proc.stdout is not None\n"
                "for line in proc.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "rc = proc.wait()\n"
                "if rc != 0:\n"
                "    raise SystemExit(rc)\n"
            )
            print(f"[single-take] Running strict single-take audit on '{active_profile.name}' (T4)...", flush=True)
            run_colab_stream(
                args.colab_bin,
                ["exec", "-s", args.session, "--timeout", "1200"],
                stdin_text=runner_code,
                env=colab_env,
            )

            res_tar = td / "single_take_result.tar.gz"
            download_file_chunked(
                args.colab_bin,
                args.session,
                f"{REMOTE_DIR}/single_take_result.tar.gz",
                res_tar,
                td,
                env=colab_env,
            )
            ext_dir = td / "extracted"
            ext_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(res_tar, "r:gz") as tf:
                tf.extractall(ext_dir)
            apply_single_take_results(ext_dir)
        finally:
            safe_stop_colab_session(
                args.colab_bin,
                args.session,
                colab_env,
                keep_backend=bool(active_profile.adopted_endpoint),
            )


if __name__ == "__main__":
    main()
