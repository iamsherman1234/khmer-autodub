#!/usr/bin/env python3
"""Subtitle-independent pure KHDiamond dubbed voice & style harvester.

Why this exists:
  - Many KHDiamond dubbed movies do not align cleanly to retail English `.srt` files, and slicing
    on English timestamps cuts Khmer actor sentences mid-word.
  - This harvester extracts authentic 1st-generation Cambodian dubbing performances straight from
    KHDiamond movie streams:
      1. Sequential local HLS audio slicing (no proxy contention across parallel movies).
      2. Free-tier Colab T4 `htdemucs` vocal/M&E separation + natural-pause segmentation (>=220ms
         vocal dip, 1.3s-9.5s solo lines, SNR >= 14.5 dB, F0 in [70, 380] Hz, -20 dBFS RMS).
      3. `microsoft/wavlm-base-plus-sv` speaker clustering + delivery-style tagging (`dramatic`,
         `urgent`, `warm`, `calm`, `energetic`) + `16 kHz` training clips AND `48 kHz` real
         1st-generation actor composite references (zero synthetic re-generation!).
      4. Batched multimodal `gemini-audio` verbatim spoken-Khmer transcription preserving genuine
         Cambodian dubbing phrasing & particles (`តើ`, `ហ្នឹង`, `វើយ`, `អ្ហ៎`, `ណា៎`, `មែនទេ`).
      5. Registers top clean 1st-gen KHDiamond actor references (`khddir_<kind><N>.wav`) into
         `colab/voice_bank/candidates/` (`manifest.json` + `embeddings.json`).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
AUTOSUB_ENV = Path("/home/ubuntu/apps/video/khmer-autosub-addon/.env")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_pool import ColabPool, safe_stop_colab_session  # noqa: E402
from env_utils import read_env_value  # noqa: E402
from vps_run_colab import (  # noqa: E402
    DEFAULT_COLAB_BIN,
    download_file_chunked,
    run_colab,
    upload_file_chunked,
)

DEFAULT_MANIFEST_URL = "http://127.0.0.1:7070/u/36090473/manifest.json"
DEFAULT_OUT_ROOT = ROOT_DIR / "training" / "dataset" / "khd_pure"
DEFAULT_CANDIDATES_DIR = ROOT_DIR / "colab" / "voice_bank" / "candidates"
DEFAULT_AUDIO_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite-preview,gemini-3.1-flash-lite,gemini-3.8-flash"
FREE_ACCOUNTS = ("acc4", "acc5", "acc6", "acc7", "acc8", "acc9", "acc10", "default")

DEFAULT_MOVIES = [
    {"slug": "ironman3", "khd_id": "khd:L21vdmllcy9wN3l0eXNmN3c3eWNqeXIv", "kind": "human", "style_region": "western", "offset": 900, "duration": 660},
    {"slug": "zootopia", "khd_id": "khd:L21vdmllcy96OTRkb2RodWljbDR1OGcv", "kind": "animation", "style_region": "animation", "offset": 900, "duration": 660},
    {"slug": "avengers", "khd_id": "khd:L21vdmllcy9udnZiMmtsYmFiY253a2Iv", "kind": "human", "style_region": "western", "offset": 900, "duration": 660},
    {"slug": "black_widow", "khd_id": "khd:L21vdmllcy9kOG1pOG5ndWVlc3p5MzEv", "kind": "human", "style_region": "western", "offset": 900, "duration": 660},
    {"slug": "kgf1", "khd_id": "khd:L21vdmllcy9rLWctZi1jaGFwdGVyLTFfX3RyYXNoZWQv", "kind": "human", "style_region": "indian", "offset": 1500, "duration": 660},
    {"slug": "captain_marvel", "khd_id": "khd:L21vdmllcy9tcXpnZGR5ZW9ocHBybW8v", "kind": "human", "style_region": "western", "offset": 900, "duration": 660},
    {"slug": "kr_new_life", "khd_id": "khd:L21vdmllcy9kbzAycDZ2YnBxaW16cmEv", "kind": "human", "style_region": "korean", "offset": 900, "duration": 660},
    {"slug": "kr_top_intern", "khd_id": "khd:L21vdmllcy9tbnVobHJjZ2Zla3k2emIv", "kind": "human", "style_region": "korean", "offset": 900, "duration": 660},
    {"slug": "cn_blind_swordsman", "khd_id": "khd:L21vdmllcy9qMmZndW04djhpZGZ0anUv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 660},
    {"slug": "cn_executioner_blade", "khd_id": "khd:L21vdmllcy9nenZhdXBjcWY2a3RsenQv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 660},
    {"slug": "cn_king_comedy", "khd_id": "khd:L21vdmllcy9qbzV1dWJwamJpbWg1ZXov", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 660},
    {"slug": "cn_wandering_earth", "khd_id": "khd:L21vdmllcy9qaW4xd293Z3BtYXhqZWwv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 660},
]

# Remote worker executed inside a Free-tier Colab T4 runtime.
REMOTE_WORKER_SOURCE = r'''
import argparse, base64, json, math, shutil, struct, subprocess, sys, tarfile
from pathlib import Path

def ensure_deps():
    pkgs = []
    for mod, pkg in (("soundfile", "soundfile"), ("librosa", "librosa"), ("sklearn", "scikit-learn"), ("transformers", "transformers"), ("demucs", "demucs")):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        cmd = (["uv", "pip", "install", "--system", "--quiet"] if shutil.which("uv") else [sys.executable, "-m", "pip", "install", "-q"]) + pkgs
        print("[worker] Installing:", pkgs, flush=True)
        subprocess.check_call(cmd)

def normalize_rms(wav, target_db=-20.0, peak_limit=0.89):
    import numpy as np
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms > 1e-6:
        arr = arr * ((10.0 ** (target_db / 20.0)) / rms)
    return np.clip(arr, -peak_limit, peak_limit).astype(np.float32)

def encode_f16_b64(vec):
    import numpy as np
    arr = np.asarray(vec, dtype=np.float16).reshape(-1)
    return base64.b64encode(arr.tobytes()).decode("ascii")

def estimate_f0_and_zcr(wav, sr):
    import librosa, numpy as np
    if wav.size < int(sr * 0.25):
        return 0.0, 0.0
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=wav, frame_length=1024, hop_length=256)) * sr / 2.0)
    f0 = 0.0
    try:
        y = librosa.yin(wav, fmin=65, fmax=420, sr=sr)
        voiced = y[(y >= 70.0) & (y <= 385.0) & np.isfinite(y)]
        if voiced.size >= 3:
            f0 = float(np.median(voiced))
    except Exception:
        pass
    return round(f0, 1), round(zcr, 1)

def classify_style(wav, sr, f0_hz, zcr_hz):
    import numpy as np
    rms = float(np.sqrt(np.mean(wav * wav))) if wav.size else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    frame = max(1, int(sr * 0.05))
    vals = [float(np.sqrt(np.mean(wav[i:i+frame]**2))) for i in range(0, max(1, wav.size - frame), frame)]
    dyn = (max(vals) - min(vals)) / max(np.mean(vals), 1e-5) if vals else 0.0
    if rms_db >= -17.5 and f0_hz >= 175.0:
        return "urgent"
    if dyn >= 2.2 and f0_hz >= 140.0:
        return "dramatic"
    if zcr_hz >= 1200.0 and rms_db <= -19.5:
        return "warm"
    if dyn >= 1.5:
        return "energetic"
    return "calm"

def age_group_from_f0(f0_hz):
    if f0_hz >= 235.0:
        return "young"
    if f0_hz <= 115.0:
        return "elder"
    return "adult"

def assign_arch(f0_hz, kind, used, existing_counts):
    if kind == "animation" and f0_hz >= 235.0:
        pool = ("female_child", "female_young", "female_warm", "female_soft", "female_mature", "male_boy")
    elif kind == "animation" and 195.0 <= f0_hz < 235.0:
        pool = ("male_boy", "female_young", "female_warm", "female_soft", "female_mature")
    elif f0_hz >= 202.0:
        pool = ("female_mature", "female_warrior", "female_warm", "female_soft", "female_young", "female_child")
    else:
        pool = ("male_commander", "male_elder", "male_young", "male_gruff", "male_deep", "male_brisk", "male_adult", "male_boy")
    bands = {
        "male_commander": (110, 165), "male_gruff": (85, 138), "male_deep": (88, 132), "male_adult": (105, 155),
        "male_brisk": (125, 175), "male_young": (135, 190), "male_elder": (85, 142), "male_boy": (175, 255),
        "female_warrior": (195, 260), "female_warm": (195, 255), "female_soft": (210, 275),
        "female_young": (220, 305), "female_mature": (180, 240), "female_child": (255, 345),
    }
    def dist(a):
        lo, hi = bands[a]
        return 0.0 if lo <= f0_hz <= hi else min(abs(f0_hz - lo), abs(f0_hz - hi))
    cands = sorted(pool, key=lambda a: (a in used, round(dist(a), 1), int(existing_counts.get(a, 0))))
    pick = cands[0]
    used.add(pick)
    existing_counts[pick] = int(existing_counts.get(pick, 0)) + 1
    return pick

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--min-snr", type=float, default=14.5)
    p.add_argument("--existing-counts", default="")
    p.add_argument("--out-dir", default="/content/khd_pure_out")
    args = p.parse_args()

    ensure_deps()
    import librosa, numpy as np, soundfile as sf, torch
    from sklearn.cluster import AgglomerativeClustering
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    out = Path(args.out_dir)
    shutil.rmtree(out, ignore_errors=True)
    clips_16k = out / "clips_16k"
    actors_48k = out / "actors_48k"
    demucs_dir = out / "_demucs"
    clips_16k.mkdir(parents=True)
    actors_48k.mkdir(parents=True)
    demucs_dir.mkdir(parents=True)

    # 1. Pre-decode .m4a -> 48kHz stereo WAV for Demucs Py3.13 safety
    src_wav = demucs_dir / f"{args.slug}.wav"
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", args.audio, "-vn", "-ar", "48000", "-ac", "2", str(src_wav)])
    subprocess.check_call([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", str(demucs_dir), str(src_wav)])
    stem_dir = demucs_dir / "htdemucs" / args.slug
    voc, sr = sf.read(stem_dir / "vocals.wav", dtype="float32")
    bg, _ = sf.read(stem_dir / "no_vocals.wav", dtype="float32")
    if voc.ndim > 1:
        voc = voc.mean(axis=1)
    if bg.ndim > 1:
        bg = bg.mean(axis=1)
    n_min = min(len(voc), len(bg))
    voc, bg = voc[:n_min], bg[:n_min]
    shutil.rmtree(demucs_dir, ignore_errors=True)

    # 2. Natural-pause segmentation (>=220ms dip, 1.3s-9.5s utterances, SNR>=min_snr)
    hop = int(sr * 0.04)  # 40ms frames
    pause_frames = max(1, int(round(0.22 / 0.04)))  # ~240ms
    rms_frames = np.array([float(np.sqrt(np.mean(voc[s:s+hop]**2))) for s in range(0, len(voc) - hop, hop)], dtype=np.float32)
    active_thr = max(0.020, float(np.percentile(rms_frames, 35)) * 1.9)
    spans = []
    in_seg, s_idx, gap = False, 0, 0
    for i, rv in enumerate(rms_frames):
        if rv >= active_thr:
            if not in_seg:
                in_seg = True
                s_idx = i * hop
            gap = 0
        elif in_seg:
            gap += 1
            if gap >= pause_frames:
                e_idx = (i - gap + 1) * hop
                if e_idx > s_idx:
                    spans.append((s_idx, e_idx))
                in_seg, gap = False, 0
    if in_seg:
        spans.append((s_idx, len(voc)))

    # Keep clean utterances (pad +/-80ms), splitting spans >9.5s at quietest internal point.
    pad = int(sr * 0.08)
    raw_items = []
    for s, e in spans:
        dur_s = (e - s) / float(sr)
        if dur_s < 1.3:
            continue
        sub_spans = [(s, e)]
        if dur_s > 9.5:
            # Greedy split around mid-quietest frame
            cur_s = s
            sub_spans = []
            while (e - cur_s) / float(sr) > 9.5:
                lo = cur_s + int(sr * 3.0)
                hi = min(e - int(sr * 1.5), cur_s + int(sr * 9.0))
                if hi <= lo:
                    break
                f_lo, f_hi = lo // hop, max(lo // hop + 1, hi // hop)
                best_f = f_lo + int(np.argmin(rms_frames[f_lo:f_hi]))
                cut = best_f * hop
                sub_spans.append((cur_s, cut))
                cur_s = cut
            if (e - cur_s) / float(sr) >= 1.3:
                sub_spans.append((cur_s, e))

        for ss, ee in sub_spans:
            a = max(0, ss - pad)
            b = min(len(voc), ee + pad)
            dur = (b - a) / float(sr)
            if not (1.3 <= dur <= 9.5):
                continue
            v_clip = voc[a:b]
            b_clip = bg[a:b]
            v_rms = float(np.sqrt(np.mean(v_clip * v_clip)))
            b_rms = float(np.sqrt(np.mean(b_clip * b_clip)))
            if v_rms < 0.022:
                continue
            snr_db = float(20.0 * math.log10(v_rms / (b_rms + 1e-6)))
            if snr_db < args.min_snr:
                continue
            # Speech ratio inside clip
            c_rms = rms_frames[ss//hop:max(ss//hop+1, ee//hop)]
            speech_ratio = float(np.mean(c_rms >= active_thr)) if c_rms.size else 0.0
            if speech_ratio < 0.42:
                continue
            f0, zcr = estimate_f0_and_zcr(v_clip, sr)
            if not (70.0 <= f0 <= 380.0):
                continue
            idx = len(raw_items)
            v16 = librosa.resample(normalize_rms(v_clip), orig_sr=sr, target_sr=16000)
            fn16 = f"{args.slug}_{idx:04d}.wav"
            sf.write(clips_16k / fn16, v16, 16000, subtype="PCM_16")
            style = classify_style(v16, 16000, f0, zcr)
            raw_items.append({
                "idx": idx,
                "clip_16k": fn16,
                "start_s": round(a / sr, 3),
                "end_s": round(b / sr, 3),
                "dur_s": round(len(v16) / 16000.0, 3),
                "snr_db": round(snr_db, 2),
                "speech_ratio": round(speech_ratio, 3),
                "f0_hz": f0,
                "zcr_hz": zcr,
                "style": style,
                "raw_a": int(a),
                "raw_b": int(b),
            })

    print(f"[worker] {args.slug}: extracted {len(raw_items)} natural-pause solo utterances (SNR>={args.min_snr}dB)", flush=True)
    if not raw_items:
        (out / "segments_meta.json").write_text(json.dumps({"slug": args.slug, "kind": args.kind, "segments": [], "actors": []}), encoding="utf-8")
        with tarfile.open("/content/khd_pure_bundle.tar.gz", "w:gz") as tf:
            tf.add(out, arcname="out")
        return

    # 3. WavLM embeddings + actor clustering
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sv_id = "microsoft/wavlm-base-plus-sv"
    extractor = AutoFeatureExtractor.from_pretrained(sv_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_id).to(dev).eval()
    embs = []
    for item in raw_items:
        w16, _ = sf.read(clips_16k / item["clip_16k"], dtype="float32")
        with torch.no_grad():
            inp = extractor(w16[:16000*10], sampling_rate=16000, return_tensors="pt", padding=True)
            inp = {k: v.to(dev) for k, v in inp.items()}
            emb = sv_model(**inp).embeddings.squeeze().detach().cpu().numpy().astype(np.float32)
            emb = emb / (float(np.linalg.norm(emb)) + 1e-9)
        embs.append(emb)
    mat = np.stack(embs)
    if len(raw_items) == 1:
        labels = [0]
    else:
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=0.18, metric="cosine", linkage="average").fit_predict(mat).tolist()
    for item, lbl in zip(raw_items, labels):
        item["speaker_cluster_id"] = f"{args.slug}_spk_{int(lbl)}"

    # 4. Build real 1st-gen 48kHz composite actor references for top high-SNR clusters
    by_lbl = {}
    for item, emb, lbl in zip(raw_items, embs, labels):
        by_lbl.setdefault(int(lbl), []).append((item, emb))
    existing_counts = json.loads(Path(args.existing_counts).read_text()) if (args.existing_counts and Path(args.existing_counts).is_file()) else {}
    used_archs = set()
    actors = []
    ranked_clusters = sorted(by_lbl.items(), key=lambda kv: (len(kv[1]) >= 2, max(x[0]["snr_db"] for x in kv[1]), len(kv[1])), reverse=True)
    gap_48 = np.zeros(int(sr * 0.15), dtype=np.float32)
    for rank_idx, (lbl, pairs) in enumerate(ranked_clusters[:8], start=1):
        items_only = [p[0] for p in pairs]
        high_snr = sorted([x for x in items_only if x["snr_db"] >= 18.0 and 1.4 <= x["dur_s"] <= 8.0], key=lambda x: (-x["snr_db"], -x["dur_s"]))
        if not high_snr:
            high_snr = sorted([x for x in items_only if x["dur_s"] >= 1.4], key=lambda x: (-x["snr_db"], -x["dur_s"]))
        if not high_snr:
            continue
        chosen = []
        tot_s = 0.0
        for x in high_snr:
            if chosen and tot_s + x["dur_s"] > 15.0:
                continue
            chosen.append(x)
            tot_s += x["dur_s"]
            if tot_s >= 10.0:
                break
        if not chosen:
            chosen = high_snr[:1]
        chosen.sort(key=lambda x: x["start_s"])
        parts = []
        for x in chosen:
            seg = normalize_rms(voc[x["raw_a"]:x["raw_b"]], target_db=-20.0, peak_limit=0.85)
            if parts:
                parts.append(gap_48)
            parts.append(seg)
        comp = np.concatenate(parts)
        actor_fn = f"{args.slug}_actor_{rank_idx}.wav"
        sf.write(actors_48k / actor_fn, comp, sr, subtype="PCM_16")
        med_f0 = float(np.median([x["f0_hz"] for x in items_only]))
        med_zcr = float(np.median([x["zcr_hz"] for x in items_only]))
        mean_snr = float(np.mean([x["snr_db"] for x in chosen]))
        mean_emb = np.mean(np.stack([p[1] for p in pairs]), axis=0).astype(np.float32)
        mean_emb = mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-9)
        arch = assign_arch(med_f0, args.kind, used_archs, existing_counts)
        styles = {}
        for x in items_only:
            styles[x["style"]] = styles.get(x["style"], 0) + 1
        dom_style = max(styles.items(), key=lambda kv: kv[1])[0]
        actors.append({
            "slug": args.slug,
            "kind": args.kind,
            "speaker_cluster_id": f"{args.slug}_spk_{lbl}",
            "actor_wav": actor_fn,
            "archetype": arch,
            "f0_hz": round(med_f0, 1),
            "zcr_hz": round(med_zcr, 1),
            "age_group": age_group_from_f0(med_f0),
            "source_snr_db": round(mean_snr, 1),
            "clips_used": len(chosen),
            "cluster_size": len(items_only),
            "total_dur_s": round(len(comp) / float(sr), 2),
            "dominant_style": dom_style,
            "best_clip_16k": chosen[0]["clip_16k"],
            "wavlm_f16_b64": encode_f16_b64(mean_emb),
        })

    for item in raw_items:
        item.pop("raw_a", None)
        item.pop("raw_b", None)

    meta = {"slug": args.slug, "kind": args.kind, "segments": raw_items, "actors": actors}
    (out / "segments_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with tarfile.open("/content/khd_pure_bundle.tar.gz", "w:gz") as tf:
        tf.add(out, arcname="out")
    print(f"[worker] Done {args.slug}: {len(raw_items)} clips, {len(actors)} real 48kHz actors", flush=True)

if __name__ == "__main__":
    main()
'''


def resolve_stream_url(manifest_url: str, khd_id: str) -> str:
    base = re.sub(r"/manifest\.json(?:\?.*)?$", "", manifest_url.rstrip("/"), flags=re.IGNORECASE)
    qid = urllib.parse.quote(khd_id, safe=":")
    req = urllib.request.Request(f"{base}/stream/movie/{qid}.json", headers={"User-Agent": "KhmerAutoDub/1.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=35).read().decode("utf-8"))
    streams = [
        str(s.get("url") or "")
        for s in (data.get("streams") or [])
        if str(s.get("url") or "").startswith(("http://", "https://"))
        and "n=trailer" not in str(s.get("url") or "").lower()
    ]
    if not streams:
        raise RuntimeError(f"No playable non-trailer stream found for {khd_id}")
    return streams[0]


def slice_hls_audio(stream_url: str, out_m4a: Path, offset_sec: int, duration_sec: int, timeout_s: int = 300) -> Path:
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(offset_sec), "-t", str(duration_sec),
        "-i", stream_url,
        "-vn", "-ac", "2", "-ar", "48000", "-c:a", "aac", "-b:a", "160k",
        str(out_m4a),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if res.returncode != 0 or not out_m4a.is_file() or out_m4a.stat().st_size < 100_000:
        raise RuntimeError(f"ffmpeg slice failed (rc={res.returncode}): {res.stderr[:250]}")
    return out_m4a


def _exec_capture(colab_bin: str, env: dict[str, str], session: str, code: str, timeout: int = 120) -> str:
    last_err = ""
    for attempt in range(3):
        try:
            res = subprocess.run(
                [colab_bin, "exec", "-s", session, "--timeout", str(timeout)],
                input=code,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout + 45,
                check=False,
            )
            if res.returncode == 0:
                return res.stdout or ""
            last_err = (res.stderr or res.stdout or f"rc={res.returncode}")[-300:]
        except Exception as exc:
            last_err = str(exc)
        if attempt < 2:
            time.sleep(3)
    raise RuntimeError(f"colab exec failed on '{session}': {last_err}")


def run_movie_on_free_t4(
    *,
    movie: dict[str, Any],
    slice_m4a: Path,
    account: str,
    movie_out: Path,
    colab_bin: str,
    existing_counts: dict[str, int],
) -> dict[str, Any]:
    slug = movie["slug"]
    session = f"khd_pure_{slug}"
    pool = ColabPool()
    profile = pool.get_profile(account, resolve_email=False)
    if str(profile.tier).lower() != "free" or account in ("acc11", "acc12", "pro_chumlayan"):
        raise RuntimeError(f"Refusing non-free/reserved account '{account}' for Free-T4 harvest")
    env = profile.build_env(include_proxy=False)

    print(f"[{slug}] Allocating Free T4 on '{account}' (session={session})...", flush=True)
    new_env = profile.build_env(include_proxy=True)
    res_new = subprocess.run(
        [colab_bin, "new", "-s", session, "--gpu", "T4"],
        env=new_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if res_new.returncode != 0:
        # Retry direct IP without proxy
        res_new = subprocess.run(
            [colab_bin, "new", "-s", session, "--gpu", "T4"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    if res_new.returncode != 0:
        raise RuntimeError(f"Failed T4 alloc on {account}: {res_new.stderr or res_new.stdout}")

    try:
        with tempfile.TemporaryDirectory(prefix=f"khd_pure_{slug}_") as td:
            td_p = Path(td)
            worker_p = td_p / "worker.py"
            worker_p.write_text(REMOTE_WORKER_SOURCE, encoding="utf-8")
            counts_p = td_p / "existing_counts.json"
            counts_p.write_text(json.dumps(existing_counts), encoding="utf-8")

            setup_cmd = "import os; os.makedirs('/content/khd_pure_job', exist_ok=True); print('OK')"
            run_colab(colab_bin, ["exec", "-s", session, "--timeout", "60"], stdin_text=setup_cmd, env=env, timeout=90)
            upload_file_chunked(colab_bin, session, slice_m4a, "/content/khd_pure_job/slice.m4a", td_p, env=env)
            upload_file_chunked(colab_bin, session, worker_p, "/content/khd_pure_job/worker.py", td_p, env=env)
            upload_file_chunked(colab_bin, session, counts_p, "/content/khd_pure_job/existing_counts.json", td_p, env=env)

        launch = (
            "import subprocess, pathlib; "
            "w=pathlib.Path('/content/khd_pure_job'); "
            f"cmd='python3 -u /content/khd_pure_job/worker.py --audio /content/khd_pure_job/slice.m4a --slug {slug} --kind {movie['kind']} --existing-counts /content/khd_pure_job/existing_counts.json > /content/khd_pure_job/w.log 2>&1; echo $? > /content/khd_pure_job/w.rc'; "
            "p=subprocess.Popen(['bash','-lc',cmd], start_new_session=True); "
            "(w/'w.pid').write_text(str(p.pid)); print('PID='+str(p.pid))"
        )
        run_colab(colab_bin, ["exec", "-s", session, "--timeout", "60"], stdin_text=launch, env=env, timeout=90)

        offset = 0
        rc_val = None
        deadline = time.time() + 900
        while time.time() < deadline:
            time.sleep(15)
            poll = f"""
import json, pathlib, subprocess
w=pathlib.Path('/content/khd_pure_job')
lp, rp, pp = w/'w.log', w/'w.rc', w/'w.pid'
txt, noff = '', {offset}
if lp.is_file():
    raw = lp.read_bytes()
    if len(raw) > {offset}:
        txt = raw[{offset}:].decode('utf-8', errors='replace')
        noff = len(raw)
rc = rp.read_text().strip() if rp.is_file() else None
alive = False
if pp.is_file():
    pid = pp.read_text().strip()
    if pid.isdigit():
        alive = (subprocess.run(['bash','-lc',f'kill -0 {{pid}} 2>/dev/null']).returncode == 0)
print('POLL:' + json.dumps({{'off': noff, 'rc': rc, 'alive': alive, 'txt': txt[-3000:]}}))
"""
            try:
                pout = _exec_capture(colab_bin, env, session, poll, timeout=60)
            except Exception as exc:
                print(f"[{slug}] poll warning: {exc}", flush=True)
                continue
            for line in pout.splitlines():
                if line.startswith("POLL:"):
                    info = json.loads(line.split("POLL:", 1)[1])
                    offset = int(info["off"])
                    if info["txt"].strip():
                        print(f"[{slug}] " + info["txt"].strip().splitlines()[-1][:160], flush=True)
                    if info["rc"] not in (None, ""):
                        rc_val = int(info["rc"])
                        break
                    if not info["alive"] and info["rc"] in (None, ""):
                        raise RuntimeError(f"[{slug}] Remote worker died without writing w.rc")
            if rc_val is not None:
                break
        if rc_val != 0:
            raise RuntimeError(f"[{slug}] Remote worker failed rc={rc_val}")

        movie_out.mkdir(parents=True, exist_ok=True)
        tar_dst = movie_out / "khd_pure_bundle.tar.gz"
        with tempfile.TemporaryDirectory(prefix=f"khd_dl_{slug}_") as dl_td:
            download_file_chunked(colab_bin, session, "/content/khd_pure_bundle.tar.gz", tar_dst, Path(dl_td), env=env)
        with tarfile.open(tar_dst, "r:gz") as tf:
            tf.extractall(movie_out)
        # Flatten out/ -> movie_out/
        inner = movie_out / "out"
        if inner.is_dir():
            for child in inner.iterdir():
                dst = movie_out / child.name
                if dst.exists():
                    shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                shutil.move(str(child), str(dst))
            inner.rmdir()
        tar_dst.unlink(missing_ok=True)
        meta_out = json.loads((movie_out / "segments_meta.json").read_text(encoding="utf-8"))
        if movie.get("style_region"):
            meta_out["style_region"] = str(movie["style_region"])
            for actor in meta_out.get("actors") or []:
                actor["style_region"] = str(movie["style_region"])
            (movie_out / "segments_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta_out
    finally:
        safe_stop_colab_session(colab_bin, session, env=env, keep_backend=False)


def _parse_indexed_lines(raw: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for line in raw.splitlines():
        m = re.match(r"^\s*\[(\d+)\]\s*(.+?)\s*$", line)
        if m:
            out[int(m.group(1))] = m.group(2).strip()
    return out


def _despace_khmer_line(txt: str) -> str:
    txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
    txt = re.sub(r"\s+([។៕៘?!,៖»ៗ])", r"\1", txt)
    return txt


def transcribe_pure_clips(meta: dict[str, Any], movie_out: Path, batch_size: int = 8) -> dict[str, Any]:
    """Transcribe 16 kHz KHDiamond clips verbatim via multimodal gemini-audio."""
    base_url = (os.environ.get("GEMINI_BASE_URL", "").strip() or read_env_value("GEMINI_BASE_URL", AUTOSUB_ENV).strip()).rstrip("/")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip() or read_env_value("GEMINI_API_KEY", AUTOSUB_ENV).strip()
    if not base_url or not api_key:
        raise RuntimeError(f"GEMINI_BASE_URL / GEMINI_API_KEY missing in {AUTOSUB_ENV}")

    models = [m.strip() for m in DEFAULT_AUDIO_MODELS.split(",") if m.strip()]
    dead: set[str] = set()
    cursor = 0
    clips_dir = movie_out / "clips_16k"
    segs = list(meta.get("segments") or [])

    sys_prompt = (
        "Listen to each numbered Cambodian Khmer-dubbed movie vocal clip [k] and transcribe "
        "EXACTLY what the voice actor says verbatim in natural Cambodian Khmer spelling.\n"
        "RULES:\n"
        "1. Preserve casual spoken Khmer words, pronouns (បង/អូន, ពូ/កូន, មីង/ឯង, អញ/ហ្អែង, ខ្ញុំ/លោក), "
        "and spoken particles (តើ, ហ្នឹង, វើយ, អ្ហ៎, ណា៎, មែនទេ, ទេ, អត់, ផង) verbatim.\n"
        "2. Transliterate Western names naturally into Khmer script (NO Latin letters, NO raw digits).\n"
        "3. If a clip has NO clear intelligible Khmer speech (only noise, breath, music, overlapping yelling, "
        "or studio promo tag like គាំទ្រដោយ ខេអេចដាយម៉ិន), output `[k] [SKIP]`.\n"
        "4. Output ONLY lines `[1] <Khmer>` .. `[N] <Khmer>` with no commentary or markdown."
    )

    kept = 0
    for start in range(0, len(segs), batch_size):
        batch = segs[start : start + batch_size]
        parts: list[dict[str, Any]] = [{"text": sys_prompt}]
        for idx, rec in enumerate(batch, start=1):
            wav_p = clips_dir / rec["clip_16k"]
            b64 = base64.b64encode(wav_p.read_bytes()).decode("ascii")
            parts.append({"text": f"\n[{idx}]"})
            parts.append({"inlineData": {"mimeType": "audio/wav", "data": b64}})
        payload = json.dumps({
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2048},
        }).encode("utf-8")

        parsed: dict[int, str] = {}
        for attempt in range(max(len(models) * 2, 4)):
            live = [m for m in models if m not in dead]
            if not live:
                break
            model = live[cursor % len(live)]
            cursor += 1
            url = f"{base_url}/models/{urllib.parse.quote(model, safe='')}:generateContent"
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
                out_parts = ((doc.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                raw = "\n".join(p.get("text", "") for p in out_parts if not p.get("thought")).strip()
                parsed = _parse_indexed_lines(raw)
                if parsed:
                    break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    dead.add(model)
                    continue
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
            except Exception:
                time.sleep(2.0)

        for idx, rec in enumerate(batch, start=1):
            txt = _despace_khmer_line(parsed.get(idx, ""))
            up = txt.upper()
            if not txt or "SKIP" in up and up.startswith("["):
                rec["clean_km"] = ""
                rec["kept"] = False
            elif "ខេអេចដាយម៉ិន" in txt or "គាំទ្រដោយ" in txt:
                rec["clean_km"] = ""
                rec["kept"] = False
            else:
                rec["clean_km"] = txt
                rec["kept"] = True
                kept += 1
        print(f"[asr:{meta['slug']}] {min(len(segs), start+batch_size)}/{len(segs)} (kept={kept})", flush=True)

    meta["kept_transcribed"] = kept
    (movie_out / "segments_transcribed.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def register_direct_actors(
    all_metas: Sequence[tuple[Path, dict[str, Any]]],
    candidates_dir: Path = DEFAULT_CANDIDATES_DIR,
    max_new: int = 16,
) -> list[dict[str, Any]]:
    """Copy top clean 1st-gen KHDiamond 48kHz composite actor references into voice_bank/candidates."""
    candidates_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = candidates_dir / "manifest.json"
    emb_p = candidates_dir / "embeddings.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {"voices": []}
    embs_doc = json.loads(emb_p.read_text(encoding="utf-8")) if emb_p.is_file() else {"model": "microsoft/wavlm-base-plus-sv", "dim": 512, "dtype": "float16_le_b64", "embeddings": {}}
    legacy_vecs = embs_doc.pop("vectors", None)
    embs_doc.setdefault("embeddings", {})
    if isinstance(legacy_vecs, dict):
        for k, v in legacy_vecs.items():
            embs_doc["embeddings"].setdefault(k, v)

    voices = list(manifest.get("voices") or [])
    counts = Counter(str(v.get("archetype") or "") for v in voices)
    existing_files = {str(v.get("local_file") or "") for v in voices}

    pool: list[tuple[Path, dict[str, Any], dict[str, str]]] = []
    for m_dir, meta in all_metas:
        km_by_clip = {s["clip_16k"]: s.get("clean_km", "") for s in (meta.get("segments") or []) if s.get("kept")}
        for actor in meta.get("actors") or []:
            if float(actor.get("source_snr_db") or 0.0) < 16.0:
                continue
            wav_p = m_dir / "actors_48k" / actor["actor_wav"]
            if wav_p.is_file():
                pool.append((wav_p, actor, km_by_clip))

    priority_archs = {"male_commander", "male_elder", "male_young", "female_mature", "male_boy", "female_child"}
    pool.sort(
        key=lambda item: (
            item[1]["archetype"] not in priority_archs,
            counts.get(item[1]["archetype"], 0),
            -float(item[1].get("source_snr_db") or 0.0),
            -int(item[1].get("cluster_size") or 0),
        )
    )

    added: list[dict[str, Any]] = []
    seq = 1
    for wav_p, actor, km_by_clip in pool:
        if len(added) >= max_new:
            break
        arch = str(actor["archetype"])
        kind = str(actor["kind"])
        region = str(actor.get("style_region") or ("korean" if str(actor.get("slug") or "").startswith("kr_") else ("chinese" if str(actor.get("slug") or "").startswith("cn_") else "")))
        tag_stem = region if region in ("korean", "chinese") else kind
        cand_name = f"khddir_{tag_stem}{seq}"
        seq += 1
        dst_name = f"{arch}__{cand_name}.wav"
        while dst_name in existing_files:
            cand_name = f"khddir_{tag_stem}{seq}"
            seq += 1
            dst_name = f"{arch}__{cand_name}.wav"
        shutil.copy2(wav_p, candidates_dir / dst_name)
        entry = {
            "archetype": arch,
            "candidate": cand_name,
            "local_file": dst_name,
            "f0_hz": float(actor["f0_hz"]),
            "band_dist": 0.0,
            "source_kind": kind,
            "source_snr_db": float(actor["source_snr_db"]),
            "clips_used": int(actor["clips_used"]),
            "spoken_text": km_by_clip.get(actor.get("best_clip_16k", ""), ""),
            "zcr_hz": float(actor["zcr_hz"]),
            "age_group": str(actor.get("age_group") or "adult"),
            "delivery_style": str(actor.get("dominant_style") or "dramatic"),
            "direct_reference": True,
            "source_movie": str(actor.get("slug") or ""),
        }
        if region:
            entry["style_region"] = region
        voices.append(entry)
        existing_files.add(dst_name)
        counts[arch] += 1
        if actor.get("wavlm_f16_b64"):
            embs_doc["embeddings"][dst_name] = actor["wavlm_f16_b64"]
        added.append(entry)

    manifest["voices"] = voices
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    emb_p.write_text(json.dumps(embs_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[vb] Registered {len(added)} direct 1st-gen KHDiamond actor references (total={len(voices)})", flush=True)
    return added


def run_self_test() -> None:
    parsed = _parse_indexed_lines("[1] បងយល់ហើយ\n[2] [SKIP]\n[3] ទៅផ្ទះឥឡូវ!")
    assert parsed == {1: "បងយល់ហើយ", 2: "[SKIP]", 3: "ទៅផ្ទះឥឡូវ!"}, parsed
    assert _despace_khmer_line("សួស្តី   លោក !") == "សួស្តី លោក!"
    compile(REMOTE_WORKER_SOURCE, "remote_khd_pure_worker.py", "exec")
    print("harvest_khdiamond_pure self-test PASSED")


def main() -> None:
    p = argparse.ArgumentParser(description="Harvest pure 1st-gen KHDiamond dubbed utterances & actor references")
    p.add_argument("--manifest-url", default=DEFAULT_MANIFEST_URL)
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--slugs", default="", help="Comma-separated movie slugs to harvest (default all 6)")
    p.add_argument("--max-new-vb", type=int, default=16)
    p.add_argument("--register-only", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.register_only:
        metas = []
        for d in sorted(out_root.iterdir()):
            jp = d / "segments_transcribed.json"
            if d.is_dir() and jp.is_file():
                metas.append((d, json.loads(jp.read_text(encoding="utf-8"))))
        register_direct_actors(metas, max_new=args.max_new_vb)
        return

    wanted = {s.strip() for s in args.slugs.split(",") if s.strip()} if args.slugs else None
    movies = [m for m in DEFAULT_MOVIES if not wanted or m["slug"] in wanted]

    # Step A: Sequential local HLS slicing (prevents proxy saturation/timeouts).
    sliced: list[tuple[dict[str, Any], Path]] = []
    slice_dir = out_root / "_slices"
    slice_dir.mkdir(parents=True, exist_ok=True)
    for m in movies:
        m_out = out_root / m["slug"]
        if (m_out / "segments_transcribed.json").is_file():
            print(f"[{m['slug']}] Already harvested & transcribed; reusing.", flush=True)
            continue
        m4a = slice_dir / f"{m['slug']}.m4a"
        if m4a.is_file() and m4a.stat().st_size > 1_000_000:
            print(f"[{m['slug']}] Reusing cached slice {m4a.stat().st_size // 1024} KB", flush=True)
            sliced.append((m, m4a))
            continue
        try:
            url = resolve_stream_url(args.manifest_url, m["khd_id"])
            print(f"[{m['slug']}] Slicing {m['duration']}s @ {m['offset']}s...", flush=True)
            slice_hls_audio(url, m4a, m["offset"], m["duration"], timeout_s=300)
            print(f"[{m['slug']}] Sliced -> {m4a.stat().st_size / (1024*1024):.1f} MB", flush=True)
            sliced.append((m, m4a))
        except Exception as exc:
            print(f"[{m['slug']}] Slice FAILED (skipping): {exc}", flush=True)

    # Load current voice-bank counts for balanced archetype selection.
    vb_manifest = DEFAULT_CANDIDATES_DIR / "manifest.json"
    cur_counts: dict[str, int] = {}
    if vb_manifest.is_file():
        for v in json.loads(vb_manifest.read_text(encoding="utf-8")).get("voices") or []:
            a = str(v.get("archetype") or "")
            if a:
                cur_counts[a] = cur_counts.get(a, 0) + 1

    # Step B: Run Demucs + WavLM clustering on Free T4s (batches of 3 movies across acc4..acc10).
    from concurrent.futures import ThreadPoolExecutor, as_completed

    completed_metas: list[tuple[Path, dict[str, Any]]] = []
    for d in sorted(out_root.iterdir()):
        jp = d / "segments_transcribed.json"
        if d.is_dir() and d.name != "_slices" and jp.is_file():
            completed_metas.append((d, json.loads(jp.read_text(encoding="utf-8"))))

    def process_one(idx: int, m: dict[str, Any], m4a: Path):
        acct = FREE_ACCOUNTS[idx % 6]
        m_out = out_root / m["slug"]
        meta_json = m_out / "segments_meta.json"
        if meta_json.is_file() and (m_out / "clips_16k").is_dir():
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
        else:
            meta = run_movie_on_free_t4(
                movie=m,
                slice_m4a=m4a,
                account=acct,
                movie_out=m_out,
                colab_bin=DEFAULT_COLAB_BIN,
                existing_counts=dict(cur_counts),
            )
        meta = transcribe_pure_clips(meta, m_out)
        if (m_out / "segments_transcribed.json").is_file():
            m4a.unlink(missing_ok=True)
        return m_out, meta

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(process_one, i, m, m4a): m["slug"] for i, (m, m4a) in enumerate(sliced)}
        for fut in as_completed(futs):
            slug = futs[fut]
            try:
                m_out, meta = fut.result()
                print(f"[{slug}] FINISHED: kept_transcribed={meta.get('kept_transcribed', 0)}, actors={len(meta.get('actors', []))}", flush=True)
                completed_metas.append((m_out, meta))
            except Exception as exc:
                print(f"[{slug}] ERROR: {exc}", flush=True)

    if completed_metas:
        register_direct_actors(completed_metas, max_new=args.max_new_vb)


if __name__ == "__main__":
    main()
