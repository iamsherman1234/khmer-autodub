#!/usr/bin/env python3
"""G4 Blitz: Batch-harvest 12 pure KHDiamond movies via htdemucs_ft + real 48 kHz emotion refs.

Designed for maximum speed on a live browser-connected G4 (95 GB Blackwell):
  1. Sequentially slices 600s dialogue windows from 12 verified playable KHDiamond streams on VPS.
  2. Uploads slices in ONE tar archive to the warm G4 (`acc11`, `keep_backend=True`).
  3. Runs ONE batched GPU worker using `htdemucs_ft` (4-bag fine-tuned Demucs) + persistent WavLM
     model loaded once across all 12 movies, exporting:
       - `clips_16k/*.wav` (AudioVAE-encoder training clips),
       - `actors_48k/*.wav` (1st-gen 48 kHz composite actor references),
       - `emotions_48k/<actor_stem>__<emotion>.wav` (real human-acted angry/urgent/soft/sad refs!).
  4. Downloads ONE result bundle, transcribes all 12 movies in 4 parallel threads via gemini-audio,
     and registers up to 28 new 48 kHz actors + emotion WAVs into `colab/voice_bank/candidates/`.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
TRAINING_DIR = Path(__file__).resolve().parent
for p in (str(SRC_DIR), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from colab_pool import ColabPool, safe_stop_colab_session  # noqa: E402
from harvest_khdiamond_pure import (  # noqa: E402
    DEFAULT_CANDIDATES_DIR,
    DEFAULT_MANIFEST_URL,
    DEFAULT_OUT_ROOT,
    resolve_stream_url,
    slice_hls_audio,
    transcribe_pure_clips,
)
from push_and_train_voxcpm_colab import _exec_py, adopt_session, discover_browser_gpu  # noqa: E402
from vps_run_colab import DEFAULT_COLAB_BIN, download_file_chunked, upload_file_chunked  # noqa: E402

BLITZ_MOVIES = [
    {"slug": "kr_lucky_key", "khd_id": "khd:L21vdmllcy9sYmlhdzZiaG51endqd2hfX3RyYXNoZWQv", "kind": "human", "style_region": "korean", "offset": 900, "duration": 600},
    {"slug": "kr_raw_artist", "khd_id": "khd:L21vdmllcy90d2NmYWJzM3R5MGR2cmgv", "kind": "human", "style_region": "korean", "offset": 900, "duration": 600},
    {"slug": "kr_zombie_gen", "khd_id": "khd:L21vdmllcy9saThsejg5amwya292bWNfX3RyYXNoZWQv", "kind": "human", "style_region": "korean", "offset": 900, "duration": 600},
    {"slug": "cn_wandering_earth2", "khd_id": "khd:L21vdmllcy8wdnlrc24wN3JtY2xua3cv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 600},
    {"slug": "cn_lychee_road", "khd_id": "khd:L21vdmllcy90aGUtbHljaGVlLXJvYWRfX3RyYXNoZWQv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 600},
    {"slug": "cn_heart_romance", "khd_id": "khd:L21vdmllcy9kdW15ZXNtb3o0d21ra2Mv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 600},
    {"slug": "cn_chess_king", "khd_id": "khd:L21vdmllcy9oZ3g3MDBzZmx5bGVmMWUv", "kind": "human", "style_region": "chinese", "offset": 900, "duration": 600},
    {"slug": "in_sitare_bball", "khd_id": "khd:L21vdmllcy95NXVxMWFibW93enQwc2sv", "kind": "human", "style_region": "indian", "offset": 900, "duration": 600},
    {"slug": "in_orphan_tears", "khd_id": "khd:L21vdmllcy8wY2RweGluZTBiZWNwdzQv", "kind": "human", "style_region": "indian", "offset": 900, "duration": 600},
    {"slug": "anim_angry_beast", "khd_id": "khd:L21vdmllcy95dzVsaGdmbm1jdzV4dW0v", "kind": "animation", "style_region": "animation", "offset": 900, "duration": 600},
    {"slug": "black_panther", "khd_id": "khd:L21vdmllcy9jcXBqZGdtbGxjdTg0ZzEv", "kind": "human", "style_region": "western", "offset": 900, "duration": 600},
    {"slug": "gotg2", "khd_id": "khd:L21vdmllcy9hNnFxaGp0c2toM2N4c2sv", "kind": "human", "style_region": "western", "offset": 900, "duration": 600},
]

REMOTE_BLITZ_DIR = "/content/khd_g4_blitz"

REMOTE_G4_WORKER = r'''
import argparse, base64, json, math, shutil, subprocess, sys, tarfile, time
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
        print("[g4-blitz] Installing:", pkgs, flush=True)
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

def audio_metrics(wav, sr):
    import librosa, numpy as np
    if wav.size < int(sr * 0.25):
        return 0.0, 0.0, -60.0, 0.0
    rms = float(np.sqrt(np.mean(wav * wav)))
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    frame = max(1, int(sr * 0.05))
    vals = [float(np.sqrt(np.mean(wav[i:i+frame]**2))) for i in range(0, max(1, wav.size - frame), frame)]
    dyn = float((max(vals) - min(vals)) / max(np.mean(vals), 1e-5)) if vals else 0.0
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=wav, frame_length=1024, hop_length=256)) * sr / 2.0)
    f0 = 0.0
    try:
        y = librosa.yin(wav, fmin=65, fmax=420, sr=sr)
        voiced = y[(y >= 70.0) & (y <= 385.0) & np.isfinite(y)]
        if voiced.size >= 3:
            f0 = float(np.median(voiced))
    except Exception:
        pass
    return round(f0, 1), round(zcr, 1), round(rms_db, 2), round(dyn, 2)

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

def build_emotion_composites(voc, sr, items_only, actor_stem, emotions_dir, gap_48):
    import numpy as np, soundfile as sf
    if len(items_only) < 2:
        return []
    med_rms = float(np.median([x["rms_db"] for x in items_only]))
    med_f0 = float(np.median([x["f0_hz"] for x in items_only]))
    med_zcr = float(np.median([x["zcr_hz"] for x in items_only]))
    buckets = {"angry": [], "urgent": [], "soft": [], "sad": []}
    for x in items_only:
        if x["snr_db"] < 17.0 or not (1.2 <= x["dur_s"] <= 8.5):
            continue
        if x["rms_db"] >= med_rms + 2.0 and x["f0_hz"] >= med_f0 * 1.10:
            buckets["angry"].append(x)
        elif x["dyn"] >= 2.0 and x["f0_hz"] >= med_f0 * 1.03:
            buckets["urgent"].append(x)
        if x["rms_db"] <= med_rms - 1.8 and x["zcr_hz"] >= med_zcr * 1.10:
            buckets["soft"].append(x)
        elif x["f0_hz"] <= med_f0 * 0.94 and x["dyn"] < 1.6:
            buckets["sad"].append(x)

    saved = []
    for emo, cands in buckets.items():
        if not cands:
            continue
        cands.sort(key=lambda x: (-x["snr_db"], -x["dur_s"]))
        chosen = []
        tot = 0.0
        for x in cands:
            if chosen and tot + x["dur_s"] > 10.0:
                continue
            chosen.append(x)
            tot += x["dur_s"]
            if tot >= 4.0:
                break
        if tot < 2.2:
            continue
        chosen.sort(key=lambda x: x["start_s"])
        parts = []
        for x in chosen:
            seg = normalize_rms(voc[x["raw_a"]:x["raw_b"]], target_db=-20.0, peak_limit=0.85)
            if parts:
                parts.append(gap_48)
            parts.append(seg)
        comp = np.concatenate(parts)
        fn = f"{actor_stem}__{emo}.wav"
        sf.write(emotions_dir / fn, comp, sr, subtype="PCM_16")
        saved.append(emo)
    return saved

def process_movie(entry, slices_dir, out_root, extractor, sv_model, dev, existing_counts, demucs_model="htdemucs_ft"):
    import librosa, numpy as np, soundfile as sf, torch
    from sklearn.cluster import AgglomerativeClustering

    slug = entry["slug"]
    kind = entry["kind"]
    region = entry["style_region"]
    m4a = slices_dir / f"{slug}.m4a"
    if not m4a.is_file() or m4a.stat().st_size < 100_000:
        print(f"[g4-blitz] SKIP missing {slug}.m4a", flush=True)
        return None

    t0 = time.perf_counter()
    m_out = out_root / slug
    clips_16k = m_out / "clips_16k"
    actors_48k = m_out / "actors_48k"
    emotions_48k = m_out / "emotions_48k"
    dem_dir = m_out / "_demucs"
    for d in (clips_16k, actors_48k, emotions_48k, dem_dir):
        d.mkdir(parents=True, exist_ok=True)

    src_wav = dem_dir / f"{slug}.wav"
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", str(m4a), "-vn", "-ar", "48000", "-ac", "2", str(src_wav)])
    res = subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", demucs_model, "-o", str(dem_dir), str(src_wav)],
        check=False,
    )
    if res.returncode != 0:
        print(f"[g4-blitz] {demucs_model} failed for {slug}; falling back to htdemucs", flush=True)
        demucs_model = "htdemucs"
        subprocess.check_call([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", str(dem_dir), str(src_wav)])

    stem_dir = dem_dir / demucs_model / slug
    voc, sr = sf.read(stem_dir / "vocals.wav", dtype="float32")
    bg, _ = sf.read(stem_dir / "no_vocals.wav", dtype="float32")
    if voc.ndim > 1:
        voc = voc.mean(axis=1)
    if bg.ndim > 1:
        bg = bg.mean(axis=1)
    n_min = min(len(voc), len(bg))
    voc, bg = voc[:n_min], bg[:n_min]
    shutil.rmtree(dem_dir, ignore_errors=True)

    hop = int(sr * 0.04)
    pause_frames = max(1, int(round(0.22 / 0.04)))
    rms_frames = np.array([float(np.sqrt(np.mean(voc[s:s+hop]**2))) for s in range(0, len(voc) - hop, hop)], dtype=np.float32)
    active_thr = max(0.020, float(np.percentile(rms_frames, 35)) * 1.9)
    spans, in_seg, s_idx, gap = [], False, 0, 0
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

    pad = int(sr * 0.08)
    raw_items = []
    for s, e in spans:
        dur_s = (e - s) / float(sr)
        if dur_s < 1.3:
            continue
        sub_spans = [(s, e)]
        if dur_s > 9.5:
            cur_s = s
            sub_spans = []
            while (e - cur_s) / float(sr) > 9.5:
                lo = cur_s + int(sr * 3.0)
                hi = min(e - int(sr * 1.5), cur_s + int(sr * 9.0))
                if hi <= lo:
                    break
                f_lo, f_hi = lo // hop, max(lo // hop + 1, hi // hop)
                cut = (f_lo + int(np.argmin(rms_frames[f_lo:f_hi]))) * hop
                sub_spans.append((cur_s, cut))
                cur_s = cut
            if (e - cur_s) / float(sr) >= 1.3:
                sub_spans.append((cur_s, e))

        for ss, ee in sub_spans:
            a, b = max(0, ss - pad), min(len(voc), ee + pad)
            dur = (b - a) / float(sr)
            if not (1.3 <= dur <= 9.5):
                continue
            v_clip, b_clip = voc[a:b], bg[a:b]
            v_rms = float(np.sqrt(np.mean(v_clip * v_clip)))
            b_rms = float(np.sqrt(np.mean(b_clip * b_clip)))
            if v_rms < 0.022:
                continue
            snr_db = float(20.0 * math.log10(v_rms / (b_rms + 1e-6)))
            if snr_db < 15.0:
                continue
            c_rms = rms_frames[ss//hop:max(ss//hop+1, ee//hop)]
            speech_ratio = float(np.mean(c_rms >= active_thr)) if c_rms.size else 0.0
            if speech_ratio < 0.42:
                continue
            v16 = librosa.resample(normalize_rms(v_clip), orig_sr=sr, target_sr=16000)
            f0, zcr, rms_db_raw, dyn = audio_metrics(v_clip, sr)
            if not (70.0 <= f0 <= 380.0):
                continue
            idx = len(raw_items)
            fn16 = f"{slug}_{idx:04d}.wav"
            sf.write(clips_16k / fn16, v16, 16000, subtype="PCM_16")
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
                "rms_db": rms_db_raw,
                "dyn": dyn,
                "raw_a": int(a),
                "raw_b": int(b),
            })

    actors = []
    if raw_items:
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
        labels = [0] if len(raw_items) == 1 else AgglomerativeClustering(n_clusters=None, distance_threshold=0.18, metric="cosine", linkage="average").fit_predict(mat).tolist()
        by_lbl = {}
        for item, emb, lbl in zip(raw_items, embs, labels):
            item["speaker_cluster_id"] = f"{slug}_spk_{int(lbl)}"
            by_lbl.setdefault(int(lbl), []).append((item, emb))

        used_archs = set()
        gap_48 = np.zeros(int(sr * 0.15), dtype=np.float32)
        ranked = sorted(by_lbl.items(), key=lambda kv: (len(kv[1]) >= 2, max(x[0]["snr_db"] for x in kv[1]), len(kv[1])), reverse=True)
        for rank_idx, (lbl, pairs) in enumerate(ranked[:8], start=1):
            items_only = [p[0] for p in pairs]
            high_snr = sorted([x for x in items_only if x["snr_db"] >= 18.0 and 1.4 <= x["dur_s"] <= 8.0], key=lambda x: (-x["snr_db"], -x["dur_s"]))
            if not high_snr:
                high_snr = sorted([x for x in items_only if x["dur_s"] >= 1.4], key=lambda x: (-x["snr_db"], -x["dur_s"]))
            if not high_snr:
                continue
            chosen, tot_s = [], 0.0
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
            actor_stem = f"{slug}_actor_{rank_idx}"
            actor_fn = f"{actor_stem}.wav"
            sf.write(actors_48k / actor_fn, comp, sr, subtype="PCM_16")
            emo_saved = build_emotion_composites(voc, sr, items_only, actor_stem, emotions_48k, gap_48)

            med_f0 = float(np.median([x["f0_hz"] for x in items_only]))
            med_zcr = float(np.median([x["zcr_hz"] for x in items_only]))
            mean_snr = float(np.mean([x["snr_db"] for x in chosen]))
            mean_emb = np.mean(np.stack([p[1] for p in pairs]), axis=0).astype(np.float32)
            mean_emb = mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-9)
            arch = assign_arch(med_f0, kind, used_archs, existing_counts)
            actors.append({
                "slug": slug,
                "kind": kind,
                "style_region": region,
                "speaker_cluster_id": f"{slug}_spk_{lbl}",
                "actor_wav": actor_fn,
                "actor_stem": actor_stem,
                "archetype": arch,
                "f0_hz": round(med_f0, 1),
                "zcr_hz": round(med_zcr, 1),
                "age_group": age_group_from_f0(med_f0),
                "source_snr_db": round(mean_snr, 1),
                "clips_used": len(chosen),
                "cluster_size": len(items_only),
                "total_dur_s": round(len(comp) / float(sr), 2),
                "emotions": emo_saved,
                "best_clip_16k": chosen[0]["clip_16k"],
                "wavlm_f16_b64": encode_f16_b64(mean_emb),
            })

    for item in raw_items:
        item.pop("raw_a", None)
        item.pop("raw_b", None)

    meta = {"slug": slug, "kind": kind, "style_region": region, "demucs_model": demucs_model, "segments": raw_items, "actors": actors}
    (m_out / "segments_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    m4a.unlink(missing_ok=True)
    emos = sum(len(a["emotions"]) for a in actors)
    print(f"[g4-blitz] {slug} ({region}/{demucs_model}): {len(raw_items)} clips, {len(actors)} actors, {emos} real emotions in {time.perf_counter()-t0:.1f}s", flush=True)
    return {"slug": slug, "clips": len(raw_items), "actors": len(actors), "emotions": emos}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slices-tar", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--existing-counts", default="")
    p.add_argument("--output-tar", default="/content/khd_g4_blitz_out.tar.gz")
    p.add_argument("--demucs-model", default="htdemucs_ft")
    args = p.parse_args()

    ensure_deps()
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    work = Path("/content/khd_g4_blitz_work")
    slices_dir = work / "slices"
    out_root = work / "out"
    shutil.rmtree(work, ignore_errors=True)
    slices_dir.mkdir(parents=True)
    out_root.mkdir(parents=True)

    with tarfile.open(args.slices_tar, "r") as tf:
        tf.extractall(slices_dir)
    entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    existing_counts = json.loads(Path(args.existing_counts).read_text(encoding="utf-8")) if (args.existing_counts and Path(args.existing_counts).is_file()) else {}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[g4-blitz] Loading WavLM once on {dev} for {len(entries)} movies...", flush=True)
    sv_id = "microsoft/wavlm-base-plus-sv"
    extractor = AutoFeatureExtractor.from_pretrained(sv_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_id).to(dev).eval()

    stats = []
    for entry in entries:
        try:
            st = process_movie(entry, slices_dir, out_root, extractor, sv_model, dev, existing_counts, demucs_model=args.demucs_model)
            if st:
                stats.append(st)
        except Exception as exc:
            print(f"[g4-blitz] ERROR on {entry['slug']}: {exc}", flush=True)

    (out_root / "blitz_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    out_tar = Path(args.output_tar)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(out_root, arcname="out")
    print(f"[g4-blitz] Packaged {out_tar} ({out_tar.stat().st_size/(1024*1024):.1f} MB) | movies={len(stats)} total_clips={sum(s['clips'] for s in stats)} total_emos={sum(s['emotions'] for s in stats)}", flush=True)

if __name__ == "__main__":
    main()
'''


def register_blitz_actors_and_emotions(
    all_metas: list[tuple[Path, dict[str, Any]]],
    candidates_dir: Path = DEFAULT_CANDIDATES_DIR,
    max_new: int = 28,
    batch_tag: str = "b",
) -> dict[str, int]:
    candidates_dir.mkdir(parents=True, exist_ok=True)
    emotions_dir = candidates_dir / "emotions"
    emotions_dir.mkdir(parents=True, exist_ok=True)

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

    pool: list[tuple[Path, Path, dict[str, Any], dict[str, str]]] = []
    for m_dir, meta in all_metas:
        km_by_clip = {s["clip_16k"]: s.get("clean_km", "") for s in (meta.get("segments") or []) if s.get("kept")}
        for actor in meta.get("actors") or []:
            if float(actor.get("source_snr_db") or 0.0) < 16.0:
                continue
            wav_p = m_dir / "actors_48k" / actor["actor_wav"]
            if wav_p.is_file():
                pool.append((m_dir, wav_p, actor, km_by_clip))

    # Prefer actors that have real emotion clips + underrepresented archetypes + highest SNR.
    pool.sort(
        key=lambda item: (
            len(item[2].get("emotions") or []) == 0,
            counts.get(item[2]["archetype"], 0),
            -len(item[2].get("emotions") or []),
            -float(item[2].get("source_snr_db") or 0.0),
        )
    )

    added_actors = 0
    added_emos = 0
    seq = 1
    for m_dir, wav_p, actor, km_by_clip in pool:
        if added_actors >= max_new:
            break
        arch = str(actor["archetype"])
        kind = str(actor["kind"])
        region = str(actor.get("style_region") or kind)
        tag_stem = region if region in ("korean", "chinese", "indian", "animation", "western") else kind
        cand_name = f"khddir_{tag_stem}{batch_tag}{seq}"
        seq += 1
        dst_name = f"{arch}__{cand_name}.wav"
        while dst_name in existing_files:
            cand_name = f"khddir_{tag_stem}{batch_tag}{seq}"
            seq += 1
            dst_name = f"{arch}__{cand_name}.wav"
        shutil.copy2(wav_p, candidates_dir / dst_name)
        dst_stem = Path(dst_name).stem

        saved_emos: list[str] = []
        src_stem = str(actor.get("actor_stem") or Path(actor["actor_wav"]).stem)
        emo_src_dir = m_dir / "emotions_48k"
        for emo in actor.get("emotions") or []:
            ep = emo_src_dir / f"{src_stem}__{emo}.wav"
            if ep.is_file():
                shutil.copy2(ep, emotions_dir / f"{dst_stem}__{emo}.wav")
                saved_emos.append(emo)
                added_emos += 1

        entry: dict[str, Any] = {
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
            "direct_reference": True,
            "source_movie": str(actor.get("slug") or ""),
            "style_region": region,
        }
        if saved_emos:
            entry["emotions"] = saved_emos
        voices.append(entry)
        existing_files.add(dst_name)
        counts[arch] += 1
        added_actors += 1
        if actor.get("wavlm_f16_b64"):
            embs_doc["embeddings"][dst_name] = actor["wavlm_f16_b64"]

    manifest["voices"] = voices
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    emb_p.write_text(json.dumps(embs_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[vb-blitz] Added {added_actors} direct 48kHz actors + {added_emos} real emotion WAVs (total={len(voices)})", flush=True)
    return {"added_actors": added_actors, "added_emotions": added_emos, "total_voices": len(voices)}


def run_self_test() -> None:
    compile(REMOTE_G4_WORKER, "remote_g4_blitz.py", "exec")
    assert len(BLITZ_MOVIES) == 12
    print("harvest_khdiamond_g4_blitz self-test PASSED")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--account", default="acc11")
    p.add_argument("--allow-t4", action="store_true", help="Allow adopting a live browser-connected T4 runtime")
    p.add_argument("--pool-free", action="store_true", help="Allocate a Free-tier T4 from ColabPool instead of adopting a browser G4")
    p.add_argument("--pool-offset", type=int, default=0, help="Starting account offset when using --pool-free")
    p.add_argument("--movies-json", default="", help="Optional JSON file containing a list of movie dicts to harvest")
    p.add_argument("--batch-tag", default="b", help="Short candidate name suffix tag (default: b)")
    p.add_argument("--manifest-url", default=DEFAULT_MANIFEST_URL)
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--demucs-model", default="htdemucs_ft")
    p.add_argument("--max-new-vb", type=int, default=28)
    p.add_argument("--slice-timeout", type=int, default=240)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    movies_list = json.loads(Path(args.movies_json).read_text(encoding="utf-8")) if args.movies_json else BLITZ_MOVIES
    out_root = Path(args.out_root)
    slice_dir = out_root / f"_blitz_slices_{args.batch_tag}"
    slice_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sequential local HLS slicing (no proxy contention)
    sliced_entries = []
    for m in movies_list:
        if (out_root / m["slug"] / "segments_transcribed.json").is_file():
            print(f"[blitz] Already transcribed {m['slug']}; skipping slice.", flush=True)
            continue
        m4a = slice_dir / f"{m['slug']}.m4a"
        if m4a.is_file() and m4a.stat().st_size > 2_000_000:
            print(f"[blitz] Reusing {m['slug']}.m4a ({m4a.stat().st_size//1024} KB)", flush=True)
            sliced_entries.append(m)
            continue
        try:
            url = resolve_stream_url(args.manifest_url, m["khd_id"])
            print(f"[blitz] Slicing {m['slug']} ({m['style_region']}) {m['duration']}s @ {m['offset']}s...", flush=True)
            slice_hls_audio(url, m4a, m["offset"], m["duration"], timeout_s=args.slice_timeout)
            print(f"[blitz] Sliced {m['slug']} -> {m4a.stat().st_size/(1024*1024):.1f} MB", flush=True)
            sliced_entries.append(m)
        except Exception as exc:
            m4a.unlink(missing_ok=True)
            print(f"[blitz] Slice SKIP {m['slug']}: {exc}", flush=True)

    if not sliced_entries:
        raise RuntimeError("No KHDiamond blitz slices succeeded")

    # 2. Either adopt live browser G4/A100 OR allocate a Free-tier T4 from ColabPool
    pool = ColabPool()
    keep_backend = True
    endpoint = ""
    if args.pool_free:
        session_name = f"khd_t4_blitz_{args.batch_tag}"
        profile = pool.allocate_session(
            DEFAULT_COLAB_BIN,
            session_name,
            gpu="T4",
            wait_cycles=2,
            cooldown_s=20.0,
            start_offset=args.pool_offset,
            allow_free_fallback=True,
        )
        env = profile.build_env(include_proxy=False)
        accel = "T4"
        keep_backend = False
    else:
        picked = discover_browser_gpu(pool, (args.account,), DEFAULT_COLAB_BIN, allow_t4=args.allow_t4)
        if picked is None:
            raise RuntimeError(f"No live GPU runtime found on {args.account}")
        acct, sess = picked
        endpoint, accel = str(sess.get("endpoint") or ""), str(sess.get("accelerator") or "G4").upper()
        profile = pool.get_profile(acct, resolve_email=False)
        env = profile.build_env(include_proxy=False)
        session_name = f"khd_blitz_{args.batch_tag}"
        adopt_session(profile, session_name, endpoint, accel)

    try:
        with tempfile.TemporaryDirectory(prefix="khd_g4_blitz_") as td:
            td_p = Path(td)
            slices_tar = td_p / "g4_slices.tar"
            with tarfile.open(slices_tar, "w") as tf:
                for m in sliced_entries:
                    tf.add(slice_dir / f"{m['slug']}.m4a", arcname=f"{m['slug']}.m4a")
            manifest_p = td_p / "blitz_manifest.json"
            manifest_p.write_text(json.dumps(sliced_entries, indent=2), encoding="utf-8")
            worker_p = td_p / "remote_g4_blitz.py"
            worker_p.write_text(REMOTE_G4_WORKER, encoding="utf-8")

            cur_counts: dict[str, int] = {}
            vb_m = DEFAULT_CANDIDATES_DIR / "manifest.json"
            if vb_m.is_file():
                for v in json.loads(vb_m.read_text(encoding="utf-8")).get("voices") or []:
                    a = str(v.get("archetype") or "")
                    if a:
                        cur_counts[a] = cur_counts.get(a, 0) + 1
            counts_p = td_p / "existing_counts.json"
            counts_p.write_text(json.dumps(cur_counts), encoding="utf-8")

            _exec_py(
                DEFAULT_COLAB_BIN,
                env,
                session_name,
                f"import os, shutil; shutil.rmtree({REMOTE_BLITZ_DIR!r}, ignore_errors=True); os.makedirs({REMOTE_BLITZ_DIR!r}, exist_ok=True); print('READY')",
            )
            print(f"[blitz] Uploading {len(sliced_entries)} slices ({slices_tar.stat().st_size/(1024*1024):.1f} MB) to {accel}...", flush=True)
            upload_file_chunked(DEFAULT_COLAB_BIN, session_name, slices_tar, f"{REMOTE_BLITZ_DIR}/g4_slices.tar", td_p, env=env)
            upload_file_chunked(DEFAULT_COLAB_BIN, session_name, manifest_p, f"{REMOTE_BLITZ_DIR}/blitz_manifest.json", td_p, env=env)
            upload_file_chunked(DEFAULT_COLAB_BIN, session_name, worker_p, f"{REMOTE_BLITZ_DIR}/remote_g4_blitz.py", td_p, env=env)
            upload_file_chunked(DEFAULT_COLAB_BIN, session_name, counts_p, f"{REMOTE_BLITZ_DIR}/existing_counts.json", td_p, env=env)

        launch = f"""
import subprocess, pathlib
w = pathlib.Path({REMOTE_BLITZ_DIR!r})
cmd = (
    f"python3 -u {{w}}/remote_g4_blitz.py "
    f"--slices-tar {{w}}/g4_slices.tar "
    f"--manifest {{w}}/blitz_manifest.json "
    f"--existing-counts {{w}}/existing_counts.json "
    f"--demucs-model {args.demucs_model} "
    f"--output-tar /content/khd_g4_blitz_out.tar.gz "
    f"> {{w}}/b.log 2>&1; echo $? > {{w}}/b.rc"
)
p = subprocess.Popen(["bash", "-lc", cmd], start_new_session=True)
(w / "b.pid").write_text(str(p.pid))
print("BLITZ_PID=" + str(p.pid))
"""
        print(_exec_py(DEFAULT_COLAB_BIN, env, session_name, launch, timeout=60).strip(), flush=True)

        offset, rc_val = 0, None
        deadline = time.time() + 2400
        while time.time() < deadline:
            time.sleep(15)
            poll = f"""
import json, pathlib, subprocess
w = pathlib.Path({REMOTE_BLITZ_DIR!r})
lp, rp, pp = w / 'b.log', w / 'b.rc', w / 'b.pid'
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
        alive = (subprocess.run(['bash', '-lc', f'kill -0 {{pid}} 2>/dev/null']).returncode == 0)
print('POLL:' + json.dumps({{'off': noff, 'rc': rc, 'alive': alive, 'txt': txt[-12000:]}}))
"""
            try:
                pout = _exec_py(DEFAULT_COLAB_BIN, env, session_name, poll, timeout=90)
            except Exception as exc:
                if "not found" in str(exc).lower() and not args.pool_free and endpoint:
                    try:
                        adopt_session(profile, session_name, endpoint, accel)
                    except Exception:
                        pass
                print(f"[blitz-poll] warn: {exc}", flush=True)
                continue
            for line in pout.splitlines():
                if line.startswith("POLL:"):
                    info = json.loads(line.split("POLL:", 1)[1])
                    offset = int(info["off"])
                    if info["txt"].strip():
                        for tl in info["txt"].replace("\r", "\n").splitlines():
                            s_tl = tl.strip()
                            if s_tl and not s_tl.startswith(tuple(f"{d}%" for d in range(10))) and "seconds/s]" not in s_tl:
                                print(s_tl[:180], flush=True)
                    if info["rc"] not in (None, ""):
                        rc_val = int(info["rc"])
                        break
                    if not info["alive"] and info["rc"] in (None, ""):
                        raise RuntimeError("Remote G4 blitz worker exited without writing b.rc")
            if rc_val is not None:
                break
        if rc_val != 0:
            raise RuntimeError(f"Remote G4 blitz failed rc={rc_val}")

        local_tar = out_root / f"khd_g4_blitz_out_{args.batch_tag}.tar.gz"
        with tempfile.TemporaryDirectory(prefix="blitz_dl_") as dl_td:
            download_file_chunked(DEFAULT_COLAB_BIN, session_name, "/content/khd_g4_blitz_out.tar.gz", local_tar, Path(dl_td), env=env)
        with tempfile.TemporaryDirectory(prefix=f"blitz_ext_{args.batch_tag}_") as ext_td:
            ext_root = Path(ext_td)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(ext_root)
            src_root = (ext_root / "out") if (ext_root / "out").is_dir() else ext_root
            for ch in src_root.iterdir():
                dst = out_root / ch.name
                if dst.exists():
                    shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                shutil.move(str(ch), str(dst))
        local_tar.unlink(missing_ok=True)
    finally:
        safe_stop_colab_session(DEFAULT_COLAB_BIN, session_name, env=env, keep_backend=keep_backend)

    shutil.rmtree(slice_dir, ignore_errors=True)

    # 3. Parallel 4-thread gemini-audio transcription on VPS
    new_metas: list[tuple[Path, dict[str, Any]]] = []
    targets = [out_root / m["slug"] for m in sliced_entries if (out_root / m["slug"] / "segments_meta.json").is_file()]
    def _asr_one(m_dir: Path):
        meta = json.loads((m_dir / "segments_meta.json").read_text(encoding="utf-8"))
        meta = transcribe_pure_clips(meta, m_dir, batch_size=8)
        return m_dir, meta

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_asr_one, d): d.name for d in targets}
        for f in as_completed(futs):
            slug = futs[f]
            try:
                m_dir, meta = f.result()
                print(f"[blitz-asr] {slug}: kept={meta.get('kept_transcribed', 0)}/{len(meta.get('segments', []))}, actors={len(meta.get('actors', []))}", flush=True)
                new_metas.append((m_dir, meta))
            except Exception as exc:
                print(f"[blitz-asr] ERR {slug}: {exc}", flush=True)

    if new_metas and args.max_new_vb > 0:
        reg = register_blitz_actors_and_emotions(new_metas, max_new=args.max_new_vb, batch_tag=args.batch_tag)
        print(json.dumps(reg, indent=2), flush=True)
    elif new_metas:
        print(f"[vb-blitz] Skipping Voice Bank update (--max-new-vb 0); transcribed {len(new_metas)} movies.", flush=True)


if __name__ == "__main__":
    main()
