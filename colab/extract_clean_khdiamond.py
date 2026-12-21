"""Extract high-SNR solo actor voices from KhDiamond streams using Voicebox-style SNR gating, clustering, and VoxCPM2 cloning."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from diarizer import CAST_SPECS, _VOICE_F0_BANDS, _f0_band_distance, estimate_voice_f0


def ensure_clone_deps() -> None:
    """Install Demucs / VoxCPM / sklearn runtime deps when running on a fresh Colab T4."""
    pkgs = []
    for mod, pkg in (
        ("soundfile", "soundfile"),
        ("sklearn", "scikit-learn"),
        ("librosa", "librosa"),
        ("transformers", "transformers"),
        ("demucs", "demucs"),
        ("voxcpm", "voxcpm"),
    ):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print(f"[khd-setup] Installing: {', '.join(pkgs)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])


def normalize_audio_rms(audio, target_db: float = -20.0, peak_limit: float = 0.85):
    """Voicebox-style RMS loudness normalization with soft peak clamping."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms > 1e-6:
        gain = (10.0 ** (target_db / 20.0)) / rms
        arr = arr * gain
    return np.clip(arr, -peak_limit, peak_limit).astype(np.float32)


def _resample_linear(audio, src_sr: int, target_sr: int):
    import numpy as np

    if src_sr == target_sr or len(audio) == 0:
        return np.asarray(audio, dtype=np.float32)
    ratio = target_sr / float(src_sr)
    idx = (np.arange(int(round(len(audio) * ratio))) / ratio).astype(np.int64)
    return np.asarray(audio[np.clip(idx, 0, len(audio) - 1)], dtype=np.float32)


def _trim_silence(audio, sr: int, threshold: float = 0.008, pad_ms: int = 45):
    import numpy as np

    if audio.size == 0:
        return audio
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    idx = np.where(mask)[0]
    pad = int(sr * (pad_ms / 1000.0))
    return audio[max(0, int(idx[0]) - pad) : min(audio.shape[0], int(idx[-1]) + pad + 1)]


def _separate_stems(audio_path: Path, demucs_dir: Path) -> tuple[Path, Path]:
    """Separate vocals/accompaniment via Demucs, decoding non-WAV slices cleanly first."""
    src_input = audio_path
    tmp_wav: Path | None = None
    if audio_path.suffix.lower() != ".wav":
        wav_dir = demucs_dir / "_src"
        wav_dir.mkdir(parents=True, exist_ok=True)
        tmp_wav = wav_dir / f"{audio_path.stem}.wav"
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-vn",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(tmp_wav),
            ]
        )
        src_input = tmp_wav

    try:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "demucs",
                "--two-stems=vocals",
                "-n",
                "htdemucs",
                "-o",
                str(demucs_dir),
                str(src_input),
            ]
        )
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    stem_dir = demucs_dir / "htdemucs" / audio_path.stem
    return stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"


def _extract_clean_snr_segments(
    vocals_wav: Path,
    no_vocals_wav: Path,
    seg_dir: Path,
    prefix: str,
    min_snr_db: float = 10.0,
) -> list[dict]:
    import numpy as np
    import soundfile as sf

    voc, sr = sf.read(vocals_wav, dtype="float32")
    bg, _ = sf.read(no_vocals_wav, dtype="float32")
    if voc.ndim > 1:
        voc = voc.mean(axis=1)
    if bg.ndim > 1:
        bg = bg.mean(axis=1)
    n_min = min(len(voc), len(bg))
    voc, bg = voc[:n_min], bg[:n_min]

    hop = int(sr * 0.06)
    flags = [
        float(np.sqrt(np.mean(voc[s : s + hop] ** 2))) >= 0.025
        for s in range(0, len(voc) - hop, hop)
    ]

    spans: list[tuple[int, int]] = []
    in_seg = False
    s_idx = 0
    gaps = 0
    for i, active in enumerate(flags):
        if active:
            if not in_seg:
                in_seg = True
                s_idx = i * hop
            gaps = 0
        elif in_seg:
            gaps += 1
            if gaps >= 4:
                e_idx = (i - gaps + 1) * hop
                if e_idx > s_idx:
                    spans.append((s_idx, e_idx))
                in_seg = False
                gaps = 0

    min_len = int(sr * 1.4)
    max_len = int(sr * 8.0)
    seg_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for idx, (s, e) in enumerate(spans):
        if e - s < min_len:
            continue
        e_cap = min(e, s + max_len)
        v_clip = _trim_silence(voc[s:e_cap].copy(), sr)
        if len(v_clip) < min_len:
            continue
        b_clip = bg[s:e_cap]
        v_rms = float(np.sqrt(np.mean(v_clip**2)))
        b_rms = float(np.sqrt(np.mean(b_clip**2))) if len(b_clip) else 0.0
        if v_rms < 0.025:
            continue
        snr_db = float(20.0 * np.log10(v_rms / (b_rms + 1e-6)))
        if snr_db < min_snr_db:
            continue
        f0 = estimate_voice_f0(v_clip, sr)
        if f0 is None or f0 < 70.0 or f0 > 350.0:
            continue

        v_norm = normalize_audio_rms(v_clip, target_db=-20.0, peak_limit=0.85)
        out_p = seg_dir / f"{prefix}_{idx:04d}.wav"
        sf.write(out_p, v_norm, sr)
        results.append(
            {
                "path": str(out_p),
                "start_s": round(s / sr, 2),
                "end_s": round(e_cap / sr, 2),
                "f0": float(f0),
                "rms": v_rms,
                "snr_db": round(snr_db, 1),
                "dur_s": round(len(v_norm) / sr, 2),
            }
        )
    return results


def build_composite_reference(
    items: list[dict],
    out_path: Path,
    target_sr: int = 24000,
    target_s: float = 10.0,
    max_s: float = 16.0,
    gap_s: float = 0.15,
) -> dict:
    """Voicebox-style builder: stitch top-SNR solo lines chronologically with 150ms silence gaps."""
    import numpy as np
    import soundfile as sf

    ranked = sorted(items, key=lambda x: (x.get("snr_db", 0.0), x.get("dur_s", 0.0)), reverse=True)
    chosen: list[dict] = []
    total = 0.0
    for item in ranked:
        dur = float(item.get("dur_s") or 0.0)
        if dur < 1.2:
            continue
        if chosen and total + dur > max_s:
            continue
        chosen.append(item)
        total += dur
        if total >= target_s:
            break

    if not chosen:
        chosen = ranked[:1]
    chosen.sort(key=lambda x: (str(x.get("path", "")), float(x.get("start_s", 0.0))))

    gap = np.zeros(int(round(gap_s * target_sr)), dtype=np.float32)
    parts: list = []
    for item in chosen:
        wav, sr = sf.read(item["path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = normalize_audio_rms(_resample_linear(wav, sr, target_sr), target_db=-20.0, peak_limit=0.85)
        if parts:
            parts.append(gap)
        parts.append(wav)

    composite = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, composite, target_sr)
    return {
        "clips_used": len(chosen),
        "total_dur_s": round(len(composite) / float(target_sr), 2),
        "mean_snr_db": round(float(np.mean([float(x.get("snr_db", 0.0)) for x in chosen])), 1) if chosen else 0.0,
    }


def assign_cluster_archetypes(
    clusters: list[dict],
    kind: str,
    existing_counts: dict[str, int] | None = None,
) -> list[str]:
    """Assign distinct F0-matched archetypes across discovered speaker clusters."""
    female_slots = ("female_warm", "female_young", "female_soft", "female_warrior", "female_mature", "female_child")
    male_slots = (
        "male_adult",
        "male_deep",
        "male_brisk",
        "male_commander",
        "male_young",
        "male_gruff",
        "male_elder",
        "male_boy",
    )
    counts = {str(k): int(v) for k, v in (existing_counts or {}).items()}
    used: set[str] = set()
    assigned: list[str] = []
    for c in clusters:
        f0 = float(c.get("median_f0") or 150.0)
        if f0 >= 235.0 and kind == "animation":
            pool = ("female_child", "female_young", "female_warm", "female_mature", "female_soft", "male_boy")
        elif f0 >= 195.0 and kind == "animation" and f0 < 235.0:
            pool = ("male_boy", "female_young", "female_warm", "female_soft", "female_mature")
        elif f0 >= 202.0:
            pool = female_slots
        else:
            pool = male_slots
        cands = sorted(pool, key=lambda arch: (arch in used, round(_f0_band_distance(arch, f0), 1), counts.get(arch, 0)))
        pick = cands[0]
        used.add(pick)
        counts[pick] = counts.get(pick, 0) + 1
        assigned.append(pick)
    return assigned


def _cluster_group(segs: list[dict], device: str, extractor, sv_model) -> list[dict]:
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    if not segs:
        return []

    embs = []
    for item in segs:
        clip, sr = sf.read(item["path"], dtype="float32")
        if clip.ndim > 1:
            clip = clip.mean(axis=1)
        clip_16 = _resample_linear(clip, sr, 16000)
        with torch.no_grad():
            inputs = extractor(clip_16, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            emb = sv_model(**inputs).embeddings.squeeze().detach().cpu().numpy().astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-9)
        embs.append(emb)

    mat = np.stack(embs)
    if len(segs) == 1:
        labels = [0]
    else:
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.18,
            metric="cosine",
            linkage="average",
        ).fit_predict(mat).tolist()

    grouped: dict[int, list[dict]] = {}
    for s, lbl in zip(segs, labels):
        grouped.setdefault(int(lbl), []).append(s)

    clusters: list[dict] = []
    for lbl, items in grouped.items():
        items.sort(key=lambda x: x["snr_db"], reverse=True)
        med_f0 = float(np.median([x["f0"] for x in items]))
        best = items[0]
        clusters.append(
            {
                "cluster": lbl,
                "count": len(items),
                "median_f0": round(med_f0, 1),
                "best_path": best["path"],
                "best_snr_db": best["snr_db"],
                "best_dur_s": best["dur_s"],
                "items": items,
            }
        )
    clusters.sort(key=lambda c: (c["count"] >= 2, c["best_snr_db"], c["count"]), reverse=True)
    return clusters


def stage_extract() -> None:
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    work = Path("/content/autodub/khd_slices")
    demucs_dir = work / "demucs"
    seg_dir = work / "segs"
    refs_root = Path("/content/autodub/khd_clean_actors")
    refs_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    groups: dict[str, list[dict]] = {"animation": [], "human": []}
    for kind, pattern in (("animation", "anim*.m4a"), ("human", "human*.m4a")):
        for p in sorted(work.glob(pattern)):
            if p.stat().st_size < 10_000:
                print(f"[snr] Skipped tiny/empty slice {p.name} ({p.stat().st_size} bytes)", flush=True)
                continue
            try:
                voc, bg = _separate_stems(p, demucs_dir)
                segs = _extract_clean_snr_segments(voc, bg, seg_dir / kind, p.stem, min_snr_db=8.5)
                groups[kind].extend(segs)
                print(f"[snr] {p.name} -> {len(segs)} clean SNR>=8.5dB segments", flush=True)
            except Exception as exc:
                print(f"[snr] Skipped {p.name}: {exc}", flush=True)
        shutil.rmtree(demucs_dir, ignore_errors=True)

    sv_model_id = "microsoft/wavlm-base-plus-sv"
    extractor = AutoFeatureExtractor.from_pretrained(sv_model_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_model_id).to(device).eval()

    counts_path = work / "existing_counts.json"
    existing_counts = json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.is_file() else {}

    meta: dict[str, list[dict]] = {}
    for kind in ("animation", "human"):
        clusters = _cluster_group(groups[kind], device, extractor, sv_model)
        print(f"[clusters] {kind}: {len(clusters)} distinct actors from {len(groups[kind])} clean clips", flush=True)
        out_sub = refs_root / kind
        out_sub.mkdir(parents=True, exist_ok=True)
        top_clusters = clusters[:10]
        archetypes = assign_cluster_archetypes(top_clusters, kind, existing_counts=existing_counts)
        kept = []
        for idx, (c, arch) in enumerate(zip(top_clusters, archetypes), start=1):
            dest = out_sub / f"{kind}_actor_{idx}.wav"
            comp_stats = build_composite_reference(c.pop("items", []), dest, target_sr=24000)
            c["raw_file"] = dest.name
            c["best_path"] = str(dest)
            c["archetype"] = arch
            c.update(comp_stats)
            kept.append(c)
            print(
                f"  [{kind}] #{idx} -> {arch}: F0={c['median_f0']}Hz | SNR={c['mean_snr_db']}dB | "
                f"{c['clips_used']} clips stitched ({c['total_dur_s']}s) | {dest.name}",
                flush=True,
            )
        meta[kind] = kept

    (refs_root / "actors.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(seg_dir, ignore_errors=True)


def _guess_archetype(f0: float, kind: str) -> str:
    if f0 < 148.0:
        return "male_deep" if f0 < 122.0 else "male_adult"
    if f0 < 185.0:
        return "male_young"
    if kind == "animation" and f0 < 235.0:
        return "male_boy"
    if f0 < 265.0:
        return "female_warm"
    if f0 < 295.0:
        return "female_young"
    return "female_child"


def stage_clone(model_id: str = "ravuthz/VoxCPM2-khmer") -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    refs_root = Path("/content/autodub/khd_clean_actors")
    meta = json.loads((refs_root / "actors.json").read_text(encoding="utf-8"))
    out_dir = Path("/content/autodub/khd_cloned")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VoxCPM.from_pretrained(model_id, load_denoiser=False, device=device)
    sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)

    cloned_meta: dict[str, list[dict]] = {"animation": [], "human": []}
    for kind in ("animation", "human"):
        for item in meta.get(kind, []):
            ref_wav = item["best_path"]
            guess_arch = str(item.get("archetype") or _guess_archetype(item["median_f0"], kind))
            _, anchor_text = CAST_SPECS.get(guess_arch, CAST_SPECS["female_warm"])
            best_wav = None
            best_f0 = None
            best_dist = float("inf")
            for attempt in range(4):
                cand_wav = np.asarray(
                    model.generate(
                        text=anchor_text,
                        reference_wav_path=ref_wav,
                        cfg_value=2.0 + (0.15 * attempt),
                        inference_timesteps=12,
                    ),
                    dtype=np.float32,
                ).squeeze()
                cand_wav = _trim_silence(cand_wav, sr)
                cf0 = estimate_voice_f0(cand_wav, sr)
                dist = _f0_band_distance(guess_arch, cf0)
                if dist < best_dist:
                    best_dist = dist
                    best_wav = cand_wav
                    best_f0 = cf0
                if dist == 0.0:
                    break

            assert best_wav is not None
            final_wav = normalize_audio_rms(best_wav, target_db=-20.0, peak_limit=0.85)
            out_name = item["raw_file"].replace(".wav", "_clone.wav")
            sf.write(out_dir / out_name, final_wav, sr)
            row = dict(item)
            row["guessed_archetype"] = guess_arch
            row["clone_file"] = out_name
            row["spoken_text"] = anchor_text
            row["cloned_f0_hz"] = round(best_f0, 1) if best_f0 else None
            row["band_dist"] = round(float(best_dist), 1)
            cloned_meta[kind].append(row)
            print(
                f"[clone] {item['raw_file']} ({item['median_f0']}Hz) -> {out_name} "
                f"(F0={row['cloned_f0_hz']}Hz, dist={row['band_dist']}, {guess_arch})",
                flush=True,
            )

    (out_dir / "cloned.json").write_text(json.dumps(cloned_meta, indent=2, ensure_ascii=False), encoding="utf-8")


def stage_direct_reference() -> None:
    """Keep real 1st-generation Demucs-separated KHDiamond actor composite WAVs without re-synthesis."""
    import numpy as np
    import soundfile as sf

    refs_root = Path("/content/autodub/khd_clean_actors")
    meta = json.loads((refs_root / "actors.json").read_text(encoding="utf-8"))
    out_dir = Path("/content/autodub/khd_cloned")
    out_dir.mkdir(parents=True, exist_ok=True)

    direct_meta: dict[str, list[dict]] = {"animation": [], "human": []}
    for kind in ("animation", "human"):
        for item in meta.get(kind, []):
            ref_wav = Path(item["best_path"])
            if not ref_wav.is_file():
                continue
            wav, sr = sf.read(ref_wav, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            final_wav = normalize_audio_rms(wav, target_db=-20.0, peak_limit=0.85)
            out_name = item["raw_file"].replace(".wav", "_direct.wav")
            sf.write(out_dir / out_name, final_wav, sr)
            row = dict(item)
            row["guessed_archetype"] = str(item.get("archetype") or _guess_archetype(item["median_f0"], kind))
            row["clone_file"] = out_name
            row["direct_reference"] = True
            row["cloned_f0_hz"] = round(float(item.get("median_f0") or 0.0), 1)
            row["band_dist"] = round(float(_f0_band_distance(row["guessed_archetype"], row["cloned_f0_hz"])), 1)
            direct_meta[kind].append(row)
            print(
                f"[direct] {item['raw_file']} -> {out_name} (F0={row['cloned_f0_hz']}Hz, {row['guessed_archetype']})",
                flush=True,
            )
    (out_dir / "cloned.json").write_text(json.dumps(direct_meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract", "clone", "direct"], required=True)
    parser.add_argument("--direct-reference", action="store_true", help="Export real 1st-gen KHDiamond WAVs instead of synthetic cloning")
    parser.add_argument("--model", default="ravuthz/VoxCPM2-khmer", help="VoxCPM2 model ID for synthetic clone stage")
    args = parser.parse_args()
    ensure_clone_deps()
    if args.stage == "extract":
        stage_extract()
    elif args.stage == "direct" or args.direct_reference:
        stage_direct_reference()
    else:
        stage_clone(model_id=args.model)


if __name__ == "__main__":
    main()
