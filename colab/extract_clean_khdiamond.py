"""Extract high-SNR solo actor voices from KhDiamond HLS slices (Demucs + SNR gate + WavLM + VoxCPM2)."""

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
            str(audio_path),
        ]
    )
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

    min_len = int(sr * 2.3)
    max_len = int(sr * 5.0)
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
        if v_rms < 0.028:
            continue
        snr_db = float(20.0 * np.log10(v_rms / (b_rms + 1e-6)))
        if snr_db < min_snr_db:
            continue
        f0 = estimate_voice_f0(v_clip, sr)
        if f0 is None or f0 < 70.0 or f0 > 350.0:
            continue

        # Lightly attenuate low rumble (<85 Hz) and normalize to -2 dBFS for clean reference
        peak = float(np.max(np.abs(v_clip)))
        if peak > 1e-4:
            v_clip = v_clip * (0.79 / peak)
        out_p = seg_dir / f"{prefix}_{idx:04d}.wav"
        sf.write(out_p, v_clip, sr)
        results.append(
            {
                "path": str(out_p),
                "f0": float(f0),
                "rms": v_rms,
                "snr_db": round(snr_db, 1),
                "dur_s": round(len(v_clip) / sr, 2),
            }
        )
    return results


def _cluster_group(segs: list[dict], device: str, extractor, sv_model) -> list[dict]:
    import numpy as np
    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering

    if not segs:
        return []

    embs = []
    for item in segs:
        clip, sr = sf.read(item["path"], dtype="float32")
        if clip.ndim > 1:
            clip = clip.mean(axis=1)
        if sr != 16000:
            ratio = 16000 / sr
            idx = (np.arange(int(len(clip) * ratio)) / ratio).astype(np.int64)
            clip_16 = clip[np.clip(idx, 0, len(clip) - 1)]
        else:
            clip_16 = clip
        with torch.no_grad():
            inputs = extractor(clip_16, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            emb = sv_model(**inputs).embeddings.squeeze().detach().cpu().numpy().astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-9)
        embs.append(emb)

    if len(segs) == 1:
        labels = [0]
    else:
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.36,
            metric="cosine",
            linkage="average",
        ).fit_predict(np.stack(embs)).tolist()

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
            }
        )
    clusters.sort(key=lambda c: (c["best_snr_db"], c["count"]), reverse=True)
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
            voc, bg = _separate_stems(p, demucs_dir)
            segs = _extract_clean_snr_segments(voc, bg, seg_dir / kind, p.stem, min_snr_db=9.0)
            groups[kind].extend(segs)
            print(f"[snr] {p.name} -> {len(segs)} clean SNR>=9dB segments", flush=True)
        shutil.rmtree(demucs_dir, ignore_errors=True)

    sv_model_id = "microsoft/wavlm-base-plus-sv"
    extractor = AutoFeatureExtractor.from_pretrained(sv_model_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_model_id).to(device).eval()

    meta: dict[str, list[dict]] = {}
    for kind in ("animation", "human"):
        clusters = _cluster_group(groups[kind], device, extractor, sv_model)
        print(f"[clusters] {kind}: {len(clusters)} distinct actors from {len(groups[kind])} clean clips", flush=True)
        out_sub = refs_root / kind
        out_sub.mkdir(parents=True, exist_ok=True)
        kept = []
        for idx, c in enumerate(clusters[:8], start=1):
            dest = out_sub / f"{kind}_actor_{idx}.wav"
            shutil.copy2(c["best_path"], dest)
            c["raw_file"] = dest.name
            c["best_path"] = str(dest)
            kept.append(c)
            print(
                f"  [{kind}] #{idx}: F0={c['median_f0']}Hz | SNR={c['best_snr_db']}dB | n={c['count']} clips | {dest.name}",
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


def stage_clone() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    refs_root = Path("/content/autodub/khd_clean_actors")
    meta = json.loads((refs_root / "actors.json").read_text(encoding="utf-8"))
    out_dir = Path("/content/autodub/khd_cloned")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, device=device)
    sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)

    cloned_meta: dict[str, list[dict]] = {"animation": [], "human": []}
    for kind in ("animation", "human"):
        for item in meta.get(kind, []):
            ref_wav = item["best_path"]
            guess_arch = _guess_archetype(item["median_f0"], kind)
            _, anchor_text = CAST_SPECS[guess_arch]
            wav = np.asarray(
                model.generate(
                    text=anchor_text,
                    reference_wav_path=ref_wav,
                    cfg_value=2.0,
                    inference_timesteps=12,
                ),
                dtype=np.float32,
            ).squeeze()
            wav = _trim_silence(wav, sr)
            cf0 = estimate_voice_f0(wav, sr)
            out_name = item["raw_file"].replace(".wav", "_clone.wav")
            sf.write(out_dir / out_name, wav, sr)
            row = dict(item)
            row["guessed_archetype"] = guess_arch
            row["clone_file"] = out_name
            row["cloned_f0_hz"] = round(cf0, 1) if cf0 else None
            cloned_meta[kind].append(row)
            print(
                f"[clone] {item['raw_file']} ({item['median_f0']}Hz) -> {out_name} ({row['cloned_f0_hz']}Hz, {guess_arch})",
                flush=True,
            )

    (out_dir / "cloned.json").write_text(json.dumps(cloned_meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract", "clone"], required=True)
    args = parser.parse_args()
    if args.stage == "extract":
        stage_extract()
    else:
        stage_clone()


if __name__ == "__main__":
    main()
