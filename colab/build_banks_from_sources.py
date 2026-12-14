"""Colab T4 two-stage builder: (1) Demucs+WavLM actor extraction, (2) VoxCPM2 voice-bank cloning."""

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


def _separate_vocals(audio_path: Path, demucs_dir: Path) -> Path:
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
    return demucs_dir / "htdemucs" / audio_path.stem / "vocals.wav"


def _segment_solo_speech(vocals_wav: Path, seg_dir: Path, prefix: str) -> list[tuple[Path, float, float]]:
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(vocals_wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    hop = int(sr * 0.06)
    flags = [
        float(np.sqrt(np.mean(wav[s : s + hop] ** 2))) >= 0.024
        for s in range(0, len(wav) - hop, hop)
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

    min_len = int(sr * 2.2)
    max_len = int(sr * 5.0)
    out: list[tuple[Path, float, float]] = []
    seg_dir.mkdir(parents=True, exist_ok=True)
    for n, (s, e) in enumerate(spans):
        if e - s < min_len:
            continue
        clip = _trim_silence(wav[s : min(e, s + max_len)].copy(), sr)
        if len(clip) < min_len:
            continue
        rms = float(np.sqrt(np.mean(clip**2)))
        if rms < 0.028:
            continue
        f0 = estimate_voice_f0(clip, sr)
        if f0 is None or f0 < 68.0 or f0 > 370.0:
            continue
        seg_p = seg_dir / f"{prefix}_{n:04d}.wav"
        sf.write(seg_p, clip, sr)
        out.append((seg_p, f0, rms))
    return out


def _cluster_actors(
    segments: list[tuple[Path, float, float]],
    device: str,
    extractor,
    sv_model,
) -> list[dict]:
    import numpy as np
    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering

    if not segments:
        return []

    embs = []
    valid = []
    for seg_p, f0, rms in segments:
        clip, sr = sf.read(seg_p, dtype="float32")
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
        valid.append((seg_p, f0, rms))

    if len(valid) == 1:
        labels = [0]
    else:
        mat = np.stack(embs)
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.34,
            metric="cosine",
            linkage="average",
        ).fit_predict(mat).tolist()

    by_lbl: dict[int, list[tuple[Path, float, float]]] = {}
    for item, lbl in zip(valid, labels):
        by_lbl.setdefault(int(lbl), []).append(item)

    clusters: list[dict] = []
    for lbl, items in by_lbl.items():
        items.sort(key=lambda x: x[2], reverse=True)
        med_f0 = float(np.median([x[1] for x in items]))
        clusters.append(
            {
                "cluster": lbl,
                "count": len(items),
                "median_f0": med_f0,
                "best_path": str(items[0][0]),
                "best_f0": items[0][1],
            }
        )
    clusters.sort(key=lambda c: c["count"], reverse=True)
    return clusters


def _assign_archetype_refs(clusters: list[dict], bank_kind: str, refs_dir: Path) -> dict[str, dict]:
    target_mid = {arch: 0.5 * (lo + hi) for arch, (lo, hi) in _VOICE_F0_BANDS.items()}
    used_clusters: dict[int, int] = {}
    assigned: dict[str, dict] = {}
    refs_dir.mkdir(parents=True, exist_ok=True)

    order = [
        "male_deep", "male_adult", "male_commander", "male_gruff",
        "male_brisk", "male_elder", "male_young", "male_boy",
        "female_warm", "female_young", "female_soft", "female_mature",
        "female_warrior", "female_child",
    ]
    for arch in order:
        lo, hi = _VOICE_F0_BANDS[arch]
        mid = target_mid[arch]
        in_band = [c for c in clusters if lo <= c["median_f0"] <= hi]
        pool = in_band or [
            c for c in clusters
            if ((arch.startswith("male_") and arch != "male_boy" and c["median_f0"] <= 190.0)
                or (arch == "male_boy" and 185.0 <= c["median_f0"] <= 290.0)
                or (arch.startswith("female_") and c["median_f0"] >= 195.0))
        ] or clusters

        chosen = min(
            pool,
            key=lambda c: (used_clusters.get(c["cluster"], 0), abs(c["median_f0"] - mid), -c["count"]),
        )
        used_clusters[chosen["cluster"]] = used_clusters.get(chosen["cluster"], 0) + 1
        pinned = refs_dir / f"ref_{arch}.wav"
        shutil.copy2(chosen["best_path"], pinned)
        entry = dict(chosen)
        entry["best_path"] = str(pinned)
        assigned[arch] = entry
        print(
            f"[{bank_kind}] {arch:16s} -> cluster #{chosen['cluster']} "
            f"(F0={chosen['median_f0']:.1f}Hz, n={chosen['count']})",
            flush=True,
        )
    return assigned


def stage_extract() -> None:
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    work = Path("/content/autodub/khd_slices")
    demucs_dir = work / "demucs"
    seg_dir = work / "segs"
    refs_root = Path("/content/autodub/chosen_refs")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    anim_segs: list[tuple[Path, float, float]] = []
    for p in sorted(work.glob("anim*.m4a")):
        voc = _separate_vocals(p, demucs_dir)
        anim_segs.extend(_segment_solo_speech(voc, seg_dir / "animation", p.stem))
    shutil.rmtree(demucs_dir, ignore_errors=True)

    human_segs: list[tuple[Path, float, float]] = []
    for p in sorted(work.glob("human*.m4a")):
        voc = _separate_vocals(p, demucs_dir)
        human_segs.extend(_segment_solo_speech(voc, seg_dir / "human", p.stem))
    shutil.rmtree(demucs_dir, ignore_errors=True)

    print(f"[segments] animation={len(anim_segs)}, human={len(human_segs)}", flush=True)

    sv_model_id = "microsoft/wavlm-base-plus-sv"
    extractor = AutoFeatureExtractor.from_pretrained(sv_model_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_model_id).to(device).eval()

    anim_clusters = _cluster_actors(anim_segs, device, extractor, sv_model)
    human_clusters = _cluster_actors(human_segs, device, extractor, sv_model)
    print(f"[clusters] animation={len(anim_clusters)}, human={len(human_clusters)}", flush=True)

    anim_map = _assign_archetype_refs(anim_clusters, "animation", refs_root / "animation")
    human_map = _assign_archetype_refs(human_clusters, "human", refs_root / "human")
    (refs_root / "chosen_refs.json").write_text(
        json.dumps({"animation": anim_map, "human": human_map}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    shutil.rmtree(seg_dir, ignore_errors=True)


def _synthesize_bank(bank_kind: str, assigned: dict[str, dict], model, sr: int, out_dir: Path) -> None:
    import numpy as np
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    reel_parts = []
    manifest = []
    cur_sec = 0.0
    gap = np.zeros(int(sr * 0.45), dtype=np.float32)

    for arch in CAST_SPECS:
        ref_info = assigned[arch]
        ref_wav = str(ref_info["best_path"])
        _, anchor_text = CAST_SPECS[arch]

        best_wav = None
        best_f0 = None
        best_dist = float("inf")
        for attempt in range(3):
            wav = np.asarray(
                model.generate(
                    text=anchor_text,
                    reference_wav_path=ref_wav,
                    cfg_value=2.0 + 0.25 * attempt,
                    inference_timesteps=12,
                ),
                dtype=np.float32,
            ).squeeze()
            wav = _trim_silence(wav, sr)
            f0 = estimate_voice_f0(wav, sr)
            dist = _f0_band_distance(arch, f0)
            if dist < best_dist:
                best_dist = dist
                best_wav = wav
                best_f0 = f0
            if dist == 0.0:
                break

        assert best_wav is not None
        out_wav = out_dir / f"cast_{arch}__normal.wav"
        sf.write(out_wav, best_wav, sr)

        beep_hz = 660.0 if arch.startswith("male_") else 990.0
        bt = np.linspace(0.0, 0.15, int(sr * 0.15), endpoint=False, dtype=np.float32)
        beep = 0.12 * np.sin(2.0 * np.pi * beep_hz * bt) * np.linspace(1.0, 0.1, bt.size, dtype=np.float32)

        start_s = cur_sec
        seg = np.concatenate([beep, np.zeros(int(sr * 0.2), dtype=np.float32), best_wav, gap])
        cur_sec += len(seg) / sr
        reel_parts.append(seg)
        manifest.append(
            {
                "archetype": arch,
                "file": out_wav.name,
                "source_ref": Path(ref_wav).name,
                "ref_f0_hz": round(ref_info["median_f0"], 1),
                "f0_hz": round(best_f0, 1) if best_f0 else None,
                "band_dist": round(best_dist, 1),
                "start_s": round(start_s, 2),
                "end_s": round(cur_sec, 2),
            }
        )

    reel_wav = out_dir / f"{bank_kind}_audition.wav"
    reel_mp3 = out_dir / f"{bank_kind}_audition.mp3"
    sf.write(reel_wav, np.concatenate(reel_parts), sr)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(reel_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(reel_mp3)]
    )
    reel_wav.unlink(missing_ok=True)
    meta = {"kind": bank_kind, "sr": sr, "voices": manifest}
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[{bank_kind}] Built {len(manifest)} cloned voices + {reel_mp3.name}", flush=True)


def stage_synth(kind: str = "all") -> None:
    import torch
    from voxcpm import VoxCPM

    refs_root = Path("/content/autodub/chosen_refs")
    chosen = json.loads((refs_root / "chosen_refs.json").read_text(encoding="utf-8"))
    out_root = Path("/content/autodub/out_banks")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, device=device)
    sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)

    if kind in ("all", "animation"):
        _synthesize_bank("animation", chosen["animation"], model, sr, out_root / "animation")
    if kind in ("all", "human"):
        _synthesize_bank("human", chosen["human"], model, sr, out_root / "human")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract", "synth"], required=True)
    parser.add_argument("--kind", choices=["all", "animation", "human"], default="all")
    args = parser.parse_args()
    if args.stage == "extract":
        stage_extract()
    else:
        stage_synth(args.kind)


if __name__ == "__main__":
    main()
