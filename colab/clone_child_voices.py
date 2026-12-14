"""Colab T4 script to extract real Cambodian child speech from KhmerDub slices and clone studio anchors."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from diarizer import CAST_SPECS, estimate_voice_f0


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


def _separate_vocals(audio_path: Path, out_dir: Path) -> Path:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            "htdemucs",
            "-o",
            str(out_dir),
            str(audio_path),
        ]
    )
    return out_dir / "htdemucs" / audio_path.stem / "vocals.wav"


def _extract_top_segments(
    vocals_wav: Path,
    f0_min: float,
    f0_max: float,
    out_dir: Path,
    prefix: str,
    limit: int = 3,
) -> list[tuple[Path, float, float]]:
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(vocals_wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    hop = int(sr * 0.08)
    voiced_flags = []
    for start in range(0, len(wav) - hop, hop):
        rms = float(np.sqrt(np.mean(wav[start : start + hop] ** 2)))
        voiced_flags.append(rms >= 0.024)

    segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    gap_count = 0
    for idx, flag in enumerate(voiced_flags):
        if flag:
            if not in_seg:
                in_seg = True
                seg_start = idx * hop
            gap_count = 0
        elif in_seg:
            gap_count += 1
            if gap_count >= 3:  # ~240ms silence closes segment
                seg_end = (idx - gap_count + 1) * hop
                if seg_end > seg_start:
                    segments.append((seg_start, seg_end))
                in_seg = False
                gap_count = 0

    min_len = int(sr * 2.4)
    max_len = int(sr * 5.8)
    scored: list[tuple[float, float, np.ndarray]] = []
    mid_target = 0.5 * (f0_min + f0_max)
    for s, e in segments:
        if (e - s) < min_len:
            continue
        clip = wav[s : min(e, s + max_len)].copy()
        rms = float(np.sqrt(np.mean(clip**2)))
        peak = float(np.max(np.abs(clip)))
        if peak <= 1e-4 or rms < 0.03:
            continue
        f0 = estimate_voice_f0(clip, sr)
        if f0 is None or f0 < f0_min or f0 > f0_max:
            continue
        score = (rms * 100.0) - abs(f0 - mid_target) * 0.06
        scored.append((score, f0, clip))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[Path, float, float]] = []
    for k, (score, f0, clip) in enumerate(scored[:limit], start=1):
        clip = _trim_silence(clip, sr)
        out_p = out_dir / f"{prefix}_ref_{k}.wav"
        sf.write(out_p, clip, sr)
        chosen.append((out_p, f0, score))
        print(
            f"[clone-bank] Picked {out_p.name}: dur={len(clip)/sr:.2f}s, F0={f0:.1f}Hz, score={score:.2f}",
            flush=True,
        )
    return chosen


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    work = Path("/content/autodub/vb_clone")
    out_dir = Path("/content/autodub/vb_clone_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    demucs_dir = work / "demucs"

    luca_voc = _separate_vocals(work / "luca_boy_slice.m4a", demucs_dir)
    moana_voc = _separate_vocals(work / "moana2_girl_slice.m4a", demucs_dir)
    dm4_voc = _separate_vocals(work / "dm4_girl_slice.m4a", demucs_dir)

    boy_refs = _extract_top_segments(luca_voc, 185.0, 255.0, work, "luca_boy", limit=3)
    girl_refs = _extract_top_segments(moana_voc, 260.0, 355.0, work, "moana_girl", limit=2)
    girl_refs += _extract_top_segments(dm4_voc, 260.0, 355.0, work, "dm4_girl", limit=1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[clone-bank] Loading VoxCPM2 on {device}...", flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, device=device)
    sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)

    reel_parts = []
    manifest = []
    cur_sec = 0.0
    gap = np.zeros(int(sr * 0.45), dtype=np.float32)

    tasks = [("male_boy", boy_refs), ("female_child", girl_refs)]
    for arch, refs in tasks:
        _, anchor_text = CAST_SPECS[arch]
        for idx, (ref_p, ref_f0, _score) in enumerate(refs, start=1):
            wav = np.asarray(
                model.generate(
                    text=anchor_text,
                    reference_wav_path=str(ref_p),
                    cfg_value=2.0,
                    inference_timesteps=12,
                ),
                dtype=np.float32,
            ).squeeze()
            wav = _trim_silence(wav, sr)
            cloned_f0 = estimate_voice_f0(wav, sr)
            out_wav = out_dir / f"cast_{arch}__clone{idx}.wav"
            sf.write(out_wav, wav, sr)

            beep_hz = 660.0 if arch == "male_boy" else 990.0
            bt = np.linspace(0.0, 0.14, int(sr * 0.14), endpoint=False, dtype=np.float32)
            beep = 0.12 * np.sin(2.0 * np.pi * beep_hz * bt) * np.linspace(1.0, 0.1, bt.size, dtype=np.float32)

            start_s = cur_sec
            seg = np.concatenate([beep, np.zeros(int(sr * 0.2), dtype=np.float32), wav, gap])
            cur_sec += len(seg) / sr
            reel_parts.append(seg)
            manifest.append(
                {
                    "archetype": arch,
                    "candidate": idx,
                    "file": out_wav.name,
                    "source_ref": ref_p.name,
                    "ref_f0_hz": round(ref_f0, 1),
                    "cloned_f0_hz": round(cloned_f0, 1) if cloned_f0 else None,
                    "start_s": round(start_s, 2),
                    "end_s": round(cur_sec, 2),
                }
            )

    reel_wav = out_dir / "clone_audition.wav"
    sf.write(reel_wav, np.concatenate(reel_parts), sr)
    reel_mp3 = out_dir / "clone_audition.mp3"
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(reel_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(reel_mp3)]
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"sr": sr, "voices": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[clone-bank] Generated {len(manifest)} cloned voices -> {reel_mp3.name}", flush=True)


if __name__ == "__main__":
    main()
