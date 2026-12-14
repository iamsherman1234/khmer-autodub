"""Colab T4 script to synthesize and pitch-verify permanent Khmer cast voices + audition reel."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from diarizer import CAST_SPECS, _f0_band_distance, build_khmer_cast_bank, estimate_voice_f0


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


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="Comma-separated archetypes to synthesize")
    parser.add_argument("--candidates", type=int, default=1, help="Candidates per archetype")
    args = parser.parse_args()

    out_dir = Path("/content/autodub/voice_bank_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[voice-bank] Loading VoxCPM2 on {device}...", flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, device=device)
    sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)

    selected_archs = (
        [a.strip() for a in args.only.split(",") if a.strip() in CAST_SPECS]
        if args.only
        else list(CAST_SPECS.keys())
    )

    reel_parts = []
    manifest = []
    cur_sec = 0.0
    silence_gap = np.zeros(int(sr * 0.5), dtype=np.float32)

    if args.candidates <= 1:
        bank = build_khmer_cast_bank(
            model, sr, {(a, "normal") for a in selected_archs}, out_dir, _trim_silence
        )
        items = [(a, 1, Path(bank[(a, "normal")][0])) for a in selected_archs]
    else:
        items = []
        for arch in selected_archs:
            style_desc, base_text = CAST_SPECS[arch]
            for c_idx in range(1, args.candidates + 1):
                cand_dir = out_dir / f"cand_{arch}_{c_idx}"
                cand_dir.mkdir(parents=True, exist_ok=True)
                # Force fresh synthesis for candidate c_idx using varied cfg_value + seed
                torch.manual_seed(1000 + c_idx * 137 + abs(hash(arch)) % 97)
                sub_bank = build_khmer_cast_bank(
                    model, sr, {(arch, "normal")}, cand_dir, _trim_silence
                )
                src_p = Path(sub_bank[(arch, "normal")][0])
                dest_p = out_dir / f"cast_{arch}__cand{c_idx}.wav"
                dest_p.write_bytes(src_p.read_bytes())
                items.append((arch, c_idx, dest_p))

    for arch, c_idx, wav_p in items:
        wav, file_sr = sf.read(wav_p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        f0 = estimate_voice_f0(wav, file_sr)
        dist = _f0_band_distance(arch, f0)

        beep_hz = 660.0 if arch.startswith("male_") else 990.0
        bt = np.linspace(0.0, 0.16, int(file_sr * 0.16), endpoint=False, dtype=np.float32)
        beep = 0.12 * np.sin(2.0 * np.pi * beep_hz * bt) * np.linspace(1.0, 0.1, bt.size, dtype=np.float32)

        start_s = cur_sec
        seg = np.concatenate([beep, np.zeros(int(file_sr * 0.22), dtype=np.float32), wav, silence_gap])
        cur_sec += len(seg) / file_sr
        reel_parts.append(seg)
        manifest.append(
            {
                "archetype": arch,
                "candidate": c_idx,
                "file": wav_p.name,
                "f0_hz": round(f0, 1) if f0 else None,
                "band_dist": round(dist, 1),
                "start_s": round(start_s, 2),
                "end_s": round(cur_sec, 2),
            }
        )

    reel_wav = out_dir / "voice_bank_audition.wav"
    sf.write(reel_wav, np.concatenate(reel_parts), sr)
    reel_mp3 = out_dir / "voice_bank_audition.mp3"
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(reel_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(reel_mp3)]
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"sr": sr, "voices": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[voice-bank] Built {len(manifest)} samples + {reel_mp3.name}", flush=True)


if __name__ == "__main__":
    main()
