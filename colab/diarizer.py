"""Speaker diarization (WavLM x-vectors + pitch F0) and 14-voice Khmer cast bank."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

VOICE_BANK_DIR = Path(__file__).resolve().parent / "voice_bank"

CAST_SPECS: dict[str, tuple[str, str]] = {
    "male_commander": (
        "Adult man, booming low-pitched authoritative Cambodian military commander male voice, firm clear projection",
        "កងទ័ពទាំងអស់ត្រៀមខ្លួន! កុំដកថយជាដាច់ខាត យើងត្រូវតែការពារតំបន់នេះឱ្យបាន!",
    ),
    "male_gruff": (
        "Adult man, gravelly low baritone tough veteran Cambodian male voice, intense gritty movie tone",
        "កុំគិតថាឯងអាចរត់រួចពីទីនេះឱ្យសោះ បើហ៊ានបោះជំហានមួយទៀត នឹងដឹងខ្លួនហើយ។",
    ),
    "male_deep": (
        "Adult man, deep warm resonant baritone Cambodian father male voice, natural steady movie dubbing",
        "កូនស្តាប់ប៉ានិយាយណា ថ្ងៃនេះយើងត្រូវតែប្រុងប្រយ័ត្នឱ្យបានខ្ពស់បំផុត ហើយកុំចូលទៅជិតព្រៃនោះឱ្យសោះ។",
    ),
    "male_adult": (
        "Adult man, clear warm low baritone Cambodian adult male voice, steady chest resonance, natural conversational pace",
        "បងយល់ហើយ អូនកុំបារម្ភអី ពួកយើងនឹងដោះស្រាយរឿងនេះជាមួយគ្នាឱ្យបានល្អ។",
    ),
    "male_brisk": (
        "Adult man, crisp low-pitched Cambodian male field soldier or radio operator voice",
        "រាយការណ៍បន្ទាន់! ក្រុមទីពីរបានទៅដល់ចំណុចគោលដៅហើយ កំពុងរង់ចាំបញ្ជាបន្ទាប់។",
    ),
    "male_young": (
        "Youthful Cambodian teenage male voice, bright energetic conversational tone",
        "មែនហើយ! ខ្ញុំគិតថារឿងនេះពិតជាគួរឱ្យចាប់អារម្មណ៍ណាស់ តោះពួកយើងទៅមើលឥឡូវនេះ!",
    ),
    "male_elder": (
        "Elderly man, deep measured wise Cambodian grandfather or king male voice, calm gravitas",
        "ចៅអើយ កុំប្រញាប់ប្រញាល់ពេក រឿងធំត្រូវការការអត់ធ្មត់ និងប្រាជ្ញាជាធំ។",
    ),
    "male_boy": (
        "Light bright Cambodian teen boy voice, clean natural relaxed speech, clear pronunciation",
        "បងប្រុស! មើលទៅខាងនោះមើល តើមានអ្វីកើតឡើងនៅលើមេឃហ្នឹង?",
    ),
    "female_warrior": (
        "Adult woman, sharp confident commanding Cambodian female leader voice",
        "តាមខ្ញុំមក! កុំឈរស្ទាក់ស្ទើរនៅទីនេះទៀត ត្រូវប្រញាប់ចេញដំណើរឥឡូវនេះ!",
    ),
    "female_warm": (
        "Adult woman, bright warm melodious Cambodian actress female voice, clear gentle feminine tone",
        "កូនធ្វើលំហាត់រួចហើយឬនៅ? កុំភ្លេចរៀបចំបន្ទប់ និងស្រោចទឹកផ្កាផងណាកូន។",
    ),
    "female_soft": (
        "Adult woman, gentle tender emotional Cambodian female voice, sincere heartfelt tone",
        "ខ្ញុំសុំទោសផង ខ្ញុំមិននឹកស្មានថារឿងគ្រប់យ៉ាងនឹងក្លាយទៅជាបែបនេះសោះ។",
    ),
    "female_young": (
        "Bright expressive Cambodian teenage girl female voice, natural lively conversation",
        "ប៉ា! កុំបារម្ភពេកអី កូនធំហើយ កូនចេះមើលថែខ្លួនឯងបានតើ។",
    ),
    "female_mature": (
        "Adult woman, calm mature Cambodian grandmother or queen female voice, soft steady storytelling tone",
        "ចៅសម្លាញ់ ចូរចាំពាក្យយាយណា គ្រប់យ៉ាងនៅលើលោកនេះសុទ្ធតែមានហេតុផលរបស់វា។",
    ),
    "female_child": (
        "Soft gentle young Cambodian girl voice, calm sweet natural everyday speech",
        "ម៉ាក់ កូនចង់ទៅលេងនៅសួនច្បារជាមួយម៉ាក់ដែរ។",
    ),
}

DELIVERY_STYLES: dict[str, tuple[str, str]] = {
    "normal": ("", ""),
    "angry": (
        "angry tense fierce sharp confrontational argument delivery",
        "ឈប់ភ្លាម! ឯងហ៊ានធ្វើបែបនេះដាក់យើងយ៉ាងម៉េច? កុំគិតថាយើងព្រមអត់ឱនឱ្យសោះ!",
    ),
    "shout": (
        "loud shouting high-projection yelling across distance delivery",
        "ប្រយ័ត្ន! រត់ចេញពីទីនោះឱ្យលឿន! កុំនៅឈរស្ងៀមទៀត!",
    ),
    "whisper": (
        "hushed quiet breathy secretive whisper-like rumor delivery",
        "ស្តាប់ខ្ញុំណា... កុំនិយាយឮពេក ពួកយើងត្រូវតែលាក់រឿងនេះឱ្យជិតបំផុត។",
    ),
    "laugh": (
        "warm cheerful amused smiling chuckling lighthearted delivery",
        "ហាហា ពិតមែនហ្អែស? រឿងនេះពិតជាគួរឱ្យអស់សំណើចណាស់!",
    ),
    "sad": (
        "tearful sorrowful trembling gentle grieving emotional delivery",
        "ហេតុអ្វីបានជារឿងគ្រប់យ៉ាងប្រែទៅជាបែបនេះ? ខ្ញុំពិតជាសោកស្តាយណាស់។",
    ),
    "scared": (
        "fearful anxious breathless trembling panic delivery",
        "ទេ កុំចូលមកជិត! មានអ្វីម្យ៉ាងនៅខាងក្នុងនោះ!",
    ),
    "urgent": (
        "urgent intense shouting high-energy emergency delivery",
        "ប្រញាប់ឡើង! ប្រយ័ត្ន! ត្រូវតែចេញពីទីនេះឱ្យបានលឿនបំផុតឥឡូវនេះ!",
    ),
    "soft": (
        "soft quiet intimate gentle emotional soothing delivery",
        "កុំភ័យអីណា... អ្វីៗនឹងល្អប្រសើរឡើងវិញជាក់ជាមិនខាន។",
    ),
}

_MALE_POOL = (
    "male_deep",
    "male_commander",
    "male_gruff",
    "male_adult",
    "male_brisk",
    "male_young",
    "male_elder",
    "male_boy",
)
_FEMALE_POOL = (
    "female_warm",
    "female_young",
    "female_warrior",
    "female_soft",
    "female_mature",
    "female_child",
)

_VOICE_F0_BANDS: dict[str, tuple[float, float]] = {
    "male_deep": (68.0, 150.0),
    "male_commander": (68.0, 152.0),
    "male_gruff": (68.0, 152.0),
    "male_elder": (70.0, 155.0),
    "male_adult": (78.0, 158.0),
    "male_brisk": (80.0, 160.0),
    "male_young": (95.0, 195.0),
    "male_boy": (150.0, 235.0),
    "female_warrior": (210.0, 345.0),
    "female_warm": (210.0, 345.0),
    "female_soft": (210.0, 345.0),
    "female_mature": (205.0, 340.0),
    "female_young": (210.0, 345.0),
    "female_child": (220.0, 272.0),
}


def _read_wav_mono(wav_path: Path) -> tuple[list[float], int]:
    try:
        import soundfile as sf

        data, sr = sf.read(wav_path, dtype="float32")
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        return data.tolist(), int(sr)
    except ImportError:
        import array
        import wave

        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            pcm = array.array("h", wf.readframes(wf.getnframes()))
        floats = [x / 32768.0 for x in pcm]
        if ch > 1:
            floats = [sum(floats[i : i + ch]) / ch for i in range(0, len(floats), ch)]
        return floats, sr


def _write_wav_mono(wav_path: Path, samples: Any, sr: int) -> None:
    try:
        import numpy as np
        import soundfile as sf

        sf.write(wav_path, np.asarray(samples, dtype=np.float32), sr)
    except ImportError:
        import array
        import wave

        pcm = array.array(
            "h",
            (max(-32767, min(32767, int(round(float(x) * 32767.0)))) for x in samples),
        )
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


def estimate_voice_f0(audio: Any, sr: int) -> float | None:
    """Estimate median voiced fundamental frequency (Hz) via McLeod NSDF pitch detection."""
    import math
    import statistics

    try:
        import numpy as np

        arr_np = np.asarray(audio, dtype=np.float32)
        if arr_np.ndim > 1:
            arr_np = arr_np.mean(axis=1)
        if sr > 16000:
            step = max(1, sr // 12000)
            arr_np = arr_np[::step]
            sr = sr // step
        samples_len = int(arr_np.size)
        has_np = True
    except ImportError:
        arr_py = [float(x) for x in audio]
        if sr > 16000:
            step = max(1, sr // 12000)
            arr_py = arr_py[::step]
            sr = sr // step
        samples_len = len(arr_py)
        has_np = False

    if sr <= 0 or samples_len < int(sr * 0.12):
        return None

    frame_len = max(256, int(sr * 0.05))
    hop = max(128, int(sr * 0.015))
    min_lag = max(2, int(sr / 390.0))
    max_lag = min(frame_len - 3, int(sr / 60.0))
    if max_lag <= min_lag:
        return None

    def _pick_nsdf_lag(nsdf: list[float]) -> float | None:
        peaks: list[tuple[int, float]] = []
        in_pos = nsdf[0] > 0.0
        best_i = 0 if in_pos else -1
        best_v = nsdf[0] if in_pos else -1.0
        last_idx = len(nsdf) - 1
        for i in range(1, last_idx):
            v = nsdf[i]
            if v > 0.0:
                if not in_pos:
                    in_pos = True
                    best_i = i
                    best_v = v
                elif v > best_v:
                    best_i = i
                    best_v = v
            else:
                if in_pos and best_i >= 0:
                    if not (best_i == 0 and nsdf[0] > nsdf[1]):
                        peaks.append((best_i, best_v))
                in_pos = False
                best_i = -1
                best_v = -1.0
        if in_pos and best_i >= 0:
            if not (best_i == 0 and nsdf[0] > nsdf[1]) and (
                best_i < last_idx - 1 or nsdf[best_i] >= nsdf[last_idx]
            ):
                peaks.append((best_i, best_v))
        if not peaks:
            return None
        max_peak = max(v for _, v in peaks)
        if max_peak < 0.45:
            return None
        thresh = 0.88 * max_peak
        chosen_i = next(i for i, v in peaks if v >= thresh)
        if 0 < chosen_i < last_idx:
            s0, s1, s2 = nsdf[chosen_i - 1], nsdf[chosen_i], nsdf[chosen_i + 1]
            denom = s0 - 2.0 * s1 + s2
            shift = max(-0.5, min(0.5, (s0 - s2) / (2.0 * denom))) if abs(denom) > 1e-12 else 0.0
            return float(min_lag + chosen_i) + shift
        return float(min_lag + chosen_i)

    f0_vals: list[float] = []
    if has_np:
        import numpy as np

        for start in range(0, samples_len - frame_len + 1, hop):
            frame = arr_np[start : start + frame_len]
            if float(np.sqrt(np.mean(frame * frame))) < 0.012:
                continue
            centered = frame - float(np.mean(frame))
            sq = centered * centered
            total_e = float(np.sum(sq, dtype=np.float64))
            if total_e <= 1e-9:
                continue
            ac = np.correlate(centered, centered, mode="full")[frame_len - 1 : frame_len + max_lag + 2]
            m = 2.0 * total_e
            for k in range(1, min_lag):
                m -= float(sq[frame_len - k]) + float(sq[k - 1])
            nsdf: list[float] = [0.0] * (max_lag - min_lag + 2)
            for idx, lag in enumerate(range(min_lag, max_lag + 2)):
                m -= float(sq[frame_len - lag]) + float(sq[lag - 1])
                if m > 1e-12:
                    nsdf[idx] = 2.0 * float(ac[lag]) / m
            lag_f = _pick_nsdf_lag(nsdf)
            if lag_f is not None and lag_f > 0.0:
                f0_vals.append(float(sr) / lag_f)
    else:
        for start in range(0, samples_len - frame_len + 1, hop):
            frame = arr_py[start : start + frame_len]
            rms = math.sqrt(sum(x * x for x in frame) / frame_len)
            if rms < 0.012:
                continue
            mean_v = sum(frame) / frame_len
            c = [x - mean_v for x in frame]
            sq = [x * x for x in c]
            total_e = sum(sq)
            if total_e <= 1e-9:
                continue
            m = 2.0 * total_e
            for k in range(1, min_lag):
                m -= sq[frame_len - k] + sq[k - 1]
            nsdf = [0.0] * (max_lag - min_lag + 2)
            for idx, lag in enumerate(range(min_lag, max_lag + 2)):
                m -= sq[frame_len - lag] + sq[lag - 1]
                if m > 1e-12:
                    ac = sum(c[i] * c[i + lag] for i in range(frame_len - lag))
                    nsdf[idx] = 2.0 * ac / m
            lag_f = _pick_nsdf_lag(nsdf)
            if lag_f is not None and lag_f > 0.0:
                f0_vals.append(float(sr) / lag_f)

    if not f0_vals:
        return None
    return float(statistics.median(f0_vals))


def estimate_voice_zcr_hz(audio: Any, sr: int) -> float | None:
    """Estimate median voiced zero-crossing frequency (Hz) as vocal-tract brightness proxy."""
    import math
    import statistics

    if sr <= 0:
        return None
    try:
        import numpy as np

        arr_np = np.asarray(audio, dtype=np.float32)
        if arr_np.ndim > 1:
            arr_np = arr_np.mean(axis=1)
        if sr > 16000:
            step = max(1, sr // 12000)
            arr_np = arr_np[::step]
            sr = sr // step
        n_samples = int(arr_np.size)
        has_np = True
    except ImportError:
        arr_py = [float(x) for x in audio]
        if sr > 16000:
            step = max(1, sr // 12000)
            arr_py = arr_py[::step]
            sr = sr // step
        n_samples = len(arr_py)
        has_np = False

    if sr <= 0 or n_samples < int(sr * 0.12):
        return None
    frame_len = max(128, int(sr * 0.04))
    hop = max(64, int(sr * 0.015))
    zcrs: list[float] = []
    if has_np:
        import numpy as np

        for start in range(0, n_samples - frame_len + 1, hop):
            frame = arr_np[start : start + frame_len]
            if float(np.sqrt(np.mean(frame * frame))) < 0.012:
                continue
            centered = frame - float(np.mean(frame))
            crossings = int(np.sum((centered[:-1] >= 0.0) != (centered[1:] >= 0.0)))
            zcrs.append(crossings * float(sr) / (2.0 * float(frame_len)))
    else:
        for start in range(0, n_samples - frame_len + 1, hop):
            frame = arr_py[start : start + frame_len]
            if math.sqrt(sum(x * x for x in frame) / frame_len) < 0.012:
                continue
            mean_v = sum(frame) / frame_len
            c = [x - mean_v for x in frame]
            crossings = sum(1 for i in range(frame_len - 1) if (c[i] >= 0.0) != (c[i + 1] >= 0.0))
            zcrs.append(crossings * float(sr) / (2.0 * float(frame_len)))
    if not zcrs:
        return None
    return round(float(statistics.median(zcrs)), 1)


def decode_f16_embedding_b64(b64_str: str) -> list[float]:
    """Decode a base64 little-endian float16 embedding vector into Python floats."""
    clean = str(b64_str or "").strip()
    if not clean:
        return []
    raw = base64.b64decode(clean.encode("ascii"))
    if not raw or (len(raw) % 2) != 0:
        return []
    count = len(raw) // 2
    return [float(x) for x in struct.unpack(f"<{count}e", raw)]


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Compute bounded cosine similarity [-1.0, 1.0] between two vectors (numpy optional)."""
    if vec_a is None or vec_b is None:
        return 0.0
    try:
        n_a = len(vec_a)
        n_b = len(vec_b)
    except TypeError:
        return 0.0
    if n_a == 0 or n_a != n_b:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def load_candidate_embeddings(bank_dir: Path | None = None) -> dict[str, list[float]]:
    """Load precomputed float16 WavLM embeddings from candidates/embeddings.json."""
    bdir = bank_dir or VOICE_BANK_DIR
    epath = bdir / "candidates" / "embeddings.json"
    if not epath.is_file():
        return {}
    try:
        raw = json.loads(epath.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    merged_entries: dict[str, Any] = {}
    if isinstance(raw, dict):
        # Support legacy "vectors" key written by older harvest scripts, with "embeddings" canonical.
        for key in ("vectors", "embeddings"):
            entries = raw.get(key)
            if isinstance(entries, dict):
                merged_entries.update(entries)
    if not merged_entries:
        return {}
    out: dict[str, list[float]] = {}
    for fname, b64 in merged_entries.items():
        if not isinstance(fname, str) or not isinstance(b64, str):
            continue
        vec = decode_f16_embedding_b64(b64)
        if vec:
            out[Path(fname).name] = vec
    return out


def shape_reference_for_delivery(samples: Any, sr: int, delivery: str) -> Any:
    """Acoustically shape a reference clip for whisper, angry, shout, sad, laugh, or soft delivery."""
    deliv = (delivery or "normal").strip().lower()
    if deliv == "whisper":
        target_rms, peak_cap = 0.045, 0.45
    elif deliv in {"soft", "sad"}:
        target_rms, peak_cap = 0.062, 0.60
    elif deliv == "angry":
        target_rms, peak_cap = 0.135, 0.88
    elif deliv == "shout":
        target_rms, peak_cap = 0.155, 0.90
    elif deliv == "laugh":
        target_rms, peak_cap = 0.115, 0.85
    elif deliv in {"scared", "urgent"}:
        target_rms, peak_cap = 0.120, 0.85
    else:
        target_rms, peak_cap = 0.100, 0.85

    try:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size == 0:
            return arr
        out = arr.copy()
        if deliv == "whisper" and arr.size > 1:
            hp = np.empty_like(arr)
            hp[0] = arr[0]
            hp[1:] = arr[1:] - 0.82 * arr[:-1]
            out = 0.65 * hp + 0.35 * arr
        elif deliv in {"soft", "sad"} and arr.size > 2:
            sm = arr.copy()
            sm[1:-1] = 0.2 * arr[:-2] + 0.6 * arr[1:-1] + 0.2 * arr[2:]
            out = sm
        elif deliv == "angry" and arr.size > 1:
            diff = np.empty_like(arr)
            diff[0] = arr[0]
            diff[1:] = arr[1:] - arr[:-1]
            out = np.tanh(1.35 * (arr + 0.40 * diff))
        elif deliv == "shout" and arr.size > 1:
            diff = np.empty_like(arr)
            diff[0] = arr[0]
            diff[1:] = arr[1:] - arr[:-1]
            out = np.tanh(1.50 * (arr + 0.55 * diff))
        elif deliv == "laugh" and arr.size > 1:
            diff = np.empty_like(arr)
            diff[0] = arr[0]
            diff[1:] = arr[1:] - arr[:-1]
            out = arr + 0.28 * diff
        elif deliv in {"scared", "urgent"} and arr.size > 1:
            diff = np.empty_like(arr)
            diff[0] = arr[0]
            diff[1:] = arr[1:] - arr[:-1]
            out = arr + 0.25 * diff

        rms = float(np.sqrt(np.mean(out * out)))
        if rms > 1e-8:
            out = out * (target_rms / rms)
        return np.clip(out, -peak_cap, peak_cap).astype(np.float32)
    except ImportError:
        vals = [float(x) for x in samples]
        n = len(vals)
        if n == 0:
            return []
        out_py = list(vals)
        if deliv == "whisper" and n > 1:
            hp_py = [vals[0]] + [vals[i] - 0.82 * vals[i - 1] for i in range(1, n)]
            out_py = [0.65 * hp_py[i] + 0.35 * vals[i] for i in range(n)]
        elif deliv in {"soft", "sad"} and n > 2:
            out_py = [vals[0]] + [
                0.2 * vals[i - 1] + 0.6 * vals[i] + 0.2 * vals[i + 1] for i in range(1, n - 1)
            ] + [vals[-1]]
        elif deliv == "angry" and n > 1:
            out_py = [
                math.tanh(1.35 * (vals[0] + 0.40 * vals[0]))
            ] + [
                math.tanh(1.35 * (vals[i] + 0.40 * (vals[i] - vals[i - 1]))) for i in range(1, n)
            ]
        elif deliv == "shout" and n > 1:
            out_py = [
                math.tanh(1.50 * (vals[0] + 0.55 * vals[0]))
            ] + [
                math.tanh(1.50 * (vals[i] + 0.55 * (vals[i] - vals[i - 1]))) for i in range(1, n)
            ]
        elif deliv == "laugh" and n > 1:
            out_py = [vals[0] + 0.28 * vals[0]] + [
                vals[i] + 0.28 * (vals[i] - vals[i - 1]) for i in range(1, n)
            ]
        elif deliv in {"scared", "urgent"} and n > 1:
            out_py = [vals[0] + 0.25 * vals[0]] + [
                vals[i] + 0.25 * (vals[i] - vals[i - 1]) for i in range(1, n)
            ]
        rms_py = math.sqrt(sum(x * x for x in out_py) / n)
        if rms_py > 1e-8:
            scale = target_rms / rms_py
            out_py = [x * scale for x in out_py]
        return [max(-peak_cap, min(peak_cap, x)) for x in out_py]


def resolve_candidate_filename(cand_name: str, bank_dir: Path | None = None) -> str:
    """Resolve legacy renamed candidate filenames through candidates/aliases.json."""
    safe = Path(str(cand_name or "").strip()).name
    if not safe or not safe.endswith(".wav"):
        return safe
    bdir = bank_dir or VOICE_BANK_DIR
    cand_dir = bdir / "candidates"
    if (cand_dir / safe).is_file():
        return safe
    aliases_path = cand_dir / "aliases.json"
    if aliases_path.is_file():
        try:
            aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
        except ValueError:
            aliases = {}
        if isinstance(aliases, dict) and safe in aliases:
            return Path(str(aliases[safe])).name
    return safe


def _f0_band_distance(arch: str, f0: float | None) -> float:
    band = _VOICE_F0_BANDS.get(arch)
    if band is None or f0 is None:
        return 0.0 if f0 is not None else 999.0
    lo, hi = band
    if f0 < lo:
        return lo - f0
    if f0 > hi:
        return f0 - hi
    return 0.0


def is_cue_f0_out_of_gender(arch: str, f0: float | None) -> bool:
    """Return True when an adult voiced cue crosses gender F0 boundaries."""
    if f0 is None or arch.startswith("cand:") or arch in {"male_boy", "female_child"}:
        return False
    if arch.startswith("male_"):
        return f0 > 175.0
    if arch.startswith("female_"):
        return f0 < 145.0
    return False


def select_better_take(
    arch: str,
    wav_a: Any,
    f0_a: float | None,
    wav_b: Any,
    f0_b: float | None,
) -> tuple[Any, float | None]:
    """Keep whichever synthesized take sits closer to the archetype's F0 band."""
    if _f0_band_distance(arch, f0_b) < _f0_band_distance(arch, f0_a):
        return wav_b, f0_b
    return wav_a, f0_a


def _is_explicitly_selected_bank_voice(arch: str, out_wav: Path) -> bool:
    """Return True when Studio UI explicitly assigned a candidate for this archetype."""
    if out_wav.name != f"cast_{arch}__normal.wav":
        return False
    sel_path = VOICE_BANK_DIR / "active_selections.json"
    if not sel_path.is_file():
        return False
    try:
        raw = json.loads(sel_path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return isinstance(raw, dict) and bool(raw.get(arch))


def _generate_verified_voice(
    model: Any,
    sr: int,
    arch: str,
    deliv: str,
    style_desc: str,
    prompt_text: str,
    out_wav: Path,
    trim_fn: Any,
    reference_wav_path: Path | None = None,
    max_attempts: int = 6,
) -> Path:
    """Use verified studio voice_bank or synthesize + validate prompt wav gender F0."""
    if out_wav.exists() and out_wav.stat().st_size > 0:
        existing, existing_sr = _read_wav_mono(out_wav)
        cached_f0 = estimate_voice_f0(existing, existing_sr)
        if _f0_band_distance(arch, cached_f0) == 0.0 or _is_explicitly_selected_bank_voice(arch, out_wav):
            return out_wav
        print(
            f"[cast] Cached '{arch}' ({deliv}) pitch {cached_f0} Hz out of range {_VOICE_F0_BANDS.get(arch)}; regenerating...",
            flush=True,
        )

    master_wav = VOICE_BANK_DIR / out_wav.name
    if master_wav.exists() and master_wav.stat().st_size > 0:
        m_samples, m_sr = _read_wav_mono(master_wav)
        m_f0 = estimate_voice_f0(m_samples, m_sr)
        if _f0_band_distance(arch, m_f0) == 0.0 or _is_explicitly_selected_bank_voice(arch, out_wav):
            shutil.copy2(master_wav, out_wav)
            print(
                f"[cast] Using studio voice_bank '{arch}' ({deliv}, F0={m_f0:.0f} Hz)",
                flush=True,
            )
            return out_wav

    is_adult_male = arch.startswith("male_") and arch != "male_boy"
    retry_hint = (
        "deep baritone adult man chest voice"
        if is_adult_male
        else ("young boy child voice" if arch == "male_boy" else "clear feminine female woman voice")
    )

    best_wav: Any = None
    best_f0: float | None = None
    best_dist = float("inf")
    base_cfg = 2.2 if reference_wav_path is not None else 2.0

    for attempt in range(1, max_attempts + 1):
        desc = style_desc if attempt == 1 else f"{style_desc}, {retry_hint}"
        gen_kwargs: dict[str, Any] = {
            "text": f"({desc}) {prompt_text}",
            "cfg_value": base_cfg + (0.2 if attempt > 2 else 0.0),
            "inference_timesteps": 10,
        }
        if reference_wav_path is not None:
            gen_kwargs["reference_wav_path"] = str(reference_wav_path)

        raw = model.generate(**gen_kwargs)
        try:
            import numpy as np

            wav: Any = np.asarray(raw, dtype=np.float32).squeeze()
        except ImportError:
            wav = [float(x) for x in raw]
        wav = trim_fn(wav, sr)
        f0 = estimate_voice_f0(wav, sr)
        dist = _f0_band_distance(arch, f0)
        f0_label = f"{f0:.0f} Hz" if f0 is not None else "unvoiced"
        print(
            f"[cast] '{arch}' ({deliv}) attempt {attempt}/{max_attempts}: F0={f0_label} (target {_VOICE_F0_BANDS.get(arch)})",
            flush=True,
        )

        if dist < best_dist:
            best_dist = dist
            best_wav = wav
            best_f0 = f0
        if dist == 0.0:
            break

    assert best_wav is not None
    _write_wav_mono(out_wav, best_wav, sr)
    if best_dist > 0.0:
        print(
            f"[cast] Selected closest '{arch}' ({deliv}) voice after {max_attempts} tries (F0={best_f0})",
            flush=True,
        )
    return out_wav


def _estimate_pitch_hz(clip_16k, sr: int = 16000) -> float | None:
    import librosa
    import numpy as np

    if len(clip_16k) < int(sr * 0.25):
        return None
    f0 = librosa.yin(clip_16k, fmin=65.0, fmax=380.0, sr=sr)
    voiced = f0[(f0 > 72.0) & (f0 < 360.0)]
    if voiced.size < 4:
        return None
    return float(np.percentile(voiced, 25))


def diarize_and_classify_cues_detailed(
    vocals_wav: Path,
    cues: list,
    device: str = "cuda",
    distance_threshold: float = 0.36,
) -> dict[str, Any]:
    """Cluster cues by WavLM speaker embedding and return speakers, archetypes, and F0 hints."""
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    if not cues:
        return {
            "cues": [],
            "speakers": [],
            "speaker_to_archetype": {},
            "speaker_f0": {},
            "cue_f0": [],
        }

    sv_model_id = "microsoft/wavlm-base-plus-sv"
    print(f"[diarize] Loading {sv_model_id} on {device}...", flush=True)
    extractor = AutoFeatureExtractor.from_pretrained(sv_model_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_model_id).to(device).eval()

    embeddings: list[np.ndarray | None] = []
    pitches: list[float | None] = []

    with sf.SoundFile(vocals_wav) as fh:
        src_sr = fh.samplerate
        total_frames = len(fh)
        for cue in cues:
            pad_ms = 140 if cue.duration_ms < 850 else 0
            s_ms = max(0, cue.start_ms - pad_ms)
            e_ms = cue.end_ms + pad_ms
            start_idx = max(0, int(src_sr * (s_ms / 1000.0)))
            end_idx = min(total_frames, int(src_sr * (e_ms / 1000.0)))
            frames = end_idx - start_idx
            if frames < int(src_sr * 0.25):
                embeddings.append(None)
                pitches.append(None)
                continue

            fh.seek(start_idx)
            clip = fh.read(frames, dtype="float32")
            if clip.ndim > 1:
                clip = clip.mean(axis=1)
            rms = float(np.sqrt(np.mean(clip**2)))
            if rms < 0.008:
                embeddings.append(None)
                pitches.append(None)
                continue

            clip_16k = librosa.resample(clip, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else clip
            pitches.append(_estimate_pitch_hz(clip_16k, 16000))
            inputs = extractor(clip_16k, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                emb = sv_model(**inputs).embeddings[0].detach().cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(emb))
            embeddings.append(emb / max(norm, 1e-8))

    valid_idx = [i for i, e in enumerate(embeddings) if e is not None]
    if not valid_idx:
        return {
            "cues": [asdict(c) for c in cues],
            "speakers": ["SPK_0"] * len(cues),
            "speaker_to_archetype": {"SPK_0": "female_warm"},
            "speaker_f0": {},
            "cue_f0": [round(float(p), 1) if p is not None else None for p in pitches],
        }

    if len(valid_idx) == 1:
        labels_valid = [0]
    else:
        mat = np.stack([embeddings[i] for i in valid_idx], axis=0)
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels_valid = clustering.fit_predict(mat).tolist()

    cluster_indices: dict[int, list[int]] = {}
    for pos, lbl in zip(valid_idx, labels_valid):
        cluster_indices.setdefault(lbl, []).append(pos)

    min_cluster_size = max(2, min(10, int(0.02 * len(valid_idx))))
    major_lbls = [lbl for lbl, idxs in cluster_indices.items() if len(idxs) >= min_cluster_size]
    if not major_lbls:
        major_lbls = [max(cluster_indices, key=lambda k: len(cluster_indices[k]))]

    centroids = {
        lbl: np.mean([embeddings[i] for i in cluster_indices[lbl]], axis=0)
        for lbl in major_lbls
    }
    for lbl, cnt_vec in centroids.items():
        centroids[lbl] = cnt_vec / max(float(np.linalg.norm(cnt_vec)), 1e-8)

    cue_speakers: list[str | None] = [None] * len(cues)
    for pos, lbl in zip(valid_idx, labels_valid):
        if lbl in centroids:
            cue_speakers[pos] = f"SPK_{lbl}"
        else:
            emb = embeddings[pos]
            best_lbl = max(major_lbls, key=lambda m: float(np.dot(emb, centroids[m])))
            cue_speakers[pos] = f"SPK_{best_lbl}"

    last_spk = cue_speakers[valid_idx[0]]
    for i in range(len(cue_speakers)):
        if cue_speakers[i] is None:
            cue_speakers[i] = last_spk
        else:
            last_spk = cue_speakers[i]

    final_speakers = [s or "SPK_0" for s in cue_speakers]

    cluster_pitches: dict[str, list[float]] = {}
    cluster_counts: dict[str, int] = {}
    for spk, p in zip(final_speakers, pitches):
        cluster_counts[spk] = cluster_counts.get(spk, 0) + 1
        if p is not None:
            cluster_pitches.setdefault(spk, []).append(p)

    sorted_clusters = sorted(cluster_counts.items(), key=lambda kv: -kv[1])
    spk_f0 = {
        spk: (float(np.median(cluster_pitches[spk])) if cluster_pitches.get(spk) else 185.0)
        for spk, _ in sorted_clusters
    }

    male_clusters = sorted(
        [s for s, f0 in spk_f0.items() if f0 < 172.0],
        key=lambda s: spk_f0[s],
    )
    female_clusters = sorted(
        [s for s, f0 in spk_f0.items() if f0 >= 172.0],
        key=lambda s: -cluster_counts[s],
    )

    speaker_to_archetype: dict[str, str] = {}
    for rank, spk in enumerate(male_clusters):
        speaker_to_archetype[spk] = _MALE_POOL[min(rank, len(_MALE_POOL) - 1)]

    if len(female_clusters) == 1:
        s0 = female_clusters[0]
        speaker_to_archetype[s0] = "female_young" if spk_f0[s0] >= 225.0 else "female_warm"
    elif len(female_clusters) >= 2:
        by_pitch_desc = sorted(female_clusters, key=lambda s: -spk_f0[s])
        speaker_to_archetype[by_pitch_desc[0]] = "female_young"
        for rank, spk in enumerate(by_pitch_desc[1:]):
            speaker_to_archetype[spk] = _FEMALE_POOL[min(rank, len(_FEMALE_POOL) - 1)]

    summary = ", ".join(
        f"{spk}({speaker_to_archetype[spk]}, F0={spk_f0[spk]:.0f}Hz, n={cluster_counts[spk]})"
        for spk, _ in sorted_clusters
    )
    print(f"[diarize] Found {len(sorted_clusters)} speaker(s): {summary}", flush=True)
    return {
        "cues": [asdict(c) for c in cues],
        "speakers": final_speakers,
        "speaker_to_archetype": speaker_to_archetype,
        "speaker_f0": {spk: round(float(f0), 1) for spk, f0 in spk_f0.items()},
        "cue_f0": [round(float(p), 1) if p is not None else None for p in pitches],
    }


def diarize_and_classify_cues(
    vocals_wav: Path,
    cues: list,
    device: str = "cuda",
    distance_threshold: float = 0.36,
) -> tuple[list[str], dict[str, str]]:
    """Cluster cues by WavLM speaker embedding and assign each cluster a Khmer archetype."""
    res = diarize_and_classify_cues_detailed(
        vocals_wav=vocals_wav,
        cues=cues,
        device=device,
        distance_threshold=distance_threshold,
    )
    return res["speakers"], res["speaker_to_archetype"]


_REAL_EMOTION_FALLBACKS: dict[str, tuple[str, ...]] = {
    "angry": ("angry", "urgent"),
    "shout": ("angry", "urgent"),
    "urgent": ("urgent", "angry"),
    "scared": ("urgent", "angry", "soft"),
    "soft": ("soft", "sad"),
    "whisper": ("soft", "sad"),
    "sad": ("sad", "soft"),
    "laugh": ("urgent",),
}


def resolve_real_candidate_emotion_wav(cand_filename: str, deliv: str, bank_dir: Path | None = None) -> Path | None:
    """Return a real 48 kHz KHDiamond human-acted emotion WAV for candidate + delivery if present."""
    clean_deliv = str(deliv or "").strip().lower()
    if not clean_deliv or clean_deliv == "normal":
        return None
    bdir = bank_dir or VOICE_BANK_DIR
    safe_name = resolve_candidate_filename(Path(str(cand_filename or "").strip()).name, bdir)
    if not safe_name:
        return None
    stem = Path(safe_name).stem
    emo_dir = bdir / "candidates" / "emotions"
    if not emo_dir.is_dir():
        return None
    for emo in _REAL_EMOTION_FALLBACKS.get(clean_deliv, (clean_deliv,)):
        cand_p = emo_dir / f"{stem}__{emo}.wav"
        if cand_p.is_file() and cand_p.stat().st_size > 1000:
            return cand_p
    return None


def _lookup_manifest_spoken_text(filename: str, bank_dir: Path | None = None) -> str:
    """Look up recorded spoken transcript for a candidate or studio anchor WAV."""
    safe = Path(str(filename or "").strip()).name
    if not safe:
        return ""
    bdir = bank_dir or VOICE_BANK_DIR
    for mpath in (bdir / "candidates" / "manifest.json", bdir / "manifest.json"):
        if not mpath.is_file():
            continue
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for item in data.get("voices") or []:
            if item.get("local_file") == safe or item.get("file") == safe:
                txt = str(item.get("spoken_text") or "").strip()
                if txt:
                    return txt
    return ""


def build_khmer_cast_bank(
    model: Any,
    sr: int,
    cast_requests: set[str] | set[tuple[str, str]],
    cast_dir: Path,
    trim_fn: Any,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Synthesize clean native Khmer prompt_wav + prompt_text per (archetype, delivery)."""
    cast_dir.mkdir(parents=True, exist_ok=True)
    bank: dict[tuple[str, str], tuple[str, str]] = {}

    normalized_pairs: set[tuple[str, str]] = set()
    for item in cast_requests:
        if isinstance(item, tuple):
            arch, deliv = item
        else:
            arch, deliv = item, "normal"
        if arch not in CAST_SPECS and not arch.startswith("cand:"):
            arch = "female_warm"
        if deliv not in DELIVERY_STYLES:
            deliv = "normal"
        normalized_pairs.add((arch, deliv))

    # Ensure base normal prototype exists first so urgent/soft variants preserve verified voice gender/timbre
    needed_normals = {arch for arch, _ in normalized_pairs}
    cand_normals: dict[str, tuple[str, str]] = {}
    arch_normals: dict[str, tuple[str, str]] = {}
    for arch in sorted(needed_normals):
        if arch.startswith("cand:"):
            cand_name = resolve_candidate_filename(Path(arch[5:]).name, VOICE_BANK_DIR)
            cand_src = VOICE_BANK_DIR / "candidates" / cand_name
            base_arch = cand_name[:-4].partition("__")[0]
            if base_arch not in CAST_SPECS:
                base_arch = "female_warm"
            _, base_text = CAST_SPECS[base_arch]
            base_text = _lookup_manifest_spoken_text(cand_name, VOICE_BANK_DIR) or base_text
            norm_wav = cast_dir / f"cast_cand_{cand_src.stem}__normal.wav"
            if cand_src.is_file():
                shutil.copy2(cand_src, norm_wav)
                print(f"[cast] Using direct candidate '{cand_name}' for '{arch}'", flush=True)
            else:
                style_desc, base_text = CAST_SPECS[base_arch]
                norm_wav = _generate_verified_voice(
                    model=model,
                    sr=sr,
                    arch=base_arch,
                    deliv="normal",
                    style_desc=style_desc,
                    prompt_text=base_text,
                    out_wav=norm_wav,
                    trim_fn=trim_fn,
                )
            cand_normals[arch] = (str(norm_wav), base_text)
            if (arch, "normal") in normalized_pairs:
                bank[(arch, "normal")] = cand_normals[arch]
            continue

        style_desc, base_text = CAST_SPECS[arch]
        norm_wav = _generate_verified_voice(
            model=model,
            sr=sr,
            arch=arch,
            deliv="normal",
            style_desc=style_desc,
            prompt_text=base_text,
            out_wav=cast_dir / f"cast_{arch}__normal.wav",
            trim_fn=trim_fn,
        )
        true_text = _lookup_manifest_spoken_text(f"cast_{arch}__normal.wav", VOICE_BANK_DIR) or base_text
        arch_normals[arch] = (str(norm_wav), true_text)
        if (arch, "normal") in normalized_pairs:
            bank[(arch, "normal")] = arch_normals[arch]

    for arch, deliv in sorted(normalized_pairs):
        if deliv == "normal":
            continue
        has_master = (VOICE_BANK_DIR / f"cast_{arch}__normal.wav").is_file()
        if arch.startswith("cand:") or (has_master and arch in arch_normals):
            base_wav_str, base_txt = (
                cand_normals[arch] if arch.startswith("cand:") else arch_normals[arch]
            )
            base_p = Path(base_wav_str)
            clean_stem = base_p.stem[:-8] if base_p.stem.endswith("__normal") else base_p.stem
            var_wav = cast_dir / f"{clean_stem}__{deliv}.wav"
            real_emo_wav: Path | None = None
            if arch.startswith("cand:"):
                real_emo_wav = resolve_real_candidate_emotion_wav(arch[5:], deliv, VOICE_BANK_DIR)
            else:
                sel_path = VOICE_BANK_DIR / "active_selections.json"
                if sel_path.is_file():
                    try:
                        sel_map = json.loads(sel_path.read_text(encoding="utf-8"))
                        mapped_cand = str(sel_map.get(arch) or "").strip() if isinstance(sel_map, dict) else ""
                        if mapped_cand:
                            real_emo_wav = resolve_real_candidate_emotion_wav(mapped_cand, deliv, VOICE_BANK_DIR)
                    except ValueError:
                        pass
            if real_emo_wav is not None:
                if not (var_wav.is_file() and var_wav.stat().st_size > 0):
                    shutil.copy2(real_emo_wav, var_wav)
                print(
                    f"[cast] Using real KHDiamond emotion ref '{real_emo_wav.name}' for ({arch}, {deliv})",
                    flush=True,
                )
            elif not (var_wav.is_file() and var_wav.stat().st_size > 0):
                base_samples, base_sr = _read_wav_mono(base_p)
                shaped = shape_reference_for_delivery(base_samples, base_sr, deliv)
                _write_wav_mono(var_wav, shaped, base_sr)
            bank[(arch, deliv)] = (str(var_wav), base_txt)
            continue

        style_desc, _ = CAST_SPECS[arch]
        deliv_desc, deliv_text = DELIVERY_STYLES[deliv]
        norm_wav = cast_dir / f"cast_{arch}__normal.wav"
        var_wav = _generate_verified_voice(
            model=model,
            sr=sr,
            arch=arch,
            deliv=deliv,
            style_desc=f"{style_desc}, {deliv_desc}",
            prompt_text=deliv_text,
            out_wav=cast_dir / f"cast_{arch}__{deliv}.wav",
            trim_fn=trim_fn,
            reference_wav_path=norm_wav,
        )
        bank[(arch, deliv)] = (str(var_wav), deliv_text)

    return bank


def _ensure_diarize_deps(need_demucs: bool) -> None:
    pkgs: list[str] = []
    for mod, pkg in (
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
        ("sklearn", "scikit-learn"),
        ("transformers", "transformers"),
    ):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if need_demucs:
        try:
            __import__("demucs")
        except ImportError:
            pkgs.append("demucs")
    if pkgs:
        print(f"[diarize-setup] Installing: {', '.join(pkgs)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def main() -> None:
    """Standalone CLI entrypoint so diarization memory is fully freed before VoxCPM2 loads."""
    work_dir = Path(__file__).resolve().parent
    src_dir = work_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    from srt_utils import SubtitleCue

    parser = argparse.ArgumentParser(description="Run speaker diarization in isolated process")
    parser.add_argument("--vocals", default="")
    parser.add_argument("--audio", default="", help="Optional source audio file (.m4a/.flac/.wav)")
    parser.add_argument("--separate", action="store_true", help="Run Demucs vocal separation on --audio")
    parser.add_argument("--work-dir", default="/content/autodub/diarize_work")
    parser.add_argument("--cues-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not args.vocals and not args.audio:
        parser.error("Provide either --vocals or --audio")

    _ensure_diarize_deps(need_demucs=bool(args.audio and not args.vocals and args.separate))

    vocals_path = Path(args.vocals) if args.vocals else None
    if vocals_path is None:
        from media_utils import run_cmd

        wdir = Path(args.work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        src_audio = Path(args.audio)
        if args.separate:
            try:
                from dub_worker import separate_stems

                orig_wav = wdir / "input_48k.wav"
                run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(src_audio),
                        "-vn",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        str(orig_wav),
                    ]
                )
                _no_voc, vocals_path = separate_stems(orig_wav, wdir / "demucs")
            except Exception as exc:
                print(
                    f"[diarize] Warning: Demucs separation failed ({exc}); falling back to bandpass mono WAV.",
                    flush=True,
                )
                vocals_path = None
        if vocals_path is None:
            fb_wav = wdir / "vocals_bandpass_16k.wav"
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src_audio),
                    "-vn",
                    "-af",
                    "highpass=f=80,lowpass=f=7600",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(fb_wav),
                ]
            )
            vocals_path = fb_wav

    raw_cues = json.loads(Path(args.cues_json).read_text(encoding="utf-8"))
    cues = [SubtitleCue(**item) for item in raw_cues]
    result = diarize_and_classify_cues_detailed(
        vocals_path, cues, device=args.device
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
