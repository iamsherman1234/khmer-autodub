#!/usr/bin/env python3
"""Curated 16 kHz VoxCPM2-khmer LoRA dataset builder.

Ingests:
  1. KHDiamond human-dubbed Demucs-separated cues (`khdiamond_cues.json` + `clips_cache/`),
  2. Verified `sengtha/iany-khmer-voice` studio-clean multi-speaker Khmer recordings,
  3. Existing `colab/voice_bank/candidates/` references with verified `spoken_text`.

Outputs OpenBMB `VoxCPM` `train_voxcpm_finetune.py`-compatible JSONL manifests (`train.jsonl`,
`val.jsonl`), `dataset_stats.json`, normalized mono 16 kHz 16-bit PCM WAV clips, and a portable
`voxcpm_khmer_dub_dataset.tar.gz` archive.

Important VoxCPM2 contracts enforced here:
  - `sample_rate` is strictly `16000` Hz (AudioVAE encoder rate; decoder outputs `48000` Hz).
  - Missing `ref_audio` MUST be JSON `null`, never `""`.
  - Train/val splits are grouped by speaker/scene so neither `audio` nor `ref_audio` leaks.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from khmer_text import normalize_khmer_for_tts  # noqa: E402

SAMPLE_RATE = 16000
TARGET_RMS_DBFS = -20.0
PEAK_LIMIT = 0.89
MIN_DUR_SEC = 1.0
MAX_DUR_SEC = 12.0
MIN_REF_DUR_SEC = 1.5
MAX_REF_DUR_SEC = 8.0

_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")
_KHMER_VISUAL_RE = re.compile(r"[\u1780-\u17B3\u17D4-\u17DC]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9\u17E0-\u17E9\u0966-\u096F]")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0E00-\u0E7F\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0900-\u097F]"
)
_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|♪|♫|\*[^*]*\*")
_WHITESPACE_RE = re.compile(r"\s+")
_MUSIC_MARKERS = ("♪", "♫", "[music]", "(music)", "(ភ្លេង)", "[ភ្លេង]")
_KHMER_SPOKEN_STOP = re.compile(r"[\s\u200b\u200c\u200d\ufeff។៕៙៚!?.,;:'\"«»“”‘’\-–—]+")


@dataclass
class CandidateClip:
    clip_id: str
    source: str
    speaker_group: str
    src_path: Path
    raw_text: str
    text: str
    snr_db: float
    speech_ratio: float
    f0_hz: float = 0.0
    is_studio: bool = False
    allow_val: bool = True


@dataclass
class PreparedClip:
    clip_id: str
    source: str
    speaker_group: str
    rel_audio: str
    abs_audio: Path
    text: str
    duration: float
    snr_db: float
    f0_hz: float
    rms_db: float
    is_studio: bool


def clean_and_validate_khmer_text(raw_text: str) -> tuple[str | None, str]:
    """Normalize text for VoxCPM2 Khmer TTS and reject dirty/mixed-script lines."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None, "empty"
    low = txt.lower()
    if any(m in low for m in _MUSIC_MARKERS):
        return None, "music_marker"
    if "/" in txt:
        return None, "slash_alt"
    txt = _BRACKET_RE.sub(" ", txt)
    txt = normalize_khmer_for_tts(txt)
    txt = _WHITESPACE_RE.sub(" ", txt).strip(" -–—")
    if not txt:
        return None, "empty_after_norm"
    if _LATIN_RE.search(txt):
        return None, "contains_latin"
    if _FOREIGN_SCRIPT_RE.search(txt):
        return None, "foreign_script"
    if _DIGIT_RE.search(txt):
        return None, "raw_digits"
    non_space = _WHITESPACE_RE.sub("", txt)
    non_punct = _KHMER_STOP_STRIP(txt)
    if not non_punct:
        return None, "punct_only"
    kh_chars = len(_KHMER_CHAR_RE.findall(non_space))
    if len(non_space) == 0 or (kh_chars / len(non_space)) < 0.85:
        return None, "low_khmer_ratio"
    if len(_KHMER_VISUAL_RE.findall(txt)) < 2:
        return None, "too_short_text"
    return txt, "ok"


def _KHMER_STOP_STRIP(text: str) -> str:
    return _KHMER_SPOKEN_STOP.sub("", text)


def khmer_visual_chars(text: str) -> int:
    return len(_KHMER_VISUAL_RE.findall(text))


def decode_to_16k_pcm_samples(src_path: Path) -> list[int]:
    """Decode any audio file via ffmpeg into mono 16 kHz signed 16-bit PCM samples."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"ffmpeg decode failed for {src_path}: {res.stderr.decode(errors='replace')[:200]}")
    arr = array.array("h")
    usable = len(res.stdout) - (len(res.stdout) % 2)
    arr.frombytes(res.stdout[:usable])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()


def trim_silence_samples(
    samples: list[int],
    sr: int = SAMPLE_RATE,
    frame_ms: int = 20,
    pad_ms: int = 90,
    floor_db: float = -42.0,
) -> list[int]:
    """Trim leading/trailing silence while retaining up to pad_ms context."""
    if not samples:
        return []
    frame = max(1, int(sr * frame_ms / 1000))
    peak = max(abs(x) for x in samples)
    if peak < 16:
        return []
    # Relative threshold capped above noise floor.
    abs_thresh = max(peak * (10.0 ** (-32.0 / 20.0)), 32767.0 * (10.0 ** (floor_db / 20.0)))
    n_frames = (len(samples) + frame - 1) // frame
    first_active = None
    last_active = None
    for idx in range(n_frames):
        seg = samples[idx * frame : (idx + 1) * frame]
        if not seg:
            continue
        rms = math.sqrt(sum(float(x) * float(x) for x in seg) / len(seg))
        if rms >= abs_thresh:
            if first_active is None:
                first_active = idx
            last_active = idx
    if first_active is None or last_active is None:
        return []
    pad = int(sr * pad_ms / 1000)
    start = max(0, first_active * frame - pad)
    end = min(len(samples), (last_active + 1) * frame + pad)
    return samples[start:end]


def normalize_rms_samples(
    samples: list[int],
    target_dbfs: float = TARGET_RMS_DBFS,
    peak_limit: float = PEAK_LIMIT,
) -> tuple[list[int], float]:
    """Normalize PCM samples to target_dbfs RMS with soft peak clamping."""
    if not samples:
        return [], -120.0
    norm = [x / 32768.0 for x in samples]
    rms = math.sqrt(sum(v * v for v in norm) / len(norm))
    if rms < 1e-6:
        return [], -120.0
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    peak = max(abs(v) for v in norm)
    if peak * gain > peak_limit:
        gain = peak_limit / max(peak, 1e-9)
    out: list[int] = []
    sq = 0.0
    for v in norm:
        sv = max(-peak_limit, min(peak_limit, v * gain))
        sq += sv * sv
        out.append(int(round(sv * 32767.0)))
    final_rms = math.sqrt(sq / len(out))
    rms_db = 20.0 * math.log10(max(final_rms, 1e-9))
    return out, round(rms_db, 2)


def write_wav_16k_mono(path: Path, samples: list[int]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = array.array("h", samples)
    if sys.byteorder != "little":
        arr.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(arr.tobytes())
    return round(len(samples) / float(SAMPLE_RATE), 4)


def estimate_clip_f0_hz(samples: list[int], sr: int = SAMPLE_RATE) -> float:
    """Fast autocorrelation pitch estimate on the loudest voiced window (stdlib only)."""
    if len(samples) < int(sr * 0.25):
        return 0.0
    win = int(sr * 0.06)
    hop = int(sr * 0.03)
    lag_min = max(1, int(sr / 420.0))
    lag_max = min(win // 2, int(sr / 65.0))
    estimates: list[float] = []
    step_limit = 45
    stride = max(1, ((len(samples) - win) // max(1, hop)) // step_limit)
    for pos in range(0, len(samples) - win, hop * stride):
        frame = [samples[pos + i] / 32768.0 for i in range(win)]
        energy = sum(v * v for v in frame) / win
        if energy < 0.0008:
            continue
        r0 = sum(v * v for v in frame)
        if r0 <= 1e-9:
            continue
        best_lag = 0
        best_corr = 0.0
        for lag in range(lag_min, lag_max):
            corr = 0.0
            for i in range(0, win - lag, 2):
                corr += frame[i] * frame[i + lag]
            norm_corr = corr / max(r0 * 0.5, 1e-9)
            if norm_corr > best_corr:
                best_corr = norm_corr
                best_lag = lag
        if best_lag > 0 and best_corr >= 0.42:
            estimates.append(sr / float(best_lag))
    if not estimates:
        return 0.0
    estimates.sort()
    return round(estimates[len(estimates) // 2], 1)


def estimate_clip_snr_db(samples: list[int], sr: int = SAMPLE_RATE) -> float:
    """Rough SNR estimate from 90th-percentile vs 15th-percentile 25ms frame RMS."""
    frame = max(1, int(sr * 0.025))
    rms_vals: list[float] = []
    for pos in range(0, len(samples) - frame, frame):
        seg = samples[pos : pos + frame]
        r = math.sqrt(sum((x / 32768.0) ** 2 for x in seg) / frame)
        rms_vals.append(r)
    if len(rms_vals) < 6:
        return 20.0
    rms_vals.sort()
    noise = max(rms_vals[max(0, int(len(rms_vals) * 0.15))], 1e-5)
    sig = max(rms_vals[min(len(rms_vals) - 1, int(len(rms_vals) * 0.90))], noise)
    return round(20.0 * math.log10(sig / noise), 2)


def compute_basic_mfcc_signature(samples: list[int], sr: int = SAMPLE_RATE) -> list[float]:
    """Compact spectral band-energy signature for rough speaker clustering without numpy."""
    if not samples:
        return [0.0] * 6
    n = min(len(samples), sr * 4)
    step = max(1, len(samples) // n)
    s = [samples[i] / 32768.0 for i in range(0, len(samples), step)][:n]
    # 1st/2nd-order zero-crossing / energy envelope features across 6 sub-bands via decimation deltas.
    zcr = sum(1 for i in range(1, len(s)) if (s[i] >= 0) != (s[i - 1] >= 0)) / max(1, len(s) - 1)
    rms = math.sqrt(sum(v * v for v in s) / max(1, len(s)))
    diff1 = [s[i] - s[i - 1] for i in range(1, len(s))]
    diff2 = [diff1[i] - diff1[i - 1] for i in range(1, len(diff1))]
    d1_rms = math.sqrt(sum(v * v for v in diff1) / max(1, len(diff1)))
    d2_rms = math.sqrt(sum(v * v for v in diff2) / max(1, len(diff2)))
    peak = max(abs(v) for v in s) if s else 1.0
    crest = peak / max(rms, 1e-6)
    f0 = estimate_clip_f0_hz(samples, sr)
    return [f0 / 300.0, zcr * 5.0, d1_rms / max(rms, 1e-6), d2_rms / max(rms, 1e-6), crest / 10.0, rms * 10.0]


def _f0_within_ratio(f0_a: float, f0_b: float, max_ratio: float = 0.22) -> bool:
    if f0_a <= 0 or f0_b <= 0:
        return True
    lo, hi = min(f0_a, f0_b), max(f0_a, f0_b)
    return (hi - lo) / max(hi, 1.0) <= max_ratio


def collect_khdiamond_candidates(
    khd_dirs: Sequence[Path],
    *,
    min_snr_db: float = 15.0,
    min_speech_ratio: float = 0.42,
) -> tuple[list[CandidateClip], Counter[str]]:
    out: list[CandidateClip] = []
    stats: Counter[str] = Counter()
    seen_files: set[str] = set()
    for d in khd_dirs:
        cues_json = d / "khdiamond_cues.json"
        clips_dir = d / "clips_cache"
        if not cues_json.is_file() or not clips_dir.is_dir():
            stats["khd_dir_missing"] += 1
            continue
        data = json.loads(cues_json.read_text(encoding="utf-8"))
        summary = data.get("summary") or {}
        slug = re.sub(r"[^a-z0-9]+", "_", str(summary.get("imdb_id") or d.name).lower()).strip("_")
        for cue in data.get("cues") or []:
            stats["khd_seen"] += 1
            if not cue.get("pass_audio_gate", False):
                stats["khd_audio_gate_skip"] += 1
                continue
            snr = float(cue.get("snr_db") or 0.0)
            speech_ratio = float(cue.get("speech_ratio") or 0.0)
            if snr < min_snr_db:
                stats["khd_low_snr_skip"] += 1
                continue
            if speech_ratio < min_speech_ratio:
                stats["khd_low_speech_skip"] += 1
                continue
            fn = str(cue.get("clip_filename") or "").strip()
            wav_p = clips_dir / fn
            if not fn or not wav_p.is_file():
                stats["khd_missing_wav"] += 1
                continue
            uniq_key = f"{slug}:{fn}"
            if uniq_key in seen_files:
                continue
            seen_files.add(uniq_key)
            raw_txt = str(cue.get("clean_km") or cue.get("raw_km_asr") or "").strip()
            cleaned, reason = clean_and_validate_khmer_text(raw_txt)
            if not cleaned:
                stats[f"khd_txt_{reason}"] += 1
                continue
            out.append(
                CandidateClip(
                    clip_id=f"khd_{slug}_{wav_p.stem}",
                    source=f"khdiamond:{slug}",
                    speaker_group=f"khd_{slug}",
                    src_path=wav_p,
                    raw_text=raw_txt,
                    text=cleaned,
                    snr_db=snr,
                    speech_ratio=speech_ratio,
                    is_studio=False,
                    allow_val=True,
                )
            )
            stats["khd_candidate"] += 1
    return out, stats


def collect_khd_pure_candidates(khd_pure_root: Path) -> tuple[list[CandidateClip], Counter[str]]:
    """Ingest subtitle-independent natural-pause KHDiamond clips with exact WavLM speaker cluster IDs."""
    out: list[CandidateClip] = []
    stats: Counter[str] = Counter()
    if not khd_pure_root.is_dir():
        stats["khdpure_root_missing"] += 1
        return out, stats
    for m_dir in sorted(khd_pure_root.iterdir()):
        if not m_dir.is_dir() or m_dir.name == "_slices":
            continue
        meta_p = m_dir / "segments_transcribed.json"
        clips_dir = m_dir / "clips_16k"
        if not meta_p.is_file() or not clips_dir.is_dir():
            continue
        data = json.loads(meta_p.read_text(encoding="utf-8"))
        slug = re.sub(r"[^a-z0-9]+", "_", str(data.get("slug") or m_dir.name).lower()).strip("_")
        for seg in data.get("segments") or []:
            stats["khdpure_seen"] += 1
            if not seg.get("kept", False):
                stats["khdpure_unkept_skip"] += 1
                continue
            fn = str(seg.get("clip_16k") or "").strip()
            wav_p = clips_dir / fn
            if not fn or not wav_p.is_file():
                stats["khdpure_missing_wav"] += 1
                continue
            raw_txt = str(seg.get("clean_km") or "").strip()
            cleaned, reason = clean_and_validate_khmer_text(raw_txt)
            if not cleaned:
                stats[f"khdpure_txt_{reason}"] += 1
                continue
            raw_spk = re.sub(r"[^a-zA-Z0-9_-]", "_", str(seg.get("speaker_cluster_id") or f"{slug}_spk_0"))
            out.append(
                CandidateClip(
                    clip_id=f"khdpure_{slug}_{wav_p.stem}",
                    source=f"khdiamond_pure:{slug}",
                    speaker_group=f"khdpure_{raw_spk}",
                    src_path=wav_p,
                    raw_text=raw_txt,
                    text=cleaned,
                    snr_db=float(seg.get("snr_db") or 15.0),
                    speech_ratio=float(seg.get("speech_ratio") or 0.5),
                    f0_hz=float(seg.get("f0_hz") or 0.0),
                    is_studio=False,
                    allow_val=True,
                )
            )
            stats["khdpure_candidate"] += 1
    return out, stats


def collect_voice_bank_candidates(vb_dir: Path) -> tuple[list[CandidateClip], Counter[str]]:
    out: list[CandidateClip] = []
    stats: Counter[str] = Counter()
    manifest_p = vb_dir / "manifest.json"
    if not manifest_p.is_file():
        return out, stats
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    for v in data.get("voices") or []:
        stats["vb_seen"] += 1
        lf = str(v.get("local_file") or "").strip()
        wav_p = vb_dir / lf
        raw_txt = str(v.get("spoken_text") or "").strip()
        if not lf or not wav_p.is_file() or not raw_txt:
            stats["vb_skipped"] += 1
            continue
        cleaned, reason = clean_and_validate_khmer_text(raw_txt)
        if not cleaned:
            stats[f"vb_txt_{reason}"] += 1
            continue
        arch = str(v.get("archetype") or "unknown")
        out.append(
            CandidateClip(
                clip_id=f"vb_{wav_p.stem}",
                source=f"voice_bank:{v.get('source_kind') or 'khd'}",
                speaker_group=f"vb_{arch}_{wav_p.stem}",
                src_path=wav_p,
                raw_text=raw_txt,
                text=cleaned,
                snr_db=float(v.get("source_snr_db") or 22.0),
                speech_ratio=0.85,
                f0_hz=float(v.get("f0_hz") or 0.0),
                is_studio=True,
                allow_val=False,
            )
        )
        stats["vb_candidate"] += 1
    return out, stats


def assign_speaker_clusters(clips: list[PreparedClip]) -> dict[str, list[PreparedClip]]:
    """Preserve exact WavLM speaker clusters (`khdpure_*`) & VB anchors; F0 sub-cluster legacy KHD slices."""
    groups: dict[str, list[PreparedClip]] = defaultdict(list)
    by_raw: dict[str, list[PreparedClip]] = defaultdict(list)
    for c in clips:
        if c.speaker_group.startswith("khdpure_") or c.speaker_group.startswith("vb_"):
            groups[c.speaker_group].append(c)
        else:
            by_raw[c.speaker_group].append(c)

    # For multi-actor movie slices, sub-cluster by F0 bands so ref_audio matches pitch/gender.
    for raw_grp, members in by_raw.items():
        sorted_m = sorted(members, key=lambda x: x.f0_hz)
        clusters: list[list[PreparedClip]] = []
        for m in sorted_m:
            placed = False
            if m.f0_hz > 0:
                for cl in clusters:
                    med_f0 = sorted([x.f0_hz for x in cl if x.f0_hz > 0])[len([x for x in cl if x.f0_hz > 0]) // 2]
                    if _f0_within_ratio(m.f0_hz, med_f0, max_ratio=0.22):
                        cl.append(m)
                        placed = True
                        break
            if not placed:
                clusters.append([m])
        for idx, cl in enumerate(clusters):
            groups[f"{raw_grp}_f{idx}"] = cl
    return groups


def build_voxcpm_manifests(
    prepared: list[PreparedClip],
    *,
    val_ratio: float = 0.09,
    ref_prob: float = 0.80,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Split by speaker/cluster (zero leakage) and pair 80% of clips with distinct same-actor ref_audio."""
    rng = random.Random(seed)
    groups = assign_speaker_clusters(prepared)

    # Split groups deterministically across WavLM KHDiamond actors and legacy KHD F0 clusters.
    val_groups: set[str] = set()
    target_val = max(12, int(round(len(prepared) * val_ratio)))
    val_count = 0

    pure_grps = sorted([g for g in groups if g.startswith("khdpure_") and len(groups[g]) >= 2])
    khd_grps = sorted([g for g in groups if g.startswith("khd_") and len(groups[g]) >= 2])
    rng.shuffle(pure_grps)
    rng.shuffle(khd_grps)

    for g in pure_grps:
        if val_count >= int(target_val * 0.70):
            break
        if val_count + len(groups[g]) <= int(target_val * 1.4) + 6:
            val_groups.add(g)
            val_count += len(groups[g])
    for g in khd_grps:
        if val_count >= target_val:
            break
        if val_count + len(groups[g]) <= int(target_val * 1.4) + 6:
            val_groups.add(g)
            val_count += len(groups[g])

    # Safety fallback if movie clusters were too big/small.
    if val_count < min(10, len(prepared) // 10):
        for g in sorted(groups.keys(), key=lambda k: len(groups[k])):
            if g in val_groups or g.startswith("vb_"):
                continue
            val_groups.add(g)
            val_count += len(groups[g])
            if val_count >= target_val:
                break

    def emit_rows(split_groups: Sequence[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for g in sorted(split_groups):
            members = list(groups[g])
            eligible_refs = [
                m
                for m in members
                if MIN_REF_DUR_SEC <= m.duration <= MAX_REF_DUR_SEC and m.snr_db >= 17.0
            ]
            for clip in members:
                ref_audio: str | None = None
                ref_duration: float | None = None
                partners = [r for r in eligible_refs if r.clip_id != clip.clip_id]
                if partners and rng.random() < ref_prob:
                    partner = rng.choice(partners)
                    ref_audio = partner.rel_audio
                    ref_duration = round(partner.duration, 4)
                rows.append(
                    {
                        "audio": clip.rel_audio,
                        "text": clip.text,
                        "ref_audio": ref_audio,
                        "duration": round(clip.duration, 4),
                        "ref_duration": ref_duration,
                    }
                )
        rng.shuffle(rows)
        return rows

    train_groups = [g for g in groups if g not in val_groups]
    train_rows = emit_rows(train_groups)
    val_rows = emit_rows(sorted(val_groups))

    # Strict leak assertion: no audio or ref_audio path shared between train and val.
    train_paths = {r["audio"] for r in train_rows} | {r["ref_audio"] for r in train_rows if r["ref_audio"]}
    val_paths = {r["audio"] for r in val_rows} | {r["ref_audio"] for r in val_rows if r["ref_audio"]}
    overlap = train_paths & val_paths
    if overlap:
        raise RuntimeError(f"Train/val leakage detected on {len(overlap)} clips: {sorted(overlap)[:5]}")

    # Strict VoxCPM2 schema assertion: ref_audio is None or non-empty string.
    for r in train_rows + val_rows:
        if r["ref_audio"] == "":
            raise RuntimeError("Empty string ref_audio is forbidden; must be None (JSON null)")

    by_src = Counter(c.source.split(":")[0] for c in prepared)
    train_with_ref = sum(1 for r in train_rows if r["ref_audio"] is not None)
    val_with_ref = sum(1 for r in val_rows if r["ref_audio"] is not None)
    summary = {
        "sample_rate": SAMPLE_RATE,
        "out_sample_rate": 48000,
        "total_clips": len(prepared),
        "total_duration_minutes": round(sum(c.duration for c in prepared) / 60.0, 2),
        "source_counts": dict(sorted(by_src.items())),
        "source_detail_counts": dict(sorted(Counter(c.source for c in prepared).items())),
        "speaker_clusters": len(groups),
        "train_count": len(train_rows),
        "train_with_ref_pct": round(100.0 * train_with_ref / max(1, len(train_rows)), 1),
        "val_count": len(val_rows),
        "val_with_ref_pct": round(100.0 * val_with_ref / max(1, len(val_rows)), 1),
        "val_groups": sorted(val_groups),
        "avg_duration_sec": round(sum(c.duration for c in prepared) / max(1, len(prepared)), 2),
    }
    return train_rows, val_rows, summary


def build_dataset(
    *,
    khd_dirs: Sequence[Path],
    khd_pure_root: Path | None,
    vb_dir: Path | None,
    out_dir: Path,
    min_khd_snr: float = 15.0,
    min_khd_speech: float = 0.42,
    package_tar: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_out = out_dir / "clips"
    if clips_out.exists():
        shutil.rmtree(clips_out)
    clips_out.mkdir(parents=True, exist_ok=True)

    filter_stats: Counter[str] = Counter()
    candidates: list[CandidateClip] = []

    if khd_pure_root is not None and khd_pure_root.is_dir():
        pure_cands, st = collect_khd_pure_candidates(khd_pure_root)
        candidates.extend(pure_cands)
        filter_stats.update(st)

    khd_cands, st = collect_khdiamond_candidates(khd_dirs, min_snr_db=min_khd_snr, min_speech_ratio=min_khd_speech)
    candidates.extend(khd_cands)
    filter_stats.update(st)

    if vb_dir is not None and vb_dir.is_dir():
        vb_cands, st = collect_voice_bank_candidates(vb_dir)
        candidates.extend(vb_cands)
        filter_stats.update(st)

    prepared: list[PreparedClip] = []
    for c in candidates:
        try:
            raw_samples = decode_to_16k_pcm_samples(c.src_path)
        except Exception:
            filter_stats["decode_error"] += 1
            continue
        trimmed = trim_silence_samples(raw_samples, sr=SAMPLE_RATE, pad_ms=90)
        if not trimmed:
            filter_stats["silent_after_trim"] += 1
            continue
        dur = len(trimmed) / float(SAMPLE_RATE)
        if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC:
            filter_stats["duration_out_of_range"] += 1
            continue
        vis_chars = khmer_visual_chars(c.text)
        rate = vis_chars / max(dur, 0.1)
        if rate < 3.0 or rate > 24.0:
            filter_stats["speech_rate_outlier"] += 1
            continue
        norm_samples, rms_db = normalize_rms_samples(trimmed)
        if not norm_samples:
            filter_stats["rms_norm_empty"] += 1
            continue
        f0 = c.f0_hz if c.f0_hz > 0 else estimate_clip_f0_hz(norm_samples, sr=SAMPLE_RATE)
        snr = c.snr_db if not c.is_studio else max(c.snr_db, estimate_clip_snr_db(norm_samples, sr=SAMPLE_RATE))
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", c.clip_id)[:80] + ".wav"
        dst_wav = clips_out / safe_name
        written_dur = write_wav_16k_mono(dst_wav, norm_samples)
        prepared.append(
            PreparedClip(
                clip_id=c.clip_id,
                source=c.source,
                speaker_group=c.speaker_group,
                rel_audio=f"clips/{safe_name}",
                abs_audio=dst_wav,
                text=c.text,
                duration=written_dur,
                snr_db=snr,
                f0_hz=f0,
                rms_db=rms_db,
                is_studio=c.is_studio,
            )
        )

    if len(prepared) < 20:
        raise RuntimeError(f"Too few clean clips prepared ({len(prepared)}). Filter stats: {dict(filter_stats)}")

    train_rows, val_rows, stats = build_voxcpm_manifests(prepared, seed=seed)
    stats["filter_stats"] = dict(sorted(filter_stats.items()))

    train_p = out_dir / "train.jsonl"
    val_p = out_dir / "val.jsonl"
    stats_p = out_dir / "dataset_stats.json"
    train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    stats_p.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tar_path = out_dir / "voxcpm_khmer_dub_dataset.tar.gz"
    if package_tar:
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(train_p, arcname="train.jsonl")
            tf.add(val_p, arcname="val.jsonl")
            tf.add(stats_p, arcname="dataset_stats.json")
            tf.add(clips_out, arcname="clips")
        stats["archive_path"] = str(tar_path)
        stats["archive_size_mb"] = round(tar_path.stat().st_size / (1024 * 1024), 2)
    return stats


def _make_sine_wav(path: Path, freq_hz: float, duration_s: float, amp: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(SAMPLE_RATE * duration_s)
    samples = [int(math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE) * amp * 32767.0) for i in range(n)]
    write_wav_16k_mono(path, samples)


def run_self_test() -> None:
    # 1. Text validation hygiene
    ok, r = clean_and_validate_khmer_text("បងយល់ហើយ អូនកុំបារម្ភអី ពួកយើងនឹងទៅផ្ទះ។")
    assert ok and r == "ok", f"expected ok, got {ok} {r}"
    bad_lat, rl = clean_and_validate_khmer_text("Hello បងយល់ហើយ")
    assert bad_lat is None and rl == "contains_latin", rl
    bad_dig, rd = clean_and_validate_khmer_text("ម៉ោង 123abc ហើយ")
    assert bad_dig is None and rd in ("raw_digits", "contains_latin"), rd
    norm_num, rn = clean_and_validate_khmer_text("ម៉ោង 12 ហើយ")
    assert norm_num is not None and rn == "ok" and "12" not in norm_num, (norm_num, rn)
    # 2. End-to-end build with synthetic 16 kHz WAVs + leak check
    with tempfile.TemporaryDirectory(prefix="voxcpm_ds_test_") as td:
        root = Path(td)
        khd_dir = root / "khd1"
        clips_dir = khd_dir / "clips_cache"
        clips_dir.mkdir(parents=True)
        cues = []
        texts = [
            "បងយល់ហើយ អូនកុំបារម្ភអី ពួកយើងនឹងដោះស្រាយរឿងនេះ។",
            "តើឯងចង់ទៅជាមួយខ្ញុំឥឡូវនេះឬទេ សូមប្រាប់មក។",
            "អរគុណច្រើនណាស់ ដែលបានជួយខ្ញុំក្នុងពេលលំបាកនេះ។",
            "កុំភ័យអី ខ្ញុំនៅទីនេះការពារឯងជានិច្ច មិនទៅណាទេ។",
        ]
        for i in range(28):
            fn = f"cue_{i:04d}.wav"
            freq = 125.0 if i < 14 else 245.0
            _make_sine_wav(clips_dir / fn, freq, 2.5 + (i % 3) * 0.5)
            cues.append(
                {
                    "pass_audio_gate": True,
                    "snr_db": 22.0,
                    "speech_ratio": 0.78,
                    "clip_filename": fn,
                    "clean_km": texts[i % len(texts)],
                }
            )
        (khd_dir / "khdiamond_cues.json").write_text(
            json.dumps({"summary": {"imdb_id": "tt0000001"}, "cues": cues}, ensure_ascii=False),
            encoding="utf-8",
        )
        stats = build_dataset(
            khd_dirs=[khd_dir],
            khd_pure_root=None,
            vb_dir=None,
            out_dir=root / "out",
            package_tar=True,
        )
        assert stats["sample_rate"] == 16000
        assert stats["train_count"] > 0 and stats["val_count"] > 0
        assert Path(stats["archive_path"]).is_file()
        rows = [json.loads(l) for l in (root / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in (root / "out" / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        all_rows = rows + val_rows
        assert all(r["ref_audio"] is None or (isinstance(r["ref_audio"], str) and r["ref_audio"].startswith("clips/")) for r in all_rows)
        assert any(r["ref_audio"] is None for r in all_rows), "Expected some null ref_audio rows"
        assert any(r["ref_audio"] is not None for r in all_rows), "Expected some paired ref_audio rows"
    print("prepare_voxcpm_khmer_dataset self-test PASSED")


def main() -> None:
    p = argparse.ArgumentParser(description="Build 100% pure KHDiamond 16 kHz VoxCPM2-khmer LoRA dataset manifests")
    p.add_argument("--khd-dir", action="append", default=[], help="KHDiamond slice dir containing khdiamond_cues.json & clips_cache/")
    p.add_argument("--khd-slices-root", default=str(ROOT_DIR / "training" / "dataset" / "khd_slices"))
    p.add_argument("--khd-pure-root", default=str(ROOT_DIR / "training" / "dataset" / "khd_pure"))
    p.add_argument("--vb-dir", default=str(ROOT_DIR / "colab" / "voice_bank" / "candidates"))
    p.add_argument("--out-dir", default=str(ROOT_DIR / "training" / "dataset" / "voxcpm_bundle"))
    p.add_argument("--min-khd-snr", type=float, default=15.0)
    p.add_argument("--min-khd-speech", type=float, default=0.42)
    p.add_argument("--no-tar", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    khd_dirs: list[Path] = [Path(x) for x in args.khd_dir]
    if not khd_dirs:
        proto = Path("/home/ubuntu/apps/video/khmer-autosub-addon/colab-translator/dataset_khdiamond_proto")
        if (proto / "khdiamond_cues.json").is_file():
            khd_dirs.append(proto)
        sroot = Path(args.khd_slices_root)
        if sroot.is_dir():
            for child in sorted(sroot.iterdir()):
                if child.is_dir() and (child / "khdiamond_cues.json").is_file():
                    khd_dirs.append(child)

    stats = build_dataset(
        khd_dirs=khd_dirs,
        khd_pure_root=Path(args.khd_pure_root) if args.khd_pure_root else None,
        vb_dir=Path(args.vb_dir) if args.vb_dir else None,
        out_dir=Path(args.out_dir),
        min_khd_snr=args.min_khd_snr,
        min_khd_speech=args.min_khd_speech,
        package_tar=not args.no_tar,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
