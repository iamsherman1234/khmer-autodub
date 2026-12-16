"""Colab T4 worker: separates audio, dubs Khmer subtitles via VoxCPM2, and muxes output."""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from dataclasses import asdict
import json
from diarizer import (
    CAST_SPECS,
    VOICE_BANK_DIR,
    _read_wav_mono,
    _write_wav_mono,
    build_khmer_cast_bank,
    estimate_voice_f0,
    estimate_voice_zcr_hz,
    is_cue_f0_out_of_gender,
    select_better_take,
)
from khmer_text import is_passthrough_vocal_cue, normalize_khmer_for_tts
from media_utils import probe_video_codec, run_cmd, select_audio_map
from srt_utils import (
    SubtitleCue,
    compute_cue_windows,
    load_subtitles,
    merge_speaker_cues,
    split_dual_speaker_cues,
)


def log(msg: str) -> None:
    print(msg, flush=True)


_F0_FLIP_TO_FEMALE = {
    "male_commander": "female_warrior",
    "male_gruff": "female_mature",
    "male_deep": "female_soft",
    "male_adult": "female_warm",
    "male_brisk": "female_young",
    "male_young": "female_young",
    "male_elder": "female_mature",
    "male_boy": "female_child",
}
_F0_FLIP_TO_MALE = {
    "female_warrior": "male_commander",
    "female_warm": "male_adult",
    "female_soft": "male_deep",
    "female_young": "male_young",
    "female_mature": "male_elder",
    "female_child": "male_boy",
}


def reconcile_cast_with_vocal_pitch(
    cues: list[SubtitleCue],
    cue_speakers: list[str],
    spk_to_arch: dict[str, str],
    vocals_wav: Path | None,
    locked_speakers: set[str] | list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Verify unlocked LLM speaker assignments against real movie vocal F0 in Demucs vocals_wav."""
    if vocals_wav is None or not Path(vocals_wav).is_file() or not cues or not cue_speakers:
        return cue_speakers, spk_to_arch

    locked = set(locked_speakers or ())
    new_speakers = list(cue_speakers)
    new_map = dict(spk_to_arch)

    def _read_mono_slices(wav_path: Path) -> list[tuple[int, float | None, int]]:
        results: list[tuple[int, float | None, int]] = []
        try:
            import numpy as np
            import soundfile as sf

            with sf.SoundFile(wav_path) as fh:
                v_sr = fh.samplerate
                total_frames = len(fh)
                for i, cue in enumerate(cues):
                    if i >= len(new_speakers) or is_passthrough_vocal_cue(cue.text) or cue.duration_ms < 650:
                        continue
                    s_idx = max(0, int(v_sr * (cue.start_ms / 1000.0)))
                    e_idx = min(total_frames, int(v_sr * (min(cue.end_ms, cue.start_ms + 6000) / 1000.0)))
                    frames = e_idx - s_idx
                    if frames < int(v_sr * 0.65):
                        continue
                    fh.seek(s_idx)
                    clip = fh.read(frames, dtype="float32")
                    if clip.ndim > 1:
                        clip = clip.mean(axis=1)
                    rms = float(np.sqrt(np.mean(clip * clip)))
                    if rms < 0.012:
                        continue
                    f0 = estimate_voice_f0(clip, v_sr)
                    dur_ms = int((frames / v_sr) * 1000.0)
                    if f0 is not None:
                        results.append((i, f0, dur_ms))
            return results
        except ImportError:
            import array
            import wave

            with wave.open(str(wav_path), "rb") as wf:
                v_sr = wf.getframerate()
                ch = wf.getnchannels()
                total_frames = wf.getnframes()
                for i, cue in enumerate(cues):
                    if i >= len(new_speakers) or is_passthrough_vocal_cue(cue.text) or cue.duration_ms < 650:
                        continue
                    s_idx = max(0, int(v_sr * (cue.start_ms / 1000.0)))
                    e_idx = min(total_frames, int(v_sr * (min(cue.end_ms, cue.start_ms + 6000) / 1000.0)))
                    frames = e_idx - s_idx
                    if frames < int(v_sr * 0.65):
                        continue
                    wf.setpos(s_idx)
                    pcm = array.array("h", wf.readframes(frames))
                    floats = [x / 32768.0 for x in pcm]
                    if ch > 1:
                        floats = [sum(floats[k : k + ch]) / ch for k in range(0, len(floats), ch)]
                    rms = math.sqrt(sum(x * x for x in floats) / max(1, len(floats)))
                    if rms < 0.012:
                        continue
                    f0 = estimate_voice_f0(floats, v_sr)
                    dur_ms = int((frames / v_sr) * 1000.0)
                    if f0 is not None:
                        results.append((i, f0, dur_ms))
            return results

    cue_f0s = _read_mono_slices(Path(vocals_wav))
    if not cue_f0s:
        return new_speakers, new_map

    spk_samples: dict[str, list[tuple[float, int]]] = {}
    for i, f0, dur_ms in cue_f0s:
        if f0 is not None:
            spk_samples.setdefault(new_speakers[i], []).append((f0, dur_ms))

    # Pass A: speaker-level gender flip for unlocked non-cand speakers
    for spk, obs in list(spk_samples.items()):
        if spk in locked:
            continue
        arch = new_map.get(spk, "")
        if not arch or arch.startswith("cand:"):
            continue
        has_enough = len(obs) >= 2 or (len(obs) == 1 and obs[0][1] >= 1200)
        if not has_enough:
            continue
        med_f0 = float(statistics.median(f for f, _ in obs))
        if arch.startswith("male_") and arch != "male_boy" and med_f0 >= 195.0:
            new_arch = _F0_FLIP_TO_FEMALE.get(arch, "female_warm")
            new_map[spk] = new_arch
            log(f"[cast-f0] Flipped '{spk}' {arch} -> {new_arch} (actor median F0={med_f0:.0f} Hz)")
        elif arch.startswith("female_") and arch != "female_child" and med_f0 <= 145.0:
            new_arch = _F0_FLIP_TO_MALE.get(arch, "male_adult")
            new_map[spk] = new_arch
            log(f"[cast-f0] Flipped '{spk}' {arch} -> {new_arch} (actor median F0={med_f0:.0f} Hz)")

    # Pass B: per-cue mixed-gender bucket splitting (e.g. generic Scientist mixing men and women)
    split_count = 0
    for i, f0, dur_ms in cue_f0s:
        if f0 is None or dur_ms < 850:
            continue
        spk = new_speakers[i]
        if spk in locked:
            continue
        cur_arch = new_map.get(spk, "")
        if not cur_arch or cur_arch.startswith("cand:"):
            continue
        if cur_arch.startswith("male_") and cur_arch != "male_boy" and f0 >= 212.0:
            split_spk = f"{spk}_female"
            new_map.setdefault(split_spk, _F0_FLIP_TO_FEMALE.get(cur_arch, "female_warm"))
            new_speakers[i] = split_spk
            split_count += 1
        elif cur_arch.startswith("female_") and cur_arch != "female_child" and f0 <= 138.0:
            split_spk = f"{spk}_male"
            new_map.setdefault(split_spk, _F0_FLIP_TO_MALE.get(cur_arch, "male_adult"))
            new_speakers[i] = split_spk
            split_count += 1

    if split_count:
        log(f"[cast-f0] Split {split_count} mixed-gender cue(s) using original vocal F0")

    used_spks = set(new_speakers)
    new_map = {k: v for k, v in new_map.items() if k in used_spks}
    return new_speakers, new_map


def _lookup_speaker_age(spk: str, speaker_ages: dict[str, int] | None) -> int | None:
    if not speaker_ages:
        return None
    if spk in speaker_ages and isinstance(speaker_ages[spk], int):
        return speaker_ages[spk]
    norm_spk = re.sub(r"[^a-z0-9]+", " ", spk.lower()).strip()
    if not norm_spk:
        return None
    spk_toks = {t for t in norm_spk.split() if len(t) >= 3}
    for k, age in speaker_ages.items():
        if not isinstance(age, int):
            continue
        nk = re.sub(r"[^a-z0-9]+", " ", str(k).lower()).strip()
        if nk == norm_spk or (spk_toks and (norm_spk in nk.split() or bool(spk_toks & set(nk.split())))):
            return age
    return None


def _collect_speaker_slices(
    cues: list[SubtitleCue],
    cue_speakers: list[str],
    vocals_wav: Path | None,
    no_vocals_wav: Path | None = None,
    actor_clips_vocals: Path | None = None,
    actor_clips_no_vocals: Path | None = None,
    actor_clips_meta: list[dict] | None = None,
) -> dict[str, list[dict]]:
    slices_by_spk: dict[str, list[dict]] = {}
    try:
        import numpy as np
        import soundfile as sf

        has_sf = True
    except ImportError:
        import array
        import wave

        has_sf = False

    def _rms_of(vals: list[float]) -> float:
        return math.sqrt(sum(x * x for x in vals) / len(vals)) if vals else 0.0

    def _add_slice(spk: str, clip_obj: object, v_sr: int, bg_obj: object | None) -> None:
        if has_sf:
            clip_np = clip_obj
            if getattr(clip_np, "ndim", 1) > 1:
                clip_np = clip_np.mean(axis=1)
            n_samp = int(clip_np.size)
            rms = float(np.sqrt(np.mean(clip_np * clip_np))) if n_samp else 0.0
            if rms < 0.010 or n_samp < int(v_sr * 0.45):
                return
            if bg_obj is not None and getattr(bg_obj, "size", 0):
                bg_np = bg_obj.mean(axis=1) if getattr(bg_obj, "ndim", 1) > 1 else bg_obj
                bg_rms = float(np.sqrt(np.mean(bg_np * bg_np)))
                snr_db = 20.0 * math.log10((rms + 1e-6) / (bg_rms + 1e-6))
            else:
                snr_db = 12.0
            clip_store: object = clip_np.astype(np.float32)
        else:
            clip_py: list[float] = clip_obj  # type: ignore[assignment]
            n_samp = len(clip_py)
            rms = _rms_of(clip_py)
            if rms < 0.010 or n_samp < int(v_sr * 0.45):
                return
            if bg_obj:
                bg_py: list[float] = bg_obj  # type: ignore[assignment]
                bg_rms = _rms_of(bg_py)
                snr_db = 20.0 * math.log10((rms + 1e-6) / (bg_rms + 1e-6))
            else:
                snr_db = 12.0
            clip_store = clip_py

        f0 = estimate_voice_f0(clip_store, v_sr)
        zcr = estimate_voice_zcr_hz(clip_store, v_sr)
        slices_by_spk.setdefault(spk, []).append(
            {
                "clip": clip_store,
                "sr": int(v_sr),
                "dur_s": float(n_samp) / float(v_sr),
                "rms": rms,
                "snr_db": snr_db,
                "f0": f0,
                "zcr": zcr,
            }
        )

    def _scan_wav_spans(
        voc_p: Path,
        nv_p: Path | None,
        spans: list[tuple[str, int, int]],
    ) -> None:
        if not spans:
            return
        if has_sf:
            nv_fh = sf.SoundFile(nv_p) if nv_p is not None and nv_p.is_file() else None
            try:
                with sf.SoundFile(voc_p) as v_fh:
                    v_sr = v_fh.samplerate
                    total_frames = len(v_fh)
                    nv_total = len(nv_fh) if nv_fh is not None else 0
                    for spk, s_ms, e_ms in spans:
                        s_idx = max(0, int(v_sr * (s_ms / 1000.0)))
                        e_idx = min(total_frames, int(v_sr * (e_ms / 1000.0)))
                        frames = e_idx - s_idx
                        if frames < int(v_sr * 0.45):
                            continue
                        v_fh.seek(s_idx)
                        clip = v_fh.read(frames, dtype="float32")
                        bg_clip = None
                        if nv_fh is not None and s_idx + frames <= nv_total:
                            nv_fh.seek(s_idx)
                            bg_clip = nv_fh.read(frames, dtype="float32")
                        _add_slice(spk, clip, v_sr, bg_clip)
            finally:
                if nv_fh is not None:
                    nv_fh.close()
        else:
            def _read_wave_mono(wf: wave.Wave_read, start_f: int, frames_n: int) -> list[float]:
                ch = wf.getnchannels()
                wf.setpos(start_f)
                pcm = array.array("h", wf.readframes(frames_n))
                vals = [x / 32768.0 for x in pcm]
                if ch > 1:
                    vals = [sum(vals[k : k + ch]) / ch for k in range(0, len(vals), ch)]
                return vals

            nv_wf = wave.open(str(nv_p), "rb") if nv_p is not None and nv_p.is_file() else None
            try:
                with wave.open(str(voc_p), "rb") as v_wf:
                    v_sr = v_wf.getframerate()
                    total_frames = v_wf.getnframes()
                    nv_total = nv_wf.getnframes() if nv_wf is not None else 0
                    for spk, s_ms, e_ms in spans:
                        s_idx = max(0, int(v_sr * (s_ms / 1000.0)))
                        e_idx = min(total_frames, int(v_sr * (e_ms / 1000.0)))
                        frames = e_idx - s_idx
                        if frames < int(v_sr * 0.45):
                            continue
                        clip = _read_wave_mono(v_wf, s_idx, frames)
                        bg_clip = (
                            _read_wave_mono(nv_wf, s_idx, frames)
                            if nv_wf is not None and s_idx + frames <= nv_total
                            else None
                        )
                        _add_slice(spk, clip, v_sr, bg_clip)
            finally:
                if nv_wf is not None:
                    nv_wf.close()

    if actor_clips_vocals and Path(actor_clips_vocals).is_file() and actor_clips_meta:
        ac_spans = [
            (str(item.get("speaker") or "").strip(), int(item.get("start_ms") or 0), int(item.get("end_ms") or 0))
            for item in actor_clips_meta
            if str(item.get("speaker") or "").strip()
        ]
        _scan_wav_spans(
            Path(actor_clips_vocals),
            Path(actor_clips_no_vocals) if actor_clips_no_vocals else None,
            ac_spans,
        )

    if vocals_wav is not None and Path(vocals_wav).is_file():
        needed_from_shard = (
            {
                s
                for s in cue_speakers
                if sum(sl["dur_s"] for sl in slices_by_spk.get(s, []) if sl["snr_db"] >= 2.5) < 2.5
            }
            if actor_clips_meta
            else None
        )
        if needed_from_shard is None or needed_from_shard:
            cue_spans: list[tuple[str, int, int]] = []
            for i, cue in enumerate(cues):
                if i >= len(cue_speakers):
                    break
                spk = cue_speakers[i]
                if needed_from_shard is not None and spk not in needed_from_shard:
                    continue
                if is_passthrough_vocal_cue(cue.text) or cue.duration_ms < 550:
                    continue
                cue_spans.append((spk, cue.start_ms, min(cue.end_ms, cue.start_ms + 7000)))
            _scan_wav_spans(
                Path(vocals_wav),
                Path(no_vocals_wav) if no_vocals_wav is not None else None,
                cue_spans,
            )

    return slices_by_spk


def resolve_voices_from_original_audio(
    cues: list[SubtitleCue],
    cue_speakers: list[str],
    spk_to_arch: dict[str, str],
    vocals_wav: Path | None,
    no_vocals_wav: Path | None = None,
    work_dir: Path | None = None,
    locked_speakers: set[str] | list[str] | None = None,
    speaker_ages: dict[str, int] | None = None,
    clone_actors: bool = False,
    voice_profile: str = "human",
    actor_clips_vocals: Path | None = None,
    actor_clips_no_vocals: Path | None = None,
    actor_clips_meta: list[dict] | None = None,
    voice_bank_dir: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Match unlocked characters to Khmer Voice Bank by original F0/ZCR/age or clone clean actor composites."""
    try:
        import numpy as np

        has_np = True
    except ImportError:
        has_np = False

    cue_speakers, spk_to_arch = reconcile_cast_with_vocal_pitch(
        cues=cues,
        cue_speakers=cue_speakers,
        spk_to_arch=spk_to_arch,
        vocals_wav=vocals_wav,
        locked_speakers=locked_speakers,
    )
    new_speakers = list(cue_speakers)
    new_map = dict(spk_to_arch)
    locked_set = set(locked_speakers or ())

    slices_by_spk = _collect_speaker_slices(
        cues=cues,
        cue_speakers=new_speakers,
        vocals_wav=vocals_wav,
        no_vocals_wav=no_vocals_wav,
        actor_clips_vocals=actor_clips_vocals,
        actor_clips_no_vocals=actor_clips_no_vocals,
        actor_clips_meta=actor_clips_meta,
    )

    used_candidates: set[str] = set()
    match_queue: list[str] = []

    for spk in sorted(new_map.keys()):
        cur_val = str(new_map[spk] or "")
        is_locked = (spk in locked_set) and cur_val not in {"auto_match", "clone_original"}
        wants_clone = (cur_val == "clone_original") or (clone_actors and not is_locked)
        if is_locked and not wants_clone:
            if cur_val.startswith("cand:"):
                used_candidates.add(Path(cur_val[5:]).name)
            continue

        if wants_clone:
            spk_slices = slices_by_spk.get(spk, [])
            clean_slices = [s for s in spk_slices if s["snr_db"] >= 2.5]
            if sum(s["dur_s"] for s in clean_slices) < 1.0:
                clean_slices = [s for s in spk_slices if s["snr_db"] >= 0.0]
            if sum(s["dur_s"] for s in clean_slices) >= 0.9 and work_dir is not None:
                ranked = sorted(clean_slices, key=lambda s: (round(s["snr_db"], 1), s["dur_s"]), reverse=True)
                preferred = [s for s in ranked if s["dur_s"] >= 0.7] or ranked
                picked: list[dict] = []
                total_s = 0.0
                for sl in preferred:
                    if picked and total_s + sl["dur_s"] > 13.0:
                        continue
                    picked.append(sl)
                    total_s += sl["dur_s"]
                    if total_s >= 8.0:
                        break
                target_sr = picked[0]["sr"]
                gap_len = int(round(0.15 * target_sr))
                ref_dir = work_dir / "actor_refs"
                ref_dir.mkdir(parents=True, exist_ok=True)
                safe_spk = re.sub(r"[^A-Za-z0-9_]+", "_", spk).strip("_") or "actor"
                ref_out = ref_dir / f"actor_{safe_spk}.wav"
                if has_np:
                    gap_np = np.zeros(gap_len, dtype=np.float32)
                    parts_np: list[np.ndarray] = []
                    for sl in picked:
                        clip = np.asarray(sl["clip"], dtype=np.float32)
                        if sl["sr"] != target_sr and clip.size > 1:
                            n_out = max(1, int(round(clip.size * float(target_sr) / float(sl["sr"]))))
                            clip = np.interp(
                                np.linspace(0.0, clip.size - 1, n_out),
                                np.arange(clip.size),
                                clip,
                            ).astype(np.float32)
                        gain = min(0.1 / max(sl["rms"], 1e-6), 8.0)
                        norm = np.clip(clip * gain, -0.85, 0.85).astype(np.float32)
                        if parts_np:
                            parts_np.append(gap_np)
                        parts_np.append(norm)
                    _write_wav_mono(ref_out, np.concatenate(parts_np), target_sr)
                else:
                    gap_py = [0.0] * gap_len
                    parts_py: list[float] = []
                    for sl in picked:
                        clip_list = list(sl["clip"])
                        if sl["sr"] != target_sr and len(clip_list) > 1:
                            n_out = max(1, int(round(len(clip_list) * float(target_sr) / float(sl["sr"]))))
                            ratio = float(len(clip_list) - 1) / float(max(1, n_out - 1))
                            clip_list = [clip_list[min(len(clip_list) - 1, int(round(k * ratio)))] for k in range(n_out)]
                        gain = min(0.1 / max(sl["rms"], 1e-6), 8.0)
                        norm_py = [max(-0.85, min(0.85, float(x) * gain)) for x in clip_list]
                        if parts_py:
                            parts_py.extend(gap_py)
                        parts_py.extend(norm_py)
                    _write_wav_mono(ref_out, parts_py, target_sr)
                mean_snr = float(statistics.mean(s["snr_db"] for s in picked))
                new_map[spk] = f"ref:{ref_out}"
                log(
                    f"[clone-actor] Built clean actor reference for '{spk}' "
                    f"({total_s:.1f}s from {len(picked)} clip(s), SNR={mean_snr:.1f}dB)"
                )
                continue
            log(f"[clone-actor] '{spk}' has <0.9s clean audio; falling back to Voice Bank auto-match")
        match_queue.append(spk)

    if not match_queue:
        return new_speakers, new_map

    bdir = voice_bank_dir or VOICE_BANK_DIR
    cand_dir = bdir / "candidates"
    mpath = cand_dir / "manifest.json"
    candidates: list[dict] = []
    if mpath.is_file():
        try:
            raw_m = json.loads(mpath.read_text(encoding="utf-8"))
            candidates = [
                item
                for item in (raw_m.get("voices") or [])
                if isinstance(item, dict)
                and item.get("local_file")
                and (cand_dir / str(item["local_file"])).is_file()
            ]
        except ValueError:
            candidates = []

    if not candidates:
        for spk in match_queue:
            if new_map.get(spk) in {"auto_match", "clone_original"}:
                obs_f0s = [s["f0"] for s in slices_by_spk.get(spk, []) if s["f0"] is not None]
                med_f0 = float(statistics.median(obs_f0s)) if obs_f0s else None
                is_fem = (med_f0 is not None and med_f0 >= 195.0) or any(
                    t in spk.lower() for t in ("mrs", "ms", "queen", "girl", "mom", "woman")
                )
                new_map[spk] = "female_warm" if is_fem else "male_adult"
        return new_speakers, new_map

    cue_counts: dict[str, int] = {}
    for s in new_speakers:
        cue_counts[s] = cue_counts.get(s, 0) + 1
    match_queue.sort(key=lambda s: (-cue_counts.get(s, 0), s))

    age_order = {"child": 0, "young": 1, "adult": 2, "elder": 3}
    valid_archs = set(CAST_SPECS.keys())

    for spk in match_queue:
        cur_val = str(new_map.get(spk) or "")
        hint_arch = cur_val if cur_val in valid_archs else "male_adult"
        spk_slices = slices_by_spk.get(spk, [])
        clean_for_stats = [s for s in spk_slices if s["snr_db"] >= 3.0] or spk_slices
        f0s = [float(s["f0"]) for s in clean_for_stats if s["f0"] is not None]
        zcrs = [float(s["zcr"]) for s in clean_for_stats if s["zcr"] is not None]
        actor_f0 = float(statistics.median(f0s)) if f0s else None
        actor_zcr = float(statistics.median(zcrs)) if zcrs else None
        tmdb_age = _lookup_speaker_age(spk, speaker_ages)

        low_spk = spk.lower()
        spk_toks = set(re.findall(r"[a-z]+", low_spk))
        explicit_male = bool(
            spk_toks & {"boy", "dad", "father", "mr", "sir", "king", "prince", "brother", "grandpa", "uncle", "man", "guy", "son"}
        )
        explicit_female = bool(
            spk_toks & {"girl", "mom", "mother", "mrs", "ms", "miss", "queen", "princess", "sister", "grandma", "aunt", "woman", "lady", "daughter"}
        )

        is_fem = hint_arch.startswith("female_")
        if cur_val in {"auto_match", "clone_original"}:
            if explicit_male and not explicit_female:
                is_fem = False
            elif explicit_female and not explicit_male:
                is_fem = True
            elif actor_f0 is not None:
                is_fem = actor_f0 >= 185.0
        elif not is_fem and actor_f0 is not None and actor_f0 >= 205.0 and hint_arch != "male_boy" and not explicit_male and (tmdb_age is None or tmdb_age > 15):
            is_fem = True
        elif is_fem and actor_f0 is not None and actor_f0 <= 145.0 and not explicit_female:
            is_fem = False
        gender = "female" if is_fem else "male"
        if (spk_toks & {"boy", "kid", "child", "girl"}) and (tmdb_age is None or tmdb_age <= 15):
            target_age = "child" if (actor_f0 is None or actor_f0 >= 185.0) else "young"
        elif "young" in spk_toks and tmdb_age is None:
            target_age = "young"
        elif spk_toks & {"elder", "grandpa", "grandfather", "grandma", "grandmother", "rinpoche", "old"}:
            target_age = "elder"
        elif tmdb_age is not None:
            if tmdb_age <= 14:
                target_age = "child"
            elif tmdb_age <= 26:
                target_age = "young"
            elif tmdb_age >= 55:
                target_age = "elder"
            else:
                target_age = "adult"
        elif hint_arch in {"male_boy", "female_child"} and (actor_f0 is None or actor_f0 >= 175.0):
            target_age = "child"
        elif hint_arch in {"male_elder", "female_mature"} and (actor_f0 is None or actor_f0 <= 245.0):
            target_age = "elder"
        elif gender == "male":
            if actor_f0 is not None and actor_f0 >= 198.0 and (actor_zcr or 600.0) >= 520.0:
                target_age = "child"
            elif (actor_f0 is not None and actor_f0 >= 162.0) or hint_arch == "male_young":
                target_age = "young"
            else:
                target_age = "adult"
        else:
            if (actor_f0 is not None and actor_f0 >= 272.0) or hint_arch == "female_young":
                target_age = "young"
            elif actor_f0 is not None and actor_f0 <= 215.0:
                target_age = "elder"
            else:
                target_age = "adult"

        pool = [c for c in candidates if str(c.get("archetype") or "").startswith(f"{gender}_")]
        if not pool:
            pool = list(candidates)

        best_score: tuple[float, str] | None = None
        best_cand: dict | None = None
        for c in pool:
            fn = str(c["local_file"])
            c_arch = str(c.get("archetype") or "")
            c_f0 = float(c.get("f0_hz") or (135.0 if gender == "male" else 245.0))
            c_zcr = float(c.get("zcr_hz") or 500.0)
            c_age = str(c.get("age_group") or "adult")
            f0_cost = (
                abs(c_f0 - actor_f0)
                if actor_f0 is not None
                else abs(c_f0 - (135.0 if gender == "male" else 245.0)) * 0.3
            )
            zcr_cost = 0.035 * abs(c_zcr - actor_zcr) if (actor_zcr is not None and c.get("zcr_hz")) else 0.0
            age_diff = abs(age_order.get(c_age, 2) - age_order.get(target_age, 2))
            age_cost = 0.0 if age_diff == 0 else (24.0 if age_diff == 1 else 85.0)
            if (c_age == "child") != (target_age == "child"):
                age_cost += 35.0
            style_bonus = -14.0 if c_arch == hint_arch else 0.0
            profile_bonus = -5.0 if c.get("source_kind") == voice_profile else 0.0
            reuse_penalty = 65.0 if fn in used_candidates else 0.0
            total_cost = f0_cost + zcr_cost + age_cost + style_bonus + profile_bonus + reuse_penalty
            key = (round(total_cost, 3), fn)
            if best_score is None or key < best_score:
                best_score = key
                best_cand = c

        assert best_cand is not None
        chosen_fn = str(best_cand["local_file"])
        used_candidates.add(chosen_fn)
        new_map[spk] = f"cand:{chosen_fn}"
        chosen_f0 = float(best_cand.get("f0_hz") or 0.0)
        f0_txt = f"{actor_f0:.0f}Hz" if actor_f0 is not None else "n/a"
        log(
            f"[cast-match] Matched '{spk}' (gender={gender}, age={tmdb_age or target_age}, F0={f0_txt}) "
            f"-> cand:{chosen_fn} ({best_cand.get('archetype')}, {chosen_f0:.0f}Hz)"
        )

    return new_speakers, new_map


def _default_demucs_chunk_sec() -> int:
    """Use larger 30m Demucs chunks on >=22 GB GPUs (A100/L4/G4) to avoid process reloads."""
    try:
        import torch

        if torch.cuda.is_available():
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            if vram_bytes >= 22 * (1024 ** 3):
                return 1800
    except Exception:
        pass
    return 600


def configure_cuda_acceleration(torch_mod, optimize_arg: bool | None = None) -> dict[str, object]:
    """Configure TF32 Tensor Cores, cuDNN autotuning, and torch.compile policy by GPU class."""
    if not torch_mod.cuda.is_available():
        return {
            "device": "cpu",
            "name": "cpu",
            "major": 0,
            "minor": 0,
            "vram_gb": 0.0,
            "tf32": False,
            "optimize": False if optimize_arg is None else bool(optimize_arg),
        }

    props = torch_mod.cuda.get_device_properties(0)
    major, minor = torch_mod.cuda.get_device_capability(0)
    vram_gb = float(props.total_memory) / float(1024 ** 3)
    cudnn = getattr(torch_mod.backends, "cudnn", None)
    if cudnn is not None:
        cudnn.benchmark = True

    ampere_plus = int(major) >= 8
    if ampere_plus:
        cuda_be = getattr(torch_mod.backends, "cuda", None)
        if cuda_be is not None and getattr(cuda_be, "matmul", None) is not None:
            cuda_be.matmul.allow_tf32 = True
        if cudnn is not None:
            cudnn.allow_tf32 = True
        if hasattr(torch_mod, "set_float32_matmul_precision"):
            torch_mod.set_float32_matmul_precision("high")

    use_optimize = ampere_plus if optimize_arg is None else bool(optimize_arg)
    return {
        "device": "cuda",
        "name": str(getattr(props, "name", "cuda")),
        "major": int(major),
        "minor": int(minor),
        "vram_gb": round(vram_gb, 2),
        "tf32": ampere_plus,
        "optimize": use_optimize,
    }


def _to_float32_array(arr):
    if hasattr(arr, "squeeze") and hasattr(arr, "detach"):
        arr = arr.squeeze(0).detach().cpu().numpy()
    try:
        import numpy as np

        data = np.asarray(arr, dtype=np.float32).squeeze()
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        return data
    except ImportError:
        return [float(x) for x in arr]


def _read_mono_f32(wav_path: Path):
    try:
        import soundfile as sf

        data, file_sr = sf.read(wav_path, dtype="float32")
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        return data, int(file_sr)
    except ImportError:
        return _read_wav_mono(wav_path)


def _write_mono_f32(wav_path: Path, data, sr: int) -> None:
    try:
        import soundfile as sf

        sf.write(wav_path, data, sr)
    except ImportError:
        _write_wav_mono(wav_path, data, sr)


class VoxCPMSpeakerCache:
    """Caches encoded reference-audio prompts across cues to skip repeated AudioVAE encodes."""

    def __init__(self, model) -> None:
        self.model = model
        self._tts_model = getattr(model, "tts_model", None)
        self._can_prompt_cache = bool(
            self._tts_model is not None
            and callable(getattr(self._tts_model, "build_prompt_cache", None))
            and callable(getattr(self._tts_model, "generate_with_prompt_cache", None))
        )
        self._cache: dict[str, dict] = {}

    def generate(
        self,
        *,
        text: str,
        reference_wav_path: str | None = None,
        cfg_value: float = 2.0,
        inference_timesteps: int = 8,
    ):
        clean_text = re.sub(r"\s+", " ", (text or "").replace("\n", " "))
        if reference_wav_path and self._can_prompt_cache:
            prompt_cache = self._cache.get(reference_wav_path)
            if prompt_cache is None:
                prompt_cache = self._tts_model.build_prompt_cache(
                    reference_wav_path=reference_wav_path,
                )
                self._cache[reference_wav_path] = prompt_cache
            res = self._tts_model.generate_with_prompt_cache(
                target_text=clean_text,
                prompt_cache=prompt_cache,
                min_len=2,
                max_len=4096,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
                retry_badcase=True,
                retry_badcase_max_times=3,
                retry_badcase_ratio_threshold=6.0,
            )
            wav_t = res[0] if isinstance(res, tuple) else res
            return _to_float32_array(wav_t)

        gen_kwargs = {
            "text": text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        }
        if reference_wav_path:
            gen_kwargs["reference_wav_path"] = reference_wav_path
        return _to_float32_array(self.model.generate(**gen_kwargs))


def ensure_deps(need_demucs: bool) -> None:
    pkgs = []
    for mod, pkg in (("voxcpm", "voxcpm"), ("soundfile", "soundfile")):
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
        log(f"[setup] Installing: {', '.join(pkgs)}")
        uv_bin = shutil.which("uv")
        if uv_bin:
            res = subprocess.run([uv_bin, "pip", "install", "--system", *pkgs], check=False)
            if res.returncode == 0:
                return
        subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])


def probe_duration_ms(media_path: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return int(round(float(out) * 1000.0))


def trim_silence(audio, sr: int, threshold: float = 0.008, pad_ms: int = 45):
    import numpy as np

    if audio.size == 0:
        return audio
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    indices = np.where(mask)[0]
    pad = int(sr * (pad_ms / 1000.0))
    start = max(0, int(indices[0]) - pad)
    end = min(audio.shape[0], int(indices[-1]) + pad + 1)
    return audio[start:end]


def _cap_and_fade_audio(data, sr: int, window_ms: int):
    max_samples = int(sr * (window_ms / 1000.0))
    if len(data) <= max_samples or max_samples <= 0:
        return data
    fade = min(int(sr * 0.03), max_samples // 4)
    try:
        import numpy as np

        out = data[:max_samples].copy()
        if fade > 0:
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return out
    except ImportError:
        out = list(data[:max_samples])
        if fade > 0:
            denom = max(1, fade - 1)
            for k in range(fade):
                scale = 1.0 if fade == 1 else (1.0 - (k / denom))
                out[len(out) - fade + k] *= scale
        return out


def _apply_atempo_and_fit(
    src_path: Path,
    wav_out: Path,
    ratio: float,
    window_ms: int,
    sr: int,
):
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_path),
            "-filter:a",
            f"atempo={ratio:.4f}",
            "-ar",
            str(sr),
            "-ac",
            "1",
            str(wav_out),
        ]
    )
    data, _ = _read_mono_f32(wav_out)
    data = _cap_and_fade_audio(data, sr, window_ms)
    _write_mono_f32(wav_out, data, sr)
    return data


def fit_cue_audio_array(
    wav,
    sr: int,
    window_ms: int,
    fit_path: Path,
    raw_path: Path | None = None,
    max_tempo: float = 1.52,
):
    """Fit synthesized float32 array in memory when no atempo speedup is needed."""
    data = _to_float32_array(wav)
    dur_ms = (len(data) / sr) * 1000.0 if sr > 0 else 0.0
    if dur_ms > window_ms and window_ms > 0:
        ratio = min(max_tempo, dur_ms / window_ms)
        if ratio > 1.02:
            src_wav = raw_path if raw_path is not None else fit_path.with_suffix(".raw.wav")
            _write_mono_f32(src_wav, data, sr)
            return _apply_atempo_and_fit(src_wav, fit_path, ratio, window_ms, sr)

    fitted = _cap_and_fade_audio(data, sr, window_ms)
    _write_mono_f32(fit_path, fitted, sr)
    return fitted


def fit_audio_to_window(
    wav_in: Path,
    wav_out: Path,
    window_ms: int,
    sr: int,
    max_tempo: float = 1.52,
) -> None:
    """Speed up mildly if over cue window, then soft-fade/cap to window_ms."""
    data, file_sr = _read_mono_f32(wav_in)
    src_path = wav_in
    if file_sr != sr:
        resampled = wav_out.with_suffix(".sr.wav")
        run_cmd(["ffmpeg", "-y", "-i", str(wav_in), "-ar", str(sr), "-ac", "1", str(resampled)])
        src_path = resampled
        data, file_sr = _read_mono_f32(src_path)

    dur_ms = (len(data) / file_sr) * 1000.0
    if dur_ms > window_ms and window_ms > 0:
        ratio = min(max_tempo, dur_ms / window_ms)
        if ratio > 1.02:
            _apply_atempo_and_fit(src_path, wav_out, ratio, window_ms, sr)
            return

    data = _cap_and_fade_audio(data, sr, window_ms)
    _write_mono_f32(wav_out, data, sr)


def separate_stems(orig_wav: Path, work_dir: Path, chunk_sec: int | None = None) -> tuple[Path, Path]:
    """Split vocals and M&E instrumental bed with Demucs htdemucs (chunked for long movies)."""
    import soundfile as sf

    eff_chunk_sec = chunk_sec if chunk_sec is not None else _default_demucs_chunk_sec()
    with sf.SoundFile(orig_wav) as fh:
        total_sec = len(fh) / fh.samplerate

    demucs_out = work_dir / "demucs_out"
    if total_sec <= eff_chunk_sec + 60:
        log("[audio] Separating vocals and Music+SFX stem with Demucs...")
        run_cmd(
            [
                sys.executable,
                "-m",
                "demucs",
                "--two-stems=vocals",
                "-n",
                "htdemucs",
                "-o",
                str(demucs_out),
                str(orig_wav),
            ]
        )
        stem_dir = demucs_out / "htdemucs" / orig_wav.stem
        no_vocals = stem_dir / "no_vocals.wav"
        vocals = stem_dir / "vocals.wav"
        if not no_vocals.exists() or not vocals.exists():
            raise FileNotFoundError(f"Expected Demucs stems missing in {stem_dir}")
        return no_vocals, vocals

    chunks_dir = work_dir / "demucs_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    log(f"[audio] Long audio ({total_sec / 60:.1f} min): running chunked Demucs ({eff_chunk_sec}s chunks)...")
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(orig_wav),
            "-f",
            "segment",
            "-segment_time",
            str(eff_chunk_sec),
            "-c",
            "copy",
            str(chunks_dir / "chunk_%03d.wav"),
        ]
    )
    chunk_files = sorted(chunks_dir.glob("chunk_*.wav"))
    no_vocal_parts: list[Path] = []
    vocal_parts: list[Path] = []
    for idx, chunk_wav in enumerate(chunk_files, 1):
        stem_dir = demucs_out / "htdemucs" / chunk_wav.stem
        nv = stem_dir / "no_vocals.wav"
        vo = stem_dir / "vocals.wav"
        if not (nv.exists() and vo.exists()):
            log(f"[audio] Demucs chunk {idx}/{len(chunk_files)}...")
            run_cmd(
                [
                    sys.executable,
                    "-m",
                    "demucs",
                    "--two-stems=vocals",
                    "-n",
                    "htdemucs",
                    "-o",
                    str(demucs_out),
                    str(chunk_wav),
                ]
            )
        no_vocal_parts.append(nv)
        vocal_parts.append(vo)

    def _concat_wavs(parts: list[Path], out_wav: Path, list_file: Path) -> Path:
        list_file.write_text(
            "".join(f"file '{p.resolve()}'\n" for p in parts),
            encoding="utf-8",
        )
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                str(out_wav),
            ]
        )
        return out_wav

    merged_no_vocals = _concat_wavs(no_vocal_parts, work_dir / "no_vocals_merged.wav", work_dir / "nv_list.txt")
    merged_vocals = _concat_wavs(vocal_parts, work_dir / "vocals_merged.wav", work_dir / "vo_list.txt")
    return merged_no_vocals, merged_vocals


def compute_dialogue_mute_spans(
    dubbed_spans_ms: list[tuple[int, int]],
    music_lyric_spans_ms: list[tuple[int, int]] | None = None,
    pre_pad_ms: int = 180,
    post_pad_ms: int = 180,
    merge_gap_ms: int = 600,
) -> list[tuple[int, int]]:
    """Compute merged [start_ms, end_ms] intervals where original vocals must stay muted."""
    raw_mute = [
        (max(0, s - pre_pad_ms), max(s, e) + post_pad_ms)
        for s, e in dubbed_spans_ms
        if e > s
    ]
    if not raw_mute:
        return []
    raw_mute.sort()
    merged: list[tuple[int, int]] = [raw_mute[0]]
    for s, e in raw_mute[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_gap_ms:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    # Explicit lyric cues (♪ ...) reopen vocal preservation unless overlapping actual speech.
    if music_lyric_spans_ms:
        carved: list[tuple[int, int]] = merged
        for ms, me in music_lyric_spans_ms:
            if me <= ms:
                continue
            next_carved: list[tuple[int, int]] = []
            for ds, de in carved:
                if me <= ds or ms >= de:
                    next_carved.append((ds, de))
                else:
                    if ms > ds:
                        next_carved.append((ds, ms))
                    if me < de:
                        next_carved.append((me, de))
            carved = next_carved
        merged = carved

    # Restore dubbed speech cores so explicit lyric carving never lets English bleed under Khmer TTS.
    if dubbed_spans_ms and music_lyric_spans_ms:
        combined = sorted(merged + [(max(0, s), max(s, e)) for s, e in dubbed_spans_ms if e > s])
        remerged: list[tuple[int, int]] = [combined[0]]
        for s, e in combined[1:]:
            ps, pe = remerged[-1]
            if s <= pe + 100:
                remerged[-1] = (ps, max(pe, e))
            else:
                remerged.append((s, e))
        merged = remerged

    return merged


def _sample_keep_factor(
    sample_idx: int,
    mute_sample_spans: list[tuple[int, int]],
    fade_samples: int,
) -> float:
    import math

    keep = 1.0
    for ms_s, ms_e in mute_sample_spans:
        if ms_s <= sample_idx < ms_e:
            return 0.0
        if ms_s - fade_samples <= sample_idx < ms_s:
            t = (sample_idx - (ms_s - fade_samples)) / max(1, fade_samples)
            keep = min(keep, 0.5 * (1.0 + math.cos(math.pi * t)))
        elif ms_e <= sample_idx < ms_e + fade_samples:
            t = (sample_idx - ms_e) / max(1, fade_samples)
            keep = min(keep, 0.5 * (1.0 - math.cos(math.pi * t)))
    return keep


def _mix_smart_bed_stdlib(
    orig_src: Path,
    no_vocals_wav: Path,
    out_wav: Path,
    mute_spans: list[tuple[int, int]],
    fade_ms: int,
    orig_rel_gain: float,
) -> Path:
    import array
    import wave

    with wave.open(str(no_vocals_wav), "rb") as nv_w, wave.open(str(orig_src), "rb") as orig_w:
        sr = nv_w.getframerate()
        ch = nv_w.getnchannels()
        sw = nv_w.getsampwidth()
        total_frames = min(nv_w.getnframes(), orig_w.getnframes())
        if orig_w.getframerate() != sr or orig_w.getnchannels() != ch or sw != 2 or orig_w.getsampwidth() != 2:
            raise RuntimeError("Mismatched WAV format in stdlib smart bed mixer")
        fade_samples = max(1, int(sr * (fade_ms / 1000.0)))
        mute_sample_spans = [(int(sr * (s / 1000.0)), int(sr * (e / 1000.0))) for s, e in mute_spans]
        with wave.open(str(out_wav), "wb") as out_w:
            out_w.setnchannels(ch)
            out_w.setsampwidth(2)
            out_w.setframerate(sr)
            offset = 0
            chunk = sr * 10
            while offset < total_frames:
                n = min(chunk, total_frames - offset)
                nv_arr = array.array("h")
                nv_arr.frombytes(nv_w.readframes(n))
                orig_arr = array.array("h")
                orig_arr.frombytes(orig_w.readframes(n))
                out_arr = array.array("h", [0] * (n * ch))
                for f in range(n):
                    keep = _sample_keep_factor(offset + f, mute_sample_spans, fade_samples)
                    inv = 1.0 - keep
                    base = f * ch
                    for c_i in range(ch):
                        val = inv * nv_arr[base + c_i] + keep * (orig_arr[base + c_i] * orig_rel_gain)
                        iv = int(round(val))
                        out_arr[base + c_i] = 32767 if iv > 32767 else (-32768 if iv < -32768 else iv)
                out_w.writeframes(out_arr.tobytes())
                offset += n
    return out_wav


def build_smart_bed_wav(
    orig_wav: Path,
    no_vocals_wav: Path,
    dubbed_spans_ms: list[tuple[int, int]],
    out_wav: Path,
    music_lyric_spans_ms: list[tuple[int, int]] | None = None,
    bed_gain: float = 1.30,
    fade_ms: int = 250,
    work_dir: Path | None = None,
) -> Path:
    """Keep pure Demucs M&E under Khmer speech, and preserve original singing/vocals in songs."""
    mute_spans = compute_dialogue_mute_spans(
        dubbed_spans_ms, music_lyric_spans_ms=music_lyric_spans_ms
    )
    if not mute_spans:
        return orig_wav

    orig_rel_gain = min(1.0, 1.0 / max(float(bed_gain), 0.25))
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return _mix_smart_bed_stdlib(
            orig_wav, no_vocals_wav, out_wav, mute_spans, fade_ms, orig_rel_gain
        )

    with sf.SoundFile(no_vocals_wav) as nv_info:
        sr = nv_info.samplerate
        ch = nv_info.channels

    orig_src = orig_wav
    temp_aligned: Path | None = None
    with sf.SoundFile(orig_wav) as orig_info:
        if orig_info.samplerate != sr or orig_info.channels != ch:
            temp_aligned = (work_dir or out_wav.parent) / "_orig_aligned_bed.wav"
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(orig_wav),
                    "-ar",
                    str(sr),
                    "-ac",
                    str(ch),
                    str(temp_aligned),
                ]
            )
            orig_src = temp_aligned

    fade_samples = max(1, int(sr * (fade_ms / 1000.0)))
    mute_sample_spans = [(int(sr * (s / 1000.0)), int(sr * (e / 1000.0))) for s, e in mute_spans]

    chunk_frames = sr * 10
    try:
        with (
            sf.SoundFile(no_vocals_wav) as nv_fh,
            sf.SoundFile(orig_src) as orig_fh,
            sf.SoundFile(out_wav, "w", samplerate=sr, channels=ch, subtype="PCM_16") as out_fh,
        ):
            total_frames = min(len(nv_fh), len(orig_fh))
            offset = 0
            span_idx = 0
            while offset < total_frames:
                n = min(chunk_frames, total_frames - offset)
                nv_chunk = nv_fh.read(n, dtype="float32", always_2d=True)
                orig_chunk = orig_fh.read(n, dtype="float32", always_2d=True)
                keep_orig = np.ones(n, dtype=np.float32)

                while span_idx < len(mute_sample_spans) and mute_sample_spans[span_idx][1] + fade_samples <= offset:
                    span_idx += 1

                j = span_idx
                while j < len(mute_sample_spans):
                    ms_s, ms_e = mute_sample_spans[j]
                    if ms_s - fade_samples >= offset + n:
                        break
                    # Inside [ms_s, ms_e]: 0.0 (pure no_vocals). Fade out/in across fade_samples edges.
                    core_lo = max(0, ms_s - offset)
                    core_hi = min(n, ms_e - offset)
                    if core_hi > core_lo:
                        keep_orig[core_lo:core_hi] = 0.0

                    fi_lo = max(0, (ms_s - fade_samples) - offset)
                    fi_hi = min(n, ms_s - offset)
                    if fi_hi > fi_lo:
                        idx_arr = np.arange(fi_lo, fi_hi, dtype=np.float32) + offset
                        t = np.clip((idx_arr - (ms_s - fade_samples)) / fade_samples, 0.0, 1.0)
                        keep_orig[fi_lo:fi_hi] = np.minimum(
                            keep_orig[fi_lo:fi_hi], 0.5 * (1.0 + np.cos(np.pi * t))
                        )

                    fo_lo = max(0, ms_e - offset)
                    fo_hi = min(n, (ms_e + fade_samples) - offset)
                    if fo_hi > fo_lo:
                        idx_arr = np.arange(fo_lo, fo_hi, dtype=np.float32) + offset
                        t = np.clip((idx_arr - ms_e) / fade_samples, 0.0, 1.0)
                        keep_orig[fo_lo:fo_hi] = np.minimum(
                            keep_orig[fo_lo:fo_hi], 0.5 * (1.0 - np.cos(np.pi * t))
                        )
                    j += 1

                mask = keep_orig[:, None]
                mixed = (1.0 - mask) * nv_chunk + mask * (orig_chunk * orig_rel_gain)
                out_fh.write(np.clip(mixed, -0.99, 0.99))
                offset += n
    finally:
        if temp_aligned is not None and temp_aligned.exists():
            temp_aligned.unlink(missing_ok=True)
    return out_wav


def build_cue_references(
    vocals_wav: Path,
    cues: list,
    refs_dir: Path,
    min_ms: int = 1200,
    max_ms: int = 9000,
    min_rms: float = 0.012,
) -> dict[int, str]:
    """Extract clean per-cue speaker reference clips by seeking vocals.wav safely."""
    import numpy as np
    import soundfile as sf

    refs_dir.mkdir(parents=True, exist_ok=True)
    per_cue: dict[int, str] = {}
    ref_times: list[tuple[int, str]] = []

    with sf.SoundFile(vocals_wav) as fh:
        v_sr = fh.samplerate
        total_frames = len(fh)
        for cue in cues:
            if is_passthrough_vocal_cue(cue.text) or cue.duration_ms < min_ms:
                continue
            start_idx = max(0, int(v_sr * (cue.start_ms / 1000.0)))
            end_idx = min(total_frames, int(v_sr * (min(cue.end_ms, cue.start_ms + max_ms) / 1000.0)))
            frames = end_idx - start_idx
            if frames < int(v_sr * (min_ms / 1000.0)):
                continue
            fh.seek(start_idx)
            clip = fh.read(frames, dtype="float32")
            if clip.ndim > 1:
                clip = clip.mean(axis=1)
            rms = float(np.sqrt(np.mean(clip**2)))
            if rms < min_rms:
                continue

            ref_path = refs_dir / f"ref_{cue.index:04d}.wav"
            sf.write(ref_path, clip, v_sr)
            per_cue[cue.index] = str(ref_path)
            ref_times.append((int(cue.start_ms), str(ref_path)))

    if ref_times:
        for cue in cues:
            if cue.index not in per_cue and not is_passthrough_vocal_cue(cue.text):
                per_cue[cue.index] = min(ref_times, key=lambda it: abs(it[0] - int(cue.start_ms)))[1]
    log(f"[clone] Prepared {len(set(per_cue.values()))} vocal reference slice(s) covering {len(per_cue)}/{len(cues)} cues")
    return per_cue


def restore_drive_cache(drive_tar: Path, local_cache: Path) -> bool:
    """Restore HuggingFace cache tarball from Google Drive to fast local disk."""
    if not drive_tar.exists() or drive_tar.stat().st_size == 0:
        return False
    local_cache.mkdir(parents=True, exist_ok=True)
    log(f"[cache] Restoring HF cache from {drive_tar}...")
    res = subprocess.run(["tar", "-xf", str(drive_tar), "-C", str(local_cache)])
    if res.returncode != 0:
        log("[cache] Warning: corrupt Drive cache tar; will re-download cleanly.")
        return False
    return True


def save_drive_cache(drive_tar: Path, local_cache: Path) -> None:
    """Atomically archive local HuggingFace cache to Google Drive without FUSE symlinks."""
    if not local_cache.exists():
        return
    drive_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = drive_tar.with_suffix(".tar.tmp")
    log(f"[cache] Saving HF cache archive to {drive_tar}...")
    subprocess.check_call(["tar", "-cf", str(tmp_tar), "-C", str(local_cache), "."])
    tmp_tar.replace(drive_tar)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dub video using Khmer SRT + VoxCPM2")
    parser.add_argument("--video", required=True, help="Input video file or URL")
    parser.add_argument("--srt", required=True, help="Input Khmer SRT/VTT file")
    parser.add_argument("--output", required=True, help="Output dubbed video/audio path")
    parser.add_argument("--model", default="ravuthz/VoxCPM2-khmer")
    parser.add_argument("--style", default="Warm, clear movie dubbing voice, natural pace")
    parser.add_argument("--reference-wav", default=None)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--separate", action="store_true", help="Use Demucs for M&E bed")
    parser.add_argument("--auto-clone", action="store_true", help="Clone actor voice per cue from separated vocals")
    parser.add_argument("--cast-diarize", action="store_true", help="Diarize speakers and lock native Khmer cast voices")
    parser.add_argument("--cast-plan", default=None, help="Pre-tagged JSON cast plan from LLM tagger")
    parser.add_argument("--clone-actors", action="store_true", help="Clone each LLM-tagged character's voice from clean composite original vocals")
    parser.add_argument("--voice-profile", default="human", help="Preferred voice bank source_kind: human or animation")
    parser.add_argument("--actor-clips-audio", default=None, help="Optional pre-sliced cross-shard solo clips audio file")
    parser.add_argument("--actor-clips-meta", default=None, help="Optional JSON index for --actor-clips-audio")
    parser.add_argument("--bed-volume", type=float, default=None, help="Background M&E volume (default: 1.30 with --separate, 0.38 without)")
    parser.add_argument("--optimize", dest="optimize", action="store_true", default=None)
    parser.add_argument("--no-optimize", dest="optimize", action="store_false")
    parser.add_argument("--audio-lang", default="eng", help="Preferred source audio language tag")
    parser.add_argument("--max-seconds", type=float, default=None, help="Limit cues to first N seconds")
    parser.add_argument("--resume", action="store_true", help="Reuse cached cue WAVs in work-dir")
    parser.add_argument("--work-dir", default="/content/autodub_work")
    args = parser.parse_args()

    drive_root = Path("/content/drive/MyDrive/autodub_cache")
    drive_mounted = Path("/content/drive/MyDrive").exists()
    drive_tar = drive_root / "hf_cache.tar"
    local_hf = Path("/root/.cache/huggingface")
    os.environ["HF_HOME"] = str(local_hf)
    restored_from_drive = False
    if drive_mounted:
        broken_dir = drive_root / "hf"
        if broken_dir.exists():
            import shutil
            shutil.rmtree(broken_dir, ignore_errors=True)
        restored_from_drive = restore_drive_cache(drive_tar, local_hf)

    need_demucs = args.separate or args.auto_clone or args.cast_diarize or args.clone_actors
    ensure_deps(need_demucs=need_demucs)

    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    work_dir = Path(args.work_dir)
    cues_dir = work_dir / "cues"
    cues_dir.mkdir(parents=True, exist_ok=True)

    if args.video.startswith(("http://", "https://")):
        local_vid = work_dir / "source_video"
        log("[video] Downloading remote video URL onto Colab disk (resumable)...")
        run_cmd(
            [
                "curl",
                "-fSL",
                "-C",
                "-",
                "--retry",
                "8",
                "--retry-delay",
                "3",
                "--retry-all-errors",
                "-o",
                str(local_vid),
                args.video,
            ]
        )
        video_input = str(local_vid)
    else:
        video_input = args.video

    cast_plan = json.loads(Path(args.cast_plan).read_text(encoding="utf-8")) if args.cast_plan else None
    if cast_plan:
        cues = [SubtitleCue(**item) for item in cast_plan["cues"]]
    else:
        cues = load_subtitles(args.srt)
        if args.max_seconds is not None:
            cutoff_ms = int(args.max_seconds * 1000)
            cues = [c for c in cues if c.start_ms < cutoff_ms]
        if args.cast_diarize:
            cues = split_dual_speaker_cues(cues)
    if not cues:
        raise ValueError(f"No subtitle cues found in {args.srt}")
    windows = compute_cue_windows(cues)
    log(f"[srt] Loaded {len(cues)} cues")

    orig_wav = work_dir / "orig_audio.wav"
    if not (args.resume and orig_wav.exists() and orig_wav.stat().st_size > 0):
        audio_map = select_audio_map(video_input, args.audio_lang)
        log(f"[audio] Extracting original audio ({audio_map}, lang={args.audio_lang})...")
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_input,
                "-map",
                audio_map,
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
    total_ms = probe_duration_ms(Path(video_input) if Path(video_input).exists() else orig_wav)
    if need_demucs:
        no_vocals_wav, vocals_wav = separate_stems(orig_wav, work_dir)
        bed_wav = no_vocals_wav if args.separate else orig_wav
    else:
        vocals_wav = None
        bed_wav = orig_wav

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cue_speakers: list[str] = []
    cue_deliveries: list[str] = []
    spk_to_arch: dict[str, str] = {}
    cue_refs: dict[int, str] = {}
    if cast_plan:
        cue_speakers = cast_plan["speakers"]
        cue_deliveries = cast_plan.get("deliveries") or ["normal"] * len(cues)
        spk_to_arch = cast_plan["speaker_to_archetype"]
        ac_voc: Path | None = None
        ac_no_voc: Path | None = None
        ac_meta: list[dict] | None = None
        if (
            args.actor_clips_audio
            and Path(args.actor_clips_audio).is_file()
            and args.actor_clips_meta
            and Path(args.actor_clips_meta).is_file()
        ):
            ac_orig_wav = work_dir / "actor_clips_orig.wav"
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    args.actor_clips_audio,
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(ac_orig_wav),
                ]
            )
            ac_no_voc, ac_voc = separate_stems(ac_orig_wav, work_dir / "actor_demucs")
            ac_meta = json.loads(Path(args.actor_clips_meta).read_text(encoding="utf-8"))
        if vocals_wav is not None or ac_voc is not None:
            cue_speakers, spk_to_arch = resolve_voices_from_original_audio(
                cues=cues,
                cue_speakers=cue_speakers,
                spk_to_arch=spk_to_arch,
                vocals_wav=vocals_wav,
                no_vocals_wav=no_vocals_wav if need_demucs else None,
                work_dir=work_dir,
                locked_speakers=cast_plan.get("locked_speakers"),
                speaker_ages=cast_plan.get("speaker_ages"),
                clone_actors=bool(args.clone_actors),
                voice_profile=str(args.voice_profile or "human"),
                actor_clips_vocals=ac_voc,
                actor_clips_no_vocals=ac_no_voc,
                actor_clips_meta=ac_meta,
            )
        windows = compute_cue_windows(cues, speakers=cue_speakers)
        log(f"[cast] Loaded LLM cast plan ({len(spk_to_arch)} speakers): {spk_to_arch}")
    elif args.cast_diarize and vocals_wav is not None:
        cues_json = work_dir / "cues_for_diarize.json"
        diarize_out = work_dir / "diarize_result.json"
        cues_json.write_text(
            json.dumps([asdict(c) for c in cues], ensure_ascii=False),
            encoding="utf-8",
        )
        run_cmd(
            [
                sys.executable,
                str(WORK_DIR / "diarizer.py"),
                "--vocals",
                str(vocals_wav),
                "--cues-json",
                str(cues_json),
                "--out-json",
                str(diarize_out),
                "--device",
                device,
            ]
        )
        diarized = json.loads(diarize_out.read_text(encoding="utf-8"))
        cue_speakers = diarized["speakers"]
        spk_to_arch = diarized["speaker_to_archetype"]
        log(f"[diarize] Speaker map: {spk_to_arch}")
        cues, cue_speakers, cue_deliveries = merge_speaker_cues(cues, cue_speakers)
        windows = compute_cue_windows(cues, speakers=cue_speakers)
        log(f"[srt] After same-speaker clause merging: {len(cues)} cues")
    elif args.auto_clone and vocals_wav is not None:
        cue_refs = build_cue_references(vocals_wav, cues, work_dir / "refs")

    accel = configure_cuda_acceleration(torch, optimize_arg=args.optimize)
    use_optimize = bool(accel["optimize"])
    log(
        f"[tts] CUDA acceleration: {accel['name']} "
        f"(cc {accel['major']}.{accel['minor']}, vram={accel['vram_gb']:.1f}GB, "
        f"tf32={'on' if accel['tf32'] else 'off'}, optimize={use_optimize})"
    )
    log(f"[tts] Loading {args.model} on {device} (optimize={use_optimize})...")
    t0 = time.perf_counter()
    try:
        model = VoxCPM.from_pretrained(
            args.model,
            load_denoiser=False,
            device=device,
            optimize=use_optimize,
        )
    except Exception as exc:
        if not use_optimize:
            raise
        log(f"[tts] Warning: torch.compile optimize=True failed ({exc}); retrying with optimize=False...")
        use_optimize = False
        model = VoxCPM.from_pretrained(
            args.model,
            load_denoiser=False,
            device=device,
            optimize=False,
        )
    tts_cache = VoxCPMSpeakerCache(model)
    sr = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)
    log(f"[tts] Loaded in {time.perf_counter() - t0:.1f}s @ {sr} Hz")
    if drive_mounted and not restored_from_drive:
        save_drive_cache(drive_tar, local_hf)

    cast_bank: dict[tuple[str, str], tuple[str, str]] = {}
    if (cast_plan or args.cast_diarize) and spk_to_arch:
        cast_requests = {
            (
                spk_to_arch[cue_speakers[i]],
                cue_deliveries[i] if i < len(cue_deliveries) else "normal",
            )
            for i in range(len(cue_speakers))
            if cue_speakers[i] in spk_to_arch
            and not str(spk_to_arch[cue_speakers[i]]).startswith("ref:")
        }
        if cast_requests:
            cast_bank = build_khmer_cast_bank(
                model, sr, cast_requests, work_dir / "cast", trim_silence
            )

    timeline = np.zeros(int(sr * (total_ms / 1000.0)) + sr, dtype=np.float32)
    dubbed_spans_ms: list[tuple[int, int]] = []
    music_lyric_spans_ms: list[tuple[int, int]] = []

    t_synth_start = time.perf_counter()
    for idx, (cue, window_ms) in enumerate(zip(cues, windows)):
        if is_passthrough_vocal_cue(cue.text):
            music_lyric_spans_ms.append((cue.start_ms, cue.end_ms))
            continue
        raw_path = cues_dir / f"cue_{cue.index:04d}_raw.wav"
        fit_path = cues_dir / f"cue_{cue.index:04d}_fit.wav"
        if not (args.resume and fit_path.exists() and fit_path.stat().st_size > 0):
            spoken = normalize_khmer_for_tts(cue.text)
            if not spoken:
                continue
            using_cast = bool((cast_plan or args.cast_diarize) and spk_to_arch and idx < len(cue_speakers))
            if using_cast:
                arch = spk_to_arch[cue_speakers[idx]]
                deliv = cue_deliveries[idx] if idx < len(cue_deliveries) else "normal"
                if arch.startswith("ref:"):
                    p_wav = arch[4:]
                else:
                    p_wav, _p_text = cast_bank.get((arch, deliv)) or cast_bank[(arch, "normal")]
                gen_text = spoken
                gen_ref = p_wav
            else:
                arch = ""
                ref_wav = args.reference_wav or cue_refs.get(cue.index)
                gen_text = f"({args.style}) {spoken}" if args.style and not ref_wav else spoken
                gen_ref = ref_wav

            wav = tts_cache.generate(
                text=gen_text,
                reference_wav_path=gen_ref,
                cfg_value=args.cfg,
                inference_timesteps=args.steps,
            )
            wav = trim_silence(wav, sr)
            if using_cast and arch and not arch.startswith("ref:") and len(wav) >= int(sr * 0.4):
                cue_f0 = estimate_voice_f0(wav, sr)
                if is_cue_f0_out_of_gender(arch, cue_f0):
                    retry_wav = trim_silence(
                        tts_cache.generate(
                            text=gen_text,
                            reference_wav_path=gen_ref,
                            cfg_value=min(3.0, float(args.cfg) + 0.4),
                            inference_timesteps=args.steps,
                        ),
                        sr,
                    )
                    retry_f0 = estimate_voice_f0(retry_wav, sr)
                    wav, chosen_f0 = select_better_take(arch, wav, cue_f0, retry_wav, retry_f0)
                    log(
                        f"[tts] Cue #{cue.index} ({arch}) F0={cue_f0:.0f} Hz drifted; "
                        f"retried -> {f'{chosen_f0:.0f} Hz' if chosen_f0 else 'unvoiced'}"
                    )
            fitted = fit_cue_audio_array(
                wav,
                sr=sr,
                window_ms=window_ms,
                fit_path=fit_path,
                raw_path=raw_path,
            )
        else:
            fitted, _ = sf.read(fit_path, dtype="float32")
        deliv_now = cue_deliveries[idx] if idx < len(cue_deliveries) else "normal"
        if deliv_now == "urgent":
            fitted = np.clip(fitted * 1.14, -0.98, 0.98)
        elif deliv_now == "soft":
            fitted = fitted * 0.86
        start_sample = int(sr * (cue.start_ms / 1000.0))
        end_sample = min(len(timeline), start_sample + len(fitted))
        if end_sample > start_sample:
            timeline[start_sample:end_sample] += fitted[: end_sample - start_sample]
            placed_end_ms = int((end_sample / sr) * 1000.0)
            dubbed_spans_ms.append((cue.start_ms, max(cue.end_ms, placed_end_ms)))

        if (idx + 1) % 5 == 0 or idx + 1 == len(cues):
            elapsed = time.perf_counter() - t_synth_start
            rate = (idx + 1) / max(elapsed, 1e-6)
            eta_min = ((len(cues) - (idx + 1)) / max(rate, 1e-6)) / 60.0
            log(f"[tts] Synthesized {idx + 1}/{len(cues)} cues ({elapsed / 60:.1f}m elapsed, ~{eta_min:.1f}m left)")

    peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
    if peak > 0.95:
        timeline = timeline * (0.95 / peak)

    dub_voice_wav = work_dir / "khmer_voice_timeline.wav"
    sf.write(dub_voice_wav, timeline[: int(sr * (total_ms / 1000.0))], sr)

    bed_gain = args.bed_volume if args.bed_volume is not None else (1.30 if args.separate else 0.38)
    if args.separate and no_vocals_wav is not None and dubbed_spans_ms:
        log(
            f"[mux] Preserving singing/song vocals outside {len(dubbed_spans_ms)} dubbed cues "
            f"({len(music_lyric_spans_ms)} lyric cues)..."
        )
        bed_wav = build_smart_bed_wav(
            orig_wav=orig_wav,
            no_vocals_wav=no_vocals_wav,
            dubbed_spans_ms=dubbed_spans_ms,
            out_wav=work_dir / "smart_bed.wav",
            music_lyric_spans_ms=music_lyric_spans_ms,
            bed_gain=bed_gain,
            work_dir=work_dir,
        )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"[mux] Sidechain-ducking & mixing voice + bed (bed_gain={bed_gain:.2f}) -> {out_path}")

    filter_complex = (
        f"[1:a]volume={bed_gain:.2f}[bed_raw];"
        f"[2:a]aformat=channel_layouts=stereo,volume=1.05,asplit=2[vox][vox_sc];"
        f"[bed_raw][vox_sc]sidechaincompress=threshold=0.06:ratio=2.2:attack=25:release=250[bed_ducked];"
        f"[bed_ducked][vox]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95[aout]"
    )

    if out_path.suffix.lower() in {".mka", ".aac", ".mp3", ".wav"}:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_input,
                "-i",
                str(bed_wav),
                "-i",
                str(dub_voice_wav),
                "-filter_complex",
                filter_complex,
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(out_path),
            ]
        )
    else:
        src_codec = probe_video_codec(video_input)
        is_mp4 = out_path.suffix.lower() == ".mp4"
        if is_mp4 and src_codec not in {"h264", ""}:
            has_nvenc = torch.cuda.is_available() and "h264_nvenc" in subprocess.check_output(
                ["ffmpeg", "-hide_banner", "-encoders"], text=True
            )
            v_args = (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-pix_fmt", "yuv420p"]
                if has_nvenc
                else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"]
            )
        else:
            v_args = ["-c:v", "copy"]

        trim_args = ["-t", str(args.max_seconds)] if args.max_seconds is not None else []
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_input,
            "-i",
            str(bed_wav),
            "-i",
            str(dub_voice_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            *trim_args,
            *v_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ]
        if is_mp4:
            mux_cmd.extend(["-movflags", "+faststart"])
        mux_cmd.append(str(out_path))
        run_cmd(mux_cmd)
    log(f"[done] Output written to {out_path}")


if __name__ == "__main__":
    main()
