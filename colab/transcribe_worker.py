"""Colab T4 ASR + Acoustic Diarization worker: transcribes vocals to timestamped SRT + speaker clusters."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from diarizer import diarize_and_classify_cues
from srt_utils import SubtitleCue


def log(msg: str) -> None:
    print(msg, flush=True)


def _format_srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def write_srt(cues: list[SubtitleCue], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"{idx}\n{_format_srt_ts(c.start_ms)} --> {_format_srt_ts(c.end_ms)}\n{c.text}\n"
        for idx, c in enumerate(cues, 1)
    ]
    out_path.write_text("\n".join(blocks), encoding="utf-8")


def split_whisper_segments_to_cues(
    segments: list,
    max_chars: int = 84,
    pause_split_s: float = 0.35,
) -> list[SubtitleCue]:
    """Convert Whisper segments with optional word timestamps into clean conversational SubtitleCues."""
    cues: list[SubtitleCue] = []

    def _add(start_s: float, end_s: float, txt: str) -> None:
        clean = re.sub(r"\s+", " ", txt).strip()
        if not clean:
            return
        s_ms = max(0, int(round(start_s * 1000.0)))
        e_ms = max(s_ms + 250, int(round(end_s * 1000.0)))
        cues.append(SubtitleCue(index=len(cues) + 1, start_ms=s_ms, end_ms=e_ms, text=clean))

    for seg in segments:
        words = seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
        seg_start = float(seg["start"] if isinstance(seg, dict) else seg.start)
        seg_end = float(seg["end"] if isinstance(seg, dict) else seg.end)
        seg_text = str(seg["text"] if isinstance(seg, dict) else seg.text or "").strip()
        if not seg_text:
            continue

        if not words:
            _add(seg_start, seg_end, seg_text)
            continue

        cur_words: list[str] = []
        cur_start: float | None = None
        prev_end: float | None = None

        for w in words:
            w_txt = str(w.get("word") if isinstance(w, dict) else getattr(w, "word", "") or "")
            w_start = float(w["start"] if isinstance(w, dict) else w.start)
            w_end = float(w["end"] if isinstance(w, dict) else w.end)
            if not w_txt.strip():
                continue

            if cur_start is None:
                cur_start = w_start
            gap = (w_start - prev_end) if prev_end is not None else 0.0
            joined_len = sum(len(x) for x in cur_words) + len(w_txt)
            prev_ended_sentence = bool(cur_words and cur_words[-1].rstrip().endswith((".", "?", "!", "…")))
            if cur_words and (
                prev_ended_sentence
                or gap >= pause_split_s
                or joined_len > max_chars
            ):
                _add(cur_start, prev_end if prev_end is not None else w_start, "".join(cur_words))
                cur_words = [w_txt.lstrip()]
                cur_start = w_start
            else:
                cur_words.append(w_txt)
            prev_end = w_end

        if cur_words and cur_start is not None:
            _add(cur_start, prev_end if prev_end is not None else seg_end, "".join(cur_words))

    return cues


def ensure_asr_deps(need_demucs: bool) -> None:
    pkgs = []
    for mod, pkg in (
        ("faster_whisper", "faster-whisper"),
        ("soundfile", "soundfile"),
        ("sklearn", "scikit-learn"),
        ("librosa", "librosa"),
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
        log(f"[asr-setup] Installing: {', '.join(pkgs)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])


def load_whisper_audio_16k(audio_path: Path, work_dir: Path):
    """Decode audio via ffmpeg + soundfile to 16kHz mono float32 numpy so faster-whisper skips PyAV decode_audio."""
    import numpy as np
    import soundfile as sf
    from media_utils import run_cmd

    wav_16k = work_dir / f"{audio_path.stem}_16k.wav"
    if not wav_16k.exists() or wav_16k.stat().st_size == 0:
        log("[asr] Resampling vocals to 16kHz mono WAV for Whisper...")
        run_cmd(["ffmpeg", "-y", "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_16k)])

    audio, _sr = sf.read(str(wav_16k), dtype="float32")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe vocals with Whisper + WavLM diarization")
    parser.add_argument("--audio", required=True, help="Input audio/video file")
    parser.add_argument("--out-srt", required=True, help="Output English SRT file")
    parser.add_argument("--out-diarize", required=True, help="Output acoustic speaker metadata JSON")
    parser.add_argument("--model", default="large-v3-turbo", help="faster-whisper model name")
    parser.add_argument("--language", default="en", help="Source spoken language code")
    parser.add_argument("--prompt", default="", help="Initial prompt seeded with title and character names")
    parser.add_argument("--separate", action="store_true", help="Run Demucs vocal isolation before Whisper/WavLM")
    parser.add_argument("--work-dir", default="/content/autodub/asr_work")
    args = parser.parse_args()

    ensure_asr_deps(args.separate)

    import torch
    from faster_whisper import WhisperModel
    from dub_worker import probe_duration_ms, separate_stems
    from media_utils import run_cmd

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(args.audio)
    orig_wav = work_dir / "asr_orig.wav"
    if not orig_wav.exists() or orig_wav.stat().st_size == 0:
        log("[asr] Converting input audio to 48kHz WAV...")
        run_cmd(["ffmpeg", "-y", "-i", str(src_path), "-vn", "-ar", "48000", "-ac", "2", str(orig_wav)])

    total_ms = probe_duration_ms(orig_wav)
    vocals_wav = orig_wav
    if args.separate:
        _nv, v_wav = separate_stems(orig_wav, work_dir)
        vocals_wav = v_wav

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    model = None
    chosen_model = args.model
    for cand in dict.fromkeys([args.model, "large-v3-turbo", "distil-large-v3", "medium"]):
        try:
            log(f"[asr] Loading Whisper '{cand}' on {device} ({compute_type})...")
            model = WhisperModel(cand, device=device, compute_type=compute_type)
            chosen_model = cand
            break
        except Exception as exc:
            log(f"[asr] Model '{cand}' failed ({exc}); trying fallback...")
    if model is None:
        raise RuntimeError("No faster-whisper model could be loaded")

    t0 = time.perf_counter()
    audio_16k = load_whisper_audio_16k(vocals_wav, work_dir)
    raw_segments = []
    last_log_min = -1
    seg_iter, info = model.transcribe(
        audio_16k,
        language=(args.language or None),
        initial_prompt=(args.prompt or None),
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=True,
    )
    dur_min = max(0.1, (getattr(info, "duration", 0.0) or (total_ms / 1000.0)) / 60.0)
    for seg in seg_iter:
        raw_segments.append(seg)
        cur_min = int(float(getattr(seg, "end", 0.0)) // 60)
        if cur_min >= last_log_min + 5:
            last_log_min = cur_min
            log(f"[asr] Transcribed {cur_min:.0f}m / {dur_min:.1f}m ({len(raw_segments)} segments)")

    cues = split_whisper_segments_to_cues(raw_segments)
    log(
        f"[asr] Built {len(cues)} cues via '{chosen_model}' in {(time.perf_counter() - t0) / 60:.1f}m"
    )

    out_srt = Path(args.out_srt)
    write_srt(cues, out_srt)

    cue_speakers = ["SPK_0"] * len(cues)
    spk_to_arch = {"SPK_0": "male_adult"}
    if cues:
        try:
            cue_speakers, spk_to_arch = diarize_and_classify_cues(vocals_wav, cues, device=device)
            log(f"[asr-diarize] Acoustic clusters ({len(spk_to_arch)}): {spk_to_arch}")
        except Exception as exc:
            log(f"[asr-diarize] Acoustic clustering skipped ({exc}); using text cast only.")

    out_diarize = Path(args.out_diarize)
    out_diarize.parent.mkdir(parents=True, exist_ok=True)
    out_diarize.write_text(
        json.dumps(
            {
                "cues": [asdict(c) for c in cues],
                "speakers": cue_speakers,
                "speaker_to_archetype": spk_to_arch,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    log(f"[asr] Done -> {out_srt} & {out_diarize}")


if __name__ == "__main__":
    main()
