"""Colab T4 ASR + Acoustic Diarization worker: transcribes vocals to timestamped SRT + speaker clusters."""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import sys
import time
import zlib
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


_NONVERBAL_FILLERS = frozenset(
    {
        "oh",
        "ah",
        "ha",
        "ho",
        "uh",
        "um",
        "hm",
        "hmm",
        "mm",
        "eh",
        "ooh",
        "aah",
        "whoa",
        "mwah",
        "ugh",
        "oof",
    }
)
_CONSECUTIVE_REPEAT_RE = re.compile(r"\b([A-Za-z']+)(?:[\s,!?.…-]+\1\b){3,}", flags=re.IGNORECASE)


def _collapse_repeated_clauses(text: str) -> str:
    """Collapse back-to-back repeated sentence/clause loops emitted by Whisper."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?…])\s+", text) if p.strip()]
    if len(parts) <= 1:
        return text

    def _norm(s: str) -> str:
        return " ".join(re.findall(r"[a-z0-9']+", s.lower()))

    kept: list[str] = []
    run_count = 0
    prev_norm = ""
    for p in parts:
        pn = _norm(p)
        if not pn:
            continue
        if pn == prev_norm:
            run_count += 1
            # Collapse consecutive long (>=3 word) repeats immediately and any 3+ identical repeats
            if len(pn.split()) >= 3 or run_count >= 2:
                continue
        else:
            # Also handle "Lead in, clause X. Clause X." where previous sentence ended with this exact clause
            if kept and len(pn.split()) >= 3:
                prev_tail = _norm(kept[-1])
                if prev_tail.endswith(" " + pn):
                    prev_norm = pn
                    run_count = 1
                    continue
            prev_norm = pn
            run_count = 1
        kept.append(p)
    return " ".join(kept) if kept else text


def clean_whisper_hallucination(text: str) -> str:
    """Suppress Whisper repetition loops and pure non-verbal vocalization hallucinations."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return ""

    raw_bytes = clean.encode("utf-8")
    if len(raw_bytes) >= 40 and (len(raw_bytes) / max(1, len(zlib.compress(raw_bytes)))) > 2.4:
        collapsed = _collapse_repeated_clauses(_CONSECUTIVE_REPEAT_RE.sub(r"\1", clean)).strip()
        cb = collapsed.encode("utf-8")
        if not collapsed or (len(cb) >= 40 and (len(cb) / max(1, len(zlib.compress(cb)))) > 2.4):
            return ""
        clean = collapsed
    else:
        clean = _collapse_repeated_clauses(_CONSECUTIVE_REPEAT_RE.sub(r"\1", clean)).strip()

    if re.search(r"\buh[\s-]+oh\b", clean, flags=re.IGNORECASE):
        return clean

    words = re.findall(r"[a-z0-9']+", clean.lower())
    if not words:
        return ""
    if all(w in _NONVERBAL_FILLERS for w in words):
        return ""
    if len(words) >= 6 and (len(set(words)) / len(words)) < 0.25:
        return ""
    return clean


def split_whisper_segments_to_cues(
    segments: list,
    max_chars: int = 84,
    pause_split_s: float = 0.35,
) -> list[SubtitleCue]:
    """Convert Whisper segments with optional word timestamps into clean conversational SubtitleCues."""
    cues: list[SubtitleCue] = []

    def _add(start_s: float, end_s: float, txt: str) -> None:
        clean = clean_whisper_hallucination(txt)
        if not clean:
            return
        s_ms = max(0, int(round(start_s * 1000.0)))
        e_ms = max(s_ms + 250, int(round(end_s * 1000.0)))
        if cues:
            prev = cues[-1]
            prev_norm = " ".join(re.findall(r"[a-z0-9']+", prev.text.lower()))
            cur_norm = " ".join(re.findall(r"[a-z0-9']+", clean.lower()))
            if cur_norm and cur_norm == prev_norm and (s_ms - prev.end_ms) <= 400:
                cues[-1] = SubtitleCue(
                    index=prev.index,
                    start_ms=prev.start_ms,
                    end_ms=max(prev.end_ms, e_ms),
                    text=prev.text,
                )
                return
            if s_ms < prev.end_ms:
                s_ms = prev.end_ms
                e_ms = max(s_ms + 250, e_ms)
        cues.append(SubtitleCue(index=len(cues) + 1, start_ms=s_ms, end_ms=e_ms, text=clean))

    for seg in segments:
        words = seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
        seg_start = float(seg["start"] if isinstance(seg, dict) else seg.start)
        seg_end = float(seg["end"] if isinstance(seg, dict) else seg.end)
        seg_text = str(seg["text"] if isinstance(seg, dict) else seg.text or "").strip()
        if not seg_text:
            continue

        if not words:
            seg_text = clean_whisper_hallucination(seg_text)
            if not seg_text:
                continue
            span = max(0.25, seg_end - seg_start)
            if (
                len(seg_text) > max_chars
                and span >= 1.2
                and re.search(r"[.?!…]\s+", seg_text)
            ):
                parts = [p.strip() for p in re.split(r"(?<=[.?!…])\s+", seg_text) if p.strip()]
                total_chars = max(1, sum(len(p) for p in parts))
                cursor = seg_start
                for idx, part in enumerate(parts):
                    part_dur = span * (len(part) / total_chars)
                    end_t = seg_end if idx == len(parts) - 1 else min(seg_end, cursor + part_dur)
                    _add(cursor, end_t, part)
                    cursor = end_t
            else:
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
            cur_len = sum(len(x) for x in cur_words)
            joined_len = cur_len + len(w_txt)
            prev_ended_sentence = bool(cur_words and cur_words[-1].rstrip().endswith((".", "?", "!", "…")))
            if cur_words and (
                (prev_ended_sentence and (gap >= 0.22 or cur_len >= 28))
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


_TS_TOKEN_RE = re.compile(r"<\|(\d+(?:\.\d+)?)\|>")
_SPECIAL_TAG_RE = re.compile(r"<\|[^>]+\|>")
_HF_WHISPER_MODELS = {
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
    "distil-large-v3": "distil-whisper/distil-large-v3",
    "medium": "openai/whisper-medium",
}


def has_cuda12_cublas() -> bool:
    """Return True if libcublas.so.12 (required by ctranslate2 CUDA) can be dynamically loaded."""
    try:
        ctypes.CDLL("libcublas.so.12")
        return True
    except OSError:
        return False


def ensure_cuda12_shims(shim_dir: Path = Path("/content/cuda12_libs")) -> bool:
    """Load isolated CUDA 12 cublas/cudnn shared libs for faster-whisper without touching CUDA 13 PyTorch."""
    if has_cuda12_cublas():
        return True
    import glob
    import os

    patterns = ("libcudnn*.so*", "libcublasLt.so.12*", "libcublas.so.12*")

    def _preload() -> bool:
        loaded_any = False
        for pat in patterns:
            for p in sorted(glob.glob(str(shim_dir / "nvidia" / "*" / "lib" / pat))):
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                    loaded_any = True
                except OSError:
                    pass
        return loaded_any and has_cuda12_cublas()

    if _preload():
        return True
    try:
        shim_dir.mkdir(parents=True, exist_ok=True)
        log("[asr-setup] Installing isolated CUDA 12 runtime shims for faster-whisper (word timestamps + beam=5)...")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--target",
                str(shim_dir),
                "--no-deps",
                "nvidia-cublas-cu12",
                "nvidia-cudnn-cu12",
            ]
        )
        # Help dlopen find sibling .so files in shim_dir subdirs as well
        lib_dirs = sorted({os.path.dirname(p) for p in glob.glob(str(shim_dir / "nvidia" / "*" / "lib" / "*.so*"))})
        if lib_dirs:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([*lib_dirs, *([cur_ld] if cur_ld else [])])
        return _preload()
    except Exception as exc:
        log(f"[asr-setup] CUDA 12 shim setup skipped ({exc}); using PyTorch Whisper fallback.")
        return False


def parse_whisper_timestamp_tokens(
    decoded_text: str,
    clip_start_s: float,
    clip_dur_s: float,
) -> list[dict]:
    """Parse Whisper `<|0.12|> ... <|1.48|>` timestamp tokens into global segment dicts."""
    matches = list(_TS_TOKEN_RE.finditer(decoded_text or ""))
    if not matches:
        clean = re.sub(r"\s+", " ", _SPECIAL_TAG_RE.sub("", decoded_text or "")).strip()
        if not clean:
            return []
        return [
            {
                "start": clip_start_s,
                "end": clip_start_s + max(0.3, clip_dur_s),
                "text": clean,
            }
        ]

    segments: list[dict] = []
    max_t = max(0.3, float(clip_dur_s))
    for i, m in enumerate(matches):
        t0 = max(0.0, min(max(0.0, max_t - 0.1), float(m.group(1))))
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(decoded_text)
        raw_chunk = decoded_text[m.end() : end_pos]
        clean = re.sub(r"\s+", " ", _SPECIAL_TAG_RE.sub("", raw_chunk)).strip()
        if not clean:
            continue
        if i + 1 < len(matches):
            t1 = min(max_t, float(matches[i + 1].group(1)))
        else:
            t1 = min(max_t, max(t0 + 0.5, max_t))
        if t1 <= t0:
            t1 = min(max_t, max(t0 + 0.25, t0 + 0.5))
        if t1 <= t0:
            continue
        segments.append(
            {
                "start": clip_start_s + t0,
                "end": clip_start_s + t1,
                "text": clean,
            }
        )
    return segments


def group_speech_spans_to_clips(
    spans: list[tuple[int, int]],
    total_samples: int,
    sr: int = 16000,
    max_clip_s: float = 26.0,
    merge_gap_s: float = 0.8,
    pad_s: float = 0.15,
) -> list[tuple[int, int]]:
    """Group speech intervals into non-overlapping <=28s clips sized for Whisper frames."""
    if total_samples <= 0:
        return []
    max_len = max(sr, int(round(max_clip_s * sr)))
    merge_gap = max(0, int(round(merge_gap_s * sr)))
    pad = max(0, int(round(pad_s * sr)))

    if not spans:
        return [(s, min(total_samples, s + max_len)) for s in range(0, total_samples, max_len)]

    norm: list[tuple[int, int]] = []
    for s, e in spans:
        cs = max(0, min(total_samples, int(s)))
        ce = max(cs, min(total_samples, int(e)))
        if ce > cs:
            norm.append((cs, ce))
    if not norm:
        return [(s, min(total_samples, s + max_len)) for s in range(0, total_samples, max_len)]

    split_spans: list[tuple[int, int]] = []
    for s, e in norm:
        cur = s
        while cur < e:
            nxt = min(e, cur + max_len)
            split_spans.append((cur, nxt))
            cur = nxt

    merged: list[tuple[int, int]] = []
    for s, e in split_spans:
        if merged and (s - merged[-1][1]) <= merge_gap and (e - merged[-1][0]) <= max_len:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    padded: list[tuple[int, int]] = []
    for idx, (s, e) in enumerate(merged):
        lo = max(0, s - pad)
        if idx > 0:
            lo = max(lo, padded[-1][1])
        hi = min(total_samples, e + pad)
        if idx + 1 < len(merged):
            hi = min(hi, merged[idx + 1][0])
        if (hi - lo) >= max(800, int(0.05 * sr)):
            padded.append((lo, hi))
    return padded


def _detect_speech_spans(audio_16k, sr: int = 16000) -> list[tuple[int, int]]:
    """Use ONNX Silero VAD on CPU when present, falling back to numpy RMS gating."""
    import numpy as np

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        stamps = get_speech_timestamps(
            audio_16k,
            vad_options=VadOptions(
                threshold=0.52,
                min_speech_duration_ms=250,
                min_silence_duration_ms=300,
            ),
        )
        return [(int(d["start"]), int(d["end"])) for d in stamps]
    except Exception as exc:
        log(f"[asr-vad] Silero VAD unavailable ({exc}); using RMS energy gating...")

    frame = max(1, int(0.1 * sr))
    n_frames = len(audio_16k) // frame
    if n_frames == 0:
        return [(0, len(audio_16k))] if len(audio_16k) else []
    rms = np.sqrt(np.mean(audio_16k[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    noise = float(np.percentile(rms, 20))
    thresh = max(0.004, noise * 2.5)
    active = rms >= thresh
    spans: list[tuple[int, int]] = []
    start_i: int | None = None
    for i, flag in enumerate(active):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            spans.append((start_i * frame, i * frame))
            start_i = None
    if start_i is not None:
        spans.append((start_i * frame, n_frames * frame))
    return spans


def _transcribe_with_transformers(
    audio_16k,
    model_name: str,
    language: str | None,
    prompt: str | None,
    device: str,
    dur_min: float,
) -> tuple[list[dict], str]:
    """Run Whisper on PyTorch CUDA 13+ directly via HuggingFace transformers."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    candidates = [
        _HF_WHISPER_MODELS.get(c, c)
        for c in dict.fromkeys([model_name, "large-v3-turbo", "distil-large-v3", "medium"])
    ]
    model = None
    processor = None
    chosen = candidates[0]
    for repo_id in candidates:
        try:
            log(f"[asr] Loading PyTorch Whisper '{repo_id}' on {device} ({torch_dtype})...")
            processor = AutoProcessor.from_pretrained(repo_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                repo_id, low_cpu_mem_usage=True
            ).to(device=device, dtype=torch_dtype)
            model.eval()
            chosen = repo_id
            break
        except Exception as exc:
            log(f"[asr] PyTorch Whisper '{repo_id}' failed ({exc}); trying fallback...")
    if model is None or processor is None:
        raise RuntimeError("No PyTorch Transformers Whisper model could be loaded")

    clips = group_speech_spans_to_clips(_detect_speech_spans(audio_16k, 16000), len(audio_16k), sr=16000)
    log(f"[asr] Prepared {len(clips)} VAD dialogue clips across {dur_min:.1f}m audio")

    gen_kwargs: dict = {
        "return_timestamps": True,
        "max_new_tokens": 384,
        "task": "transcribe",
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 5,
    }
    if language:
        gen_kwargs["language"] = language
    if prompt and hasattr(processor, "get_prompt_ids"):
        try:
            gen_kwargs["prompt_ids"] = processor.get_prompt_ids(prompt, return_tensors="pt").to(device)
        except Exception:
            pass

    segments: list[dict] = []
    last_log_min = -1
    batch_size = 8 if device == "cuda" else 2
    for start_idx in range(0, len(clips), batch_size):
        batch = clips[start_idx : start_idx + batch_size]
        arrays = [audio_16k[s:e] for s, e in batch]
        inputs = processor(arrays, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device=device, dtype=torch_dtype)
        with torch.inference_mode():
            try:
                pred_ids = model.generate(input_features, **gen_kwargs)
            except Exception:
                if "prompt_ids" in gen_kwargs:
                    gen_kwargs.pop("prompt_ids", None)
                    pred_ids = model.generate(input_features, **gen_kwargs)
                else:
                    raise
        decoded = processor.batch_decode(pred_ids, skip_special_tokens=False)
        for (s_samp, e_samp), text in zip(batch, decoded):
            c_start = s_samp / 16000.0
            c_dur = (e_samp - s_samp) / 16000.0
            segments.extend(parse_whisper_timestamp_tokens(text, c_start, c_dur))
        cur_min = int((batch[-1][1] / 16000.0) // 60)
        if cur_min >= last_log_min + 5:
            last_log_min = cur_min
            log(f"[asr] Transcribed {cur_min:.0f}m / {dur_min:.1f}m ({len(segments)} segments)")

    return segments, chosen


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

    t0 = time.perf_counter()
    audio_16k = load_whisper_audio_16k(vocals_wav, work_dir)
    dur_min = max(0.1, (len(audio_16k) / 16000.0) / 60.0)
    raw_segments = []
    chosen_model = args.model

    use_faster_whisper = device != "cuda" or ensure_cuda12_shims()
    ran_faster_whisper = False
    if not use_faster_whisper:
        log("[asr] CUDA 12 libcublas.so.12 unavailable; falling back to PyTorch Whisper on GPU.")
    else:
        from faster_whisper import WhisperModel

        model = None
        for cand in dict.fromkeys([args.model, "large-v3-turbo", "distil-large-v3", "medium"]):
            try:
                log(f"[asr] Loading Whisper '{cand}' on {device} ({compute_type})...")
                model = WhisperModel(cand, device=device, compute_type=compute_type)
                chosen_model = cand
                break
            except Exception as exc:
                log(f"[asr] Model '{cand}' failed ({exc}); trying fallback...")
        if model is not None:
            try:
                last_log_min = -1
                seg_iter, info = model.transcribe(
                    audio_16k,
                    language=(args.language or None),
                    initial_prompt=(args.prompt or None),
                    vad_filter=True,
                    vad_parameters={
                        "threshold": 0.52,
                        "min_speech_duration_ms": 250,
                        "min_silence_duration_ms": 300,
                    },
                    word_timestamps=True,
                    beam_size=5,
                    repetition_penalty=1.1,
                    compression_ratio_threshold=2.2,
                    log_prob_threshold=-1.0,
                    no_speech_threshold=0.6,
                    condition_on_previous_text=True,
                )
                dur_min = max(0.1, (getattr(info, "duration", 0.0) or (total_ms / 1000.0)) / 60.0)
                for seg in seg_iter:
                    raw_segments.append(seg)
                    cur_min = int(float(getattr(seg, "end", 0.0)) // 60)
                    if cur_min >= last_log_min + 5:
                        last_log_min = cur_min
                        log(f"[asr] Transcribed {cur_min:.0f}m / {dur_min:.1f}m ({len(raw_segments)} segments)")
                ran_faster_whisper = True
            except Exception as exc:
                log(f"[asr] faster-whisper CUDA inference failed ({exc}); falling back to PyTorch Whisper...")
                raw_segments = []

    if not ran_faster_whisper:
        raw_segments, chosen_model = _transcribe_with_transformers(
            audio_16k,
            model_name=args.model,
            language=(args.language or None),
            prompt=(args.prompt or None),
            device=device,
            dur_min=dur_min,
        )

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
