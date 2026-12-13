"""Shared FFmpeg/FFprobe media helpers and resumable HTTP downloader."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

PIXELDRAIN_SAFE_MAX_BYTES = 9_800_000_000
AUDIO_ONLY_SUFFIXES = {".mka", ".aac", ".mp3", ".wav", ".flac"}


def run_cmd(cmd: list[str]) -> None:
    """Execute a subprocess command and raise a detailed error on failure."""
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stdout}")


def select_audio_map(media_path: str, audio_lang: str | None) -> str:
    """Return FFmpeg audio stream map (e.g. '0:2') matching preferred language tag."""
    if not audio_lang:
        return "0:a:0"
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index:stream_tags=language",
            "-of",
            "json",
            media_path,
        ],
        text=True,
    )
    streams = json.loads(raw).get("streams", [])
    target = audio_lang.lower()
    for s in streams:
        lang = str(s.get("tags", {}).get("language", "")).lower()
        if lang == target or lang.startswith(target[:2]):
            return f"0:{s['index']}"
    return "0:a:0"


def probe_video_codec(media_path: str) -> str:
    """Return primary video codec name (e.g. 'h264', 'hevc') or ''."""
    try:
        return subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                media_path,
            ],
            text=True,
        ).strip().lower()
    except subprocess.CalledProcessError:
        return ""


def download_with_resume(url: str, dest: Path) -> Path:
    """Download URL with curl retries/resume, or FFmpeg remux if HLS (.m3u8)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if ".m3u8" in url.lower():
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                url,
                "-c",
                "copy",
                "-bsf:a",
                "aac_adtstoasc",
                str(dest),
            ]
        )
        return dest
    base_cmd = [
        "curl",
        "-fSL",
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "--retry-all-errors",
    ]
    res = subprocess.run([*base_cmd, "-C", "-", "-o", str(dest), url])
    if res.returncode != 0 and dest.exists():
        # Retry fresh once in case upstream rejects range or partial file hit HTTP 416.
        dest.unlink(missing_ok=True)
        res = subprocess.run([*base_cmd, "-o", str(dest), url])
    if res.returncode != 0:
        raise RuntimeError(f"Download failed (curl exit {res.returncode}): {url}")
    return dest


def extract_audio_flac(
    video_path: Path,
    audio_out: Path,
    audio_lang: str | None = "eng",
    max_seconds: float | None = None,
) -> str:
    """Extract lossless 48kHz stereo FLAC audio track matching preferred language."""
    audio_map = select_audio_map(str(video_path), audio_lang)
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    trim_args = ["-t", str(max_seconds)] if max_seconds is not None else []
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-map",
            audio_map,
            *trim_args,
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "flac",
            str(audio_out),
        ]
    )
    return audio_map


def mux_dubbed_media(
    video_path: Path,
    dub_audio_path: Path,
    out_path: Path,
    max_seconds: float | None = None,
    max_bytes: int | None = None,
) -> Path:
    """Mux original video with dubbed audio stream into browser-ready MP4/MKV or audio-only."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix in AUDIO_ONLY_SUFFIXES:
        shutil.copy2(dub_audio_path, out_path)
        return out_path

    is_mp4 = suffix == ".mp4"
    src_codec = probe_video_codec(str(video_path))
    v_args = (
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"]
        if is_mp4 and src_codec not in {"h264", ""}
        else ["-c:v", "copy"]
    )
    trim_args = ["-t", str(max_seconds)] if max_seconds is not None else []
    faststart_args = ["-movflags", "+faststart"] if is_mp4 else []

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dub_audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *trim_args,
            *v_args,
            "-c:a",
            "copy",
            *faststart_args,
            str(out_path),
        ]
    )

    if max_bytes is not None and out_path.stat().st_size > max_bytes:
        size_gb = out_path.stat().st_size / 1e9
        limit_gb = max_bytes / 1e9
        print(
            f"[mux] Output {size_gb:.2f} GB exceeds upload cap ({limit_gb:.2f} GB); "
            f"compacting H.264 stream...",
            flush=True,
        )
        compact_tmp = out_path.with_name(f".compact_{out_path.name}")
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(out_path),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-vf",
                "scale='min(1280,iw)':-2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                *faststart_args,
                str(compact_tmp),
            ]
        )
        compact_tmp.replace(out_path)
    return out_path


def cleanup_stale_files(
    cache_dir: Path,
    jobs_dir: Path | None = None,
    max_age_hours: int = 24,
    now: float | None = None,
) -> int:
    """Remove abandoned remote source caches (>max_age_hours) and stale .compact partials."""
    current = time.time() if now is None else now
    src_cutoff = current - (max_age_hours * 3600)
    compact_cutoff = current - (6 * 3600)
    removed = 0

    if cache_dir.exists():
        for pattern in ("src_*", "ckpt_*"):
            for p in cache_dir.glob(pattern):
                if p.is_file() and p.stat().st_mtime < src_cutoff:
                    p.unlink(missing_ok=True)
                    removed += 1

    if jobs_dir is not None and jobs_dir.exists():
        for p in jobs_dir.glob(".compact_*"):
            if p.is_file() and p.stat().st_mtime < compact_cutoff:
                p.unlink(missing_ok=True)
                removed += 1

    return removed
