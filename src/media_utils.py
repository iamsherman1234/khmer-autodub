"""Shared FFmpeg/FFprobe media helpers and resumable HTTP downloader."""

from __future__ import annotations

import contextlib
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

PIXELDRAIN_SAFE_MAX_BYTES = 9_800_000_000
AUDIO_ONLY_SUFFIXES = {".mka", ".aac", ".mp3", ".wav", ".flac"}
MP4_SAFE_AUDIO_CODECS = frozenset({"aac", "mp3", "alac"})
MUX_TEXT_SUB_CODECS = frozenset({"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"})


@contextlib.contextmanager
def file_lock(lock_path: Path, shared: bool = False):
    """Cross-process advisory file lock (LOCK_SH or LOCK_EX)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(fd)


def can_acquire_exclusive_lock(lock_path: Path) -> bool:
    """Return True if no process currently holds a shared or exclusive lock on lock_path."""
    if fcntl is None or not lock_path.exists():
        return True
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return True
    finally:
        os.close(fd)

_LANG_CODE_TABLE: dict[str, tuple[str, str, str]] = {
    "auto": ("", "", "und"),
    "und": ("", "", "und"),
    "eng": ("eng", "en", "eng"),
    "en": ("eng", "en", "eng"),
    "hin": ("hin", "hi", "hin"),
    "hi": ("hin", "hi", "hin"),
    "zho": ("zho", "zh", "zho"),
    "chi": ("zho", "zh", "zho"),
    "zh": ("zho", "zh", "zho"),
    "kor": ("kor", "ko", "kor"),
    "ko": ("kor", "ko", "kor"),
    "jpn": ("jpn", "ja", "jpn"),
    "ja": ("jpn", "ja", "jpn"),
    "tha": ("tha", "th", "tha"),
    "th": ("tha", "th", "tha"),
    "fra": ("fra", "fr", "fra"),
    "fr": ("fra", "fr", "fra"),
    "spa": ("spa", "es", "spa"),
    "es": ("spa", "es", "spa"),
}
SUPPORTED_AUDIO_LANGS = ("eng", "auto", "hin", "zho", "kor", "jpn", "tha", "fra", "spa")


def resolve_source_language_codes(raw_lang: str | None) -> tuple[str, str, str]:
    """Return (ffmpeg_stream_lang, whisper_lang, autosub_iso3_lang) for a source language setting."""
    clean = str(raw_lang or "eng").strip().lower()
    if clean in _LANG_CODE_TABLE:
        return _LANG_CODE_TABLE[clean]
    if clean and re.match(r"^[a-z]{2,4}$", clean):
        iso2 = clean[:2]
        return clean, iso2, clean[:3]
    return _LANG_CODE_TABLE["eng"]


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


DEFAULT_HTTP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36"
)


def probe_remote_headers(url: str, timeout: int = 8) -> tuple[int | None, bool]:
    """Return (content_length_bytes, accepts_byte_ranges) from final HTTP headers."""
    try:
        out = subprocess.check_output(
            ["curl", "-fsSIL", "-A", DEFAULT_HTTP_UA, "--max-time", str(timeout), url],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return None, False

    length: int | None = None
    accepts_ranges = False
    for line in out.splitlines():
        low = line.strip().lower()
        if low.startswith("content-length:"):
            val = low.split(":", 1)[1].strip()
            if val.isdigit():
                length = int(val)
        elif low.startswith("accept-ranges:"):
            accepts_ranges = "bytes" in low.split(":", 1)[1]
    if length is not None and length < 65536:
        length = None
    return length, accepts_ranges


def probe_redirect_manifest(url: str, timeout: int = 8) -> str | None:
    """Return final redirected manifest URL when a /play/... endpoint redirects to HLS/DASH."""
    try:
        out = subprocess.check_output(
            [
                "curl",
                "-sSIL",
                "-A",
                DEFAULT_HTTP_UA,
                "--max-time",
                str(timeout),
                "-o",
                "/dev/null",
                "-w",
                "%{url_effective}\n%{content_type}",
                url,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return None
    parts = [p.strip() for p in out.splitlines() if p.strip()]
    if not parts:
        return None
    eff_url = parts[0]
    ctype = parts[1].lower() if len(parts) > 1 else ""
    low_eff = eff_url.lower()
    if (
        re.search(r"\.(m3u8|mpd)(?:$|\?)", low_eff)
        or "manifest.m3u8" in low_eff
        or "mpegurl" in ctype
        or "dash+xml" in ctype
    ):
        return eff_url
    return None


def is_complete_media_file(
    path: Path,
    expected_bytes: int | None = None,
    min_ratio: float = 1.0,
) -> bool:
    """Verify local media file matches expected size (within min_ratio) and probes cleanly."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if path.with_name(path.name + ".aria2").exists():
        return False
    size = path.stat().st_size
    if expected_bytes is not None:
        if size < int(expected_bytes * min_ratio) or size > int(expected_bytes * 1.05):
            return False
    elif size < 1024 * 1024:
        return False
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return float(out) > 1.0
    except (subprocess.CalledProcessError, ValueError):
        return False


def _find_tool(name: str, fallback_path: str) -> str | None:
    return shutil.which(name) or (fallback_path if Path(fallback_path).is_file() else None)


def _prefer_local_mediaflow(url: str, local_port: int = 8888) -> str:
    """Bypass remote Cloudflare tunnel when stream targets this VPS's local MediaFlow proxy."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in {"mediaflow.sudolocal.qzz.io", "localhost"} and parsed.path.startswith("/proxy/"):
        try:
            with socket.create_connection(("127.0.0.1", local_port), timeout=0.4):
                return urllib.parse.urlunparse(parsed._replace(scheme="http", netloc=f"127.0.0.1:{local_port}"))
        except OSError:
            pass
    return url


def _pick_usable_download(candidates: list[Path], returncode: int) -> Path | None:
    """Accept clean exit files, or ffprobe-verified merged files when 1 trailing fragment failed."""
    ordered = sorted(
        (p for p in candidates if p.is_file() and p.stat().st_size > 0 and not p.name.endswith(".part")),
        key=lambda p: (0 if p.suffix.lower() in {".mp4", ".mkv", ".ts", ".webm"} else 1, -p.stat().st_size),
    )
    if not ordered:
        return None
    best = ordered[0]
    if returncode == 0 or is_complete_media_file(best):
        return best
    return None


def _save_manifest_sidecar_sub(tmp_dir: Path, dest: Path) -> Path | None:
    """Persist the largest downloaded SRT/VTT sidecar alongside `dest` if manifest included one."""
    subs = [
        p
        for p in tmp_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".srt", ".vtt"} and p.stat().st_size > 0
    ]
    if not subs:
        return None
    best = max(subs, key=lambda p: p.stat().st_size)
    sidecar = dest.with_name(f"{dest.name}.sidecar{best.suffix.lower()}")
    try:
        shutil.copy2(best, sidecar)
        return sidecar
    except OSError:
        return None


def _download_manifest_stream(url: str, dest: Path) -> Path:
    """Download HLS (.m3u8) or DASH (.mpd) using N_m3u8DL-RE -> yt-dlp -> ffmpeg."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dl_url = _prefer_local_mediaflow(url)
    nm3u8 = _find_tool("N_m3u8DL-RE", "/usr/local/bin/N_m3u8DL-RE")
    ytdlp = _find_tool("yt-dlp", "/usr/local/bin/yt-dlp")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        if nm3u8:
            print("[video] Downloading stream via N_m3u8DL-RE (32 threads)...", flush=True)
            res = subprocess.run(
                [
                    nm3u8,
                    dl_url,
                    "--save-dir",
                    str(tmp_dir),
                    "--tmp-dir",
                    str(tmp_dir / "tmp"),
                    "--save-name",
                    "stream",
                    "--thread-count",
                    "32",
                    "--download-retry-count",
                    "8",
                    "--http-request-timeout",
                    "30",
                    "--check-segments-count",
                    "false",
                    "--auto-select",
                    "--no-log",
                    "-M",
                    "format=mp4",
                ]
            )
            chosen = _pick_usable_download(list(tmp_dir.glob("stream*")), res.returncode)
            if chosen is not None:
                shutil.move(str(chosen), str(dest))
                _save_manifest_sidecar_sub(tmp_dir, dest)
                return dest
            print(f"[video] N_m3u8DL-RE failed (exit {res.returncode}); falling back...", flush=True)

        if ytdlp:
            print("[video] Downloading stream via yt-dlp (24 fragments)...", flush=True)
            yt_out = tmp_dir / "yt_stream.%(ext)s"
            res = subprocess.run(
                [ytdlp, "--concurrent-fragments", "24", "--retries", "5", "-o", str(yt_out), dl_url]
            )
            chosen = _pick_usable_download(list(tmp_dir.glob("yt_stream*")), res.returncode)
            if chosen is not None:
                if res.returncode != 0:
                    print(f"[video] Keeping verified merged yt-dlp file despite exit {res.returncode}.", flush=True)
                shutil.move(str(chosen), str(dest))
                _save_manifest_sidecar_sub(tmp_dir, dest)
                return dest

    print("[video] Falling back to FFmpeg stream copy...", flush=True)
    run_cmd(["ffmpeg", "-y", "-i", dl_url, "-c", "copy", "-bsf:a", "aac_adtstoasc", str(dest)])
    return dest


def download_with_resume(url: str, dest: Path) -> Path:
    """Download media via cache check, N_m3u8DL-RE/yt-dlp (HLS/DASH), aria2c, or curl."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    low_url = url.lower()
    is_manifest = bool(re.search(r"\.(m3u8|mpd)(?:$|\?)", low_url) or "manifest.m3u8" in low_url)
    manifest_url = url if is_manifest else probe_redirect_manifest(url)
    if manifest_url:
        if is_complete_media_file(dest):
            print(f"[video] Reusing cached stream: {dest.name}", flush=True)
            return dest
        return _download_manifest_stream(manifest_url, dest)

    expected_bytes, supports_ranges = probe_remote_headers(url)
    ratio = 1.0 if supports_ranges else 0.95
    if is_complete_media_file(dest, expected_bytes=expected_bytes, min_ratio=ratio):
        print(
            f"[video] Reusing verified local cache: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        return dest

    aria2 = _find_tool("aria2c", "/usr/bin/aria2c")
    if aria2 and supports_ranges:
        for conns, retry_wait in ((8, "3"), (2, "5")):
            print(f"[video] Downloading via aria2c ({conns} connections) -> {dest.name}", flush=True)
            res = subprocess.run(
                [
                    aria2,
                    "-x",
                    str(conns),
                    "-s",
                    str(conns),
                    "-k",
                    "1M",
                    "-c",
                    "--allow-overwrite=true",
                    "--file-allocation=none",
                    "--max-tries=8",
                    f"--retry-wait={retry_wait}",
                    "--console-log-level=warn",
                    "-U",
                    DEFAULT_HTTP_UA,
                    "-d",
                    str(dest.parent),
                    "-o",
                    dest.name,
                    url,
                ]
            )
            if res.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
                return dest

    base_cmd = [
        "curl",
        "-fSL",
        "-A",
        DEFAULT_HTTP_UA,
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "--retry-all-errors",
    ]
    if supports_ranges:
        res = subprocess.run([*base_cmd, "-C", "-", "-o", str(dest), url])
        if res.returncode != 0 and dest.exists():
            if not is_complete_media_file(dest):
                dest.unlink(missing_ok=True)
            res = subprocess.run([*base_cmd, "-o", str(dest), url])
    else:
        if not is_complete_media_file(dest):
            dest.unlink(missing_ok=True)
        res = subprocess.run([*base_cmd, "-o", str(dest), url])

    if res.returncode == 0:
        return dest

    ytdlp = _find_tool("yt-dlp", "/usr/local/bin/yt-dlp")
    if ytdlp:
        print("[video] Direct curl failed; attempting yt-dlp fallback...", flush=True)
        yt_res = subprocess.run([ytdlp, "--retries", "5", "-o", str(dest), url])
        if yt_res.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            return dest

    raise RuntimeError(f"Download failed (curl exit {res.returncode}): {url}")


def probe_media_duration_ms(media_path: str | Path) -> int:
    """Return media container duration in milliseconds via ffprobe."""
    try:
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
            stderr=subprocess.DEVNULL,
        ).strip()
        return max(0, int(round(float(out) * 1000.0)))
    except (subprocess.CalledProcessError, ValueError):
        return 0


def slice_audio_segment(
    audio_in: Path,
    audio_out: Path,
    start_seconds: float,
    duration_seconds: float,
) -> Path:
    """Extract an accurate time-bounded stereo 48kHz audio slice from an extracted audio file."""
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-i",
            str(audio_in),
            "-t",
            f"{max(0.25, duration_seconds):.3f}",
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            str(audio_out),
        ]
    )
    return audio_out


def concat_audio_segments(part_paths: list[Path], out_path: Path) -> Path:
    """Seamlessly concatenate sharded dubbed audio segments into one MKA/AAC track."""
    if not part_paths:
        raise ValueError("No audio shard parts to concatenate")
    if len(part_paths) == 1:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(part_paths[0], out_path)
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    for p in part_paths:
        cmd.extend(["-i", str(p)])
    inputs = "".join(f"[{i}:a]" for i in range(len(part_paths)))
    cmd.extend(
        [
            "-filter_complex",
            f"{inputs}concat=n={len(part_paths)}:v=0:a=1[aout]",
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(out_path),
        ]
    )
    run_cmd(cmd)
    return out_path


def extract_audio_flac(
    video_path: Path,
    audio_out: Path,
    audio_lang: str | None = "eng",
    max_seconds: float | None = None,
) -> str:
    """Extract compact high-bitrate 48kHz stereo audio (AAC M4A or FLAC by suffix)."""
    audio_map = select_audio_map(str(video_path), audio_lang)
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    trim_args = ["-t", str(max_seconds)] if max_seconds is not None else []
    codec_args = (
        ["-c:a", "aac", "-b:a", "256k"]
        if audio_out.suffix.lower() in {".m4a", ".aac", ".mp4"}
        else ["-c:a", "flac"]
    )
    print(f"[audio] Extracting 48kHz stereo audio ({audio_map}) -> {audio_out.name}...", flush=True)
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
            *codec_args,
            str(audio_out),
        ]
    )
    return audio_map


def probe_selected_audio_stream(
    media_path: str | Path, audio_lang: str | None = None
) -> dict[str, str] | None:
    """Return metadata for the preferred original audio stream, or None if unavailable."""
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index,codec_name:stream_tags=language,title",
                "-of",
                "json",
                str(media_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        streams = json.loads(raw).get("streams") or []
    except (subprocess.CalledProcessError, OSError, ValueError):
        return None
    if not streams:
        return None
    target = (audio_lang or "").strip().lower()
    chosen = None
    if target and target not in {"auto", "und"}:
        for s in streams:
            lang = str((s.get("tags") or {}).get("language", "")).strip().lower()
            if lang == target or (len(target) >= 2 and lang.startswith(target[:2])):
                chosen = s
                break
    if chosen is None:
        chosen = streams[0]
    tags = chosen.get("tags") or {}
    return {
        "map": f"0:{chosen['index']}",
        "codec": str(chosen.get("codec_name") or "").strip().lower(),
        "language": str(tags.get("language") or "").strip().lower(),
        "title": str(tags.get("title") or "").strip(),
    }


def probe_embedded_text_subtitles(media_path: str | Path) -> list[dict[str, str]]:
    """Return embedded text subtitle streams eligible for container muxing."""
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "s",
                "-show_entries",
                "stream=index,codec_name:stream_tags=language,title",
                "-of",
                "json",
                str(media_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        streams = json.loads(raw).get("streams") or []
    except (subprocess.CalledProcessError, OSError, ValueError):
        return []
    out: list[dict[str, str]] = []
    for s in streams:
        if not isinstance(s, dict) or "index" not in s:
            continue
        codec = str(s.get("codec_name") or "").strip().lower()
        if codec not in MUX_TEXT_SUB_CODECS:
            continue
        tags = s.get("tags") or {}
        out.append(
            {
                "map": f"0:{s['index']}",
                "codec": codec,
                "language": str(tags.get("language") or "").strip().lower(),
                "title": str(tags.get("title") or "").strip(),
            }
        )
    return out


def mux_dubbed_media(
    video_path: Path,
    dub_audio_path: Path,
    out_path: Path,
    max_seconds: float | None = None,
    max_bytes: int | None = None,
    *,
    orig_audio_lang: str | None = "eng",
    khmer_srt_path: Path | None = None,
    orig_srt_path: Path | None = None,
    orig_sub_lang: str | None = None,
) -> Path:
    """Mux video with Khmer dub + original audio and Khmer + original embedded subtitles."""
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

    orig_a = probe_selected_audio_stream(video_path, orig_audio_lang)
    a1_lang = "und"
    if orig_audio_lang and orig_audio_lang.strip().lower() not in {"auto", "und"}:
        a1_lang = resolve_source_language_codes(orig_audio_lang)[2]
    elif orig_a and orig_a.get("language"):
        a1_lang = resolve_source_language_codes(orig_a["language"])[2]

    has_km_srt = (
        khmer_srt_path is not None
        and khmer_srt_path.is_file()
        and khmer_srt_path.stat().st_size > 0
    )
    has_orig_srt = (
        orig_srt_path is not None
        and orig_srt_path.is_file()
        and orig_srt_path.stat().st_size > 0
    )
    clean_orig_sub = (orig_sub_lang or "").strip().lower()
    if clean_orig_sub and clean_orig_sub not in {"auto", "und"}:
        s_orig_lang = resolve_source_language_codes(clean_orig_sub)[2]
    elif a1_lang != "und":
        s_orig_lang = a1_lang
    else:
        s_orig_lang = resolve_source_language_codes(orig_audio_lang)[2]

    raw_emb_subs = probe_embedded_text_subtitles(video_path)
    emb_subs: list[dict[str, str]] = []
    for sub in raw_emb_subs:
        sl = (sub.get("language") or "").strip().lower()
        sl3 = resolve_source_language_codes(sl)[2] if sl else "und"
        if has_km_srt and (sl.startswith("kh") or sl.startswith("km") or sl3 == "khm"):
            continue
        if has_orig_srt:
            if sl3 == s_orig_lang and s_orig_lang != "und":
                continue
            if sl in {"", "und"} and s_orig_lang == "eng":
                continue
        emb_subs.append(sub)

    def _build_cmd(use_emb_subs: list[dict[str, str]]) -> list[str]:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dub_audio_path),
        ]
        next_idx = 2
        km_sub_idx: int | None = None
        orig_sub_idx: int | None = None
        if has_km_srt and khmer_srt_path is not None:
            cmd.extend(["-i", str(khmer_srt_path)])
            km_sub_idx = next_idx
            next_idx += 1
        if has_orig_srt and orig_srt_path is not None:
            cmd.extend(["-i", str(orig_srt_path)])
            orig_sub_idx = next_idx
            next_idx += 1

        cmd.extend(["-map", "0:v:0"])
        cmd.extend(["-map", "1:a:0"])
        if orig_a is not None:
            cmd.extend(["-map", orig_a["map"]])

        sub_out_meta: list[str] = []
        sub_out_idx = 0
        if km_sub_idx is not None:
            cmd.extend(["-map", f"{km_sub_idx}:0"])
            sub_out_meta.extend(
                [
                    f"-metadata:s:s:{sub_out_idx}",
                    "language=khm",
                    f"-metadata:s:s:{sub_out_idx}",
                    "title=Khmer",
                    f"-disposition:s:{sub_out_idx}",
                    "default",
                ]
            )
            sub_out_idx += 1
        if orig_sub_idx is not None:
            cmd.extend(["-map", f"{orig_sub_idx}:0"])
            sub_out_meta.extend(
                [
                    f"-metadata:s:s:{sub_out_idx}",
                    f"language={s_orig_lang}",
                    f"-metadata:s:s:{sub_out_idx}",
                    "title=Original",
                    f"-disposition:s:{sub_out_idx}",
                    "0",
                ]
            )
            sub_out_idx += 1
        for es in use_emb_subs:
            cmd.extend(["-map", es["map"]])
            es_lang = resolve_source_language_codes(es["language"])[2] if es.get("language") else "und"
            es_title = (es.get("title") or "Original").replace("=", " ")
            sub_out_meta.extend(
                [
                    f"-metadata:s:s:{sub_out_idx}",
                    f"language={es_lang}",
                    f"-metadata:s:s:{sub_out_idx}",
                    f"title={es_title}",
                    f"-disposition:s:{sub_out_idx}",
                    "0",
                ]
            )
            sub_out_idx += 1

        cmd.extend(trim_args)
        cmd.extend(v_args)
        cmd.extend(
            [
                "-c:a:0",
                "copy",
                "-metadata:s:a:0",
                "language=khm",
                "-metadata:s:a:0",
                "title=Khmer Dub",
                "-disposition:a:0",
                "default",
            ]
        )
        if orig_a is not None:
            if not is_mp4 or orig_a["codec"] in MP4_SAFE_AUDIO_CODECS:
                cmd.extend(["-c:a:1", "copy"])
            else:
                cmd.extend(["-c:a:1", "aac", "-b:a:1", "192k", "-ac:a:1", "2"])
            cmd.extend(
                [
                    "-metadata:s:a:1",
                    f"language={a1_lang}",
                    "-metadata:s:a:1",
                    "title=Original",
                    "-disposition:a:1",
                    "0",
                ]
            )
        if sub_out_idx > 0:
            cmd.extend(["-c:s", "mov_text" if is_mp4 else "srt"])
            cmd.extend(sub_out_meta)
        cmd.extend(faststart_args)
        cmd.append(str(out_path))
        return cmd

    try:
        run_cmd(_build_cmd(emb_subs))
    except RuntimeError:
        if not emb_subs:
            raise
        print(
            "[mux] Retrying mux without embedded container subtitles (incompatible stream)...",
            flush=True,
        )
        run_cmd(_build_cmd([]))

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
                "0:a",
                "-map",
                "0:s?",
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
                "-c:s",
                "copy",
                *faststart_args,
                str(compact_tmp),
            ]
        )
        compact_tmp.replace(out_path)
    return out_path


_STAGE_NAME_RE = re.compile(r"^src_[A-Za-z0-9_.-]+$")


def needs_video_reencode(
    video_path: Path,
    out_path: Path,
    dub_audio_path: Path | None = None,
    max_bytes: int | None = None,
) -> tuple[bool, str]:
    """Return (requires_reencode, reason) for muxing source video with dubbed audio."""
    suffix = out_path.suffix.lower()
    if suffix in AUDIO_ONLY_SUFFIXES:
        return False, "audio_only"

    is_mp4 = suffix == ".mp4"
    src_codec = probe_video_codec(str(video_path))
    if is_mp4 and src_codec not in {"h264", ""}:
        return True, f"mp4_codec:{src_codec}"

    est_bytes = (
        (video_path.stat().st_size if video_path.exists() else 0)
        + (dub_audio_path.stat().st_size if dub_audio_path and dub_audio_path.exists() else 0)
    )
    if max_bytes is not None and est_bytes > max_bytes:
        return True, f"exceeds_cap:{est_bytes}"

    return False, f"stream_copy:{src_codec or 'unknown'}"


def is_valid_mux_stage_filename(filename: str) -> bool:
    """Validate that filename is a flat cached source file safe for staging."""
    return (
        bool(filename)
        and Path(filename).name == filename
        and "/" not in filename
        and "\\" not in filename
        and ".." not in filename
        and bool(_STAGE_NAME_RE.match(filename))
    )


def get_or_create_mux_stage_secret(cache_dir: Path, admin_token: str = "") -> str:
    """Return signing secret for temporary Colab mux staging URLs."""
    clean_admin = str(admin_token or "").strip()
    if clean_admin:
        return clean_admin

    sec_path = cache_dir / ".mux_stage_secret"
    if sec_path.is_file():
        existing = sec_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing

    cache_dir.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_hex(32)
    tmp_path = cache_dir / f".mux_stage_secret.{os.getpid()}.tmp"
    tmp_path.write_text(generated, encoding="utf-8")
    os.chmod(tmp_path, 0o600)
    tmp_path.replace(sec_path)
    return generated


def sign_mux_stage_token(
    filename: str,
    secret: str,
    ttl_seconds: int = 7200,
    now: float | None = None,
) -> tuple[int, str]:
    """Create (exp, hmac_sha256_hex) signature for a staged source filename."""
    if not is_valid_mux_stage_filename(filename):
        raise ValueError(f"Invalid staging filename: {filename}")
    clean_secret = str(secret or "").strip()
    if not clean_secret:
        raise ValueError("Signing secret must not be empty")

    exp = int((time.time() if now is None else now) + ttl_seconds)
    msg = f"{filename}:{exp}".encode("utf-8")
    sig = hmac.new(clean_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return exp, sig


def verify_mux_stage_token(
    filename: str,
    exp_str: str,
    sig: str,
    secret: str,
    now: float | None = None,
) -> bool:
    """Verify HMAC-SHA256 signature and expiration for a staged source file."""
    clean_secret = str(secret or "").strip()
    clean_sig = str(sig or "").strip().lower()
    clean_exp = str(exp_str or "").strip()
    if (
        not is_valid_mux_stage_filename(filename)
        or not clean_secret
        or not clean_sig
        or not clean_exp.isdigit()
    ):
        return False

    exp = int(clean_exp)
    current = int(time.time() if now is None else now)
    if exp < current:
        return False

    expected = hmac.new(
        clean_secret.encode("utf-8"),
        f"{filename}:{exp}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(clean_sig, expected)


def is_direct_public_media_url(url: str) -> bool:
    """Return True if URL looks like a publicly reachable non-manifest HTTP media file."""
    raw = str(url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False

    host = parsed.hostname.strip().lower().rstrip(".")
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return False
    try:
        ip_obj = ipaddress.ip_address(host)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False
    except ValueError:
        pass

    lower_path = (parsed.path or "").lower()
    lower_full = raw.lower()
    if (
        lower_path.endswith((".m3u8", ".mpd"))
        or "manifest.m3u8" in lower_full
        or ".mpd?" in lower_full
    ):
        return False
    return True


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
        for pattern in ("src_*", "ckpt_*", "audio_*", "shard_*", "asr_*", "dub_*", "speech_env_*", "vidsync_*"):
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
