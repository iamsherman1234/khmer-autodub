"""Standalone Colab T4 NVENC video muxer and direct Pixeldrain uploader."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36"
)
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)
MP4_SAFE_AUDIO_CODECS = frozenset({"aac", "mp3", "alac"})
MUX_TEXT_SUB_CODECS = frozenset({"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"})
_ISO2_TO_ISO3 = {
    "en": "eng",
    "hi": "hin",
    "zh": "zho",
    "ko": "kor",
    "ja": "jpn",
    "th": "tha",
    "fr": "fra",
    "es": "spa",
    "km": "khm",
    "kh": "khm",
    "chi": "zho",
    "fre": "fra",
}


def _norm_lang3(raw: str | None, default: str = "und") -> str:
    clean = str(raw or "").strip().lower()
    if not clean or clean in {"auto", "und"}:
        return default
    if clean in _ISO2_TO_ISO3:
        return _ISO2_TO_ISO3[clean]
    if len(clean) == 3 and clean.isalpha():
        return clean
    if len(clean) >= 2 and clean[:2] in _ISO2_TO_ISO3:
        return _ISO2_TO_ISO3[clean[:2]]
    return default


def probe_selected_audio_stream(
    media_path: Path, audio_lang: str | None = None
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
    except Exception:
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


def probe_embedded_text_subtitles(media_path: Path) -> list[dict[str, str]]:
    """Return embedded text subtitle streams eligible for MP4 mov_text muxing."""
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
    except Exception:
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


def probe_duration_s(media_path: Path) -> float:
    """Return container duration in seconds via ffprobe, or 0.0 if unreadable."""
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
        val = float(out)
        return val if val > 0 else 0.0
    except Exception:
        return 0.0


def probe_nvenc_support() -> bool:
    """Return True if local FFmpeg can encode H.264 via h264_nvenc hardware silicon."""
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=256x256:rate=10:duration=0.2",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "fast",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15.0,
        )
        return res.returncode == 0
    except Exception:
        return False


def _probe_range_total(url: str, timeout: float = 15.0) -> tuple[bool, int | None]:
    req = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-0", "User-Agent": BROWSER_UA},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            cr = resp.headers.get("Content-Range") or ""
            m = _CONTENT_RANGE_RE.search(cr)
            if status == 206 and m:
                total = int(m.group(1))
                return (total > 0), (total if total > 0 else None)
            cl = resp.headers.get("Content-Length") or ""
            return False, (int(cl) if cl.isdigit() else None)
    except urllib.error.HTTPError as exc:
        exc.close()
        return False, None
    except Exception:
        return False, None


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError("short os.pwrite")
        written += n


def download_source_video(
    video_urls: list[str],
    dest_path: Path,
    expected_size: int | None = None,
    chunk_bytes: int = 32 * 1024 * 1024,
    workers: int = 4,
) -> Path:
    """Fetch source video into dest_path using parallel 206 byte ranges when supported."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None

    for raw_url in video_urls:
        url = str(raw_url or "").strip()
        if not url:
            continue
        is_stage = "/api/mux-stage/" in url
        dest_path.unlink(missing_ok=True)
        try:
            range_ok, total = _probe_range_total(url)
            if range_ok and total is not None and total > chunk_bytes:
                with dest_path.open("wb") as f:
                    f.truncate(total)
                ranges = [
                    (start, min(total - 1, start + chunk_bytes - 1))
                    for start in range(0, total, chunk_bytes)
                ]
                lock = threading.Lock()
                done_bytes = 0
                next_report_pct = 20
                fd = os.open(dest_path, os.O_WRONLY)
                try:
                    def _fetch_range(rng: tuple[int, int]) -> None:
                        nonlocal done_bytes, next_report_pct
                        start, end = rng
                        expected_len = end - start + 1
                        last_chunk_err: Exception | None = None
                        for attempt in range(4):
                            try:
                                req = urllib.request.Request(
                                    url,
                                    headers={
                                        "Range": f"bytes={start}-{end}",
                                        "User-Agent": BROWSER_UA,
                                    },
                                )
                                with urllib.request.urlopen(req, timeout=90.0) as resp:
                                    if getattr(resp, "status", 200) != 206:
                                        raise RuntimeError(f"Expected 206 range response, got {getattr(resp, 'status', 0)}")
                                    payload = resp.read()
                                if len(payload) != expected_len:
                                    raise RuntimeError(f"Short range read {len(payload)} != {expected_len}")
                                _pwrite_all(fd, payload, start)
                                with lock:
                                    done_bytes += len(payload)
                                    pct = int((done_bytes * 100) / total)
                                    if pct >= next_report_pct or done_bytes == total:
                                        while next_report_pct <= pct:
                                            next_report_pct += 20
                                        print(
                                            f"[mux] Colab fetched source video: "
                                            f"{done_bytes / (1024 * 1024):.0f}/{total / (1024 * 1024):.0f} MB ({pct}%)",
                                            flush=True,
                                        )
                                return
                            except Exception as exc:
                                last_chunk_err = exc
                                if attempt < 3:
                                    time.sleep(1.0 * (2**attempt))
                        raise RuntimeError(f"Range download failed [{start}-{end}]: {last_chunk_err}")

                    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                        list(ex.map(_fetch_range, ranges))
                finally:
                    os.close(fd)
            else:
                res = subprocess.run(
                    [
                        "curl",
                        "-fSL",
                        "--retry",
                        "4",
                        "--retry-delay",
                        "2",
                        "-A",
                        BROWSER_UA,
                        "-o",
                        str(dest_path),
                        url,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=900.0,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"curl failed ({res.returncode}): {res.stdout[-300:]}")

            if not dest_path.is_file():
                raise RuntimeError("Downloaded file missing")
            actual_size = dest_path.stat().st_size
            if is_stage and expected_size is not None and actual_size != expected_size:
                raise RuntimeError(f"Staged size mismatch ({actual_size} != {expected_size})")
            if not is_stage and actual_size < 65536:
                raise RuntimeError(f"Downloaded media too small ({actual_size} bytes)")
            if probe_duration_s(dest_path) <= 0:
                raise RuntimeError("ffprobe reported 0s media duration")
            return dest_path
        except Exception as exc:
            last_err = exc
            dest_path.unlink(missing_ok=True)
            print(f"[mux] Source fetch candidate failed ({exc}); trying next...", flush=True)

    raise RuntimeError(f"All source download URLs failed: {last_err}")


def _run_ffmpeg_mux(cmd: list[str], dur_s: float, label: str) -> None:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: deque[str] = deque(maxlen=40)
    last_log = 0.0
    cur_speed = "?"
    cur_us = 0
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("out_time_us="):
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                cur_us = int(val)
        elif line.startswith("speed="):
            cur_speed = line.split("=", 1)[1].strip() or "?"
        elif line == "progress=end" or line.startswith("out_time_ms="):
            pass
        else:
            tail.append(line)

        now = time.monotonic()
        if dur_s > 0 and line.startswith("speed=") and (now - last_log) >= 8.0:
            pct = min(99, max(0, int(((cur_us / 1_000_000.0) / dur_s) * 100.0)))
            print(f"[mux] Colab {label}: {pct}% (speed={cur_speed})", flush=True)
            last_log = now

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg {label} failed ({rc}): {' | '.join(tail)}")
    print(f"[mux] Colab {label}: 100% (speed={cur_speed})", flush=True)


def encode_mux_mp4(
    video_path: Path,
    dub_audio_path: Path,
    out_path: Path,
    max_seconds: float | None = None,
    max_bytes: int | None = None,
    prefer_nvenc: bool = True,
    *,
    orig_audio_lang: str = "eng",
    khmer_srt_path: Path | None = None,
    orig_srt_path: Path | None = None,
    orig_sub_lang: str = "eng",
) -> str:
    """Encode video with Khmer dub + original audio and Khmer + original subtitles using T4 NVENC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dur = probe_duration_s(video_path)
    dur_s = min(raw_dur, max_seconds) if (max_seconds is not None and raw_dur > 0) else raw_dur
    trim_args = ["-t", str(max_seconds)] if max_seconds is not None else []

    orig_a = probe_selected_audio_stream(video_path, orig_audio_lang)
    a1_lang = _norm_lang3(orig_audio_lang, default=_norm_lang3((orig_a or {}).get("language"), "und"))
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
    s_orig_lang = _norm_lang3(orig_sub_lang, default=a1_lang)

    raw_emb_subs = probe_embedded_text_subtitles(video_path)
    emb_subs: list[dict[str, str]] = []
    for sub in raw_emb_subs:
        sl = (sub.get("language") or "").strip().lower()
        sl3 = _norm_lang3(sl, "und")
        if has_km_srt and (sl.startswith("kh") or sl.startswith("km") or sl3 == "khm"):
            continue
        if has_orig_srt:
            if sl3 == s_orig_lang and s_orig_lang != "und":
                continue
            if sl in {"", "und"} and s_orig_lang == "eng":
                continue
        emb_subs.append(sub)

    attempts: list[tuple[str, list[str], list[str]]] = []
    if prefer_nvenc and probe_nvenc_support():
        nv_vargs = [
            "-vf",
            "format=yuv420p",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "fast",
            "-rc",
            "vbr",
            "-cq",
            "22",
            "-b:v",
            "0",
        ]
        attempts.append(("h264_nvenc", ["-hwaccel", "auto"], nv_vargs))
        attempts.append(("h264_nvenc", [], nv_vargs))
    attempts.append(
        (
            "libx264",
            [],
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"],
        )
    )

    def _build_mux_cmd(
        pre_args: list[str], v_args: list[str], use_emb_subs: list[dict[str, str]]
    ) -> list[str]:
        cmd = [
            "ffmpeg",
            "-y",
            *pre_args,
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

        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        if orig_a is not None:
            cmd.extend(["-map", orig_a["map"]])

        sub_meta: list[str] = []
        sub_out_idx = 0
        if km_sub_idx is not None:
            cmd.extend(["-map", f"{km_sub_idx}:0"])
            sub_meta.extend(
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
            sub_meta.extend(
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
            es_lang = _norm_lang3(es.get("language"), "und")
            es_title = (es.get("title") or "Original").replace("=", " ")
            sub_meta.extend(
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
            if orig_a["codec"] in MP4_SAFE_AUDIO_CODECS:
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
            cmd.extend(["-c:s", "mov_text"])
            cmd.extend(sub_meta)
        cmd.extend(["-movflags", "+faststart", "-nostats", "-progress", "pipe:1", str(out_path)])
        return cmd

    used_enc = ""
    last_exc: Exception | None = None
    for enc_name, pre_args, v_args in attempts:
        label = "NVENC mux" if enc_name == "h264_nvenc" else "libx264 mux"
        out_path.unlink(missing_ok=True)
        try:
            _run_ffmpeg_mux(_build_mux_cmd(pre_args, v_args, emb_subs), dur_s, label)
            if out_path.is_file() and out_path.stat().st_size > 0 and probe_duration_s(out_path) > 0:
                used_enc = enc_name
                break
            raise RuntimeError("Output MP4 empty or invalid")
        except Exception as exc:
            if emb_subs:
                out_path.unlink(missing_ok=True)
                try:
                    print(
                        f"[mux] Retrying {label} without embedded container subtitles...",
                        flush=True,
                    )
                    _run_ffmpeg_mux(_build_mux_cmd(pre_args, v_args, []), dur_s, label)
                    if out_path.is_file() and out_path.stat().st_size > 0 and probe_duration_s(out_path) > 0:
                        used_enc = enc_name
                        break
                except Exception as exc2:
                    exc = exc2
            last_exc = exc
            out_path.unlink(missing_ok=True)
            print(f"[mux] Encoder attempt ({enc_name}, pre={pre_args}) failed: {exc}", flush=True)

    if not used_enc:
        raise RuntimeError(f"All mux encode attempts failed: {last_exc}")

    if max_bytes is not None and out_path.stat().st_size > max_bytes:
        size_gb = out_path.stat().st_size / 1e9
        limit_gb = max_bytes / 1e9
        print(
            f"[mux] Output {size_gb:.2f} GB exceeds cap ({limit_gb:.2f} GB); compacting on Colab...",
            flush=True,
        )
        compact_tmp = out_path.with_name(f".compact_{out_path.name}")
        compact_attempts: list[tuple[str, list[str], list[str]]] = []
        if used_enc == "h264_nvenc":
            nv_compact = [
                "-vf",
                "scale='min(1280,iw)':-2,format=yuv420p",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "fast",
                "-rc",
                "vbr",
                "-cq",
                "24",
                "-b:v",
                "0",
            ]
            compact_attempts.append(("h264_nvenc", ["-hwaccel", "auto"], nv_compact))
            compact_attempts.append(("h264_nvenc", [], nv_compact))
        compact_attempts.append(
            (
                "libx264",
                [],
                [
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
                ],
            )
        )
        compacted = False
        for c_name, pre_args, v_args in compact_attempts:
            compact_tmp.unlink(missing_ok=True)
            cmd = [
                "ffmpeg",
                "-y",
                *pre_args,
                "-i",
                str(out_path),
                "-map",
                "0:v:0",
                "-map",
                "0:a",
                "-map",
                "0:s?",
                *v_args,
                "-c:a",
                "copy",
                "-c:s",
                "copy",
                "-movflags",
                "+faststart",
                "-nostats",
                "-progress",
                "pipe:1",
                str(compact_tmp),
            ]
            try:
                _run_ffmpeg_mux(cmd, dur_s, f"compact ({c_name})")
                if compact_tmp.is_file() and compact_tmp.stat().st_size > 0 and probe_duration_s(compact_tmp) > 0:
                    compact_tmp.replace(out_path)
                    used_enc = c_name
                    compacted = True
                    break
            except Exception as exc:
                print(f"[mux] Compact attempt ({c_name}) failed: {exc}", flush=True)
                compact_tmp.unlink(missing_ok=True)
        if not compacted:
            raise RuntimeError("Failed to compact oversized MP4 output")

    return used_enc


def upload_pixeldrain_direct(
    file_path: Path,
    upload_name: str | None = None,
    api_key: str = "",
) -> dict[str, str]:
    """Upload finished MP4 directly from Colab to Pixeldrain."""
    key = (api_key or os.environ.get("PIXELDRAIN_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("PIXELDRAIN_API_KEY not set in Colab worker environment")
    fname = (upload_name or file_path.name).replace('"', "").replace(";", "_")
    out = subprocess.check_output(
        [
            "curl",
            "-sS",
            "--retry",
            "3",
            "--retry-delay",
            "3",
            "-u",
            f":{key}",
            "-F",
            f"file=@{file_path};filename={fname}",
            "https://pixeldrain.com/api/file",
        ],
        text=True,
    )
    data = json.loads(out)
    if not data.get("success") or "id" not in data:
        raise RuntimeError(f"Pixeldrain upload failed: {out}")
    fid = str(data["id"])
    return {
        "id": fid,
        "url": f"https://pixeldrain.com/u/{fid}",
        "cdn": f"https://cdn.pixeldrain.eu.cc/{fid}",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Colab T4 NVENC MP4 muxer & Pixeldrain uploader")
    parser.add_argument("--video-file", default="", help="Local video file already uploaded to Colab")
    parser.add_argument("--video-url", action="append", default=[], help="Candidate URL to download source video")
    parser.add_argument("--expected-size", type=int, default=None, help="Expected source video byte size for staged URLs")
    parser.add_argument("--dub-audio", required=True, help="Path to stitched dubbed audio (.mka)")
    parser.add_argument("--output", required=True, help="Output MP4 path on Colab")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional trim duration in seconds")
    parser.add_argument("--max-bytes", type=int, default=None, help="Optional output byte size cap before compaction")
    parser.add_argument("--orig-audio-lang", default="eng", help="Preferred original audio stream language tag")
    parser.add_argument("--khmer-srt", default="", help="Optional Khmer SRT subtitle to embed as default")
    parser.add_argument("--orig-srt", default="", help="Optional original-language SRT subtitle to embed")
    parser.add_argument("--orig-sub-lang", default="eng", help="ISO-3 language tag for embedded original subtitle")
    parser.add_argument("--upload-pixeldrain", action="store_true", help="Upload output MP4 directly from Colab")
    parser.add_argument("--upload-name", default="", help="Filename to send in Pixeldrain multipart upload")
    parser.add_argument("--result-json", default="", help="Write JSON result summary to this path")
    parser.add_argument("--no-nvenc", action="store_true", help="Force libx264 instead of NVENC")
    parser.add_argument("--delete-after-upload", action="store_true", help="Delete output MP4 after direct Pixeldrain upload")
    args = parser.parse_args(argv)

    dub_audio = Path(args.dub_audio)
    out_path = Path(args.output)
    fetched_tmp = False
    if args.video_file:
        video_path = Path(args.video_file)
    elif args.video_url:
        video_path = out_path.with_name(f"_src_{os.getpid()}.media")
        download_source_video(
            args.video_url,
            video_path,
            expected_size=args.expected_size,
        )
        fetched_tmp = True
    else:
        raise ValueError("Provide either --video-file or --video-url")

    try:
        encoder = encode_mux_mp4(
            video_path=video_path,
            dub_audio_path=dub_audio,
            out_path=out_path,
            max_seconds=args.max_seconds,
            max_bytes=args.max_bytes,
            prefer_nvenc=not args.no_nvenc,
            orig_audio_lang=args.orig_audio_lang,
            khmer_srt_path=Path(args.khmer_srt) if args.khmer_srt else None,
            orig_srt_path=Path(args.orig_srt) if args.orig_srt else None,
            orig_sub_lang=args.orig_sub_lang,
        )
    finally:
        if fetched_tmp:
            video_path.unlink(missing_ok=True)

    size_bytes = out_path.stat().st_size
    result: dict[str, object] = {
        "encoder": encoder,
        "size_bytes": size_bytes,
        "output_path": str(out_path),
    }

    if args.upload_pixeldrain:
        print(f"[mux] Uploading {size_bytes / (1024 * 1024):.1f} MB MP4 from Colab -> Pixeldrain...", flush=True)
        pd_info = upload_pixeldrain_direct(out_path, upload_name=args.upload_name or out_path.name)
        result["pixeldrain"] = pd_info
        if args.delete_after_upload:
            out_path.unlink(missing_ok=True)

    if args.result_json:
        res_p = Path(args.result_json)
        res_p.parent.mkdir(parents=True, exist_ok=True)
        res_p.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
