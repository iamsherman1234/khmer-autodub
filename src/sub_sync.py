"""Embedded subtitle extraction and forced audio/packet timeline alignment."""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from autosub_client import AutosubClient
from khmer_text import (
    _ASTERISK_STAGE_RE,
    _INLINE_STAGE_BRACKET_RE,
    _NONVERBAL_KEYWORD_RE,
    _STAGE_DIRECTION_KEYWORD_RE,
    is_music_lyric_cue,
    is_passthrough_vocal_cue,
)
from media_utils import (
    probe_media_duration_ms,
    resolve_source_language_codes,
    select_audio_map,
)
from srt_utils import SubtitleCue, parse_subtitles
from stremio_addon_client import StremioAddonClient, split_media_base_and_episode

VALID_SUBTITLE_SOURCES = (
    "autosub",
    "video-auto",
    "video-extract",
    "autosub-sync",
    "transcribe",
)
VIDEO_LOCKED_SUBTITLE_SOURCES = frozenset({"video-auto", "video-extract", "autosub-sync"})
TEXT_SUB_CODECS = frozenset({"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text", "ttml"})
BITMAP_SUB_CODECS = frozenset({"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"})

DEFAULT_BIN_MS = 50
_ASS_DRAWING_RE = re.compile(r"^m\s+-?\d+(?:\.\d+)?\s+-?\d+[\s\d.mlbcsp-]+$", re.IGNORECASE)
_FORCED_TITLE_RE = re.compile(
    r"\b(?:forced|signs?(?:\s*(?:&|and)\s*songs?)?|songs?\s*only|commentary)\b",
    re.IGNORECASE,
)
_SDH_TITLE_RE = re.compile(r"\b(?:sdh|cc|hi|hearing)\b", re.IGNORECASE)
_FORCED_SUB_META_RE = re.compile(
    r"\bforced\b|foreign\s+parts|\d[a-z]{0,4}forced\b|\b(?:eng?|fre|spa|sub)forced\b",
    re.IGNORECASE,
)
_ISO_LANG_ALIAS: dict[str, str] = {
    "km": "khm",
    "kh": "khm",
    "khm": "khm",
    "khmer": "khm",
    "cambodian": "khm",
    "en": "eng",
    "eng": "eng",
    "english": "eng",
    "hi": "hin",
    "hin": "hin",
    "hindi": "hin",
    "ta": "tam",
    "tam": "tam",
    "tamil": "tam",
    "te": "tel",
    "tel": "tel",
    "telugu": "tel",
    "zh": "zho",
    "chi": "zho",
    "zho": "zho",
    "chinese": "zho",
    "mandarin": "zho",
    "ko": "kor",
    "kor": "kor",
    "korean": "kor",
    "ja": "jpn",
    "jpn": "jpn",
    "japanese": "jpn",
    "th": "tha",
    "tha": "tha",
    "thai": "tha",
    "fr": "fra",
    "fre": "fra",
    "fra": "fra",
    "french": "fra",
    "es": "spa",
    "spa": "spa",
    "spanish": "spa",
    "und": "und",
    "auto": "und",
}
_FPS_SCALES = (
    1.0,
    24.0 / 23.976,
    23.976 / 24.0,
    25.0 / 23.976,
    23.976 / 25.0,
    25.0 / 24.0,
    24.0 / 25.0,
)
_TAG_TOKEN_RE = re.compile(r"[\[(][^\])]{1,80}[\])]|\*[^*]{1,80}\*")
_WS_RE = re.compile(r"\s+")
_SPEECH_ENV_SCALE = 1.5
_DEFAULT_HTTP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36"
)


def _normalize_iso3(raw: str | None) -> str:
    clean = re.sub(r"[^a-z]+", "", str(raw or "").strip().lower())
    if not clean:
        return "und"
    if clean in _ISO_LANG_ALIAS:
        return _ISO_LANG_ALIAS[clean]
    if len(clean) in (2, 3):
        _, _, iso3 = resolve_source_language_codes(clean)
        return iso3
    return "und"


def format_srt_timestamp(ms: int) -> str:
    """Format millisecond timestamp into SRT 'HH:MM:SS,mmm'."""
    clamped = max(0, int(round(ms)))
    hrs, rem = divmod(clamped, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def serialize_srt_cues(cues: list[SubtitleCue]) -> str:
    """Serialize ordered SubtitleCue items into UTF-8 SRT text."""
    blocks = [
        f"{idx}\n{format_srt_timestamp(c.start_ms)} --> {format_srt_timestamp(c.end_ms)}\n{c.text.strip()}\n"
        for idx, c in enumerate(cues, 1)
        if c.text.strip() and c.end_ms > c.start_ms
    ]
    return "\n".join(blocks)


def write_srt_cues(cues: list[SubtitleCue], dest: Path) -> Path:
    """Write SubtitleCue list to disk as UTF-8 SRT."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(serialize_srt_cues(cues), encoding="utf-8")
    return dest


def is_khmer_cues(cues: list[SubtitleCue]) -> bool:
    """Return True when at least 35% of script characters across cues are Khmer."""
    khmer_chars = 0
    total_chars = 0
    for cue in cues:
        for ch in cue.text:
            code = ord(ch)
            if 0x1780 <= code <= 0x17FF:
                khmer_chars += 1
                total_chars += 1
            elif ch.isalpha():
                total_chars += 1
    if total_chars == 0:
        return False
    return (khmer_chars / total_chars) >= 0.35


def _is_preserved_tag(tag_text: str) -> bool:
    return bool(_NONVERBAL_KEYWORD_RE.search(tag_text) or _STAGE_DIRECTION_KEYWORD_RE.search(tag_text))


def clean_extracted_cues(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Drop ASS vector drawings and pure environmental SFX cues while keeping dialogue, lyrics, and vocal tags."""
    out: list[SubtitleCue] = []
    for cue in cues:
        text = cue.text.strip()
        if not text or cue.end_ms <= cue.start_ms:
            continue
        if _ASS_DRAWING_RE.match(text):
            continue
        if is_music_lyric_cue(text) or is_passthrough_vocal_cue(text):
            out.append(SubtitleCue(index=len(out) + 1, start_ms=cue.start_ms, end_ms=cue.end_ms, text=text))
            continue

        tags = _INLINE_STAGE_BRACKET_RE.findall(text) + _ASTERISK_STAGE_RE.findall(text)
        if tags:
            leftover = _ASTERISK_STAGE_RE.sub(" ", _INLINE_STAGE_BRACKET_RE.sub(" ", text))
            leftover_stripped = re.sub(r"[-–—\s.!?,។…:;\"']+", "", leftover)
            if not leftover_stripped:
                if not any(_is_preserved_tag(t) for t in tags):
                    continue
            else:
                def _keep_or_drop_tag(match: re.Match[str]) -> str:
                    tok = match.group(0)
                    return tok if _is_preserved_tag(tok) else " "

                text = _WS_RE.sub(" ", _TAG_TOKEN_RE.sub(_keep_or_drop_tag, text)).strip()
                if not text:
                    continue

        out.append(SubtitleCue(index=len(out) + 1, start_ms=cue.start_ms, end_ms=cue.end_ms, text=text))
    return out


def probe_subtitle_streams(video_path: Path) -> list[dict[str, Any]]:
    """Inspect embedded subtitle streams in video_path via ffprobe."""
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "s",
                "-show_entries",
                "stream=index,codec_name:stream_disposition=default,forced,hearing_impaired,captions,comment:stream_tags=language,title",
                "-of",
                "json",
                str(video_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        streams = json.loads(raw).get("streams") or []
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        return []

    out: list[dict[str, Any]] = []
    for s in streams:
        if not isinstance(s, dict) or "index" not in s:
            continue
        codec = str(s.get("codec_name") or "").strip().lower()
        if codec in TEXT_SUB_CODECS:
            kind = "text"
        elif codec in BITMAP_SUB_CODECS:
            kind = "bitmap"
        else:
            kind = "other"
        disp = s.get("disposition") if isinstance(s.get("disposition"), dict) else {}
        tags = s.get("tags") if isinstance(s.get("tags"), dict) else {}
        title = str(tags.get("title") or "").strip()
        lang = _normalize_iso3(str(tags.get("language") or ""))
        forced = bool(disp.get("forced") == 1 or _FORCED_TITLE_RE.search(title))
        sdh = bool(
            disp.get("hearing_impaired") == 1
            or disp.get("captions") == 1
            or _SDH_TITLE_RE.search(title)
        )
        out.append(
            {
                "index": int(s["index"]),
                "codec": codec,
                "kind": kind,
                "lang": lang,
                "title": title,
                "forced": forced,
                "sdh": sdh,
                "default": bool(disp.get("default") == 1),
            }
        )
    return out


def _lang_rank(stream_lang: str, preferred_lang: str) -> int:
    if stream_lang == "khm":
        return 0
    pref = _normalize_iso3(preferred_lang)
    if pref and pref != "und" and stream_lang == pref:
        return 1
    if stream_lang == "eng":
        return 2
    if not stream_lang or stream_lang == "und":
        return 3
    return 4


def _is_sparse_cue_set(cues: list[SubtitleCue], media_dur_ms: int) -> bool:
    if media_dur_ms < 600_000:
        return False
    min_expected = max(8, int((media_dur_ms / 60_000.0) * 0.6))
    return len(cues) < min_expected


def extract_embedded_subtitle(
    video_path: Path,
    tmp_dir: Path,
    preferred_lang: str = "eng",
) -> dict[str, Any] | None:
    """Extract the best full text subtitle track (sidecar or embedded container stream)."""
    for ext in (".srt", ".vtt"):
        sidecar = video_path.with_name(f"{video_path.name}.sidecar{ext}")
        if sidecar.is_file() and sidecar.stat().st_size > 0:
            raw_text = sidecar.read_text(encoding="utf-8", errors="replace")
            cues = clean_extracted_cues(parse_subtitles(raw_text))
            if cues:
                kh = is_khmer_cues(cues)
                pref_iso = _normalize_iso3(preferred_lang)
                return {
                    "cues": cues,
                    "lang": "khm" if kh else (pref_iso if pref_iso != "und" else "eng"),
                    "is_khmer": kh,
                    "stream_index": -1,
                    "codec": "sidecar",
                    "title": "manifest_sidecar",
                }

    text_streams = [s for s in probe_subtitle_streams(video_path) if s["kind"] == "text"]
    if not text_streams:
        return None

    text_streams.sort(
        key=lambda s: (
            1 if s["forced"] else 0,
            _lang_rank(s["lang"], preferred_lang),
            1 if s["sdh"] else 0,
            0 if s["default"] else 1,
            s["index"],
        )
    )
    media_dur_ms = probe_media_duration_ms(video_path)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sparse_fallback: dict[str, Any] | None = None

    for stream in text_streams[:4]:
        out_srt = tmp_dir / f"embedded_s{stream['index']}.srt"
        out_srt.unlink(missing_ok=True)
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(video_path),
                "-map",
                f"0:{stream['index']}",
                "-c:s",
                "srt",
                str(out_srt),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180,
            check=False,
        )
        if res.returncode != 0 or not out_srt.is_file() or out_srt.stat().st_size == 0:
            continue
        raw_text = out_srt.read_text(encoding="utf-8", errors="replace")
        cues = clean_extracted_cues(parse_subtitles(raw_text))
        if not cues:
            continue
        kh = is_khmer_cues(cues)
        info = {
            "cues": cues,
            "lang": "khm" if kh else stream["lang"],
            "is_khmer": kh,
            "stream_index": stream["index"],
            "codec": stream["codec"],
            "title": stream["title"],
        }
        if not _is_sparse_cue_set(cues, media_dur_ms):
            return info
        if sparse_fallback is None:
            sparse_fallback = info

    return sparse_fallback


def _spans_to_activity_timeline(
    spans_ms: list[tuple[int, int]],
    total_ms: int,
    bin_ms: int = DEFAULT_BIN_MS,
) -> list[float]:
    n_bins = max(1, int(math.ceil(total_ms / bin_ms)))
    raw = [0.0] * n_bins
    for s_ms, e_ms in spans_ms:
        a = max(0, s_ms // bin_ms)
        b = min(n_bins, max(a + 1, int(math.ceil(e_ms / bin_ms))))
        for i in range(a, b):
            raw[i] = 1.0

    # Zero-center against a local 20s window and keep positive activity spikes.
    win = max(20, 20_000 // bin_ms)
    pref = [0.0] * (n_bins + 1)
    for i, v in enumerate(raw):
        pref[i + 1] = pref[i] + v
    out = [0.0] * n_bins
    half = win // 2
    for i in range(n_bins):
        lo = max(0, i - half)
        hi = min(n_bins, i + half)
        mean_v = (pref[hi] - pref[lo]) / max(1, hi - lo)
        d = raw[i] - mean_v
        out[i] = d if d > 0.0 else 0.0
    return out


def extract_bitmap_subtitle_timeline(
    video_path: Path,
    preferred_lang: str = "eng",
    bin_ms: int = DEFAULT_BIN_MS,
) -> list[float] | None:
    """Build a 50ms activity timeline from embedded bitmap subtitle packet timestamps (PGS/DVD)."""
    bitmap_streams = [
        s for s in probe_subtitle_streams(video_path) if s["kind"] == "bitmap" and not s["forced"]
    ]
    if not bitmap_streams:
        return None
    bitmap_streams.sort(
        key=lambda s: (
            _lang_rank(s["lang"], preferred_lang),
            1 if s["sdh"] else 0,
            0 if s["default"] else 1,
            s["index"],
        )
    )
    media_dur_ms = probe_media_duration_ms(video_path)

    for stream in bitmap_streams[:3]:
        try:
            raw = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    f"0:{stream['index']}",
                    "-show_entries",
                    "packet=pts_time,duration_time,size",
                    "-of",
                    "json",
                    str(video_path),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=25,
            )
            packets = json.loads(raw).get("packets") or []
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
            continue

        parsed_pkts: list[tuple[int, int, int]] = []
        for pkt in packets:
            if not isinstance(pkt, dict):
                continue
            pts_raw = pkt.get("pts_time")
            if pts_raw in (None, "N/A"):
                continue
            try:
                pts_ms = int(round(float(pts_raw) * 1000.0))
                dur_raw = pkt.get("duration_time")
                dur_ms = (
                    int(round(float(dur_raw) * 1000.0))
                    if dur_raw not in (None, "N/A")
                    else 0
                )
                size_b = int(pkt.get("size") or 0)
            except (TypeError, ValueError):
                continue
            if pts_ms >= 0:
                parsed_pkts.append((pts_ms, max(0, dur_ms), max(0, size_b)))

        if not parsed_pkts:
            continue
        parsed_pkts.sort(key=lambda item: item[0])

        spans: list[tuple[int, int]] = []
        is_pgs = stream["codec"] == "hdmv_pgs_subtitle"
        open_start_ms: int | None = None
        for idx, (pts_ms, dur_ms, size_b) in enumerate(parsed_pkts):
            next_pts_ms = parsed_pkts[idx + 1][0] if idx + 1 < len(parsed_pkts) else pts_ms + 3000
            if dur_ms > 50:
                spans.append((pts_ms, pts_ms + min(dur_ms, 8000)))
                open_start_ms = None
            elif is_pgs:
                if size_b >= 250:
                    if open_start_ms is not None and pts_ms > open_start_ms:
                        spans.append((open_start_ms, min(pts_ms, open_start_ms + 5000)))
                    open_start_ms = pts_ms
                else:
                    if open_start_ms is not None and pts_ms > open_start_ms:
                        spans.append((open_start_ms, min(pts_ms, open_start_ms + 5000)))
                        open_start_ms = None
            else:
                end_ms = min(next_pts_ms, pts_ms + 5000)
                if end_ms > pts_ms:
                    spans.append((pts_ms, end_ms))
        if open_start_ms is not None:
            spans.append((open_start_ms, open_start_ms + 3000))

        if len(spans) < 30:
            continue
        if media_dur_ms >= 600_000 and len(spans) < max(30, int((media_dur_ms / 60_000.0) * 0.6)):
            continue
        total_ms = max(media_dur_ms, max(e for _, e in spans) + 1000)
        return _spans_to_activity_timeline(spans, total_ms, bin_ms=bin_ms)

    return None


def extract_audio_speech_timeline(
    media_path: Path,
    *,
    audio_map: str = "",
    max_scan_seconds: float | None = None,
    cache_dir: Path | None = None,
    bin_ms: int = DEFAULT_BIN_MS,
) -> list[float]:
    """Compute a center-dominant 300-3200Hz speech activity envelope at `bin_ms` resolution."""
    cache_file: Path | None = None
    if cache_dir is not None and media_path.is_file():
        st = media_path.stat()
        key = hashlib.sha256(
            f"v1|{media_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{audio_map}|{max_scan_seconds}|{bin_ms}".encode("utf-8")
        ).hexdigest()[:16]
        cache_file = cache_dir / f"speech_env_{key}.bin"
        if cache_file.is_file() and cache_file.stat().st_size > 0:
            raw_bytes = cache_file.read_bytes()
            return [(b / 255.0) * _SPEECH_ENV_SCALE for b in raw_bytes]

    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-vn", "-i", str(media_path)]
    if audio_map:
        cmd.extend(["-map", audio_map])
    if max_scan_seconds is not None:
        cmd.extend(["-t", f"{max(1.0, float(max_scan_seconds)):.3f}"])
    cmd.extend(
        [
            "-af",
            "highpass=f=280,lowpass=f=3200",
            "-ar",
            "1600",
            "-ac",
            "2",
            "-f",
            "s16le",
            "-",
        ]
    )
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg speech timeline extraction failed ({res.returncode}): {err}")

    pcm = array.array("h")
    usable = (len(res.stdout) // 4) * 4
    if usable > 0:
        pcm.frombytes(res.stdout[:usable])
        if sys.byteorder != "little":
            pcm.byteswap()

    samples_per_bin = max(2, int(round(1600 * (bin_ms / 1000.0))) * 2)  # interleaved stereo int16
    n_bins = len(pcm) // samples_per_bin
    if n_bins <= 0:
        return []

    raw_vals = [0.0] * n_bins
    for b in range(n_bins):
        off = b * samples_per_bin
        m_acc = 0.0
        s_acc = 0.0
        count = 0
        for k in range(0, samples_per_bin, 4):
            l_val = pcm[off + k]
            r_val = pcm[off + k + 1]
            m = (l_val + r_val) * 0.5
            s = (l_val - r_val) * 0.5
            m_acc += m * m
            s_acc += s * s
            count += 1
        mid_db = 10.0 * math.log10(max(1.0, m_acc / max(1, count)))
        center_ratio = (m_acc + 400.0) / (m_acc + 3.0 * s_acc + 400.0)
        raw_vals[b] = mid_db * center_ratio

    # Subtract 20s local mean using prefix sums so quiet dialogue stands out.
    win = max(20, 20_000 // bin_ms)
    pref = [0.0] * (n_bins + 1)
    for i, v in enumerate(raw_vals):
        pref[i + 1] = pref[i] + v
    half = win // 2
    centered = [0.0] * n_bins
    positives: list[float] = []
    for i in range(n_bins):
        lo = max(0, i - half)
        hi = min(n_bins, i + half)
        local_mean = (pref[hi] - pref[lo]) / max(1, hi - lo)
        d = raw_vals[i] - local_mean
        if d > 0.0:
            centered[i] = d
            positives.append(d)

    if not positives:
        weights = [0.0] * n_bins
    else:
        positives.sort()
        p95 = positives[min(len(positives) - 1, int(len(positives) * 0.95))]
        if p95 <= 1e-6:
            weights = [0.0] * n_bins
        else:
            inv = 1.0 / p95
            weights = [min(_SPEECH_ENV_SCALE, v * inv) if v > 0.0 else 0.0 for v in centered]

    if cache_file is not None and cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        qbytes = bytes(
            max(0, min(255, int(round((v / _SPEECH_ENV_SCALE) * 255.0))))
            for v in weights
        )
        tmp_cache = cache_file.with_suffix(".tmp")
        tmp_cache.write_bytes(qbytes)
        tmp_cache.replace(cache_file)

    return weights


def build_video_reference_timeline(
    video_path: Path,
    audio_path: Path | None,
    *,
    audio_lang: str = "eng",
    max_seconds: float | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[float], str]:
    """Select bitmap subtitle packet timestamps when available, else center-speech audio envelope."""
    bmp = extract_bitmap_subtitle_timeline(video_path, preferred_lang=audio_lang or "eng")
    if bmp is not None:
        return bmp, "bitmap_sub_packets"

    if audio_path is not None and audio_path.is_file() and max_seconds is None:
        env = extract_audio_speech_timeline(audio_path, cache_dir=cache_dir)
        return env, "audio_speech_envelope"

    amap = select_audio_map(str(video_path), audio_lang)
    scan_sec = max(1800.0, float(max_seconds) + 600.0) if max_seconds is not None else None
    env = extract_audio_speech_timeline(
        video_path,
        audio_map=amap,
        max_scan_seconds=scan_sec,
        cache_dir=cache_dir,
    )
    return env, "video_speech_envelope"


def _even_subsample(items: list[SubtitleCue], limit: int) -> list[SubtitleCue]:
    if len(items) <= limit:
        return items
    step = len(items) / float(limit)
    return [items[min(len(items) - 1, int(i * step))] for i in range(limit)]


def _score_scaled_spans(
    pref: list[float],
    n_bins: int,
    spans_bins: list[tuple[int, int]],
    lag_bins: int,
    min_in_bounds: int,
) -> tuple[float, int]:
    energy = 0.0
    dur = 0
    hits = 0
    for s_b, e_b in spans_bins:
        a = s_b + lag_bins
        b = e_b + lag_bins
        if 0 <= a and b <= n_bins:
            energy += pref[b] - pref[a]
            dur += b - a
            hits += 1
    if hits < min_in_bounds or dur <= 0:
        return -1.0, hits
    return energy / dur, hits


def _build_monotonic_warp_fn(
    anchors: list[tuple[float, float]],
    extrap_scale: float,
) -> Callable[[int], int]:
    if not anchors:
        return lambda ms: int(round(ms * extrap_scale))

    def _warp(ms: int) -> int:
        x = float(ms)
        if len(anchors) == 1 or x <= anchors[0][0]:
            return int(round(anchors[0][1] + (x - anchors[0][0]) * extrap_scale))
        if x >= anchors[-1][0]:
            return int(round(anchors[-1][1] + (x - anchors[-1][0]) * extrap_scale))
        for idx in range(len(anchors) - 1):
            x0, y0 = anchors[idx]
            x1, y1 = anchors[idx + 1]
            if x0 <= x <= x1:
                dt = x1 - x0
                if dt <= 0:
                    return int(round(y0))
                frac = (x - x0) / dt
                return int(round(y0 + frac * (y1 - y0)))
        return int(round(anchors[-1][1] + (x - anchors[-1][0]) * extrap_scale))

    return _warp


def _warp_cues(
    cues: list[SubtitleCue],
    warp_fn: Callable[[int], int],
    full_duration_ms: int = 0,
) -> list[SubtitleCue]:
    if not cues:
        return []
    warped_items: list[tuple[int, int, int, int, str]] = []
    for c in cues:
        orig_dur = max(1, c.end_ms - c.start_ms)
        min_dur = max(120, min(orig_dur, 250))
        ns = max(0, int(warp_fn(c.start_ms)))
        ne = max(ns + min_dur, int(warp_fn(c.end_ms)))
        if full_duration_ms > 0 and ns > full_duration_ms + 2000:
            continue
        warped_items.append([ns, ne, c.start_ms, c.end_ms, c.text])  # type: ignore[arg-type]

    out: list[SubtitleCue] = []
    for idx, item in enumerate(warped_items):
        ns, ne, orig_s, _orig_e, text = item
        if idx > 0:
            prev_ns, prev_ne, _prev_os, prev_oe, prev_text = warped_items[idx - 1]
            if prev_oe <= orig_s and prev_ne > ns:
                trimmed_prev_ne = max(prev_ns + 120, ns - 10)
                if trimmed_prev_ne <= ns:
                    warped_items[idx - 1][1] = trimmed_prev_ne  # type: ignore[index]
                    out[-1] = SubtitleCue(index=out[-1].index, start_ms=prev_ns, end_ms=trimmed_prev_ne, text=prev_text)
                else:
                    min_dur = max(120, min(max(1, item[3] - orig_s), 250))
                    ns = trimmed_prev_ne
                    ne = max(ns + min_dur, ne)
                    item[0] = ns  # type: ignore[index]
                    item[1] = ne  # type: ignore[index]
        out.append(SubtitleCue(index=len(out) + 1, start_ms=ns, end_ms=ne, text=text))
    return out


def align_cues_to_timeline(
    cues: list[SubtitleCue],
    timeline: list[float],
    *,
    bin_ms: int = DEFAULT_BIN_MS,
    max_offset_ms: int = 240_000,
    full_duration_ms: int = 0,
) -> dict[str, Any]:
    """Align subtitle cues to a 50ms reference speech/subtitle timeline using multi-scale + piecewise search."""
    n_bins = len(timeline)
    identity_fn: Callable[[int], int] = lambda ms: ms
    if n_bins < 10 or not cues:
        return {
            "cues": list(cues),
            "applied": False,
            "already_synced": False,
            "reason": "empty_timeline",
            "offset_ms": 0,
            "scale": 1.0,
            "z_score": 0.0,
            "anchors": [],
            "warp_fn": identity_fn,
        }

    timeline_dur_ms = n_bins * bin_ms
    scoring_all = [
        SubtitleCue(index=i + 1, start_ms=c.start_ms, end_ms=min(c.end_ms, c.start_ms + 5000), text=c.text)
        for i, c in enumerate(cues)
        if c.end_ms > c.start_ms
        and not is_music_lyric_cue(c.text)
        and c.start_ms <= timeline_dur_ms + max_offset_ms
        and c.end_ms >= -max_offset_ms
    ]
    if len(scoring_all) < 3:
        return {
            "cues": list(cues),
            "applied": False,
            "already_synced": False,
            "reason": "too_few_cues",
            "offset_ms": 0,
            "scale": 1.0,
            "z_score": 0.0,
            "anchors": [],
            "warp_fn": identity_fn,
        }

    pref = [0.0] * (n_bins + 1)
    for i, v in enumerate(timeline):
        pref[i + 1] = pref[i] + v

    covered_span_ms = scoring_all[-1].end_ms - scoring_all[0].start_ms
    scales = (1.0,) if covered_span_ms < 600_000 else _FPS_SCALES
    sample = _even_subsample(scoring_all, 600)
    min_in_bounds = max(3, int(len(sample) * 0.45))
    max_lag_bins = max(4, int(max_offset_ms // bin_ms))
    coarse_step = 4

    coarse_candidates: list[tuple[float, float, float, int]] = []  # (adj_score, raw_score, scale, lag_bins)
    base_scale_scores: list[float] = []
    for scale in scales:
        spans_b = [
            (
                int(round((c.start_ms * scale) / bin_ms)),
                max(int(round((c.start_ms * scale) / bin_ms)) + 1, int(round((c.end_ms * scale) / bin_ms))),
            )
            for c in sample
        ]
        scale_bonus = 1.005 if scale == 1.0 else 1.0
        local_best: tuple[float, float, int] | None = None
        for lag in range(-max_lag_bins, max_lag_bins + 1, coarse_step):
            raw_sc, _hits = _score_scaled_spans(pref, n_bins, spans_b, lag, min_in_bounds)
            if raw_sc < 0.0:
                continue
            if scale == 1.0:
                base_scale_scores.append(raw_sc)
            adj_sc = raw_sc * scale_bonus
            if local_best is None or adj_sc > local_best[0]:
                local_best = (adj_sc, raw_sc, lag)
        if local_best is not None:
            coarse_candidates.append((local_best[0], local_best[1], scale, local_best[2]))

    if not coarse_candidates or not base_scale_scores:
        return {
            "cues": list(cues),
            "applied": False,
            "already_synced": False,
            "reason": "no_overlap",
            "offset_ms": 0,
            "scale": 1.0,
            "z_score": 0.0,
            "anchors": [],
            "warp_fn": identity_fn,
        }

    mean_base = sum(base_scale_scores) / len(base_scale_scores)
    var_base = sum((x - mean_base) ** 2 for x in base_scale_scores) / len(base_scale_scores)
    std_base = math.sqrt(var_base) or 1e-9

    coarse_candidates.sort(key=lambda item: item[0], reverse=True)
    fine_pool = _even_subsample(scoring_all, 2500)
    fine_min_hits = max(3, int(len(fine_pool) * 0.45))

    best_adj = -1.0
    best_raw = -1.0
    best_scale = 1.0
    best_lag_bins = 0

    for _cadj, _craw, scale, c_lag in coarse_candidates[:3]:
        spans_b = [
            (
                int(round((c.start_ms * scale) / bin_ms)),
                max(int(round((c.start_ms * scale) / bin_ms)) + 1, int(round((c.end_ms * scale) / bin_ms))),
            )
            for c in fine_pool
        ]
        scale_bonus = 1.005 if scale == 1.0 else 1.0
        for lag in range(c_lag - 12, c_lag + 13):
            raw_sc, _hits = _score_scaled_spans(pref, n_bins, spans_b, lag, fine_min_hits)
            if raw_sc < 0.0:
                continue
            adj_sc = raw_sc * scale_bonus
            if adj_sc > best_adj:
                best_adj = adj_sc
                best_raw = raw_sc
                best_scale = scale
                best_lag_bins = lag

    if best_raw < 0.0:
        return {
            "cues": list(cues),
            "applied": False,
            "already_synced": False,
            "reason": "no_fine_match",
            "offset_ms": 0,
            "scale": 1.0,
            "z_score": 0.0,
            "anchors": [],
            "warp_fn": identity_fn,
        }

    best_offset_ms = best_lag_bins * bin_ms
    z_score = (best_raw - mean_base) / std_base

    if z_score < 2.5:
        return {
            "cues": list(cues),
            "applied": False,
            "already_synced": False,
            "reason": "low_confidence",
            "offset_ms": best_offset_ms,
            "scale": best_scale,
            "z_score": round(z_score, 3),
            "anchors": [],
            "warp_fn": identity_fn,
        }

    # Piecewise windowed cut-shift refinement (6-minute windows, +/-45s residual search).
    win_ms = 360_000
    windows: list[list[SubtitleCue]] = []
    if scoring_all:
        cur_start = scoring_all[0].start_ms
        cur_win: list[SubtitleCue] = []
        for c in scoring_all:
            if cur_win and c.start_ms - cur_start >= win_ms:
                windows.append(cur_win)
                cur_win = []
                cur_start = c.start_ms
            cur_win.append(c)
        if cur_win:
            if windows and len(cur_win) < 20:
                windows[-1].extend(cur_win)
            else:
                windows.append(cur_win)

    anchors: list[tuple[float, float]] = []
    max_abs_delta_ms = 0
    if len(windows) >= 2:
        prev_delta = 0
        for w in windows:
            center_ms = float((w[0].start_ms + w[-1].end_ms) * 0.5)
            w_spans = [
                (
                    int(round((c.start_ms * best_scale + best_offset_ms) / bin_ms)),
                    max(
                        int(round((c.start_ms * best_scale + best_offset_ms) / bin_ms)) + 1,
                        int(round((c.end_ms * best_scale + best_offset_ms) / bin_ms)),
                    ),
                )
                for c in w
            ]
            w_min_hits = max(3, int(len(w_spans) * 0.45))
            w_scores: list[float] = []
            w_best_sc = -1.0
            w_best_delta = prev_delta
            score_prev, _ = _score_scaled_spans(pref, n_bins, w_spans, prev_delta, w_min_hits)
            for d in range(-900, 901, 2):
                sc, _ = _score_scaled_spans(pref, n_bins, w_spans, d, w_min_hits)
                if sc < 0.0:
                    continue
                w_scores.append(sc)
                if sc > w_best_sc:
                    w_best_sc = sc
                    w_best_delta = d
            for d in range(w_best_delta - 3, w_best_delta + 4):
                sc, _ = _score_scaled_spans(pref, n_bins, w_spans, d, w_min_hits)
                if sc > w_best_sc:
                    w_best_sc = sc
                    w_best_delta = d

            chosen_delta = prev_delta
            if w_scores and w_best_sc >= 0.0:
                wm = sum(w_scores) / len(w_scores)
                wv = sum((x - wm) ** 2 for x in w_scores) / len(w_scores)
                ws = math.sqrt(wv) or 1e-9
                zw = (w_best_sc - wm) / ws
                if score_prev < 0.0 or (zw >= 3.5 and w_best_sc >= score_prev + 0.30 * ws):
                    chosen_delta = w_best_delta
            prev_delta = chosen_delta
            delta_ms = chosen_delta * bin_ms
            max_abs_delta_ms = max(max_abs_delta_ms, abs(delta_ms))
            mapped_y = center_ms * best_scale + best_offset_ms + float(delta_ms)
            if anchors:
                prev_t, prev_y = anchors[-1]
                dt = center_ms - prev_t
                if dt > 0:
                    mapped_y = max(prev_y + 0.80 * dt, min(prev_y + 1.25 * dt, mapped_y))
            anchors.append((center_ms, mapped_y))

    already_synced = (
        abs(best_offset_ms) < 100
        and abs(best_scale - 1.0) < 1e-4
        and max_abs_delta_ms < 150
    )
    if already_synced:
        return {
            "cues": list(cues),
            "applied": False,
            "already_synced": True,
            "reason": "already_synced",
            "offset_ms": best_offset_ms,
            "scale": best_scale,
            "z_score": round(z_score, 3),
            "anchors": anchors,
            "warp_fn": identity_fn,
        }

    if anchors:
        warp_fn = _build_monotonic_warp_fn(anchors, best_scale)
    else:
        warp_fn = lambda ms, _s=best_scale, _o=best_offset_ms: int(round(ms * _s + _o))

    warped_cues = _warp_cues(cues, warp_fn, full_duration_ms=full_duration_ms)
    return {
        "cues": warped_cues,
        "applied": True,
        "already_synced": False,
        "reason": "aligned",
        "offset_ms": best_offset_ms,
        "scale": best_scale,
        "z_score": round(z_score, 3),
        "anchors": anchors,
        "warp_fn": warp_fn,
    }


def compute_opensubtitles_hash(video_path: Path) -> tuple[str, int] | None:
    """Compute standard 64-bit OpenSubtitles movie hash and file size in bytes."""
    if not video_path.is_file():
        return None
    size = video_path.stat().st_size
    if size < 131072:
        return None
    mask = 0xFFFFFFFFFFFFFFFF
    chunk = 65536
    checksum = size & mask
    try:
        with video_path.open("rb") as fh:
            for pos in (0, size - chunk):
                fh.seek(pos)
                buf = fh.read(chunk)
                if len(buf) != chunk:
                    return None
                for val in struct.unpack("<8192Q", buf):
                    checksum = (checksum + val) & mask
    except OSError:
        return None
    return f"{checksum:016x}", size


def _fetch_json_url(url: str, timeout: float = 8.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _DEFAULT_HTTP_UA, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, dict) else {}


def _download_text_url(url: str, timeout: float = 12.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _DEFAULT_HTTP_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def _resolve_imdb_lookup_id(media_id: str) -> tuple[str, str]:
    clean = (media_id or "").strip()
    if not clean:
        return "", "movie"
    base_id, has_ep = split_media_base_and_episode(clean)
    media_type = "series" if has_ep else "movie"
    if base_id.lower().startswith("tt"):
        return clean, media_type
    if base_id.lower().startswith("tmdb:"):
        try:
            imdb_id = str(
                StremioAddonClient().get_media_metadata(clean, media_type).get("imdb_id") or ""
            ).strip()
            if imdb_id.startswith("tt"):
                return imdb_id + clean[len(base_id) :], media_type
        except Exception:
            pass
    return "", media_type


def fetch_external_subtitle_candidates(
    media_id: str,
    *,
    video_path: Path | None = None,
    preferred_lang: str = "eng",
    max_candidates: int = 5,
) -> list[dict[str, Any]]:
    """Fetch and parse top distinct non-forced OpenSubtitles v3 subtitle candidates."""
    lookup_id, media_type = _resolve_imdb_lookup_id(media_id)
    if not lookup_id:
        return []

    stremio_type = "series" if media_type == "series" else "movie"
    encoded_id = urllib.parse.quote(lookup_id, safe="")
    endpoints: list[str] = []
    if video_path is not None and video_path.is_file():
        hres = compute_opensubtitles_hash(video_path)
        if hres is not None:
            vhash, vsize = hres
            extra = urllib.parse.urlencode({"videoHash": vhash, "videoSize": str(vsize)})
            endpoints.append(
                f"https://opensubtitles-v3.strem.io/subtitles/{stremio_type}/{encoded_id}/{extra}.json"
            )
    endpoints.append(f"https://opensubtitles-v3.strem.io/subtitles/{stremio_type}/{encoded_id}.json")

    raw_subs: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for ep in endpoints:
        try:
            data = _fetch_json_url(ep)
            for item in data.get("subtitles") or []:
                if not isinstance(item, dict):
                    continue
                u = str(item.get("url") or "").strip()
                if u and u not in seen_urls:
                    seen_urls.add(u)
                    raw_subs.append(item)
        except Exception:
            continue

    pref_iso = _normalize_iso3(preferred_lang)
    allowed_langs = {"khm", "eng"}
    if pref_iso and pref_iso != "und":
        allowed_langs.add(pref_iso)

    ranked_meta: list[tuple[tuple[int, int, int, int], dict[str, Any], str]] = []
    for sub in raw_subs:
        lang = _normalize_iso3(str(sub.get("lang") or sub.get("label") or ""))
        if lang not in allowed_langs:
            continue
        meta_text = " ".join(
            str(sub.get(k) or "")
            for k in ("id", "lang", "subtitleFileName", "movieReleaseName", "filename", "release", "url")
        )
        if _FORCED_SUB_META_RE.search(meta_text):
            continue
        is_hash = 0 if str(sub.get("m") or "").lower() == "h" else 1
        lrank = _lang_rank(lang, preferred_lang)
        is_hi = 1 if re.search(r"\.hi\.|\b(?:sdh|hi|cc)\b|hearing", meta_text, re.IGNORECASE) else 0
        is_pre = 1 if re.search(r"\b(?:cam|hdcam|ts|hdts|telesync|tc|scr|screener)\b", meta_text, re.IGNORECASE) else 0
        ranked_meta.append(((is_hash, lrank, is_pre, is_hi), sub, lang))

    ranked_meta.sort(key=lambda item: item[0])

    out: list[dict[str, Any]] = []
    seen_releases: set[str] = set()
    for (_key, sub, lang) in ranked_meta:
        if len(out) >= max_candidates:
            break
        url = str(sub.get("url") or "").strip()
        release = str(
            sub.get("subtitleFileName")
            or sub.get("movieReleaseName")
            or sub.get("filename")
            or sub.get("release")
            or sub.get("id")
            or url
        ).strip()
        rel_sig = re.sub(r"[^a-z0-9]+", "", release.lower())[:48]
        if rel_sig and rel_sig in seen_releases and str(sub.get("m") or "").lower() != "h":
            continue
        try:
            txt = _download_text_url(url)
            cues = clean_extracted_cues(parse_subtitles(txt))
        except Exception:
            continue
        if not cues:
            continue
        if rel_sig:
            seen_releases.add(rel_sig)
        kh = is_khmer_cues(cues)
        out.append(
            {
                "id": str(sub.get("id") or ""),
                "url": url,
                "release": release,
                "lang": "khm" if kh else lang,
                "is_khmer": kh,
                "hash_match": str(sub.get("m") or "").lower() == "h",
                "cues": cues,
            }
        )
    return out


def _filter_cues_max_seconds(
    cues: list[SubtitleCue],
    max_seconds: float | None,
) -> list[SubtitleCue]:
    if max_seconds is None:
        return list(cues)
    cutoff_ms = int(float(max_seconds) * 1000.0)
    filtered = [c for c in cues if c.start_ms < cutoff_ms]
    return [
        SubtitleCue(index=i + 1, start_ms=c.start_ms, end_ms=c.end_ms, text=c.text)
        for i, c in enumerate(filtered)
    ]


def _warp_source_cue_map(
    source_cue_map: dict[tuple[int, int], str],
    warp_fn: Callable[[int], int],
) -> dict[tuple[int, int], str]:
    warped: dict[tuple[int, int], str] = {}
    for (s_ms, e_ms), txt in source_cue_map.items():
        orig_dur = max(1, e_ms - s_ms)
        min_dur = max(120, min(orig_dur, 250))
        ns = max(0, int(warp_fn(s_ms)))
        ne = max(ns + min_dur, int(warp_fn(e_ms)))
        warped[(ns, ne)] = txt
    return warped


def _serialize_source_cue_map(scm: dict[tuple[int, int], str]) -> dict[str, str]:
    return {f"{s}:{e}": v for (s, e), v in scm.items()}


def _deserialize_source_cue_map(raw: Any) -> dict[tuple[int, int], str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[tuple[int, int], str] = {}
    for k, v in raw.items():
        if isinstance(k, str) and ":" in k and isinstance(v, str):
            a_s, b_s = k.split(":", 1)
            if a_s.isdigit() and b_s.isdigit():
                out[(int(a_s), int(b_s))] = v
    return out


def _save_vidsync_cache(
    cache_srt: Path,
    cache_meta: Path,
    cues: list[SubtitleCue],
    meta: dict[str, Any],
) -> None:
    write_srt_cues(cues, cache_srt)
    cache_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _safe_slug_id(raw: str, fallback: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "").strip()).strip("_")[:80]
    return slug or fallback


def resolve_video_synced_khmer_srt(
    *,
    video_path: Path,
    audio_path: Path | None,
    subtitle_source: str,
    media_id: str,
    autosub_key: str,
    autosub_query: str,
    audio_lang: str,
    max_seconds: float | None,
    tmp_dir: Path,
    cache_dir: Path,
    story_ctx: str = "",
    autosub_client: AutosubClient | None = None,
) -> dict[str, Any] | None:
    """Resolve a Khmer SRT guaranteed to match `video_path` via extraction or forced alignment."""
    mode = (subtitle_source or "video-auto").strip().lower()
    if mode not in VIDEO_LOCKED_SUBTITLE_SOURCES:
        raise ValueError(f"Unsupported video-locked subtitle_source: {subtitle_source}")

    st = video_path.stat() if video_path.is_file() else None
    sig = (
        f"v1|{mode}|{video_path.name}|{st.st_size if st else 0}|{int(st.st_mtime) if st else 0}|"
        f"{media_id}|{autosub_key}|{audio_lang}|{max_seconds}"
    )
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    cache_srt = cache_dir / f"vidsync_{digest}.km.srt"
    cache_meta = cache_dir / f"vidsync_{digest}.meta.json"
    if cache_srt.is_file() and cache_srt.stat().st_size > 10 and cache_meta.is_file():
        try:
            meta = json.loads(cache_meta.read_text(encoding="utf-8"))
            cached_key = str(meta.get("autosub_key") or "").strip()
            print(
                f"[sub-sync] Reusing cached video-synced Khmer SRT ({meta.get('method', mode)})"
                + (f" key={cached_key}" if cached_key else ""),
                flush=True,
            )
            return {
                "srt_path": cache_srt,
                "autosub_key": cached_key,
                "was_warped_in_place": bool(meta.get("was_warped_in_place", False)),
                "source_cue_map": _deserialize_source_cue_map(meta.get("source_cue_map")),
                "method": str(meta.get("method") or mode),
            }
        except ValueError:
            pass

    client = autosub_client or AutosubClient()
    _, has_ep = split_media_base_and_episode(media_id)
    media_type = "series" if has_ep else "movie"
    pref_iso = _normalize_iso3(audio_lang)
    base_label = media_id or autosub_query or video_path.stem

    # Step 1: Extract embedded text / manifest sidecar subtitle directly from the video.
    if mode in {"video-auto", "video-extract"}:
        extracted = extract_embedded_subtitle(
            video_path,
            tmp_dir,
            preferred_lang=pref_iso if pref_iso != "und" else "eng",
        )
        if extracted is not None:
            raw_cues = list(extracted["cues"])
            cues = _filter_cues_max_seconds(raw_cues, max_seconds)
            if not cues:
                first_s = (raw_cues[0].start_ms / 1000.0) if raw_cues else 0.0
                raise RuntimeError(
                    f"Embedded subtitle stream #{extracted['stream_index']} has 0 cues before "
                    f"max_seconds={max_seconds} (first cue starts at {first_s:.1f}s)."
                )
            print(
                f"[sub-extract] Extracted {len(cues)} cues from video stream "
                f"#{extracted['stream_index']} ({extracted['codec']}, lang={extracted['lang']})",
                flush=True,
            )
            if extracted["is_khmer"]:
                meta = {
                    "autosub_key": "",
                    "was_warped_in_place": False,
                    "source_cue_map": {},
                    "method": "embedded_khmer",
                }
                _save_vidsync_cache(cache_srt, cache_meta, cues, meta)
                return {
                    "srt_path": cache_srt,
                    "autosub_key": "",
                    "was_warped_in_place": False,
                    "source_cue_map": {},
                    "method": "embedded_khmer",
                }
            src_srt = serialize_srt_cues(cues)
            safe_slug = _safe_slug_id(f"{base_label}_s{extracted['stream_index']}_{digest[:6]}", digest)
            trans_key = client.ensure_khmer_subtitle(
                media_id=f"vidsub:{safe_slug}",
                media_type=media_type,
                progress_cb=lambda line: print(line, flush=True),
                srt_text=src_srt,
                story=story_ctx,
                skip_cache=True,
                lang=extracted["lang"] or "eng",
            )
            km_cues = clean_extracted_cues(parse_subtitles(client.export_subtitle(trans_key, ext="srt")))
            print(f"[autosub] Translated embedded video subtitle -> key={trans_key}", flush=True)
            meta = {
                "autosub_key": trans_key,
                "was_warped_in_place": False,
                "source_cue_map": {},
                "method": "embedded_translated",
            }
            _save_vidsync_cache(cache_srt, cache_meta, km_cues, meta)
            return {
                "srt_path": cache_srt,
                "autosub_key": trans_key,
                "was_warped_in_place": False,
                "source_cue_map": {},
                "method": "embedded_translated",
            }
        if mode == "video-extract":
            raise RuntimeError(
                f"No embedded text subtitle stream found in {video_path.name}. "
                "Use 'video-auto' or 'autosub-sync' to force-sync external subtitles instead."
            )

    # Step 2: Force-sync external/cached subtitle candidates against the video's reference timeline.
    timeline, ref_kind = build_video_reference_timeline(
        video_path,
        audio_path,
        audio_lang=audio_lang,
        max_seconds=max_seconds,
        cache_dir=cache_dir,
    )
    full_dur_ms = probe_media_duration_ms(video_path)
    print(f"[sub-sync] Built reference timeline ({ref_kind}, {len(timeline)} bins)", flush=True)

    # Case 2A: Explicit autosub_key supplied -> warp Khmer cues & source_cue_map in place.
    clean_key = (autosub_key or "").strip()
    if clean_key:
        km_cues = parse_subtitles(client.export_subtitle(clean_key, ext="srt"))
        src_map = client.export_source_cue_map(clean_key)
        res = align_cues_to_timeline(km_cues, timeline, full_duration_ms=full_dur_ms)
        aligned_cues = _filter_cues_max_seconds(res["cues"], max_seconds)
        if not aligned_cues:
            first_s = (res["cues"][0].start_ms / 1000.0) if res["cues"] else 0.0
            raise RuntimeError(
                f"Synced AutoSub key={clean_key} has 0 cues before max_seconds={max_seconds} "
                f"(first cue starts at {first_s:.1f}s)."
            )
        warped_map = _warp_source_cue_map(src_map, res["warp_fn"]) if res["applied"] else src_map
        print(
            f"[sub-sync] Force-synced Khmer subtitle (offset={res['offset_ms']:+d}ms, "
            f"scale={res['scale']:.5f}, z={res['z_score']:.2f}, applied={res['applied']}) "
            f"key={clean_key}",
            flush=True,
        )
        meta = {
            "autosub_key": clean_key,
            "was_warped_in_place": bool(res["applied"]),
            "source_cue_map": _serialize_source_cue_map(warped_map),
            "method": "autosub_key_synced" if res["applied"] else "autosub_key_verified",
        }
        _save_vidsync_cache(cache_srt, cache_meta, aligned_cues, meta)
        return {
            "srt_path": cache_srt,
            "autosub_key": clean_key,
            "was_warped_in_place": bool(res["applied"]),
            "source_cue_map": warped_map,
            "method": meta["method"],
        }

    # Case 2B: Rank external OpenSubtitles candidates alongside retail cached AutoSub Khmer rows.
    resolved_mid, _ = _resolve_imdb_lookup_id(media_id)
    candidates: list[dict[str, Any]] = fetch_external_subtitle_candidates(
        media_id,
        video_path=video_path,
        preferred_lang=pref_iso if pref_iso != "und" else "eng",
    )
    query_key = resolved_mid or media_id or autosub_query
    if query_key:
        try:
            for row in client.list_cache(query_key):
                if not AutosubClient._is_retail_cache_row(row):
                    continue
                row_mid = str(row.get("media_id") or "").strip().lower()
                if resolved_mid and row_mid and row_mid != resolved_mid.lower():
                    continue
                rk = str(row.get("cache_key") or "").strip()
                if not rk:
                    continue
                cues = parse_subtitles(client.export_subtitle(rk, ext="srt"))
                if not cues:
                    continue
                candidates.append(
                    {
                        "id": rk,
                        "url": "",
                        "release": str(row.get("media_title") or rk),
                        "lang": "khm",
                        "is_khmer": True,
                        "is_cached_khmer": True,
                        "cache_key": rk,
                        "hash_match": False,
                        "cues": cues,
                    }
                )
        except Exception:
            pass

    if not candidates:
        if mode == "autosub-sync":
            raise RuntimeError(f"No external or cached subtitle candidates found for '{query_key or video_path.name}'.")
        return None

    best_entry: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    for cand in candidates:
        res = align_cues_to_timeline(cand["cues"], timeline, full_duration_ms=full_dur_ms)
        eff_score = (
            float(res["z_score"])
            + (0.5 if cand.get("hash_match") else 0.0)
            + (0.35 if cand.get("is_cached_khmer") else 0.0)
        )
        print(
            f"[sub-sync] Candidate '{cand['release'][:50]}' (lang={cand['lang']}, "
            f"hash={cand.get('hash_match')}, cached={bool(cand.get('is_cached_khmer'))}): "
            f"offset={res['offset_ms']:+d}ms scale={res['scale']:.5f} z={res['z_score']:.2f} "
            f"eff={eff_score:.2f}",
            flush=True,
        )
        if best_entry is None or eff_score > best_entry[0]:
            best_entry = (eff_score, cand, res)

    assert best_entry is not None
    _score, winner, wres = best_entry
    aligned_cues = _filter_cues_max_seconds(wres["cues"], max_seconds)
    if not aligned_cues:
        first_s = (wres["cues"][0].start_ms / 1000.0) if wres["cues"] else 0.0
        raise RuntimeError(
            f"Best synced candidate '{winner['release']}' has 0 cues before max_seconds={max_seconds} "
            f"(first cue starts at {first_s:.1f}s)."
        )

    if winner.get("is_khmer"):
        wkey = str(winner.get("cache_key") or "").strip()
        src_map = client.export_source_cue_map(wkey) if wkey else {}
        warped_map = _warp_source_cue_map(src_map, wres["warp_fn"]) if wres["applied"] else src_map
        print(
            f"[sub-sync] Force-synced Khmer subtitle '{winner['release']}' "
            f"(offset={wres['offset_ms']:+d}ms, scale={wres['scale']:.5f}, z={wres['z_score']:.2f})"
            + (f" key={wkey}" if wkey else ""),
            flush=True,
        )
        meta = {
            "autosub_key": wkey,
            "was_warped_in_place": bool(wres["applied"]),
            "source_cue_map": _serialize_source_cue_map(warped_map),
            "method": "cached_khmer_synced" if wkey else "external_khmer_synced",
        }
        _save_vidsync_cache(cache_srt, cache_meta, aligned_cues, meta)
        return {
            "srt_path": cache_srt,
            "autosub_key": wkey,
            "was_warped_in_place": bool(wres["applied"]),
            "source_cue_map": warped_map,
            "method": meta["method"],
        }

    synced_srt = serialize_srt_cues(aligned_cues)
    safe_slug = _safe_slug_id(f"{base_label}_{winner.get('id') or 'ext'}_{digest[:6]}", digest)
    trans_key = client.ensure_khmer_subtitle(
        media_id=f"syncsub:{safe_slug}",
        media_type=media_type,
        progress_cb=lambda line: print(line, flush=True),
        srt_text=synced_srt,
        story=story_ctx,
        skip_cache=True,
        lang=winner["lang"] or "eng",
    )
    km_cues = clean_extracted_cues(parse_subtitles(client.export_subtitle(trans_key, ext="srt")))
    print(
        f"[autosub] Translated force-synced subtitle (offset={wres['offset_ms']:+d}ms, "
        f"scale={wres['scale']:.5f}, z={wres['z_score']:.2f}) -> key={trans_key}",
        flush=True,
    )
    meta = {
        "autosub_key": trans_key,
        "was_warped_in_place": False,
        "source_cue_map": {},
        "method": "external_synced_translated",
    }
    _save_vidsync_cache(cache_srt, cache_meta, km_cues, meta)
    return {
        "srt_path": cache_srt,
        "autosub_key": trans_key,
        "was_warped_in_place": False,
        "source_cue_map": {},
        "method": "external_synced_translated",
    }
