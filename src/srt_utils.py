"""SRT and WebVTT subtitle parser and cue timing utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from khmer_text import is_passthrough_vocal_cue

_TIMESTAMP_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SubtitleCue:
    """Single timed subtitle cue in milliseconds."""

    index: int
    start_ms: int
    end_ms: int
    text: str

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


def _to_ms(hours: str | None, minutes: str, seconds: str, millis: str) -> int:
    h = int(hours) if hours is not None else 0
    return ((h * 3600 + int(minutes) * 60 + int(seconds)) * 1000) + int(millis)


def clean_subtitle_text(raw: str) -> str:
    """Strip HTML/ASS styling tags and collapse extra whitespace."""
    without_tags = _TAG_RE.sub(" ", raw)
    return _WS_RE.sub(" ", without_tags).strip()


def parse_subtitles(content: str) -> list[SubtitleCue]:
    """Parse SRT or WebVTT text into clean, ordered SubtitleCue objects."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n{2,}", normalized)
    cues: list[SubtitleCue] = []

    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        first_upper = lines[0].upper()
        if first_upper.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue

        ts_idx = next(
            (i for i, line in enumerate(lines) if _TIMESTAMP_RE.search(line)),
            None,
        )
        if ts_idx is None:
            continue

        match = _TIMESTAMP_RE.search(lines[ts_idx])
        if not match:
            continue

        start_ms = _to_ms(match.group(1), match.group(2), match.group(3), match.group(4))
        end_ms = _to_ms(match.group(5), match.group(6), match.group(7), match.group(8))
        if end_ms <= start_ms:
            continue

        clean_lines = [clean_subtitle_text(ln) for ln in lines[ts_idx + 1 :]]
        clean_lines = [ln for ln in clean_lines if ln]
        if (
            len(clean_lines) >= 2
            and any(re.match(r"^[-–—]\s*\S", ln) for ln in clean_lines[1:])
            and not re.match(r"^[-–—]", clean_lines[0])
        ):
            clean_lines[0] = f"- {clean_lines[0]}"
        text = clean_subtitle_text(" ".join(clean_lines))
        if not text:
            continue

        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
            )
        )

    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    return cues


_DUAL_TURN_RE = re.compile(r"(?:^|\s)-\s*([^\-]+?)(?=\s+-\s*|$)")
_TERMINAL_PUNCT = ("។", "៕", "?", "!", ".", "…")


def _split_dual_turn_parts(text: str) -> list[str]:
    clean = text.strip()
    if clean.startswith(("-", "–", "—")) and re.search(r"\s+[-–—]", clean):
        return [
            p.strip(" -–—").strip()
            for p in re.split(r"\s+[-–—]", clean[1:].strip())
            if p.strip(" -–—").strip()
        ]
    if re.search(r"[។៕?!…]\s+[-–—]\s*\S", clean):
        parts = [
            p.strip(" -–—").strip()
            for p in re.split(r"(?<=[។៕?!…])\s+[-–—]\s*", clean)
            if p.strip(" -–—").strip()
        ]
        if len(parts) >= 2:
            return parts
    return []


def split_dual_speaker_cues_with_pairs(
    cues: list[SubtitleCue],
) -> tuple[list[SubtitleCue], set[int]]:
    """Split '- Turn A - Turn B' cues and return (split_cues, reply_indices_set)."""
    out: list[SubtitleCue] = []
    reply_indices: set[int] = set()
    for cue in cues:
        text = cue.text.strip()
        parts = _split_dual_turn_parts(text)

        if len(parts) >= 2 and cue.duration_ms >= 450:
            total_len = sum(max(1, len(p)) for p in parts)
            min_turn_ms = max(140, min(220, cue.duration_ms // (len(parts) + 1)))
            tail_reserve_ms = min(120, cue.duration_ms // (len(parts) + 1))
            cursor = cue.start_ms
            for idx, part in enumerate(parts):
                remaining = len(parts) - 1 - idx
                share = (
                    cue.end_ms - cursor
                    if remaining == 0
                    else max(min_turn_ms, int(round(cue.duration_ms * (max(1, len(part)) / total_len))))
                )
                end = (
                    cue.end_ms
                    if remaining == 0
                    else min(cue.end_ms - remaining * tail_reserve_ms, cursor + share)
                )
                if end > cursor:
                    if idx > 0:
                        reply_indices.add(len(out))
                    out.append(SubtitleCue(index=len(out) + 1, start_ms=cursor, end_ms=end, text=part))
                    cursor = end
        else:
            out.append(SubtitleCue(index=len(out) + 1, start_ms=cue.start_ms, end_ms=cue.end_ms, text=text))
    return out, reply_indices


def split_dual_speaker_cues(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Split '- Turn A - Turn B' subtitle cues proportionally into separate turns."""
    return split_dual_speaker_cues_with_pairs(cues)[0]


def merge_speaker_cues(
    cues: list[SubtitleCue],
    speakers: list[str],
    max_gap_ms: int = 380,
    max_chars: int = 180,
    deliveries: list[str] | None = None,
) -> tuple[list[SubtitleCue], list[str], list[str]]:
    """Merge consecutive unfinished clauses spoken by the same speaker and delivery."""
    if not cues:
        return [], [], []
    deliv_list = deliveries if deliveries is not None else ["normal"] * len(cues)
    merged_cues: list[SubtitleCue] = [cues[0]]
    merged_speakers: list[str] = [speakers[0]]
    merged_deliveries: list[str] = [deliv_list[0]]

    for cue, spk, deliv in zip(cues[1:], speakers[1:], deliv_list[1:]):
        prev = merged_cues[-1]
        prev_spk = merged_speakers[-1]
        prev_deliv = merged_deliveries[-1]
        gap = cue.start_ms - prev.end_ms
        candidate = f"{prev.text} {cue.text}".strip()
        prev_finished = prev.text.rstrip().endswith(_TERMINAL_PUNCT)

        if (
            spk == prev_spk
            and deliv == prev_deliv
            and not prev_finished
            and not is_passthrough_vocal_cue(prev.text)
            and not is_passthrough_vocal_cue(cue.text)
            and 0 <= gap <= max_gap_ms
            and len(candidate) <= max_chars
        ):
            merged_cues[-1] = SubtitleCue(
                index=prev.index,
                start_ms=prev.start_ms,
                end_ms=max(prev.end_ms, cue.end_ms),
                text=candidate,
            )
        else:
            merged_cues.append(
                SubtitleCue(
                    index=len(merged_cues) + 1,
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    text=cue.text,
                )
            )
            merged_speakers.append(spk)
            merged_deliveries.append(deliv)

    return merged_cues, merged_speakers, merged_deliveries


def load_subtitles(path: str | Path) -> list[SubtitleCue]:
    """Read and parse an SRT or WebVTT file from disk."""
    return parse_subtitles(Path(path).read_text(encoding="utf-8"))


def compute_cue_windows(
    cues: list[SubtitleCue],
    max_borrow_ms: int = 350,
    min_gap_ms: int = 80,
    speakers: list[str] | None = None,
    cross_speaker_overlap_ms: int = 450,
    min_cross_speaker_window_ms: int = 900,
) -> list[int]:
    """Compute max allowed audio duration (ms) per cue, allowing natural overlap across different speakers."""
    windows: list[int] = []
    for i, cue in enumerate(cues):
        base = cue.duration_ms
        is_cross_speaker = bool(
            speakers is not None
            and i + 1 < len(cues)
            and i + 1 < len(speakers)
            and speakers[i + 1] != speakers[i]
        )
        if i + 1 < len(cues):
            slack = cues[i + 1].start_ms - cue.end_ms - min_gap_ms
            extra = min(max_borrow_ms, slack) if slack > 0 else 0
            if is_cross_speaker:
                window = max(min_cross_speaker_window_ms, base + max(extra, cross_speaker_overlap_ms))
            else:
                window = max(250, base + extra)
        else:
            window = max(250, base)
        windows.append(window)
    return windows
