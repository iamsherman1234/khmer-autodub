"""Khmer text normalization for cleaner TTS pronunciation."""

from __future__ import annotations

import re

_KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

_UNITS = (
    "សូន្យ",
    "មួយ",
    "ពីរ",
    "បី",
    "បួន",
    "ប្រាំ",
    "ប្រាំមួយ",
    "ប្រាំពីរ",
    "ប្រាំបី",
    "ប្រាំបួន",
)
_TENS = (
    "",
    "ដប់",
    "ម្ភៃ",
    "សាមសិប",
    "សែសិប",
    "ហាសិប",
    "ហុកសិប",
    "ចិតសិប",
    "ប៉ែតសិប",
    "កៅសិប",
)
_SCALES = (
    (1_000_000_000, "ពាន់លាន"),
    (1_000_000, "លាន"),
    (100_000, "សែន"),
    (10_000, "ម៉ឺន"),
    (1_000, "ពាន់"),
    (100, "រយ"),
)


def integer_to_khmer(n: int) -> str:
    """Convert a non-negative integer into spoken Khmer words."""
    if n < 0:
        return f"ដក {integer_to_khmer(-n)}"
    if n < 10:
        return _UNITS[n]
    if n < 100:
        ten, unit = divmod(n, 10)
        return _TENS[ten] if unit == 0 else f"{_TENS[ten]}{_UNITS[unit]}"

    for scale_val, scale_word in _SCALES:
        if n >= scale_val:
            head, rem = divmod(n, scale_val)
            prefix = f"{integer_to_khmer(head)}{scale_word}"
            return prefix if rem == 0 else f"{prefix}{integer_to_khmer(rem)}"
    return str(n)


def _replace_time(match: re.Match[str]) -> str:
    h = int(match.group(1).translate(_KHMER_DIGITS))
    m = int(match.group(2).translate(_KHMER_DIGITS))
    if m == 0:
        return f"ម៉ោង {integer_to_khmer(h)}"
    return f"ម៉ោង {integer_to_khmer(h)} {integer_to_khmer(m)} នាទី"


def _replace_percent(match: re.Match[str]) -> str:
    raw = match.group(1).translate(_KHMER_DIGITS)
    return f"{number_to_khmer(raw)} ភាគរយ"


def number_to_khmer(raw: str) -> str:
    """Convert an ASCII/Khmer decimal or integer string into spoken Khmer."""
    ascii_num = raw.translate(_KHMER_DIGITS).replace(",", "")
    if "." in ascii_num:
        whole, frac = ascii_num.split(".", 1)
        whole_words = integer_to_khmer(int(whole)) if whole else _UNITS[0]
        frac_words = " ".join(_UNITS[int(d)] for d in frac if d.isdigit())
        return f"{whole_words} ចុច {frac_words}".strip()
    return integer_to_khmer(int(ascii_num))


_TIME_RE = re.compile(r"\b([0-9០-៩]{1,2}):([0-9០-៩]{2})\b")
_PERCENT_RE = re.compile(r"([0-9០-៩]+(?:[.,][0-9០-៩]+)?)\s*%")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])([0-9០-៩]+(?:[.,][0-9០-៩]+)?)(?![A-Za-z0-9_])")

_NONVERBAL_KEYWORD_RE = re.compile(
    r"(?:laugh(?:s|ing|ter)?|chuckl(?:e|es|ing)|giggl(?:e|es|ing)|snicker(?:s|ing)?|"
    r"cackl(?:e|es|ing)|scoff(?:s|ing)?|sigh(?:s|ing)?|gasp(?:s|ing)?|"
    r"sob(?:s|bing)?|cry(?:ing)?|weep(?:s|ing)?|groan(?:s|ing)?|moan(?:s|ing)?|"
    r"grunt(?:s|ing)?|scream(?:s|ing)?|yell(?:s|ing)?|shriek(?:s|ing)?|"
    r"cheer(?:s|ing)?|applause|clap(?:s|ping)?|pant(?:s|ing)?|"
    r"breath(?:e|es|ing)?|cough(?:s|ing)?|clears?\s+throat|sneez(?:e|es|ing)|"
    r"yawn(?:s|ing)?|whistl(?:e|es|ing)|hum(?:s|ming)?|snort(?:s|ing)?|exhal(?:e|es|ing)|inhal(?:e|es|ing)|"
    r"សើច|ដកដង្ហើម(?:ធំ)?|ដង្ហក់|យំ|ទួញយំ|ខ្សឹបខ្សួល|ថ្ងូរ|ស្រែក|ទះដៃ|ហ៊ោ|ក្អក|ក្រហែម|ហួច|ស្ងាប)",
    re.IGNORECASE,
)
_INLINE_STAGE_BRACKET_RE = re.compile(r"[\[(][^\])]{1,80}[\])]")
_ASTERISK_STAGE_RE = re.compile(r"\*[^*]{1,80}\*")
_PURE_LAUGH_LEXICAL_RE = re.compile(
    r"^(?:(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}h?|(?:ហា|ហិ|ហ៊ឹ|ហឹ)(?:ៗ|ហា|ហិ|ហ៊ឹ|ហឹ)+)[!។.…,\s]*$",
    re.IGNORECASE,
)


def is_music_lyric_cue(text: str) -> bool:
    """Return True when a subtitle cue is sung lyrics or non-speech symbols."""
    stripped = text.strip()
    if not stripped:
        return True
    if "♪" in stripped or "♫" in stripped:
        return True
    return False


def is_nonverbal_vocal_cue(text: str) -> bool:
    """Return True when a subtitle cue is purely actor laughter, sighs, gasps, cries, or reactions."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    if _PURE_LAUGH_LEXICAL_RE.match(stripped):
        return True
    leftover = _ASTERISK_STAGE_RE.sub(" ", _INLINE_STAGE_BRACKET_RE.sub(" ", stripped))
    leftover = re.sub(r"[-–—\s.!?,។…]+", "", leftover)
    if leftover:
        return False
    tags = _INLINE_STAGE_BRACKET_RE.findall(stripped) + _ASTERISK_STAGE_RE.findall(stripped)
    return bool(tags) and all(_NONVERBAL_KEYWORD_RE.search(t) for t in tags)


def is_passthrough_vocal_cue(text: str) -> bool:
    """Return True when a cue should preserve the original actor/singing audio instead of TTS."""
    return is_music_lyric_cue(text) or is_nonverbal_vocal_cue(text)


def _strip_stage_directions(text: str) -> str:
    def _clean_match(m: re.Match[str]) -> str:
        tok = m.group(0)
        return " " if _NONVERBAL_KEYWORD_RE.search(tok) else tok

    out = _INLINE_STAGE_BRACKET_RE.sub(_clean_match, text)
    return _ASTERISK_STAGE_RE.sub(_clean_match, out)


_SLASH_ALT_RE = re.compile(r"([ក-អឥ-ឳ][^\n/]{1,120}?)\s+/\s+[^\n/]*[ក-អឥ-ឳ][^\n/]*")


def normalize_khmer_for_tts(text: str) -> str:
    """Normalize times, percentages, stage directions, and standalone numbers into speakable Khmer."""
    out = _strip_stage_directions(re.sub(r'[«»"“”]', "", text).strip())
    out = _SLASH_ALT_RE.sub(r"\1", out).strip()
    if not out:
        return ""
    out = _TIME_RE.sub(_replace_time, out)
    out = _PERCENT_RE.sub(_replace_percent, out)
    out = _NUMBER_RE.sub(lambda m: number_to_khmer(m.group(1)), out)
    return re.sub(r"\s+", " ", out).strip()
