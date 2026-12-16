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
_STAGE_DIRECTION_KEYWORD_RE = re.compile(
    r"(?:whisper(?:s|ing|ed)?|hushed|murmur(?:s|ing|ed)?|mutter(?:s|ing|ed)?|"
    r"angr(?:y|ily)|furious(?:ly)?|shout(?:s|ing|ed)?|sad(?:ly)?|soft(?:ly)?|"
    r"quiet(?:ly)?|nervous(?:ly)?|trembling|sarcastically|growl(?:s|ing)?|snarl(?:s|ing)?|"
    r"ខ្សឹប|តិចៗ|ខឹង|ដោយកំហឹង|ភ័យ|ទន់ភ្លន់|ស្រទន់)",
    re.IGNORECASE,
)
_INLINE_STAGE_BRACKET_RE = re.compile(r"[\[(][^\])]{1,80}[\])]")
_ASTERISK_STAGE_RE = re.compile(r"\*[^*]{1,80}\*")
_PURE_LAUGH_LEXICAL_RE = re.compile(
    r"^(?:(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}h?|(?:ហា|ហិ|ហ៊ឹ|ហឹ)(?:ៗ|ហា|ហិ|ហ៊ឹ|ហឹ)+)[!។.…,\s]*$",
    re.IGNORECASE,
)
_LEADING_STAGE_RE = re.compile(r"^(?:[-–—]\s*)?(?:([\[(][^\])]{1,80}[\])])|(\*[^*]{1,80}\*))\s*(.+\S)$")
_TRAILING_STAGE_RE = re.compile(r"^(\S.*?)[\s,!.។…]+(?:([\[(][^\])]{1,80}[\])])|(\*[^*]{1,80}\*))[.!។…\s]*$")
_LEADING_LEX_LAUGH_RE = re.compile(
    r"^(?:[-–—]\s*)?(?:(?:ha){2,}h?|(?:he){2,}h?|(?:ហា|ហិ|ហ៊ឹ|ហឹ)(?:ៗ|ហា|ហិ|ហ៊ឹ|ហឹ)+)[,!។…\s]+(\S.*)$",
    re.IGNORECASE,
)


def _classify_reaction_tag(tag_text: str) -> str:
    low = (tag_text or "").lower()
    if any(k in low for k in ("laugh", "chuckl", "giggl", "snick", "cackl", "សើច")):
        return "laugh"
    if any(k in low for k in ("sigh", "exhal", "breath", "ដកដង្ហើម")):
        return "sigh"
    if any(k in low for k in ("gasp", "pant", "inhal", "ដង្ហក់")):
        return "gasp"
    if any(k in low for k in ("sob", "cry", "weep", "យំ", "ទួញយំ", "ខ្សឹបខ្សួល")):
        return "sob"
    return ""


def _classify_emotion_from_tags(tags: list[str]) -> str:
    joined = " ".join(tags).lower()
    if not joined:
        return ""
    if any(k in joined for k in ("whisper", "hushed", "murmur", "ខ្សឹប", "តិចៗ")):
        return "whisper"
    if any(k in joined for k in ("scream", "yell", "shriek", "shout", "ស្រែក")):
        return "shout"
    if any(k in joined for k in ("angr", "furious", "growl", "snarl", "scoff", "ខឹង", "កំហឹង")):
        return "angry"
    if any(k in joined for k in ("laugh", "chuckl", "giggl", "snick", "cackl", "សើច")):
        return "laugh"
    if any(k in joined for k in ("sob", "cry", "weep", "sad", "យំ", "ទួញយំ", "ខ្សឹបខ្សួល")):
        return "sad"
    if any(k in joined for k in ("gasp", "nervous", "trembl", "ភ័យ")):
        return "scared"
    return ""


def extract_inline_reactions(text: str, source_hint: str = "") -> dict[str, str]:
    """Detect inline leading/trailing actor reactions and explicit emotion tags."""
    raw = (text or "").strip()
    src_clean = re.sub(r"^\s*\[en:\s*|\s*\]\s*$", "", (source_hint or "").strip())

    def _edge_reactions(s: str) -> tuple[str, str]:
        if not s:
            return "", ""
        lead = ""
        trail = ""
        m_lead = _LEADING_STAGE_RE.match(s)
        if m_lead:
            tag_tok = m_lead.group(1) or m_lead.group(2) or ""
            lead = _classify_reaction_tag(tag_tok)
        elif _LEADING_LEX_LAUGH_RE.match(s):
            lead = "laugh"
        m_trail = _TRAILING_STAGE_RE.match(s)
        if m_trail:
            tag_tok = m_trail.group(2) or m_trail.group(3) or ""
            trail = _classify_reaction_tag(tag_tok)
        return lead, trail

    lead_r, trail_r = _edge_reactions(raw)
    if (not lead_r or not trail_r) and src_clean:
        s_lead, s_trail = _edge_reactions(src_clean)
        lead_r = lead_r or s_lead
        trail_r = trail_r or s_trail

    all_tags = (
        _INLINE_STAGE_BRACKET_RE.findall(raw)
        + _ASTERISK_STAGE_RE.findall(raw)
        + _INLINE_STAGE_BRACKET_RE.findall(src_clean)
        + _ASTERISK_STAGE_RE.findall(src_clean)
    )
    emotion = _classify_emotion_from_tags(all_tags)
    if not emotion and lead_r == "laugh":
        emotion = "laugh"
    return {"lead": lead_r, "trail": trail_r, "emotion_hint": emotion}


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
        if _NONVERBAL_KEYWORD_RE.search(tok) or _STAGE_DIRECTION_KEYWORD_RE.search(tok):
            return " "
        return tok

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
