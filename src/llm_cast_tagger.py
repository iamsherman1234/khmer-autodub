"""LLM-powered dialogue speaker, 14-voice archetype, and delivery tagger for Khmer subtitles."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from env_utils import read_env_value
from khmer_text import extract_inline_reactions
from srt_utils import (
    SubtitleCue,
    merge_speaker_cues,
    split_dual_speaker_cues,
    split_dual_speaker_cues_with_pairs,
)

DEFAULT_AUTOSUB_ENV = Path("/home/ubuntu/apps/video/khmer-autosub-addon/.env")
DEFAULT_AUTODUB_ENV = Path(__file__).resolve().parents[1] / ".env"
_PREFERRED_CHAT_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-pro-latest",
)
_EXCLUDED_MODEL_TOKENS = (
    "image",
    "tts",
    "embedding",
    "live",
    "transcribe",
    "lyria",
    "robotics",
    "computer-use",
    "deep-research",
    "aqa",
    "nano-banana",
    "decision",
    "antigravity",
)
VALID_ARCHETYPES = (
    "male_commander",
    "male_gruff",
    "male_deep",
    "male_adult",
    "male_brisk",
    "male_young",
    "male_elder",
    "male_boy",
    "female_warrior",
    "female_warm",
    "female_soft",
    "female_young",
    "female_mature",
    "female_child",
)
VALID_DELIVERIES = (
    "normal",
    "angry",
    "shout",
    "whisper",
    "laugh",
    "sad",
    "scared",
    "urgent",
    "soft",
)


def infer_text_delivery_hint(khmer_text: str, source_hint: str = "") -> str:
    """Infer scene acting delivery from stage brackets or clear whisper/rumor lexical cues."""
    rx = extract_inline_reactions(khmer_text, source_hint=source_hint)
    if rx["emotion_hint"]:
        return rx["emotion_hint"]

    combined = f"{khmer_text or ''} {source_hint or ''}".lower()
    if any(
        tok in combined
        for tok in (
            "កុំនិយាយឮ",
            "និយាយតិច",
            "ខ្សឹប",
            "don't tell anyone",
            "keep your voice down",
            "whisper",
            "psst",
            "between us",
        )
    ):
        return "whisper"
    return ""

_MALE_SPEAKER_TOKENS = {
    "male", "mr", "sir", "king", "prince", "father", "dad", "papa", "brother", "uncle",
    "grandpa", "grandfather", "boy", "son", "gentleman", "lord", "emperor",
    "soldier", "general", "captain", "commander", "waiter", "husband", "man", "guy",
    "boyfriend", "policeman", "salesman", "spokesman", "henchman", "barman",
}
_FEMALE_SPEAKER_TOKENS = {
    "female", "mrs", "ms", "miss", "queen", "princess", "mother", "mom", "mama", "sister",
    "aunt", "grandma", "grandmother", "girl", "daughter", "lady", "empress",
    "waitress", "wife", "maid", "nurse", "woman", "madam",
    "girlfriend", "policewoman", "actress", "hostess", "saleswoman", "nun",
}
_KHMER_MALE_HINTS = ("លោក", "ប៉ា", "ពុក", "តា", "ពូ", "អ៊ំប្រុស", "ព្រះបាទ", "បងប្រុស", "កូនប្រុស")
_KHMER_FEMALE_HINTS = ("លោកស្រី", "អ្នកនាង", "កញ្ញា", "ម៉ាក់", "ម្តាយ", "ម៉ែ", "យាយ", "មីង", "អ៊ំស្រី", "បងស្រី", "កូនស្រី", "ព្រះនាង")
_FLIP_TO_MALE = {
    "female_warrior": "male_commander",
    "female_warm": "male_adult",
    "female_soft": "male_deep",
    "female_mature": "male_elder",
    "female_young": "male_young",
    "female_child": "male_boy",
}
_FLIP_TO_FEMALE = {v: k for k, v in _FLIP_TO_MALE.items()}


def build_metadata_cast_context(
    metadata_cast: list[dict] | None,
) -> tuple[str, dict[str, str]]:
    """Format verified movie/series cast into an LLM prompt block and gender lookup map."""
    if not metadata_cast:
        return "", {}
    lines: list[str] = []
    gender_hints: dict[str, str] = {}
    ignored_tokens = {
        "the", "and", "voice", "young", "old", "dr", "mr", "mrs", "ms",
        "man", "woman", "boy", "girl", "king", "queen", "guard", "soldier",
    }
    token_genders: dict[str, set[str]] = {}
    for entry in metadata_cast[:40]:
        if not isinstance(entry, dict):
            continue
        actor = str(entry.get("actor") or "").strip()
        character = str(entry.get("character") or "").strip()
        gender = str(entry.get("gender") or "unknown").strip().lower()
        arch = str(entry.get("suggested_archetype") or "").strip()
        if not actor and not character:
            continue
        char_clean = re.sub(r"\([^)]*\)", "", character).strip()
        canon_source = char_clean or actor
        canon_key = re.sub(r"\s+", "_", canon_source)
        if actor and char_clean:
            desc = f'{canon_key} (character "{char_clean}", played by {actor}'
        elif actor:
            desc = f"{canon_key} ({actor}"
        else:
            desc = f"{canon_key} (character"
        if gender in {"male", "female"}:
            desc += f", {gender}"
        if isinstance(entry.get("age"), int):
            desc += f", age {entry['age']}"
        if arch in VALID_ARCHETYPES:
            desc += f" -> prefer {arch}"
        desc += ")"
        lines.append(f"- {desc}")

        if canon_source and gender in {"male", "female"}:
            norm_full = re.sub(r"[^a-z0-9]+", " ", canon_source.lower()).strip()
            if norm_full:
                gender_hints[norm_full] = gender
                gender_hints[norm_full.replace(" ", "_")] = gender
            for tok in norm_full.split():
                if len(tok) >= 3 and tok not in ignored_tokens:
                    token_genders.setdefault(tok, set()).add(gender)

    for tok, genders in token_genders.items():
        if len(genders) == 1:
            gender_hints.setdefault(tok, next(iter(genders)))

    summary = "Verified movie cast (MUST use exact canonical keys & genders when these characters speak):\n" + "\n".join(lines) if lines else ""
    return summary, gender_hints


def enforce_speaker_gender_consistency(
    speaker_name: str,
    archetype: str,
    cast_gender_hints: dict[str, str] | None = None,
) -> str:
    """Correct LLM archetype gender when speaker label or movie metadata gives clear gender."""
    if archetype not in VALID_ARCHETYPES:
        archetype = "female_warm"
    clean_name = re.sub(r"[^a-z0-9]+", " ", speaker_name.lower()).strip()
    tokens = [t for t in clean_name.split() if t]
    meta_gender = ""
    if cast_gender_hints:
        meta_gender = cast_gender_hints.get(clean_name, "")
        if not meta_gender:
            for tok in reversed(tokens):
                if tok in cast_gender_hints:
                    meta_gender = cast_gender_hints[tok]
                    break
    if meta_gender == "male":
        return _FLIP_TO_MALE.get(archetype, "male_adult") if archetype.startswith("female_") else archetype
    if meta_gender == "female":
        return _FLIP_TO_FEMALE.get(archetype, "female_warm") if archetype.startswith("male_") else archetype

    is_female_tok = any(t in _FEMALE_SPEAKER_TOKENS for t in tokens) or any(
        k in speaker_name for k in _KHMER_FEMALE_HINTS
    )
    is_male_tok = (
        not is_female_tok
        and (
            any(t in _MALE_SPEAKER_TOKENS for t in tokens)
            or any(k in speaker_name for k in _KHMER_MALE_HINTS)
        )
    )
    if is_male_tok and archetype.startswith("female_"):
        return _FLIP_TO_MALE.get(archetype, "male_adult")
    if is_female_tok and archetype.startswith("male_"):
        return _FLIP_TO_FEMALE.get(archetype, "female_warm")
    return archetype

_SYSTEM_PROMPT = (
    "You are a movie dubbing casting director. Given numbered dialogue cues (Khmer text plus optional [en: ...] English source lines, verified cast list, and audio hints), "
    "identify who is speaking each line accurately from conversational context, names, English pronouns/SDH tags, and reply flow. "
    "Return ONLY valid JSON: an array of objects with keys "
    '{"id": <int>, "speaker": "<short consistent character name/role>", '
    '"voice": "<archetype>", "delivery": "normal|angry|shout|whisper|laugh|sad|scared|urgent|soft"}.\n'
    f"Allowed voice archetypes: {', '.join(VALID_ARCHETYPES)}.\n"
    "Rules:\n"
    "- Use the EXACT canonical `Character_Name` key from Verified movie cast whenever a listed character speaks (e.g., Jin_Cheng, Saul_Durand, Ye_Wenjie) — NEVER substitute generic buckets like Scientist, Assistant, Man, or Woman for named cast.\n"
    "- When [audio=SPK_X, male, age~47, 191Hz] acoustic hints are present, treat them as strong ground truth from a neural speech age+gender classifier: cues sharing the same SPK_X ID are almost always the SAME actor/character, and an explicit male, female, or child label (with age~N) MUST be respected unless overwhelming dialogue context proves otherwise. When [audio=SPK_X, 191Hz] omits gender, acoustic gender was uncertain — rely on Verified movie cast and dialogue context rather than guessing from pitch Hz alone (excited or shouting men can reach 180-210Hz).\n"
    "- For unnamed minor/background characters, use gender-specific role names inferred from [en: ...], pronouns (she/her/Mom/ម៉ែ/ម៉ាក់ vs he/him/Dad/ពុក/ប៉ា), and replies (e.g., Female_Guard, Old_Mother, Young_Woman, Male_Officer; a parent replying to 'Mom!' / 'ម៉ែ!' MUST use a female voice).\n"
    "- Rapid Q&A, interruptions, or cues marked `[dual-turn reply]` MUST switch speakers cleanly to the replying character unless context clearly proves the same person spoke twice.\n"
    "- Differentiate multiple same-gender characters with distinct archetypes "
    "(e.g., male_commander vs male_gruff vs male_brisk vs male_adult vs male_elder vs male_boy; "
    "female_warrior vs female_warm vs female_soft vs female_young vs female_mature vs female_child).\n"
    "- Match scene acting accurately with `delivery`: "
    "`whisper` for whispers, rumors, secrets, or hiding; "
    "`angry` for heated arguments, rage, threats, or snapping; "
    "`shout` for yelling across distance or screaming; "
    "`laugh` for joking, chuckling, or speaking while amused/laughing; "
    "`sad` for crying, grief, or heartbreak; "
    "`scared` for terror, trembling fear, or panic; "
    "`urgent` for commands, alarms, or rushing danger; "
    "`soft` for gentle affection or quiet reassurance; "
    "`normal` for ordinary conversational speech.\n"
    "- Output every cue id from the batch in order, with no markdown fences or extra text."
)


def _extract_json_array(raw: str) -> list[dict]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("LLM response is not a JSON array")
    return data


def discover_chat_models(base_url: str, api_key: str, timeout: float = 3.0) -> list[str]:
    """Query OpenAI-compatible /models endpoint and return text-chat model IDs."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    found: list[str] = []
    for item in data.get("data", []):
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if mid.startswith("models/"):
            mid = mid[len("models/") :]
        lower = mid.lower()
        if not mid or any(tok in lower for tok in _EXCLUDED_MODEL_TOKENS):
            continue
        found.append(mid)
    return found


def resolve_model_chain(
    explicit_model: str | None,
    base_url: str,
    api_key: str,
    env_path: Path = DEFAULT_AUTOSUB_ENV,
) -> list[str]:
    """Build ordered deduplicated fallback chain from explicit arg, .env, curated list, and /models."""
    if explicit_model:
        return [explicit_model.strip()]

    candidates: list[str] = []
    cast_model = read_env_value("LLM_CAST_MODEL", DEFAULT_AUTODUB_ENV).strip()
    if cast_model:
        candidates.append(cast_model)
    primary = read_env_value("GEMINI_MODEL", env_path).strip()
    if primary:
        candidates.append(primary)
    for raw in read_env_value("GEMINI_FALLBACK_MODELS", env_path).split(","):
        if raw.strip():
            candidates.append(raw.strip())
    candidates.extend(_PREFERRED_CHAT_MODELS)

    discovered = discover_chat_models(base_url, api_key)
    if discovered:
        # Filter curated candidates against live /models when available, then append other chat models.
        disc_set = set(discovered)
        filtered = [m for m in candidates if m in disc_set]
        candidates = filtered + [m for m in discovered if m not in filtered]

    ordered = list(dict.fromkeys(m for m in candidates if m))
    return ordered or list(_PREFERRED_CHAT_MODELS)


def call_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int = 75,
    max_retries: int = 3,
    rate_limit_retries: int = 5,
    fallback_models: list[str] | None = None,
    on_model_selected: Callable[[str], None] | None = None,
) -> str:
    """Send chat completion with multi-model fallback on 404/429/5xx and cooldown backoff."""
    candidates = list(dict.fromkeys([model, *(fallback_models or [])]))
    last_exc: Exception | None = None
    transient_cycles = 0
    rl_cycles = 0
    rl_waits = (25.0, 45.0, 60.0, 60.0)
    idx = 0
    tried_this_cycle = 0

    while candidates:
        cur_model = candidates[idx % len(candidates)]
        payload = json.dumps(
            {
                "model": cur_model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 8192,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content", "")
            if not content:
                raise RuntimeError(f"Empty LLM content: {data}")
            if on_model_selected:
                on_model_selected(cur_model)
            return content
        except urllib.error.HTTPError as exc:
            last_exc = exc
            tried_this_cycle += 1
            if exc.code in {400, 404} and len(candidates) > 1:
                print(f"[llm-cast] {cur_model} unavailable (HTTP {exc.code}); dropping.", flush=True)
                candidates.pop(idx % len(candidates))
                idx = idx % len(candidates) if candidates else 0
                tried_this_cycle = max(0, tried_this_cycle - 1)
                continue
            if exc.code == 429:
                if tried_this_cycle < len(candidates):
                    next_idx = (idx + 1) % len(candidates)
                    print(
                        f"[llm-cast] {cur_model} rate-limited (429); switching to {candidates[next_idx]}...",
                        flush=True,
                    )
                    idx = next_idx
                    continue
                rl_cycles += 1
                tried_this_cycle = 0
                if rl_cycles >= rate_limit_retries:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = rl_waits[min(rl_cycles - 1, len(rl_waits) - 1)]
                if retry_after:
                    try:
                        wait_s = max(wait_s, min(90.0, float(retry_after)))
                    except ValueError:
                        pass
                print(
                    f"[llm-cast] Rate-limited (429) on all {len(candidates)} models, "
                    f"cooling down {wait_s:.0f}s (retry {rl_cycles}/{rate_limit_retries - 1})...",
                    flush=True,
                )
                time.sleep(wait_s)
                idx = (idx + 1) % len(candidates)
                continue
            if exc.code not in {500, 502, 503, 504}:
                raise
            if tried_this_cycle < len(candidates):
                next_idx = (idx + 1) % len(candidates)
                print(
                    f"[llm-cast] {cur_model} failed (HTTP {exc.code}); switching to {candidates[next_idx]}...",
                    flush=True,
                )
                idx = next_idx
                continue
            transient_cycles += 1
            tried_this_cycle = 0
            if transient_cycles >= max_retries:
                raise
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_exc = exc
            tried_this_cycle += 1
            if tried_this_cycle < len(candidates):
                next_idx = (idx + 1) % len(candidates)
                print(
                    f"[llm-cast] {cur_model} error ({exc}); switching to {candidates[next_idx]}...",
                    flush=True,
                )
                idx = next_idx
                continue
            transient_cycles += 1
            tried_this_cycle = 0
            if transient_cycles >= max_retries:
                raise
        time.sleep(2 ** transient_cycles)
        idx = (idx + 1) % len(candidates)
    assert last_exc is not None
    raise last_exc


def _match_acoustic_hint(cue: SubtitleCue, acoustic_diarize: dict | None) -> str:
    if not acoustic_diarize:
        return ""
    ac_cues = acoustic_diarize.get("cues") or []
    ac_spks = acoustic_diarize.get("speakers") or []
    s2a = acoustic_diarize.get("speaker_to_archetype") or {}
    cue_f0_list = acoustic_diarize.get("cue_f0") or []
    spk_f0_map = acoustic_diarize.get("speaker_f0") or {}
    best_overlap = 0
    best_spk = ""
    best_idx = -1
    for idx, (ac, spk) in enumerate(zip(ac_cues, ac_spks)):
        s_ms = int(ac.get("start_ms", 0))
        e_ms = int(ac.get("end_ms", 0))
        ov = min(cue.end_ms, e_ms) - max(cue.start_ms, s_ms)
        if ov > best_overlap:
            best_overlap = ov
            best_spk = str(spk)
            best_idx = idx
    if not best_spk or best_overlap <= 0:
        return ""
    cue_valid = acoustic_diarize.get("cue_valid")
    if isinstance(cue_valid, list) and 0 <= best_idx < len(cue_valid) and not cue_valid[best_idx]:
        return ""
    arch = s2a.get(best_spk, "")
    f0 = None
    if 0 <= best_idx < len(cue_f0_list) and cue_f0_list[best_idx] is not None:
        f0 = cue_f0_list[best_idx]
    elif spk_f0_map.get(best_spk) is not None:
        f0 = spk_f0_map.get(best_spk)
    f0_valid = False
    f0_hz = 0
    if f0 is not None:
        try:
            fv = float(f0)
            if fv > 0:
                f0_valid = True
                f0_hz = int(round(fv))
        except (TypeError, ValueError):
            f0_valid = False
    speaker_gender_map = acoustic_diarize.get("speaker_gender")
    if isinstance(speaker_gender_map, dict) and speaker_gender_map:
        speaker_conf_map = acoustic_diarize.get("speaker_gender_conf") or {}
        speaker_age_map = acoustic_diarize.get("speaker_age") or {}
        g = str(speaker_gender_map.get(best_spk) or "").strip().lower()
        try:
            conf = float(speaker_conf_map.get(best_spk, 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        age = speaker_age_map.get(best_spk)
        if g in {"male", "female", "child"} and conf >= 0.65:
            parts = [best_spk, g]
            if age is not None:
                try:
                    parts.append(f"age~{int(round(float(age)))}")
                except (TypeError, ValueError):
                    pass
            if f0_valid:
                parts.append(f"{f0_hz}Hz")
            return f" [audio={', '.join(parts)}]"
        if f0_valid:
            return f" [audio={best_spk}, {f0_hz}Hz]"
        return f" [audio={best_spk}]"

    if arch and f0_valid:
        return f" [audio={best_spk}/{arch}, {f0_hz}Hz]"
    if arch:
        return f" [audio={best_spk}/{arch}]"
    if f0_valid:
        return f" [audio={best_spk}, {f0_hz}Hz]"
    return f" [audio={best_spk}]"


def _match_source_hint(cue: SubtitleCue, source_cue_map: dict[tuple[int, int], str] | None) -> str:
    if not source_cue_map:
        return ""
    src = source_cue_map.get((cue.start_ms, cue.end_ms), "")
    if not src:
        best_ov = 0
        for (s_ms, e_ms), txt in source_cue_map.items():
            ov = min(cue.end_ms, e_ms) - max(cue.start_ms, s_ms)
            if ov > best_ov:
                best_ov = ov
                src = txt
        if best_ov <= 0:
            return ""
    clean_src = re.sub(r"\s+", " ", src).strip()
    if not clean_src or clean_src == cue.text.strip():
        return ""
    return f" [en: {clean_src[:140]}]"


def tag_cues_with_llm(
    cues: list[SubtitleCue],
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    env_path: Path = DEFAULT_AUTOSUB_ENV,
    batch_size: int = 60,
    context_overlap: int = 6,
    title_hint: str = "",
    checkpoint_path: Path | None = None,
    batch_delay_s: float = 0.4,
    on_progress: Callable[[int, int, dict[str, str]], None] | None = None,
    metadata_cast: list[dict] | None = None,
    acoustic_diarize: dict | None = None,
    source_cue_map: dict[tuple[int, int], str] | None = None,
) -> tuple[list[SubtitleCue], list[str], dict[str, str], list[str]]:
    """Split dual turns, tag speakers + delivery via LLM with checkpoints, and merge clauses."""
    split_cues, dual_reply_indices = split_dual_speaker_cues_with_pairs(cues)
    if not split_cues:
        return [], [], {}, []
    meta_summary, cast_gender_hints = build_metadata_cast_context(metadata_cast)

    resolved_base = (base_url or read_env_value("GEMINI_BASE_URL", env_path)).rstrip("/")
    resolved_key = api_key if api_key is not None else read_env_value("GEMINI_API_KEY", env_path)
    if not resolved_base or not resolved_key:
        raise RuntimeError("Missing LLM base URL or API key for character tagging")

    model_chain = resolve_model_chain(model, resolved_base, resolved_key, env_path=env_path)
    print(f"[llm-cast] Model fallback chain: {', '.join(model_chain[:6])}", flush=True)

    def _promote_model(chosen: str) -> None:
        if chosen in model_chain and model_chain[0] != chosen:
            model_chain.remove(chosen)
            model_chain.insert(0, chosen)

    total_cues = len(split_cues)
    cue_speakers: list[str] = ["SPK_Default"] * total_cues
    cue_deliveries: list[str] = ["normal"] * total_cues
    speaker_to_arch: dict[str, str] = {"SPK_Default": "female_warm"}
    speaker_counts: dict[str, int] = {}
    tagged_history: list[tuple[int, str, str, str, str]] = []
    completed_until = 0
    total_batches = (total_cues + batch_size - 1) // batch_size

    if checkpoint_path and checkpoint_path.exists():
        try:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            ckpt_until = int(ckpt.get("completed_until", 0))
            if (
                0 < ckpt_until <= total_cues
                and len(ckpt.get("cue_speakers", [])) == total_cues
                and len(ckpt.get("cue_deliveries", [])) == total_cues
            ):
                completed_until = ckpt_until
                cue_speakers = list(ckpt["cue_speakers"])
                cue_deliveries = list(ckpt["cue_deliveries"])
                speaker_to_arch = dict(ckpt.get("speaker_to_arch") or speaker_to_arch)
                speaker_counts = {str(k): int(v) for k, v in (ckpt.get("speaker_counts") or {}).items()}
                tagged_history = [tuple(x) for x in (ckpt.get("tagged_history") or [])]
                print(
                    f"[llm-cast] Resuming from checkpoint at cue {completed_until}/{total_cues} "
                    f"({len(speaker_counts)} speakers)",
                    flush=True,
                )
                if on_progress:
                    on_progress(completed_until, total_cues, dict(speaker_to_arch))
        except (ValueError, TypeError, KeyError):
            completed_until = 0

    def _save_checkpoint(done_idx: int) -> None:
        if not checkpoint_path:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = checkpoint_path.with_suffix(".tmp")
        tmp_ckpt.write_text(
            json.dumps(
                {
                    "completed_until": done_idx,
                    "cue_speakers": cue_speakers,
                    "cue_deliveries": cue_deliveries,
                    "speaker_to_arch": speaker_to_arch,
                    "speaker_counts": speaker_counts,
                    "tagged_history": tagged_history[-context_overlap:],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp_ckpt.replace(checkpoint_path)

    def _tag_span(lo: int, hi: int) -> None:
        nonlocal completed_until
        lines = []
        if title_hint:
            lines.append(f"Title: {title_hint}")
        if meta_summary:
            lines.append(meta_summary)
        known_items = sorted(
            ((k, v) for k, v in speaker_to_arch.items() if k != "SPK_Default"),
            key=lambda kv: -speaker_counts.get(kv[0], 0),
        )[:40]
        if known_items:
            lines.append(f"Known cast so far: {json.dumps(dict(known_items), ensure_ascii=False)}")
        if lo > 0 and tagged_history:
            lines.append("Previous context (do NOT output these):")
            for idx_ctx, spk_ctx, arch_ctx, deliv_ctx, txt_ctx in tagged_history[-context_overlap:]:
                lines.append(f"  [ctx {idx_ctx}] ({spk_ctx}/{arch_ctx}/{deliv_ctx}) {txt_ctx}")

        lines.append("Cues to tag (output JSON for these ids):")
        batch_src_tags: list[str] = []
        for i in range(lo, hi):
            c = split_cues[i]
            turn_tag = " [dual-turn reply]" if i in dual_reply_indices else ""
            ac_tag = _match_acoustic_hint(c, acoustic_diarize)
            src_tag = _match_source_hint(c, source_cue_map)
            batch_src_tags.append(src_tag)
            lines.append(f"{i + 1}. [{c.start_ms/1000:.1f}s-{c.end_ms/1000:.1f}s]{turn_tag}{ac_tag}{src_tag} {c.text}")

        try:
            raw = call_chat_completion(
                resolved_base,
                resolved_key,
                model_chain[0],
                [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": "\n".join(lines)},
                ],
                fallback_models=model_chain[1:],
                on_model_selected=_promote_model,
            )
            items = _extract_json_array(raw)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            RuntimeError,
            ValueError,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                raise
            if hi - lo <= 6:
                raise
            mid = (lo + hi) // 2
            print(
                f"[llm-cast] Splitting failed span {lo + 1}-{hi} ({exc}) into {lo + 1}-{mid} and {mid + 1}-{hi}",
                flush=True,
            )
            _tag_span(lo, mid)
            _tag_span(mid, hi)
            return

        by_id = {int(item["id"]): item for item in items if isinstance(item, dict) and "id" in item}
        for i in range(lo, hi):
            cid = i + 1
            item = by_id.get(cid)
            if item:
                spk = str(item.get("speaker") or "SPK_Default").strip() or "SPK_Default"
                arch = str(item.get("voice") or "").strip()
                if arch not in VALID_ARCHETYPES:
                    arch = speaker_to_arch.get(spk, "female_warm")
                arch = enforce_speaker_gender_consistency(
                    spk, arch, cast_gender_hints=cast_gender_hints
                )
                deliv = str(item.get("delivery") or "normal").strip().lower()
                if deliv not in VALID_DELIVERIES:
                    deliv = "normal"
                if deliv == "normal":
                    src_hint_i = batch_src_tags[i - lo] if (i - lo) < len(batch_src_tags) else ""
                    if hint := infer_text_delivery_hint(split_cues[i].text, src_hint_i):
                        deliv = hint
                cue_speakers[i] = spk
                cue_deliveries[i] = deliv
                speaker_to_arch.setdefault(spk, arch)
                speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
            elif i > 0:
                cue_speakers[i] = cue_speakers[i - 1]
                cue_deliveries[i] = cue_deliveries[i - 1]
            tagged_history.append(
                (
                    cid,
                    cue_speakers[i],
                    speaker_to_arch[cue_speakers[i]],
                    cue_deliveries[i],
                    split_cues[i].text,
                )
            )
        completed_until = max(completed_until, hi)
        _save_checkpoint(completed_until)

    ran_live_batch = False
    for start in range(0, total_cues, batch_size):
        end = min(total_cues, start + batch_size)
        batch_num = start // batch_size + 1
        if end <= completed_until:
            continue
        if ran_live_batch and batch_delay_s > 0:
            time.sleep(batch_delay_s)
        span_lo = max(start, completed_until)
        _tag_span(span_lo, end)
        ran_live_batch = True
        if on_progress:
            on_progress(completed_until, total_cues, dict(speaker_to_arch))
        print(
            f"[llm-cast] Tagged batch {batch_num}/{total_batches} "
            f"({end}/{total_cues} cues, {len(speaker_counts)} speakers)",
            flush=True,
        )

    merged_cues, merged_speakers, merged_deliveries = merge_speaker_cues(
        split_cues, cue_speakers, deliveries=cue_deliveries
    )
    if checkpoint_path:
        checkpoint_path.unlink(missing_ok=True)
    used_speakers = set(merged_speakers)
    used_map = {s: speaker_to_arch.get(s, "female_warm") for s in used_speakers}
    return merged_cues, merged_speakers, used_map, merged_deliveries
