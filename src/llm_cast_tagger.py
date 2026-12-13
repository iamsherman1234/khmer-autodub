"""LLM-powered dialogue speaker, 14-voice archetype, and delivery tagger for Khmer subtitles."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from env_utils import read_env_value
from srt_utils import SubtitleCue, merge_speaker_cues, split_dual_speaker_cues

DEFAULT_AUTOSUB_ENV = Path("/home/ubuntu/apps/video/khmer-autosub-addon/.env")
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
VALID_DELIVERIES = ("normal", "urgent", "soft")

_SYSTEM_PROMPT = (
    "You are a movie dubbing casting director. Given numbered dialogue cues (usually in Khmer), "
    "identify who is speaking each line from conversational context, names, pronouns, and reply flow. "
    "Return ONLY valid JSON: an array of objects with keys "
    '{"id": <int>, "speaker": "<short consistent character name/role>", '
    '"voice": "<archetype>", "delivery": "normal|urgent|soft"}.\n'
    f"Allowed voice archetypes: {', '.join(VALID_ARCHETYPES)}.\n"
    "Rules:\n"
    "- Keep speaker names consistent across all batches (e.g., Commander, Soldier_1, Soldier_2, Dad, Mom, Daughter, Grandma).\n"
    "- Rapid Q&A or battle exchanges MUST alternate speakers accurately.\n"
    "- Differentiate multiple same-gender characters with distinct archetypes "
    "(e.g., male_commander vs male_gruff vs male_brisk vs male_adult vs male_elder vs male_boy; "
    "female_warrior vs female_warm vs female_soft vs female_young vs female_mature vs female_child).\n"
    "- Use delivery='urgent' for shouting, combat orders, alarms, panic, or danger; "
    "'soft' for whispers, grief, or quiet intimacy; 'normal' otherwise.\n"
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


def call_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int = 75,
    max_retries: int = 3,
) -> str:
    """Send an OpenAI-compatible chat completion request with retry on transient errors."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 4096,
        }
    ).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(max_retries):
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
            return content
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == max_retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
        time.sleep(2 ** (attempt + 1))
    assert last_exc is not None
    raise last_exc


def tag_cues_with_llm(
    cues: list[SubtitleCue],
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    env_path: Path = DEFAULT_AUTOSUB_ENV,
    batch_size: int = 25,
    context_overlap: int = 6,
    title_hint: str = "",
) -> tuple[list[SubtitleCue], list[str], dict[str, str], list[str]]:
    """Split dual turns, tag speakers + delivery via LLM, and merge same-speaker clauses."""
    split_cues = split_dual_speaker_cues(cues)
    if not split_cues:
        return [], [], {}, []

    resolved_base = (base_url or read_env_value("GEMINI_BASE_URL", env_path)).rstrip("/")
    resolved_key = api_key if api_key is not None else read_env_value("GEMINI_API_KEY", env_path)
    resolved_model = (
        model
        or read_env_value("GEMINI_FALLBACK_MODELS", env_path).split(",")[0].strip()
        or "gemini-3-flash-preview"
    )
    if not resolved_base or not resolved_key:
        raise RuntimeError("Missing LLM base URL or API key for character tagging")

    cue_speakers: list[str] = ["SPK_Default"] * len(split_cues)
    cue_deliveries: list[str] = ["normal"] * len(split_cues)
    speaker_to_arch: dict[str, str] = {"SPK_Default": "female_warm"}
    speaker_counts: dict[str, int] = {}
    tagged_history: list[tuple[int, str, str, str, str]] = []
    total_cues = len(split_cues)
    total_batches = (total_cues + batch_size - 1) // batch_size

    def _tag_span(lo: int, hi: int) -> None:
        lines = []
        if title_hint:
            lines.append(f"Title: {title_hint}")
        known_items = sorted(
            ((k, v) for k, v in speaker_to_arch.items() if k != "SPK_Default"),
            key=lambda kv: -speaker_counts.get(kv[0], 0),
        )[:20]
        if known_items:
            lines.append(f"Known cast so far: {json.dumps(dict(known_items), ensure_ascii=False)}")
        if lo > 0 and tagged_history:
            lines.append("Previous context (do NOT output these):")
            for idx_ctx, spk_ctx, arch_ctx, deliv_ctx, txt_ctx in tagged_history[-context_overlap:]:
                lines.append(f"  [ctx {idx_ctx}] ({spk_ctx}/{arch_ctx}/{deliv_ctx}) {txt_ctx}")

        lines.append("Cues to tag (output JSON for these ids):")
        for i in range(lo, hi):
            c = split_cues[i]
            lines.append(f"{i + 1}. [{c.start_ms/1000:.1f}s-{c.end_ms/1000:.1f}s] {c.text}")

        try:
            raw = call_chat_completion(
                resolved_base,
                resolved_key,
                resolved_model,
                [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": "\n".join(lines)},
                ],
            )
            items = _extract_json_array(raw)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            RuntimeError,
            ValueError,
        ) as exc:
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
                deliv = str(item.get("delivery") or "normal").strip().lower()
                if deliv not in VALID_DELIVERIES:
                    deliv = "normal"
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

    for start in range(0, total_cues, batch_size):
        end = min(total_cues, start + batch_size)
        batch_num = start // batch_size + 1
        _tag_span(start, end)
        print(
            f"[llm-cast] Tagged batch {batch_num}/{total_batches} "
            f"({end}/{total_cues} cues, {len(speaker_counts)} speakers)",
            flush=True,
        )

    merged_cues, merged_speakers, merged_deliveries = merge_speaker_cues(
        split_cues, cue_speakers, deliveries=cue_deliveries
    )
    used_speakers = set(merged_speakers)
    used_map = {s: speaker_to_arch.get(s, "female_warm") for s in used_speakers}
    return merged_cues, merged_speakers, used_map, merged_deliveries
