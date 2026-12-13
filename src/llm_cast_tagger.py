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
    rate_limit_retries: int = 5,
) -> str:
    """Send an OpenAI-compatible chat completion request with error & 429 cooldown retries."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 4096,
        }
    ).encode("utf-8")
    last_exc: Exception | None = None
    transient_attempts = 0
    rl_attempts = 0
    rl_waits = (25.0, 45.0, 60.0, 60.0)

    while True:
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
            if exc.code == 429:
                rl_attempts += 1
                if rl_attempts >= rate_limit_retries:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = rl_waits[min(rl_attempts - 1, len(rl_waits) - 1)]
                if retry_after:
                    try:
                        wait_s = max(wait_s, min(90.0, float(retry_after)))
                    except ValueError:
                        pass
                print(
                    f"[llm-cast] Rate-limited (429), cooling down {wait_s:.0f}s "
                    f"(retry {rl_attempts}/{rate_limit_retries - 1})...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            if exc.code not in {500, 502, 503, 504}:
                raise
            transient_attempts += 1
            if transient_attempts >= max_retries:
                raise
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_exc = exc
            transient_attempts += 1
            if transient_attempts >= max_retries:
                raise
        time.sleep(2 ** transient_attempts)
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
    checkpoint_path: Path | None = None,
    batch_delay_s: float = 1.5,
) -> tuple[list[SubtitleCue], list[str], dict[str, str], list[str]]:
    """Split dual turns, tag speakers + delivery via LLM with checkpoints, and merge clauses."""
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
