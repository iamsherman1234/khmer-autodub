"""Client bridge to query and export Khmer subtitles from khmer-autosub-addon."""

from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from env_utils import read_env_value
from srt_utils import _TIMESTAMP_RE, _to_ms, clean_subtitle_text

DEFAULT_AUTOSUB_URL = "http://127.0.0.1:7205"
DEFAULT_AUTOSUB_ENV = Path("/home/ubuntu/apps/video/khmer-autosub-addon/.env")

_KHMER_LOOKALIKE_NIKHAHIT_RE = re.compile(r"([\u1780-\u17ff])[\u0ecd\u0e4d]+")
_SLASH_ALT_RE = re.compile(r"([\u1780-\u17ff][^\n/]{1,120}?)\s+/\s+[^\n/]*[\u1780-\u17ff][^\n/]*")
_HTML_TAG_RE = re.compile(r"</?([ibu])>", re.IGNORECASE)
_UNIVERSAL_LATIN_ABBR = frozenset(
    {
        "mr", "mrs", "ms", "dr", "jr", "sr", "vs", "km", "kg", "mg", "ml",
        "cm", "mm", "hz", "khz", "mhz", "ghz", "fps", "kbps", "mbps",
        "gb", "mb", "tb", "am", "pm", "ok",
    }
)


def sanitize_khmer_draft_for_review(draft: str, source_text: str) -> str:
    """Clean Lao/Thai lookalike marks, foreign scripts, and unapproved Latin tokens from a Khmer cue draft."""
    text = _KHMER_LOOKALIKE_NIKHAHIT_RE.sub("\\1\u17c6", unicodedata.normalize("NFC", draft or "").strip())
    if not text:
        return ""
    allowed_tags = {m.group(1).lower() for m in _HTML_TAG_RE.finditer(source_text or "")}
    allowed_latin = {w.lower() for w in re.findall(r"[A-Za-z]+", source_text or "")} | _UNIVERSAL_LATIN_ABBR

    # Strip any disallowed HTML tags while keeping source-matched <i>/<b>/<u>.
    def _filter_tag(match: re.Match[str]) -> str:
        return match.group(0) if match.group(1).lower() in allowed_tags else ""

    text = _HTML_TAG_RE.sub(_filter_tag, text)

    cleaned_chars: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x1780 <= cp <= 0x17FF or (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or ch.isdigit():
            cleaned_chars.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "M")):
            continue
        cleaned_chars.append(ch)
    out = "".join(cleaned_chars)

    has_khmer = bool(re.search(r"[\u1780-\u17a2]", out))
    if has_khmer:
        out = re.sub(
            r"[A-Za-z]+",
            lambda m: m.group(0) if m.group(0).lower() in allowed_latin else "",
            out,
        )
    if "/" not in (source_text or ""):
        out = _SLASH_ALT_RE.sub(r"\1", out)
    out = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in out.splitlines())
    return out.strip()


class AutosubClient:
    """HTTP client for khmer-autosub-addon's local cache, export, and dub-cast endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_AUTOSUB_URL,
        admin_token: str | None = None,
        env_path: Path = DEFAULT_AUTOSUB_ENV,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.env_path = env_path
        self.admin_token = (
            admin_token
            if admin_token is not None
            else read_env_value("ADMIN_TOKEN", env_path)
        )

    def _get(self, path: str) -> bytes:
        req = urllib.request.Request(f"{self.base_url}{path}")
        if self.admin_token:
            req.add_header("Authorization", f"Bearer {self.admin_token}")
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()

    def _post_json(self, path: str, payload: dict) -> bytes:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-khmer-admin": "1",
            },
        )
        if self.admin_token:
            req.add_header("Authorization", f"Bearer {self.admin_token}")
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()

    def get_cast_plan(self, cache_key: str) -> dict | None:
        """Fetch pre-tagged bilingual cast_plan for cache_key if available on autosub."""
        safe_key = urllib.parse.quote(cache_key, safe="")
        try:
            data = json.loads(self._get(f"/api/cast/{safe_key}").decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
            return None
        plan = data.get("cast_plan") if isinstance(data, dict) else None
        if isinstance(plan, dict) and plan.get("cues") and plan.get("speaker_to_archetype"):
            return plan
        return None

    def save_cast_plan(self, cache_key: str, cast_plan: dict, source: str = "autodub") -> bool:
        """Persist generated cast_plan back into khmer-autosub-addon sidecar storage."""
        safe_key = urllib.parse.quote(cache_key, safe="")
        try:
            self._post_json(
                f"/api/cast/{safe_key}",
                {"source": source, "cast_plan": cast_plan},
            )
            return True
        except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
            return False

    def list_cache(self, query: str = "") -> list[dict]:
        """List cached translated Khmer tracks matching query."""
        qs = urllib.parse.urlencode({"q": query}) if query else ""
        suffix = f"?{qs}" if qs else ""
        return json.loads(self._get(f"/api/cache{suffix}").decode("utf-8"))

    def export_subtitle(self, cache_key: str, ext: str = "srt", bilingual: bool = False) -> str:
        """Download an exported SRT or VTT subtitle by cache_key."""
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in {"srt", "vtt"}:
            raise ValueError(f"Unsupported subtitle format: {ext}")
        safe_key = urllib.parse.quote(cache_key, safe="")
        suffix = "?bilingual=1" if bilingual else ""
        return self._get(f"/api/export/{safe_key}.{clean_ext}{suffix}").decode("utf-8")

    @staticmethod
    def _parse_raw_srt_blocks(srt_text: str) -> list[tuple[tuple[int, int], list[str]]]:
        norm = srt_text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
        blocks: list[tuple[tuple[int, int], list[str]]] = []
        for block in re.split(r"\n{2,}", norm):
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            ts_idx = next((i for i, ln in enumerate(lines) if _TIMESTAMP_RE.search(ln)), None)
            if ts_idx is None:
                continue
            m = _TIMESTAMP_RE.search(lines[ts_idx])
            if not m:
                continue
            s_ms = _to_ms(m.group(1), m.group(2), m.group(3), m.group(4))
            e_ms = _to_ms(m.group(5), m.group(6), m.group(7), m.group(8))
            if e_ms > s_ms:
                blocks.append(((s_ms, e_ms), lines[ts_idx + 1 :]))
        return blocks

    def export_source_cue_map(self, cache_key: str) -> dict[tuple[int, int], str]:
        """Return {(start_ms, end_ms): original_source_text} from bilingual AutoSub export."""
        if not cache_key:
            return {}
        try:
            km_srt = self.export_subtitle(cache_key, ext="srt", bilingual=False)
            bi_srt = self.export_subtitle(cache_key, ext="srt", bilingual=True)
        except Exception:
            return {}
        km_blocks = self._parse_raw_srt_blocks(km_srt)
        bi_blocks = self._parse_raw_srt_blocks(bi_srt)
        km_by_span: dict[tuple[int, int], list[str]] = dict(km_blocks)
        out: dict[tuple[int, int], str] = {}
        for idx, (span, bi_lines) in enumerate(bi_blocks):
            km_lines = km_by_span.get(span)
            if km_lines is None and idx < len(km_blocks):
                km_lines = km_blocks[idx][1]
            if not km_lines or len(bi_lines) <= len(km_lines):
                continue
            src_text = clean_subtitle_text(" ".join(bi_lines[len(km_lines) :]))
            km_text = clean_subtitle_text(" ".join(km_lines))
            if src_text and src_text != km_text:
                out[span] = src_text
        return out

    def resolve_and_save(
        self,
        dest_path: Path,
        cache_key: str | None = None,
        query: str | None = None,
    ) -> tuple[dict | None, Path]:
        """Fetch an SRT by explicit cache_key or top search match and write to disk."""
        matched: dict | None = None
        selected_key = cache_key
        if not selected_key:
            items = self.list_cache(query or "")
            if not items:
                raise LookupError(f"No cached Khmer subtitle found for query={query!r}")
            matched = items[0]
            selected_key = matched["cache_key"]

        srt_text = self.export_subtitle(selected_key, ext="srt")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(srt_text, encoding="utf-8")
        return matched, dest_path

    def start_prewarm(
        self,
        media_id: str,
        media_type: str = "movie",
        srt_text: str | None = None,
        story: str = "",
        lang: str = "eng",
    ) -> dict:
        """Enqueue an AutoSub Khmer translation job for media_id (or uploaded SRT text)."""
        payload: dict[str, object] = {
            "type": media_type if media_type in {"movie", "series"} else "movie",
            "media": media_id.strip(),
        }
        if srt_text is not None:
            payload["text"] = srt_text
            if story.strip():
                payload["story"] = story.strip()[:1900]
            if lang.strip():
                payload["lang"] = lang.strip()[:3]
        return json.loads(self._post_json("/api/prewarm", payload).decode("utf-8"))

    def get_translation_job(self, job_id: str) -> dict:
        """Fetch AutoSub translation job status and progress by ID."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return json.loads(self._get(f"/api/jobs/{safe_id}").decode("utf-8"))

    def retry_translation_job(self, job_id: str) -> dict:
        """Kick a previously FAILED/CANCELLED AutoSub job back onto the translation queue."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return json.loads(self._post_json(f"/api/jobs/{safe_id}/retry", {}).decode("utf-8"))

    def repair_translation_job(self, job_id: str) -> dict:
        """Trigger AutoSub's /repair pass on a NEEDS_REVIEW job."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return json.loads(self._post_json(f"/api/jobs/{safe_id}/repair", {}).decode("utf-8"))

    def get_review_cue(self, job_id: str, after: int = 0) -> dict:
        """Fetch the next flagged cue awaiting review for a NEEDS_REVIEW AutoSub job."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return json.loads(self._get(f"/api/jobs/{safe_id}/review?after={int(after)}").decode("utf-8"))

    def save_review_cue(self, job_id: str, cue: int, text: str, revision: str) -> dict:
        """Submit a repaired cue translation for a NEEDS_REVIEW AutoSub job."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return json.loads(
            self._post_json(
                f"/api/jobs/{safe_id}/review",
                {"cue": int(cue), "text": text, "revision": revision},
            ).decode("utf-8")
        )

    def _translate_single_cue_via_llm(
        self,
        source_text: str,
        prev_text: str = "",
        next_text: str = "",
    ) -> str:
        """Translate one flagged subtitle cue to natural spoken Khmer via configured LLM proxy."""
        try:
            from llm_cast_tagger import call_chat_completion, resolve_model_chain

            base_url = read_env_value("GEMINI_BASE_URL", self.env_path).rstrip("/")
            api_key = read_env_value("GEMINI_API_KEY", self.env_path)
            if not base_url or not api_key:
                return ""
            model_chain = resolve_model_chain(None, base_url, api_key, env_path=self.env_path)
            if not model_chain:
                return ""
            ctx_parts = []
            if prev_text.strip():
                ctx_parts.append(f"Previous line: {prev_text.strip()}")
            if next_text.strip():
                ctx_parts.append(f"Next line: {next_text.strip()}")
            ctx_block = ("\n".join(ctx_parts) + "\n") if ctx_parts else ""
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Translate the single movie subtitle line into natural spoken Cambodian Khmer. "
                        "Use ONLY pure Khmer script (no Thai, Lao, or English words except acronyms/names already in the line). "
                        "Preserve leading '- ' dual-speaker turn markers if present. Return ONLY the Khmer line with no quotes or explanation."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{ctx_block}Line to translate: {source_text.strip()}",
                },
            ]
            raw = call_chat_completion(
                base_url,
                api_key,
                model_chain[0],
                messages,
                timeout=30,
                max_retries=1,
                rate_limit_retries=2,
                fallback_models=model_chain[1:4],
            )
            cleaned = re.sub(r"^['\"«»“”`]+|['\"«»“”`]+$", "", raw.strip()).strip()
            return sanitize_khmer_draft_for_review(cleaned, source_text)
        except Exception:
            return ""

    def auto_resolve_review_cues(
        self,
        job_id: str,
        progress_cb: Callable[[str], None] | None = None,
        max_cues: int = 15,
    ) -> str | None:
        """Auto-repair residual NEEDS_REVIEW cues via draft cleanup or single-cue LLM fallback."""
        for _ in range(max(1, max_cues)):
            try:
                rev = self.get_review_cue(job_id, after=0)
            except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
                return None
            cue_obj = rev.get("cue") or {}
            if "id" not in cue_obj:
                return None
            cue_num = int(cue_obj["id"])
            src_txt = str(cue_obj.get("text") or "")
            draft = str(rev.get("draft") or "")
            issue = str(rev.get("issue") or "")
            revision = str(rev.get("revision") or "")

            candidates: list[str] = []
            cleaned_draft = sanitize_khmer_draft_for_review(draft, src_txt) if draft else ""
            has_khmer_draft = bool(cleaned_draft and re.search(r"[\u1780-\u17a2]", cleaned_draft))
            if "foreign_script" not in issue and has_khmer_draft:
                candidates.append(cleaned_draft)
            llm_line = self._translate_single_cue_via_llm(
                src_txt,
                prev_text=str(rev.get("previous") or ""),
                next_text=str(rev.get("following") or ""),
            )
            if llm_line and llm_line not in candidates:
                candidates.append(llm_line)
            if has_khmer_draft and cleaned_draft not in candidates:
                candidates.append(cleaned_draft)

            saved_res: dict | None = None
            for cand in candidates:
                try:
                    saved_res = self.save_review_cue(job_id, cue_num, cand, revision)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code == 422:
                        continue
                    return None
                except (urllib.error.URLError, ValueError):
                    return None
            if saved_res is None:
                return None
            if progress_cb:
                progress_cb(
                    f"[autosub] Auto-repaired flagged cue #{cue_num} ({issue}); "
                    f"remaining={saved_res.get('remaining')}"
                )
            if str(saved_res.get("state") or "").upper() == "COMPLETED" and saved_res.get("result"):
                return str(saved_res["result"]).strip()
        return None

    @staticmethod
    def _is_retail_cache_row(row: dict) -> bool:
        raw_rel = row.get("release_json")
        rel: dict = {}
        if isinstance(raw_rel, dict):
            rel = raw_rel
        elif isinstance(raw_rel, str) and raw_rel.strip():
            try:
                parsed = json.loads(raw_rel)
                if isinstance(parsed, dict):
                    rel = parsed
            except ValueError:
                rel = {}
        if str(rel.get("source") or "").strip().lower() == "whisper_asr":
            return False
        return bool(str(rel.get("filename") or rel.get("release") or "").strip())

    def ensure_khmer_subtitle(
        self,
        media_id: str,
        media_type: str = "movie",
        poll_interval: float = 4.0,
        timeout_sec: float = 1800.0,
        progress_cb: Callable[[str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        srt_text: str | None = None,
        story: str = "",
        skip_cache: bool = False,
        lang: str = "eng",
    ) -> str:
        """Resolve an existing cached Khmer sub for media_id, or prewarm and wait for it."""
        clean_id = (media_id or "").strip()
        if not clean_id:
            raise ValueError("media_id is required to auto-translate subtitles")

        fallback_cache_key = ""
        if srt_text is None and not skip_cache:
            exact_rows = [
                row
                for row in self.list_cache(clean_id)
                if str(row.get("media_id") or "").strip().lower() == clean_id.lower()
                and str(row.get("cache_key") or "").strip()
            ]
            retail_row = next((r for r in exact_rows if self._is_retail_cache_row(r)), None)
            if retail_row is not None:
                key = str(retail_row.get("cache_key") or "").strip()
                if progress_cb:
                    progress_cb(f"[autosub] Matched existing retail Khmer sub cache: {key[:12]}...")
                return key
            if exact_rows:
                fallback_cache_key = str(exact_rows[0].get("cache_key") or "").strip()
                if not clean_id.lower().startswith(("tt", "tmdb:")):
                    if progress_cb:
                        progress_cb(f"[autosub] Matched existing Khmer sub cache: {fallback_cache_key[:12]}...")
                    return fallback_cache_key
                if progress_cb:
                    progress_cb(
                        f"[autosub] Skipping non-retail cache row ({fallback_cache_key[:12]}...) to fetch retail subtitle..."
                    )

        if progress_cb:
            if clean_id.startswith("vidsub:"):
                src_label = "extracted video SRT"
            elif clean_id.startswith("syncsub:"):
                src_label = "video-synced SRT"
            elif srt_text is not None:
                src_label = "transcribed audio SRT"
            else:
                src_label = clean_id
            progress_cb(f"[autosub] Requesting Khmer translation for {src_label} ({media_type})...")
        try:
            started = self.start_prewarm(
                clean_id,
                media_type=media_type,
                srt_text=srt_text,
                story=story,
                lang=lang,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and fallback_cache_key:
                if progress_cb:
                    progress_cb(
                        f"[autosub] No retail subtitle found on OpenSubtitles; reusing existing cache {fallback_cache_key[:12]}..."
                    )
                return fallback_cache_key
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(
                f"AutoSub prewarm failed (HTTP {exc.code}): {detail or exc.reason}"
            ) from exc

        prewarm_id = str(started.get("id") or "").strip()
        if not prewarm_id:
            raise RuntimeError(f"AutoSub prewarm did not return a job id: {started!r}")

        init_state = str(started.get("state") or "").upper()
        if init_state in {"FAILED", "CANCELLED", "NEEDS_REVIEW"}:
            if progress_cb:
                action_lbl = "repair" if init_state == "NEEDS_REVIEW" else "retry"
                progress_cb(f"[autosub] Existing AutoSub job #{prewarm_id} was {init_state}; triggering {action_lbl}...")
            try:
                if init_state == "NEEDS_REVIEW":
                    self.repair_translation_job(prewarm_id)
                else:
                    self.retry_translation_job(prewarm_id)
            except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
                pass

        if progress_cb:
            progress_cb(f"[autosub] Queued AutoSub translation job #{prewarm_id}...")

        known_total = 0
        if srt_text:
            known_total = len(re.findall(r"(?m)^\d+\s*$", srt_text))

        deadline = time.monotonic() + timeout_sec
        last_marker: tuple[str, object] | None = None
        limit_retries_left = 3
        review_repaired_once = False
        while True:
            if is_cancelled and is_cancelled():
                raise RuntimeError("Cancelled while waiting for AutoSub translation")
            status = self.get_translation_job(prewarm_id)
            state = str(status.get("state") or "").upper()
            progress = status.get("progress")
            api_total = status.get("total") or status.get("total_cues") or status.get("cue_count")
            total_cues = int(api_total) if isinstance(api_total, (int, float)) and api_total > 0 else known_total
            marker = (state, progress)
            if progress_cb and marker != last_marker:
                last_marker = marker
                if progress not in (None, ""):
                    done_n = int(progress)
                    if total_cues > 0:
                        pct_val = min(100, int(round(done_n * 100 / total_cues)))
                        prog_label = f" ({done_n}/{total_cues} cues, {pct_val}%)"
                    else:
                        prog_label = f" ({done_n} cues)"
                else:
                    prog_label = ""
                progress_cb(f"[autosub] Translation {prewarm_id}: {state}{prog_label}")

            if state == "COMPLETED" and status.get("result"):
                return str(status["result"]).strip()
            if state == "NEEDS_REVIEW":
                if not review_repaired_once:
                    review_repaired_once = True
                    if progress_cb:
                        progress_cb(
                            f"[autosub] Translation {prewarm_id} hit NEEDS_REVIEW; triggering repair pass..."
                        )
                    repair_ok = False
                    try:
                        self.repair_translation_job(prewarm_id)
                        repair_ok = True
                    except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
                        repair_ok = False
                    if repair_ok:
                        last_marker = None
                        wait_s = min(2.0, max(0.0, poll_interval))
                        if wait_s > 0:
                            time.sleep(wait_s)
                        continue
                if progress_cb:
                    progress_cb(f"[autosub] Resolving remaining NEEDS_REVIEW cue(s) on #{prewarm_id}...")
                resolved_key = self.auto_resolve_review_cues(prewarm_id, progress_cb=progress_cb)
                if resolved_key:
                    return resolved_key
            if state in {"FAILED", "CANCELLED", "NEEDS_REVIEW"}:
                failure = str(status.get("failure") or state)
                is_transient_limit = state == "FAILED" and any(
                    tok in failure.lower() for tok in ("provider_limit", "rate", "429", "quota")
                )
                if is_transient_limit and limit_retries_left > 0:
                    limit_retries_left -= 1
                    wait_s = min(35.0, max(0.0, poll_interval * 8.0))
                    if progress_cb:
                        progress_cb(
                            f"[autosub] Hit {failure}; cooling down {int(wait_s)}s and resuming #{prewarm_id}..."
                        )
                    if wait_s > 0:
                        for _ in range(int(wait_s)):
                            if is_cancelled and is_cancelled():
                                raise RuntimeError("Cancelled while waiting for AutoSub translation")
                            time.sleep(1.0)
                    try:
                        self.retry_translation_job(prewarm_id)
                        last_marker = None
                        continue
                    except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
                        pass
                raise RuntimeError(f"AutoSub job {prewarm_id} {state}: {failure}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for AutoSub translation {prewarm_id}")
            time.sleep(poll_interval)
