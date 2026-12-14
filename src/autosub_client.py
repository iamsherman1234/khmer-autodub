"""Client bridge to query and export Khmer subtitles from khmer-autosub-addon."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from env_utils import read_env_value

DEFAULT_AUTOSUB_URL = "http://127.0.0.1:7205"
DEFAULT_AUTOSUB_ENV = Path("/home/ubuntu/apps/video/khmer-autosub-addon/.env")


class AutosubClient:
    """HTTP client for khmer-autosub-addon's local cache, export, and dub-cast endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_AUTOSUB_URL,
        admin_token: str | None = None,
        env_path: Path = DEFAULT_AUTOSUB_ENV,
    ) -> None:
        self.base_url = base_url.rstrip("/")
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

    def export_subtitle(self, cache_key: str, ext: str = "srt") -> str:
        """Download an exported SRT or VTT subtitle by cache_key."""
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in {"srt", "vtt"}:
            raise ValueError(f"Unsupported subtitle format: {ext}")
        safe_key = urllib.parse.quote(cache_key, safe="")
        return self._get(f"/api/export/{safe_key}.{clean_ext}").decode("utf-8")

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
