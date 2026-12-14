"""Stremio addon catalog & stream resolver bridging local and remote Stremio addons."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

DEFAULT_CINEMETA_BASE = "https://v3-cinemeta.strem.io"
MAX_DIRECT_UPLOAD_GB = 9.8

DEFAULT_ADDONS: tuple[dict[str, str], ...] = (
    {
        "id": "111477",
        "name": "111477 FTP Addon",
        "base_url": "https://st.111477.xyz/config/aHR0cHM6Ly9hLjExMTQ3Ny54eXovOjpzb3J0PWZpbGUtZGVzYzo6dG1kYj03YzAxN2Q1OGY1NDEwOTU3YWFlOTllNDk5NTIxZTk1Yjo6bmFtZT1GVFA6OnJhbmRvbT0xOjpjaGs9MQ",
        "kind": "stream",
    },
    {
        "id": "flystream",
        "name": "FlyStream (Local 7220)",
        "base_url": "http://127.0.0.1:7220",
        "kind": "stream",
    },
    {
        "id": "mkvbase",
        "name": "MkvBase (Local 7099)",
        "base_url": "http://127.0.0.1:7099",
        "kind": "stream",
    },
    {
        "id": "arrowtv",
        "name": "ArrowTV Ultra (Local 7195)",
        "base_url": "http://127.0.0.1:7195",
        "kind": "catalog+stream",
    },
    {
        "id": "telegram",
        "name": "Telegram Cinema (Local 7065)",
        "base_url": "http://127.0.0.1:7065",
        "kind": "catalog+stream",
    },
)

_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(GB|GiB|MB|MiB)\b", re.IGNORECASE)
_RES_P_RE = re.compile(r"(?:^|[^0-9])(2160|1440|1080|720|540|480|360)p?(?:$|[^0-9])", re.IGNORECASE)
_4K_RE = re.compile(r"\b(4k|uhd)\b", re.IGNORECASE)


def parse_resolution_p(text: str) -> int | None:
    """Parse video resolution height (e.g. 720, 1080, 2160) from stream labels or URLs."""
    raw = text or ""
    if _4K_RE.search(raw):
        return 2160
    matches = _RES_P_RE.findall(raw)
    if matches:
        for val in matches:
            num = int(val)
            if num in {360, 480, 540, 720, 1080, 1440, 2160}:
                return num
    if re.search(r"\bfhd\b", raw, re.IGNORECASE):
        return 1080
    if re.search(r"\bhd\b", raw, re.IGNORECASE):
        return 720
    if re.search(r"\bsd\b", raw, re.IGNORECASE):
        return 480
    return None


def normalize_addon_base(raw_url: str) -> str:
    """Convert stremio:// or manifest.json URLs into a clean HTTP/HTTPS addon base URL."""
    url = raw_url.strip()
    if not url:
        raise ValueError("Addon manifest URL is empty")
    if url.startswith("stremio://"):
        url = "https://" + url[len("stremio://") :]
    if not url.startswith(("http://", "https://")):
        raise ValueError("Addon URL must start with http://, https://, or stremio://")
    url = re.sub(r"/manifest\.json(?:\?.*)?$", "", url.rstrip("/"), flags=re.IGNORECASE)
    return url.rstrip("/")


def parse_size_gb(text: str) -> float | None:
    """Parse file size mention like '1.8 GB' or '950 MB' into gigabytes."""
    m = _SIZE_RE.search(text or "")
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("m"):
        return round(val / 1024.0, 2)
    return round(val, 2)


def _fetch_json(url: str, timeout: float = 7.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "KhmerAutoDub/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, dict) else {}


class StremioAddonClient:
    """Resolves movies, series, and video streams from preset or custom Stremio addons."""

    def __init__(
        self,
        addons: tuple[dict[str, str], ...] = DEFAULT_ADDONS,
        cinemeta_base: str = DEFAULT_CINEMETA_BASE,
    ) -> None:
        self.addons = list(addons)
        self.addons_by_id = {a["id"]: a for a in self.addons}
        self.cinemeta_base = cinemeta_base.rstrip("/")

    def list_presets(self) -> list[dict[str, str]]:
        return [{"id": a["id"], "name": a["name"], "kind": a["kind"]} for a in self.addons]

    def _catalog_urls_for_source(
        self,
        media_type: str,
        query: str,
        source: str,
        custom_url: str,
    ) -> list[tuple[str, str]]:
        q_enc = urllib.parse.quote(query, safe="")
        urls: list[tuple[str, str]] = []

        if source == "custom" and custom_url.strip():
            base = normalize_addon_base(custom_url)
            try:
                manifest = _fetch_json(f"{base}/manifest.json", timeout=5.0)
                for cat in manifest.get("catalogs", []):
                    if cat.get("type") == media_type and cat.get("id"):
                        cid = urllib.parse.quote(str(cat["id"]), safe="")
                        suffix = f"/search={q_enc}.json" if query else ".json"
                        urls.append((manifest.get("name", "Custom Addon"), f"{base}/catalog/{media_type}/{cid}{suffix}"))
                        break
            except Exception:
                pass
        elif source in {"arrowtv", "telegram"}:
            cat_id = "arrowtv-trending" if source == "arrowtv" else ("tg-movies" if media_type == "movie" else "tg-series")
            base = self.addons_by_id[source]["base_url"]
            suffix = f"/search={q_enc}.json" if query else ".json"
            urls.append((self.addons_by_id[source]["name"], f"{base}/catalog/{media_type}/{cat_id}{suffix}"))

        cm_suffix = f"/search={q_enc}.json" if query else ".json"
        urls.append(("Cinemeta", f"{self.cinemeta_base}/catalog/{media_type}/top{cm_suffix}"))
        return urls

    def search_catalog(
        self,
        query: str = "",
        media_type: str = "movie",
        source: str = "all",
        custom_url: str = "",
    ) -> list[dict[str, Any]]:
        clean_type = media_type if media_type in {"movie", "series"} else "movie"
        q = query.strip()
        if re.match(r"^tt\d{5,}$", q):
            try:
                meta = _fetch_json(f"{self.cinemeta_base}/meta/{clean_type}/{q}.json", timeout=6.0).get("meta")
                if isinstance(meta, dict) and meta.get("id"):
                    return [
                        {
                            "id": str(meta["id"]),
                            "type": clean_type,
                            "name": str(meta.get("name") or q),
                            "year": str(meta.get("releaseInfo") or meta.get("year") or ""),
                            "poster": str(meta.get("poster") or ""),
                            "source": "IMDb Lookup",
                        }
                    ]
            except Exception:
                return [{"id": q, "type": clean_type, "name": q, "year": "", "poster": "", "source": "Direct ID"}]

        targets = self._catalog_urls_for_source(clean_type, q, source, custom_url)
        items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for src_name, url in targets:
            try:
                metas = _fetch_json(url, timeout=6.0).get("metas", [])
            except Exception:
                continue
            for m in metas:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id") or "").strip()
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                items.append(
                    {
                        "id": mid,
                        "type": str(m.get("type") or clean_type),
                        "name": str(m.get("name") or mid),
                        "year": str(m.get("releaseInfo") or m.get("year") or ""),
                        "poster": str(m.get("poster") or ""),
                        "source": src_name,
                    }
                )
        return items[:40]

    def _target_stream_addons(self, source: str, custom_url: str) -> list[tuple[str, str]]:
        if source == "custom":
            base = normalize_addon_base(custom_url)
            return [("Custom Addon", base)]
        if source in self.addons_by_id:
            addon = self.addons_by_id[source]
            return [(addon["name"], addon["base_url"])]
        targets = [(a["name"], a["base_url"]) for a in self.addons]
        if custom_url.strip():
            targets.append(("Custom Addon", normalize_addon_base(custom_url)))
        return targets

    def list_streams(
        self,
        media_id: str,
        media_type: str = "movie",
        source: str = "all",
        custom_url: str = "",
    ) -> dict[str, Any]:
        clean_type = media_type if media_type in {"movie", "series"} else "movie"
        mid = media_id.strip()
        if not mid:
            raise ValueError("media_id is required")
        encoded_id = urllib.parse.quote(mid, safe=":")
        targets = self._target_stream_addons(source, custom_url)

        results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        def _query_one(src_name: str, base_url: str) -> tuple[str, list[dict[str, Any]], str]:
            url = f"{base_url.rstrip('/')}/stream/{clean_type}/{encoded_id}.json"
            try:
                data = _fetch_json(url, timeout=8.0)
                return src_name, list(data.get("streams", []) or []), ""
            except Exception as exc:
                return src_name, [], str(exc)

        with ThreadPoolExecutor(max_workers=max(1, min(6, len(targets)))) as pool:
            futures = [pool.submit(_query_one, name, base) for name, base in targets]
            for fut in as_completed(futures):
                src_name, raw_streams, err = fut.result()
                if err:
                    errors.append({"source": src_name, "error": err})
                    continue
                for s in raw_streams:
                    if not isinstance(s, dict):
                        continue
                    stream_url = str(s.get("url") or "").strip()
                    if not stream_url.startswith(("http://", "https://")):
                        continue
                    s_name = str(s.get("name") or "").strip()
                    s_title = str(s.get("title") or s.get("description") or "").strip()
                    decoded_url = urllib.parse.unquote(stream_url)
                    combined = f"{s_name}\n{s_title}\n{decoded_url}"
                    size_gb = parse_size_gb(f"{s_name}\n{s_title}")
                    resolution_p = parse_resolution_p(combined)
                    low_comb = combined.lower()
                    is_hls = ".m3u8" in stream_url.lower()
                    is_mp4 = ".mp4" in f"{s_name}\n{s_title}".lower() or stream_url.lower().split("?", 1)[0].endswith(".mp4")
                    is_h264 = any(tok in low_comb for tok in ("h264", "h.264", "x264", "avc"))
                    is_hevc = any(tok in low_comb for tok in ("h265", "h.265", "x265", "hevc"))
                    oversized = bool(size_gb is not None and size_gb > MAX_DIRECT_UPLOAD_GB)
                    results.append(
                        {
                            "source": src_name,
                            "name": s_name,
                            "title": s_title,
                            "url": stream_url,
                            "size_gb": size_gb,
                            "resolution_p": resolution_p,
                            "is_hls": is_hls,
                            "is_mp4": is_mp4,
                            "is_h264": is_h264,
                            "is_hevc": is_hevc,
                            "oversized": oversized,
                        }
                    )

        results.sort(
            key=lambda item: (
                item["oversized"],
                item["size_gb"] is None,
                item["size_gb"] if item["size_gb"] is not None else 9999.0,
                item["resolution_p"] if item["resolution_p"] is not None else 9999,
                item["is_hls"],
                not item["is_h264"],
                not item["is_mp4"],
            )
        )
        return {"streams": results, "errors": errors}
