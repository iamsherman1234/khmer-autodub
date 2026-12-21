"""Stremio addon manifest, catalog, meta, stream, and subtitle builders."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Any

from autosub_client import AutosubClient
from gamedrive_cdn import BROWSER_USER_AGENT, GameDriveCdnResolver, extract_pixeldrain_id
from job_store import JobStore

STREMIO_MANIFEST: dict[str, Any] = {
    "id": "org.khmerautodub.addon",
    "version": "1.1.0",
    "name": "Khmer AutoDub (VoxCPM2)",
    "description": "Khmer-dubbed movies & series powered by VoxCPM2 + Demucs + GameDrive CDN.",
    "resources": ["catalog", "meta", "stream", "subtitles"],
    "types": ["movie", "series"],
    "idPrefixes": ["tt", "tmdb:", "autodub:"],
    "catalogs": [
        {
            "type": "movie",
            "id": "khmer-autodub",
            "name": "Khmer AutoDub Movies",
            "extra": [{"name": "search", "isRequired": False}],
        },
        {
            "type": "series",
            "id": "khmer-autodub-series",
            "name": "Khmer AutoDub Series",
            "extra": [{"name": "search", "isRequired": False}],
        },
    ],
}


def parse_stremio_extra(extra_str: str | None) -> dict[str, str]:
    """Parse Stremio path extra segment such as 'search=Peabody&skip=0'."""
    if not extra_str:
        return {}
    parsed = urllib.parse.parse_qs(extra_str, keep_blank_values=False)
    return {k: v[0] for k, v in parsed.items() if v}


def _is_series_media_id(media_id: str) -> bool:
    return bool(re.match(r"^(?:tmdb:\d+|[^:]+):\d+:\d+$", media_id or "", re.IGNORECASE))


def _base_media_id(raw_id: str) -> str:
    clean = (raw_id or "").strip()
    parts = clean.split(":")
    if parts[0].lower() == "tmdb" and len(parts) >= 2 and parts[1].strip():
        return f"tmdb:{parts[1].strip()}"
    return parts[0] if clean.startswith("tt") else clean


def _parse_season_episode(media_id: str) -> tuple[int, int]:
    """Extract (season, episode) from 'tt...:S:E' or 'tmdb:<id>:S:E'."""
    parts = (media_id or "").strip().split(":")
    if parts and parts[0].lower() == "tmdb":
        season = int(parts[2]) if len(parts) >= 4 and parts[2].isdigit() else 1
        ep = int(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else 1
        return season, ep
    season = int(parts[1]) if len(parts) >= 3 and parts[1].isdigit() else 1
    ep = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
    return season, ep


class StremioResourceBuilder:
    """Builds Stremio catalog, meta, stream, and subtitle responses from JobStore + AutoSub."""

    def __init__(
        self,
        store: JobStore,
        autosub: AutosubClient,
        cinemeta_base: str = "https://v3-cinemeta.strem.io",
        cdn: GameDriveCdnResolver | None = None,
    ) -> None:
        self.store = store
        self.autosub = autosub
        self.cinemeta_base = cinemeta_base.rstrip("/")
        self.cdn = cdn or GameDriveCdnResolver()
        self._meta_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _fetch_cinemeta(self, media_type: str, base_id: str) -> dict[str, Any]:
        if not base_id.startswith("tt"):
            return {}
        key = (media_type, base_id)
        if key in self._meta_cache:
            return self._meta_cache[key]
        url = f"{self.cinemeta_base}/meta/{media_type}/{urllib.parse.quote(base_id, safe='')}.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KhmerAutoDub/1.1"})
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                meta = json.loads(resp.read().decode("utf-8")).get("meta") or {}
        except Exception:
            meta = {}
        if isinstance(meta, dict):
            self._meta_cache[key] = meta
            return meta
        return {}

    def _completed_jobs(self) -> list[dict[str, Any]]:
        return self.store.list_completed_for_media()

    def _resolve_jobs_for_id(self, raw_id: str) -> list[dict[str, Any]]:
        if raw_id.startswith("autodub:"):
            job = self.store.get(raw_id.split(":", 1)[1])
            if job and job["state"] == "COMPLETED" and job["pixeldrain_direct"]:
                return [job]
            return []
        exact = self.store.list_completed_for_media(raw_id)
        if exact:
            return exact
        base_id = _base_media_id(raw_id)
        if base_id != raw_id:
            return self.store.list_completed_for_media(base_id)
        return []

    @staticmethod
    def _dub_summary(job: dict[str, Any]) -> str:
        cast_n = len(job.get("cast_map") or {})
        parts = [f"Khmer Dub ({job['mode']}, {job['output_format'].upper()})"]
        if cast_n:
            parts.append(f"{cast_n} voices")
        return " · ".join(parts)

    def build_catalog(
        self,
        media_type: str,
        catalog_id: str,
        extra_str: str | None = None,
    ) -> dict[str, Any]:
        if media_type not in {"movie", "series"} or catalog_id not in {
            "khmer-autodub",
            "khmer-autodub-series",
        }:
            return {"metas": []}

        extra = parse_stremio_extra(extra_str)
        search_q = extra.get("search", "").strip().lower()
        skip = int(extra["skip"]) if extra.get("skip", "").isdigit() else 0

        metas: list[dict[str, Any]] = []
        seen: set[str] = set()
        for job in self._completed_jobs():
            is_series = _is_series_media_id(job.get("media_id", ""))
            if media_type == "series" and not is_series:
                continue
            if media_type == "movie" and is_series:
                continue

            raw_mid = job["media_id"] or f"autodub:{job['id']}"
            canonical_id = _base_media_id(raw_mid) if is_series else raw_mid
            if canonical_id in seen:
                continue
            if search_q and search_q not in job["title"].lower() and search_q not in canonical_id.lower():
                continue
            seen.add(canonical_id)

            cm = self._fetch_cinemeta(media_type, _base_media_id(canonical_id))
            item: dict[str, Any] = {
                "id": canonical_id,
                "type": media_type,
                "name": f"[KH Dub] {job['title']}",
                "posterShape": "poster",
                "description": f"{self._dub_summary(job)}\n{cm.get('description', '')}".strip(),
            }
            for field in ("poster", "background", "logo", "releaseInfo", "imdbRating", "genres"):
                if cm.get(field):
                    item[field] = cm[field]
            metas.append(item)

        return {"metas": metas[skip : skip + 50]}

    def build_meta(self, media_type: str, raw_id: str) -> dict[str, Any] | None:
        base_id = _base_media_id(raw_id)
        matches = self._resolve_jobs_for_id(raw_id)
        if not matches and media_type == "series" and base_id.lower().startswith(("tt", "tmdb:")):
            matches = [
                j
                for j in self._completed_jobs()
                if j.get("media_id", "").lower().startswith(f"{base_id.lower()}:")
            ]
        if not matches:
            return None

        primary = matches[0]
        cm = self._fetch_cinemeta(media_type, base_id)
        cast_names = ", ".join(list((primary.get("cast_map") or {}).keys())[:12])
        meta: dict[str, Any] = {
            "id": base_id if raw_id.lower().startswith(("tt", "tmdb:")) else raw_id,
            "type": media_type,
            "name": f"[KH Dub] {cm.get('name') or primary['title']}",
            "posterShape": "poster",
            "description": (
                f"{self._dub_summary(primary)}"
                + (f"\nCast: {cast_names}" if cast_names else "")
                + (f"\n\n{cm['description']}" if cm.get("description") else "")
            ),
        }
        for field in ("poster", "background", "logo", "releaseInfo", "imdbRating", "genres", "cast", "director", "runtime"):
            if cm.get(field):
                meta[field] = cm[field]

        if media_type == "series":
            cm_ep_map: dict[tuple[int, int], dict[str, Any]] = {}
            for cv in cm.get("videos") or []:
                if not isinstance(cv, dict):
                    continue
                try:
                    cs = int(cv.get("season"))
                    ce = int(cv.get("episode"))
                except (TypeError, ValueError):
                    continue
                cm_ep_map[(cs, ce)] = cv

            rel_year = str(cm.get("releaseInfo") or "")[:4]
            fallback_released = (
                f"{rel_year}-01-01T00:00:00.000Z" if rel_year.isdigit() else "2024-01-01T00:00:00.000Z"
            )
            videos: list[dict[str, Any]] = []
            seen_ep: set[str] = set()
            for job in matches:
                mid = job.get("media_id") or f"autodub:{job['id']}"
                season, ep = _parse_season_episode(mid)
                if mid in seen_ep:
                    continue
                seen_ep.add(mid)
                cv = cm_ep_map.get((season, ep), {})
                ep_title = cv.get("name") or cv.get("title")
                vid_entry: dict[str, Any] = {
                    "id": mid,
                    "title": f"{ep_title} · S{season:02d}E{ep:02d}" if ep_title else f"{job['title']} · S{season:02d}E{ep:02d}",
                    "season": season,
                    "episode": ep,
                    "released": cv.get("released") or fallback_released,
                }
                if cv.get("thumbnail") or cm.get("background") or cm.get("poster"):
                    vid_entry["thumbnail"] = cv.get("thumbnail") or cm.get("background") or cm.get("poster")
                if cv.get("overview"):
                    vid_entry["overview"] = cv["overview"]
                videos.append(vid_entry)
            if videos:
                videos.sort(key=lambda v: (int(v["season"]), int(v["episode"])))
                meta["videos"] = videos

        return {"meta": meta}

    def build_streams(
        self,
        media_type: str,
        raw_id: str,
        public_origin: str,
    ) -> dict[str, Any]:
        matches = self._resolve_jobs_for_id(raw_id)
        streams: list[dict[str, Any]] = []
        for j in matches:
            cast_n = len(j.get("cast_map") or {})
            fmt = str(j.get("output_format") or "mp4").upper()
            bed_val = float(j.get("bed_volume") or 1.3)
            meta_line = f"{j['title']} · {j['mode']} ({fmt}) · Voices: {cast_n} | SFX bed: {bed_val:.2f}x"

            subs: list[dict[str, str]] | None = None
            if j.get("autosub_key"):
                sub_url = f"{public_origin}/subtitles/track/{urllib.parse.quote(j['autosub_key'], safe='')}.vtt"
                subs = [{"id": f"kh-autosub-{j['id']}", "lang": "khm", "url": sub_url}]

            file_id = extract_pixeldrain_id(j.get("pixeldrain_id") or j.get("pixeldrain_direct") or "")
            if not file_id:
                entry: dict[str, Any] = {
                    "name": f"🇰🇭 Khmer AutoDub\n{fmt}",
                    "title": f"{meta_line}\nDirect Pixeldrain",
                    "url": j["pixeldrain_direct"],
                    "behaviorHints": {"notWebReady": fmt != "MP4"},
                }
                if subs:
                    entry["subtitles"] = subs
                streams.append(entry)
                continue

            fn_enc = urllib.parse.quote(self.cdn.build_filename(j, file_id), safe="._-")
            candidates = [
                (
                    f"🇰🇭 Khmer AutoDub\nGameDrive CDN ({fmt})",
                    f"🚀 GameDrive CDN (Auto-Failover)\n{meta_line}",
                    f"{public_origin}/pixeldrain/gamedrive/{file_id}/{fn_enc}",
                    {"notWebReady": fmt != "MP4"},
                ),
                (
                    f"🇰🇭 Khmer AutoDub\nDirect Proxy ({fmt})",
                    f"📦 Pixeldrain Direct API (Byte-Range)\n{meta_line}",
                    f"{public_origin}/pixeldrain/direct/{file_id}/{fn_enc}",
                    {"notWebReady": fmt != "MP4"},
                ),
                (
                    f"🇰🇭 Khmer AutoDub\nGameDrive Edge ({fmt})",
                    f"⚡ GameDrive Edge Bypass (Direct)\n{meta_line}",
                    self.cdn.edge_url(file_id),
                    {
                        "notWebReady": True,
                        "proxyHeaders": {
                            "request": {
                                "Referer": f"https://pixeldrain.com/u/{file_id}",
                                "User-Agent": BROWSER_USER_AGENT,
                            }
                        },
                    },
                ),
            ]
            for s_name, s_title, s_url, hints in candidates:
                entry = {
                    "name": s_name,
                    "title": s_title,
                    "url": s_url,
                    "behaviorHints": hints,
                }
                if subs:
                    entry["subtitles"] = subs
                streams.append(entry)
        return {"streams": streams}

    def build_subtitles(
        self,
        media_type: str,
        raw_id: str,
        public_origin: str,
    ) -> dict[str, Any]:
        seen_keys: set[str] = set()
        tracks: list[dict[str, str]] = []

        for j in self._resolve_jobs_for_id(raw_id):
            key = j.get("autosub_key", "").strip()
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            tracks.append(
                {
                    "id": f"kh-autodub-{j['id']}",
                    "lang": "khm",
                    "url": f"{public_origin}/subtitles/track/{urllib.parse.quote(key, safe='')}.vtt",
                }
            )

        base_id = _base_media_id(raw_id)
        if base_id:
            try:
                for row in self.autosub.list_cache(base_id):
                    key = str(row.get("cache_key") or "").strip()
                    if not key or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    tracks.append(
                        {
                            "id": f"kh-autosub-{key[:10]}",
                            "lang": "khm",
                            "url": f"{public_origin}/subtitles/track/{urllib.parse.quote(key, safe='')}.vtt",
                        }
                    )
            except Exception:
                pass

        return {"subtitles": tracks}
