"""Stremio addon catalog & stream resolver bridging local and remote Stremio addons."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from env_utils import read_env_value

DEFAULT_CINEMETA_BASE = "https://v3-cinemeta.strem.io"
DEFAULT_TMDB_BASE = "https://api.themoviedb.org/3"
DEFAULT_AUTODUB_ENV = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_AUTOSUB_ENV = Path("/home/ubuntu/apps/video/khmer-autosub-addon/.env")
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


def split_media_base_and_episode(raw_id: str) -> tuple[str, bool]:
    """Return (base_id, has_episode_suffix), keeping 'tmdb:<id>' intact as a base ID."""
    clean = (raw_id or "").strip()
    if not clean:
        return "", False
    parts = clean.split(":")
    if parts[0].lower() == "tmdb":
        base = f"tmdb:{parts[1].strip()}" if len(parts) >= 2 and parts[1].strip() else parts[0]
        return base, len(parts) >= 3
    return parts[0], len(parts) >= 2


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


def _resolve_tmdb_api_key(explicit_key: str | None = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_p in (DEFAULT_AUTODUB_ENV, DEFAULT_AUTOSUB_ENV):
        val = read_env_value("TMDB_API_KEY", env_p).strip()
        if val:
            return val
    return ""


_CHAR_AGE_RE = re.compile(
    r"\b(\d{1,2})(?:\s*[\u2013\u2014-]\s*(\d{1,2}))?\s*(?:yrs?|years?\s*old)\b",
    re.IGNORECASE,
)


def parse_character_age(character: str) -> int | None:
    """Extract age or range midpoint from character labels like 'Boy Tenzing (9 Yrs)'."""
    m = _CHAR_AGE_RE.search(character or "")
    if not m:
        return None
    lo = int(m.group(1))
    hi = int(m.group(2)) if m.group(2) else lo
    mid = (lo + hi) // 2
    return mid if 1 <= mid <= 105 else None


_GENDER_MALE_TOKENS = frozenset({
    "mr", "sir", "father", "dad", "papa", "brother", "uncle", "king", "prince",
    "boy", "son", "husband", "man", "guy", "boyfriend", "waiter", "barman",
    "bartender", "policeman", "grandpa", "grandfather", "lord", "emperor",
})
_GENDER_FEMALE_TOKENS = frozenset({
    "mrs", "ms", "miss", "madam", "mother", "mom", "mama", "sister", "aunt",
    "queen", "princess", "girl", "daughter", "wife", "woman", "lady",
    "girlfriend", "waitress", "actress", "nurse", "nun", "maid", "grandma",
    "grandmother", "empress", "hostess", "policewoman",
})
_COMMON_MALE_NAMES = frozenset({
    "simon", "steve", "steven", "stephen", "richard", "lee", "gavin", "scotty",
    "scott", "john", "robert", "bob", "michael", "mike", "david", "james",
    "william", "bill", "peter", "pete", "paul", "frank", "carl", "gary",
    "ronnie", "martin", "marty", "george", "brad", "kenny", "kyle", "thomas",
    "tom", "arthur", "anthony", "tony", "erik", "eric", "trevor", "saul",
    "jay", "matt", "matthew", "riz", "ganesh", "daniel", "mark", "chris",
    "brian", "kevin", "jason", "jeff", "ryan", "adam", "nick", "ben", "sam",
    "joe", "jack", "charlie", "henry", "harry", "edward", "charles", "alex",
    "andrew", "luke", "alan", "bruce", "ray", "rick", "rockwell", "clarkson",
    "adrian", "irwin", "baxter", "diego", "chico", "vincent", "burgess",
})
_COMMON_FEMALE_NAMES = frozenset({
    "lina", "emma", "anna", "annasophia", "sasha", "talia", "diana", "deborah",
    "ellie", "betty", "carla", "hannah", "martha", "agatha", "adelia", "sinead",
    "mary", "sarah", "sara", "laura", "lisa", "julia", "rachel", "maria",
    "elena", "sofia", "sophia", "kiki", "jessica", "emily", "olivia", "grace",
    "claire", "alice", "rose", "jane", "kate", "katie", "amy", "chloe", "lucy",
    "susan", "linda", "karen", "nancy", "helen", "donna", "carol", "ruth",
    "sharon", "nicole", "megan", "natalie", "victoria", "zoe", "maya", "nina",
})


def infer_person_gender(raw_gender: str, character: str = "", actor: str = "") -> str:
    """Resolve 'male'/'female' from TMDB gender or unambiguous character/actor name cues."""
    clean = str(raw_gender or "").strip().lower()
    if clean in {"male", "female"}:
        return clean

    char_tokens = re.findall(r"[a-z]+", (character or "").lower())
    actor_tokens = re.findall(r"[a-z]+", (actor or "").lower())

    for tok in char_tokens:
        if tok in _GENDER_FEMALE_TOKENS:
            return "female"
        if tok in _GENDER_MALE_TOKENS:
            return "male"

    if char_tokens:
        first_c = char_tokens[0]
        if first_c in _COMMON_MALE_NAMES:
            return "male"
        if first_c in _COMMON_FEMALE_NAMES:
            return "female"

    if actor_tokens:
        first_a = actor_tokens[0]
        if first_a in _COMMON_MALE_NAMES:
            return "male"
        if first_a in _COMMON_FEMALE_NAMES:
            return "female"

    return "unknown"


def suggest_archetype_for_credit(
    gender: str,
    character: str = "",
    order: int = 0,
    age: int | None = None,
) -> str:
    """Pick a distinct default Khmer voice archetype from actor gender, age, and character hints."""
    eff_gender = infer_person_gender(gender, character=character)
    if eff_gender not in {"male", "female"}:
        return ""
    gender = eff_gender
    low = (character or "").lower()
    tokens = set(re.findall(r"[a-z]+", low))
    char_age = parse_character_age(character)
    eff_age = char_age if char_age is not None else age

    if (tokens & {"boy", "kid", "child"}) and (eff_age is None or eff_age <= 15):
        return "female_child" if gender == "female" else "male_boy"
    if (tokens & {"girl", "daughter"}) and gender != "male" and (eff_age is None or eff_age <= 14):
        return "female_child"
    if "son" in tokens and gender != "female" and (eff_age is None or eff_age <= 14):
        return "male_boy"
    if "young" in tokens and eff_age is None:
        return "female_young" if gender == "female" else "male_young"
    if (tokens & {"computer", "ai", "system", "narrator"}) or "a.i." in low:
        return "female_warm" if gender == "female" else "male_deep"
    if tokens & {"elder", "grandpa", "grandfather", "grandma", "grandmother", "old", "professor", "dr", "doctor", "rinpoche"}:
        return "female_mature" if gender == "female" else "male_elder"
    if (tokens & {"commander", "general", "captain", "admiral", "king", "queen", "boss", "director"}) and (
        eff_age is None or 16 <= eff_age <= 64
    ):
        return "female_warrior" if gender == "female" else "male_commander"

    if eff_age is not None and 1 <= eff_age <= 105:
        if gender == "female":
            if eff_age <= 13:
                return "female_child"
            if eff_age <= 26:
                return ("female_young", "female_soft")[order % 2]
            if eff_age <= 63:
                return ("female_warm", "female_warrior", "female_soft")[order % 3]
            return ("female_mature", "female_warm")[order % 2]
        if eff_age <= 14:
            return "male_boy"
        if eff_age <= 25:
            return ("male_young", "male_brisk")[order % 2]
        if eff_age <= 64:
            return ("male_adult", "male_brisk", "male_gruff", "male_deep", "male_commander")[order % 5]
        return ("male_elder", "male_deep", "male_gruff")[order % 3]

    male_cycle = ("male_adult", "male_brisk", "male_gruff", "male_deep", "male_young")
    female_cycle = ("female_warm", "female_warrior", "female_young", "female_soft", "female_mature")
    if gender == "male":
        return male_cycle[order % len(male_cycle)]
    if gender == "female":
        return female_cycle[order % len(female_cycle)]
    return "male_adult" if order == 0 else "female_warm"


def load_configured_addons(env_path: Path = DEFAULT_AUTODUB_ENV) -> tuple[dict[str, str], ...]:
    """Return DEFAULT_ADDONS extended with env-configured tokenized stream addons."""
    addons: list[dict[str, str]] = [dict(a) for a in DEFAULT_ADDONS]
    seen_ids = {a["id"] for a in addons}

    def _add(aid: str, name: str, raw_url: str, kind: str = "stream") -> None:
        clean_id = aid.strip()
        if not clean_id or clean_id in seen_ids or not raw_url.strip():
            return
        try:
            base = normalize_addon_base(raw_url)
        except ValueError:
            return
        addons.append({"id": clean_id, "name": name.strip() or clean_id, "base_url": base, "kind": kind})
        seen_ids.add(clean_id)

    pengu_url = read_env_value("PENGU_ADDON_URL", env_path).strip()
    if pengu_url:
        _add("pengu", "PenguPlay", pengu_url, kind="stream")

    extra_raw = read_env_value("EXTRA_STREAM_ADDONS_JSON", env_path).strip()
    if extra_raw:
        try:
            extra_items = json.loads(extra_raw)
        except ValueError:
            extra_items = []
        if isinstance(extra_items, list):
            for idx, item in enumerate(extra_items):
                if not isinstance(item, dict):
                    continue
                _add(
                    str(item.get("id") or f"custom_{idx + 1}"),
                    str(item.get("name") or f"Addon {idx + 1}"),
                    str(item.get("base_url") or item.get("url") or ""),
                    str(item.get("kind") or "stream"),
                )

    return tuple(addons)


class StremioAddonClient:
    """Resolves movies, series, and video streams from preset or custom Stremio addons."""

    def __init__(
        self,
        addons: tuple[dict[str, str], ...] | None = None,
        cinemeta_base: str = DEFAULT_CINEMETA_BASE,
        tmdb_base: str = DEFAULT_TMDB_BASE,
        tmdb_api_key: str | None = None,
        env_path: Path = DEFAULT_AUTODUB_ENV,
    ) -> None:
        self.env_path = env_path
        self._dynamic_env = addons is None
        self.addons = list(load_configured_addons(env_path) if addons is None else addons)
        self.addons_by_id = {a["id"]: a for a in self.addons}
        self._env_sig = self._read_env_sig() if self._dynamic_env else None
        self.cinemeta_base = cinemeta_base.rstrip("/")
        self.tmdb_base = tmdb_base.rstrip("/")
        self.tmdb_api_key = tmdb_api_key
        self._meta_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._person_cache: dict[int, dict[str, Any]] = {}

    def _read_env_sig(self) -> tuple[int, int] | None:
        try:
            if not self.env_path.exists():
                return None
            st = self.env_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _refresh_addons_if_needed(self) -> None:
        if not self._dynamic_env:
            return
        sig = self._read_env_sig()
        if sig != self._env_sig:
            self.addons = list(load_configured_addons(self.env_path))
            self.addons_by_id = {a["id"]: a for a in self.addons}
            self._env_sig = sig

    def list_presets(self) -> list[dict[str, str]]:
        self._refresh_addons_if_needed()
        return [{"id": a["id"], "name": a["name"], "kind": a["kind"]} for a in self.addons]

    def _catalog_urls_for_source(
        self,
        media_type: str,
        query: str,
        source: str,
        custom_url: str,
    ) -> list[tuple[str, str]]:
        self._refresh_addons_if_needed()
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
        if re.match(r"^(?:tt\d{5,}|tmdb:\d+)$", q, re.IGNORECASE):
            try:
                if q.lower().startswith("tmdb:"):
                    info = self.get_media_metadata(f"tmdb:{q.split(':', 1)[1]}", clean_type)
                    if info.get("title") and info["title"] != info["id"]:
                        return [
                            {
                                "id": info["id"],
                                "type": clean_type,
                                "name": info["title"],
                                "year": info.get("year", ""),
                                "poster": info.get("poster", ""),
                                "source": "TMDB Lookup",
                            }
                        ]
                else:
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
        self._refresh_addons_if_needed()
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
            for attempt in range(2):
                try:
                    data = _fetch_json(url, timeout=15.0)
                    return src_name, list(data.get("streams", []) or []), ""
                except urllib.error.HTTPError as exc:
                    if exc.code in {502, 503, 504} and attempt == 0:
                        time.sleep(0.5)
                        continue
                    return src_name, [], str(exc)
                except Exception as exc:
                    return src_name, [], str(exc)
            return src_name, [], "upstream error"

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
                    bh = s.get("behaviorHints") if isinstance(s.get("behaviorHints"), dict) else {}
                    bh_file = str(bh.get("filename") or "").strip()
                    decoded_url = urllib.parse.unquote(stream_url)
                    combined = f"{s_name}\n{s_title}\n{bh_file}\n{decoded_url}"
                    size_gb = parse_size_gb(f"{s_name}\n{s_title}")
                    if size_gb is None and isinstance(bh.get("videoSize"), (int, float)) and bh["videoSize"] > 0:
                        size_gb = round(float(bh["videoSize"]) / (1024.0 ** 3), 2)
                    resolution_p = parse_resolution_p(f"{s_name}\n{s_title}\n{decoded_url}") or parse_resolution_p(bh_file)
                    low_comb = combined.lower()
                    is_mpd = ".mpd" in stream_url.lower().split("?", 1)[0]
                    is_hls = ".m3u8" in stream_url.lower() or "hls" in f"{s_name}\n{s_title}\n{bh_file}".lower()
                    is_mp4 = (
                        ".mp4" in f"{s_name}\n{s_title}\n{bh_file}".lower()
                        or stream_url.lower().split("?", 1)[0].endswith(".mp4")
                    )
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
                            "is_mpd": is_mpd,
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
                item["is_hls"] or item["is_mpd"],
                item["is_mpd"],
                not item["is_h264"],
                not item["is_mp4"],
            )
        )
        return {"streams": results, "errors": errors}

    def get_media_metadata(
        self,
        media_id: str,
        media_type: str = "movie",
        limit_cast: int = 40,
    ) -> dict[str, Any]:
        """Fetch live title metadata and actor/character cast from Cinemeta + TMDB."""
        self._refresh_addons_if_needed()
        raw_id = media_id.strip()
        if not raw_id:
            raise ValueError("media_id is required")
        base_id, has_ep = split_media_base_and_episode(raw_id)
        clean_type = "series" if (media_type == "series" or has_ep) else "movie"
        cache_key = (clean_type, base_id)
        if cache_key in self._meta_cache:
            return self._meta_cache[cache_key]

        meta: dict[str, Any] = {}
        if base_id.startswith("tt"):
            try:
                cm = _fetch_json(
                    f"{self.cinemeta_base}/meta/{clean_type}/{urllib.parse.quote(base_id, safe='')}.json",
                    timeout=6.0,
                )
                if isinstance(cm.get("meta"), dict):
                    meta = cm["meta"]
            except Exception:
                meta = {}
        else:
            for addon in self.addons:
                if addon.get("kind") == "stream":
                    continue
                try:
                    am = _fetch_json(
                        f"{addon['base_url']}/meta/{clean_type}/{urllib.parse.quote(base_id, safe='')}.json",
                        timeout=4.0,
                    )
                    if isinstance(am.get("meta"), dict) and am["meta"]:
                        meta = am["meta"]
                        break
                except Exception:
                    continue

        cast_entries: list[dict[str, Any]] = []
        tmdb_key = _resolve_tmdb_api_key(self.tmdb_api_key)
        moviedb_id = meta.get("moviedb_id")
        imdb_ref = base_id if base_id.startswith("tt") else str(meta.get("imdb_id") or "").strip()
        tmdb_direct: int | None = None
        if base_id.lower().startswith("tmdb:"):
            try:
                tmdb_direct = int(base_id.split(":", 1)[1])
            except ValueError:
                tmdb_direct = None

        if tmdb_key and (tmdb_direct or moviedb_id or imdb_ref.startswith("tt")):
            try:
                tmdb_kind = "tv" if clean_type == "series" else "movie"
                tmdb_id = tmdb_direct or (moviedb_id if isinstance(moviedb_id, int) else None)
                if tmdb_id is None and imdb_ref.startswith("tt"):
                    find_url = (
                        f"{self.tmdb_base}/find/{urllib.parse.quote(imdb_ref, safe='')}"
                        f"?external_source=imdb_id&api_key={urllib.parse.quote(tmdb_key, safe='')}"
                    )
                    find_data = _fetch_json(find_url, timeout=6.0)
                    bucket = "tv_results" if clean_type == "series" else "movie_results"
                    hits = find_data.get(bucket) or find_data.get("movie_results") or find_data.get("tv_results") or []
                    if hits and isinstance(hits[0], dict):
                        tmdb_id = hits[0].get("id")
                        if not meta.get("name"):
                            meta["name"] = hits[0].get("title") or hits[0].get("name") or base_id
                        if not meta.get("description") and hits[0].get("overview"):
                            meta["description"] = hits[0].get("overview")
                cred: dict[str, Any] = {}
                if tmdb_id:
                    if tmdb_direct or not meta.get("name"):
                        detail_url = (
                            f"{self.tmdb_base}/{tmdb_kind}/{tmdb_id}"
                            f"?api_key={urllib.parse.quote(tmdb_key, safe='')}"
                            f"&append_to_response=credits,external_ids"
                        )
                        detail = _fetch_json(detail_url, timeout=6.0)
                        if isinstance(detail, dict) and detail.get("id"):
                            if not meta.get("name") or meta.get("name") == base_id:
                                meta["name"] = detail.get("title") or detail.get("name") or base_id
                            if not meta.get("releaseInfo") and not meta.get("year"):
                                rel = str(detail.get("release_date") or detail.get("first_air_date") or "")
                                if rel:
                                    meta["year"] = rel[:4]
                            if not meta.get("runtime"):
                                rt = detail.get("runtime")
                                if not rt and isinstance(detail.get("episode_run_time"), list) and detail["episode_run_time"]:
                                    rt = detail["episode_run_time"][0]
                                if rt:
                                    meta["runtime"] = f"{rt} min"
                            if not meta.get("genres") and isinstance(detail.get("genres"), list):
                                meta["genres"] = [g.get("name") for g in detail["genres"] if isinstance(g, dict) and g.get("name")]
                            if not meta.get("poster") and detail.get("poster_path"):
                                meta["poster"] = f"https://image.tmdb.org/t/p/w500{detail['poster_path']}"
                            if not meta.get("description") and detail.get("overview"):
                                meta["description"] = detail.get("overview")
                            ext = detail.get("external_ids")
                            if isinstance(ext, dict) and ext.get("imdb_id") and not meta.get("imdb_id"):
                                meta["imdb_id"] = ext["imdb_id"]
                            if isinstance(detail.get("credits"), dict):
                                cred = detail["credits"]
                    if not cred:
                        cred_url = (
                            f"{self.tmdb_base}/{tmdb_kind}/{tmdb_id}/credits"
                            f"?api_key={urllib.parse.quote(tmdb_key, safe='')}"
                        )
                        cred = _fetch_json(cred_url, timeout=6.0)
                    gmap = {1: "female", 2: "male", 3: "non-binary"}
                    rel_raw = str(meta.get("releaseInfo") or meta.get("year") or "").strip()[:4]
                    release_year = int(rel_raw) if rel_raw.isdigit() else 2026
                    raw_cast = [c for c in (cred.get("cast") or [])[:limit_cast] if isinstance(c, dict)]
                    genres_pre = [str(g) for g in (meta.get("genres") or []) if g]
                    is_animation = "animation" in {g.lower() for g in genres_pre}
                    pids_to_fetch = list(
                        {
                            pid
                            for c in raw_cast[:24]
                            if isinstance((pid := c.get("id")), int)
                            and not isinstance(pid, bool)
                            and pid > 0
                            and pid not in self._person_cache
                        }
                    )
                    if pids_to_fetch and not is_animation:
                        def _fetch_person(pid: int) -> tuple[int, dict[str, Any]]:
                            purl = f"{self.tmdb_base}/person/{pid}?api_key={urllib.parse.quote(tmdb_key, safe='')}"
                            try:
                                pdata = _fetch_json(purl, timeout=4.0)
                                return pid, pdata if isinstance(pdata, dict) else {}
                            except Exception:
                                return pid, {}

                        with ThreadPoolExecutor(max_workers=min(6, len(pids_to_fetch))) as pool:
                            for pid, pinfo in pool.map(_fetch_person, pids_to_fetch):
                                self._person_cache[pid] = pinfo

                    for idx, c in enumerate(raw_cast):
                        actor = str(c.get("name") or "").strip()
                        character = str(c.get("character") or "").strip()
                        gender = gmap.get(c.get("gender"), "unknown")
                        pid = c.get("id")
                        pinfo = (
                            self._person_cache.get(pid, {})
                            if isinstance(pid, int) and not isinstance(pid, bool)
                            else {}
                        )
                        if gender == "unknown" and pinfo.get("gender") in gmap:
                            gender = gmap[pinfo["gender"]]
                        gender = infer_person_gender(gender, character=character, actor=actor)
                        if is_animation:
                            age: int | None = parse_character_age(character)
                        else:
                            bday = str(pinfo.get("birthday") or "")[:4]
                            age = None
                            if bday.isdigit():
                                raw_age = release_year - int(bday)
                                if 1 <= raw_age <= 105:
                                    age = raw_age
                            if age is None:
                                age = parse_character_age(character)
                        prof_path = str(c.get("profile_path") or "").strip()
                        order_val = int(c.get("order", idx))
                        cast_entries.append(
                            {
                                "actor": actor,
                                "character": character,
                                "gender": gender,
                                "age": age,
                                "order": order_val,
                                "suggested_archetype": suggest_archetype_for_credit(
                                    gender, character, order_val, age=age
                                ),
                                "profile_url": f"https://image.tmdb.org/t/p/w185{prof_path}" if prof_path else "",
                            }
                        )
            except Exception:
                cast_entries = []

        genres = [str(g) for g in (meta.get("genres") or []) if g]
        genres_low = {g.lower() for g in genres}
        suggested_bank = "animation" if "animation" in genres_low else "human"

        if not cast_entries:
            for idx, actor_name in enumerate((meta.get("cast") or [])[:limit_cast]):
                name_s = str(actor_name).strip()
                if not name_s:
                    continue
                cast_entries.append(
                    {
                        "actor": name_s,
                        "character": "",
                        "gender": "unknown",
                        "order": idx,
                        "suggested_archetype": suggest_archetype_for_credit("unknown", "", idx),
                        "profile_url": "",
                    }
                )

        result = {
            "id": base_id,
            "imdb_id": str(meta.get("imdb_id") or (base_id if base_id.startswith("tt") else "")),
            "type": clean_type,
            "title": str(meta.get("name") or base_id),
            "year": str(meta.get("releaseInfo") or meta.get("year") or ""),
            "runtime": str(meta.get("runtime") or ""),
            "genres": genres,
            "suggested_voice_profile": suggested_bank,
            "poster": str(meta.get("poster") or ""),
            "description": str(meta.get("description") or ""),
            "director": [str(d) for d in (meta.get("director") or []) if d],
            "cast": cast_entries,
        }
        self._meta_cache[cache_key] = result
        return result
