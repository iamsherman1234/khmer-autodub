"""HTTP dashboard, job API, and Stremio addon server for Khmer AutoDub."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autosub_client import AutosubClient
from colab_pool import ColabPool, ColabProfile, find_duplicate_emails
from dashboard_ui import DASHBOARD_HTML
from dub_queue_worker import DubQueueWorker
from env_utils import read_env_value
from gamedrive_cdn import GameDriveCdnResolver
from job_store import JobStore
from llm_cast_tagger import VALID_ARCHETYPES
from media_utils import get_or_create_mux_stage_secret, verify_mux_stage_token
from stremio_addon_client import StremioAddonClient
from stremio_resources import STREMIO_MANIFEST, StremioResourceBuilder
from vps_run_colab import DEFAULT_CACHE_DIR, DEFAULT_COLAB_BIN, load_or_build_cast_plan

DEFAULT_ENV_PATH = ROOT_DIR / ".env"


def _is_authorized(auth_header: str | None, expected_token: str) -> bool:
    if not expected_token:
        return True
    if not auth_header:
        return False
    supplied = ""
    if auth_header.startswith("Bearer "):
        supplied = auth_header[7:].strip()
    elif auth_header.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
            if ":" in decoded:
                _, supplied = decoded.split(":", 1)
        except Exception:
            return False
    return bool(supplied) and hmac.compare_digest(supplied, expected_token)


def make_handler(
    store: JobStore,
    autosub: AutosubClient,
    worker: DubQueueWorker | None,
    admin_token: str = "",
    addons: StremioAddonClient | None = None,
    cdn: GameDriveCdnResolver | None = None,
    voice_bank_dir: Path | None = None,
    colab_pool: ColabPool | None = None,
    colab_bin: str = DEFAULT_COLAB_BIN,
    cache_dir: Path | None = None,
):
    """Create HTTP request handler bound to store, autosub client, addon bridge, and worker."""
    addon_client = addons or StremioAddonClient()
    cdn_resolver = cdn or GameDriveCdnResolver()
    stremio = StremioResourceBuilder(store=store, autosub=autosub, cdn=cdn_resolver)
    bank_dir = voice_bank_dir or (ROOT_DIR / "colab" / "voice_bank")
    stage_cache_dir = cache_dir or DEFAULT_CACHE_DIR
    pool = colab_pool or ColabPool()
    preview_lock = threading.Lock()
    preview_tasks: dict[str, dict[str, Any]] = {}
    oauth_lock = threading.Lock()
    pending_oauth: dict[str, tuple[subprocess.Popen[str], str, float]] = {}

    def _serialize_profile(
        p: ColabProfile,
        dup_map: dict[str, str] | None = None,
        active_sessions: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        return {
            "name": p.name,
            "authenticated": p.is_authenticated(),
            "email": p.email,
            "tier": p.tier,
            "has_proxy": bool(p.proxy_url),
            "proxy_url": p.proxy_url,
            "duplicate_of": (dup_map or {}).get(p.name, ""),
            "active_sessions": list(active_sessions or []),
        }

    def _serialize_pool(self_live: bool = False) -> list[dict[str, Any]]:
        raw_profiles = pool.list_profiles()
        dup_map = find_duplicate_emails(raw_profiles)
        live_map: dict[str, list[dict[str, str]]] = {}
        if self_live:
            targets = [
                p
                for p in raw_profiles
                if p.tier == "paid" and p.is_authenticated() and p.name not in dup_map
            ]
            if len(targets) == 1:
                try:
                    live_map[targets[0].name] = pool.list_active_sessions(targets[0].name, colab_bin)
                except Exception:
                    live_map[targets[0].name] = []
            elif len(targets) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(targets))) as ex:
                    fut_map = {
                        ex.submit(pool.list_active_sessions, p.name, colab_bin): p.name
                        for p in targets
                    }
                    for fut, pname in fut_map.items():
                        try:
                            live_map[pname] = fut.result(timeout=12.0)
                        except Exception:
                            live_map[pname] = []
        return [_serialize_profile(p, dup_map, live_map.get(p.name)) for p in raw_profiles]

    def _cleanup_pending_oauth(kill_name: str | None = None) -> None:
        now = time.time()
        to_kill = [
            k
            for k, (_p, _t, ts) in pending_oauth.items()
            if (kill_name is not None and k == kill_name) or (now - ts > 600.0)
        ]
        for k in to_kill:
            item = pending_oauth.pop(k, None)
            if item:
                try:
                    item[0].kill()
                except OSError:
                    pass

    def _load_candidate_aliases() -> dict[str, str]:
        aliases_path = bank_dir / "candidates" / "aliases.json"
        if not aliases_path.is_file():
            return {}
        try:
            raw = json.loads(aliases_path.read_text(encoding="utf-8"))
        except ValueError:
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): str(v)
            for k, v in raw.items()
            if isinstance(k, str) and isinstance(v, str)
        }

    def _resolve_candidate_name(raw_name: str) -> str:
        safe_name = Path(raw_name).name
        if (
            not raw_name
            or safe_name != raw_name
            or "/" in raw_name
            or "\\" in raw_name
            or not safe_name.endswith(".wav")
        ):
            return ""
        cand_dir = bank_dir / "candidates"
        if (cand_dir / safe_name).is_file():
            return safe_name
        mapped = Path(_load_candidate_aliases().get(safe_name, "")).name
        if mapped and (cand_dir / mapped).is_file():
            return mapped
        return ""

    def _normalize_cast_choice(raw_val: str) -> str:
        val = str(raw_val or "").strip()
        if val in VALID_ARCHETYPES or val in {"auto_match", "clone_original"}:
            return val
        if not val.startswith("cand:"):
            return ""
        resolved = _resolve_candidate_name(val[5:])
        return f"cand:{resolved}" if resolved else ""

    def _is_valid_cast_choice(raw_val: str) -> bool:
        return bool(_normalize_cast_choice(raw_val))

    def _load_active_selections() -> dict[str, str]:
        sel_path = bank_dir / "active_selections.json"
        if not sel_path.is_file():
            return {}
        try:
            raw = json.loads(sel_path.read_text(encoding="utf-8"))
        except ValueError:
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): (_resolve_candidate_name(str(v)) or str(v))
            for k, v in raw.items()
            if str(k) in VALID_ARCHETYPES and str(v).endswith(".wav")
        }

    def _save_active_selections(selections: dict[str, str]) -> None:
        bank_dir.mkdir(parents=True, exist_ok=True)
        (bank_dir / "active_selections.json").write_text(
            json.dumps(selections, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    _ARCH_CHECK_BANDS: dict[str, tuple[float, float]] = {
        "male_commander": (75, 160), "male_gruff": (70, 155), "male_deep": (65, 130),
        "male_adult": (78, 158), "male_brisk": (105, 185), "male_young": (115, 200),
        "male_elder": (65, 148), "male_boy": (165, 310),
        "female_warrior": (165, 315), "female_warm": (175, 305), "female_soft": (185, 325),
        "female_young": (210, 385), "female_mature": (155, 285), "female_child": (215, 420),
    }

    def _default_age_group_for_archetype(arch: str) -> str:
        if arch in {"male_boy", "female_child"}:
            return "child"
        if arch in {"male_young", "female_young"}:
            return "young"
        if arch in {"male_elder", "female_mature"}:
            return "elder"
        return "adult"

    def _wav_duration_s(p: Path) -> float | None:
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                return round(wf.getnframes() / float(sr), 1) if sr > 0 else None
        except Exception:
            return None

    def _plain_voice_check_hint(arch: str, f0: Any, dur_s: float | None, age_group: str) -> tuple[bool, str]:
        hints: list[str] = []
        f0_v = float(f0) if isinstance(f0, (int, float)) else 0.0
        if arch.startswith("male_") and arch != "male_boy" and f0_v >= 195:
            hints.append("Check: may sound like a woman or child")
        elif arch.startswith("female_") and 0 < f0_v <= 160:
            hints.append("Check: may sound like a man")
        elif arch in _ARCH_CHECK_BANDS and f0_v > 0:
            lo, hi = _ARCH_CHECK_BANDS[arch]
            if f0_v < lo:
                hints.append("Check: sounds deeper than this group")
            elif f0_v > hi:
                hints.append("Check: sounds higher than this group")
        if dur_s is not None and dur_s < 2.2:
            hints.append("Short clip — check if clean")
        if arch in ("male_boy", "female_child") and age_group and age_group != "child":
            hints.append("Check: labeled kid, may sound older")
        return (bool(hints), " · ".join(hints))

    def _purge_vb_cache() -> None:
        if DEFAULT_CACHE_DIR.is_dir():
            for p in DEFAULT_CACHE_DIR.glob("voice_bank_bundle*.tar"):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _build_voice_bank_payload() -> dict[str, Any]:
        f0_lookup: dict[str, Any] = {}
        pd_lookup: dict[str, str] = {}
        meta_lookup: dict[str, dict[str, Any]] = {}
        for mpath in (bank_dir / "manifest.json", bank_dir / "candidates" / "manifest.json"):
            if mpath.is_file():
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    for item in data.get("voices") or []:
                        fn = str(item.get("local_file") or item.get("file") or "")
                        if not fn:
                            continue
                        meta_lookup[fn] = item
                        if item.get("f0_hz") is not None:
                            f0_lookup[fn] = item["f0_hz"]
                        if item.get("pixeldrain_url"):
                            pd_lookup[fn] = str(item["pixeldrain_url"])
                except ValueError:
                    pass

        active_selections = _load_active_selections()
        assigned_lookup: dict[str, list[str]] = {}
        for arch_k, cand_name in active_selections.items():
            assigned_lookup.setdefault(cand_name, []).append(arch_k)

        cand_root = bank_dir / "candidates"
        emo_root = cand_root / "emotions"
        emo_by_stem: dict[str, list[dict[str, str]]] = {}
        if emo_root.is_dir():
            for ep in sorted(emo_root.glob("*.wav")):
                stem_part, sep, emo_name = ep.stem.rpartition("__")
                if sep and stem_part:
                    try:
                        ev = ep.stat().st_mtime_ns // 1_000_000
                    except OSError:
                        ev = 0
                    emo_by_stem.setdefault(stem_part, []).append(
                        {
                            "name": emo_name,
                            "file": ep.name,
                            "url": f"/api/voice-bank/emotion/{urllib.parse.quote(ep.name, safe='')}?v={ev}",
                        }
                    )

        all_candidates: list[dict[str, Any]] = []
        by_arch: dict[str, list[dict[str, Any]]] = {}
        verified_count = 0
        needs_check_count = 0
        if cand_root.is_dir():
            for cp in sorted(cand_root.glob("*.wav")):
                guessed_arch, sep, raw_label = cp.name[:-4].partition("__")
                guessed_arch = guessed_arch if sep else ""
                label = raw_label if sep else cp.stem
                meta = meta_lookup.get(cp.name) or {}
                arch = str(meta.get("archetype") or guessed_arch or "")
                f0_val = f0_lookup.get(cp.name)
                dur_s = _wav_duration_s(cp)
                age_group = str(meta.get("age_group") or "adult")
                style_region = str(meta.get("style_region") or "").strip().lower()
                if style_region == "human":
                    style_region = ""
                verified = bool(meta.get("verified"))
                needs_check, hint = _plain_voice_check_hint(arch, f0_val, dur_s, age_group)
                if verified:
                    verified_count += 1
                elif needs_check:
                    needs_check_count += 1
                try:
                    cv = cp.stat().st_mtime_ns // 1_000_000
                except OSError:
                    cv = 0
                item = {
                    "name": cp.name,
                    "label": label,
                    "guessed_archetype": arch or guessed_arch,
                    "f0_hz": f0_val,
                    "dur_s": dur_s,
                    "age_group": age_group,
                    "style_region": style_region,
                    "source_movie": str(meta.get("source_movie") or ""),
                    "emotions": emo_by_stem.get(cp.stem, []),
                    "verified": verified,
                    "needs_check": needs_check,
                    "hint": hint,
                    "pixeldrain_url": pd_lookup.get(cp.name, ""),
                    "url": f"/api/voice-bank/file/{urllib.parse.quote(cp.name, safe='')}?v={cv}",
                    "assigned_to": sorted(assigned_lookup.get(cp.name, [])),
                }
                all_candidates.append(item)
                if item["guessed_archetype"] in VALID_ARCHETYPES:
                    by_arch.setdefault(item["guessed_archetype"], []).append(item)

        entries: list[dict[str, Any]] = []
        for arch in VALID_ARCHETYPES:
            active_name = f"cast_{arch}__normal.wav"
            active_path = bank_dir / active_name
            cands = by_arch.get(arch, [])
            if active_path.is_file() or cands:
                selected_cand = active_selections.get(arch, "")
                try:
                    av = active_path.stat().st_mtime_ns // 1_000_000 if active_path.is_file() else 0
                except OSError:
                    av = 0
                entries.append(
                    {
                        "archetype": arch,
                        "active_file": active_name if active_path.is_file() else "",
                        "active_candidate": selected_cand,
                        "active_url": (
                            f"/api/voice-bank/file/{urllib.parse.quote(active_name, safe='')}?v={av}"
                            if active_path.is_file()
                            else ""
                        ),
                        "f0_hz": f0_lookup.get(selected_cand) if selected_cand in f0_lookup else f0_lookup.get(active_name),
                        "candidates": cands,
                    }
                )
        return {
            "voices": entries,
            "archetypes": list(VALID_ARCHETYPES),
            "all_candidates": all_candidates,
            "active_selections": active_selections,
            "review_stats": {
                "total": len(all_candidates),
                "verified": verified_count,
                "needs_check": needs_check_count,
            },
        }

    def _serve_voice_file(handler: BaseHTTPRequestHandler, raw_name: str, head_only: bool) -> None:
        safe_name = Path(urllib.parse.unquote(raw_name)).name
        if not safe_name or "/" in safe_name or "\\" in safe_name or not safe_name.endswith(".wav"):
            return handler._send_json(404, {"error": "not_found"})  # type: ignore[attr-defined]
        target = bank_dir / safe_name
        if not target.is_file():
            target = bank_dir / "candidates" / safe_name
        if not target.is_file():
            aliased = _resolve_candidate_name(safe_name)
            if aliased:
                target = bank_dir / "candidates" / aliased
        if not target.is_file():
            return handler._send_json(404, {"error": "not_found"})  # type: ignore[attr-defined]
        return _stream_wav_file(handler, target, head_only)

    def _serve_emotion_file(handler: BaseHTTPRequestHandler, raw_name: str, head_only: bool) -> None:
        safe_name = Path(urllib.parse.unquote(raw_name)).name
        if not safe_name or "/" in safe_name or "\\" in safe_name or not safe_name.endswith(".wav"):
            return handler._send_json(404, {"error": "not_found"})  # type: ignore[attr-defined]
        target = bank_dir / "candidates" / "emotions" / safe_name
        if not target.is_file():
            return handler._send_json(404, {"error": "not_found"})  # type: ignore[attr-defined]
        return _stream_wav_file(handler, target, head_only)

    def _stream_wav_file(handler: BaseHTTPRequestHandler, target: Path, head_only: bool) -> None:

        data = target.read_bytes()
        total = len(data)
        range_hdr = handler.headers.get("Range") or ""
        start, end, status = 0, total - 1, 200
        m_rng = re.match(r"^\s*bytes=(\d*)-(\d*)\s*$", range_hdr, re.IGNORECASE)
        if m_rng and total > 0:
            s_str, e_str = m_rng.group(1), m_rng.group(2)
            if s_str:
                start = min(int(s_str), total - 1)
                end = min(int(e_str), total - 1) if e_str else total - 1
            elif e_str:
                tail_n = min(int(e_str), total)
                start = total - tail_n
            if start <= end:
                status = 206
            else:
                start, end = 0, total - 1

        chunk = data[start : end + 1] if total else b""
        handler.send_response(status)
        handler.send_header("Content-Type", "audio/wav")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Cache-Control", "no-store")
        if status == 206:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        handler.send_header("Content-Length", str(len(chunk)))
        handler.end_headers()
        if not head_only and chunk:
            handler.wfile.write(chunk)

    def _serve_mux_stage_file(
        handler: BaseHTTPRequestHandler,
        raw_name: str,
        qs: dict[str, list[str]],
        head_only: bool,
    ) -> None:
        safe_name = urllib.parse.unquote(raw_name)
        exp_str = (qs.get("exp") or [""])[0].strip()
        sig = (qs.get("sig") or [""])[0].strip()
        stage_secret = get_or_create_mux_stage_secret(stage_cache_dir, admin_token)
        if not verify_mux_stage_token(safe_name, exp_str, sig, stage_secret):
            return handler._send_json(403, {"error": "forbidden"})  # type: ignore[attr-defined]

        target = stage_cache_dir / safe_name
        if not target.is_file():
            return handler._send_json(404, {"error": "not_found"})  # type: ignore[attr-defined]
        return _stream_stage_file(handler, target, head_only)

    def _stream_stage_file(handler: BaseHTTPRequestHandler, target: Path, head_only: bool) -> None:

        total = target.stat().st_size
        range_hdr = handler.headers.get("Range") or ""
        start, end, status = 0, max(0, total - 1), 200
        m_rng = re.match(r"^\s*bytes=(\d*)-(\d*)\s*$", range_hdr, re.IGNORECASE)
        if m_rng and total > 0:
            s_str, e_str = m_rng.group(1), m_rng.group(2)
            if s_str:
                req_start = int(s_str)
                if req_start >= total:
                    handler.send_response(416)
                    handler.send_header("Content-Range", f"bytes */{total}")
                    handler.send_header("Content-Length", "0")
                    handler.end_headers()
                    return
                start = req_start
                end = min(int(e_str), total - 1) if e_str else total - 1
            elif e_str:
                tail_n = min(int(e_str), total)
                if tail_n <= 0:
                    handler.send_response(416)
                    handler.send_header("Content-Range", f"bytes */{total}")
                    handler.send_header("Content-Length", "0")
                    handler.end_headers()
                    return
                start = total - tail_n
                end = total - 1
            if start > end:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{total}")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return
            status = 206

        length = (end - start + 1) if total > 0 else 0
        handler.send_response(status)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Cache-Control", "no-store, no-transform")
        if status == 206:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        handler.send_header("Content-Length", str(length))
        handler.end_headers()
        if head_only or length <= 0:
            return

        remaining = length
        try:
            with target.open("rb") as f:
                f.seek(start)
                while remaining > 0:
                    buf = f.read(min(64 * 1024, remaining))
                    if not buf:
                        break
                    handler.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _require_admin(self) -> bool:
            if _is_authorized(self.headers.get("Authorization"), admin_token):
                return True
            body = json.dumps({"error": "unauthorized"}).encode("utf-8")
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Khmer AutoDub", charset="UTF-8"')
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False

        def _send_json(self, code: int, payload: Any, cors: bool = False) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_text(self, code: int, text: str, content_type: str, cors: bool = False) -> None:
            body = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _public_origin(self) -> str:
            proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
            host = (self.headers.get("Host") or "127.0.0.1:7225").strip()
            return f"{proto}://{host}"

        def _send_html(self, code: int, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _delete_single_job(self, job_id: str) -> tuple[int, dict[str, Any]]:
            existing = store.get(job_id)
            if existing is None:
                return 404, {"error": "not_found"}
            if existing["state"] not in {"COMPLETED", "FAILED", "CANCELLED"}:
                store.cancel(job_id)
                if worker:
                    worker.cancel_if_active(job_id)
            deleted = store.delete_job(job_id)
            return 200, {"ok": True, "deleted": deleted}

        def _clear_jobs(
            self, scope: str, *, clear_series_cast: bool = False
        ) -> tuple[int, dict[str, Any]]:
            clean_scope = (scope or "history").strip().lower()
            if clean_scope == "all":
                for j in store.list_jobs(limit=500):
                    if j["state"] not in {"COMPLETED", "FAILED", "CANCELLED"}:
                        store.cancel(j["id"])
                if worker:
                    worker.cancel_all_active()
            try:
                res = store.clear_jobs(scope=scope, clear_series_cast=clear_series_cast)
            except ValueError as exc:
                return 400, {"error": str(exc)}
            return 200, {"ok": True, **res}

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/health":
                return self._send_json(200, {"status": "ok"})
            if path == "/manifest.json":
                return self._send_json(200, STREMIO_MANIFEST, cors=True)

            m_cat = re.match(r"^/catalog/(movie|series)/([^/]+?)(?:/([^/]+))?\.json$", path)
            if m_cat:
                extra = urllib.parse.unquote(m_cat.group(3) or "")
                return self._send_json(
                    200,
                    stremio.build_catalog(
                        media_type=m_cat.group(1),
                        catalog_id=urllib.parse.unquote(m_cat.group(2)),
                        extra_str=extra,
                    ),
                    cors=True,
                )

            m_meta = re.match(r"^/meta/(movie|series)/([^/]+)\.json$", path)
            if m_meta:
                meta = stremio.build_meta(
                    media_type=m_meta.group(1),
                    raw_id=urllib.parse.unquote(m_meta.group(2)),
                )
                return self._send_json(
                    200 if meta else 404,
                    meta or {"error": "not_found"},
                    cors=True,
                )

            m_stream = re.match(r"^/stream/(movie|series)/([^/]+?)(?:/([^/]+))?\.json$", path)
            if m_stream:
                return self._send_json(
                    200,
                    stremio.build_streams(
                        media_type=m_stream.group(1),
                        raw_id=urllib.parse.unquote(m_stream.group(2)),
                        public_origin=self._public_origin(),
                    ),
                    cors=True,
                )

            m_track = re.match(r"^/subtitles/track/([^/]+)\.(srt|vtt)$", path)
            if m_track:
                cache_key = urllib.parse.unquote(m_track.group(1))
                ext = m_track.group(2)
                try:
                    content = autosub.export_subtitle(cache_key, ext=ext)
                except Exception as exc:
                    return self._send_json(404, {"error": str(exc)}, cors=True)
                ctype = "text/vtt; charset=utf-8" if ext == "vtt" else "text/plain; charset=utf-8"
                return self._send_text(200, content, ctype, cors=True)

            m_subs = re.match(r"^/subtitles/(movie|series)/([^/]+?)(?:/([^/]+))?\.json$", path)
            if m_subs:
                return self._send_json(
                    200,
                    stremio.build_subtitles(
                        media_type=m_subs.group(1),
                        raw_id=urllib.parse.unquote(m_subs.group(2)),
                        public_origin=self._public_origin(),
                    ),
                    cors=True,
                )

            m_pd = re.match(r"^/pixeldrain/(gamedrive|direct)/([^/]+)(?:/[^/]*)?$", path)
            if m_pd:
                return cdn_resolver.proxy_stream(
                    urllib.parse.unquote(m_pd.group(2)),
                    self,
                    mode=m_pd.group(1),
                    head_only=(self.command == "HEAD"),
                )

            m_stage = re.match(r"^/api/mux-stage/([^/]+)$", path)
            if m_stage:
                return _serve_mux_stage_file(
                    self,
                    m_stage.group(1),
                    qs,
                    head_only=(self.command == "HEAD"),
                )

            if path == "/":
                if not self._require_admin():
                    return
                return self._send_html(200, DASHBOARD_HTML)

            if path == "/api/autosub":
                if not self._require_admin():
                    return
                q = qs.get("q", [""])[0]
                try:
                    rows = autosub.list_cache(q)
                except Exception as exc:
                    return self._send_json(502, {"error": str(exc)})
                return self._send_json(200, rows)

            if path == "/api/addons":
                if not self._require_admin():
                    return
                return self._send_json(200, addon_client.list_presets())

            if path == "/api/voice-bank":
                if not self._require_admin():
                    return
                return self._send_json(200, _build_voice_bank_payload())

            m_vfile = re.match(r"^/api/voice-bank/file/([^/]+)$", path)
            if m_vfile:
                if not self._require_admin():
                    return
                return _serve_voice_file(
                    self,
                    m_vfile.group(1),
                    head_only=(self.command == "HEAD"),
                )

            m_efile = re.match(r"^/api/voice-bank/emotion/([^/]+)$", path)
            if m_efile:
                if not self._require_admin():
                    return
                return _serve_emotion_file(
                    self,
                    m_efile.group(1),
                    head_only=(self.command == "HEAD"),
                )

            if path == "/api/colab-pool":
                if not self._require_admin():
                    return
                live = qs.get("live", ["0"])[0].strip().lower() in {"1", "true"}
                return self._send_json(200, _serialize_pool(live))

            if path == "/api/colab-pool/settings":
                if not self._require_admin():
                    return
                return self._send_json(200, pool.get_settings())

            if path == "/api/addon/catalog":
                if not self._require_admin():
                    return
                q = qs.get("q", [""])[0]
                mtype = qs.get("type", ["movie"])[0]
                source = qs.get("source", ["all"])[0]
                custom_url = qs.get("custom_url", [""])[0]
                try:
                    metas = addon_client.search_catalog(
                        query=q,
                        media_type=mtype,
                        source=source,
                        custom_url=custom_url,
                    )
                    return self._send_json(200, {"metas": metas})
                except ValueError as exc:
                    return self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(502, {"error": str(exc)})

            if path == "/api/addon/meta":
                if not self._require_admin():
                    return
                mid = qs.get("id", [""])[0]
                mtype = qs.get("type", ["movie"])[0]
                try:
                    payload = addon_client.get_media_metadata(media_id=mid, media_type=mtype)
                    payload["archetypes"] = list(VALID_ARCHETYPES)
                    payload["candidates"] = _build_voice_bank_payload()["all_candidates"]
                    raw_saved = store.get_series_cast(mid)
                    payload["saved_cast"] = {
                        k: (_normalize_cast_choice(v) or v) for k, v in raw_saved.items()
                    }
                    return self._send_json(200, payload)
                except ValueError as exc:
                    return self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(502, {"error": str(exc)})

            if path == "/api/addon/streams":
                if not self._require_admin():
                    return
                mid = qs.get("id", [""])[0]
                mtype = qs.get("type", ["movie"])[0]
                source = qs.get("source", ["all"])[0]
                custom_url = qs.get("custom_url", [""])[0]
                try:
                    payload = addon_client.list_streams(
                        media_id=mid,
                        media_type=mtype,
                        source=source,
                        custom_url=custom_url,
                    )
                    return self._send_json(200, payload)
                except ValueError as exc:
                    return self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(502, {"error": str(exc)})

            if path == "/api/jobs":
                if not self._require_admin():
                    return
                return self._send_json(200, store.list_jobs())

            return self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if not self._require_admin():
                return

            if path == "/api/colab-pool/tier":
                try:
                    body = self._read_json()
                    name = str(body.get("name", "")).strip()
                    tier = str(body.get("tier", "")).strip()
                    updated = pool.set_account_tier(name, tier)
                    rows = _serialize_pool()
                    match = next((r for r in rows if r["name"] == updated.name), None)
                    return self._send_json(200, match or _serialize_profile(updated))
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/colab-pool/proxy":
                try:
                    body = self._read_json()
                    name = str(body.get("name", "")).strip()
                    proxy_url = str(body.get("proxy_url", "")).strip()
                    updated = pool.set_account_proxy(name, proxy_url)
                    rows = _serialize_pool()
                    match = next((r for r in rows if r["name"] == updated.name), None)
                    return self._send_json(200, match or _serialize_profile(updated))
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/colab-pool/settings":
                try:
                    body = self._read_json()
                    auto_disc = (
                        bool(body["auto_disconnect_paid_gpu"])
                        if "auto_disconnect_paid_gpu" in body and body["auto_disconnect_paid_gpu"] is not None
                        else None
                    )
                    fb_t4 = (
                        bool(body["fallback_to_free_t4"])
                        if "fallback_to_free_t4" in body and body["fallback_to_free_t4"] is not None
                        else None
                    )
                    updated = pool.update_settings(
                        auto_disconnect_paid_gpu=auto_disc,
                        fallback_to_free_t4=fb_t4,
                    )
                    return self._send_json(200, updated)
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/colab-pool/disconnect":
                try:
                    body = self._read_json()
                    name = str(body.get("name", "")).strip()
                    endpoint = str(body.get("endpoint", "")).strip()
                    if not name or name == "all":
                        disc = pool.disconnect_all_paid_sessions(colab_bin)
                        return self._send_json(200, {"disconnected": disc})
                    eps = pool.disconnect_account_sessions(name, colab_bin, endpoint=endpoint)
                    return self._send_json(200, {"name": name, "disconnected": eps})
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/colab-pool/remove":
                try:
                    body = self._read_json()
                    name = str(body.get("name", "")).strip()
                    with oauth_lock:
                        _cleanup_pending_oauth(kill_name=name)
                    removed = pool.remove_account(name)
                    return self._send_json(200, {"removed": removed})
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/colab-pool/auth/start":
                try:
                    body = self._read_json()
                    name = str(body.get("name", "")).strip() or "pro_chumlayan"
                    tier = str(body.get("tier", "paid")).strip() or "paid"
                    proxy_url = str(body.get("proxy_url", "")).strip()
                    with oauth_lock:
                        _cleanup_pending_oauth(kill_name=name)
                    proc, auth_url = pool.start_remote_oauth(
                        name=name,
                        colab_bin=colab_bin,
                        tier=tier,
                        proxy_url=proxy_url,
                    )
                    with oauth_lock:
                        pending_oauth[name] = (proc, tier, time.time())
                    return self._send_json(200, {"name": name, "tier": tier, "auth_url": auth_url})
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(502, {"error": str(exc)})

            if path == "/api/colab-pool/auth/finish":
                try:
                    body = self._read_json()
                    name = str(body.get("name", "")).strip()
                    code = str(body.get("code", "")).strip()
                    if not name:
                        raise ValueError("Account profile name is required")
                    if not code:
                        raise ValueError("Authorization code is required")
                    with oauth_lock:
                        _cleanup_pending_oauth()
                        entry = pending_oauth.pop(name, None)
                    if entry is None:
                        raise ValueError(
                            f"No active login session for '{name}' — click Get Google Login Link first."
                        )
                    proc, saved_tier, _ts = entry
                    updated = pool.finish_remote_oauth(name=name, proc=proc, code=code, tier=saved_tier)
                    rows = _serialize_pool()
                    match = next((r for r in rows if r["name"] == updated.name), None)
                    return self._send_json(200, match or _serialize_profile(updated))
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/series-cast":
                try:
                    body = self._read_json()
                    mid = str(body.get("media_id", "")).strip()
                    if not mid:
                        raise ValueError("media_id is required")
                    if body.get("reset"):
                        store.clear_series_cast(mid)
                        return self._send_json(200, {"series_id": store.base_series_id(mid), "saved_cast": {}})
                    raw_cast = body.get("cast_map")
                    if not isinstance(raw_cast, dict):
                        raise ValueError("cast_map must be an object")
                    clean_cast = {
                        str(k).strip(): norm
                        for k, v in raw_cast.items()
                        if str(k).strip() and (norm := _normalize_cast_choice(str(v)))
                    }
                    saved = store.save_series_cast(mid, clean_cast, merge=bool(body.get("merge", True)))
                    return self._send_json(200, {"series_id": store.base_series_id(mid), "saved_cast": saved})
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/voice-bank/review":
                try:
                    body = self._read_json()
                    action = str(body.get("action", "verify")).strip().lower()
                    raw_cand = str(body.get("candidate", "")).strip()
                    cand = Path(raw_cand).name
                    if not raw_cand or cand != raw_cand or "/" in raw_cand or "\\" in raw_cand or not cand.endswith(".wav"):
                        raise ValueError(f"Invalid candidate filename: {raw_cand}")
                    cdir = bank_dir / "candidates"
                    edir = cdir / "emotions"
                    src = cdir / cand
                    if not src.is_file():
                        return self._send_json(404, {"error": "candidate_not_found"})

                    manifest_p = cdir / "manifest.json"
                    emb_p = cdir / "embeddings.json"
                    alias_p = cdir / "aliases.json"
                    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {"voices": []}
                    emb_doc = json.loads(emb_p.read_text(encoding="utf-8")) if emb_p.is_file() else {"model": "microsoft/wavlm-base-plus-sv", "dim": 512, "dtype": "float16_le_b64", "embeddings": {}}
                    aliases = json.loads(alias_p.read_text(encoding="utf-8")) if alias_p.is_file() else {}
                    voices_list = list(manifest.get("voices") or [])
                    entry = next((v for v in voices_list if v.get("local_file") == cand), None)

                    if action == "delete_emotion":
                        emo_raw = str(body.get("emotion_file", "")).strip()
                        emo_name = Path(emo_raw).name
                        if not emo_raw or emo_name != emo_raw or not emo_name.startswith(src.stem + "__") or not emo_name.endswith(".wav"):
                            raise ValueError(f"Invalid emotion file: {emo_raw}")
                        ep = edir / emo_name
                        if ep.is_file():
                            trash_dir = bank_dir / "_deleted" / "emotions"
                            trash_dir.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(ep), str(trash_dir / emo_name))
                        if entry is not None:
                            emo_label = ep.stem.rpartition("__")[2]
                            entry["emotions"] = [e for e in (entry.get("emotions") or []) if e != emo_label]
                            manifest["voices"] = voices_list
                            manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        _purge_vb_cache()
                        return self._send_json(200, {"ok": True, "action": action, "candidate": cand, "removed_emotion": emo_name})

                    if action == "delete":
                        trash_dir = bank_dir / "_deleted" / "rejected"
                        trash_dir.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(trash_dir / cand))
                        moved_emos = []
                        if edir.is_dir():
                            emo_trash = bank_dir / "_deleted" / "emotions"
                            emo_trash.mkdir(parents=True, exist_ok=True)
                            for ep in sorted(edir.glob(f"{src.stem}__*.wav")):
                                shutil.move(str(ep), str(emo_trash / ep.name))
                                moved_emos.append(ep.name)
                        manifest["voices"] = [v for v in voices_list if v.get("local_file") != cand]
                        manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        if isinstance(emb_doc.get("embeddings"), dict):
                            emb_doc["embeddings"].pop(cand, None)
                        if isinstance(emb_doc.get("vectors"), dict):
                            emb_doc["vectors"].pop(cand, None)
                        emb_p.write_text(json.dumps(emb_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        sels = _load_active_selections()
                        updated_sels: dict[str, str] = {}
                        sels_changed = False
                        replacement_by_arch: dict[str, str] = {}
                        for arch_k, sel_fn in sels.items():
                            if sel_fn == cand:
                                sels_changed = True
                                replacement = next(
                                    (
                                        str(v.get("local_file"))
                                        for v in manifest["voices"]
                                        if v.get("archetype") == arch_k and v.get("local_file")
                                        and (cdir / str(v["local_file"])).is_file()
                                    ),
                                    "",
                                )
                                master_p = bank_dir / f"cast_{arch_k}__normal.wav"
                                if replacement:
                                    updated_sels[arch_k] = replacement
                                    replacement_by_arch[arch_k] = replacement
                                    shutil.copy2(cdir / replacement, master_p)
                                else:
                                    master_p.unlink(missing_ok=True)
                            else:
                                updated_sels[arch_k] = sel_fn
                        if sels_changed:
                            _save_active_selections(updated_sels)
                        cand_arch = str((entry or {}).get("archetype") or cand[:-4].partition("__")[0])
                        alias_fb = replacement_by_arch.get(cand_arch) or next(
                            (
                                str(v.get("local_file"))
                                for v in manifest["voices"]
                                if v.get("archetype") == cand_arch and v.get("local_file")
                                and (cdir / str(v["local_file"])).is_file()
                            ),
                            "",
                        )
                        if alias_fb:
                            aliases[cand] = alias_fb
                            for k, v in list(aliases.items()):
                                if v == cand:
                                    aliases[k] = alias_fb
                        else:
                            aliases = {k: v for k, v in aliases.items() if k != cand and v != cand}
                        aliases = {k: v for k, v in aliases.items() if k != v}
                        alias_p.write_text(
                            json.dumps(aliases, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8",
                        )
                        _purge_vb_cache()
                        return self._send_json(200, {"ok": True, "action": action, "deleted": cand, "moved_emotions": moved_emos})

                    if action != "verify":
                        raise ValueError(f"Unsupported review action: {action}")

                    new_arch = str(body.get("archetype", "")).strip()
                    if new_arch not in VALID_ARCHETYPES:
                        raise ValueError(f"Invalid archetype: {new_arch}")
                    valid_regions = {"", "western", "korean", "chinese", "asian", "indian", "animation"}
                    new_region = str(body.get("style_region", "")).strip().lower()
                    if new_region not in valid_regions:
                        raise ValueError(f"Invalid style_region: {new_region}")
                    valid_ages = {"child", "young", "adult", "elder"}
                    old_entry_arch = str((entry or {}).get("archetype") or "")
                    old_entry_age = str((entry or {}).get("age_group") or "adult").strip().lower()
                    raw_age_in = body.get("age_group")
                    if raw_age_in is None:
                        new_age = _default_age_group_for_archetype(new_arch)
                    else:
                        new_age = str(raw_age_in).strip().lower()
                        if new_age not in valid_ages:
                            raise ValueError(f"Invalid age_group: {new_age}")
                        if entry is not None and new_arch != old_entry_arch and new_age == old_entry_age:
                            new_age = _default_age_group_for_archetype(new_arch)

                    old_arch, sep, label_part = cand[:-4].partition("__")
                    label_part = label_part if sep else src.stem
                    new_name = cand
                    if old_arch != new_arch:
                        target_name = f"{new_arch}__{label_part}.wav"
                        idx = 2
                        while (cdir / target_name).exists() and target_name != cand:
                            target_name = f"{new_arch}__{label_part}_{idx}.wav"
                            idx += 1
                        new_name = target_name
                        shutil.move(str(src), str(cdir / new_name))
                        new_stem = Path(new_name).stem
                        if edir.is_dir():
                            for ep in sorted(edir.glob(f"{src.stem}__*.wav")):
                                emo_suffix = ep.stem[len(src.stem):]
                                shutil.move(str(ep), str(edir / f"{new_stem}{emo_suffix}.wav"))
                        aliases[cand] = new_name
                        for k, v in list(aliases.items()):
                            if v == cand:
                                aliases[k] = new_name
                        alias_p.write_text(json.dumps(aliases, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                        if isinstance(emb_doc.get("embeddings"), dict) and cand in emb_doc["embeddings"]:
                            emb_doc["embeddings"][new_name] = emb_doc["embeddings"].pop(cand)
                            emb_p.write_text(json.dumps(emb_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        sels_p = bank_dir / "active_selections.json"
                        if sels_p.is_file():
                            try:
                                raw_sels = json.loads(sels_p.read_text(encoding="utf-8"))
                            except ValueError:
                                raw_sels = {}
                            if isinstance(raw_sels, dict):
                                updated_sels = {
                                    str(k): (new_name if str(v) == cand else str(v))
                                    for k, v in raw_sels.items()
                                    if str(k) in VALID_ARCHETYPES and str(v).endswith(".wav")
                                }
                                if updated_sels != {str(k): str(v) for k, v in raw_sels.items() if str(k) in VALID_ARCHETYPES and str(v).endswith(".wav")}:
                                    _save_active_selections(updated_sels)
                                for arch_k, sel_fn in updated_sels.items():
                                    if sel_fn == new_name:
                                        shutil.copy2(cdir / new_name, bank_dir / f"cast_{arch_k}__normal.wav")

                    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    if entry is None:
                        entry = {"local_file": new_name}
                        voices_list.append(entry)
                    entry["local_file"] = new_name
                    entry["archetype"] = new_arch
                    entry["age_group"] = new_age
                    if new_region:
                        entry["style_region"] = new_region
                        entry["source_kind"] = "animation" if new_region == "animation" else "human"
                    else:
                        entry.pop("style_region", None)
                    entry["verified"] = True
                    entry["verified_at"] = now_iso
                    manifest["voices"] = voices_list
                    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    _purge_vb_cache()
                    return self._send_json(200, {"ok": True, "action": action, "old_name": cand, "candidate": new_name, "archetype": new_arch, "style_region": new_region, "age_group": new_age})
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/voice-bank/select":
                try:
                    body = self._read_json()
                    arch = str(body.get("archetype", "")).strip()
                    raw_cand = str(body.get("candidate", "")).strip()
                    cand = Path(raw_cand).name
                    if arch not in VALID_ARCHETYPES:
                        raise ValueError(f"Invalid archetype: {arch}")
                    if not raw_cand or cand != raw_cand or "/" in raw_cand or "\\" in raw_cand or not cand.endswith(".wav"):
                        raise ValueError(f"Invalid candidate filename: {raw_cand}")
                    resolved_cand = _resolve_candidate_name(cand)
                    if not resolved_cand:
                        return self._send_json(404, {"error": "candidate_not_found"})
                    src = bank_dir / "candidates" / resolved_cand
                    bank_dir.mkdir(parents=True, exist_ok=True)
                    dest = bank_dir / f"cast_{arch}__normal.wav"
                    shutil.copy2(src, dest)
                    selections = _load_active_selections()
                    selections[arch] = resolved_cand
                    _save_active_selections(selections)
                    return self._send_json(
                        200,
                        {"selected": arch, "candidate": resolved_cand, "active_file": dest.name},
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/cast/preview":
                try:
                    body = self._read_json()
                    key = str(body.get("autosub_key", "")).strip()
                    media_id = str(body.get("media_id", "")).strip()
                    title = str(body.get("title", "")).strip() or media_id or "Untitled"
                    max_sec = (
                        float(body["max_seconds"])
                        if body.get("max_seconds") not in (None, "")
                        else None
                    )
                    if not key and media_id:
                        rows = autosub.list_cache(media_id)
                        exact = [
                            r
                            for r in rows
                            if str(r.get("media_id") or "").strip().lower() == media_id.lower()
                        ]
                        chosen = exact[0] if exact else (rows[0] if rows else None)
                        if chosen:
                            key = str(chosen.get("cache_key") or "").strip()
                    if not key:
                        return self._send_json(
                            404,
                            {"error": "No cached Khmer subtitle yet — click Queue to auto-translate first."},
                        )

                    task_id = f"{key}|{max_sec if max_sec is not None else 'full'}"
                    wait_thread: threading.Thread | None = None
                    with preview_lock:
                        task = preview_tasks.get(task_id)
                        if task and task.get("status") == "error":
                            preview_tasks.pop(task_id, None)
                            task = None
                        if task is None:
                            task = {
                                "status": "running",
                                "done_cues": 0,
                                "total_cues": 0,
                                "speakers": [],
                                "result": None,
                                "error": "",
                                "thread": None,
                            }
                            preview_tasks[task_id] = task

                            def _on_prog(done_n: int, total_n: int, spk_map_now: dict[str, str]) -> None:
                                with preview_lock:
                                    task["done_cues"] = int(done_n)
                                    task["total_cues"] = int(total_n)
                                    task["speakers"] = [
                                        s for s in spk_map_now.keys() if s != "SPK_Default"
                                    ]

                            def _worker() -> None:
                                try:
                                    srt_text = autosub.export_subtitle(key, ext="srt")
                                    with tempfile.TemporaryDirectory() as tmp_str:
                                        tmp_dir = Path(tmp_str)
                                        srt_path = tmp_dir / "preview.srt"
                                        srt_path.write_text(srt_text, encoding="utf-8")
                                        plan_path = load_or_build_cast_plan(
                                            srt_local=srt_path,
                                            title_hint=title,
                                            max_seconds=max_sec,
                                            cache_dir=DEFAULT_CACHE_DIR,
                                            out_path=tmp_dir / "cast_plan.json",
                                            autosub_key=key,
                                            on_progress=_on_prog,
                                            media_id=media_id,
                                        )
                                        plan = json.loads(plan_path.read_text(encoding="utf-8"))
                                    counts = Counter(plan.get("speakers") or [])
                                    payload = {
                                        "status": "ready",
                                        "autosub_key": key,
                                        "cast_map": plan.get("speaker_to_archetype") or {},
                                        "counts": dict(counts),
                                        "total_cues": len(plan.get("cues") or []),
                                        "archetypes": list(VALID_ARCHETYPES),
                                        "candidates": _build_voice_bank_payload()["all_candidates"],
                                    }
                                    with preview_lock:
                                        task["status"] = "ready"
                                        task["result"] = payload
                                except Exception as exc:
                                    with preview_lock:
                                        task["status"] = "error"
                                        task["error"] = str(exc)

                            th = threading.Thread(target=_worker, daemon=True)
                            task["thread"] = th
                            th.start()
                        if task.get("status") == "running":
                            wait_thread = task.get("thread")

                    if wait_thread is not None and wait_thread.is_alive():
                        wait_thread.join(timeout=1.5)

                    with preview_lock:
                        cur = preview_tasks.get(task_id) or {}
                        if cur.get("status") == "ready" and cur.get("result"):
                            result_payload = dict(cur["result"])
                            preview_tasks.pop(task_id, None)
                            return self._send_json(200, result_payload)
                        if cur.get("status") == "error":
                            err_msg = str(cur.get("error") or "Cast preview failed")
                            preview_tasks.pop(task_id, None)
                            return self._send_json(502, {"error": err_msg})
                        return self._send_json(
                            202,
                            {
                                "status": "running",
                                "autosub_key": key,
                                "done_cues": cur.get("done_cues", 0),
                                "total_cues": cur.get("total_cues", 0),
                                "speakers": list(cur.get("speakers") or []),
                            },
                        )
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(502, {"error": str(exc)})

            if path == "/api/jobs":
                try:
                    body = self._read_json()
                    autosub_key = str(body.get("autosub_key", "")).strip()
                    media_id = str(body.get("media_id", "")).strip()
                    subtitle_source = str(body.get("subtitle_source", "autosub")).strip().lower() or "autosub"
                    if subtitle_source in {"transcribe", "video-extract"}:
                        autosub_key = ""
                    if not autosub_key and not media_id and subtitle_source in {"autosub", "autosub-sync"}:
                        raise ValueError(
                            "Provide either autosub_key or media_id, or choose a Video-Extract / Auto / Transcribe subtitle source"
                        )
                    raw_ov = body.get("cast_overrides")
                    cast_overrides: dict[str, str] = {}
                    if isinstance(raw_ov, dict):
                        cast_overrides = {
                            str(k): norm
                            for k, v in raw_ov.items()
                            if (norm := _normalize_cast_choice(str(v)))
                        }
                    job = store.enqueue(
                        title=str(body["title"]),
                        autosub_key=autosub_key,
                        video_url=str(body["video_url"]),
                        media_id=media_id,
                        mode=str(body.get("mode", "llm-cast")),
                        steps=int(body.get("steps", 8)),
                        separate=bool(body.get("separate", True)),
                        bed_volume=float(body.get("bed_volume", 1.30)),
                        max_seconds=(
                            float(body["max_seconds"])
                            if body.get("max_seconds") not in (None, "")
                            else None
                        ),
                        output_format=str(body.get("output_format", "mp4")),
                        cast_map=cast_overrides,
                        voice_profile=str(body.get("voice_profile", "auto")),
                        subtitle_source=subtitle_source,
                        audio_lang=str(body.get("audio_lang", "eng")),
                        gpu=str(body.get("gpu", "T4")),
                        colab_account=str(body.get("colab_account", "")).strip(),
                    )
                    return self._send_json(201, job)
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/jobs/clear":
                try:
                    body = self._read_json()
                    scope = str(body.get("scope", "history")).strip().lower() or "history"
                    clear_sc = bool(body.get("clear_series_cast", False))
                    code, payload = self._clear_jobs(scope, clear_series_cast=clear_sc)
                    return self._send_json(code, payload)
                except (KeyError, TypeError, ValueError) as exc:
                    return self._send_json(400, {"error": str(exc)})

            m_action = re.match(r"^/api/jobs/([A-Za-z0-9]+)/([a-z]+)$", path)
            if m_action:
                job_id, action = m_action.group(1), m_action.group(2)
                if action == "cancel":
                    job = store.cancel(job_id)
                    if worker:
                        worker.cancel_if_active(job_id)
                    return self._send_json(200 if job else 404, job or {"error": "not_found"})
                if action == "retry":
                    job = store.retry(job_id)
                    return self._send_json(200 if job else 404, job or {"error": "not_found"})
                if action == "delete":
                    code, payload = self._delete_single_job(job_id)
                    return self._send_json(code, payload)

            return self._send_json(404, {"error": "not_found"})

        def do_DELETE(self) -> None:
            if not self._require_admin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            m_del = re.match(r"^/api/jobs/([A-Za-z0-9]+)$", path)
            if m_del:
                code, payload = self._delete_single_job(m_del.group(1))
                return self._send_json(code, payload)

            if path == "/api/jobs":
                scope = (qs.get("scope", ["history"])[0] or "history").strip().lower()
                raw_sc = (qs.get("clear_series_cast", ["0"])[0] or "0").strip().lower()
                clear_sc = raw_sc in {"1", "true", "yes"}
                code, payload = self._clear_jobs(scope, clear_series_cast=clear_sc)
                return self._send_json(code, payload)

            return self._send_json(404, {"error": "not_found"})

    return Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 7225,
    db_path: Path | None = None,
    start_worker: bool = True,
    autosub_client: AutosubClient | None = None,
    admin_token: str | None = None,
    addon_client: StremioAddonClient | None = None,
    cdn: GameDriveCdnResolver | None = None,
    voice_bank_dir: Path | None = None,
    colab_pool: ColabPool | None = None,
    colab_bin: str = DEFAULT_COLAB_BIN,
    cache_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, JobStore, DubQueueWorker | None]:
    """Instantiate HTTP server, SQLite store, and optional background queue worker."""
    store = JobStore(db_path) if db_path else JobStore()
    autosub = autosub_client or AutosubClient()
    addons = addon_client or StremioAddonClient()
    token = (
        admin_token
        if admin_token is not None
        else read_env_value("AUTODUB_ADMIN_TOKEN", DEFAULT_ENV_PATH)
    )
    pool = colab_pool or ColabPool()
    worker = (
        DubQueueWorker(
            store,
            autosub=autosub,
            colab_pool=pool,
            colab_bin=colab_bin,
        )
        if start_worker
        else None
    )
    if worker:
        worker.start()
    server = ThreadingHTTPServer(
        (host, port),
        make_handler(
            store,
            autosub,
            worker,
            token,
            addons=addons,
            cdn=cdn,
            voice_bank_dir=voice_bank_dir,
            colab_pool=pool,
            colab_bin=colab_bin,
            cache_dir=cache_dir,
        ),
    )
    return server, store, worker


def main() -> None:
    parser = argparse.ArgumentParser(description="Khmer AutoDub Dashboard & Stremio Server")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7225")))
    parser.add_argument("--no-worker", action="store_true")
    args = parser.parse_args()

    server, _store, worker = create_server(
        host=args.host, port=args.port, start_worker=not args.no_worker
    )
    print(
        f"Khmer AutoDub Studio listening on http://{args.host}:{args.port} "
        f"(queue_workers={worker.max_workers if worker else 0})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if worker:
            worker.stop()
        server.server_close()


if __name__ == "__main__":
    main()
