"""HTTP dashboard, job API, and Stremio addon server for Khmer AutoDub."""

from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import re
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autosub_client import AutosubClient
from colab_pool import ColabPool
from dashboard_ui import DASHBOARD_HTML
from dub_queue_worker import DubQueueWorker
from env_utils import read_env_value
from job_store import JobStore
from stremio_addon_client import StremioAddonClient
from stremio_resources import STREMIO_MANIFEST, StremioResourceBuilder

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
):
    """Create HTTP request handler bound to store, autosub client, addon bridge, and worker."""
    addon_client = addons or StremioAddonClient()
    stremio = StremioResourceBuilder(store=store, autosub=autosub)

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
            self.wfile.write(body)

        def _send_text(self, code: int, text: str, content_type: str, cors: bool = False) -> None:
            body = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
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
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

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

            if path == "/api/colab-pool":
                if not self._require_admin():
                    return
                profiles = [
                    {
                        "name": p.name,
                        "authenticated": p.is_authenticated(),
                        "has_proxy": bool(p.proxy_url),
                    }
                    for p in ColabPool().list_profiles()
                ]
                return self._send_json(200, profiles)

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

            if path == "/api/jobs":
                try:
                    body = self._read_json()
                    job = store.enqueue(
                        title=str(body["title"]),
                        autosub_key=str(body["autosub_key"]),
                        video_url=str(body["video_url"]),
                        media_id=str(body.get("media_id", "")),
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
                    )
                    return self._send_json(201, job)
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
    worker = DubQueueWorker(store) if start_worker else None
    if worker:
        worker.start()
    server = ThreadingHTTPServer(
        (host, port),
        make_handler(store, autosub, worker, token, addons=addons),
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
    print(f"Khmer AutoDub Studio listening on http://{args.host}:{args.port}", flush=True)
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
