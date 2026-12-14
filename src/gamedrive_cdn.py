"""GameDrive Edge CDN & Pixeldrain failover streaming helper for Khmer AutoDub."""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from env_utils import read_env_value

GAMEDRIVE_PROXY_JSON_URL = "https://pixeldrain-bypass.gamedrive.org/api/proxy.json"
DEFAULT_CDN_HOSTS: tuple[str, ...] = ("cdn.pixeldrain.eu.cc",)
DEFAULT_PIXELDRAIN_ENV = Path("/home/ubuntu/apps/bridges/pixeldrain-worker/scripts/.env")
LOCAL_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)
PROXY_TTL_SECONDS = 12 * 3600
STREAM_CHUNK_BYTES = 64 * 1024

_PD_ID_RE = re.compile(
    r"(?:pixeldrain\.(?:com|dev|net|org|eu\.cc)|pixeldra\.in)/(?:api/file/|u/|l/|d/)?([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_RAW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{5,20}$")


def extract_pixeldrain_id(url_or_id: str) -> str:
    """Extract a Pixeldrain file ID from a URL or bare ID string."""
    raw = (url_or_id or "").strip()
    if not raw:
        return ""
    m = _PD_ID_RE.search(raw)
    if m:
        return m.group(1)
    if _RAW_ID_RE.match(raw):
        return raw
    return ""


def normalize_proxy_host(entry: str) -> str:
    """Normalize a CDN host entry by stripping protocol and trailing slashes."""
    host = (entry or "").strip().rstrip("/")
    host = re.sub(r"^https?://", "", host, flags=re.IGNORECASE)
    return host.split("/", 1)[0].strip()


def resolve_pixeldrain_api_key(env_path: Path | None = None) -> str:
    """Resolve PIXELDRAIN_API_KEY from process env, project .env, or bridge .env."""
    for path in (env_path, LOCAL_ENV_PATH, DEFAULT_PIXELDRAIN_ENV):
        if path is None:
            continue
        val = read_env_value("PIXELDRAIN_API_KEY", path)
        if val:
            return val
    return ""


def _range_start_offset(range_header: str | None) -> int:
    if not range_header:
        return 0
    m = re.match(r"^\s*bytes=(\d+)-", range_header, re.IGNORECASE)
    return int(m.group(1)) if m else 0


class GameDriveCdnResolver:
    """Resolves GameDrive CDN bypass hosts and proxies streams with Direct API failover."""

    def __init__(
        self,
        proxy_json_url: str = GAMEDRIVE_PROXY_JSON_URL,
        pixeldrain_api_key: str | None = None,
        auto_refresh: bool = True,
    ) -> None:
        self.proxy_json_url = proxy_json_url
        self._api_key = (
            pixeldrain_api_key
            if pixeldrain_api_key is not None
            else resolve_pixeldrain_api_key()
        )
        self._auto_refresh = auto_refresh
        self._hosts: list[str] = list(DEFAULT_CDN_HOSTS)
        self._last_refresh: float = 0.0
        self._refresh_inflight = False
        self._lock = threading.Lock()

    def refresh_hosts(self, timeout: float = 3.5) -> list[str]:
        """Synchronously refresh CDN bypass hosts from GameDrive proxy.json."""
        try:
            req = urllib.request.Request(
                self.proxy_json_url,
                headers={"User-Agent": BROWSER_USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_list: list[Any] = []
            if isinstance(data, dict):
                if isinstance(data.get("proxies"), list):
                    raw_list = data["proxies"]
                elif isinstance(data.get("proxy"), str):
                    raw_list = [data["proxy"]]
            elif isinstance(data, list):
                raw_list = data

            merged: list[str] = []
            for item in [*raw_list, *DEFAULT_CDN_HOSTS]:
                host = normalize_proxy_host(str(item))
                if host and host not in merged:
                    merged.append(host)
            if merged:
                with self._lock:
                    self._hosts = merged
                    self._last_refresh = time.time()
        except Exception:
            with self._lock:
                self._last_refresh = time.time()
        return self.get_hosts()

    def _maybe_schedule_refresh(self) -> None:
        if not self._auto_refresh:
            return
        with self._lock:
            stale = (time.time() - self._last_refresh) >= PROXY_TTL_SECONDS
            if not stale or self._refresh_inflight:
                return
            self._refresh_inflight = True

        def _bg() -> None:
            try:
                self.refresh_hosts()
            finally:
                with self._lock:
                    self._refresh_inflight = False

        threading.Thread(target=_bg, daemon=True).start()

    def get_hosts(self) -> list[str]:
        self._maybe_schedule_refresh()
        with self._lock:
            return list(self._hosts)

    def primary_cdn_host(self) -> str:
        return self.get_hosts()[0]

    def edge_url(self, file_id: str) -> str:
        clean_id = extract_pixeldrain_id(file_id) or file_id.strip()
        host = self.primary_cdn_host()
        if "pixeldrain.com" in host or "pixeldrain.dev" in host:
            return f"https://{host}/api/file/{clean_id}"
        return f"https://{host}/{clean_id}"

    @staticmethod
    def build_filename(job: dict[str, Any], file_id: str) -> str:
        ext = (job.get("output_format") or "mp4").strip().lower().lstrip(".") or "mp4"
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", (job.get("title") or file_id).strip()).strip("._")
        return f"{base or file_id}.{ext}"

    def _open_upstream(
        self,
        url: str,
        headers: dict[str, str],
        method: str = "GET",
        timeout: float = 20.0,
    ):
        req = urllib.request.Request(url, headers=headers, method=method)
        return urllib.request.urlopen(req, timeout=timeout)

    def _direct_headers(self, range_header: str | None) -> dict[str, str]:
        headers = {"User-Agent": BROWSER_USER_AGENT}
        if self._api_key:
            token = base64.b64encode(f":{self._api_key}".encode("utf-8")).decode("ascii")
            headers["Authorization"] = f"Basic {token}"
        if range_header:
            headers["Range"] = range_header
        return headers

    def _open_with_failover(
        self,
        file_id: str,
        mode: str,
        range_header: str | None,
        method: str,
    ):
        direct_url = f"https://pixeldrain.com/api/file/{file_id}"
        if mode == "direct":
            return self._open_upstream(direct_url, self._direct_headers(range_header), method=method)

        cdn_headers = {
            "Referer": "https://gamedrive.org/",
            "User-Agent": BROWSER_USER_AGENT,
        }
        if range_header:
            cdn_headers["Range"] = range_header

        cdn_url = self.edge_url(file_id)
        seek_offset = _range_start_offset(range_header)
        try:
            resp = self._open_upstream(cdn_url, cdn_headers, method=method)
            if seek_offset > 0 and resp.status != 206:
                # Edge CDN ignored mid-file byte Range; fail over to Direct API for seeking.
                resp.close()
                return self._open_upstream(
                    direct_url, self._direct_headers(range_header), method=method
                )
            return resp
        except urllib.error.HTTPError as exc:
            should_failover = exc.code in (403, 429) or exc.code >= 500
            exc.close()
            if not should_failover:
                raise
            return self._open_upstream(direct_url, self._direct_headers(range_header), method=method)
        except Exception:
            return self._open_upstream(direct_url, self._direct_headers(range_header), method=method)

    def proxy_stream(
        self,
        file_id: str,
        handler: BaseHTTPRequestHandler,
        *,
        mode: str = "gamedrive",
        head_only: bool = False,
    ) -> None:
        """Proxy a Pixeldrain file stream via GameDrive CDN with Direct API failover."""
        clean_id = extract_pixeldrain_id(file_id)
        if not clean_id:
            body = json.dumps({"error": "invalid_pixeldrain_id"}).encode("utf-8")
            handler.send_response(400)
            handler.send_header("Content-Type", "application/json; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.send_header("Access-Control-Allow-Origin", "*")
            handler.end_headers()
            if not head_only:
                handler.wfile.write(body)
            return

        range_header = handler.headers.get("Range")
        method = "HEAD" if head_only else "GET"
        upstream = None
        try:
            upstream = self._open_with_failover(
                file_id=clean_id,
                mode=mode,
                range_header=range_header,
                method=method,
            )
        except urllib.error.HTTPError as exc:
            status = exc.code or 502
            exc.close()
            body = json.dumps({"error": f"upstream_http_{status}"}).encode("utf-8")
            handler.send_response(status)
            handler.send_header("Content-Type", "application/json; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.send_header("Access-Control-Allow-Origin", "*")
            handler.end_headers()
            if not head_only:
                handler.wfile.write(body)
            return
        except Exception as exc:
            body = json.dumps({"error": f"stream_proxy_error: {exc}"}).encode("utf-8")
            handler.send_response(502)
            handler.send_header("Content-Type", "application/json; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.send_header("Access-Control-Allow-Origin", "*")
            handler.end_headers()
            if not head_only:
                handler.wfile.write(body)
            return

        try:
            handler.send_response(upstream.status)
            handler.send_header("Access-Control-Allow-Origin", "*")
            handler.send_header("Access-Control-Allow-Headers", "*")
            handler.send_header("Accept-Ranges", upstream.headers.get("Accept-Ranges") or "bytes")
            handler.send_header("Content-Type", upstream.headers.get("Content-Type") or "video/mp4")
            for hdr in ("Content-Length", "Content-Range", "Content-Disposition"):
                val = upstream.headers.get(hdr)
                if val:
                    handler.send_header(hdr, val)
            handler.end_headers()

            if head_only:
                return
            while True:
                chunk = upstream.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                handler.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        finally:
            try:
                upstream.close()
            except Exception:
                pass
