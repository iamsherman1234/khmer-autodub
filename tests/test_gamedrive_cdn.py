"""Unit tests for GameDrive Edge CDN resolver and failover proxy."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from dashboard_server import create_server
from gamedrive_cdn import GameDriveCdnResolver, extract_pixeldrain_id


class _FakeUpstreamResponse:
    def __init__(
        self,
        body: bytes,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers or {"Content-Type": "video/mp4", "Content-Length": str(len(body))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def close(self) -> None:
        self._buf.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class GameDriveCdnTest(unittest.TestCase):
    def test_extract_pixeldrain_id_and_refresh_hosts(self) -> None:
        self.assertEqual(extract_pixeldrain_id("Bvi6DNoo"), "Bvi6DNoo")
        self.assertEqual(extract_pixeldrain_id("https://pixeldrain.com/api/file/ZVnDLeRv"), "ZVnDLeRv")
        self.assertEqual(extract_pixeldrain_id("https://cdn.pixeldrain.eu.cc/Bvi6DNoo"), "Bvi6DNoo")
        self.assertEqual(extract_pixeldrain_id("https://example.com/movie.mp4"), "")

        resolver = GameDriveCdnResolver(pixeldrain_api_key="k", auto_refresh=False)
        payload = json.dumps({"proxies": ["https://edge1.gamedrive.example/"]}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeUpstreamResponse(payload)):
            hosts = resolver.refresh_hosts()
        self.assertEqual(hosts[0], "edge1.gamedrive.example")
        self.assertIn("cdn.pixeldrain.eu.cc", hosts)

    def test_proxy_stream_failover_range_and_head(self) -> None:
        resolver = GameDriveCdnResolver(pixeldrain_api_key="test-key", auto_refresh=False)
        captured: list[tuple[str, dict[str, str], str]] = []

        def fake_open(url: str, headers: dict[str, str], method: str = "GET", timeout: float = 20.0):
            captured.append((url, headers, method))
            if "cdn.pixeldrain.eu.cc" in url:
                # Simulate GameDrive Edge returning 429 rate-limit on first hop
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
            if method == "HEAD":
                return _FakeUpstreamResponse(
                    b"",
                    status=200,
                    headers={"Content-Type": "video/mp4", "Content-Length": "12", "Accept-Ranges": "bytes"},
                )
            return _FakeUpstreamResponse(
                b"hello-world!",
                status=206,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": "12",
                    "Content-Range": "bytes 10-21/100",
                    "Accept-Ranges": "bytes",
                },
            )

        with patch.object(resolver, "_open_upstream", side_effect=fake_open):
            with tempfile.TemporaryDirectory() as tmp:
                server, _store, _ = create_server(
                    host="127.0.0.1",
                    port=0,
                    db_path=Path(tmp) / "cdn.db",
                    start_worker=False,
                    admin_token="",
                    cdn=resolver,
                )
                port = server.server_address[1]
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                try:
                    base = f"http://127.0.0.1:{port}"
                    req = urllib.request.Request(
                        f"{base}/pixeldrain/gamedrive/Bvi6DNoo/Peabody.mp4",
                        headers={"Range": "bytes=10-21"},
                    )
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status, 206)
                        self.assertEqual(resp.headers.get("Content-Range"), "bytes 10-21/100")
                        self.assertEqual(resp.read(), b"hello-world!")

                    head_req = urllib.request.Request(
                        f"{base}/pixeldrain/direct/Bvi6DNoo/Peabody.mp4",
                        method="HEAD",
                    )
                    with urllib.request.urlopen(head_req) as hresp:
                        self.assertEqual(hresp.status, 200)
                        self.assertEqual(hresp.headers.get("Content-Length"), "12")
                        self.assertEqual(hresp.read(), b"")
                finally:
                    server.shutdown()
                    server.server_close()

        self.assertEqual(captured[0][0], "https://cdn.pixeldrain.eu.cc/Bvi6DNoo")
        self.assertEqual(captured[0][1].get("Referer"), "https://gamedrive.org/")
        self.assertEqual(captured[1][0], "https://pixeldrain.com/api/file/Bvi6DNoo")
        self.assertTrue(captured[1][1].get("Authorization", "").startswith("Basic "))

    def test_midfile_seek_ignored_by_cdn_fails_over_to_direct(self) -> None:
        resolver = GameDriveCdnResolver(pixeldrain_api_key="test-key", auto_refresh=False)
        calls: list[str] = []

        def fake_open(url: str, headers: dict[str, str], method: str = "GET", timeout: float = 20.0):
            calls.append(url)
            if "cdn.pixeldrain.eu.cc" in url:
                return _FakeUpstreamResponse(b"ignored-seek", status=200)
            return _FakeUpstreamResponse(
                b"exact-seek",
                status=206,
                headers={"Content-Type": "video/mp4", "Content-Range": "bytes 500-509/1000"},
            )

        with patch.object(resolver, "_open_upstream", side_effect=fake_open):
            with resolver._open_with_failover("Bvi6DNoo", "gamedrive", "bytes=500-509", "GET") as r:
                self.assertEqual(r.status, 206)
                self.assertEqual(r.read(), b"exact-seek")

        self.assertEqual(
            calls,
            ["https://cdn.pixeldrain.eu.cc/Bvi6DNoo", "https://pixeldrain.com/api/file/Bvi6DNoo"],
        )


if __name__ == "__main__":
    unittest.main()
