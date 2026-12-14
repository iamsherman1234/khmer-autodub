"""Integration tests for dashboard_server HTTP + Stremio endpoints."""

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_server import create_server


class _FakeAutosub:
    def list_cache(self, query: str = "") -> list[dict]:
        rows = [
            {
                "cache_key": "k_wild",
                "media_id": "tt2056785",
                "media_title": "Wildwood",
                "cue_count": 1661,
                "style": "natural",
            }
        ]
        if query:
            return [r for r in rows if query.lower() in r["media_title"].lower() or query.lower() in r["media_id"].lower()]
        return rows

    def export_subtitle(self, cache_key: str, ext: str = "srt") -> str:
        return "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nសួស្តី\n" if ext == "vtt" else "1\n00:00:01,000 --> 00:00:02,000\nសួស្តី\n"


class _FakeAddons:
    def list_presets(self) -> list[dict]:
        return [{"id": "111477", "name": "111477 FTP Addon", "kind": "stream"}]

    def search_catalog(self, **_kwargs) -> list[dict]:
        return [{"id": "tt0864835", "type": "movie", "name": "Mr. Peabody & Sherman", "year": "2014"}]

    def list_streams(self, **_kwargs) -> dict:
        return {"streams": [{"source": "FlyStream", "url": "http://127.0.0.1:7220/dl/test.mp4"}], "errors": []}


class TestDashboardServer(unittest.TestCase):
    def test_health_jobs_and_stremio_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server, store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "jobs.db",
                start_worker=False,
                autosub_client=_FakeAutosub(),  # type: ignore[arg-type]
                admin_token="",
                addon_client=_FakeAddons(),  # type: ignore[arg-type]
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/health") as r:
                    self.assertEqual(json.loads(r.read().decode()), {"status": "ok"})

                with urllib.request.urlopen(f"{base}/") as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("openLogs", html)
                    self.assertIn("data-job-id=", html)

                with urllib.request.urlopen(f"{base}/api/autosub?q=Wild") as r:
                    rows = json.loads(r.read().decode())
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["cache_key"], "k_wild")

                with urllib.request.urlopen(f"{base}/api/addons") as r:
                    presets = json.loads(r.read().decode())
                    self.assertEqual(presets[0]["id"], "111477")

                with urllib.request.urlopen(f"{base}/api/addon/catalog?q=Peabody") as r:
                    cat_res = json.loads(r.read().decode())
                    self.assertEqual(cat_res["metas"][0]["id"], "tt0864835")

                with urllib.request.urlopen(f"{base}/api/addon/streams?id=tt0864835") as r:
                    stream_res = json.loads(r.read().decode())
                    self.assertEqual(stream_res["streams"][0]["source"], "FlyStream")

                req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps(
                        {
                            "title": "Wildwood",
                            "media_id": "tt2056785",
                            "autosub_key": "k_wild",
                            "video_url": "https://example.com/wildwood.mkv",
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as r:
                    job = json.loads(r.read().decode())
                    self.assertEqual(job["state"], "QUEUED")

                store.update(
                    job["id"],
                    state="COMPLETED",
                    pixeldrain_id="ZVnDLeRv",
                    pixeldrain_url="https://pixeldrain.com/u/ZVnDLeRv",
                    pixeldrain_direct="https://pixeldrain.com/api/file/ZVnDLeRv",
                )

                with urllib.request.urlopen(f"{base}/manifest.json") as r:
                    manifest = json.loads(r.read().decode())
                    self.assertEqual(manifest["id"], "org.khmerautodub.addon")

                with urllib.request.urlopen(f"{base}/catalog/movie/khmer-autodub.json") as r:
                    cat = json.loads(r.read().decode())
                    self.assertEqual(cat["metas"][0]["id"], "tt2056785")

                with urllib.request.urlopen(f"{base}/meta/movie/tt2056785.json") as r:
                    meta = json.loads(r.read().decode())
                    self.assertIn("Wildwood", meta["meta"]["name"])

                with urllib.request.urlopen(f"{base}/stream/movie/tt2056785.json") as r:
                    st = json.loads(r.read().decode())
                    self.assertEqual(
                        st["streams"][0]["url"],
                        "https://pixeldrain.com/api/file/ZVnDLeRv",
                    )
                    self.assertEqual(st["streams"][0]["subtitles"][0]["lang"], "khm")

                with urllib.request.urlopen(f"{base}/subtitles/movie/tt2056785.json") as r:
                    subs = json.loads(r.read().decode())
                    self.assertEqual(subs["subtitles"][0]["lang"], "khm")

                with urllib.request.urlopen(f"{base}/subtitles/track/k_wild.vtt") as r:
                    self.assertIn("WEBVTT", r.read().decode())
            finally:
                server.shutdown()
                server.server_close()

    def test_admin_auth_blocks_unauth_but_allows_stremio_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server, _store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "auth.db",
                start_worker=False,
                autosub_client=_FakeAutosub(),  # type: ignore[arg-type]
                admin_token="secret-tok",
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/manifest.json") as r:
                    self.assertEqual(r.status, 200)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/jobs")
                self.assertEqual(ctx.exception.code, 401)
                req = urllib.request.Request(
                    f"{base}/api/jobs",
                    headers={"Authorization": "Bearer secret-tok"},
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 200)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
