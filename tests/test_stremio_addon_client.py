"""Unit tests for Stremio addon URL normalization, size parsing, catalog, and stream sorting."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stremio_addon_client import (
    StremioAddonClient,
    normalize_addon_base,
    parse_resolution_p,
    parse_size_gb,
)


class TestStremioAddonClient(unittest.TestCase):
    def test_normalize_addon_base_handles_stremio_and_manifest(self) -> None:
        self.assertEqual(
            normalize_addon_base("stremio://st.111477.xyz/config/abc/manifest.json"),
            "https://st.111477.xyz/config/abc",
        )
        self.assertEqual(
            normalize_addon_base("http://127.0.0.1:7220/manifest.json/"),
            "http://127.0.0.1:7220",
        )

    def test_parse_size_gb_handles_gb_and_mb(self) -> None:
        self.assertEqual(parse_size_gb("Mr.Peabody.1080p.mp4 • 1.8 GB"), 1.8)
        self.assertEqual(parse_size_gb("Clip 512 MB"), 0.5)
        self.assertIsNone(parse_size_gb("Adaptive HLS"))

    def test_list_streams_sorts_lower_to_higher_size_and_resolution(self) -> None:
        self.assertEqual(parse_resolution_p("Movie 4K UHD"), 2160)
        self.assertEqual(parse_resolution_p("1857349_1080_h265_492/index.mpd"), 1080)
        fake_addons = (
            {"id": "a1", "name": "TestAddon", "base_url": "http://addon.local", "kind": "stream"},
        )
        client = StremioAddonClient(addons=fake_addons)
        fake_resp = {
            "streams": [
                {"name": "4K", "title": "Movie.2160p.mkv · 6.2 GB", "url": "https://cdn.example.com/4k.mkv"},
                {"name": "1080 HLS", "title": "Movie 1080p", "url": "https://cdn.example.com/1080.m3u8"},
                {"name": "720 HLS", "title": "Movie 720p", "url": "https://cdn.example.com/720.m3u8"},
                {"name": "720 MP4", "title": "Movie.720p.H264.mp4 · 0.9 GB", "url": "https://cdn.example.com/720.mp4"},
                {"name": "1080 MP4", "title": "Movie.1080p.H264.mp4 · 1.8 GB", "url": "https://cdn.example.com/1080.mp4"},
                {"name": "Remux", "title": "Movie.2160p.mkv · 18.0 GB", "url": "https://cdn.example.com/remux.mkv"},
            ]
        }
        with patch("stremio_addon_client._fetch_json", return_value=fake_resp):
            streams = client.list_streams("tt12042730", source="a1")["streams"]
        self.assertEqual(
            [s["url"] for s in streams],
            [
                "https://cdn.example.com/720.mp4",
                "https://cdn.example.com/1080.mp4",
                "https://cdn.example.com/4k.mkv",
                "https://cdn.example.com/720.m3u8",
                "https://cdn.example.com/1080.m3u8",
                "https://cdn.example.com/remux.mkv",
            ],
        )

    def test_list_streams_prefers_compact_h264_mp4_over_oversized_remux(self) -> None:
        fake_addons = (
            {"id": "a1", "name": "TestAddon", "base_url": "http://addon.local", "kind": "stream"},
        )
        client = StremioAddonClient(addons=fake_addons)
        fake_resp = {
            "streams": [
                {
                    "name": "Remux",
                    "title": "Movie.mkv · 19.7 GB",
                    "url": "https://cdn.example.com/remux.mkv",
                },
                {
                    "name": "HLS",
                    "title": "Movie HLS",
                    "url": "https://cdn.example.com/master.m3u8",
                },
                {
                    "name": "MP4",
                    "title": "Movie.1080p.H264.mp4 · 1.8 GB",
                    "url": "https://cdn.example.com/movie.mp4",
                },
            ]
        }
        with patch("stremio_addon_client._fetch_json", return_value=fake_resp):
            payload = client.list_streams("tt0864835", source="a1")

        streams = payload["streams"]
        self.assertEqual(len(streams), 3)
        self.assertEqual(streams[0]["url"], "https://cdn.example.com/movie.mp4")
        self.assertFalse(streams[0]["oversized"])
        self.assertTrue(streams[-1]["oversized"])

    def test_search_catalog_imdb_lookup(self) -> None:
        client = StremioAddonClient()
        fake_meta = {
            "meta": {
                "id": "tt0864835",
                "name": "Mr. Peabody & Sherman",
                "releaseInfo": "2014",
                "poster": "https://example.com/p.jpg",
            }
        }
        with patch("stremio_addon_client._fetch_json", return_value=fake_meta):
            items = client.search_catalog("tt0864835")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["name"], "Mr. Peabody & Sherman")

    def test_get_media_metadata_enriches_tmdb_cast_and_gender(self) -> None:
        client = StremioAddonClient(tmdb_api_key="test_tmdb_key")

        def _fake_fetch(url: str, timeout: float = 7.0):
            if "v3-cinemeta.strem.io" in url:
                return {
                    "meta": {
                        "id": "tt12042730",
                        "name": "Project Hail Mary",
                        "year": "2026",
                        "runtime": "157 min",
                        "genres": ["Adventure", "Sci-Fi"],
                        "moviedb_id": 687163,
                        "poster": "https://example.com/poster.jpg",
                        "cast": ["Ryan Gosling", "Sandra Hüller"],
                    }
                }
            if "/movie/687163/credits" in url:
                return {
                    "cast": [
                        {"name": "Ryan Gosling", "character": "Ryland Grace", "gender": 2, "order": 0, "profile_path": "/rg.jpg"},
                        {"name": "Sandra Hüller", "character": "Eva Stratt", "gender": 1, "order": 1, "profile_path": "/sh.jpg"},
                    ]
                }
            return {}

        with patch("stremio_addon_client._fetch_json", side_effect=_fake_fetch):
            meta = client.get_media_metadata("tt12042730", "movie")
        self.assertEqual(meta["suggested_voice_profile"], "human")
        self.assertEqual(meta["runtime"], "157 min")
        self.assertEqual(len(meta["cast"]), 2)
        self.assertEqual(meta["cast"][0]["character"], "Ryland Grace")
        self.assertEqual(meta["cast"][0]["gender"], "male")
        self.assertEqual(meta["cast"][0]["suggested_archetype"], "male_adult")
        self.assertEqual(meta["cast"][1]["gender"], "female")
        self.assertEqual(meta["cast"][1]["suggested_archetype"], "female_warrior")


if __name__ == "__main__":
    unittest.main()
