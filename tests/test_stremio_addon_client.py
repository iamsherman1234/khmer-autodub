"""Unit tests for Stremio addon URL normalization, size parsing, catalog, and stream sorting."""

import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stremio_addon_client import (
    StremioAddonClient,
    load_configured_addons,
    normalize_addon_base,
    parse_character_age,
    parse_resolution_p,
    parse_size_gb,
    split_media_base_and_episode,
    suggest_archetype_for_credit,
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

    def test_load_configured_addons_and_behavior_hints_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_env = Path(tmp) / "empty.env"
            empty_env.write_text("", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                only_default = load_configured_addons(empty_env)
                self.assertEqual([a["id"] for a in only_default], ["111477", "flystream", "mkvbase", "arrowtv"])
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                'PENGU_ADDON_URL=https://pengu.uk/%7B%22auth_token%22%3A%22tok%22%7D/manifest.json\n'
                'EXTRA_STREAM_ADDONS_JSON=[{"id":"extra1","name":"Extra One","url":"https://ex.local/manifest.json"}]\n',
                encoding="utf-8",
            )
            with patch.dict("os.environ", {}, clear=True):
                addons = load_configured_addons(env_file)
                ids = [a["id"] for a in addons]
                self.assertIn("pengu", ids)
                self.assertIn("extra1", ids)
                pengu = next(a for a in addons if a["id"] == "pengu")
                self.assertEqual(
                    pengu["base_url"],
                    "https://pengu.uk/%7B%22auth_token%22%3A%22tok%22%7D",
                )

        client = StremioAddonClient(
            addons=({"id": "pengu", "name": "PenguPlay", "base_url": "https://pengu.local", "kind": "stream"},)
        )
        fake_resp = {
            "streams": [
                {"name": "donate", "externalUrl": "https://pengu.uk/donate"},
                {
                    "name": "2Peckle 1080p",
                    "description": "WEB-DL HEVC",
                    "url": "https://pengu.uk/play/abc123",
                    "behaviorHints": {
                        "videoSize": 2336227328,
                        "filename": "Movie.2026.2160p.WEB-DL.H.265.mkv|^|1080pHLSWEB-DLHEVC",
                    },
                },
            ]
        }
        with patch("stremio_addon_client._fetch_json", return_value=fake_resp):
            streams = client.list_streams("tt28535715", source="pengu")["streams"]
        self.assertEqual(len(streams), 1)
        self.assertEqual(streams[0]["size_gb"], 2.18)
        self.assertEqual(streams[0]["resolution_p"], 1080)
        self.assertTrue(streams[0]["is_hevc"])
        self.assertTrue(streams[0]["is_hls"])

    def test_tmdb_movie_and_series_metadata_resolution(self) -> None:
        self.assertEqual(split_media_base_and_episode("tmdb:1003596"), ("tmdb:1003596", False))
        self.assertEqual(split_media_base_and_episode("tmdb:106379:1:2"), ("tmdb:106379", True))
        self.assertEqual(split_media_base_and_episode("tt13016388:1:1"), ("tt13016388", True))

        client = StremioAddonClient(
            addons=({"id": "arrowtv", "name": "ArrowTV", "base_url": "http://arrowtv.local", "kind": "catalog+stream"},),
            tmdb_api_key="test_tmdb_key",
        )

        def _fake_fetch(url: str, timeout: float = 7.0):
            if "arrowtv.local/meta/movie/tmdb%3A1003596.json" in url:
                return {"meta": {"id": "tmdb:1003596", "imdb_id": "tt21357150", "name": "Avengers: Doomsday"}}
            if "/movie/1003596" in url and "append_to_response=credits" in url:
                return {
                    "id": 1003596,
                    "title": "Avengers: Doomsday",
                    "release_date": "2026-12-18",
                    "runtime": 150,
                    "genres": [{"name": "Science Fiction"}, {"name": "Action"}],
                    "external_ids": {"imdb_id": "tt21357150"},
                    "credits": {
                        "cast": [
                            {"name": "Robert Downey Jr.", "character": "Doctor Doom", "gender": 2, "order": 0},
                        ]
                    },
                }
            if "arrowtv.local/meta/series/tmdb%3A106379.json" in url:
                return {"meta": {}}
            if "/tv/106379" in url and "append_to_response=credits" in url:
                return {
                    "id": 106379,
                    "name": "Fallout",
                    "first_air_date": "2024-04-10",
                    "episode_run_time": [58],
                    "genres": [{"name": "Sci-Fi & Fantasy"}],
                    "external_ids": {"imdb_id": "tt12637874"},
                    "credits": {
                        "cast": [
                            {"name": "Ella Purnell", "character": "Lucy MacLean", "gender": 1, "order": 0},
                        ]
                    },
                }
            return {}

        with patch("stremio_addon_client._fetch_json", side_effect=_fake_fetch):
            movie_meta = client.get_media_metadata("tmdb:1003596", "movie")
            series_meta = client.get_media_metadata("tmdb:106379:1:1", "series")

        self.assertEqual(movie_meta["id"], "tmdb:1003596")
        self.assertEqual(movie_meta["type"], "movie")
        self.assertEqual(movie_meta["imdb_id"], "tt21357150")
        self.assertEqual(movie_meta["title"], "Avengers: Doomsday")
        self.assertEqual(movie_meta["cast"][0]["character"], "Doctor Doom")

        self.assertEqual(series_meta["id"], "tmdb:106379")
        self.assertEqual(series_meta["type"], "series")
        self.assertEqual(series_meta["imdb_id"], "tt12637874")
        self.assertEqual(series_meta["title"], "Fallout")
        self.assertEqual(series_meta["cast"][0]["actor"], "Ella Purnell")

    def test_tmdb_person_age_enrichment_and_age_aware_archetype(self) -> None:
        client = StremioAddonClient(tmdb_api_key="test_tmdb_key")

        def _fake_fetch(url: str, timeout: float = 7.0):
            if "v3-cinemeta.strem.io" in url:
                return {
                    "meta": {
                        "id": "tt6262770",
                        "name": "Tenzing",
                        "year": "2026",
                        "moviedb_id": 999111,
                    }
                }
            if "/movie/999111/credits" in url:
                return {
                    "cast": [
                        {"id": 101, "name": "Kid Actor", "character": "Little Climber", "gender": 2, "order": 0},
                        {"id": 102, "name": "Young Actress", "character": "Daughter", "gender": 1, "order": 1},
                        {"id": 103, "name": "Teen Actor", "character": "Apprentice", "gender": 2, "order": 2},
                        {"id": 104, "name": "Senior Actor", "character": "Village Head", "gender": 2, "order": 3},
                        {"id": 105, "name": "Elder Actress", "character": "Queen Mother", "gender": 1, "order": 4},
                    ]
                }
            if "/person/101" in url:
                return {"id": 101, "birthday": "2015-03-10", "gender": 2}
            if "/person/102" in url:
                return {"id": 102, "birthday": "2005-08-19", "gender": 1}
            if "/person/103" in url:
                return {"id": 103, "birthday": "2005-01-12", "gender": 2}
            if "/person/104" in url:
                return {"id": 104, "birthday": "1959-04-02", "gender": 2}
            if "/person/105" in url:
                return {"id": 105, "birthday": "1956-11-21", "gender": 1}
            return {}

        with patch("stremio_addon_client._fetch_json", side_effect=_fake_fetch):
            meta = client.get_media_metadata("tt6262770", "movie")
        cast = meta["cast"]
        self.assertEqual([c["age"] for c in cast], [11, 21, 21, 67, 70])
        self.assertEqual(cast[0]["suggested_archetype"], "male_boy")
        self.assertEqual(cast[1]["suggested_archetype"], "female_soft")
        self.assertEqual(cast[2]["suggested_archetype"], "male_young")
        self.assertEqual(cast[3]["suggested_archetype"], "male_elder")
        self.assertEqual(cast[4]["suggested_archetype"], "female_mature")

        henderson = suggest_archetype_for_credit("female", "Jill Henderson", order=10, age=47)
        self.assertTrue(henderson.startswith("female_"))
        self.assertNotEqual(henderson, "female_child")
        self.assertEqual(parse_character_age("Boy Tenzing (9 Yrs)"), 9)
        self.assertEqual(parse_character_age("Young Dawa (19–25 Yrs)"), 22)
        self.assertEqual(
            suggest_archetype_for_credit("female", "Young Dawa (19–25 Yrs)", order=0, age=None),
            "female_young",
        )
        self.assertEqual(
            suggest_archetype_for_credit("female", "Young Dawa (19–25 Yrs)", order=1, age=None),
            "female_soft",
        )
        self.assertEqual(
            suggest_archetype_for_credit("female", "Young Dawa", order=0, age=None),
            "female_young",
        )
        self.assertEqual(
            suggest_archetype_for_credit("female", "Daughter", order=0, age=None),
            "female_child",
        )

    def test_hot_reloads_env_addons_when_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# PENGU_ADDON_URL=https://pengu.uk/%7B%22auth_token%22%3A%22tok%22%7D/manifest.json\n",
                encoding="utf-8",
            )
            with patch.dict("os.environ", {}, clear=True):
                client = StremioAddonClient(env_path=env_file)
                self.assertNotIn("pengu", [p["id"] for p in client.list_presets()])

                env_file.write_text(
                    "PENGU_ADDON_URL=https://pengu.uk/%7B%22auth_token%22%3A%22tok%22%7D/manifest.json\n",
                    encoding="utf-8",
                )
                self.assertIn("pengu", [p["id"] for p in client.list_presets()])
                self.assertIn("pengu", client.addons_by_id)

    def test_list_streams_retries_once_on_transient_503(self) -> None:
        client = StremioAddonClient(
            addons=({"id": "pengu", "name": "PenguPlay", "base_url": "https://pengu.local", "kind": "stream"},)
        )
        err_503 = urllib.error.HTTPError(
            url="https://pengu.local/stream/movie/tt0133093.json",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=None,
        )
        ok_resp = {
            "streams": [
                {"name": "2Peckle 1080p", "description": "WEB-DL", "url": "https://pengu.uk/play/ok123"}
            ]
        }
        with (
            patch("stremio_addon_client._fetch_json", side_effect=[err_503, ok_resp]) as mock_fetch,
            patch("stremio_addon_client.time.sleep") as mock_sleep,
        ):
            payload = client.list_streams("tt0133093", source="pengu")

        self.assertEqual(mock_fetch.call_count, 2)
        self.assertEqual(mock_fetch.call_args.kwargs.get("timeout"), 15.0)
        mock_sleep.assert_called_once_with(0.5)
        self.assertEqual(payload["errors"], [])
        self.assertEqual(len(payload["streams"]), 1)
        self.assertEqual(payload["streams"][0]["url"], "https://pengu.uk/play/ok123")

    def test_infer_person_gender_and_unknown_archetype(self) -> None:
        from stremio_addon_client import infer_person_gender, suggest_archetype_for_credit

        self.assertEqual(infer_person_gender("unknown", "Simon - Head Technician", "Lee Zarrett"), "male")
        self.assertEqual(infer_person_gender("unknown", "Steve", "Richard Foster-King"), "male")
        self.assertEqual(infer_person_gender("non-binary", "Lina", "Emma D'Arcy"), "female")
        self.assertEqual(infer_person_gender("unknown", "Mystery Entity", "Xyzzy Qwerty"), "unknown")
        self.assertEqual(suggest_archetype_for_credit("unknown", "Mystery Entity", 0), "")
        self.assertTrue(suggest_archetype_for_credit("unknown", "Simon - Head Technician", 0).startswith("male_"))
        self.assertTrue(suggest_archetype_for_credit("non-binary", "Lina", 0).startswith("female_"))


if __name__ == "__main__":
    unittest.main()
