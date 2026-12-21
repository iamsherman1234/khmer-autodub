"""Unit tests for StremioResourceBuilder (catalog, meta, stream, subtitles)."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from job_store import JobStore
from stremio_resources import STREMIO_MANIFEST, StremioResourceBuilder


class _StubAutosub:
    def list_cache(self, query: str = "") -> list[dict]:
        if "tt0864835" in query:
            return [{"cache_key": "extra_khm", "media_id": "tt0864835", "media_title": "Peabody"}]
        return []


class TestStremioResources(unittest.TestCase):
    def test_manifest_declares_all_resources_and_catalogs(self) -> None:
        self.assertEqual(STREMIO_MANIFEST["resources"], ["catalog", "meta", "stream", "subtitles"])
        self.assertEqual(len(STREMIO_MANIFEST["catalogs"]), 2)
        self.assertIn("tmdb:", STREMIO_MANIFEST["idPrefixes"])

    def test_catalog_meta_stream_and_subtitles_for_movie_and_series(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db")
            m_job = store.enqueue(
                title="Mr. Peabody & Sherman",
                media_id="tt0864835",
                autosub_key="k_peabody",
                video_url="http://example.com/p.mp4",
            )
            store.update(
                m_job["id"],
                state="COMPLETED",
                pixeldrain_id="AbCd12",
                pixeldrain_url="https://pixeldrain.com/u/AbCd12",
                pixeldrain_direct="https://pixeldrain.com/api/file/AbCd12",
                cast_map={"Peabody": "male_adult", "Sherman": "male_boy"},
            )

            s_job = store.enqueue(
                title="Sample Series",
                media_id="tt0944947:1:2",
                autosub_key="k_ep2",
                video_url="http://example.com/s.mp4",
            )
            store.update(
                s_job["id"],
                state="COMPLETED",
                pixeldrain_id="EfGh34",
                pixeldrain_url="https://pixeldrain.com/u/EfGh34",
                pixeldrain_direct="https://pixeldrain.com/api/file/EfGh34",
            )

            builder = StremioResourceBuilder(store=store, autosub=_StubAutosub())  # type: ignore[arg-type]
            with patch.object(
                builder,
                "_fetch_cinemeta",
                return_value={"poster": "https://img.example/p.jpg", "description": "Time travel"},
            ):
                m_cat = builder.build_catalog("movie", "khmer-autodub", "search=Peabody")
                self.assertEqual(len(m_cat["metas"]), 1)
                self.assertEqual(m_cat["metas"][0]["poster"], "https://img.example/p.jpg")

                s_cat = builder.build_catalog("series", "khmer-autodub-series")
                self.assertEqual(len(s_cat["metas"]), 1)
                self.assertEqual(s_cat["metas"][0]["id"], "tt0944947")

                s_meta = builder.build_meta("series", "tt0944947")
                self.assertIsNotNone(s_meta)
                self.assertEqual(s_meta["meta"]["videos"][0]["season"], 1)
                self.assertEqual(s_meta["meta"]["videos"][0]["episode"], 2)
                self.assertTrue(s_meta["meta"]["videos"][0]["released"].endswith("Z"))

            # TMDB series: catalog, meta (with correct season/episode parsing + sorting), and stream
            t_ep2 = store.enqueue(
                title="3 Body Problem",
                media_id="tmdb:108545:1:2",
                autosub_key="k_tbp2",
                video_url="http://example.com/t2.mp4",
            )
            store.update(
                t_ep2["id"],
                state="COMPLETED",
                pixeldrain_id="TbpEp2",
                pixeldrain_url="https://pixeldrain.com/u/TbpEp2",
                pixeldrain_direct="https://pixeldrain.com/api/file/TbpEp2",
            )
            t_ep1 = store.enqueue(
                title="3 Body Problem",
                media_id="tmdb:108545:1:1",
                autosub_key="k_tbp1",
                video_url="http://example.com/t1.mp4",
            )
            store.update(
                t_ep1["id"],
                state="COMPLETED",
                pixeldrain_id="TbpEp1",
                pixeldrain_url="https://pixeldrain.com/u/TbpEp1",
                pixeldrain_direct="https://pixeldrain.com/api/file/TbpEp1",
            )
            t_meta = builder.build_meta("series", "tmdb:108545")
            self.assertIsNotNone(t_meta)
            self.assertEqual(t_meta["meta"]["id"], "tmdb:108545")
            self.assertEqual(
                [(v["id"], v["season"], v["episode"]) for v in t_meta["meta"]["videos"]],
                [("tmdb:108545:1:1", 1, 1), ("tmdb:108545:1:2", 1, 2)],
            )

            st = builder.build_streams("movie", "tt0864835", "https://autodub.sudolocal.qzz.io")
            self.assertEqual(len(st["streams"]), 3)
            self.assertIn(
                "https://autodub.sudolocal.qzz.io/pixeldrain/gamedrive/AbCd12/",
                st["streams"][0]["url"],
            )
            self.assertIn(
                "https://autodub.sudolocal.qzz.io/pixeldrain/direct/AbCd12/",
                st["streams"][1]["url"],
            )
            self.assertEqual(
                st["streams"][2]["url"],
                "https://cdn.pixeldrain.eu.cc/AbCd12",
            )
            self.assertEqual(
                st["streams"][0]["subtitles"][0]["url"],
                "https://autodub.sudolocal.qzz.io/subtitles/track/k_peabody.vtt",
            )

            subs = builder.build_subtitles("movie", "tt0864835", "https://autodub.sudolocal.qzz.io")
            urls = [t["url"] for t in subs["subtitles"]]
            self.assertIn("https://autodub.sudolocal.qzz.io/subtitles/track/k_peabody.vtt", urls)
            self.assertIn("https://autodub.sudolocal.qzz.io/subtitles/track/extra_khm.vtt", urls)


if __name__ == "__main__":
    unittest.main()
