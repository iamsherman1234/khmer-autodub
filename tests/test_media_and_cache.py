"""Unit tests for media stream selection, URL resume caching, and cast_plan disk caching."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from media_utils import cleanup_stale_files, select_audio_map
from srt_utils import SubtitleCue
from vps_run_colab import _cached_source_path, load_or_build_cast_plan


class TestMediaAndCache(unittest.TestCase):
    def test_select_audio_map_prefers_matching_language(self) -> None:
        fake_ffprobe = json.dumps(
            {
                "streams": [
                    {"index": 1, "tags": {"language": "hin"}},
                    {"index": 2, "tags": {"language": "eng"}},
                ]
            }
        )
        with patch("media_utils.subprocess.check_output", return_value=fake_ffprobe):
            self.assertEqual(select_audio_map("movie.mkv", "eng"), "0:2")
            self.assertEqual(select_audio_map("movie.mkv", "jpn"), "0:a:0")

    def test_cached_source_path_ignores_signed_query_params(self) -> None:
        u1 = "https://cdn.example.com/hub/movie.mkv?X-Amz-Date=20261213T150727Z&X-Amz-Signature=aaa"
        u2 = "https://cdn.example.com/hub/movie.mkv?X-Amz-Date=20261213T230000Z&X-Amz-Signature=bbb"
        tmp = Path("/tmp/cache")
        self.assertEqual(_cached_source_path(u1, tmp), _cached_source_path(u2, tmp))
        self.assertEqual(_cached_source_path(u1, tmp).suffix, ".mkv")

    def test_load_or_build_cast_plan_reuses_disk_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            srt = tmp / "movie.srt"
            srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nសួស្តី\n", encoding="utf-8")
            cache_dir = tmp / "cache"
            out1 = tmp / "plan1.json"
            out2 = tmp / "plan2.json"

            fake_tag_result = (
                [SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="សួស្តី")],
                ["Peabody"],
                {"Peabody": "male_adult"},
                ["normal"],
            )
            with patch("vps_run_colab.tag_cues_with_llm", return_value=fake_tag_result) as mocked:
                load_or_build_cast_plan(srt, "Movie", None, cache_dir, out1)
                self.assertEqual(mocked.call_count, 1)
                load_or_build_cast_plan(srt, "Movie", None, cache_dir, out2)
                self.assertEqual(mocked.call_count, 1)

            self.assertEqual(
                json.loads(out1.read_text(encoding="utf-8")),
                json.loads(out2.read_text(encoding="utf-8")),
            )

    def test_cleanup_stale_files_keeps_cast_plans_and_fresh_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cache = tmp / "cache"
            jobs = tmp / "jobs"
            cache.mkdir()
            jobs.mkdir()

            stale_src = cache / "src_old.mp4"
            fresh_src = cache / "src_fresh.mp4"
            cast_plan = cache / "cast_keep.json"
            stale_compact = jobs / ".compact_old.mp4"
            active_out = jobs / "movie_out.mp4"

            for p in (stale_src, fresh_src, cast_plan, stale_compact, active_out):
                p.write_text("x", encoding="utf-8")

            now = 1_800_000_000.0
            os.utime(stale_src, (now - 30 * 3600, now - 30 * 3600))
            os.utime(cast_plan, (now - 30 * 3600, now - 30 * 3600))
            os.utime(stale_compact, (now - 8 * 3600, now - 8 * 3600))
            os.utime(fresh_src, (now - 3600, now - 3600))
            os.utime(active_out, (now - 3600, now - 3600))

            removed = cleanup_stale_files(cache, jobs, max_age_hours=24, now=now)
            self.assertEqual(removed, 2)
            self.assertFalse(stale_src.exists())
            self.assertFalse(stale_compact.exists())
            self.assertTrue(fresh_src.exists())
            self.assertTrue(cast_plan.exists())
            self.assertTrue(active_out.exists())


if __name__ == "__main__":
    unittest.main()
