"""Unit tests for media stream selection, URL resume caching, and cast_plan disk caching."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from media_utils import (
    _download_manifest_stream,
    _prefer_local_mediaflow,
    cleanup_stale_files,
    download_with_resume,
    is_complete_media_file,
    probe_remote_headers,
    select_audio_map,
)
from srt_utils import SubtitleCue
from vps_run_colab import (
    _cached_source_path,
    load_or_build_cast_plan,
    plan_dub_shards,
    run_colab,
    run_colab_stream,
    upload_file_chunked,
)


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

    def test_is_complete_media_file_and_cache_reuse_skips_curl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            f = Path(tmp_str) / "movie.mp4"
            f.write_bytes(b"0" * 2048)

            with patch("media_utils.subprocess.check_output", return_value="120.5\n"):
                self.assertTrue(is_complete_media_file(f, expected_bytes=2048))
                self.assertFalse(is_complete_media_file(f, expected_bytes=4096))
                self.assertTrue(is_complete_media_file(f, expected_bytes=2100, min_ratio=0.95))

            with (
                patch("media_utils.probe_redirect_manifest", return_value=None),
                patch("media_utils.probe_remote_headers", return_value=(2048, False)),
                patch("media_utils.is_complete_media_file", return_value=True),
                patch("media_utils.subprocess.run") as mocked_run,
            ):
                got = download_with_resume("http://127.0.0.1:7220/dl/movie.mp4", f)
                self.assertEqual(got, f)
                mocked_run.assert_not_called()

            with (
                patch("media_utils.probe_redirect_manifest", return_value="https://hls.cdn.net/stream.m3u8?sign=1"),
                patch("media_utils.is_complete_media_file", return_value=False),
                patch("media_utils._download_manifest_stream", return_value=f) as mocked_hls,
            ):
                got = download_with_resume("https://pengu.uk/play/xyz", f)
                self.assertEqual(got, f)
                mocked_hls.assert_called_once_with("https://hls.cdn.net/stream.m3u8?sign=1", f)

    def test_upload_file_chunked_splits_and_assembles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            src = tmp / "big.m4a"
            src.write_bytes(b"abcde" * 5)  # 25 bytes
            cmds: list[list[str]] = []

            def fake_run(_bin, args, stdin_text=None, env=None):
                cmds.append(args)

            with patch("vps_run_colab.run_colab", side_effect=fake_run):
                upload_file_chunked("colab", "s1", src, "/content/autodub/big.m4a", tmp, chunk_bytes=10)

            upload_cmds = [c for c in cmds if c[0] == "upload"]
            exec_cmds = [c for c in cmds if c[0] == "exec"]
            self.assertEqual(len(upload_cmds), 3)
            self.assertEqual(len(exec_cmds), 2)

    def test_download_with_resume_routes_manifest_to_manifest_downloader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            dest = Path(tmp_str) / "stream.mp4"
            with (
                patch("media_utils.is_complete_media_file", return_value=False),
                patch("media_utils._download_manifest_stream", return_value=dest) as mocked_dl,
            ):
                got = download_with_resume("https://cdn.example.com/hls/manifest.m3u8", dest)
                self.assertEqual(got, dest)
                mocked_dl.assert_called_once()

    def test_plan_dub_shards_splits_large_movies_and_rewrites_tts_progress(self) -> None:
        small_cues = [{"index": i + 1, "start_ms": i * 2000, "end_ms": i * 2000 + 1000, "text": "a"} for i in range(400)]
        self.assertEqual(len(plan_dub_shards(small_cues, total_duration_ms=900_000)), 1)

        big_cues = [
            {"index": i + 1, "start_ms": i * 5000, "end_ms": i * 5000 + 2500, "text": f"line {i}"}
            for i in range(1665)
        ]
        shards = plan_dub_shards(big_cues, total_duration_ms=9_000_000, max_cues_per_shard=500)
        self.assertEqual(len(shards), 4)
        self.assertEqual(shards[0]["cue_start"], 0)
        self.assertEqual(shards[0]["start_ms"], 0)
        self.assertEqual(shards[-1]["cue_end"], 1665)
        self.assertEqual(shards[-1]["end_ms"], 9_000_000)
        for a, b in zip(shards, shards[1:]):
            self.assertEqual(a["cue_end"], b["cue_start"])
            self.assertEqual(a["end_ms"], b["start_ms"])

        ep_cues = [
            {"index": i + 1, "start_ms": i * 6000, "end_ms": i * 6000 + 2500, "text": f"ep {i}"}
            for i in range(572)
        ]
        ep_shards = plan_dub_shards(ep_cues, total_duration_ms=3_600_000)
        self.assertEqual(len(ep_shards), 2)
        self.assertEqual(ep_shards[0]["cue_start"], 0)
        self.assertEqual(ep_shards[-1]["cue_end"], 572)

        class _FakeProc:
            def __init__(self) -> None:
                import io

                self.stdin = io.StringIO()
                self.stdout = io.StringIO("[tts] Synthesized 25/416 cues (1.0m elapsed)\n")

            def wait(self) -> int:
                return 0

        import contextlib, io as _io

        buf = _io.StringIO()
        with (
            patch("vps_run_colab.subprocess.Popen", return_value=_FakeProc()),
            contextlib.redirect_stdout(buf),
        ):
            run_colab_stream(
                "colab",
                ["exec", "-s", "s2"],
                stdin_text="print(1)",
                cue_offset=416,
                global_total_cues=1665,
            )
        self.assertIn("[tts] Synthesized 441/1665 cues", buf.getvalue())

    def test_run_colab_reaps_hung_connection_lost_and_retries(self) -> None:
        import contextlib, io as _io

        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "calls.txt"
            py_script = (
                "import pathlib, sys, time\n"
                f"p = pathlib.Path({str(marker)!r})\n"
                "n = len(p.read_text().splitlines()) if p.exists() else 0\n"
                "p.write_text(('x\\n' * (n + 1)))\n"
                "if n == 0:\n"
                "    print('RuntimeError: Connection was lost.', flush=True)\n"
                "    time.sleep(30)\n"
                "print('ok', flush=True)\n"
            )
            buf = _io.StringIO()
            t0 = time.monotonic()
            with contextlib.redirect_stdout(buf):
                run_colab(
                    sys.executable,
                    ["-c", py_script],
                    timeout=10.0,
                    retries=2,
                    retry_delay_s=0.0,
                    lost_grace_s=0.05,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 5.0)
            self.assertEqual(len(marker.read_text().splitlines()), 2)
            self.assertIn("Retrying transient failure", buf.getvalue())
            self.assertIn("ok", buf.getvalue())

    def test_manifest_downloader_uses_32_threads_and_local_mediaflow(self) -> None:
        url = "https://mediaflow.sudolocal.qzz.io/proxy/mpd/manifest.m3u8?d=http%3A%2F%2F127.0.0.1%3A7195%2Fmpd-proxy"
        with patch("media_utils.socket.create_connection") as mocked_sock:
            mocked_sock.return_value.__enter__.return_value = object()
            self.assertEqual(
                _prefer_local_mediaflow(url),
                "http://127.0.0.1:8888/proxy/mpd/manifest.m3u8?d=http%3A%2F%2F127.0.0.1%3A7195%2Fmpd-proxy",
            )
        with patch("media_utils.socket.create_connection", side_effect=OSError("down")):
            self.assertEqual(_prefer_local_mediaflow(url), url)

        captured_cmds: list[list[str]] = []
        with tempfile.TemporaryDirectory() as tmp_str:
            dest = Path(tmp_str) / "out.mp4"

            def _fake_run(cmd, **_kw):
                captured_cmds.append(cmd)
                save_dir = Path(cmd[cmd.index("--save-dir") + 1])
                (save_dir / "stream.mp4").write_bytes(b"mp4data")

                class _R:
                    returncode = 0

                return _R()

            with (
                patch("media_utils._find_tool", side_effect=lambda name, _fb: f"/bin/{name}"),
                patch("media_utils._prefer_local_mediaflow", return_value="http://127.0.0.1:8888/proxy/mpd/manifest.m3u8"),
                patch("media_utils.subprocess.run", side_effect=_fake_run),
            ):
                _download_manifest_stream(url, dest)
                self.assertEqual(dest.read_bytes(), b"mp4data")
        cmd = captured_cmds[0]
        self.assertEqual(cmd[cmd.index("--thread-count") + 1], "32")
        self.assertNotIn("--concurrent-download", cmd)
        self.assertEqual(cmd[cmd.index("--check-segments-count") + 1], "false")
        self.assertEqual(cmd[1], "http://127.0.0.1:8888/proxy/mpd/manifest.m3u8")

        # Simulate N_m3u8DL-RE failing and yt-dlp exiting non-zero on 1 tail fragment after merging valid MP4
        with tempfile.TemporaryDirectory() as tmp_str:
            dest2 = Path(tmp_str) / "yt_kept.mp4"

            def _fake_fallback(cmd, **_kw):
                class _R:
                    returncode = 1

                if "N_m3u8DL-RE" in cmd[0]:
                    return _R()
                out_pat = Path(cmd[cmd.index("-o") + 1])
                (out_pat.parent / "yt_stream.mp4").write_bytes(b"validmerged")
                return _R()

            with (
                patch("media_utils._find_tool", side_effect=lambda name, _fb: f"/bin/{name}"),
                patch("media_utils.subprocess.run", side_effect=_fake_fallback),
                patch("media_utils.is_complete_media_file", return_value=True),
                patch("media_utils.run_cmd") as mocked_ffmpeg,
            ):
                _download_manifest_stream(url, dest2)
                self.assertEqual(dest2.read_bytes(), b"validmerged")
                mocked_ffmpeg.assert_not_called()

    def test_probe_remote_headers_fails_on_429_and_download_preserves_cached_media(self) -> None:
        captured_cmds: list[list[str]] = []

        def _fail_429(cmd, **_kwargs):
            captured_cmds.append(list(cmd))
            raise subprocess.CalledProcessError(22, cmd)

        with patch("media_utils.subprocess.check_output", side_effect=_fail_429):
            self.assertEqual(probe_remote_headers("https://worker.example/d/1"), (None, False))
        self.assertIn("-fsSIL", captured_cmds[0])

        with patch(
            "media_utils.subprocess.check_output",
            return_value="HTTP/2 429\r\ncontent-length: 17\r\n\r\n",
        ):
            self.assertEqual(probe_remote_headers("https://worker.example/d/1"), (None, False))

        with tempfile.TemporaryDirectory() as tmp_str:
            cached = Path(tmp_str) / "src_cached.media"
            cached.write_bytes(b"x" * (1024 * 1024 + 64))
            aria2_sidecar = cached.with_name(cached.name + ".aria2")
            aria2_sidecar.write_bytes(b"partial")

            with patch("media_utils.subprocess.check_output", return_value="7533.6\n"):
                self.assertFalse(is_complete_media_file(cached))
                aria2_sidecar.unlink()
                self.assertTrue(is_complete_media_file(cached))

            with (
                patch("media_utils.probe_redirect_manifest", return_value=None),
                patch("media_utils.probe_remote_headers", return_value=(None, False)),
                patch("media_utils.subprocess.check_output", return_value="7533.6\n"),
                patch("media_utils.subprocess.run") as mocked_run,
            ):
                got = download_with_resume("https://worker.example/d/1", cached)
                self.assertEqual(got, cached)
                self.assertTrue(cached.is_file())
                mocked_run.assert_not_called()

    def test_prepare_mux_subtitles_from_autosub_and_warped_map(self) -> None:
        from vps_run_colab import prepare_mux_subtitles

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            km_srt = tmp / "km.srt"
            km_srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,000\nសួស្តី\n\n"
                "2\n00:00:10,000 --> 00:00:12,000\nលាហើយ\n",
                encoding="utf-8",
            )

            fake_map = {
                (1000, 3000): "Hello",
                (10000, 12000): "Goodbye",
            }
            with patch("vps_run_colab.AutosubClient.export_source_cue_map", return_value=fake_map):
                km_out, orig_out, lang = prepare_mux_subtitles(
                    srt_local=km_srt,
                    tmp_dir=tmp,
                    max_seconds=5.0,
                    autosub_key="key123",
                    autosub_src_lang="eng",
                )
            self.assertIsNotNone(km_out)
            self.assertIsNotNone(orig_out)
            assert km_out is not None and orig_out is not None
            self.assertEqual(lang, "eng")
            self.assertIn("សួស្តី", km_out.read_text(encoding="utf-8"))
            self.assertNotIn("លាហើយ", km_out.read_text(encoding="utf-8"))
            self.assertIn("Hello", orig_out.read_text(encoding="utf-8"))
            self.assertNotIn("Goodbye", orig_out.read_text(encoding="utf-8"))

            # warped_source_cue_map overrides AutosubClient lookup
            with patch("vps_run_colab.AutosubClient.export_source_cue_map") as mocked_exp:
                _, orig_out2, lang2 = prepare_mux_subtitles(
                    srt_local=km_srt,
                    tmp_dir=tmp,
                    warped_source_cue_map={(2000, 4000): "Warped line"},
                    autosub_key="key123",
                    autosub_src_lang="und",
                )
            mocked_exp.assert_not_called()
            assert orig_out2 is not None
            self.assertIn("Warped line", orig_out2.read_text(encoding="utf-8"))
            self.assertEqual(lang2, "eng")


if __name__ == "__main__":
    unittest.main()
