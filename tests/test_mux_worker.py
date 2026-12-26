"""Unit tests for Smart Hybrid Muxing (media_utils staging, mux_worker, vps_run_colab)."""

import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))

import media_utils
import mux_worker
import vps_run_colab
from colab_pool import ColabPool, ColabProfile


class TestMuxStagingHelpers(unittest.TestCase):
    def test_needs_video_reencode_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            vid = td / "movie.media"
            vid.write_bytes(b"\x00" * 1024)
            aud = td / "dub.mka"
            aud.write_bytes(b"\x00" * 512)

            with patch("media_utils.probe_video_codec", return_value="h264"):
                need, reason = media_utils.needs_video_reencode(vid, td / "out.mp4", aud, max_bytes=10_000)
                self.assertFalse(need)
                self.assertIn("stream_copy:h264", reason)

            with patch("media_utils.probe_video_codec", return_value="hevc"):
                need_mp4, reason_mp4 = media_utils.needs_video_reencode(vid, td / "out.mp4", aud)
                self.assertTrue(need_mp4)
                self.assertEqual(reason_mp4, "mp4_codec:hevc")

                need_mkv, reason_mkv = media_utils.needs_video_reencode(vid, td / "out.mkv", aud)
                self.assertFalse(need_mkv)
                self.assertIn("stream_copy", reason_mkv)

                need_mka, reason_mka = media_utils.needs_video_reencode(vid, td / "out.mka", aud)
                self.assertFalse(need_mka)
                self.assertEqual(reason_mka, "audio_only")

            with patch("media_utils.probe_video_codec", return_value="h264"):
                need_big, reason_big = media_utils.needs_video_reencode(vid, td / "out.mp4", aud, max_bytes=1200)
                self.assertTrue(need_big)
                self.assertTrue(reason_big.startswith("exceeds_cap:"))

    def test_stage_token_validation_and_secret_creation(self) -> None:
        self.assertTrue(media_utils.is_valid_mux_stage_filename("src_1e10544d.media"))
        self.assertFalse(media_utils.is_valid_mux_stage_filename("../src_1e10544d.media"))
        self.assertFalse(media_utils.is_valid_mux_stage_filename("other_file.mp4"))
        self.assertFalse(media_utils.is_valid_mux_stage_filename("sub/src_1.mp4"))

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sec = media_utils.get_or_create_mux_stage_secret(cache_dir)
            self.assertGreaterEqual(len(sec), 32)
            self.assertEqual(media_utils.get_or_create_mux_stage_secret(cache_dir), sec)
            self.assertEqual(
                media_utils.get_or_create_mux_stage_secret(cache_dir, admin_token="my_admin_secret"),
                "my_admin_secret",
            )

            now = 1_700_000_000.0
            exp, sig = media_utils.sign_mux_stage_token("src_test.media", sec, ttl_seconds=600, now=now)
            self.assertTrue(media_utils.verify_mux_stage_token("src_test.media", str(exp), sig, sec, now=now + 100))
            self.assertFalse(media_utils.verify_mux_stage_token("src_test.media", str(exp), sig, sec, now=now + 601))
            self.assertFalse(media_utils.verify_mux_stage_token("src_other.media", str(exp), sig, sec, now=now))
            self.assertFalse(media_utils.verify_mux_stage_token("bad_name.media", str(exp), sig, sec, now=now))
            self.assertFalse(media_utils.verify_mux_stage_token("src_test.media", "notanint", sig, sec, now=now))

    def test_is_direct_public_media_url(self) -> None:
        self.assertTrue(media_utils.is_direct_public_media_url("https://fancy-snowflake.cfnv.workers.dev/d/abc123"))
        self.assertFalse(media_utils.is_direct_public_media_url("http://127.0.0.1:8888/proxy/stream?d=x"))
        self.assertFalse(media_utils.is_direct_public_media_url("http://localhost:7220/dl/test.mp4"))
        self.assertFalse(media_utils.is_direct_public_media_url("http://10.0.0.5/video.mp4"))
        self.assertFalse(media_utils.is_direct_public_media_url("https://cdn.example/master/playlist.m3u8"))
        self.assertFalse(media_utils.is_direct_public_media_url("https://cdn.example/dash/stream.mpd?t=1"))


class TestColabMuxWorker(unittest.TestCase):
    def test_parallel_range_download_assembles_exact_bytes(self) -> None:
        payload = bytes((i * 37) % 256 for i in range(150_000))

        class _RangeHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                hdr = self.headers.get("Range") or ""
                m = re.match(r"bytes=(\d+)-(\d*)", hdr)
                if m:
                    s = int(m.group(1))
                    e = int(m.group(2)) if m.group(2) else len(payload) - 1
                    chunk = payload[s : e + 1]
                    self.send_response(206)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "fetched.media"
                with patch("mux_worker.probe_duration_s", return_value=120.0):
                    out = mux_worker.download_source_video(
                        [f"http://127.0.0.1:{port}/api/mux-stage/src_demo.media?exp=9999999999&sig=abc"],
                        dest,
                        expected_size=len(payload),
                        chunk_bytes=40_000,
                        workers=4,
                    )
                self.assertEqual(out.read_bytes(), payload)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_encode_mux_mp4_nvenc_retry_and_libx264_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            vid = td / "in.mkv"
            vid.write_bytes(b"v")
            aud = td / "dub.mka"
            aud.write_bytes(b"a")
            out = td / "out.mp4"

            cmds: list[list[str]] = []

            def fake_run(cmd, dur_s, label):
                cmds.append(list(cmd))
                if "-hwaccel" in cmd:
                    raise RuntimeError("hwaccel decode unsupported")
                if "h264_nvenc" in cmd:
                    raise RuntimeError("nvenc busy")
                out.write_bytes(b"\x00" * 2048)

            with (
                patch("mux_worker.probe_nvenc_support", return_value=True),
                patch("mux_worker.probe_duration_s", return_value=10.0),
                patch("mux_worker._run_ffmpeg_mux", side_effect=fake_run),
            ):
                enc = mux_worker.encode_mux_mp4(vid, aud, out, prefer_nvenc=True)

            self.assertEqual(enc, "libx264")
            self.assertEqual(len(cmds), 3)
            self.assertIn("-hwaccel", cmds[0])
            self.assertIn("h264_nvenc", cmds[0])
            self.assertNotIn("-hwaccel", cmds[1])
            self.assertIn("h264_nvenc", cmds[1])
            self.assertIn("format=yuv420p", cmds[1])
            self.assertIn("libx264", cmds[2])

    def test_upload_pixeldrain_direct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "movie.mp4"
            mp4.write_bytes(b"mp4bytes")
            with patch(
                "mux_worker.subprocess.check_output",
                return_value='{"success": true, "id": "PDMUX77"}',
            ) as mock_co:
                info = mux_worker.upload_pixeldrain_direct(mp4, upload_name="Home_Alone.mp4", api_key="secret123")
            self.assertEqual(info["id"], "PDMUX77")
            self.assertEqual(info["url"], "https://pixeldrain.com/u/PDMUX77")
            self.assertEqual(info["cdn"], "https://cdn.pixeldrain.eu.cc/PDMUX77")
            curl_cmd = mock_co.call_args[0][0]
            self.assertTrue(any("filename=Home_Alone.mp4" in str(arg) for arg in curl_cmd))


class TestVpsColabMuxOrchestration(unittest.TestCase):
    def test_try_colab_gpu_mux_requests_free_t4_and_stops_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            pool_dir = td / "pool"
            cache_dir = td / "cache"
            cache_dir.mkdir()
            vid = cache_dir / "src_small.mkv"
            vid.write_bytes(b"\x00" * 1024)
            aud = td / "dub.mka"
            aud.write_bytes(b"\x00" * 512)
            out_local = td / "Home_Alone.mp4"

            pool = ColabPool(pool_dir=pool_dir)
            prof = ColabProfile(
                name="default",
                config_home=pool_dir / "default" / "config",
                data_home=pool_dir / "default" / "data",
                tier="free",
            )
            alloc_calls: list[dict] = []
            stop_calls: list[str] = []

            def fake_alloc(**kw):
                alloc_calls.append(kw)
                return prof

            def fake_dl(colab_bin, session, remote_p, local_p, tmp_dir, env=None):
                if remote_p.endswith("mux_result.json"):
                    Path(local_p).write_text(
                        json.dumps(
                            {
                                "encoder": "h264_nvenc",
                                "size_bytes": 4_200_000,
                                "pixeldrain": {
                                    "id": "NVENC99",
                                    "url": "https://pixeldrain.com/u/NVENC99",
                                    "cdn": "https://cdn.pixeldrain.eu.cc/NVENC99",
                                },
                            }
                        ),
                        encoding="utf-8",
                    )

            with (
                patch.object(pool, "allocate_session", side_effect=fake_alloc),
                patch("vps_run_colab.run_colab"),
                patch("vps_run_colab.upload_file_chunked"),
                patch("vps_run_colab.run_colab_stream"),
                patch("vps_run_colab.download_file_chunked", side_effect=fake_dl),
                patch("vps_run_colab._resolve_pixeldrain_api_key", return_value="pd_key_1"),
                patch(
                    "vps_run_colab.safe_stop_colab_session",
                    side_effect=lambda _cb, sess, _env, **_kw: stop_calls.append(sess),
                ),
            ):
                pd_info = vps_run_colab._try_colab_gpu_mux(
                    local_source_vid=vid,
                    raw_video_arg="https://cdn.example/movie.mkv",
                    dub_audio_path=aud,
                    out_local=out_local,
                    pool=pool,
                    colab_bin="colab",
                    session_base="job1",
                    colab_proxy="",
                    tmp_dir=td,
                    cache_dir=cache_dir,
                    upload_to_pixeldrain=True,
                )

            self.assertEqual(len(alloc_calls), 1)
            self.assertEqual(alloc_calls[0]["gpu"], "T4")
            self.assertEqual(stop_calls, ["job1_mux"])
            self.assertIsNotNone(pd_info)
            assert pd_info is not None
            self.assertEqual(pd_info["id"], "NVENC99")

    def test_build_colab_mux_video_urls_stages_cached_source_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cache_dir = td / "cache"
            cache_dir.mkdir()
            vid = cache_dir / "src_abcd1234.media"
            vid.write_bytes(b"\x00" * 2048)

            with (
                patch("vps_run_colab._probe_stage_url_ok", return_value=True),
                patch("vps_run_colab.probe_redirect_manifest", return_value=None),
                patch("vps_run_colab.read_env_value", return_value="tok_test"),
            ):
                urls, exp_size = vps_run_colab._build_colab_mux_video_urls(
                    vid,
                    "https://cdn.example/d/movie123",
                    cache_dir,
                )

            self.assertEqual(len(urls), 2)
            self.assertIn("/api/mux-stage/src_abcd1234.media?", urls[0])
            self.assertEqual(urls[1], "https://cdn.example/d/movie123")
            self.assertEqual(exp_size, 2048)

            # Without cached staging probe, falls back cleanly to public direct URL only
            with (
                patch("vps_run_colab._probe_stage_url_ok", return_value=False),
                patch("vps_run_colab.probe_redirect_manifest", return_value=None),
            ):
                urls_fb, exp_fb = vps_run_colab._build_colab_mux_video_urls(
                    vid,
                    "http://127.0.0.1:8888/proxy/local",
                    cache_dir,
                )
            self.assertEqual(urls_fb, [])
            self.assertIsNone(exp_fb)

    def test_compute_dub_cache_digest_and_cleanup_stale_dub_files(self) -> None:
        plan = {
            "speaker_to_archetype": {"Kevin": "male_boy", "Harry": "male_deep"},
            "locked_speakers": ["Kevin"],
        }
        d1 = vps_run_colab.compute_dub_cache_digest(
            vid_digest="abcd1234",
            cast_mode_tag="llm-cast",
            steps=8,
            bed_volume=1.3,
            separate=True,
            resolved_profile="human",
            global_total_cues=1245,
            plan_obj_full=plan,
        )
        d2 = vps_run_colab.compute_dub_cache_digest(
            vid_digest="abcd1234",
            cast_mode_tag="llm-cast",
            steps=8,
            bed_volume=1.3,
            separate=True,
            resolved_profile="human",
            global_total_cues=1245,
            plan_obj_full={
                "locked_speakers": ["Kevin"],
                "speaker_to_archetype": {"Harry": "male_deep", "Kevin": "male_boy"},
            },
        )
        d3 = vps_run_colab.compute_dub_cache_digest(
            vid_digest="abcd1234",
            cast_mode_tag="llm-cast",
            steps=6,
            bed_volume=1.3,
            separate=True,
            resolved_profile="human",
            global_total_cues=1245,
            plan_obj_full=plan,
        )
        self.assertEqual(len(d1), 12)
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir()
            old_dub = cache_dir / "dub_old123.mka"
            fresh_dub = cache_dir / "dub_fresh456.mka"
            old_dub.write_bytes(b"old")
            fresh_dub.write_bytes(b"fresh")
            now = time.time()
            os.utime(old_dub, (now - 30 * 3600, now - 30 * 3600))
            os.utime(fresh_dub, (now - 60, now - 60))

            removed = media_utils.cleanup_stale_files(cache_dir, max_age_hours=24, now=now)
            self.assertEqual(removed, 1)
            self.assertFalse(old_dub.exists())
            self.assertTrue(fresh_dub.exists())

    def test_real_ffmpeg_dual_audio_and_dual_subtitles_mp4_mkv_and_compaction(self) -> None:
        import shutil
        import subprocess

        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("ffmpeg/ffprobe not installed")

        def _probe_streams(path: Path) -> tuple[list[dict], list[dict]]:
            raw = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=index,codec_type,codec_name:stream_tags=language,title:stream_disposition=default",
                    "-of",
                    "json",
                    str(path),
                ],
                text=True,
            )
            streams = json.loads(raw)["streams"]
            auds = [s for s in streams if s["codec_type"] == "audio"]
            subs = [s for s in streams if s["codec_type"] == "subtitle"]
            return auds, subs

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src_mkv = td / "source.mkv"
            dub_mka = td / "dub.mka"
            km_srt = td / "khmer.srt"
            orig_srt = td / "orig.srt"
            orig_srt.write_text("1\n00:00:00,100 --> 00:00:01,500\nHello world\n", encoding="utf-8")
            km_srt.write_text("1\n00:00:00,100 --> 00:00:01,500\nសួស្តីពិភពលោក\n", encoding="utf-8")

            # Build source MKV with H.264 video + EAC3 English audio + embedded English SRT
            subprocess.check_call(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-i", str(orig_srt),
                    "-map", "0:v:0", "-map", "1:a:0", "-map", "2:0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "eac3", "-b:a", "192k", "-metadata:s:a:0", "language=eng",
                    "-c:s", "srt", "-metadata:s:s:0", "language=eng",
                    str(src_mkv),
                ]
            )
            subprocess.check_call(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
                    "-c:a", "aac", "-b:a", "128k",
                    str(dub_mka),
                ]
            )

            # 1) Local media_utils.mux_dubbed_media -> MP4 (eac3 transcoded to aac, dual audio + dual mov_text subs + compaction)
            out_mp4 = td / "out.mp4"
            media_utils.mux_dubbed_media(
                src_mkv,
                dub_mka,
                out_mp4,
                max_bytes=1,  # force compaction path to verify all tracks survive
                orig_audio_lang="eng",
                khmer_srt_path=km_srt,
                orig_srt_path=orig_srt,
                orig_sub_lang="eng",
            )
            auds, subs = _probe_streams(out_mp4)
            self.assertEqual(len(auds), 2)
            self.assertEqual(auds[0]["tags"]["language"], "khm")
            self.assertEqual(auds[0]["disposition"]["default"], 1)
            self.assertEqual(auds[1]["tags"]["language"], "eng")
            self.assertEqual(auds[1]["codec_name"], "aac")
            self.assertEqual(auds[1]["disposition"]["default"], 0)
            self.assertEqual(len(subs), 2)
            self.assertEqual(subs[0]["codec_name"], "mov_text")
            self.assertEqual(subs[0]["tags"]["language"], "khm")
            self.assertEqual(subs[0]["disposition"]["default"], 1)
            self.assertEqual(subs[1]["codec_name"], "mov_text")
            self.assertEqual(subs[1]["tags"]["language"], "eng")
            self.assertEqual(subs[1]["disposition"]["default"], 0)

            # 2) Local media_utils.mux_dubbed_media -> MKV (preserves EAC3 copy + dual SRT)
            out_mkv = td / "out.mkv"
            media_utils.mux_dubbed_media(
                src_mkv,
                dub_mka,
                out_mkv,
                orig_audio_lang="eng",
                khmer_srt_path=km_srt,
                orig_srt_path=orig_srt,
                orig_sub_lang="eng",
            )
            mkv_auds, mkv_subs = _probe_streams(out_mkv)
            self.assertEqual(len(mkv_auds), 2)
            self.assertEqual(mkv_auds[0]["tags"]["language"], "khm")
            self.assertEqual(mkv_auds[1]["codec_name"], "eac3")
            self.assertEqual(len(mkv_subs), 2)
            self.assertEqual(mkv_subs[0]["tags"]["language"], "khm")
            self.assertEqual(mkv_subs[1]["tags"]["language"], "eng")

            # 3) Colab mux_worker.encode_mux_mp4 (libx264) -> MP4 dual audio + dual mov_text subs
            out_colab_mp4 = td / "colab_out.mp4"
            enc = mux_worker.encode_mux_mp4(
                src_mkv,
                dub_mka,
                out_colab_mp4,
                prefer_nvenc=False,
                orig_audio_lang="eng",
                khmer_srt_path=km_srt,
                orig_srt_path=orig_srt,
                orig_sub_lang="eng",
            )
            self.assertEqual(enc, "libx264")
            cauds, csubs = _probe_streams(out_colab_mp4)
            self.assertEqual(len(cauds), 2)
            self.assertEqual(cauds[0]["tags"]["language"], "khm")
            self.assertEqual(cauds[1]["tags"]["language"], "eng")
            self.assertEqual(cauds[1]["codec_name"], "aac")
            self.assertEqual(len(csubs), 2)
            self.assertEqual(csubs[0]["tags"]["language"], "khm")
            self.assertEqual(csubs[1]["tags"]["language"], "eng")


if __name__ == "__main__":
    unittest.main()
