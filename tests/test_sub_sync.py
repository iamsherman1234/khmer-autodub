"""Unit tests for embedded video subtitle extraction and forced timeline alignment."""

from __future__ import annotations

import array
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_server import create_server
from dub_queue_worker import DubQueueWorker
from job_store import JobStore
from srt_utils import SubtitleCue, parse_subtitles
from sub_sync import (
    align_cues_to_timeline,
    clean_extracted_cues,
    compute_opensubtitles_hash,
    extract_audio_speech_timeline,
    extract_embedded_subtitle,
    is_khmer_cues,
    resolve_video_synced_khmer_srt,
    serialize_srt_cues,
    write_srt_cues,
)


def _synth_stereo_wav_with_speech_spans(
    dest: Path,
    duration_s: float,
    speech_spans_s: list[tuple[float, float]],
    sr: int = 8000,
) -> Path:
    """Create a stereo WAV with wide-stereo music bed and center-panned speech bursts."""
    n = int(round(duration_s * sr))
    buf = array.array("h", [0] * (n * 2))
    rng = random.Random(42)

    # Wide stereo background bed (opposite phase L/R so mid is low, side is high)
    for i in range(n):
        bed = int(1400.0 * math.sin(2.0 * math.pi * 190.0 * (i / sr)))
        buf[i * 2] = bed
        buf[i * 2 + 1] = -bed

    # Center-panned speech-band bursts (identical L/R in 400-1800 Hz range)
    for s_sec, e_sec in speech_spans_s:
        i0 = max(0, int(round(s_sec * sr)))
        i1 = min(n, int(round(e_sec * sr)))
        for i in range(i0, i1):
            t = i / sr
            sig = (
                0.55 * math.sin(2.0 * math.pi * 520.0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 1120.0 * t)
                + 0.15 * (rng.random() * 2.0 - 1.0)
            )
            amp = int(max(-28000, min(28000, sig * 14000.0)))
            l_val = max(-32767, min(32767, buf[i * 2] + amp))
            r_val = max(-32767, min(32767, buf[i * 2 + 1] + amp))
            buf[i * 2] = l_val
            buf[i * 2 + 1] = r_val

    import wave

    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(buf.tobytes())
    return dest


class _FakeAutosubClient:
    def __init__(self, cached_rows: list[dict] | None = None, exported: dict[str, str] | None = None, src_maps: dict[str, dict] | None = None) -> None:
        self.cached_rows = list(cached_rows or [])
        self.exported = dict(exported or {})
        self.src_maps = dict(src_maps or {})
        self.uploaded: list[dict] = []

    def list_cache(self, _query: str = "") -> list[dict]:
        return list(self.cached_rows)

    def export_subtitle(self, cache_key: str, ext: str = "srt", bilingual: bool = False) -> str:
        return self.exported[cache_key]

    def export_source_cue_map(self, cache_key: str) -> dict[tuple[int, int], str]:
        return dict(self.src_maps.get(cache_key) or {})

    def ensure_khmer_subtitle(self, media_id: str, media_type: str = "movie", **kw) -> str:
        self.uploaded.append({"media_id": media_id, "media_type": media_type, **kw})
        key = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        cues = parse_subtitles(kw.get("srt_text") or "")
        km_cues = [
            SubtitleCue(index=i + 1, start_ms=c.start_ms, end_ms=c.end_ms, text="សួស្តី មិត្តភក្តិ")
            for i, c in enumerate(cues)
        ]
        self.exported[key] = serialize_srt_cues(km_cues)
        return key


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestSubSync(unittest.TestCase):
    def test_embedded_mkv_extraction_skips_forced_cleans_sfx_and_translates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sub_mkv_") as td:
            root = Path(td)
            vid = root / "sample.mkv"
            forced_srt = root / "forced.srt"
            full_srt = root / "full.srt"
            km_srt = root / "km.srt"

            write_srt_cues([SubtitleCue(1, 1000, 2500, "Sign text")], forced_srt)
            full_cues = [
                SubtitleCue(1, 1000, 2500, "[DOOR SLAMS]"),
                SubtitleCue(2, 3000, 5000, "(laughs) Hello there!"),
                SubtitleCue(3, 6000, 8000, "m 0 0 l 10 0 10 10 0 10"),
                SubtitleCue(4, 9000, 11000, "[THUNDER RUMBLING] Run now!"),
            ]
            write_srt_cues(full_cues, full_srt)

            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=160x120:d=15",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=16000:cl=mono",
                    "-i",
                    str(forced_srt),
                    "-i",
                    str(full_srt),
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-map",
                    "2:s",
                    "-map",
                    "3:s",
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    "-c:s",
                    "srt",
                    "-metadata:s:s:0",
                    "language=eng",
                    "-metadata:s:s:0",
                    "title=English Forced",
                    "-disposition:s:0",
                    "forced",
                    "-metadata:s:s:1",
                    "language=eng",
                    "-metadata:s:s:1",
                    "title=English Full",
                    "-disposition:s:1",
                    "default",
                    "-t",
                    "15",
                    str(vid),
                ],
                check=True,
            )

            extracted = extract_embedded_subtitle(vid, root / "tmp", preferred_lang="eng")
            self.assertIsNotNone(extracted)
            assert extracted is not None
            self.assertEqual(extracted["stream_index"], 3)
            self.assertFalse(extracted["is_khmer"])
            texts = [c.text for c in extracted["cues"]]
            self.assertEqual(texts, ["(laughs) Hello there!", "Run now!"])

            fake_as = _FakeAutosubClient()
            res = resolve_video_synced_khmer_srt(
                video_path=vid,
                audio_path=None,
                subtitle_source="video-extract",
                media_id="tt1234567",
                autosub_key="",
                autosub_query="Test",
                audio_lang="eng",
                max_seconds=None,
                tmp_dir=root / "tmp2",
                cache_dir=root / "cache",
                story_ctx="Test movie",
                autosub_client=fake_as,  # type: ignore[arg-type]
            )
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["method"], "embedded_translated")
            self.assertEqual(res["autosub_key"], "a1b2c3d4e5f60718293a4b5c6d7e8f90")
            self.assertEqual(len(fake_as.uploaded), 1)
            self.assertTrue(fake_as.uploaded[0]["media_id"].startswith("vidsub:"))

            # Native Khmer embedded track bypasses translation
            write_srt_cues([SubtitleCue(1, 1000, 3000, "សួស្តី បងប្អូនទាំងអស់គ្នា")], km_srt)
            km_vid = root / "sample_km.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=160x120:d=8",
                    "-i",
                    str(km_srt),
                    "-map",
                    "0:v",
                    "-map",
                    "1:s",
                    "-c:v",
                    "mpeg4",
                    "-c:s",
                    "srt",
                    "-metadata:s:s:0",
                    "language=khm",
                    "-t",
                    "8",
                    str(km_vid),
                ],
                check=True,
            )
            km_res = resolve_video_synced_khmer_srt(
                video_path=km_vid,
                audio_path=None,
                subtitle_source="video-auto",
                media_id="tt7654321",
                autosub_key="",
                autosub_query="Khmer Film",
                audio_lang="khm",
                max_seconds=None,
                tmp_dir=root / "tmp3",
                cache_dir=root / "cache",
                autosub_client=fake_as,  # type: ignore[arg-type]
            )
            assert km_res is not None
            self.assertEqual(km_res["method"], "embedded_khmer")
            self.assertEqual(km_res["autosub_key"], "")
            self.assertTrue(is_khmer_cues(parse_subtitles(km_res["srt_path"].read_text(encoding="utf-8"))))
            self.assertEqual(len(fake_as.uploaded), 1)

    def test_audio_speech_aligner_recovers_constant_offsets_within_150ms(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sub_offset_") as td:
            root = Path(td)
            rng = random.Random(7)
            spans: list[tuple[float, float]] = []
            t = 40.0
            for _ in range(18):
                dur = 1.6 + rng.random() * 1.4
                spans.append((t, t + dur))
                t += dur + 4.5 + rng.random() * 6.0
            wav = _synth_stereo_wav_with_speech_spans(root / "stereo.wav", 240.0, spans)
            timeline = extract_audio_speech_timeline(wav, cache_dir=root / "cache")
            self.assertGreater(len(timeline), 4000)
            # Second call hits quantized uint8 cache
            timeline_cached = extract_audio_speech_timeline(wav, cache_dir=root / "cache")
            self.assertEqual(len(timeline_cached), len(timeline))

            for shift_s in (-35.0, 14.5):
                shifted_cues = [
                    SubtitleCue(
                        index=i + 1,
                        start_ms=int(round((s + shift_s) * 1000.0)),
                        end_ms=int(round((e + shift_s) * 1000.0)),
                        text=f"Line {i + 1}",
                    )
                    for i, (s, e) in enumerate(spans)
                ]
                res = align_cues_to_timeline(shifted_cues, timeline, max_offset_ms=60_000)
                self.assertTrue(res["applied"], f"Failed to align shift={shift_s}: {res}")
                self.assertGreaterEqual(res["z_score"], 2.5)
                expected_offset_ms = int(round(-shift_s * 1000.0))
                self.assertLessEqual(
                    abs(res["offset_ms"] - expected_offset_ms),
                    150,
                    f"offset={res['offset_ms']} expected={expected_offset_ms}",
                )
                for orig_span, warped_cue in zip(spans, res["cues"]):
                    self.assertLessEqual(abs(warped_cue.start_ms - int(round(orig_span[0] * 1000.0))), 150)

    def test_aligner_recovers_fps_drift_and_piecewise_cut_jumps(self) -> None:
        # 1) PAL 25 -> 23.976 fps drift over 20 minutes
        bin_ms = 50
        dur_ms = 1_300_000
        n_bins = dur_ms // bin_ms
        tl_fps = [0.0] * n_bins
        rng = random.Random(101)
        true_spans_ms: list[tuple[int, int]] = []
        t = 10_000
        while t < 1_180_000:
            d = 1500 + int(rng.random() * 1400)
            true_spans_ms.append((t, t + d))
            for b in range(t // bin_ms, min(n_bins, (t + d) // bin_ms)):
                tl_fps[b] = 1.0
            t += d + 6000 + int(rng.random() * 7000)

        pal_scale = 23.976 / 25.0
        drifted_cues = [
            SubtitleCue(i + 1, int(round(s * pal_scale)), int(round(e * pal_scale)), f"Dialogue {i}")
            for i, (s, e) in enumerate(true_spans_ms)
        ]
        res_fps = align_cues_to_timeline(drifted_cues, tl_fps, max_offset_ms=60_000, full_duration_ms=dur_ms)
        self.assertTrue(res_fps["applied"])
        self.assertAlmostEqual(res_fps["scale"], 25.0 / 23.976, delta=0.002)
        errs_fps = [abs(w.start_ms - s) for (s, _e), w in zip(true_spans_ms, res_fps["cues"])]
        self.assertLessEqual(sorted(errs_fps)[len(errs_fps) // 2], 150)

        # 2) Piecewise mid-movie cut jump: first half +8s, second half +22s (realistic non-periodic pacing)
        tl_cut = [0.0] * (1_100_000 // bin_ms)
        src_cues: list[SubtitleCue] = []
        expected_starts: list[int] = []
        rng_cut = random.Random(202)
        t = 20_000
        idx = 0
        while t < 960_000:
            d = 1300 + int(rng_cut.random() * 1400)
            shift = 8000 if t < 480_000 else 22000
            real_s = t + shift
            real_e = real_s + d
            for b in range(real_s // bin_ms, min(len(tl_cut), real_e // bin_ms)):
                tl_cut[b] = 1.0
            src_cues.append(SubtitleCue(idx + 1, t, t + d, f"Cut line {idx}"))
            expected_starts.append(real_s)
            idx += 1
            t += d + 4500 + int(rng_cut.random() * 9000)

        res_cut = align_cues_to_timeline(src_cues, tl_cut, max_offset_ms=60_000, full_duration_ms=1_100_000)
        self.assertTrue(res_cut["applied"])
        self.assertGreaterEqual(len(res_cut["anchors"]), 2)
        # Verify monotonic non-overlapping cues and accuracy across both halves
        for i in range(1, len(res_cut["cues"])):
            self.assertGreaterEqual(res_cut["cues"][i].start_ms, res_cut["cues"][i - 1].end_ms)
        early_indices = [i for i, c in enumerate(src_cues) if 60_000 <= c.start_ms <= 300_000]
        late_indices = [i for i, c in enumerate(src_cues) if 600_000 <= c.start_ms <= 900_000]
        early_errs = [abs(res_cut["cues"][i].start_ms - expected_starts[i]) for i in early_indices]
        late_errs = [abs(res_cut["cues"][i].start_ms - expected_starts[i]) for i in late_indices]
        self.assertLessEqual(sorted(early_errs)[len(early_errs) // 2], 150)
        self.assertLessEqual(sorted(late_errs)[len(late_errs) // 2], 150)

    def test_multi_candidate_selection_and_inplace_khmer_warp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sub_multi_") as td:
            root = Path(td)
            vid = root / "movie.mp4"
            vid.write_bytes(b"0" * 200_000)
            hres = compute_opensubtitles_hash(vid)
            self.assertIsNotNone(hres)
            assert hres is not None
            self.assertEqual(len(hres[0]), 16)
            self.assertEqual(hres[1], 200_000)

            bin_ms = 50
            tl = [0.0] * (200_000 // bin_ms)
            real_spans = [(20_000 + i * 10_000, 22_000 + i * 10_000) for i in range(12)]
            for s, e in real_spans:
                for b in range(s // bin_ms, e // bin_ms):
                    tl[b] = 1.0

            good_cues = [SubtitleCue(i + 1, s - 12_000, e - 12_000, f"Hi {i}") for i, (s, e) in enumerate(real_spans)]
            bad_cues = [SubtitleCue(i + 1, 5_000 + i * 13_700, 6_000 + i * 13_700, f"Noise {i}") for i in range(12)]

            fake_as = _FakeAutosubClient()
            with (
                patch("sub_sync.extract_embedded_subtitle", return_value=None),
                patch("sub_sync.build_video_reference_timeline", return_value=(tl, "audio_speech_envelope")),
                patch("sub_sync.probe_media_duration_ms", return_value=200_000),
                patch(
                    "sub_sync.fetch_external_subtitle_candidates",
                    return_value=[
                        {"id": "bad", "url": "https://x/bad.srt", "release": "Wrong.Cut", "lang": "eng", "is_khmer": False, "hash_match": False, "cues": bad_cues},
                        {"id": "good", "url": "https://x/good.srt", "release": "Exact.Cut", "lang": "eng", "is_khmer": False, "hash_match": False, "cues": good_cues},
                    ],
                ),
            ):
                res = resolve_video_synced_khmer_srt(
                    video_path=vid,
                    audio_path=None,
                    subtitle_source="video-auto",
                    media_id="tt9990001",
                    autosub_key="",
                    autosub_query="Test",
                    audio_lang="eng",
                    max_seconds=None,
                    tmp_dir=root / "tmp",
                    cache_dir=root / "cache",
                    autosub_client=fake_as,  # type: ignore[arg-type]
                )
            assert res is not None
            self.assertEqual(res["method"], "external_synced_translated")
            uploaded_cues = parse_subtitles(fake_as.uploaded[0]["srt_text"])
            self.assertLessEqual(abs(uploaded_cues[0].start_ms - 20_000), 150)

            # Explicit autosub_key in-place warp preserves warped source_cue_map
            km_key = "11112222333344445555666677778888"
            km_cues = [SubtitleCue(i + 1, s - 12_000, e - 12_000, f"សួស្តី {i}") for i, (s, e) in enumerate(real_spans)]
            src_map = {(c.start_ms, c.end_ms): f"Hello {i}" for i, c in enumerate(km_cues)}
            fake_as_km = _FakeAutosubClient(exported={km_key: serialize_srt_cues(km_cues)}, src_maps={km_key: src_map})
            with (
                patch("sub_sync.build_video_reference_timeline", return_value=(tl, "audio_speech_envelope")),
                patch("sub_sync.probe_media_duration_ms", return_value=200_000),
            ):
                res_km = resolve_video_synced_khmer_srt(
                    video_path=vid,
                    audio_path=None,
                    subtitle_source="autosub-sync",
                    media_id="tt9990001",
                    autosub_key=km_key,
                    autosub_query="Test",
                    audio_lang="eng",
                    max_seconds=None,
                    tmp_dir=root / "tmp2",
                    cache_dir=root / "cache2",
                    autosub_client=fake_as_km,  # type: ignore[arg-type]
                )
            assert res_km is not None
            self.assertTrue(res_km["was_warped_in_place"])
            self.assertEqual(res_km["autosub_key"], km_key)
            warped_src_starts = sorted(k[0] for k in res_km["source_cue_map"].keys())
            self.assertLessEqual(abs(warped_src_starts[0] - 20_000), 150)

    def test_job_store_api_and_worker_routing_for_video_sync_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sub_api_") as td:
            db_path = Path(td) / "test.db"
            store = JobStore(db_path)
            for mode in ("video-auto", "video-extract", "autosub-sync", "autosub", "transcribe"):
                j = store.enqueue(
                    title=f"Mode {mode}",
                    media_id="tt0001234",
                    autosub_key="",
                    video_url="https://x/v.mkv",
                    subtitle_source=mode,
                )
                self.assertEqual(j["subtitle_source"], mode)

            fake_as = _FakeAutosubClient()
            server, srv_store, _worker = create_server(
                host="127.0.0.1",
                port=0,
                db_path=db_path,
                start_worker=False,
                autosub_client=fake_as,  # type: ignore[arg-type]
                admin_token="",
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # video-extract clears autosub_key and accepts empty media_id
                req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "Direct MKV",
                        "media_id": "",
                        "autosub_key": "stale_key",
                        "subtitle_source": "video-extract",
                        "video_url": "https://cdn.example/movie.mkv",
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 201)
                    data = json.loads(resp.read().decode())
                    self.assertEqual(data["subtitle_source"], "video-extract")
                    self.assertEqual(data["autosub_key"], "")

                # autosub-sync requires media_id or autosub_key
                bad_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "Missing ID",
                        "media_id": "",
                        "autosub_key": "",
                        "subtitle_source": "autosub-sync",
                        "video_url": "https://cdn.example/movie.mkv",
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

            # Verify DubQueueWorker skips pre-download ensure_khmer_subtitle, passes --subtitle-source, and records key=...
            sync_job = srv_store.enqueue(
                title="Synced Movie",
                media_id="tt7892066",
                autosub_key="",
                video_url="https://cdn.example/ayalaan.mkv",
                subtitle_source="video-auto",
            )
            fake_key = "deadbeefcafebabe0123456789abcdef"

            class _FakeProc:
                def __init__(self) -> None:
                    self.stdout = iter([
                        f"[autosub] Translated force-synced subtitle (offset=+0ms, scale=1.00000, z=12.00) -> key={fake_key}\n",
                        "Pixeldrain URL: https://pixeldrain.com/u/ZzTop99\n",
                    ])

                def poll(self):
                    return 0

                def wait(self):
                    return 0

            worker = DubQueueWorker(srv_store, autosub=fake_as)  # type: ignore[arg-type]
            with patch("dub_queue_worker.subprocess.Popen", return_value=_FakeProc()) as mocked_popen:
                worker._process_job(sync_job)

            cmd = mocked_popen.call_args[0][0]
            self.assertIn("--subtitle-source", cmd)
            self.assertEqual(cmd[cmd.index("--subtitle-source") + 1], "video-auto")
            self.assertEqual(len(fake_as.uploaded), 0)
            done = srv_store.get(sync_job["id"])
            assert done is not None
            self.assertEqual(done["state"], "COMPLETED")
            self.assertEqual(done["autosub_key"], fake_key)
            self.assertEqual(done["pixeldrain_id"], "ZzTop99")

    def test_clean_extracted_cues_preserves_music_and_vocal_tags(self) -> None:
        raw = [
            SubtitleCue(1, 0, 1000, "♪ Singing softly ♪"),
            SubtitleCue(2, 1200, 2200, "[sighs]"),
            SubtitleCue(3, 2400, 3400, "(GLASS SHATTERS)"),
            SubtitleCue(4, 3600, 4600, "[whispering] Stay down!"),
        ]
        cleaned = clean_extracted_cues(raw)
        self.assertEqual([c.text for c in cleaned], ["♪ Singing softly ♪", "[sighs]", "[whispering] Stay down!"])


if __name__ == "__main__":
    unittest.main()
