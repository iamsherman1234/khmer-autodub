"""Integration tests for dashboard_server HTTP + Stremio endpoints."""

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_pool import ColabPool, ColabProfile
from dashboard_server import create_server
from dub_queue_worker import DubQueueWorker
from media_utils import sign_mux_stage_token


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
                    self.assertIn("langToggle", html)
                    self.assertIn('data-lang="en"', html)
                    self.assertIn('data-lang="km"', html)
                    self.assertIn("khmer_autodub_ui_lang", html)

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
                    self.assertEqual(len(st["streams"]), 3)
                    self.assertTrue(
                        st["streams"][0]["url"].startswith(f"{base}/pixeldrain/gamedrive/ZVnDLeRv/")
                    )
                    self.assertTrue(
                        st["streams"][1]["url"].startswith(f"{base}/pixeldrain/direct/ZVnDLeRv/")
                    )
                    self.assertEqual(st["streams"][2]["url"], "https://cdn.pixeldrain.eu.cc/ZVnDLeRv")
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

    def test_post_jobs_allows_empty_autosub_key_with_media_id_and_worker_translates(self) -> None:
        class _AutoTranslateAutosub(_FakeAutosub):
            def ensure_khmer_subtitle(self, media_id: str, media_type: str = "movie", **_kw) -> str:
                return "k_translated_1"

        class _FakeProc:
            stdout = iter(["Pixeldrain URL: https://pixeldrain.com/u/PdNew99\n"])

            def wait(self) -> int:
                return 0

            def poll(self):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            server, store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "auto.db",
                start_worker=False,
                autosub_client=_AutoTranslateAutosub(),  # type: ignore[arg-type]
                admin_token="",
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                bad_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({"title": "Missing", "video_url": "http://x/v.mp4"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as bad_ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(bad_ctx.exception.code, 400)

                ok_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "Auto Movie",
                        "media_id": "tt7654321",
                        "autosub_key": "",
                        "video_url": "http://x/v.mp4",
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ok_req) as r:
                    self.assertEqual(r.status, 201)
                    job = json.loads(r.read().decode())
                    self.assertEqual(job["autosub_key"], "")

                worker = DubQueueWorker(store, autosub=_AutoTranslateAutosub())  # type: ignore[arg-type]
                with patch("dub_queue_worker.subprocess.Popen", return_value=_FakeProc()) as mocked_popen:
                    claimed = store.claim_next_queued()
                    self.assertIsNotNone(claimed)
                    worker._process_job(claimed)  # type: ignore[arg-type]

                cmd = mocked_popen.call_args[0][0]
                self.assertIn("k_translated_1", cmd)
                done = store.get(job["id"])
                self.assertEqual(done["state"], "COMPLETED")
                self.assertEqual(done["autosub_key"], "k_translated_1")
                self.assertEqual(done["pixeldrain_id"], "PdNew99")

                fake_plan = {
                    "cues": [{"index": 1, "start_ms": 0, "end_ms": 1000, "text": "សួស្តី"}],
                    "speakers": ["Mr_Peabody"],
                    "speaker_to_archetype": {"Mr_Peabody": "male_adult"},
                    "deliveries": ["normal"],
                }

                def _fake_load_plan(**kw):
                    kw["out_path"].write_text(json.dumps(fake_plan), encoding="utf-8")
                    return kw["out_path"]

                with patch("dashboard_server.load_or_build_cast_plan", side_effect=_fake_load_plan):
                    prev_req = urllib.request.Request(
                        f"{base}/api/cast/preview",
                        data=json.dumps({"autosub_key": "k_wild", "title": "Wildwood"}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(prev_req) as pr:
                        pdata = json.loads(pr.read().decode())
                        self.assertEqual(pdata["cast_map"]["Mr_Peabody"], "male_adult")
                        self.assertEqual(pdata["counts"]["Mr_Peabody"], 1)
                        self.assertIn("male_deep", pdata["archetypes"])

                # Verify slow cast tagging returns 202 immediately with progress, then 200 on poll
                gate = __import__("threading").Event()

                def _slow_load_plan(**kw):
                    if kw.get("on_progress"):
                        kw["on_progress"](25, 100, {"Grace": "male_adult"})
                    gate.wait(timeout=4.0)
                    kw["out_path"].write_text(json.dumps(fake_plan), encoding="utf-8")
                    return kw["out_path"]

                with patch("dashboard_server.load_or_build_cast_plan", side_effect=_slow_load_plan):
                    slow_req = urllib.request.Request(
                        f"{base}/api/cast/preview",
                        data=json.dumps({"autosub_key": "k_slow", "title": "SlowMovie"}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(slow_req) as sr:
                        self.assertEqual(sr.status, 202)
                        sdata = json.loads(sr.read().decode())
                        self.assertEqual(sdata["status"], "running")
                        self.assertEqual(sdata["done_cues"], 25)
                        self.assertEqual(sdata["total_cues"], 100)
                    gate.set()
                    with urllib.request.urlopen(slow_req) as sr2:
                        self.assertEqual(sr2.status, 200)
                        sdata2 = json.loads(sr2.read().decode())
                        self.assertEqual(sdata2["status"], "ready")
                        self.assertEqual(sdata2["cast_map"]["Mr_Peabody"], "male_adult")
            finally:
                server.shutdown()
                server.server_close()

    def test_voice_bank_list_range_and_select(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "voice_bank"
            cand_dir = bank_dir / "candidates"
            cand_dir.mkdir(parents=True)
            (bank_dir / "cast_male_boy__normal.wav").write_bytes(b"RIFFoldboy")
            (cand_dir / "male_boy__cand2.wav").write_bytes(b"RIFFnewboy")

            server, _store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "vb.db",
                start_worker=False,
                admin_token="",
                voice_bank_dir=bank_dir,
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/voice-bank") as r:
                    vb = json.loads(r.read().decode())
                    self.assertEqual(vb["voices"][0]["archetype"], "male_boy")
                    self.assertEqual(vb["voices"][0]["candidates"][0]["label"], "cand2")

                rng_req = urllib.request.Request(
                    f"{base}/api/voice-bank/file/male_boy__cand2.wav",
                    headers={"Range": "bytes=0-3"},
                )
                with urllib.request.urlopen(rng_req) as r:
                    self.assertEqual(r.status, 206)
                    self.assertEqual(r.read(), b"RIFF")

                sel_req = urllib.request.Request(
                    f"{base}/api/voice-bank/select",
                    data=json.dumps({"archetype": "male_boy", "candidate": "male_boy__cand2.wav"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(sel_req) as r:
                    self.assertEqual(r.status, 200)
                self.assertEqual((bank_dir / "cast_male_boy__normal.wav").read_bytes(), b"RIFFnewboy")

                cross_req = urllib.request.Request(
                    f"{base}/api/voice-bank/select",
                    data=json.dumps({"archetype": "male_deep", "candidate": "male_boy__cand2.wav"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(cross_req) as r:
                    self.assertEqual(r.status, 200)
                self.assertEqual((bank_dir / "cast_male_deep__normal.wav").read_bytes(), b"RIFFnewboy")

                with urllib.request.urlopen(f"{base}/api/voice-bank") as r:
                    vb2 = json.loads(r.read().decode())
                    self.assertIn("male_deep", vb2["archetypes"])
                    self.assertEqual(vb2["active_selections"]["male_deep"], "male_boy__cand2.wav")
                    self.assertEqual(vb2["all_candidates"][0]["assigned_to"], ["male_boy", "male_deep"])

                bad_req = urllib.request.Request(
                    f"{base}/api/voice-bank/select",
                    data=json.dumps({"archetype": "male_deep", "candidate": "../evil.wav"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)

                fake_meta = {
                    "id": "tt12042730",
                    "type": "movie",
                    "title": "Project Hail Mary",
                    "genres": ["Sci-Fi"],
                    "suggested_voice_profile": "human",
                    "cast": [{"actor": "Ryan Gosling", "character": "Ryland Grace", "gender": "male", "suggested_archetype": "male_adult"}],
                }
                with patch("stremio_addon_client.StremioAddonClient.get_media_metadata", return_value=fake_meta):
                    with urllib.request.urlopen(f"{base}/api/addon/meta?type=movie&id=tt12042730") as mr:
                        self.assertEqual(mr.status, 200)
                        mdata = json.loads(mr.read().decode())
                        self.assertEqual(mdata["cast"][0]["actor"], "Ryan Gosling")
                        self.assertEqual(mdata["suggested_voice_profile"], "human")
                        self.assertIn("male_adult", mdata["archetypes"])
                        self.assertEqual(mdata["candidates"][0]["name"], "male_boy__cand2.wav")

                cand_job_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "Muppet Test",
                        "media_id": "tt0074028",
                        "video_url": "https://cdn.example/muppet.mp4",
                        "cast_overrides": {
                            "Rowlf": "cand:male_boy__cand2.wav",
                            "Bad": "cand:../evil.wav",
                        },
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(cand_job_req) as jr:
                    self.assertEqual(jr.status, 201)
                    jdata = json.loads(jr.read().decode())
                    self.assertEqual(jdata["cast_map"], {"Rowlf": "cand:male_boy__cand2.wav"})

                tr_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "3 Idiots Hindi Transcribe Test",
                        "media_id": "tt1187043",
                        "autosub_key": "should_be_cleared",
                        "subtitle_source": "transcribe",
                        "audio_lang": "hin",
                        "video_url": "https://cdn.example/3idiots.mp4",
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(tr_req) as tr:
                    self.assertEqual(tr.status, 201)
                    tdata = json.loads(tr.read().decode())
                    self.assertEqual(tdata["subtitle_source"], "transcribe")
                    self.assertEqual(tdata["autosub_key"], "")
                    self.assertEqual(tdata["audio_lang"], "hin")

                from media_utils import resolve_source_language_codes
                self.assertEqual(resolve_source_language_codes("hin"), ("hin", "hi", "hin"))
                self.assertEqual(resolve_source_language_codes("auto"), ("", "", "und"))
                self.assertEqual(resolve_source_language_codes("eng"), ("eng", "en", "eng"))

                sc_req = urllib.request.Request(
                    f"{base}/api/series-cast",
                    data=json.dumps({
                        "media_id": "tt13016388:1:1",
                        "cast_map": {"Ye_Wenjie": "cand:male_boy__cand2.wav"},
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(sc_req) as sr:
                    self.assertEqual(sr.status, 200)
                    sdata = json.loads(sr.read().decode())
                    self.assertEqual(sdata["series_id"], "tt13016388")
                    self.assertEqual(sdata["saved_cast"]["Ye_Wenjie"], "cand:male_boy__cand2.wav")

                with patch("stremio_addon_client.StremioAddonClient.get_media_metadata", return_value={
                    "id": "tt13016388", "type": "series", "title": "3 Body Problem", "genres": ["Sci-Fi"], "cast": []
                }):
                    with urllib.request.urlopen(f"{base}/api/addon/meta?type=series&id=tt13016388") as mr2:
                        m2 = json.loads(mr2.read().decode())
                        self.assertEqual(m2["saved_cast"]["Ye_Wenjie"], "cand:male_boy__cand2.wav")

                (cand_dir / "aliases.json").write_text(
                    json.dumps({"old_female__cand2.wav": "male_boy__cand2.wav"}),
                    encoding="utf-8",
                )
                with urllib.request.urlopen(f"{base}/api/voice-bank/file/old_female__cand2.wav") as ar:
                    self.assertEqual(ar.status, 200)
                    self.assertEqual(ar.read(), b"RIFFnewboy")

                alias_sel_req = urllib.request.Request(
                    f"{base}/api/voice-bank/select",
                    data=json.dumps({"archetype": "male_boy", "candidate": "old_female__cand2.wav"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(alias_sel_req) as asr:
                    self.assertEqual(asr.status, 200)
                    self.assertEqual(json.loads(asr.read().decode())["candidate"], "male_boy__cand2.wav")

                alias_job_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "Alias Job Test",
                        "media_id": "tt0074029",
                        "video_url": "https://cdn.example/alias.mp4",
                        "cast_overrides": {"Rowlf": "cand:old_female__cand2.wav"},
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(alias_job_req) as ajr:
                    self.assertEqual(ajr.status, 201)
                    self.assertEqual(json.loads(ajr.read().decode())["cast_map"], {"Rowlf": "cand:male_boy__cand2.wav"})

                alias_sc_req = urllib.request.Request(
                    f"{base}/api/series-cast",
                    data=json.dumps({
                        "media_id": "tt13016388:1:2",
                        "cast_map": {"Ye_Wenjie": "cand:old_female__cand2.wav"},
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(alias_sc_req) as ascr:
                    self.assertEqual(ascr.status, 200)
                    self.assertEqual(json.loads(ascr.read().decode())["saved_cast"]["Ye_Wenjie"], "cand:male_boy__cand2.wav")

                clone_job_req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({
                        "title": "Clone Actors Mode Test",
                        "media_id": "tt0074030",
                        "video_url": "https://cdn.example/clone.mp4",
                        "mode": "clone-actors",
                        "cast_overrides": {
                            "Hero": "clone_original",
                            "Sidekick": "auto_match",
                        },
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(clone_job_req) as cjr:
                    self.assertEqual(cjr.status, 201)
                    cdata = json.loads(cjr.read().decode())
                    self.assertEqual(cdata["mode"], "clone-actors")
                    self.assertEqual(cdata["cast_map"], {"Hero": "clone_original", "Sidekick": "auto_match"})

                clone_sc_req = urllib.request.Request(
                    f"{base}/api/series-cast",
                    data=json.dumps({
                        "media_id": "tt13016388:1:3",
                        "cast_map": {"Saul_Durand": "clone_original", "Auggie": "auto_match"},
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(clone_sc_req) as cscr:
                    self.assertEqual(cscr.status, 200)
                    csdata = json.loads(cscr.read().decode())
                    self.assertEqual(csdata["saved_cast"]["Saul_Durand"], "clone_original")
                    self.assertEqual(csdata["saved_cast"]["Auggie"], "auto_match")
            finally:
                server.shutdown()
                server.server_close()

    def test_colab_pool_tiers_oauth_and_gpu_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir(parents=True)
            (pool_dir / "default_email.txt").write_text("free_user@example.com\n", encoding="utf-8")
            pool = ColabPool(pool_dir=pool_dir)

            server, _store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "jobs.db",
                start_worker=False,
                autosub_client=_FakeAutosub(),  # type: ignore[arg-type]
                admin_token="",
                colab_pool=pool,
                colab_bin="colab",
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with patch("colab_pool.Path.home", return_value=fake_home):
                    with urllib.request.urlopen(f"{base}/api/colab-pool") as r:
                        self.assertEqual(r.status, 200)
                        profiles = json.loads(r.read().decode())
                        self.assertEqual(profiles[0]["name"], "default")
                        self.assertEqual(profiles[0]["tier"], "free")

                    with patch.object(ColabPool, "start_remote_oauth", return_value=("FAKE_PROC", "https://accounts.google.com/o/oauth2/auth?test=1")):
                        start_req = urllib.request.Request(
                            f"{base}/api/colab-pool/auth/start",
                            data=json.dumps({"name": "pro_chumlayan", "tier": "paid"}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(start_req) as sr:
                            self.assertEqual(sr.status, 200)
                            sdata = json.loads(sr.read().decode())
                            self.assertEqual(sdata["name"], "pro_chumlayan")
                            self.assertIn("accounts.google.com", sdata["auth_url"])

                    fake_done = ColabProfile(name="pro_chumlayan", email="chumlayan95@gmail.com", tier="paid")
                    with (
                        patch.object(ColabPool, "finish_remote_oauth", return_value=fake_done),
                        patch.object(ColabPool, "list_profiles", return_value=[ColabProfile(name="default", email="free_user@example.com", tier="free"), fake_done]),
                        patch.object(ColabProfile, "is_authenticated", return_value=True),
                    ):
                        fin_req = urllib.request.Request(
                            f"{base}/api/colab-pool/auth/finish",
                            data=json.dumps({"name": "pro_chumlayan", "code": "auth_code_123"}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(fin_req) as fr:
                            self.assertEqual(fr.status, 200)
                            fdata = json.loads(fr.read().decode())
                            self.assertEqual(fdata["email"], "chumlayan95@gmail.com")
                            self.assertEqual(fdata["tier"], "paid")

                    tier_req = urllib.request.Request(
                        f"{base}/api/colab-pool/tier",
                        data=json.dumps({"name": "default", "tier": "paid"}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(tier_req) as tr:
                        self.assertEqual(tr.status, 200)
                        self.assertEqual(json.loads(tr.read().decode())["tier"], "paid")

                    proxy_on_req = urllib.request.Request(
                        f"{base}/api/colab-pool/proxy",
                        data=json.dumps({"name": "default", "proxy_url": "http://127.0.0.1:7005"}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(proxy_on_req) as pon:
                        self.assertEqual(pon.status, 200)
                        pdata = json.loads(pon.read().decode())
                        self.assertTrue(pdata["has_proxy"])
                        self.assertEqual(pdata["proxy_url"], "http://127.0.0.1:7005")

                    proxy_off_req = urllib.request.Request(
                        f"{base}/api/colab-pool/proxy",
                        data=json.dumps({"name": "default", "proxy_url": ""}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(proxy_off_req) as poff:
                        self.assertEqual(poff.status, 200)
                        pdata2 = json.loads(poff.read().decode())
                        self.assertFalse(pdata2["has_proxy"])
                        self.assertEqual(pdata2["proxy_url"], "")

                    gpu_req = urllib.request.Request(
                        f"{base}/api/jobs",
                        data=json.dumps({
                            "title": "G4 Turbo Test",
                            "media_id": "tt0864835",
                            "video_url": "https://cdn.example/g4.mp4",
                            "gpu": "G4",
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(gpu_req) as gr:
                        self.assertEqual(gr.status, 201)
                        self.assertEqual(json.loads(gr.read().decode())["gpu"], "G4")

                    auto_req = urllib.request.Request(
                        f"{base}/api/jobs",
                        data=json.dumps({
                            "title": "Auto Best->T4 Pinned Test",
                            "media_id": "tt0864835",
                            "video_url": "https://cdn.example/auto.mp4",
                            "gpu": "AUTO",
                            "colab_account": "pro_chumlayan",
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(auto_req) as ar:
                        self.assertEqual(ar.status, 201)
                        adata = json.loads(ar.read().decode())
                        self.assertEqual(adata["gpu"], "AUTO")
                        self.assertEqual(adata["colab_account"], "pro_chumlayan")

                    bad_gpu_req = urllib.request.Request(
                        f"{base}/api/jobs",
                        data=json.dumps({
                            "title": "Bad GPU",
                            "media_id": "tt0864835",
                            "video_url": "https://cdn.example/bad.mp4",
                            "gpu": "INVALID_GPU",
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_gpu_req)
                    self.assertEqual(ctx.exception.code, 400)

                    # Settings GET/POST, live probe (?live=1), and disconnect endpoint
                    with urllib.request.urlopen(f"{base}/api/colab-pool/settings") as sr:
                        self.assertEqual(sr.status, 200)
                        sdata = json.loads(sr.read().decode())
                        self.assertTrue(sdata["auto_disconnect_paid_gpu"])
                        self.assertTrue(sdata["fallback_to_free_t4"])

                    set_req = urllib.request.Request(
                        f"{base}/api/colab-pool/settings",
                        data=json.dumps({"auto_disconnect_paid_gpu": False, "fallback_to_free_t4": True}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(set_req) as sr2:
                        self.assertEqual(sr2.status, 200)
                        self.assertFalse(json.loads(sr2.read().decode())["auto_disconnect_paid_gpu"])

                    with (
                        patch.object(ColabProfile, "is_authenticated", return_value=True),
                        patch.object(
                            ColabPool,
                            "list_active_sessions",
                            return_value=[{"endpoint": "ep-live-1", "accelerator": "A100", "shape": "HIGH_RAM", "variant": "GPU"}],
                        ),
                    ):
                        with urllib.request.urlopen(f"{base}/api/colab-pool?live=1") as lr:
                            self.assertEqual(lr.status, 200)
                            live_rows = json.loads(lr.read().decode())
                            self.assertEqual(live_rows[0]["active_sessions"][0]["accelerator"], "A100")

                    with patch.object(ColabPool, "disconnect_account_sessions", return_value=["ep-live-1"]) as mock_disc:
                        disc_req = urllib.request.Request(
                            f"{base}/api/colab-pool/disconnect",
                            data=json.dumps({"name": "default", "endpoint": "ep-live-1"}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(disc_req) as dr:
                            self.assertEqual(dr.status, 200)
                            self.assertEqual(json.loads(dr.read().decode())["disconnected"], ["ep-live-1"])
                        mock_disc.assert_called_once_with("default", "colab", endpoint="ep-live-1")
            finally:
                server.shutdown()
                server.server_close()

    def test_worker_paid_gpu_auto_disconnect_and_free_t4_fallback(self) -> None:
        from dub_queue_worker import DubQueueWorker
        from job_store import JobStore

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            store = JobStore(Path(tmp) / "jobs.db")
            pool = ColabPool(pool_dir=Path(tmp) / "pool")
            worker = DubQueueWorker(store, autosub=_FakeAutosub(), colab_pool=pool, colab_bin="colab")  # type: ignore[arg-type]

            paid_job = store.enqueue(
                title="Paid A100 Movie",
                autosub_key="k1",
                video_url="https://cdn.example/a.mp4",
                gpu="A100",
            )
            self.assertTrue(store.has_active_or_queued_paid_jobs())

            class _FakePopen:
                def __init__(self, lines: list[str]) -> None:
                    self.pid = 99999
                    self.stdout = lines

                def poll(self):
                    return 0

                def wait(self):
                    return 0

            cmds: list[list[str]] = []

            def fake_popen_paid(cmd, **_kw):
                cmds.append(cmd)
                return _FakePopen([
                    "[pool] Attached to existing browser A100 runtime (ep1) on account 'acc12'\n",
                    "Pixeldrain URL: https://pixeldrain.com/u/PAID1234\n",
                ])

            claimed1 = store.claim_next_queued()
            assert claimed1 is not None
            with (
                patch("dub_queue_worker.subprocess.Popen", side_effect=fake_popen_paid),
                patch.object(pool, "disconnect_all_paid_sessions", return_value={"acc12": ["ep1"]}) as mock_disc,
            ):
                worker._process_job(claimed1)
            self.assertIn("--fallback-free-t4", cmds[0])
            mock_disc.assert_called_once_with("colab")
            done1 = store.get(paid_job["id"])
            assert done1 is not None
            self.assertEqual(done1["state"], "COMPLETED")
            self.assertIn("auto-disconnected paid GPU runtime(s)", done1["log_tail"])
            self.assertFalse(store.has_active_or_queued_paid_jobs())

            # Fallback case: paid job falls back to T4 -> updates job.gpu to T4 and skips disconnect_all_paid_sessions
            fb_job = store.enqueue(
                title="Fallback Movie",
                autosub_key="k2",
                video_url="https://cdn.example/b.mp4",
                gpu="A100",
            )
            claimed2 = store.claim_next_queued()
            assert claimed2 is not None
            with (
                patch(
                    "dub_queue_worker.subprocess.Popen",
                    return_value=_FakePopen([
                        "[pool] Paid A100 unavailable; auto-falling back to Free T4 Pool (safe multi-shard mode)...\n",
                        "Pixeldrain URL: https://pixeldrain.com/u/T4FB5678\n",
                    ]),
                ),
                patch.object(pool, "disconnect_all_paid_sessions") as mock_disc_skip,
            ):
                worker._process_job(claimed2)
            mock_disc_skip.assert_not_called()
            done2 = store.get(fb_job["id"])
            assert done2 is not None
            self.assertEqual(done2["gpu"], "T4")
            self.assertEqual(done2["state"], "COMPLETED")

            # AUTO + pinned colab_account: passes --colab-account, updates gpu from [pool] log, and disconnects only pinned account
            auto_job = store.enqueue(
                title="Auto Pinned Movie",
                autosub_key="k3",
                video_url="https://cdn.example/c.mp4",
                gpu="AUTO",
                colab_account="pro_chumlayan",
            )
            claimed3 = store.claim_next_queued()
            assert claimed3 is not None
            cmds_auto: list[list[str]] = []

            def fake_popen_auto(cmd, **_kw):
                cmds_auto.append(cmd)
                return _FakePopen([
                    "[pool] 'AUTO' capacity unavailable; connected fallback 'L4' runtime on 'pro_chumlayan'\n",
                    "Pixeldrain URL: https://pixeldrain.com/u/AUTOL499\n",
                ])

            with (
                patch("dub_queue_worker.subprocess.Popen", side_effect=fake_popen_auto),
                patch.object(pool, "disconnect_account_sessions", return_value=["ep-pro-1"]) as mock_disc_acct,
                patch.object(pool, "disconnect_all_paid_sessions") as mock_disc_all,
            ):
                worker._process_job(claimed3)
            self.assertIn("--colab-account", cmds_auto[0])
            self.assertIn("pro_chumlayan", cmds_auto[0])
            self.assertIn("--fallback-free-t4", cmds_auto[0])
            mock_disc_acct.assert_called_once_with("pro_chumlayan", "colab")
            mock_disc_all.assert_not_called()
            done3 = store.get(auto_job["id"])
            assert done3 is not None
            self.assertEqual(done3["gpu"], "L4")
            self.assertEqual(done3["state"], "COMPLETED")

    def test_mux_stage_signed_byte_range_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cache_dir = td / "cache"
            cache_dir.mkdir()
            staged = cache_dir / "src_stage_demo.media"
            content = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            staged.write_bytes(content)

            secret = "stage_admin_secret_123"
            server, _store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=td / "jobs.db",
                start_worker=False,
                autosub_client=_FakeAutosub(),  # type: ignore[arg-type]
                admin_token=secret,
                addon_client=_FakeAddons(),  # type: ignore[arg-type]
                cache_dir=cache_dir,
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                exp, sig = sign_mux_stage_token("src_stage_demo.media", secret, ttl_seconds=300)

                # Full GET succeeds without Basic Auth (HMAC-authenticated)
                with urllib.request.urlopen(f"{base}/api/mux-stage/src_stage_demo.media?exp={exp}&sig={sig}") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Accept-Ranges"), "bytes")
                    self.assertEqual(resp.read(), content)

                # Partial Byte-Range 206 GET succeeds
                req_rng = urllib.request.Request(
                    f"{base}/api/mux-stage/src_stage_demo.media?exp={exp}&sig={sig}",
                    headers={"Range": "bytes=10-19"},
                )
                with urllib.request.urlopen(req_rng) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.headers.get("Content-Range"), f"bytes 10-19/{len(content)}")
                    self.assertEqual(resp.read(), content[10:20])

                # Invalid signature returns 403
                with self.assertRaises(urllib.error.HTTPError) as bad_sig:
                    urllib.request.urlopen(f"{base}/api/mux-stage/src_stage_demo.media?exp={exp}&sig=deadbeef")
                self.assertEqual(bad_sig.exception.code, 403)
                bad_sig.exception.close()

                # Expired signature returns 403
                exp_old, sig_old = sign_mux_stage_token(
                    "src_stage_demo.media",
                    secret,
                    ttl_seconds=10,
                    now=time.time() - 600,
                )
                with self.assertRaises(urllib.error.HTTPError) as expired:
                    urllib.request.urlopen(f"{base}/api/mux-stage/src_stage_demo.media?exp={exp_old}&sig={sig_old}")
                self.assertEqual(expired.exception.code, 403)
                expired.exception.close()

                # Valid signature for missing src_* file returns 404
                exp_miss, sig_miss = sign_mux_stage_token("src_missing.media", secret, ttl_seconds=300)
                with self.assertRaises(urllib.error.HTTPError) as missing:
                    urllib.request.urlopen(f"{base}/api/mux-stage/src_missing.media?exp={exp_miss}&sig={sig_miss}")
                self.assertEqual(missing.exception.code, 404)
                missing.exception.close()
            finally:
                server.shutdown()
                server.server_close()

    def test_voice_bank_review_verify_rename_and_delete(self) -> None:
        import wave

        def _make_wav(p: Path, sr: int = 48000, secs: float = 3.0) -> None:
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(b"\x00\x00" * int(sr * secs))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bank = td / "voice_bank"
            cdir = bank / "candidates"
            edir = cdir / "emotions"
            edir.mkdir(parents=True)
            old_fn = "male_adult__testactor1.wav"
            emo_fn = "male_adult__testactor1__urgent.wav"
            bad_fn = "male_brisk__badmix1.wav"
            _make_wav(cdir / old_fn)
            _make_wav(edir / emo_fn)
            _make_wav(cdir / bad_fn, secs=1.5)
            (cdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {"local_file": old_fn, "archetype": "male_adult", "f0_hz": 250.0, "age_group": "adult", "source_movie": "kr_test", "emotions": ["urgent"]},
                            {"local_file": bad_fn, "archetype": "male_brisk", "f0_hz": 140.0, "age_group": "adult"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (cdir / "embeddings.json").write_text(
                json.dumps({"model": "microsoft/wavlm-base-plus-sv", "dim": 512, "dtype": "float16_le_b64", "embeddings": {old_fn: "AAAA", bad_fn: "BBBB"}}),
                encoding="utf-8",
            )
            (bank / "active_selections.json").write_text(json.dumps({"male_adult": old_fn}), encoding="utf-8")

            server, _store, _ = create_server(
                host="127.0.0.1",
                port=0,
                db_path=td / "jobs.db",
                start_worker=False,
                autosub_client=_FakeAutosub(),  # type: ignore[arg-type]
                admin_token="",
                voice_bank_dir=bank,
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/api/voice-bank") as r:
                    data = json.loads(r.read().decode())
                self.assertEqual(data["review_stats"]["total"], 2)
                self.assertEqual(data["review_stats"]["needs_check"], 2)
                first = next(c for c in data["all_candidates"] if c["name"] == old_fn)
                self.assertTrue(first["needs_check"])
                self.assertIn("woman or child", first["hint"])
                self.assertEqual(first["emotions"][0]["file"], emo_fn)

                with urllib.request.urlopen(f"{base}{first['emotions'][0]['url']}") as er:
                    self.assertEqual(er.status, 200)
                    self.assertEqual(er.headers.get("Content-Type"), "audio/wav")

                # Re-categorize & verify -> renames WAV + emotion WAV + updates manifest/embeddings/aliases/active_selections
                vreq = urllib.request.Request(
                    f"{base}/api/voice-bank/review",
                    data=json.dumps({
                        "action": "verify",
                        "candidate": old_fn,
                        "archetype": "female_warm",
                        "style_region": "korean",
                        "age_group": "young",
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(vreq) as vr:
                    vres = json.loads(vr.read().decode())
                new_fn = "female_warm__testactor1.wav"
                new_emo = "female_warm__testactor1__urgent.wav"
                self.assertEqual(vres["candidate"], new_fn)
                self.assertTrue((cdir / new_fn).is_file())
                self.assertTrue((edir / new_emo).is_file())
                self.assertFalse((cdir / old_fn).exists())
                aliases = json.loads((cdir / "aliases.json").read_text())
                self.assertEqual(aliases[old_fn], new_fn)
                embs = json.loads((cdir / "embeddings.json").read_text())["embeddings"]
                self.assertIn(new_fn, embs)
                self.assertNotIn(old_fn, embs)
                sels = json.loads((bank / "active_selections.json").read_text())
                self.assertEqual(sels["male_adult"], new_fn)

                # Delete noisy emotion clip only
                ereq = urllib.request.Request(
                    f"{base}/api/voice-bank/review",
                    data=json.dumps({"action": "delete_emotion", "candidate": new_fn, "emotion_file": new_emo}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ereq) as er2:
                    self.assertEqual(er2.status, 200)
                self.assertFalse((edir / new_emo).exists())
                self.assertTrue((bank / "_deleted" / "emotions" / new_emo).is_file())

                # Delete bad/mixed voice completely (moves to _deleted/rejected/)
                dreq = urllib.request.Request(
                    f"{base}/api/voice-bank/review",
                    data=json.dumps({"action": "delete", "candidate": bad_fn}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(dreq) as dr:
                    self.assertEqual(dr.status, 200)
                self.assertFalse((cdir / bad_fn).exists())
                self.assertTrue((bank / "_deleted" / "rejected" / bad_fn).is_file())
                with urllib.request.urlopen(f"{base}/api/voice-bank") as r2:
                    data2 = json.loads(r2.read().decode())
                self.assertEqual(data2["review_stats"]["total"], 1)
                self.assertEqual(data2["review_stats"]["verified"], 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_concurrent_queue_runs_two_jobs_and_cancels_independently(self) -> None:
        import threading
        from dub_queue_worker import DubQueueWorker
        from job_store import JobStore

        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db")
            pool = ColabPool(pool_dir=Path(tmp) / "pool")
            worker = DubQueueWorker(
                store,
                poll_interval=0.05,
                autosub=_FakeAutosub(),  # type: ignore[arg-type]
                colab_pool=pool,
                colab_bin="colab",
                max_workers=2,
            )
            j1 = store.enqueue(title="Job One", autosub_key="k1", video_url="https://cdn.example/1.mp4")
            j2 = store.enqueue(title="Job Two", autosub_key="k2", video_url="https://cdn.example/2.mp4")

            both_started = threading.Barrier(2, timeout=5.0)
            term_pids: list[int] = []

            class _ConcurrentProc:
                def __init__(self, pid: int, pd_id: str) -> None:
                    self.pid = pid
                    self._pd_id = pd_id
                    self._cancelled = threading.Event()
                    self.stdout = self._iter_lines()

                def _iter_lines(self):
                    both_started.wait()
                    if self.pid == 1001:
                        self._cancelled.wait(timeout=4.0)
                        return
                    yield f"Pixeldrain URL: https://pixeldrain.com/u/{self._pd_id}\n"

                def poll(self):
                    return 0 if self._pd_id == "OK2" else (-15 if self._cancelled.is_set() else None)

                def wait(self):
                    return 0 if self._pd_id == "OK2" else -15

            procs_by_pid: dict[int, _ConcurrentProc] = {}

            def _fake_popen(cmd, **_kw):
                if any("1.mp4" in str(x) for x in cmd):
                    p = _ConcurrentProc(1001, "C1")
                else:
                    p = _ConcurrentProc(1002, "OK2")
                procs_by_pid[p.pid] = p
                return p

            def _fake_killpg(pid, _sig):
                term_pids.append(pid)
                procs_by_pid[pid]._cancelled.set()

            with (
                patch("dub_queue_worker.subprocess.Popen", side_effect=_fake_popen),
                patch("dub_queue_worker.os.killpg", side_effect=_fake_killpg),
            ):
                worker.start()
                deadline = time.time() + 5.0
                while len(procs_by_pid) < 2 and time.time() < deadline:
                    time.sleep(0.05)
                self.assertEqual(len(procs_by_pid), 2)

                store.cancel(j1["id"])
                worker.cancel_if_active(j1["id"])

                deadline = time.time() + 5.0
                while time.time() < deadline:
                    d2 = store.get(j2["id"])
                    if d2 and d2["state"] == "COMPLETED":
                        break
                    time.sleep(0.05)
                worker.stop()

            self.assertEqual(term_pids, [1001])
            d1_final = store.get(j1["id"])
            d2_final = store.get(j2["id"])
            assert d1_final is not None and d2_final is not None
            self.assertEqual(d1_final["state"], "CANCELLED")
            self.assertEqual(d2_final["state"], "COMPLETED")
            self.assertEqual(d2_final["pixeldrain_id"], "OK2")

    def test_delete_job_clear_history_and_reset_db_endpoints(self) -> None:
        import threading
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp:
            fake_worker = MagicMock()
            server, store, _worker = create_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "jobs.db",
                start_worker=False,
                autosub_client=_FakeAutosub(),  # type: ignore[arg-type]
                admin_token="tok_del_123",
                addon_client=_FakeAddons(),  # type: ignore[arg-type]
            )
            # Rebuild server handler with fake_worker attached to verify active cancellation calls
            server.server_close()
            from http.server import ThreadingHTTPServer
            from dashboard_server import make_handler

            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_handler(
                    store,
                    _FakeAutosub(),  # type: ignore[arg-type]
                    fake_worker,
                    "tok_del_123",
                    addons=_FakeAddons(),  # type: ignore[arg-type]
                ),
            )
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            auth = {"Authorization": "Bearer tok_del_123"}
            try:
                j_active = store.enqueue(title="Running", autosub_key="k1", video_url="https://x/1.mp4")
                store.update(j_active["id"], state="DUBBING")
                j_done = store.enqueue(
                    title="Done",
                    media_id="tt999:1:1",
                    autosub_key="k2",
                    video_url="https://x/2.mp4",
                    cast_map={"Lead": "male_adult"},
                )
                store.update(j_done["id"], state="COMPLETED")
                j_fail = store.enqueue(title="Failed", autosub_key="k3", video_url="https://x/3.mp4")
                store.update(j_fail["id"], state="FAILED")
                j_q = store.enqueue(title="Queued", autosub_key="k4", video_url="https://x/4.mp4")

                # Unauth DELETE blocked with 401
                unauth_req = urllib.request.Request(f"{base}/api/jobs/{j_fail['id']}", method="DELETE")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(unauth_req)
                self.assertEqual(ctx.exception.code, 401)

                # POST /api/jobs/<active>/delete cancels active worker and deletes row
                del_active = urllib.request.Request(
                    f"{base}/api/jobs/{j_active['id']}/delete",
                    headers=auth,
                    method="POST",
                )
                with urllib.request.urlopen(del_active) as r:
                    self.assertEqual(r.status, 200)
                fake_worker.cancel_if_active.assert_called_once_with(j_active["id"])
                self.assertIsNone(store.get(j_active["id"]))

                # DELETE /api/jobs?scope=failed removes failed job only
                del_fail = urllib.request.Request(
                    f"{base}/api/jobs?scope=failed",
                    headers=auth,
                    method="DELETE",
                )
                with urllib.request.urlopen(del_fail) as r:
                    payload = json.loads(r.read().decode())
                self.assertEqual(payload["deleted_jobs"], 1)
                self.assertIsNone(store.get(j_fail["id"]))
                self.assertIsNotNone(store.get(j_done["id"]))
                self.assertIsNotNone(store.get(j_q["id"]))

                # POST /api/jobs/clear scope=history removes completed, preserves queued
                clr_hist = urllib.request.Request(
                    f"{base}/api/jobs/clear",
                    data=json.dumps({"scope": "history"}).encode(),
                    headers={**auth, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(clr_hist) as r:
                    payload = json.loads(r.read().decode())
                self.assertEqual(payload["deleted_jobs"], 1)
                self.assertIsNone(store.get(j_done["id"]))
                self.assertIsNotNone(store.get(j_q["id"]))

                # POST /api/jobs/clear scope=all stops workers, wipes jobs + series_cast
                clr_all = urllib.request.Request(
                    f"{base}/api/jobs/clear",
                    data=json.dumps({"scope": "all"}).encode(),
                    headers={**auth, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(clr_all) as r:
                    payload = json.loads(r.read().decode())
                fake_worker.cancel_all_active.assert_called_once()
                self.assertEqual(payload["deleted_jobs"], 1)
                self.assertEqual(payload["cleared_series_cast"], 1)
                self.assertEqual(store.list_jobs(), [])
                self.assertEqual(store.get_series_cast("tt999:1:2"), {})

                # DELETE /api/jobs/<missing> returns 404
                miss_req = urllib.request.Request(
                    f"{base}/api/jobs/nonexistent",
                    headers=auth,
                    method="DELETE",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(miss_req)
                self.assertEqual(ctx2.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
