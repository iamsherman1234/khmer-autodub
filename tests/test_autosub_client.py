"""Tests for AutosubClient and shared env_utils."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autosub_client import AutosubClient
from env_utils import read_env_value


class TestEnvUtils(unittest.TestCase):
    def test_reads_key_from_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / ".env"
            p.write_text("# comment\nADMIN_TOKEN='secret123'\nOTHER=abc\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(read_env_value("ADMIN_TOKEN", p), "secret123")
                self.assertEqual(read_env_value("MISSING", p), "")


class TestAutosubClient(unittest.TestCase):
    def test_resolve_and_save_selects_first_match(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        fake_rows = [
            {"cache_key": "k_123", "media_title": "Test Movie", "cue_count": 42}
        ]
        fake_srt = "1\n00:00:01,000 --> 00:00:02,000\nសួស្តី\n"

        def fake_get(path: str) -> bytes:
            if path.startswith("/api/cache"):
                return json.dumps(fake_rows).encode("utf-8")
            if path == "/api/export/k_123.srt":
                return fake_srt.encode("utf-8")
            raise AssertionError(f"Unexpected path: {path}")

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.srt"
            with patch.object(client, "_get", side_effect=fake_get):
                matched, saved = client.resolve_and_save(dest, query="Test")
                self.assertEqual(matched["cache_key"], "k_123")
                self.assertEqual(saved.read_text(encoding="utf-8"), fake_srt)

    def test_get_and_save_cast_plan(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        plan = {
            "cues": [{"index": 1, "start_ms": 1000, "end_ms": 2000, "text": "សួស្តី"}],
            "speakers": ["Dad"],
            "speaker_to_archetype": {"Dad": "male_deep"},
            "deliveries": ["normal"],
        }
        with patch.object(
            client,
            "_get",
            return_value=json.dumps({"cache_key": "k_123", "cast_plan": plan}).encode("utf-8"),
        ):
            got = client.get_cast_plan("k_123")
        self.assertEqual(got["speaker_to_archetype"]["Dad"], "male_deep")

        with patch.object(client, "_post_json", return_value=b'{"saved":true}') as mocked_post:
            ok = client.save_cast_plan("k_123", plan)
        self.assertTrue(ok)
        mocked_post.assert_called_once()

    def test_ensure_khmer_subtitle_prewarms_and_polls(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        statuses = iter(
            [
                {"id": "job42", "state": "TRANSLATING", "progress": 35},
                {"id": "job42", "state": "COMPLETED", "progress": 100, "result": "k_new_sub"},
            ]
        )
        logs: list[str] = []

        def fake_get(path: str) -> bytes:
            if path.startswith("/api/cache"):
                return b"[]"
            if path == "/api/jobs/job42":
                return json.dumps(next(statuses)).encode("utf-8")
            raise AssertionError(f"Unexpected GET {path}")

        with patch.object(client, "_get", side_effect=fake_get), patch.object(
            client, "_post_json", return_value=b'{"id":"job42","state":"QUEUED"}'
        ) as mocked_post:
            key = client.ensure_khmer_subtitle(
                "tt1234567",
                media_type="movie",
                poll_interval=0.0,
                progress_cb=logs.append,
            )

        self.assertEqual(key, "k_new_sub")
        mocked_post.assert_called_once_with("/api/prewarm", {"type": "movie", "media": "tt1234567"})
        self.assertTrue(any("TRANSLATING (35 cues)" in line for line in logs))
        self.assertTrue(any("COMPLETED (100 cues)" in line for line in logs))

    def test_ensure_khmer_subtitle_formats_percent_when_total_known(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        logs: list[str] = []
        statuses = iter(
            [
                {"id": "j1", "state": "TRANSLATING", "progress": 1},
                {"id": "j1", "state": "COMPLETED", "progress": 2, "result": "k_sub"},
            ]
        )
        srt_sample = "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:03,000 --> 00:00:04,000\nTwo\n"
        with (
            patch.object(client, "_post_json", return_value=b'{"id":"j1","state":"QUEUED"}'),
            patch.object(client, "_get", side_effect=lambda _p: json.dumps(next(statuses)).encode("utf-8")),
        ):
            key = client.ensure_khmer_subtitle("tt99", poll_interval=0.0, progress_cb=logs.append, srt_text=srt_sample)
        self.assertEqual(key, "k_sub")
        self.assertTrue(any("TRANSLATING (1/2 cues, 50%)" in line for line in logs))
        self.assertTrue(any("COMPLETED (2/2 cues, 100%)" in line for line in logs))

    def test_ensure_khmer_subtitle_raises_on_failure(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        with patch.object(
            client,
            "_get",
            side_effect=[
                b"[]",
                json.dumps({"id": "job99", "state": "FAILED", "failure": "source_missing"}).encode("utf-8"),
            ],
        ), patch.object(client, "_post_json", return_value=b'{"id":"job99","state":"QUEUED"}'):
            with self.assertRaises(RuntimeError) as ctx:
                client.ensure_khmer_subtitle("tt0000001", poll_interval=0.0)
        self.assertIn("source_missing", str(ctx.exception))

    def test_ensure_khmer_subtitle_retries_stale_failed_prewarm_job(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        statuses = iter(
            [
                {"id": "job_old", "state": "RETRY_WAIT", "progress": 0},
                {"id": "job_old", "state": "COMPLETED", "progress": 100, "result": "k_revived"},
            ]
        )
        post_calls: list[tuple[str, dict]] = []

        def fake_post(path: str, payload: dict) -> bytes:
            post_calls.append((path, payload))
            if path == "/api/prewarm":
                return b'{"id":"job_old","state":"FAILED"}'
            if path == "/api/jobs/job_old/retry":
                return b'{"changed":true}'
            raise AssertionError(f"Unexpected POST {path}")

        with (
            patch.object(client, "_post_json", side_effect=fake_post),
            patch.object(client, "_get", side_effect=lambda p: json.dumps(next(statuses)).encode("utf-8")),
        ):
            key = client.ensure_khmer_subtitle("tt28535715", poll_interval=0.0, srt_text="1\n00:00:01,000 --> 00:00:02,000\nHi\n")

        self.assertEqual(key, "k_revived")
        self.assertEqual([c[0] for c in post_calls], ["/api/prewarm", "/api/jobs/job_old/retry"])

    def test_ensure_khmer_subtitle_auto_retries_provider_limit(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        statuses = iter(
            [
                {"id": "job_lim", "state": "TRANSLATING", "progress": 1677},
                {"id": "job_lim", "state": "FAILED", "progress": 1677, "failure": "provider_limit"},
                {"id": "job_lim", "state": "COMPLETED", "progress": 1900, "result": "k_done"},
            ]
        )
        post_calls: list[str] = []

        def fake_post(path: str, payload: dict) -> bytes:
            post_calls.append(path)
            if path == "/api/prewarm":
                return b'{"id":"job_lim","state":"QUEUED"}'
            if path == "/api/jobs/job_lim/retry":
                return b'{"changed":true}'
            raise AssertionError(f"Unexpected POST {path}")

        with (
            patch.object(client, "_get", side_effect=[b"[]", *(json.dumps(next(statuses)).encode("utf-8") for _ in range(3))]),
            patch.object(client, "_post_json", side_effect=fake_post),
        ):
            key = client.ensure_khmer_subtitle("tt1187043", poll_interval=0.0)

        self.assertEqual(key, "k_done")
        self.assertEqual(post_calls, ["/api/prewarm", "/api/jobs/job_lim/retry"])

    def test_export_source_cue_map_extracts_bilingual_english_lines(self) -> None:
        client = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        km_srt = (
            "1\n00:00:01,000 --> 00:00:02,500\nអូនមិនអីទេ?\n\n"
            "2\n00:00:03,000 --> 00:00:04,500\nខ្ញុំសុខសប្បាយទេ\n"
        )
        bi_srt = (
            "1\n00:00:01,000 --> 00:00:02,500\nអូនមិនអីទេ?\nYou okay?\n\n"
            "2\n00:00:03,000 --> 00:00:04,500\nខ្ញុំសុខសប្បាយទេ\nI am fine\n"
        )

        def fake_get(path: str) -> bytes:
            if path == "/api/export/k_bi.srt":
                return km_srt.encode("utf-8")
            if path == "/api/export/k_bi.srt?bilingual=1":
                return bi_srt.encode("utf-8")
            raise AssertionError(f"Unexpected path: {path}")

        with patch.object(client, "_get", side_effect=fake_get):
            src_map = client.export_source_cue_map("k_bi")
        self.assertEqual(
            src_map,
            {(1000, 2500): "You okay?", (3000, 4500): "I am fine"},
        )

    def test_ensure_khmer_subtitle_repairs_needs_review_and_resolves_residuals(self) -> None:
        from autosub_client import sanitize_khmer_draft_for_review

        # Lao Nikhahit (\u0ecd) repaired to Khmer (\u17c6) and Thai characters stripped
        cleaned = sanitize_khmer_draft_for_review(
            "គាត់\u0e04\u0e07\u0e40\u0e2b\u0e07\u0e32ព្រោះតែឡេណ\u0ecdលែងគ្នា",
            "I think he's just lonely since Lenore left.",
        )
        self.assertEqual(cleaned, "គាត់ព្រោះតែឡេណ\u17c6លែងគ្នា")

        # 1) First NEEDS_REVIEW triggers /repair pass and succeeds cleanly
        client1 = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        statuses1 = iter(
            [
                {"id": "job_nr1", "state": "NEEDS_REVIEW", "progress": 139},
                {"id": "job_nr1", "state": "COMPLETED", "progress": 140, "result": "k_repaired_1"},
            ]
        )
        posts1: list[str] = []

        def fake_post1(path: str, payload: dict) -> bytes:
            posts1.append(path)
            if path == "/api/prewarm":
                return b'{"id":"job_nr1","state":"QUEUED"}'
            if path == "/api/jobs/job_nr1/repair":
                return b'{"changed":true}'
            raise AssertionError(f"Unexpected POST {path}")

        with (
            patch.object(client1, "_post_json", side_effect=fake_post1),
            patch.object(client1, "_get", side_effect=lambda _p: json.dumps(next(statuses1)).encode("utf-8")),
        ):
            key1 = client1.ensure_khmer_subtitle(
                "vidsub:tmdb_1381273_s2",
                poll_interval=0.0,
                srt_text="1\n00:00:01,000 --> 00:00:02,000\nHi\n",
                skip_cache=True,
            )
        self.assertEqual(key1, "k_repaired_1")
        self.assertEqual(posts1, ["/api/prewarm", "/api/jobs/job_nr1/repair"])

        # 2) Persistent NEEDS_REVIEW after /repair resolves remaining cue via /review + LLM fallback
        client2 = AutosubClient(base_url="http://127.0.0.1:7205", admin_token="tok")
        statuses2 = iter(
            [
                {"id": "job_nr2", "state": "NEEDS_REVIEW", "progress": 139},
                {"id": "job_nr2", "state": "NEEDS_REVIEW", "progress": 139},
            ]
        )
        posts2: list[tuple[str, dict]] = []

        def fake_post2(path: str, payload: dict) -> bytes:
            posts2.append((path, payload))
            if path == "/api/prewarm":
                return b'{"id":"job_nr2","state":"QUEUED"}'
            if path == "/api/jobs/job_nr2/repair":
                return b'{"changed":true}'
            if path == "/api/jobs/job_nr2/review":
                return json.dumps({"state": "COMPLETED", "remaining": 0, "result": "k_reviewed_2"}).encode("utf-8")
            raise AssertionError(f"Unexpected POST {path}")

        def fake_get2(path: str) -> bytes:
            if path == "/api/jobs/job_nr2/review?after=0":
                return json.dumps(
                    {
                        "remaining": 1,
                        "cue": {"id": 114, "text": "I think he's just lonely since Lenore left."},
                        "draft": "គាត់คงเหงាព្រោះតែឡេណ\u0ecdលែងគ្នាទៅហ្នឹង។",
                        "issue": "review_foreign_script",
                        "previous": "Why is he coming now?!",
                        "following": "The divorce is getting to him.",
                        "revision": "rev123",
                    }
                ).encode("utf-8")
            return json.dumps(next(statuses2)).encode("utf-8")

        with (
            patch.object(client2, "_post_json", side_effect=fake_post2),
            patch.object(client2, "_get", side_effect=fake_get2),
            patch.object(client2, "_translate_single_cue_via_llm", return_value="ខ្ញុំគិតថាគាត់ឯកាតាំងពីឡេណំចាកចេញទៅ។"),
        ):
            key2 = client2.ensure_khmer_subtitle(
                "vidsub:tmdb_1381273_s2",
                poll_interval=0.0,
                srt_text="1\n00:00:01,000 --> 00:00:02,000\nHi\n",
                skip_cache=True,
            )
        self.assertEqual(key2, "k_reviewed_2")
        self.assertEqual(posts2[-1][0], "/api/jobs/job_nr2/review")
        self.assertEqual(posts2[-1][1]["cue"], 114)
        self.assertEqual(posts2[-1][1]["revision"], "rev123")
        self.assertEqual(posts2[-1][1]["text"], "ខ្ញុំគិតថាគាត់ឯកាតាំងពីឡេណំចាកចេញទៅ។")


if __name__ == "__main__":
    unittest.main()
