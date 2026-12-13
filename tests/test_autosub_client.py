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


if __name__ == "__main__":
    unittest.main()
