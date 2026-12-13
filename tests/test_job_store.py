"""Unit tests for SQLite JobStore."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from job_store import JobStore


class TestJobStore(unittest.TestCase):
    def test_enqueue_claim_update_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "test.db")
            j1 = store.enqueue(
                title="Wildwood",
                media_id="tt2056785",
                autosub_key="key123",
                video_url="https://example.com/wildwood.mkv",
                steps=6,
                max_seconds=180.0,
            )
            self.assertEqual(j1["state"], "QUEUED")
            claimed = store.claim_next_queued()
            self.assertIsNotNone(claimed)
            assert claimed is not None
            self.assertEqual(claimed["id"], j1["id"])
            self.assertEqual(claimed["state"], "TAGGING")
            self.assertIsNone(store.claim_next_queued())

            store.update(
                j1["id"],
                state="COMPLETED",
                progress_cues=45,
                total_cues=45,
                cast_map={"Dad": "male_deep"},
                pixeldrain_id="AbC123",
                pixeldrain_url="https://pixeldrain.com/u/AbC123",
                pixeldrain_direct="https://pixeldrain.com/api/file/AbC123",
            )
            completed = store.list_completed_for_media("tt2056785")
            self.assertEqual(len(completed), 1)
            self.assertEqual(completed[0]["cast_map"], {"Dad": "male_deep"})
            self.assertEqual(completed[0]["pixeldrain_id"], "AbC123")

    def test_cancel_and_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "test.db")
            job = store.enqueue(title="Damsel", autosub_key="k2", video_url="https://x/y.mp4")
            cancelled = store.cancel(job["id"])
            assert cancelled is not None
            self.assertEqual(cancelled["state"], "CANCELLED")
            retried = store.retry(job["id"])
            assert retried is not None
            self.assertEqual(retried["state"], "QUEUED")


if __name__ == "__main__":
    unittest.main()
