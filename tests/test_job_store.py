"""Unit tests for SQLite JobStore."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from job_store import JobStore
from vps_run_colab import resolve_voice_profile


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

    def test_voice_profile_persist_and_auto_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "vp.db")
            j = store.enqueue(
                title="Action Movie",
                autosub_key="k3",
                video_url="https://x/y.mp4",
                voice_profile="human",
            )
            self.assertEqual(j["voice_profile"], "human")

        class _Resp:
            def __init__(self, body: dict) -> None:
                self._b = json.dumps(body).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return self._b

        with patch("urllib.request.urlopen", return_value=_Resp({"meta": {"genres": ["Animation", "Comedy"]}})):
            self.assertEqual(resolve_voice_profile("auto", media_id="tt0864835"), "animation")
        with patch("urllib.request.urlopen", return_value=_Resp({"meta": {"genres": ["Action", "Thriller"]}})):
            self.assertEqual(resolve_voice_profile("auto", media_id="tt1111111"), "human")
        self.assertEqual(resolve_voice_profile("animation", media_id="tt1111111"), "animation")

    def test_series_cast_persists_across_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "series.db")
            store.enqueue(
                title="3 Body Problem",
                media_id="tt13016388:1:1",
                autosub_key="k_ep1",
                video_url="https://x/ep1.mp4",
                cast_map={"Ye_Wenjie": "cand:female_soft__khdv5_human7.wav", "Saul_Durand": "male_deep"},
            )
            ep2_cast = store.get_series_cast("tt13016388:1:2")
            self.assertEqual(
                ep2_cast,
                {"Ye_Wenjie": "cand:female_soft__khdv5_human7.wav", "Saul_Durand": "male_deep"},
            )
            merged = store.save_series_cast(
                "tt13016388:1:2",
                {"Ye_Wenjie": "female_warm", "Wade": "male_commander"},
                merge=True,
                prefer_existing=True,
            )
            self.assertEqual(merged["Ye_Wenjie"], "cand:female_soft__khdv5_human7.wav")
            self.assertEqual(merged["Wade"], "male_commander")
            store.clear_series_cast("tt13016388")
            self.assertEqual(store.get_series_cast("tt13016388:1:1"), {})

    def test_series_cast_preserves_tmdb_base_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "tmdb_series.db")
            self.assertEqual(store.base_series_id("tmdb:106379:1:1"), "tmdb:106379")
            self.assertEqual(store.base_series_id("tmdb:106379"), "tmdb:106379")
            store.enqueue(
                title="Fallout",
                media_id="tmdb:106379:1:1",
                autosub_key="k_fallout",
                video_url="https://x/ep1.mp4",
                cast_map={"Lucy_MacLean": "female_young"},
            )
            self.assertEqual(store.get_series_cast("tmdb:106379:1:2"), {"Lucy_MacLean": "female_young"})
            self.assertEqual(store.get_series_cast("tmdb:106379"), {"Lucy_MacLean": "female_young"})
            store.enqueue(
                title="Avengers: Doomsday",
                media_id="tmdb:1003596",
                autosub_key="k_avengers",
                video_url="https://x/movie.mp4",
                cast_map={"Doctor_Doom": "male_deep"},
            )
            self.assertEqual(store.get_series_cast("tmdb:1003596"), {})

    def test_gpu_column_persisted_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "gpu.db")
            j_def = store.enqueue(title="Default T4", autosub_key="k1", video_url="https://x/1.mp4")
            j_g4 = store.enqueue(
                title="Turbo G4",
                autosub_key="k2",
                video_url="https://x/2.mp4",
                gpu="g4",
            )
            self.assertEqual(j_def["gpu"], "T4")
            self.assertEqual(j_g4["gpu"], "G4")
            with self.assertRaises(ValueError):
                store.enqueue(title="Bad GPU", autosub_key="k3", video_url="https://x/3.mp4", gpu="RTX999")

    def test_delete_job_and_clear_jobs_scopes_with_output_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_dir = root / "build" / "jobs"
            jobs_dir.mkdir(parents=True)
            out_done = jobs_dir / "done.mp4"
            out_fail = jobs_dir / "fail.mp4"
            out_done.write_bytes(b"mp4")
            out_fail.write_bytes(b"bad")

            store = JobStore(root / "data" / "test.db")
            j_q = store.enqueue(title="Queued", autosub_key="k1", video_url="https://x/1.mp4")
            j_done = store.enqueue(
                title="Done",
                media_id="tt123:1:1",
                autosub_key="k2",
                video_url="https://x/2.mp4",
                cast_map={"Hero": "male_deep"},
            )
            store.update(j_done["id"], state="COMPLETED", output_path=str(out_done))
            j_fail = store.enqueue(title="Fail", autosub_key="k3", video_url="https://x/3.mp4")
            store.update(j_fail["id"], state="FAILED", output_path=str(out_fail))
            j_cancel = store.enqueue(title="Cancel", autosub_key="k4", video_url="https://x/4.mp4")
            store.cancel(j_cancel["id"])
            j_single = store.enqueue(title="Single", autosub_key="k5", video_url="https://x/5.mp4")

            # Single delete removes row; missing returns None
            self.assertIsNotNone(store.delete_job(j_single["id"]))
            self.assertIsNone(store.get(j_single["id"]))
            self.assertIsNone(store.delete_job("missingid"))

            # scope='failed' removes FAILED + CANCELLED + fail file, leaves COMPLETED + QUEUED + series_cast
            res_fail = store.clear_jobs("failed")
            self.assertEqual(res_fail["deleted_jobs"], 2)
            self.assertEqual(set(res_fail["deleted_ids"]), {j_fail["id"], j_cancel["id"]})
            self.assertFalse(out_fail.exists())
            self.assertTrue(out_done.exists())
            self.assertIsNotNone(store.get(j_done["id"]))
            self.assertIsNotNone(store.get(j_q["id"]))
            self.assertEqual(store.get_series_cast("tt123:1:2"), {"Hero": "male_deep"})

            # scope='history' removes COMPLETED too, leaves QUEUED + series_cast
            res_hist = store.clear_jobs("history")
            self.assertEqual(res_hist["deleted_jobs"], 1)
            self.assertEqual(res_hist["deleted_ids"], [j_done["id"]])
            self.assertFalse(out_done.exists())
            self.assertIsNotNone(store.get(j_q["id"]))
            self.assertEqual(store.get_series_cast("tt123:1:2"), {"Hero": "male_deep"})

            # scope='all' removes remaining QUEUED job and clears series_cast
            res_all = store.clear_jobs("all")
            self.assertEqual(res_all["deleted_jobs"], 1)
            self.assertEqual(res_all["deleted_ids"], [j_q["id"]])
            self.assertEqual(res_all["cleared_series_cast"], 1)
            self.assertEqual(store.list_jobs(), [])
            self.assertEqual(store.get_series_cast("tt123:1:2"), {})

            with self.assertRaises(ValueError):
                store.clear_jobs("invalid_scope")


if __name__ == "__main__":
    unittest.main()
