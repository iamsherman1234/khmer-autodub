"""Unit tests for Voicebox-style KHDiamond cloner, archetype assignment, and manifest merge."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))

from extract_clean_khdiamond import assign_cluster_archetypes
from khdiamond_cloner import discover_khdiamond_streams, merge_candidate_manifest


class TestKhdiamondCloner(unittest.TestCase):
    def test_assign_cluster_archetypes_distributes_distinct_speakers(self) -> None:
        human_clusters = [
            {"median_f0": 132.0, "count": 8},
            {"median_f0": 135.0, "count": 6},
            {"median_f0": 102.0, "count": 5},
            {"median_f0": 218.0, "count": 7},
            {"median_f0": 212.0, "count": 4},
        ]
        archs = assign_cluster_archetypes(human_clusters, kind="human")
        self.assertEqual(len(archs), 5)
        # No two speakers in top clusters get collapsed into the same slot
        self.assertEqual(len(set(archs)), 5)
        for a, c in zip(archs[:3], human_clusters[:3]):
            self.assertTrue(a.startswith("male_"))
        for a in archs[3:]:
            self.assertTrue(a.startswith("female_"))

        anim_child = assign_cluster_archetypes([{"median_f0": 265.0, "count": 4}, {"median_f0": 210.0, "count": 3}], kind="animation")
        self.assertEqual(anim_child[0], "female_child")
        self.assertEqual(anim_child[1], "male_boy")

    def test_discover_khdiamond_streams_selects_playable_entries(self) -> None:
        def _fake_fetch(url: str, timeout: float = 12.0):
            if "khd_unlocked.json" in url:
                return {
                    "metas": [
                        {"id": "khd:anim1", "type": "movie", "name": "Anim Hero", "genres": ["Animation"]},
                        {"id": "khd:no_stream", "type": "movie", "name": "Empty"},
                        {"id": "khd:hum1", "type": "movie", "name": "Human Drama", "genres": ["Drama"]},
                    ]
                }
            if "khd:anim1" in url:
                return {"streams": [{"url": "https://khd.local/anim1.m3u8"}]}
            if "khd:hum1" in url:
                return {"streams": [{"url": "https://khd.local/hum1.m3u8"}]}
            return {"streams": []}

        with patch("khdiamond_cloner._fetch_json", side_effect=_fake_fetch):
            picked = discover_khdiamond_streams("https://khd.local/u/1/manifest.json", max_items=2)

        self.assertEqual(len(picked), 2)
        self.assertEqual(picked[0]["kind"], "animation")
        self.assertEqual(picked[1]["kind"], "human")

    def test_merge_candidate_manifest_preserves_existing_and_adds_new(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            mpath.write_text(
                json.dumps(
                    {
                        "voices": [
                            {"archetype": "female_child", "candidate": 2, "local_file": "female_child__cand2.wav", "f0_hz": 230.8}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            merged = merge_candidate_manifest(
                mpath,
                [
                    {"archetype": "male_deep", "candidate": "khdv2_human1", "local_file": "male_deep__khdv2_human1.wav", "f0_hz": 108.5},
                    {"archetype": "female_warm", "candidate": "khdv2_human2", "local_file": "female_warm__khdv2_human2.wav", "f0_hz": 205.2},
                ],
            )
            files = [v["local_file"] for v in merged["voices"]]
            self.assertEqual(files, ["female_child__cand2.wav", "male_deep__khdv2_human1.wav", "female_warm__khdv2_human2.wav"])


if __name__ == "__main__":
    unittest.main()
