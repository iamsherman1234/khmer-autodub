"""Unit tests for Voicebox-style KHDiamond cloner, archetype assignment, and manifest merge."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))

from extract_clean_khdiamond import _separate_stems, assign_cluster_archetypes
from khdiamond_cloner import (
    discover_khdiamond_streams,
    merge_candidate_manifest,
    resolve_khdiamond_item_stream,
    slice_remote_audio,
)


class TestKhdiamondCloner(unittest.TestCase):
    def test_assign_cluster_archetypes_distributes_distinct_speakers(self) -> None:
        human_clusters = [
            {"median_f0": 132.0, "count": 8},
            {"median_f0": 186.0, "count": 6},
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

        balanced_male = assign_cluster_archetypes(
            [{"median_f0": 130.0, "count": 4}, {"median_f0": 125.0, "count": 3}],
            kind="human",
            existing_counts={"male_adult": 11, "male_deep": 2, "male_brisk": 3, "male_young": 3, "male_commander": 1},
        )
        self.assertEqual(set(balanced_male), {"male_gruff", "male_elder"})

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
                return {
                    "streams": [
                        {"url": "https://khd.local/proxy/hls/master.m3u8?p=1&n=trailer&ty=mov"},
                        {"url": "https://khd.local/anim1.m3u8?n=1"},
                    ]
                }
            if "khd:hum1" in url:
                return {"streams": [{"url": "https://khd.local/hum1.m3u8"}]}
            return {"streams": []}

        with patch("khdiamond_cloner._fetch_json", side_effect=_fake_fetch):
            picked = discover_khdiamond_streams("https://khd.local/u/1/manifest.json", max_items=2)
            resolved = resolve_khdiamond_item_stream("https://khd.local/u/1/manifest.json", "khd:anim1", "animation")

        self.assertEqual(len(picked), 2)
        self.assertEqual(picked[0]["kind"], "animation")
        self.assertEqual(picked[0]["url"], "https://khd.local/anim1.m3u8?n=1")
        self.assertEqual(picked[1]["kind"], "human")
        self.assertEqual(resolved["url"], "https://khd.local/anim1.m3u8?n=1")
        self.assertEqual(resolved["kind"], "animation")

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

    def test_separate_stems_decodes_m4a_to_wav_before_demucs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m4a = root / "anim1.m4a"
            m4a.write_bytes(b"fake")
            demucs_dir = root / "demucs"
            seen_cmds: list[list[str]] = []

            def _fake_check_call(cmd, *args, **kwargs):
                seen_cmds.append(list(cmd))
                if cmd[0] == "ffmpeg":
                    Path(cmd[-1]).write_bytes(b"RIFF")
                return 0

            with patch("extract_clean_khdiamond.subprocess.check_call", side_effect=_fake_check_call):
                voc, no_voc = _separate_stems(m4a, demucs_dir)

            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_cmds[0][0], "ffmpeg")
            self.assertTrue(seen_cmds[0][-1].endswith("anim1.wav"))
            self.assertIn("demucs", seen_cmds[1])
            self.assertTrue(seen_cmds[1][-1].endswith("anim1.wav"))
            self.assertFalse(Path(seen_cmds[0][-1]).exists())
            self.assertEqual(voc, demucs_dir / "htdemucs" / "anim1" / "vocals.wav")
            self.assertEqual(no_voc, demucs_dir / "htdemucs" / "anim1" / "no_vocals.wav")

    def test_slice_remote_audio_retries_earlier_offset_when_short(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clip.m4a"
            calls: list[int] = []

            def _fake_ffmpeg(url: str, out_m4a: Path, offset_sec: int, duration_sec: int) -> None:
                calls.append(offset_sec)
                out_m4a.write_bytes(b"m4a")

            with (
                patch("khdiamond_cloner._run_audio_slice_ffmpeg", side_effect=_fake_ffmpeg),
                patch("khdiamond_cloner.probe_media_duration_ms", side_effect=[2000, 180000]),
            ):
                res = slice_remote_audio("https://khd.local/stream.m3u8", out, offset_sec=600, duration_sec=240)

            self.assertEqual(res, out)
            self.assertEqual(calls, [600, 300])


if __name__ == "__main__":
    unittest.main()
