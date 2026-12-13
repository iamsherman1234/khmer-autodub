"""Unit tests for 14-voice LLM cast character & delivery tagger."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_cast_tagger import VALID_ARCHETYPES, tag_cues_with_llm
from srt_utils import parse_subtitles

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
from diarizer import CAST_SPECS


class TestLlmCastTagger(unittest.TestCase):
    def test_all_archetypes_match_cast_specs(self) -> None:
        self.assertEqual(set(VALID_ARCHETYPES), set(CAST_SPECS.keys()))

    def test_tags_and_merges_with_deliveries(self) -> None:
        cues = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:02,000\nកងទ័ពទាំងអស់\n\n"
            "2\n00:00:02,200 --> 00:00:03,500\nប្រុងប្រៀបវាយលុក!\n\n"
            "3\n00:00:03,600 --> 00:00:04,600\nទទួលបញ្ជា មេបញ្ជាការ!\n\n"
            "4\n00:00:05,000 --> 00:00:06,200\nស្តាប់ខ្ញុំណា...\n"
        )
        fake_json = json.dumps(
            [
                {"id": 1, "speaker": "Commander", "voice": "male_commander", "delivery": "urgent"},
                {"id": 2, "speaker": "Commander", "voice": "male_commander", "delivery": "urgent"},
                {"id": 3, "speaker": "Soldier_1", "voice": "male_brisk", "delivery": "urgent"},
                {"id": 4, "speaker": "Medic", "voice": "female_soft", "delivery": "soft"},
            ]
        )
        buf = io.StringIO()
        with (
            patch("llm_cast_tagger.call_chat_completion", return_value=fake_json),
            contextlib.redirect_stdout(buf),
        ):
            merged_cues, speakers, spk_map, deliveries = tag_cues_with_llm(
                cues,
                base_url="http://127.0.0.1:4041/v1",
                api_key="test",
                model="gemini-3-flash-preview",
            )

        self.assertIn("[llm-cast] Tagged batch 1/1 (4/4 cues, 3 speakers)", buf.getvalue())
        self.assertEqual(len(merged_cues), 3)
        self.assertEqual(merged_cues[0].text, "កងទ័ពទាំងអស់ ប្រុងប្រៀបវាយលុក!")
        self.assertEqual(speakers, ["Commander", "Soldier_1", "Medic"])
        self.assertEqual(deliveries, ["urgent", "urgent", "soft"])
        self.assertEqual(
            spk_map,
            {
                "Commander": "male_commander",
                "Soldier_1": "male_brisk",
                "Medic": "female_soft",
            },
        )


if __name__ == "__main__":
    unittest.main()
