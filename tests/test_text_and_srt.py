"""Unit tests for SRT/VTT parsing and Khmer TTS text normalization."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khmer_text import (
    expand_khmer_reduplication,
    integer_to_khmer,
    is_music_lyric_cue,
    is_nonverbal_vocal_cue,
    is_passthrough_vocal_cue,
    normalize_khmer_for_tts,
)
from srt_utils import (
    compute_cue_windows,
    merge_speaker_cues,
    parse_subtitles,
    split_dual_speaker_cues,
)


class TestSrtUtils(unittest.TestCase):
    def test_parse_srt_and_strip_tags(self) -> None:
        srt = (
            "1\n"
            "00:00:01,000 --> 00:00:03,000\n"
            "<i>សួស្តី</i> អ្នកទាំងអស់គ្នា!\n\n"
            "2\n"
            "00:00:03,500 --> 00:00:05,000\n"
            "{\\an8}ប្រញាប់ឡើង។\n"
        )
        cues = parse_subtitles(srt)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].start_ms, 1000)
        self.assertEqual(cues[0].end_ms, 3000)
        self.assertEqual(cues[0].text, "សួស្តី អ្នកទាំងអស់គ្នា!")
        self.assertEqual(cues[1].text, "ប្រញាប់ឡើង។")

    def test_parse_vtt_skips_header_and_notes(self) -> None:
        vtt = (
            "WEBVTT\n\n"
            "NOTE pending line\n\n"
            "00:01.000 --> 00:02.500\n"
            "តោះទៅ!\n"
        )
        cues = parse_subtitles(vtt)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].start_ms, 1000)
        self.assertEqual(cues[0].end_ms, 2500)
        self.assertEqual(cues[0].text, "តោះទៅ!")

    def test_compute_cue_windows_borrows_only_safe_slack(self) -> None:
        cues = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:02,000\nA\n\n"
            "2\n00:00:02,600 --> 00:00:04,000\nB\n\n"
            "3\n00:00:04,050 --> 00:00:05,000\nC\n"
        )
        windows = compute_cue_windows(cues, max_borrow_ms=350, min_gap_ms=80)
        # Cue 1 has 600ms gap -> 520ms safe slack -> capped at 350ms => 1350ms
        self.assertEqual(windows[0], 1350)
        # Cue 2 has 50ms gap (< 80ms min_gap) -> no borrowing => 1400ms
        self.assertEqual(windows[1], 1400)
        # Cue 3 is last -> 950ms
        self.assertEqual(windows[2], 950)

        # When different speakers talk back-to-back, allow natural overlap and 900ms floor
        short_conv = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:01,550\nសួស្តី\n\n"
            "2\n00:00:01,550 --> 00:00:02,200\nចាស\n\n"
            "3\n00:00:02,200 --> 00:00:03,000\nបាទ\n"
        )
        conv_wins = compute_cue_windows(short_conv, speakers=["Male", "Female", "Female"])
        self.assertGreaterEqual(conv_wins[0], 1000)
        self.assertEqual(conv_wins[1], 650)

        from srt_utils import split_dual_speaker_cues_with_pairs

        mixed_turn = parse_subtitles("1\n00:00:01,000 --> 00:00:03,000\nតើអ្នកទៅទេ? - ចាស ទៅ។\n")
        parts, reply_idxs = split_dual_speaker_cues_with_pairs(mixed_turn)
        self.assertEqual([p.text for p in parts], ["តើអ្នកទៅទេ?", "ចាស ទៅ។"])
        self.assertEqual(reply_idxs, {1})

        asymmetric_turn = parse_subtitles(
            "1\n00:00:04,000 --> 00:00:06,200\n<i>ប៉ា មើលនោះ</i>\n- កុំទៅជិត!\n"
        )
        asym_parts, asym_replies = split_dual_speaker_cues_with_pairs(asymmetric_turn)
        self.assertEqual([p.text for p in asym_parts], ["ប៉ា មើលនោះ", "កុំទៅជិត!"])
        self.assertEqual(asym_replies, {1})

        trio_turn = parse_subtitles(
            "1\n00:00:07,000 --> 00:00:07,540\n- តោះទៅ!\n- ចាំខ្ញុំផង!\n- ប្រញាប់ឡើង!\n"
        )
        trio_parts, trio_replies = split_dual_speaker_cues_with_pairs(trio_turn)
        self.assertEqual([p.text for p in trio_parts], ["តោះទៅ!", "ចាំខ្ញុំផង!", "ប្រញាប់ឡើង!"])
        self.assertEqual(trio_replies, {1, 2})

    def test_split_dual_speaker_and_merge_same_speaker(self) -> None:
        cues = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:03,000\n-អត់ទេ -ម៉េចអញ្ចឹង?\n\n"
            "2\n00:00:04,000 --> 00:00:05,500\nរឿងរ៉ាវយើងចាប់ផ្តើម\n\n"
            "3\n00:00:05,700 --> 00:00:07,500\nនៅពីលើទីក្រុងញូវយ៉ក។\n"
        )
        split_cues = split_dual_speaker_cues(cues)
        self.assertEqual(len(split_cues), 4)
        self.assertEqual(split_cues[0].text, "អត់ទេ")
        self.assertEqual(split_cues[1].text, "ម៉េចអញ្ចឹង?")

        merged_cues, merged_spk, merged_deliv = merge_speaker_cues(
            split_cues, ["SPK_A", "SPK_B", "SPK_A", "SPK_A"]
        )
        self.assertEqual(len(merged_cues), 3)
        self.assertEqual(merged_spk, ["SPK_A", "SPK_B", "SPK_A"])
        self.assertEqual(merged_deliv, ["normal", "normal", "normal"])
        self.assertEqual(merged_cues[2].text, "រឿងរ៉ាវយើងចាប់ផ្តើម នៅពីលើទីក្រុងញូវយ៉ក។")
        self.assertEqual(merged_cues[2].start_ms, 4000)
        self.assertEqual(merged_cues[2].end_ms, 7500)

        # Do not merge when delivery shifts from normal to urgent
        no_merge_cues, _, no_merge_deliv = merge_speaker_cues(
            split_cues[2:], ["SPK_A", "SPK_A"], deliveries=["normal", "urgent"]
        )
        self.assertEqual(len(no_merge_cues), 2)
        self.assertEqual(no_merge_deliv, ["normal", "urgent"])


class TestKhmerText(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(integer_to_khmer(0), "សូន្យ")
        self.assertEqual(integer_to_khmer(26), "ម្ភៃប្រាំមួយ")
        self.assertEqual(integer_to_khmer(100), "មួយរយ")
        self.assertEqual(integer_to_khmer(2026), "ពីរពាន់ម្ភៃប្រាំមួយ")

    def test_normalize_numbers_percent_and_time(self) -> None:
        self.assertEqual(
            normalize_khmer_for_tts("ឆ្នាំ 2026 ជោគជ័យ 100% នៅម៉ោង 8:30"),
            "ឆ្នាំ ពីរពាន់ម្ភៃប្រាំមួយ ជោគជ័យ មួយរយ ភាគរយ នៅម៉ោង ម៉ោង ប្រាំបី សាមសិប នាទី",
        )
        self.assertEqual(
            normalize_khmer_for_tts("«ឆ្នាំ ២០២៦»"),
            "ឆ្នាំ ពីរពាន់ម្ភៃប្រាំមួយ",
        )
        self.assertTrue(is_music_lyric_cue("♪ គឺការចេះលះបង់ ♪"))
        self.assertFalse(is_music_lyric_cue("អាឡិចសី?"))

    def test_nonverbal_laugh_reaction_passthrough_and_stripping(self) -> None:
        self.assertTrue(is_nonverbal_vocal_cue("[laughs]"))
        self.assertTrue(is_nonverbal_vocal_cue("(chuckles)"))
        self.assertTrue(is_nonverbal_vocal_cue("(សើច)"))
        self.assertTrue(is_nonverbal_vocal_cue("*sighs*"))
        self.assertTrue(is_nonverbal_vocal_cue("ហាហា!"))
        self.assertTrue(is_passthrough_vocal_cue("[gasps]"))
        self.assertFalse(is_nonverbal_vocal_cue("[laughs] ពិតមែនឬ?"))
        self.assertEqual(normalize_khmer_for_tts("[laughs] អរគុណច្រើន! (sighs)"), "អរគុណច្រើន!")

        cues = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:02,000\n[laughs]\n\n"
            "2\n00:00:02,100 --> 00:00:03,500\nពិតមែនឬ!\n"
        )
        merged, spks, _ = merge_speaker_cues(cues, ["SPK_A", "SPK_A"])
        self.assertEqual(len(merged), 2)
        self.assertEqual(spks, ["SPK_A", "SPK_A"])

    def test_normalize_strips_slash_alternative_translations(self) -> None:
        self.assertEqual(
            normalize_khmer_for_tts("តើអូនឈ្មោះអ្វីដែរ? / ឯងឈ្មោះអ្វី?"),
            "តើអូនឈ្មោះអ្វីដែរ?",
        )

    def test_expand_khmer_reduplication_for_tts(self) -> None:
        # LO's exact cases
        self.assertEqual(
            normalize_khmer_for_tts("អូ ចាំតិចៗ ចាំមួយភ្លែតសិន។"),
            "អូ ចាំតិច ចាំតិច ចាំមួយភ្លែតសិន។",
        )
        self.assertEqual(normalize_khmer_for_tts("ទីណាៗ?"), "ទីណា ទីណា?")
        self.assertEqual(normalize_khmer_for_tts("ទីណាៗក៏បានដែរ"), "ទីណា ទីណា ក៏បានដែរ")

        # Standalone vs glued តិចៗ
        self.assertEqual(normalize_khmer_for_tts("និយាយតិចៗ"), "និយាយតិច តិច")
        self.assertEqual(normalize_khmer_for_tts("ចាំតិចៗ"), "ចាំតិច ចាំតិច")

        # Real movie subtitle phrases & multi-syllable words
        self.assertEqual(expand_khmer_reduplication("ប៉ាដឹងហើយៗ..."), "ប៉ាដឹងហើយ ដឹងហើយ...")
        self.assertEqual(expand_khmer_reduplication("បានហើយៗ"), "បានហើយ បានហើយ")
        self.assertEqual(expand_khmer_reduplication("ចូលមកៗ។"), "ចូលមក ចូលមក។")
        self.assertEqual(expand_khmer_reduplication("ម្តងទៀតៗ។"), "ម្តងទៀត ម្តងទៀត។")
        self.assertEqual(expand_khmer_reduplication("បន្តិចម្តងៗ"), "បន្តិចម្តង បន្តិចម្តង")
        self.assertEqual(expand_khmer_reduplication("បន្តិចម្ដងៗ"), "បន្តិចម្ដង បន្តិចម្ដង")
        self.assertEqual(expand_khmer_reduplication("នីមួយៗ"), "នីមួយ នីមួយ")
        self.assertEqual(expand_khmer_reduplication("អត់ទេៗៗៗៗ។"), "អត់ទេ អត់ទេ អត់ទេ។")
        self.assertEqual(expand_khmer_reduplication("តោះៗៗ..."), "តោះ តោះ តោះ...")
        self.assertEqual(expand_khmer_reduplication("ពិបាកៗ"), "ពិបាក ពិបាក")
        self.assertEqual(expand_khmer_reduplication("ធម្មតាៗ"), "ធម្មតា ធម្មតា")

        # Glued single-syllable & bantoc-coda preservation
        self.assertEqual(
            normalize_khmer_for_tts("ខ្ញុំត្រូវហូបបាយសាលាអន់ៗ។"),
            "ខ្ញុំត្រូវហូបបាយសាលាអន់ អន់។",
        )
        self.assertEqual(
            normalize_khmer_for_tts("រឿងល្អៗច្រើនណាស់!"),
            "រឿងល្អ ល្អ ច្រើនណាស់!",
        )
        self.assertEqual(
            normalize_khmer_for_tts("កូនៗខ្ញុំនៅក្នុងឡានទេ"),
            "កូន កូន ខ្ញុំនៅក្នុងឡានទេ",
        )

        # Stage direction stripping still runs before reduplication expansion
        self.assertEqual(normalize_khmer_for_tts("(តិចៗ) កុំប្រាប់អ្នកណា"), "កុំប្រាប់អ្នកណា")


if __name__ == "__main__":
    unittest.main()
