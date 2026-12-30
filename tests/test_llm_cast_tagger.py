"""Unit tests for 14-voice LLM cast character & delivery tagger."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_cast_tagger import (
    VALID_ARCHETYPES,
    call_chat_completion,
    enforce_speaker_gender_consistency,
    resolve_model_chain,
    tag_cues_with_llm,
)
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

    def test_splits_failed_batch_in_half_and_recovers(self) -> None:
        srt = "\n".join(
            f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},800\nសួស្តី {i}\n"
            for i in range(1, 9)
        )
        cues = parse_subtitles(srt)

        def fake_call(_base, _key, _model, messages, **_kwargs):
            prompt = messages[1]["content"]
            tag_section = prompt.split("Cues to tag (output JSON for these ids):\n", 1)[1]
            ids = [int(line.split(".", 1)[0]) for line in tag_section.strip().splitlines()]
            if len(ids) > 4:
                raise urllib.error.HTTPError("http://127.0.0.1:4041/v1", 500, "Timeout", {}, None)
            return json.dumps(
                [
                    {"id": cid, "speaker": f"SPK_{cid}", "voice": "male_adult", "delivery": "normal"}
                    for cid in ids
                ]
            )

        buf = io.StringIO()
        with (
            patch("llm_cast_tagger.call_chat_completion", side_effect=fake_call),
            contextlib.redirect_stdout(buf),
        ):
            merged_cues, speakers, _spk_map, _deliv = tag_cues_with_llm(
                cues,
                base_url="http://127.0.0.1:4041/v1",
                api_key="test",
                model="gemini-3-flash-preview",
                batch_size=8,
            )

        self.assertEqual(len(merged_cues), 8)
        self.assertEqual(len(speakers), 8)
        self.assertIn("Splitting failed span 1-8", buf.getvalue())

    def test_429_cools_down_without_splitting_batch(self) -> None:
        class _Resp:
            def __init__(self, body: str) -> None:
                self._body = body.encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self) -> bytes:
                return self._body

        calls = 0

        def fake_urlopen(_req, timeout=75):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise urllib.error.HTTPError("http://127.0.0.1:4041/v1", 429, "Too Many", {}, None)
            return _Resp(json.dumps({"choices": [{"message": {"content": "ok"}}]}))

        sleeps: list[float] = []
        buf = io.StringIO()
        with (
            patch("llm_cast_tagger.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("llm_cast_tagger.time.sleep", side_effect=sleeps.append),
            contextlib.redirect_stdout(buf),
        ):
            out = call_chat_completion("http://127.0.0.1:4041/v1", "k", "m", [{"role": "user", "content": "hi"}])

        self.assertEqual(out, "ok")
        self.assertEqual(sleeps, [25.0])
        self.assertIn("Rate-limited (429)", buf.getvalue())

    def test_checkpoint_resume_skips_completed_batches(self) -> None:
        srt = "\n".join(
            f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},800\nសួស្តី {i}\n"
            for i in range(1, 5)
        )
        cues = parse_subtitles(srt)

        with tempfile.TemporaryDirectory() as tmp_str:
            ckpt = Path(tmp_str) / "ckpt.json"
            seen_batches: list[list[int]] = []

            def fail_second(_base, _key, _model, messages, **_kwargs):
                tag_section = messages[1]["content"].split("Cues to tag (output JSON for these ids):\n", 1)[1]
                ids = [int(line.split(".", 1)[0]) for line in tag_section.strip().splitlines()]
                seen_batches.append(ids)
                if 3 in ids:
                    raise urllib.error.HTTPError("http://127.0.0.1:4041/v1", 429, "Too Many", {}, None)
                return json.dumps(
                    [{"id": cid, "speaker": f"SPK_{cid}", "voice": "male_adult", "delivery": "normal"} for cid in ids]
                )

            with patch("llm_cast_tagger.call_chat_completion", side_effect=fail_second):
                with self.assertRaises(urllib.error.HTTPError):
                    tag_cues_with_llm(
                        cues,
                        base_url="http://127.0.0.1:4041/v1",
                        api_key="k",
                        model="m",
                        batch_size=2,
                        checkpoint_path=ckpt,
                        batch_delay_s=0.0,
                    )

            self.assertTrue(ckpt.exists())
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(saved["completed_until"], 2)

            seen_batches.clear()

            def succeed_all(_base, _key, _model, messages, **_kwargs):
                tag_section = messages[1]["content"].split("Cues to tag (output JSON for these ids):\n", 1)[1]
                ids = [int(line.split(".", 1)[0]) for line in tag_section.strip().splitlines()]
                seen_batches.append(ids)
                return json.dumps(
                    [{"id": cid, "speaker": f"SPK_{cid}", "voice": "male_adult", "delivery": "normal"} for cid in ids]
                )

            with patch("llm_cast_tagger.call_chat_completion", side_effect=succeed_all):
                merged, _spks, _map, _deliv = tag_cues_with_llm(
                    cues,
                    base_url="http://127.0.0.1:4041/v1",
                    api_key="k",
                    model="m",
                    batch_size=2,
                    checkpoint_path=ckpt,
                    batch_delay_s=0.0,
                )

            self.assertEqual(seen_batches, [[3, 4]])
            self.assertEqual(len(merged), 4)
            self.assertFalse(ckpt.exists())

    def test_multi_model_fallback_rotates_on_429_and_404(self) -> None:
        class _Resp:
            def __init__(self, body: str) -> None:
                self._body = body.encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self) -> bytes:
                return self._body

        tried: list[str] = []
        selected: list[str] = []

        def fake_urlopen(req, timeout=75):
            body = json.loads(req.data.decode("utf-8"))
            m = body["model"]
            tried.append(m)
            if m == "bad-404":
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            if m == "busy-429":
                raise urllib.error.HTTPError(req.full_url, 429, "Rate Limit", {}, None)
            return _Resp(json.dumps({"choices": [{"message": {"content": "ok-fallback"}}]}))

        with (
            patch("llm_cast_tagger.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("llm_cast_tagger.time.sleep") as mocked_sleep,
        ):
            out = call_chat_completion(
                "http://127.0.0.1:4041/v1",
                "k",
                "bad-404",
                [{"role": "user", "content": "hi"}],
                fallback_models=["busy-429", "gemini-3.6-flash"],
                on_model_selected=selected.append,
            )

        self.assertEqual(out, "ok-fallback")
        self.assertEqual(tried, ["bad-404", "busy-429", "gemini-3.6-flash"])
        self.assertEqual(selected, ["gemini-3.6-flash"])
        mocked_sleep.assert_not_called()

    def test_resolve_model_chain_filters_non_chat_models(self) -> None:
        fake_discovered = [
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
            "gemini-3.1-flash-lite-preview",
            "gemini-custom-chat",
        ]
        with (
            patch("llm_cast_tagger.discover_chat_models", return_value=fake_discovered),
            patch("llm_cast_tagger.read_env_value", side_effect=lambda k, _p: "gemini-3.6-flash" if k == "GEMINI_MODEL" else ""),
        ):
            chain = resolve_model_chain(None, "http://127.0.0.1:4041/v1", "k")

        self.assertEqual(chain[0], "gemini-3.6-flash")
        self.assertIn("gemini-3.1-flash-lite-preview", chain)
        self.assertEqual(chain[-1], "gemini-custom-chat")

    def test_enforce_speaker_gender_consistency(self) -> None:
        self.assertEqual(enforce_speaker_gender_consistency("Mr_Peabody", "female_warm"), "male_adult")
        self.assertEqual(enforce_speaker_gender_consistency("King_Arthur", "female_warrior"), "male_commander")
        self.assertEqual(enforce_speaker_gender_consistency("Mrs_Doubtfire", "male_deep"), "female_soft")
        self.assertEqual(enforce_speaker_gender_consistency("Queen_Marie", "male_elder"), "female_mature")
        self.assertEqual(enforce_speaker_gender_consistency("Social_Worker", "female_warm"), "female_warm")

    def test_metadata_cast_locks_ambiguous_speaker_gender_and_injects_prompt(self) -> None:
        meta_cast = [
            {"actor": "Ryan Gosling", "character": "Ryland Grace", "gender": "male", "suggested_archetype": "male_adult"},
            {"actor": "Sandra Hüller", "character": "Eva Stratt", "gender": "female", "suggested_archetype": "female_warrior"},
        ]
        cues = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:02,000\nសួស្តី\n\n"
            "2\n00:00:02,500 --> 00:00:03,500\nត្រៀមខ្លួន\n"
        )
        # Simulate LLM returning wrong gender for ambiguous character names ("Grace" / "Stratt")
        bad_json = json.dumps(
            [
                {"id": 1, "speaker": "Grace", "voice": "female_warm", "delivery": "normal"},
                {"id": 2, "speaker": "Stratt", "voice": "male_commander", "delivery": "urgent"},
            ]
        )
        seen_prompts = []

        def _fake_call(_base, _key, _model, messages, **_kw):
            seen_prompts.append(messages[1]["content"])
            return bad_json

        with patch("llm_cast_tagger.call_chat_completion", side_effect=_fake_call):
            _merged, _spks, spk_map, _deliv = tag_cues_with_llm(
                cues,
                base_url="http://127.0.0.1:4041/v1",
                api_key="test",
                model="gemini-3.1-flash-lite-preview",
                metadata_cast=meta_cast,
                batch_delay_s=0.0,
            )

        self.assertIn("Verified movie cast", seen_prompts[0])
        self.assertIn("Ryland Grace", seen_prompts[0])
        self.assertTrue(spk_map["Grace"].startswith("male_"))
        self.assertTrue(spk_map["Stratt"].startswith("female_"))

    def test_dual_turn_cues_mark_reply_for_speaker_switch(self) -> None:
        cues = parse_subtitles("1\n00:00:01,000 --> 00:00:03,000\n- សួស្តី។\n- សួស្តីលោក!\n")
        fake_resp = json.dumps(
            [
                {"id": 1, "speaker": "Grace", "voice": "male_adult", "delivery": "normal"},
                {"id": 2, "speaker": "Eva_Stratt", "voice": "female_warrior", "delivery": "normal"},
            ]
        )
        prompts = []

        def _cap(_b, _k, _m, messages, **_kw):
            prompts.append(messages[1]["content"])
            return fake_resp

        with patch("llm_cast_tagger.call_chat_completion", side_effect=_cap):
            merged, spks, _smap, _deliv = tag_cues_with_llm(
                cues,
                base_url="http://127.0.0.1:4041/v1",
                api_key="test",
                model="gemini-3.1-flash-lite-preview",
                batch_delay_s=0.0,
            )

        self.assertIn("[dual-turn reply]", prompts[0])
        self.assertEqual(spks, ["Grace", "Eva_Stratt"])
        self.assertEqual(len(merged), 2)

    def test_bilingual_source_hints_and_canonical_character_keys(self) -> None:
        cues = parse_subtitles(
            "1\n00:00:01,000 --> 00:00:02,500\nម៉ែ!\n\n"
            "2\n00:00:03,000 --> 00:00:04,500\nតោះទៅ!\n"
        )
        meta_cast = [
            {"actor": "Jess Hong", "character": "Jin Cheng", "gender": "female", "suggested_archetype": "female_warm"},
        ]
        source_map = {
            (1000, 2500): "Mom!",
            (3000, 4500): "[WOMAN] Let's go!",
        }
        # Deliberately return wrong male voice on a mother role ("Old_Mother" / "ម៉ែ")
        resp = json.dumps(
            [
                {"id": 1, "speaker": "Jin_Cheng", "voice": "female_warm", "delivery": "urgent"},
                {"id": 2, "speaker": "ម៉ែ", "voice": "male_commander", "delivery": "normal"},
            ]
        )
        seen: list[str] = []

        def _cap(_b, _k, _m, messages, **_kw):
            seen.append(messages[1]["content"])
            return resp

        with patch("llm_cast_tagger.call_chat_completion", side_effect=_cap):
            _m, _spks, spk_map, _d = tag_cues_with_llm(
                cues,
                base_url="http://127.0.0.1:4041/v1",
                api_key="test",
                model="gemini-3.1-flash-lite-preview",
                metadata_cast=meta_cast,
                source_cue_map=source_map,
                batch_delay_s=0.0,
            )
        self.assertIn("Jin_Cheng", seen[0])
        self.assertIn("[en: Mom!]", seen[0])
        self.assertIn("[en: [WOMAN] Let's go!]", seen[0])
        self.assertTrue(spk_map["ម៉ែ"].startswith("female_"))

    def test_acoustic_hint_includes_f0_and_system_prompt_rule(self) -> None:
        from llm_cast_tagger import _SYSTEM_PROMPT, _match_acoustic_hint
        from srt_utils import SubtitleCue

        cue = SubtitleCue(1, 1000, 2500, "សួស្តី")
        ac_with_f0 = {
            "cues": [{"start_ms": 1000, "end_ms": 2500}],
            "speakers": ["SPK_3"],
            "speaker_to_archetype": {"SPK_3": "male_deep"},
            "speaker_f0": {"SPK_3": 122.4},
            "cue_f0": [118.2],
        }
        self.assertEqual(_match_acoustic_hint(cue, ac_with_f0), " [audio=SPK_3/male_deep, 118Hz]")

        ac_spk_f0_only = dict(ac_with_f0, cue_f0=[None])
        self.assertEqual(_match_acoustic_hint(cue, ac_spk_f0_only), " [audio=SPK_3/male_deep, 122Hz]")

        ac_no_f0 = {
            "cues": [{"start_ms": 1000, "end_ms": 2500}],
            "speakers": ["SPK_3"],
            "speaker_to_archetype": {"SPK_3": "male_deep"},
        }
        self.assertEqual(_match_acoustic_hint(cue, ac_no_f0), " [audio=SPK_3/male_deep]")
        ac_invalid = dict(ac_with_f0, cue_valid=[False])
        self.assertEqual(_match_acoustic_hint(cue, ac_invalid), "")
        self.assertIn("age~47", _SYSTEM_PROMPT)

        # Neural v3 confidence-gated hints: high confidence includes gender + age, uncertain omits gender
        ac_neural_conf = {
            "cues": [{"start_ms": 1000, "end_ms": 2500}],
            "speakers": ["SPK_2"],
            "speaker_to_archetype": {"SPK_2": "male_adult"},
            "speaker_f0": {"SPK_2": 190.7},
            "speaker_gender": {"SPK_2": "male"},
            "speaker_gender_conf": {"SPK_2": 0.91},
            "speaker_age": {"SPK_2": 47},
            "cue_f0": [191.0],
        }
        self.assertEqual(_match_acoustic_hint(cue, ac_neural_conf), " [audio=SPK_2, male, age~47, 191Hz]")

        ac_neural_uncertain = dict(ac_neural_conf, speaker_gender_conf={"SPK_2": 0.48})
        self.assertEqual(_match_acoustic_hint(cue, ac_neural_uncertain), " [audio=SPK_2, 191Hz]")

    def test_diarizer_classify_speaker_clusters_neural_overrides_f0(self) -> None:
        import sys
        from pathlib import Path
        colab_dir = str(Path(__file__).resolve().parents[1] / "colab")
        if colab_dir not in sys.path:
            sys.path.insert(0, colab_dir)
        import diarizer

        # High-pitched male (191 Hz) + 68yo male must classify as male adult / male_elder (NOT female_young)
        res = diarizer.classify_speaker_clusters(
            final_speakers=["SPK_2", "SPK_2", "SPK_5", "SPK_5"],
            pitches=[190.7, 192.0, 128.0, 130.0],
            cue_gender_probs=[
                (0.05, 0.92, 0.03),
                (0.06, 0.90, 0.04),
                (0.03, 0.95, 0.02),
                (0.04, 0.94, 0.02),
            ],
            cue_ages=[46.0, 48.0, 68.0, 69.0],
        )
        self.assertEqual(res["speaker_gender"]["SPK_2"], "male")
        self.assertGreaterEqual(res["speaker_gender_conf"]["SPK_2"], 0.9)
        self.assertEqual(res["speaker_age"]["SPK_2"], 47)
        self.assertTrue(res["speaker_to_archetype"]["SPK_2"].startswith("male_"), res["speaker_to_archetype"])
        self.assertNotEqual(res["speaker_to_archetype"]["SPK_2"], "male_elder")
        self.assertEqual(res["speaker_to_archetype"]["SPK_5"], "male_elder")

    def test_cast_plan_cache_separates_audio_guided_and_diarize_cache_hit(self) -> None:
        import argparse
        import hashlib
        from unittest.mock import MagicMock
        import vps_run_colab as vrc
        from srt_utils import SubtitleCue

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            srt = td / "sub.srt"
            srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nសួស្តី\n", encoding="utf-8")
            cache_dir = td / "cache"
            cache_dir.mkdir()
            ac = {
                "cues": [{"start_ms": 1000, "end_ms": 3000, "text": "សួស្តី", "index": 1}],
                "speakers": ["SPK_0"],
                "speaker_to_archetype": {"SPK_0": "male_adult"},
                "speaker_f0": {"SPK_0": 125.0},
                "cue_f0": [125.0],
            }
            fake_cues = [SubtitleCue(1, 1000, 3000, "សួស្តី")]
            text_only_shared = {
                "cues": [{"index": 1, "start_ms": 1000, "end_ms": 3000, "text": "សួស្តី"}],
                "speakers": ["OldTextRole"],
                "speaker_to_archetype": {"OldTextRole": "female_warm"},
                "deliveries": ["normal"],
            }
            mock_autosub = MagicMock()
            mock_autosub.get_cast_plan.return_value = text_only_shared
            with (
                patch("vps_run_colab.AutosubClient", return_value=mock_autosub),
                patch(
                    "vps_run_colab.tag_cues_with_llm",
                    return_value=(fake_cues, ["NewAudioRole"], {"NewAudioRole": "male_adult"}, ["normal"]),
                ) as mock_tag,
            ):
                out_aud = vrc.load_or_build_cast_plan(
                    srt_local=srt,
                    title_hint="Test Movie",
                    max_seconds=None,
                    cache_dir=cache_dir,
                    out_path=td / "out_aud.json",
                    autosub_key="key123",
                    acoustic_diarize=ac,
                )
            self.assertEqual(mock_tag.call_count, 1)
            plan_aud = json.loads(out_aud.read_text(encoding="utf-8"))
            self.assertTrue(plan_aud.get("has_acoustic_diarize"))
            self.assertEqual(plan_aud["speaker_to_archetype"], {"NewAudioRole": "male_adult"})

            # Text-only call uses separate cache key (no |aud1) and can still use text-only shared plan
            with (
                patch("vps_run_colab.AutosubClient", return_value=mock_autosub),
                patch("vps_run_colab.tag_cues_with_llm") as mock_tag2,
            ):
                out_txt = vrc.load_or_build_cast_plan(
                    srt_local=srt,
                    title_hint="Test Movie",
                    max_seconds=None,
                    cache_dir=cache_dir,
                    out_path=td / "out_txt.json",
                    autosub_key="key123",
                    acoustic_diarize=None,
                )
            self.assertEqual(mock_tag2.call_count, 0)
            self.assertEqual(
                json.loads(out_txt.read_text(encoding="utf-8"))["speaker_to_archetype"],
                {"OldTextRole": "female_warm"},
            )

            # _run_colab_diarize returns cached file without calling pool.allocate_session
            srt_digest = hashlib.sha256(srt.read_bytes() + b"|None").hexdigest()[:12]
            diar_cache = cache_dir / f"diarize_v3_vid123_{srt_digest}.json"
            diar_cache.write_text(json.dumps(ac, ensure_ascii=False), encoding="utf-8")
            fake_pool = MagicMock()
            fake_args = argparse.Namespace(
                session="s", colab_bin="colab", gpu="T4", fallback_free_t4=False, colab_account=""
            )
            got = vrc._run_colab_diarize(
                audio_m4a=td / "a.m4a",
                srt_local=srt,
                max_seconds=None,
                vid_digest="vid123",
                pool=fake_pool,
                args=fake_args,
                colab_proxy="",
                tmp_dir=td,
                cache_dir=cache_dir,
            )
            self.assertEqual(got["speaker_f0"]["SPK_0"], 125.0)
            fake_pool.allocate_session.assert_not_called()

            # Incomplete diarize_v3 cache with empty speaker_gender {} must NOT be reused
            ac_incomplete = dict(ac, speaker_gender={})
            diar_cache.write_text(json.dumps(ac_incomplete, ensure_ascii=False), encoding="utf-8")
            fake_pool2 = MagicMock()
            fake_pool2.allocate_session.side_effect = RuntimeError("recompute_triggered")
            with self.assertRaisesRegex(RuntimeError, "recompute_triggered"):
                vrc._run_colab_diarize(
                    audio_m4a=td / "a.m4a",
                    srt_local=srt,
                    max_seconds=None,
                    vid_digest="vid123",
                    pool=fake_pool2,
                    args=fake_args,
                    colab_proxy="",
                    tmp_dir=td,
                    cache_dir=cache_dir,
                )
            fake_pool2.allocate_session.assert_called_once()

    def test_normalize_speaker_key_and_acoustic_reconciliation(self) -> None:
        from llm_cast_tagger import (
            normalize_speaker_key,
            reconcile_speakers_with_acoustics,
        )
        from srt_utils import SubtitleCue

        self.assertEqual(
            normalize_speaker_key("George Bedard \u2013 UA Executive"),
            normalize_speaker_key("George_Bedard_-_UA_Executive"),
        )
        canon = {"george_bedard_ua_executive": "George_Bedard_UA_Executive"}
        self.assertEqual(
            normalize_speaker_key("George Bedard \u2013 UA Executive", canon),
            "George_Bedard_UA_Executive",
        )

        cues = [
            SubtitleCue(index=1, start_ms=0, end_ms=1500, text="line1"),
            SubtitleCue(index=2, start_ms=1600, end_ms=3000, text="line2"),
            SubtitleCue(index=3, start_ms=3100, end_ms=4500, text="line3"),
            SubtitleCue(index=4, start_ms=4600, end_ms=6000, text="line4"),
            SubtitleCue(index=5, start_ms=6100, end_ms=7500, text="line5"),
        ]
        # Cue 2 mis-tagged as Sasha_Czack (female) on confident male SPK_9 (conf=0.91, 121Hz)
        # Cue 4 ping-pongs to Carl_Weathers while surrounded by Sylvester_Stallone on same SPK_9
        ac = {
            "cues": [{"start_ms": c.start_ms, "end_ms": c.end_ms} for c in cues],
            "speakers": ["SPK_9", "SPK_9", "SPK_9", "SPK_9", "SPK_9"],
            "cue_valid": [True, True, True, True, True],
            "speaker_gender": {"SPK_9": "male"},
            "speaker_gender_conf": {"SPK_9": 0.914},
            "speaker_f0": {"SPK_9": 121.2},
            "cue_f0": [121.0, 121.2, 120.5, 121.8, 122.0],
        }
        spks_in = ["Sylvester_Stallone", "Sasha_Czack", "Sylvester_Stallone", "Carl_Weathers", "Sylvester_Stallone"]
        s2a_in = {
            "Sylvester_Stallone": "male_adult",
            "Sasha_Czack": "female_warrior",
            "Carl_Weathers": "male_gruff",
        }
        fixed_spks, _fixed_map, g_fixes, c_fixes = reconcile_speakers_with_acoustics(
            cues, spks_in, s2a_in, ac
        )
        self.assertEqual(g_fixes, 1)
        self.assertEqual(c_fixes, 1)
        self.assertEqual(fixed_spks, ["Sylvester_Stallone"] * 5)


if __name__ == "__main__":
    unittest.main()
