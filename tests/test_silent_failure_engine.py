"""
tests/test_silent_failure_engine.py
===================================
TDD tests for silent failure paths in engine/core.py, engine/backend_llm.py,
and engine/backend_madlad.py:
  - NMT scale error revert + no cache poisoning + privacy-safe reason logging
  - Legacy poisoned cache rejection on read
  - Post-glossary verification order
  - LLM masking of commas, full-width decimals, signs, and post-unmask value check
  - LLM done_reason='length' truncation detection, <think> tag handling, error surfacing
  - MADLAD pre-splitting before 256-token cap, truncation detection, strict line zip
  - Mixed-language detection (々, ㋿, half-width katakana, CJK-adjacent Latin)
  - Residual Japanese detection in ja2en output and mixed-language en2ja warnings
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.backend_llm import LLMBackend
from engine.backend_madlad import MADLADBackend, split_for_nmt_limit
from engine.core import (
    TranslationEngine,
    TranslationMode,
    clean_llm_response,
    contains_japanese,
    contains_latin,
    hash_text,
    mask_numbers,
)
from engine.value_verifier import Verdict


class _ScriptedNMTBackend:
    name = "nmt"

    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def is_ready(self, direction: str) -> bool:
        return True

    def translate_single(self, text: str, direction: str) -> str:
        return self.mapping.get(text, f"Translated: {text}")


class _ScriptedLLMBackend:
    name = "llm"

    def __init__(self, response: str, meta: dict | None = None):
        self.response = response
        self.last_meta = meta or {}
        self.last_error = None

    def is_ready(self, direction: str) -> bool:
        return True

    def translate(self, text: str, direction: str, placeholder_map=None, context=None, log_cb=None):
        return self.response, 0.01


class TestEngineNMTSafety(unittest.TestCase):
    def test_nmt_scale_error_reverts_logs_reason_and_blocks_cache(self):
        src = "売上は3億円でした。"
        bad_backend = _ScriptedNMTBackend({src: "Sales were 3 billion yen."})
        with tempfile.TemporaryDirectory() as td:
            cache_file = os.path.join(td, "cache.json")
            review_log = os.path.join(td, "out.needs_review.log")
            engine = TranslationEngine(
                mode=TranslationMode.FAST_NMT,
                cache_file=cache_file,
                include_source_text=False,
            )
            engine.set_backend(bad_backend, mode=TranslationMode.FAST_NMT)
            res = engine.translate_chunk(
                src,
                direction="ja2en",
                location_id="slide1",
                chunk_id="c1",
                review_log_path=review_log,
            )
            self.assertFalse(res.was_translated)
            self.assertTrue(res.was_reverted)
            self.assertEqual(res.verdict, Verdict.DEFINITE_MISMATCH)
            self.assertEqual(res.text, src)

            key = hash_text(src)
            fp = engine._cache_fingerprint(None)
            self.assertIsNone(
                engine._cache_mgr.get(key=key, direction="ja2en", fingerprint=fp, mode=TranslationMode.FAST_NMT.value)
            )
            self.assertTrue(os.path.exists(review_log))
            with open(review_log, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Location: slide1 | Chunk ID: c1", content)
            self.assertIn("Reason:", content)
            self.assertFalse(contains_japanese(content), "Privacy leak: Japanese source appeared in review log")

    def test_nmt_poisoned_legacy_cache_rejected_and_retranslated(self):
        src = "売上は3億円でした。"
        good_backend = _ScriptedNMTBackend({src: "Sales were 300 million yen."})
        with tempfile.TemporaryDirectory() as td:
            cache_file = os.path.join(td, "cache.json")
            engine = TranslationEngine(mode=TranslationMode.FAST_NMT, cache_file=cache_file)
            engine.set_backend(good_backend, mode=TranslationMode.FAST_NMT)
            key = hash_text(src)
            fp = engine._cache_fingerprint(None)
            engine._cache_mgr.put(
                key=key,
                direction="ja2en",
                fingerprint=fp,
                value="Sales were 3 billion yen.",
                mode=TranslationMode.FAST_NMT.value,
            )
            res = engine.translate_chunk(src, direction="ja2en", location_id="s1", chunk_id="c1")
            self.assertTrue(res.was_translated)
            self.assertFalse(res.was_reverted)
            self.assertEqual(res.text, "Sales were 300 million yen.")
            self.assertEqual(res.source_backend, "nmt")

    def test_nmt_verification_runs_after_post_glossary(self):
        src = "売上は3億円でした。"
        # Raw NMT output is accurate (300 million yen), but glossary corrupts "million" -> "billion"
        backend = _ScriptedNMTBackend(
            {
                src: "Sales were 300 million yen.",
                "売上": "million",
            }
        )
        with tempfile.TemporaryDirectory() as td:
            cache_file = os.path.join(td, "cache.json")
            review_log = os.path.join(td, "out.needs_review.log")
            engine = TranslationEngine(
                mode=TranslationMode.FAST_NMT,
                cache_file=cache_file,
                glossary={"売上": "billion"},
            )
            engine.set_backend(backend, mode=TranslationMode.FAST_NMT)
            res = engine.translate_chunk(
                src, direction="ja2en", location_id="s1", chunk_id="c1", review_log_path=review_log
            )
            self.assertTrue(res.was_reverted)
            self.assertEqual(res.verdict, Verdict.DEFINITE_MISMATCH)

    def test_ja2en_residual_japanese_caught_and_logged(self):
        src = "四半期業績ハイライト"
        backend = _ScriptedNMTBackend({src: "Quarterly 業績 highlights"})
        with tempfile.TemporaryDirectory() as td:
            cache_file = os.path.join(td, "cache.json")
            review_log = os.path.join(td, "out.needs_review.log")
            engine = TranslationEngine(mode=TranslationMode.FAST_NMT, cache_file=cache_file)
            engine.set_backend(backend, mode=TranslationMode.FAST_NMT)
            res = engine.translate_chunk(
                src, direction="ja2en", location_id="slide2", chunk_id="c2", review_log_path=review_log
            )
            self.assertTrue(res.was_reverted)
            self.assertTrue(any(i.code == "UNTRANSLATED_TEXT" for i in res.issues))
            self.assertTrue(os.path.exists(review_log))


class TestEngineLLMSafety(unittest.TestCase):
    def test_mask_numbers_preserves_commas_fullwidth_decimals_and_signs(self):
        masked_comma, map_comma = mask_numbers("Total is 1,234 yen")
        self.assertEqual(len(map_comma), 1)
        self.assertEqual(list(map_comma.values()), ["1,234"])
        self.assertIn("[[N0]]", masked_comma)

        masked_fw, map_fw = mask_numbers("成長率は１２．５％です")
        self.assertEqual(len(map_fw), 1)

        masked_neg, map_neg = mask_numbers("増減 -15%")
        self.assertEqual(len(map_neg), 1)
        self.assertTrue(next(iter(map_neg.values())).startswith("-"))

    def test_llm_post_unmask_catches_scale_error_on_3_oku(self):
        src = "3億円"
        # LLM preserves [[N0]] so verify_placeholders alone would pass,
        # but changes 億円 -> billion yen!
        backend = _ScriptedLLMBackend("[[N0]] billion yen")
        with tempfile.TemporaryDirectory() as td:
            cache_file = os.path.join(td, "cache.json")
            review_log = os.path.join(td, "out.needs_review.log")
            engine = TranslationEngine(mode=TranslationMode.PURE_LLM, cache_file=cache_file)
            engine._llm_backend = backend
            res = engine.translate_chunk(
                src, direction="ja2en", location_id="doc", chunk_id="c1", review_log_path=review_log
            )
            self.assertTrue(res.was_reverted)
            self.assertEqual(res.verdict, Verdict.DEFINITE_MISMATCH)

    def test_clean_llm_response_strips_think_tags_and_flags_unclosed(self):
        self.assertEqual(
            clean_llm_response("<think>Wait, check scale.</think>\n300 million yen"),
            "300 million yen",
        )
        # Unclosed <think> should not leak partial reasoning as a valid translation
        backend = _ScriptedLLMBackend("<think>Still thinking about translation")
        with tempfile.TemporaryDirectory() as td:
            engine = TranslationEngine(mode=TranslationMode.PURE_LLM, cache_file=os.path.join(td, "c.json"))
            engine._llm_backend = backend
            res = engine.translate_chunk("売上", direction="ja2en", location_id="doc", chunk_id="c1")
            self.assertTrue(res.was_reverted)

    def test_ollama_backend_detects_length_truncation_and_records_errors(self):
        backend = LLMBackend(model_name="test-model")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"response": "Partial cut-off sentence", "done_reason": "length"}
        with patch("engine.backend_llm.requests.post", return_value=mock_resp):
            out, _ = backend.translate("長い文章", direction="ja2en", placeholder_map={})
        self.assertIsNone(out)
        self.assertTrue(backend.last_meta.get("output_truncated"))

        with patch("engine.backend_llm.requests.post", side_effect=TimeoutError("timed out")):
            out2, _ = backend.translate("短い文章", direction="ja2en", placeholder_map={})
        self.assertIsNone(out2)
        self.assertIn("timeout", str(backend.last_error or "").lower())


class TestMADLADLimitsAndSplitting(unittest.TestCase):
    def test_split_for_nmt_limit_splits_long_japanese_paragraph(self):
        long_para = "これは最初の重要なビジネス文書です。" * 25
        chunks = split_for_nmt_limit(long_para, max_chars=180)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), long_para)
        self.assertTrue(all(len(c) <= 180 for c in chunks))

    def test_madlad_flags_output_truncation_and_input_truncation(self):
        class _FakeSP:
            def encode_as_pieces(self, text):
                return ["▁" + ch for ch in text]

            def decode_pieces(self, pieces):
                return "".join(p.lstrip("▁") for p in pieces)

        class _FakeHyp:
            def __init__(self, tokens):
                self.hypotheses = [tokens]

        class _FakeTranslator:
            def translate_batch(self, batch, **kwargs):
                # Force 256 tokens (hit max_decoding_length without EOS)
                return [_FakeHyp(["▁x"] * kwargs["max_decoding_length"]) for _ in batch]

        with tempfile.TemporaryDirectory() as td:
            backend = MADLADBackend(model_dir=td)
            backend._sp_processor = _FakeSP()
            backend._translator = _FakeTranslator()
            backend._active_device = "cpu"
            with patch.object(backend, "_ensure_loaded"):
                out = backend.translate_batch(["短い文"], direction="ja2en")
        self.assertEqual(len(out), 1)
        self.assertTrue(backend.last_meta.get("output_truncated"))

    def test_madlad_multiline_count_mismatch_does_not_drop_lines(self):
        with tempfile.TemporaryDirectory() as td:
            backend = MADLADBackend(model_dir=td)
            # Return fewer lines than requested — must fall back or flag mismatch instead of zip(strict=False)
            with patch.object(backend, "translate_batch", side_effect=[["Line A"], ["Line A"], ["Line B"]]):
                out = backend.translate_single("行A\n行B", direction="ja2en")
        self.assertIn("Line B", out)


class TestMixedLanguageScriptDetection(unittest.TestCase):
    def test_contains_japanese_covers_iteration_ext_a_halfwidth_and_era_ligatures(self):
        for sample in ("人々", "㋿6年", "㍻30年", "ｶﾀｶﾅ", "𠮷野家"):
            with self.subTest(sample=sample):
                self.assertTrue(contains_japanese(sample))

    def test_contains_latin_detects_cjk_adjacent_and_fullwidth_latin(self):
        self.assertTrue(contains_latin("東京ABC本社"))
        self.assertTrue(contains_latin("ＡＢＣ株式会社"))

    def test_en2ja_mixed_language_skip_is_reported_as_issue(self):
        src = "Contact 東京本社 for 2025 pricing."
        with tempfile.TemporaryDirectory() as td:
            engine = TranslationEngine(mode=TranslationMode.FAST_NMT, cache_file=os.path.join(td, "c.json"))
            res = engine.translate_chunk(src, direction="en2ja", location_id="p1", chunk_id="c1")
            self.assertFalse(res.was_translated)
            self.assertEqual(res.verdict, Verdict.NEEDS_CHECK)
            self.assertTrue(any(i.code == "MIXED_LANG_SKIPPED" for i in res.issues))


class TestMockedBackendMetadataSafety(unittest.TestCase):
    def test_nmt_llm_and_batch_ignore_non_dict_mock_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. NMT single chunk with MagicMock backend
            nmt_backend = MagicMock()
            nmt_backend.name = "madlad"
            nmt_backend.translate.return_value = ("こんにちは世界", 0.2)
            nmt_engine = TranslationEngine(
                mode=TranslationMode.MACHINE_TRANSLATION,
                cache_file=os.path.join(td, "nmt.json"),
            )
            nmt_engine.set_backend(nmt_backend, mode=TranslationMode.MACHINE_TRANSLATION)
            res_nmt = nmt_engine.translate_chunk("Hello world", direction="en2ja", location_id="t1")
            self.assertTrue(res_nmt.was_translated)
            self.assertFalse(res_nmt.was_reverted)
            self.assertFalse(res_nmt.truncated)
            self.assertEqual(res_nmt.text, "こんにちは世界")
            self.assertEqual(res_nmt.verdict, Verdict.VERIFIED_OK)

            # 2. NMT empty output with MagicMock backend uses clean EMPTY_OUTPUT code
            nmt_backend.translate.return_value = ("", 0.1)
            res_empty = nmt_engine.translate_chunk("Second sentence", direction="en2ja", location_id="t2")
            self.assertTrue(res_empty.was_reverted)
            self.assertFalse(res_empty.truncated)
            self.assertEqual(res_empty.issues[0].code, "EMPTY_OUTPUT")
            self.assertEqual(res_empty.issues[0].message, "Backend returned empty output.")

            # 3. NMT batch path with MagicMock backend
            nmt_backend.translate_batch.return_value = ["おはようございます"]
            batch_res = nmt_engine.translate_nmt_batch(["Good morning"], direction="en2ja")
            self.assertIn("Good morning", batch_res)
            self.assertTrue(batch_res["Good morning"].was_translated)
            self.assertFalse(batch_res["Good morning"].truncated)
            self.assertEqual(batch_res["Good morning"].verdict, Verdict.VERIFIED_OK)

            # 4. LLM path with MagicMock backend
            llm_backend = MagicMock()
            llm_backend.name = "llm"
            llm_backend.translate.return_value = ("こんにちは世界", 0.3)
            llm_engine = TranslationEngine(
                mode=TranslationMode.AI_TRANSLATION,
                cache_file=os.path.join(td, "llm.json"),
            )
            llm_engine.set_backend(llm_backend, mode=TranslationMode.AI_TRANSLATION)
            res_llm = llm_engine.translate_chunk("Hello world", direction="en2ja", location_id="t3")
            self.assertTrue(res_llm.was_translated)
            self.assertFalse(res_llm.was_reverted)
            self.assertFalse(res_llm.truncated)
            self.assertEqual(res_llm.text, "こんにちは世界")
            self.assertEqual(res_llm.verdict, Verdict.VERIFIED_OK)


if __name__ == "__main__":
    unittest.main()
