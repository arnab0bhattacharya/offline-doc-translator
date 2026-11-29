"""
tests/test_bench.py
===================
Unit and integration tests for the cross-platform `bench/` harness,
OOXML/text error auditors, seal integrity, and two-run repeatability.
"""

import json
import os
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bench.auditors.ooxml_audit import audit_document_pair
from bench.auditors.text_audit import (
    check_cut_off_output,
    check_era_date,
    check_prohibition_polarity,
    check_scalar_tokens,
    count_wrapper_or_placeholder_leaks,
    parse_scaled_numeric_values,
)
from bench.corpus.generate import (
    DEFAULT_HELDOUT_DIR,
    compute_sha256_manifest,
    generate_public_corpus,
    verify_heldout_seal,
)
from bench.corpus.ooxml_builder import (
    DocxDocumentSpec,
    DocxParagraphSpec,
    DocxRunSpec,
    build_docx,
)
from bench.run import compare_reports, run_benchmark
from bench.runner import resolve_engines
from bench.system_probe import collect_system_report, resolve_madlad_dir_readonly, select_ollama_model


class TestBenchmarkSystemProbe(unittest.TestCase):
    """Tests cross-platform hardware, path, and model selection probing."""

    def test_resolve_madlad_dir_readonly_does_not_create_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            non_existent = os.path.join(td, "does_not_exist_models")
            with patch.dict(os.environ, {"MADLAD_MODELS_DIR": non_existent}, clear=False):
                resolved = resolve_madlad_dir_readonly()
            self.assertTrue(resolved.startswith(os.path.abspath(non_existent)))
            self.assertFalse(os.path.exists(non_existent))

    def test_select_ollama_model_auto_requires_pinned_unless_explicit(self):
        info_with_pinned = {
            "running": True,
            "models": [
                {"name": "other:1b", "size_bytes": 100},
                {"name": "gemma4:e2b-it-qat", "size_bytes": 200},
            ],
        }
        sel = select_ollama_model(info_with_pinned, requested_model="auto")
        self.assertTrue(sel["ready"])
        self.assertEqual(sel["model_name"], "gemma4:e2b-it-qat")
        self.assertTrue(sel["is_pinned_default"])

        info_other_only = {
            "running": True,
            "models": [{"name": "ingu627/exaone4.0:1.2b", "size_bytes": 812438918}],
        }
        sel2 = select_ollama_model(info_other_only, requested_model="auto")
        self.assertFalse(sel2["ready"])
        self.assertIn("ingu627/exaone4.0:1.2b", sel2["reason"])

        sel3 = select_ollama_model(info_other_only, requested_model="ingu627/exaone4.0:1.2b")
        self.assertTrue(sel3["ready"])
        self.assertEqual(sel3["model_name"], "ingu627/exaone4.0:1.2b")
        self.assertFalse(sel3["is_pinned_default"])

    def test_collect_system_report_and_require_real(self):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with (
            patch("bench.system_probe.probe_madlad_status", return_value={"ready": False, "disk_bytes": 0}),
            patch(
                "bench.system_probe.probe_ollama_status",
                return_value={"running": False, "models": [], "total_models_bytes": None, "error": "offline"},
            ),
        ):
            report = collect_system_report(project_root)
            self.assertIn("os", report)
            self.assertIn("hardware", report)
            self.assertIn("install_size", report)
            self.assertGreater(report["install_size"]["repo_source_bytes"], 0)

            engines = resolve_engines("auto", report, require_real=False)
            self.assertEqual(len(engines), 1)
            self.assertFalse(engines[0]["is_real_model"])

            with self.assertRaises(RuntimeError):
                resolve_engines("auto", report, require_real=True)


class TestBenchmarkCorpusAndSeal(unittest.TestCase):
    """Tests realistic OOXML corpus generation and held-out seal integrity."""

    def test_generate_public_corpus_structure(self):
        with tempfile.TemporaryDirectory() as td:
            generate_public_corpus(td)
            docx_path = os.path.join(td, "sop_contract_ja.docx")
            pptx_path = os.path.join(td, "q4_executive_deck_ja.pptx")
            xlsx_path = os.path.join(td, "fy_financial_report_ja.xlsx")
            exp_path = os.path.join(td, "expectations.json")

            for p in (docx_path, pptx_path, xlsx_path, exp_path):
                self.assertTrue(os.path.isfile(p), f"Missing generated file: {p}")

            with zipfile.ZipFile(docx_path) as zd:
                self.assertIsNone(zd.testzip())
                names = set(zd.namelist())
                self.assertIn("word/header1.xml", names)
                self.assertIn("word/footer1.xml", names)
                self.assertIn("word/footnotes.xml", names)
                self.assertIn("word/comments.xml", names)

            with zipfile.ZipFile(pptx_path) as zp:
                self.assertIsNone(zp.testzip())
                names = set(zp.namelist())
                self.assertIn("ppt/notesSlides/notesSlide1.xml", names)
                self.assertIn("ppt/charts/chart1.xml", names)

            with zipfile.ZipFile(xlsx_path) as zx:
                self.assertIsNone(zx.testzip())
                names = set(zx.namelist())
                self.assertIn("xl/charts/chart1.xml", names)
                self.assertIn("xl/comments1.xml", names)
                self.assertIn("<f>", zx.read("xl/worksheets/sheet1.xml").decode("utf-8"))

    def test_heldout_seal_intact_and_tamper_detection(self):
        ok, issues = verify_heldout_seal(DEFAULT_HELDOUT_DIR)
        self.assertTrue(ok, f"Repo heldout seal failed: {issues}")

        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, "sample.txt")
            with open(f1, "w", encoding="utf-8") as f:
                f.write("sealed")
            manifest = compute_sha256_manifest(td, ["sample.txt"])
            with open(os.path.join(td, ".sha256_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            ok1, _ = verify_heldout_seal(td)
            self.assertTrue(ok1)

            with open(f1, "w", encoding="utf-8") as f:
                f.write("tampered")
            ok2, issues2 = verify_heldout_seal(td)
            self.assertFalse(ok2)
            self.assertTrue(any("SHA-256 mismatch" in m for m in issues2))


class TestBenchmarkAuditors(unittest.TestCase):
    """Tests deterministic detection across all 4 error categories and L10n QA extras."""

    def test_scale_jpy_and_era_date_and_full_width_checks(self):
        vals_billion = parse_scaled_numeric_values(
            "Budget ceiling is 4.85 billion yen and emergency limit is 3.5 million yen."
        )
        self.assertTrue(any(abs(v - 4_850_000_000) < 1e6 for v in vals_billion))
        self.assertTrue(any(abs(v - 3_500_000) < 1e3 for v in vals_billion))

        vals_wrong = parse_scaled_numeric_values("Budget ceiling is 48.5 million yen and emergency limit is 350 yen.")
        self.assertFalse(any(abs(v - 4_850_000_000) < 1e6 for v in vals_wrong))

        era_spec = {"era": "Reiwa", "era_year": 6, "western_year": 2024, "month": 4, "day": 1}
        self.assertTrue(check_era_date("Effective date: April 1, 2024.", era_spec))
        self.assertTrue(check_era_date("Effective date: Reiwa 6, Apr 1.", era_spec))
        self.assertFalse(check_era_date("Effective date: April 1, 2006.", era_spec))

        missing = check_scalar_tokens(
            "Line １２ at Plant 3 achieved ９８．５％ (Tel 03-5555-0199).", ["3", "12", "98.5", "03", "5555", "0199"]
        )
        self.assertEqual(missing, [])

    def test_cutoff_leaks_and_polarity(self):
        long_spec = {"min_output_chars": 120, "tail_keywords_any": ["sign", "record"]}
        cut, reason = check_cut_off_output("長文" * 150, "Short cut output.", long_spec=long_spec)
        self.assertTrue(cut)
        self.assertEqual(reason, "below_min_length")

        ok_text = (
            "The supplier must inspect every batch carefully and complete manager sign-off in the record book. " * 2
        )
        cut2, _ = check_cut_off_output("長文" * 150, ok_text, long_spec=long_spec)
        self.assertFalse(cut2)

        self.assertEqual(count_wrapper_or_placeholder_leaks("Total is [[N0]] yen。"), 2)
        self.assertFalse(
            check_prohibition_polarity("Please open the cover while energized.", ["not", "never", "prohibit"])
        )
        self.assertTrue(
            check_prohibition_polarity("Do not open the cover while energized.", ["not", "never", "prohibit"])
        )

    def test_ooxml_audit_detects_mixed_bold_collapse_and_reverted_log(self):
        with tempfile.TemporaryDirectory() as td:
            in_docx = os.path.join(td, "in.docx")
            out_docx = os.path.join(td, "out.docx")
            review_log = os.path.join(td, "out.docx.needs_review.log")

            spec_in = DocxDocumentSpec(
                header_text="社内ヘッダー",
                footer_text="社内フッター",
                footnote_text="脚注テキスト",
                comment_text="コメント未翻訳テスト",
                paragraphs=[
                    DocxParagraphSpec(
                        runs=[
                            DocxRunSpec("注意：", bold=False),
                            DocxRunSpec("絶対に開けないでください。", bold=True, color_hex="C00000"),
                        ]
                    ),
                    DocxParagraphSpec(runs=[DocxRunSpec("予算は350万円です。")]),
                ],
            )
            build_docx(spec_in, in_docx)

            # Build simulated output where bold run collapsed to plain, 2nd para reverted verbatim, and comment untouched
            spec_out = DocxDocumentSpec(
                header_text="Internal Header",
                footer_text="Internal Footer",
                footnote_text="Footnote text",
                comment_text="コメント未翻訳テスト",
                paragraphs=[
                    DocxParagraphSpec(
                        runs=[DocxRunSpec("Caution: Do not open."), DocxRunSpec("", bold=True, color_hex="C00000")]
                    ),
                    DocxParagraphSpec(runs=[DocxRunSpec("予算は350万円です。")]),
                ],
            )
            build_docx(spec_out, out_docx)
            from engine.core import hash_text

            chunk_id = hash_text("予算は350万円です。")[:8]
            with open(review_log, "w", encoding="utf-8") as f:
                f.write(f"Location: document.xml | Chunk ID: {chunk_id}\nText Length: 11 chars | SHA-256: 000\n")

            doc_spec = {"format": "docx", "numeric_checks": [], "long_paragraph_checks": [], "prohibition_checks": []}
            audit = audit_document_pair(in_docx, out_docx, doc_spec, review_log_path=review_log)
            self.assertEqual(audit["lost_formatting"], 1)
            self.assertEqual(
                audit["untranslated_text"], 3
            )  # 1 reverted logged + 1 silent ("補足事項") + 1 skipped comment
            self.assertEqual(audit["untranslated_breakdown"]["reverted_logged"], 1)
            self.assertEqual(audit["untranslated_breakdown"]["skipped_part"], 1)
            self.assertEqual(audit["untranslated_breakdown"]["silent"], 1)
            self.assertTrue(audit["l10n_qa_diagnostics"]["review_log_privacy_ok"])


class TestBenchmarkRepeatability(unittest.TestCase):
    """Tests two consecutive fake runs produce identical counts/errors and schema."""

    def test_two_fake_runs_produce_matching_metrics_without_leaking_heldout(self):
        with tempfile.TemporaryDirectory() as td:
            out_a = os.path.join(td, "run_a.json")
            out_b = os.path.join(td, "run_b.json")
            rep = run_benchmark(
                requested_engine="fake",
                suite="all",
                repeats=2,
                json_out=out_a,
                quiet=True,
            )
            self.assertFalse(rep["engine_runs"][0]["engine"]["is_real_model"])
            repeats = rep["engine_runs"][0]["repeats"]
            self.assertEqual(len(repeats), 2)
            r1 = repeats[0]
            r2 = repeats[1]

            self.assertEqual(r1["overall"]["documents"], 6)
            self.assertEqual(r1["overall"]["model_calls"], r2["overall"]["model_calls"])
            self.assertEqual(r1["overall"]["error_counts"], r2["overall"]["error_counts"])

            # Verify heldout suite does not expose findings text list
            heldout_suite_1 = next(s for s in r1["suites"] if s["suite"] == "heldout_do_not_edit")
            self.assertTrue(heldout_suite_1["sealed"])
            for doc in heldout_suite_1["per_document"]:
                self.assertEqual(doc["audit"]["findings"], [])

            # Verify compare_reports helper works cleanly across two JSON files
            rep_b = {**rep, "engine_runs": [{**rep["engine_runs"][0], "repeats": [r2]}]}
            with open(out_b, "w", encoding="utf-8") as fb:
                json.dump(rep_b, fb)
            with open(out_a, encoding="utf-8") as fa:
                rep_a = json.load(fa)
            diff = compare_reports(rep_a, rep_b)
            entry = diff["compared_engines"][0]
            self.assertEqual(entry["model_calls_delta"], 0)
            for delta_val in entry["error_count_deltas"].values():
                self.assertEqual(delta_val, 0)


if __name__ == "__main__":
    unittest.main()
