"""
tests/test_value_verifier.py
============================
TDD test suite for semantic value-based verification (engine/value_verifier.py).
Compares parsed values (money, scales, kanji numerals, eras, dates, quarters,
signs, currencies, units) rather than raw digit strings, and guards against the
false-positive regressions that caused the 1dafbfe rollback.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.core import contains_japanese, verify_nmt_numbers
from engine.value_verifier import Verdict, verify_translation_values


class TestScaleAndMoneyValues(unittest.TestCase):
    def test_three_hundred_million_yen_rejects_scale_errors(self):
        for bad in ("3 billion yen", "3 million yen", "3 yen", "30 million yen"):
            with self.subTest(bad=bad):
                report = verify_translation_values("3億円", bad, direction="ja2en")
                self.assertEqual(report.verdict, Verdict.DEFINITE_MISMATCH)
                self.assertFalse(report.passed)
                # Legacy tuple wrapper must also reject
                ok, missing = verify_nmt_numbers("3億円", bad)
                self.assertFalse(ok)
                self.assertTrue(len(missing) > 0)

    def test_japanese_scale_error_matrix(self):
        cases = [
            ("500万円", "500 yen"),
            ("100億円", "100 million yen"),
            ("42億円", "42 billion yen"),
            ("50万円", "50 thousand yen"),
            ("売上は3億円から5億円に減少", "Sales increased from 3 billion yen to 5 billion yen"),
        ]
        for src, bad in cases:
            with self.subTest(src=src, bad=bad):
                report = verify_translation_values(src, bad, direction="ja2en")
                self.assertEqual(report.verdict, Verdict.DEFINITE_MISMATCH)

    def test_compound_and_kanji_equivalences_pass(self):
        cases = [
            ("3億5,000万円", "350 million yen"),
            ("3億5,000万円", "¥350,000,000"),
            ("3億5,000万円", "0.35 billion yen"),
            ("三億五千万円", "350 million yen"),
            ("１万２千円", "12,000 yen"),
            ("1兆円", "1 trillion yen"),
            ("42億円", "4.2 billion yen"),
            ("50万円", "500,000 yen"),
            ("50万円", "500k yen"),
            ("２０．５億円", "2.05 billion yen"),
        ]
        for src, good in cases:
            with self.subTest(src=src, good=good):
                report = verify_translation_values(src, good, direction="ja2en")
                self.assertEqual(report.verdict, Verdict.VERIFIED_OK, report.summary())

    def test_reverse_direction_en2ja_scale_equivalence(self):
        report = verify_translation_values("350 million yen", "3億5,000万円", direction="en2ja")
        self.assertEqual(report.verdict, Verdict.VERIFIED_OK, report.summary())

        bad = verify_translation_values("3.5 billion yen", "3億5,000万円", direction="en2ja")
        self.assertEqual(bad.verdict, Verdict.DEFINITE_MISMATCH)


class TestSignsCurrenciesPercentagesAndUnits(unittest.TestCase):
    def test_full_width_and_percent_equivalences(self):
        for good in ("12.5%", "12.5 percent", "12.5％"):
            with self.subTest(good=good):
                report = verify_translation_values("１２．５％", good, direction="ja2en")
                self.assertEqual(report.verdict, Verdict.VERIFIED_OK, report.summary())

        report_jp = verify_translation_values("15パーセント", "15%", direction="ja2en")
        self.assertEqual(report_jp.verdict, Verdict.VERIFIED_OK, report_jp.summary())

        plain_mismatch = verify_translation_values("15%", "15", direction="ja2en")
        self.assertEqual(plain_mismatch.verdict, Verdict.DEFINITE_MISMATCH)

    def test_explicit_sign_flip_is_definite_mismatch(self):
        neg_to_pos = verify_translation_values("-15%", "15%", direction="ja2en")
        self.assertEqual(neg_to_pos.verdict, Verdict.DEFINITE_MISMATCH)

        fw_neg_to_pos = verify_translation_values("－１５％", "15%", direction="ja2en")
        self.assertEqual(fw_neg_to_pos.verdict, Verdict.DEFINITE_MISMATCH)

        pos_to_neg = verify_translation_values("+5%", "-5%", direction="ja2en")
        self.assertEqual(pos_to_neg.verdict, Verdict.DEFINITE_MISMATCH)

        acct_black_tri = verify_translation_values("▲15%", "15%", direction="ja2en")
        self.assertEqual(acct_black_tri.verdict, Verdict.DEFINITE_MISMATCH)

        acct_ok = verify_translation_values("▲15%", "-15%", direction="ja2en")
        self.assertEqual(acct_ok.verdict, Verdict.VERIFIED_OK, acct_ok.summary())

    def test_accounting_white_triangle_warns_not_silent(self):
        # △ can occasionally be ambiguous outside strict financial tables -> NEEDS_CHECK
        report = verify_translation_values("△5%", "5%", direction="ja2en")
        self.assertIn(report.verdict, (Verdict.NEEDS_CHECK, Verdict.DEFINITE_MISMATCH))
        self.assertNotEqual(report.verdict, Verdict.VERIFIED_OK)

    def test_currency_swap_is_definite_mismatch(self):
        report = verify_translation_values("1,000円", "$1,000", direction="ja2en")
        self.assertEqual(report.verdict, Verdict.DEFINITE_MISMATCH)

        eur_swap = verify_translation_values("500万円", "€5,000,000", direction="ja2en")
        self.assertEqual(eur_swap.verdict, Verdict.DEFINITE_MISMATCH)

    def test_unit_conversions_and_bit_vs_byte_distinction(self):
        self.assertEqual(verify_translation_values("1 km", "1,000 m", direction="ja2en").verdict, Verdict.VERIFIED_OK)
        self.assertEqual(verify_translation_values("0.5 t", "500 kg", direction="ja2en").verdict, Verdict.VERIFIED_OK)
        self.assertEqual(verify_translation_values("500 kg", "500 kg", direction="ja2en").verdict, Verdict.VERIFIED_OK)
        self.assertEqual(
            verify_translation_values("500 kg", "500 g", direction="ja2en").verdict, Verdict.DEFINITE_MISMATCH
        )
        self.assertEqual(
            verify_translation_values("32 GB", "32 Gb", direction="ja2en").verdict, Verdict.DEFINITE_MISMATCH
        )


class TestStructuredDatesErasAndQuarters(unittest.TestCase):
    def test_month_day_swaps_caught(self):
        for src, bad in (
            ("10月1日", "January 10"),
            ("1月2日", "February 1"),
            ("2024年3月1日", "2024/1/3"),
            ("2024年10月5日", "May 10, 2024"),
        ):
            with self.subTest(src=src, bad=bad):
                report = verify_translation_values(src, bad, direction="ja2en")
                self.assertEqual(report.verdict, Verdict.DEFINITE_MISMATCH, report.summary())

    def test_japanese_eras_resolve_semantically(self):
        cases_ok = [
            ("令和6年4月1日", "April 1, 2024"),
            ("令和6年4月1日", "2024-04-01"),
            ("令和元年5月1日", "May 1, 2019"),
            ("平成30年12月31日", "December 31, 2018"),
            ("昭和55年", "1980"),
            ("㋿6年4月1日", "2024-04-01"),
            ("令和6年の売上", "Sales for Reiwa 6 (2024)"),
        ]
        for src, good in cases_ok:
            with self.subTest(src=src, good=good):
                report = verify_translation_values(src, good, direction="ja2en")
                self.assertNotEqual(report.verdict, Verdict.DEFINITE_MISMATCH, report.summary())

        wrong_year = verify_translation_values("令和6年4月1日", "April 1, 2006", direction="ja2en")
        self.assertEqual(wrong_year.verdict, Verdict.DEFINITE_MISMATCH)

    def test_quarter_equivalences_and_mismatches(self):
        for good in ("Q1 2024", "2024 1Q", "first quarter 2024", "1st quarter of 2024"):
            with self.subTest(good=good):
                report = verify_translation_values("2024年第1四半期", good, direction="ja2en")
                self.assertEqual(report.verdict, Verdict.VERIFIED_OK, report.summary())

        bad = verify_translation_values("2024年第1四半期", "Q2 2024", direction="ja2en")
        self.assertEqual(bad.verdict, Verdict.DEFINITE_MISMATCH)

    def test_identifiers_ignored(self):
        report = verify_translation_values("Model Q1_v2 and part_42M_rev1 weigh 500kg_v2", "Model Q1_v2 part_42M_rev1")
        self.assertEqual(report.verdict, Verdict.VERIFIED_OK, report.summary())


class TestRollbackRegressions1dafbfe(unittest.TestCase):
    """Phrases that caused endless regex patches or false reverts in 63cf8bf..9c2f953."""

    def test_modal_may_does_not_satisfy_quantity_five(self):
        report = verify_translation_values("5社が参加した。", "Several companies may participate.", direction="ja2en")
        self.assertEqual(report.verdict, Verdict.DEFINITE_MISMATCH)

    def test_ordinary_words_matching_month_names_do_not_false_alarm(self):
        cases = [
            ("Troops march forward in 2024", "Troops advanced in 2024", "en2ja"),
            ("June was promoted in 2024", "2024年に昇進した", "en2ja"),
            ("April was hired in 2024", "2024年に採用された", "en2ja"),
            ("An august institution in 2024", "2024年の威厳ある機関", "en2ja"),
            ("First, we must review the plan.", "まず、計画を見直す必要があります。", "en2ja"),
        ]
        for src, tgt, direction in cases:
            with self.subTest(src=src):
                report = verify_translation_values(src, tgt, direction=direction)
                self.assertNotEqual(report.verdict, Verdict.DEFINITE_MISMATCH, report.summary())

    def test_target_only_prose_number_warns_instead_of_reverting(self):
        report = verify_translation_values(
            "売上は好調です。", "Sales are strong in the first region.", direction="ja2en"
        )
        self.assertEqual(report.verdict, Verdict.NEEDS_CHECK)
        self.assertTrue(report.passed)  # Non-blocking warning: must not revert good prose

    def test_issue_descriptions_never_leak_japanese_source_text(self):
        report = verify_translation_values("3億円", "3 billion yen", direction="ja2en")
        self.assertEqual(report.verdict, Verdict.DEFINITE_MISMATCH)
        for issue in report.issues:
            self.assertFalse(contains_japanese(issue.expected), f"Japanese leaked in expected: {issue.expected}")
            self.assertFalse(contains_japanese(issue.found), f"Japanese leaked in found: {issue.found}")
            self.assertFalse(contains_japanese(issue.message), f"Japanese leaked in message: {issue.message}")


if __name__ == "__main__":
    unittest.main()
