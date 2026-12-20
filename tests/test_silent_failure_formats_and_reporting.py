"""
tests/test_silent_failure_formats_and_reporting.py
==================================================
TDD tests for format-layer silent failures, skipped document part inventory,
disabled PDF entry points, privacy-safe .report.json output, and honest UI/CLI
reporting.
"""

import json
import os
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.core import TranslationResult, contains_japanese
from engine.errors import ERROR_MESSAGES, ErrorCode, TranslatorError
from engine.preflight import run_preflight
from formats.docx_handler import DOCXHandler
from formats.pptx_handler import PPTXHandler
from formats.registry import DISABLED_EXTENSIONS, ENABLED_EXTENSIONS
from formats.xlsx_handler import XLSXHandler
from gui.controllers.translation_controller import TranslationController


class _EchoEnglishEngine:
    def __init__(self):
        self.seen_contexts: list[str | None] = []
        self.include_source_text = False

    def translate_chunk(
        self,
        text: str,
        direction: str,
        context: str | None = None,
        location_id: str = "doc",
        chunk_id: str = "0",
        review_log_path: str | None = None,
        log_cb=None,
    ):
        self.seen_contexts.append(context)
        return TranslationResult(text=f"EN:{len(text)}", was_translated=True, was_reverted=False, elapsed=0.001)

    def save_cache_atomically(self, log_cb=None):
        pass

    def flush_model(self):
        pass

    def log_needs_review(self, *args, **kwargs):
        pass


class TestXLSXSilentFailures(unittest.TestCase):
    def test_rph_furigana_excluded_from_shared_strings(self):
        ss_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1">'
            '<si><t>株式会社</t><rPh sb="0" eb="4"><t>カブシキガイシャ</t></rPh></si>'
            "</sst>"
        )
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sharedStrings.xml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(ss_xml)
            handler = XLSXHandler(_EchoEnglishEngine())
            strings = handler._parse_shared_strings(path)
            self.assertEqual(strings, ["株式会社"])

    def test_foo_tag_not_mistaken_for_formula_tag(self):
        ss_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1">'
            "<si><t>東京本社</t></si>"
            "</sst>"
        )
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="1">'
            '<c r="A1" t="s"><foo/><v>0</v></c>'
            "</row></sheetData></worksheet>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "in.xlsx")
            out_path = os.path.join(td, "out.xlsx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("xl/sharedStrings.xml", ss_xml)
                z.writestr("xl/worksheets/sheet1.xml", sheet_xml)
            handler = XLSXHandler(_EchoEnglishEngine())
            stats = handler.translate(in_path, out_path, "ja2en")
            self.assertEqual(stats["translated"], 1)

    def test_row_context_excludes_cell_coordinates_for_cache_reuse(self):
        ss_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="2" uniqueCount="2">'
            "<si><t>東京本社</t></si><si><t>承認済み</t></si>"
            "</sst>"
        )
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData>"
            '<row r="4"><c r="B4" t="s"><v>0</v></c><c r="D4" t="s"><v>1</v></c></row>'
            '<row r="7"><c r="B7" t="s"><v>0</v></c><c r="D7" t="s"><v>1</v></c></row>'
            "</sheetData></worksheet>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "repeat.xlsx")
            out_path = os.path.join(td, "repeat_out.xlsx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("xl/sharedStrings.xml", ss_xml)
                z.writestr("xl/worksheets/sheet1.xml", sheet_xml)
            engine = _EchoEnglishEngine()
            handler = XLSXHandler(engine)
            handler.translate(in_path, out_path, "ja2en")
            # Contexts for row 4 and row 7 must match (no B4:/B7: coordinate prefixes)
            self.assertEqual(len(engine.seen_contexts), 4)
            self.assertEqual(engine.seen_contexts[0], engine.seen_contexts[2])
            self.assertEqual(engine.seen_contexts[1], engine.seen_contexts[3])


class TestSkippedPartsFormattingLossAndReport(unittest.TestCase):
    def test_pptx_reports_skipped_notes_charts_and_flattened_mixed_bold(self):
        slide_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody>"
            '<a:p><a:r><a:rPr b="0"/><a:t>注意：</a:t></a:r>'
            '<a:r><a:rPr b="1"><a:solidFill><a:srgbClr val="FF0000"/></a:solidFill></a:rPr><a:t>厳禁</a:t></a:r></a:p>'
            "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
        )
        notes_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>発表者ノート</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>"
        )
        chart_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<c:chart><c:title><c:tx><c:rich><a:p><a:r><a:t>売上推移</a:t></a:r></a:p></c:rich></c:tx></c:title></c:chart>"
            "</c:chartSpace>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "deck.pptx")
            out_path = os.path.join(td, "deck_out.pptx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("ppt/slides/slide1.xml", slide_xml)
                z.writestr("ppt/notesSlides/notesSlide1.xml", notes_xml)
                z.writestr("ppt/charts/chart1.xml", chart_xml)
            handler = PPTXHandler(_EchoEnglishEngine())
            stats = handler.translate(in_path, out_path, "ja2en")
            self.assertEqual(stats["formatting_flattened"], 1)
            part_types = {p["part_type"] for p in stats["skipped_parts"]}
            self.assertIn("speaker_notes", part_types)
            self.assertIn("chart", part_types)
            report_path = stats["report_path"]
            self.assertTrue(os.path.isfile(report_path))
            with open(report_path, encoding="utf-8") as f:
                raw_json = f.read()
            self.assertFalse(contains_japanese(raw_json), "Privacy leak: Japanese leaked into .report.json")
            data = json.loads(raw_json)
            self.assertEqual(data["summary"]["formatting_flattened"], 1)

    def test_docx_reports_skipped_comments_and_mixed_bold_loss(self):
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p>"
            "<w:r><w:rPr/><w:t>注意：</w:t></w:r>"
            "<w:r><w:rPr><w:b/></w:rPr><w:t>厳禁</w:t></w:r>"
            "</w:p></w:body></w:document>"
        )
        comments_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:comment w:id="1"><w:p><w:r><w:t>確認依頼</w:t></w:r></w:p></w:comment>'
            "</w:comments>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "doc.docx")
            out_path = os.path.join(td, "doc_out.docx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("word/document.xml", doc_xml)
                z.writestr("word/comments.xml", comments_xml)
            handler = DOCXHandler(_EchoEnglishEngine())
            stats = handler.translate(in_path, out_path, "ja2en")
            self.assertEqual(stats["formatting_flattened"], 1)
            part_types = {p["part_type"] for p in stats["skipped_parts"]}
            self.assertIn("comment", part_types)
            self.assertTrue(os.path.isfile(stats["report_path"]))

    def test_xlsx_reports_skipped_sheet_tabs_comments_charts_and_drawings(self):
        wb_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="売上報告" sheetId="1"/></sheets></workbook>'
        )
        comments_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<comments xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<commentList><comment ref="A1"><text><t>注記</t></text></comment></commentList></comments>'
        )
        chart_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<c:chart><c:title><c:tx><c:rich><a:p><a:r><a:t>棒グラフ</a:t></a:r></a:p></c:rich></c:tx></c:title></c:chart>"
            "</c:chartSpace>"
        )
        drawing_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<xdr:twoCellAnchor><xdr:sp><xdr:txBody><a:p><a:r><a:t>図形メモ</a:t></a:r></a:p></xdr:txBody></xdr:sp></xdr:twoCellAnchor>"
            "</xdr:wsDr>"
        )
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData/></worksheet>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "book.xlsx")
            out_path = os.path.join(td, "book_out.xlsx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("xl/workbook.xml", wb_xml)
                z.writestr("xl/worksheets/sheet1.xml", sheet_xml)
                z.writestr("xl/comments1.xml", comments_xml)
                z.writestr("xl/charts/chart1.xml", chart_xml)
                z.writestr("xl/drawings/drawing1.xml", drawing_xml)
            handler = XLSXHandler(_EchoEnglishEngine())
            stats = handler.translate(in_path, out_path, "ja2en")
            part_types = {p["part_type"] for p in stats["skipped_parts"]}
            self.assertIn("sheet_tab_name", part_types)
            self.assertIn("comment", part_types)
            self.assertIn("chart", part_types)
            self.assertIn("drawing_shape", part_types)
            self.assertTrue(os.path.isfile(stats["report_path"]))

    def test_clean_docx_does_not_create_report_file(self):
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>簡単なテスト</w:t></w:r></w:p></w:body></w:document>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "clean.docx")
            out_path = os.path.join(td, "clean_out.docx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("word/document.xml", doc_xml)
            handler = DOCXHandler(_EchoEnglishEngine())
            stats = handler.translate(in_path, out_path, "ja2en")
            self.assertIsNone(stats.get("report_path"))

    def test_pptx_extract_slide_title_skips_self_closing_p_and_fld(self):
        slide_xml = (
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<p:txBody><a:p/><a:p><a:fld type="slidenum"><a:t>2</a:t></a:fld><a:r><a:t>Real Title</a:t></a:r></a:p>'
            "</p:txBody></p:sld>"
        )
        handler = PPTXHandler(_EchoEnglishEngine())
        self.assertEqual(handler._extract_slide_title(slide_xml), "Real Title")

    def test_pptx_inline_fld_does_not_leak_placeholder_marker(self):
        slide_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p>"
            "<a:r><a:t>スライド番号：</a:t></a:r>"
            '<a:fld id="{1}" type="slidenum"><a:t>3</a:t></a:fld>'
            "</a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
        )
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "fld.pptx")
            out_path = os.path.join(td, "fld_out.pptx")
            with zipfile.ZipFile(in_path, "w") as z:
                z.writestr("ppt/slides/slide1.xml", slide_xml)
            PPTXHandler(_EchoEnglishEngine()).translate(in_path, out_path, "ja2en")
            with zipfile.ZipFile(out_path, "r") as z:
                out_xml = z.read("ppt/slides/slide1.xml").decode("utf-8")
            self.assertNotIn("__FLD_", out_xml)
            self.assertIn("<a:fld", out_xml)

    def test_pdf_tiny_rect_and_scanned_pages_log_to_review_log(self):
        from formats.pdf_handler import PDFHandler

        class _FakeRect:
            def __init__(self, x0, y0=None, x1=None, y1=None):
                if y0 is None:
                    x0, y0, x1, y1 = x0
                self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
                self.width = x1 - x0
                self.height = y1 - y0
                self.is_empty = self.width <= 0 or self.height <= 0

            def __and__(self, other):
                return self

        class _FakePage:
            def __init__(self, has_text):
                self.has_text = has_text
                self.rect = _FakeRect(0, 0, 100, 100)

            def get_text(self, mode="text", **_kw):
                if mode == "dict":
                    if not self.has_text:
                        return {"blocks": []}
                    return {
                        "blocks": [
                            {
                                "type": 0,
                                "number": 0,
                                "bbox": [0, 0, 0.5, 0.5],
                                "lines": [{"spans": [{"text": "注意", "size": 10, "font": "F1", "color": 0}]}],
                            }
                        ]
                    }
                return "注意" if self.has_text else ""

        class _FakeDoc:
            def __init__(self):
                self._pages = [_FakePage(True), _FakePage(False), _FakePage(False)]

            def __len__(self):
                return len(self._pages)

            def __getitem__(self, idx):
                return self._pages[idx]

            def save(self, path, **_kw):
                with open(path, "wb") as f:
                    f.write(b"%PDF-1.4\n")

            def close(self):
                pass

        fake_fitz = MagicMock()
        fake_fitz.Rect = _FakeRect
        fake_fitz.open.return_value = _FakeDoc()

        logged_calls: list[dict] = []

        class _RecordingEngine(_EchoEnglishEngine):
            def log_needs_review(self, *args, **kwargs):
                logged_calls.append({"args": args, "kwargs": kwargs})

        with tempfile.TemporaryDirectory() as td:
            pdf_in = os.path.join(td, "in.pdf")
            pdf_out = os.path.join(td, "out.pdf")
            rev_log = os.path.join(td, "out.needs_review.log")
            with open(pdf_in, "wb") as f:
                f.write(b"%PDF-1.4\n")
            from unittest.mock import patch

            with patch.dict(sys.modules, {"fitz": fake_fitz}):
                stats = PDFHandler(_RecordingEngine()).translate(pdf_in, pdf_out, "ja2en", review_log_path=rev_log)
            self.assertEqual(stats["reverted"], 1)
            reasons = {c["kwargs"].get("reason_code") for c in logged_calls}
            self.assertIn("SKIPPED_SCANNED_PAGES", reasons)
            self.assertIn("TINY_TEXT_RECT", reasons)


class TestDisabledPDFAndHonestUI(unittest.TestCase):
    def test_pdf_disabled_in_enabled_extensions_and_preflight(self):
        self.assertNotIn(".pdf", ENABLED_EXTENSIONS)
        self.assertIn(".pdf", DISABLED_EXTENSIONS)
        with tempfile.TemporaryDirectory() as td:
            pdf_path = os.path.join(td, "sample.pdf")
            with open(pdf_path, "wb") as f:
                f.write(b"%PDF-1.4\n")
            with self.assertRaises(TranslatorError) as ctx:
                run_preflight(
                    model_name="gemma4:e2b-it-qat",
                    input_path=pdf_path,
                    output_path=os.path.join(td, "out.pdf"),
                    require_ollama=False,
                )
            self.assertEqual(ctx.exception.code, ErrorCode.E04)
            self.assertIn("disabled", ctx.exception.detail.lower())

    def test_error_e08_does_not_mention_argos(self):
        e08_text = " ".join(ERROR_MESSAGES[ErrorCode.E08].values()).lower()
        self.assertNotIn("argos", e08_text)

    def test_batch_summary_never_claims_clean_when_warnings_or_skipped_parts_exist(self):
        job = MagicMock()
        job.status.value = "completed"
        job.result = {
            "translated": 5,
            "reverted": 0,
            "skipped": 0,
            "total": 5,
            "warnings": 1,
            "formatting_flattened": 1,
            "skipped_parts": [
                {"part_type": "speaker_notes", "path": "ppt/notesSlides/notesSlide1.xml", "item_count": 1}
            ],
            "report_path": "",
        }
        job.review_log_path = ""
        job.output_path = ""
        job.started_at = 1.0
        job.completed_at = 2.0
        from engine.queue_manager import JobStatus

        job.status = JobStatus.COMPLETED

        ctrl = TranslationController.__new__(TranslationController)
        ctrl.queue = MagicMock()
        ctrl.queue.get_job.return_value = job
        summary = ctrl.get_batch_summary({"j1"})
        self.assertNotIn("clean translation", summary["formatted_text"].lower())
        self.assertIn("skipped", summary["formatted_text"].lower())

    def test_documents_view_enables_review_button_and_disables_pdf_in_source(self):
        # Verify DocumentsView source no longer sets self.review_btn = None
        view_path = os.path.join(os.path.dirname(__file__), "..", "gui", "views", "documents_view.py")
        with open(view_path, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("self.review_btn = None", src)


if __name__ == "__main__":
    unittest.main()
