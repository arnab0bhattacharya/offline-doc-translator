"""
formats/pptx_handler.py
=======================
PowerPoint (.pptx) format handler.
Performs surgical XML manipulation on ppt/slides/slide*.xml.
Extracts slide title/header as contextual reference to eliminate pronoun/subject ambiguity.
Emits paragraph-level live progress and telemetry.
"""

import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from typing import Any

from engine.core import supports_nmt_batch
from engine.errors import ErrorCode, TranslatorError
from engine.safety_report import SafetyReport
from engine.value_verifier import Verdict, VerificationIssue
from formats.base import XML_TAG_ATTRS, BaseFormatHandler
from formats.part_inventory import scan_skipped_ooxml_parts
from formats.xml_utils import parse_xml_safely


class PPTXHandler(BaseFormatHandler):
    """Handles translation of PowerPoint presentations (.pptx)."""

    def _extract_slide_title(self, xml_str: str) -> str | None:
        """Heuristically extracts the first non-empty text paragraph (excluding self-closing <a:p/> and <a:fld>)."""
        cleaned = re.sub(rf"<a:fld\b{XML_TAG_ATTRS}>.*?</a:fld>", "", xml_str, flags=re.DOTALL)
        p_pattern = re.compile(rf"<a:p\b{XML_TAG_ATTRS}(?<!/)>(.*?)</a:p>", re.DOTALL)
        for p_match in p_pattern.finditer(cleaned):
            full_text, _ = self.extract_paragraph_text_nodes(p_match.group(1), tag_prefix="a")
            full_text = full_text.strip()
            if full_text and len(full_text) > 2:
                return full_text
        return None

    def _count_translatable_paragraphs(self, slides_path: str, direction: str) -> int:
        """Counts total translatable paragraphs across all slides."""
        total = 0
        if not os.path.exists(slides_path):
            return 0

        for f in os.listdir(slides_path):
            if not (f.startswith("slide") and f.endswith(".xml")):
                continue
            slide_file = os.path.join(slides_path, f)
            self.validate_xml_part_size(slide_file)
            with open(slide_file, encoding="utf-8") as file:
                xml_str = file.read()
            total += self.count_translatable_paragraphs_in_xml(xml_str, tag_prefix="a", direction=direction)
        return total

    def _process_slide_xml(
        self,
        xml_str: str,
        slide_name: str,
        direction: str,
        review_log_path: str | None,
        stats: dict[str, int],
        slide_title: str | None,
        progress_state: dict[str, Any],
        progress_cb: Callable[[int, int, str], None] | None,
        log_cb: Callable[[str], None] | None,
        cancel_event: threading.Event | None = None,
        extra_nsmap: dict[str, str] | None = None,
        safety_report: SafetyReport | None = None,
        doc_unique_results: dict | None = None,
    ) -> str:
        # 1. Protect <a:fld> blocks
        fld_pattern = re.compile(rf"<a:fld\b{XML_TAG_ATTRS}>.*?</a:fld>", re.DOTALL)
        flds: dict[str, str] = {}

        def fld_repl(m):
            key = f"__FLD_{len(flds)}__"
            flds[key] = m.group(0)
            return key

        xml_str = fld_pattern.sub(fld_repl, xml_str)

        # 2. Extract and translate paragraphs
        p_open = rf"<a:p\b{XML_TAG_ATTRS}(?<!/)>"
        innermost_p_pattern = re.compile(
            rf"({p_open})((?:(?!{p_open}).)*?)(</a:p>)",
            re.DOTALL,
        )
        placeholders: dict[str, str] = {}
        placeholder_idx = 0

        current_xml = xml_str
        while True:
            matches = list(innermost_p_pattern.finditer(current_xml))
            if not matches:
                break

            new_xml = []
            last_idx = 0
            for match in matches:
                if cancel_event and cancel_event.is_set():
                    raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

                p_start = match.group(1)
                p_content = match.group(2)
                p_end = match.group(3)

                full_text, t_matches = self.extract_paragraph_text_nodes(p_content, tag_prefix="a")
                if not full_text.strip():
                    replacement = match.group(0)
                else:
                    # Use slide title as context if it differs from current paragraph
                    context = f"Slide Header: {slide_title}" if slide_title and slide_title != full_text else None
                    new_p_content = self._translate_and_replace_text_nodes(
                        full_text=full_text,
                        t_matches=t_matches,
                        p_content=p_content,
                        direction=direction,
                        context=context,
                        part_name=slide_name,
                        review_log_path=review_log_path,
                        stats=stats,
                        progress_state=progress_state,
                        progress_cb=progress_cb,
                        log_cb=log_cb,
                        tag_prefix="a",
                        cancel_event=cancel_event,
                        extra_nsmap=extra_nsmap,
                        safety_report=safety_report,
                        doc_unique_results=doc_unique_results,
                    )

                    replacement = p_start + new_p_content + p_end if new_p_content is not None else match.group(0)

                key = f"__P_NESTED_HOLD_{placeholder_idx}__"
                placeholder_idx += 1
                placeholders[key] = replacement

                new_xml.append(current_xml[last_idx : match.start()])
                new_xml.append(key)
                last_idx = match.end()

            new_xml.append(current_xml[last_idx:])
            current_xml = "".join(new_xml)

        for key in reversed(list(placeholders.keys())):
            current_xml = current_xml.replace(key, placeholders[key])

        # 3. Restore protected <a:fld> blocks
        for key, val in flds.items():
            current_xml = current_xml.replace(key, val)

        return current_xml

    def translate(
        self,
        input_path: str,
        output_path: str,
        direction: str,
        review_log_path: str | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        log_cb: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self.validate_input_file(input_path)
        if cancel_event and cancel_event.is_set():
            raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

        stats = {"total": 0, "translated": 0, "reverted": 0, "skipped": 0}
        report = SafetyReport(
            input_path=input_path,
            output_path=output_path,
            direction=direction,
            include_source_text=bool(getattr(self.engine, "include_source_text", False)),
        )
        work_dir = tempfile.mkdtemp(prefix="trans_pptx_")

        try:
            report.set_skipped_parts(scan_skipped_ooxml_parts(input_path, "pptx", direction))
            if log_cb:
                log_cb(f"[*] Extracting PowerPoint presentation: {os.path.basename(input_path)}...")
            self.extract_zip(input_path, work_dir, policy=self.policy)

            if cancel_event and cancel_event.is_set():
                raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

            slides_path = os.path.join(work_dir, "ppt", "slides")

            if not os.path.exists(slides_path):
                self.pack_zip(work_dir, output_path)
                report.apply_to_stats(stats)
                stats["report_path"] = report.write_if_needed(output_path)
                return stats

            slide_files = sorted(
                [f for f in os.listdir(slides_path) if f.startswith("slide") and f.endswith(".xml")],
                key=lambda x: int(re.search(r"\d+", x).group(0)) if re.search(r"\d+", x) else 0,
            )

            total_translatable = self._count_translatable_paragraphs(slides_path, direction)
            if log_cb:
                log_cb(f"[*] Found {total_translatable} translatable paragraph(s) across {len(slide_files)} slide(s).")

            progress_state = {"current": 0, "total": max(1, total_translatable)}
            doc_unique_results: dict = {}
            if supports_nmt_batch(self.engine):
                all_texts: list[str] = []
                fld_re = re.compile(rf"<a:fld\b{XML_TAG_ATTRS}>.*?</a:fld>", re.DOTALL)
                p_open = rf"<a:p\b{XML_TAG_ATTRS}(?<!/)>"
                p_re = re.compile(rf"({p_open})((?:(?!{p_open}).)*?)(</a:p>)", re.DOTALL)
                for fn_item in slide_files:
                    with open(os.path.join(slides_path, fn_item), encoding="utf-8") as f:
                        cleaned_s = fld_re.sub("", f.read())
                        for pm in p_re.finditer(cleaned_s):
                            ft, _ = self.extract_paragraph_text_nodes(pm.group(2), tag_prefix="a")
                            if ft and ft.strip():
                                all_texts.append(ft)
                doc_unique_results.update(
                    self.engine.translate_nmt_batch(
                        all_texts, direction, review_log_path=review_log_path, log_cb=log_cb
                    )
                )

            for idx, filename in enumerate(slide_files):
                if cancel_event and cancel_event.is_set():
                    raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")
                file_path = os.path.join(slides_path, filename)
                self.validate_xml_part_size(file_path)
                with open(file_path, encoding="utf-8") as f:
                    xml_data = f.read()

                # Security: check for XXE / prohibited entity or DTD declarations and extract root nsmap
                part_nsmap = {}
                try:
                    root, _ = parse_xml_safely(xml_data)
                    if hasattr(root, "nsmap"):
                        part_nsmap = {k: v for k, v in root.nsmap.items() if k}
                except TranslatorError:
                    raise
                except Exception as exc:
                    if log_cb:
                        log_cb(f"  [!] XML namespace scan fallback on {filename}: {exc}")
                    report.record_issue(
                        VerificationIssue(
                            code="BACKEND_XML_PARSE_FALLBACK",
                            severity=Verdict.NEEDS_CHECK,
                            expected="valid_xml_nsmap",
                            found="parse_error",
                            message=f"XML namespace parse fallback occurred on {filename}.",
                            location=filename,
                        ),
                        location=filename,
                    )

                slide_title = self._extract_slide_title(xml_data)
                processed_xml = self._process_slide_xml(
                    xml_str=xml_data,
                    slide_name=filename.replace(".xml", ""),
                    direction=direction,
                    review_log_path=review_log_path,
                    stats=stats,
                    slide_title=slide_title,
                    progress_state=progress_state,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                    extra_nsmap=part_nsmap,
                    safety_report=report,
                    doc_unique_results=doc_unique_results,
                )

                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(processed_xml)

                self.engine.save_cache_atomically(log_cb=log_cb)

            if cancel_event and cancel_event.is_set():
                raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

            if progress_cb:
                progress_cb(progress_state["total"], progress_state["total"], "Packing translated PowerPoint file...")
            if log_cb:
                log_cb(f"[*] Packing translated PowerPoint into {os.path.basename(output_path)}...")

            self.pack_zip(work_dir, output_path)
            report.apply_to_stats(stats)
            stats["report_path"] = report.write_if_needed(output_path)

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.engine.flush_model()

        return stats
