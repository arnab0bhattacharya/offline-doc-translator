"""
formats/docx_handler.py
=======================
Word (.docx) format handler.
Processes body text (word/document.xml) along with headers (header*.xml),
footers (footer*.xml), footnotes (footnotes.xml), and endnotes (endnotes.xml).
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


class DOCXHandler(BaseFormatHandler):
    """Handles translation of Microsoft Word documents (.docx)."""

    def _count_translatable_paragraphs(self, target_files: list[tuple[str, str]], direction: str) -> int:
        """Counts total translatable paragraphs across all Word XML parts."""
        total = 0
        for _, file_path in target_files:
            self.validate_xml_part_size(file_path)
            with open(file_path, encoding="utf-8") as f:
                xml_str = f.read()
            total += self.count_translatable_paragraphs_in_xml(xml_str, tag_prefix="w", direction=direction)
        return total

    def _process_xml_content(
        self,
        xml_str: str,
        part_name: str,
        direction: str,
        review_log_path: str | None,
        stats: dict[str, int],
        progress_state: dict[str, Any],
        progress_cb: Callable[[int, int, str], None] | None,
        log_cb: Callable[[str], None] | None,
        cancel_event: threading.Event | None = None,
        extra_nsmap: dict[str, str] | None = None,
        safety_report: SafetyReport | None = None,
        doc_unique_results: dict | None = None,
    ) -> str:
        p_open = rf"<w:p\b{XML_TAG_ATTRS}(?<!/)>"
        innermost_p_pattern = re.compile(
            rf"({p_open})((?:(?!{p_open}).)*?)(</w:p>)",
            re.DOTALL,
        )
        recent_paragraphs: list[str] = []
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

                full_text, t_matches = self.extract_paragraph_text_nodes(p_content, tag_prefix="w")
                if not full_text.strip():
                    replacement = match.group(0)
                else:
                    context_str = " | ".join(recent_paragraphs[-2:]) if recent_paragraphs else None
                    new_p_content = self._translate_and_replace_text_nodes(
                        full_text=full_text,
                        t_matches=t_matches,
                        p_content=p_content,
                        direction=direction,
                        context=context_str,
                        part_name=part_name,
                        review_log_path=review_log_path,
                        stats=stats,
                        progress_state=progress_state,
                        progress_cb=progress_cb,
                        log_cb=log_cb,
                        tag_prefix="w",
                        recent_paragraphs=recent_paragraphs,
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

        # Restore placeholders in reverse order
        for key in reversed(list(placeholders.keys())):
            current_xml = current_xml.replace(key, placeholders[key])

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
        work_dir = tempfile.mkdtemp(prefix="trans_docx_")

        try:
            report.set_skipped_parts(scan_skipped_ooxml_parts(input_path, "docx", direction))
            if log_cb:
                log_cb(f"[*] Extracting Word document: {os.path.basename(input_path)}...")
            self.extract_zip(input_path, work_dir, policy=self.policy)

            if cancel_event and cancel_event.is_set():
                raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

            word_dir = os.path.join(work_dir, "word")
            if not os.path.exists(word_dir):
                self.pack_zip(work_dir, output_path)
                report.apply_to_stats(stats)
                stats["report_path"] = report.write_if_needed(output_path)
                return stats

            target_files = []
            doc_xml = os.path.join(word_dir, "document.xml")
            if os.path.exists(doc_xml):
                target_files.append(("document.xml", doc_xml))

            target_files.extend(
                (f, os.path.join(word_dir, f))
                for f in os.listdir(word_dir)
                if f.endswith(".xml")
                and (
                    f.startswith("header")
                    or f.startswith("footer")
                    or f.startswith("footnotes")
                    or f.startswith("endnotes")
                )
            )

            total_translatable = self._count_translatable_paragraphs(target_files, direction)
            if log_cb:
                log_cb(
                    f"[*] Found {total_translatable} translatable paragraph(s) across {len(target_files)} document part(s)."
                )

            progress_state = {"current": 0, "total": max(1, total_translatable)}
            doc_unique_results: dict = {}
            if supports_nmt_batch(self.engine):
                all_texts: list[str] = []
                p_open = rf"<w:p\b{XML_TAG_ATTRS}(?<!/)>"
                p_re = re.compile(rf"({p_open})((?:(?!{p_open}).)*?)(</w:p>)", re.DOTALL)
                for _, fp_item in target_files:
                    with open(fp_item, encoding="utf-8") as f:
                        for pm in p_re.finditer(f.read()):
                            ft, _ = self.extract_paragraph_text_nodes(pm.group(2), tag_prefix="w")
                            if ft and ft.strip():
                                all_texts.append(ft)
                doc_unique_results.update(
                    self.engine.translate_nmt_batch(
                        all_texts, direction, review_log_path=review_log_path, log_cb=log_cb
                    )
                )

            for label, file_path in target_files:
                if cancel_event and cancel_event.is_set():
                    raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")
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
                        log_cb(f"  [!] XML namespace scan fallback on {label}: {exc}")
                    report.record_issue(
                        VerificationIssue(
                            code="BACKEND_XML_PARSE_FALLBACK",
                            severity=Verdict.NEEDS_CHECK,
                            expected="valid_xml_nsmap",
                            found="parse_error",
                            message=f"XML namespace parse fallback occurred on {label}.",
                            location=label,
                        ),
                        location=label,
                    )

                processed_xml = self._process_xml_content(
                    xml_str=xml_data,
                    part_name=label,
                    direction=direction,
                    review_log_path=review_log_path,
                    stats=stats,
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
                progress_cb(progress_state["total"], progress_state["total"], "Packing translated Word document...")
            if log_cb:
                log_cb(f"[*] Packing translated Word document into {os.path.basename(output_path)}...")

            self.pack_zip(work_dir, output_path)
            report.apply_to_stats(stats)
            stats["report_path"] = report.write_if_needed(output_path)

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.engine.flush_model()

        return stats
