"""
formats/xlsx_handler.py
=======================
Excel (.xlsx) format handler.
Processes worksheets row-by-row with granular cell-level live progress and logging.
Injects translated text using native ECMA-376 inline strings (<c t="inlineStr">),
preserving cell styling attributes (s="...") while completely safeguarding formulas (<f>)
and numerical values (<v>) by construction.
"""

import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from typing import Any

from engine.core import (
    TranslationResult,
    contains_japanese,
    contains_latin,
    hash_text,
    is_nmt_mode,
    should_translate,
    supports_nmt_batch,
    unescape_xml,
)
from engine.errors import ErrorCode, TranslatorError
from engine.safety_report import SafetyReport
from engine.value_verifier import Verdict, VerificationIssue
from formats.base import XML_TAG_ATTRS, BaseFormatHandler
from formats.part_inventory import scan_skipped_ooxml_parts
from formats.xml_utils import create_inline_str_cell_dom, parse_xml_safely

_FORMULA_TAG_RE = re.compile(r"<f(?:\s|>|/)")


class XLSXHandler(BaseFormatHandler):
    """Handles translation of Excel workbooks (.xlsx)."""

    def _parse_shared_strings_with_meta(self, shared_strings_path: str) -> tuple[list[str], dict[int, int], bool]:
        """
        Loads shared strings excluding <rPh> phonetic furigana nodes.
        Returns (strings, rich_style_counts_by_idx, used_regex_fallback).
        """
        if not os.path.exists(shared_strings_path):
            return [], {}, False

        self.validate_xml_part_size(shared_strings_path)
        with open(shared_strings_path, encoding="utf-8") as f:
            xml_data = f.read()

        # Primary path: lxml secure DOM parsing (excludes <rPh> phonetic ruby tags)
        try:
            root, _ = parse_xml_safely(xml_data)
            strings: list[str] = []
            rich_styles: dict[int, int] = {}
            for idx, si in enumerate(root.xpath(".//*[local-name()='si']")):
                t_nodes = si.xpath(".//*[local-name()='t' and not(ancestor::*[local-name()='rPh'])]")
                full_text = "".join(t.text or "" for t in t_nodes)
                strings.append(full_text)
                r_nodes = si.xpath("./*[local-name()='r']")
                if len(r_nodes) > 1:
                    sigs: set[str] = set()
                    for r_el in r_nodes:
                        r_txt = "".join(t.text or "" for t in r_el.xpath("./*[local-name()='t']"))
                        if not r_txt:
                            continue
                        rpr = r_el.xpath("./*[local-name()='rPr']")
                        if rpr:
                            b = int(bool(rpr[0].xpath("./*[local-name()='b']")))
                            it = int(bool(rpr[0].xpath("./*[local-name()='i']")))
                            clr_nodes = rpr[0].xpath("./*[local-name()='color']")
                            clr = clr_nodes[0].get("rgb") or clr_nodes[0].get("theme") or "" if clr_nodes else ""
                            sigs.add(f"b={b},i={it},c={clr}")
                        else:
                            sigs.add("plain")
                    if len(sigs) > 1:
                        rich_styles[idx] = len(sigs)
            return strings, rich_styles, False
        except Exception:
            # Fallback path: regex parsing (still excludes <rPh>...</rPh>)
            si_pattern = re.compile(rf"<si\b{XML_TAG_ATTRS}>(.*?)</si>", re.DOTALL)
            rph_pattern = re.compile(rf"<rPh\b{XML_TAG_ATTRS}>.*?</rPh>", re.DOTALL)
            t_pattern = re.compile(rf"<t\b{XML_TAG_ATTRS}>(.*?)</t>", re.DOTALL)
            strings = []
            for si_match in si_pattern.finditer(xml_data):
                si_content = rph_pattern.sub("", si_match.group(1))
                t_pieces = t_pattern.findall(si_content)
                strings.append(unescape_xml("".join(t_pieces)))
            return strings, {}, True

    def _parse_shared_strings(self, shared_strings_path: str) -> list[str]:
        """Loads all strings from xl/sharedStrings.xml into a 0-indexed list using lxml DOM."""
        strings, _, _ = self._parse_shared_strings_with_meta(shared_strings_path)
        return strings

    def _count_translatable_cells(self, sheets_dir: str, shared_strings: list[str], direction: str) -> int:
        """Fast pre-scan to calculate the exact total number of translatable text cells."""
        total_count = 0
        cell_pattern = re.compile(rf"<c(\b{XML_TAG_ATTRS}?)(?:>(.*?)</c>|/>)", re.DOTALL)

        for filename in os.listdir(sheets_dir):
            if not (filename.startswith("sheet") and filename.endswith(".xml")):
                continue
            sheet_path = os.path.join(sheets_dir, filename)
            self.validate_xml_part_size(sheet_path)
            with open(sheet_path, encoding="utf-8") as f:
                xml_data = f.read()

            for c_match in cell_pattern.finditer(xml_data):
                attrs = c_match.group(1)
                body = c_match.group(2) or ""
                if _FORMULA_TAG_RE.search(body):
                    continue

                t_match = re.search(r't="([a-zA-Z0-9]+)"', attrs)
                cell_type = t_match.group(1) if t_match else ""

                cell_text = ""
                if cell_type == "s":
                    v_match = re.search(r"<v>(\d+)</v>", body)
                    if v_match:
                        s_idx = int(v_match.group(1))
                        if 0 <= s_idx < len(shared_strings):
                            cell_text = shared_strings[s_idx]
                elif cell_type == "inlineStr":
                    t_matches = re.findall(rf"<t\b{XML_TAG_ATTRS}>(.*?)</t>", body, re.DOTALL)
                    cell_text = unescape_xml("".join(t_matches))

                if cell_text.strip() and should_translate(cell_text, direction):
                    total_count += 1

        return total_count

    def _process_sheet_xml(
        self,
        sheet_xml: str,
        sheet_name: str,
        shared_strings: list[str],
        direction: str,
        review_log_path: str | None,
        stats: dict[str, Any],
        progress_state: dict[str, Any],
        progress_cb: Callable[[int, int, str], None] | None,
        log_cb: Callable[[str], None] | None,
        cancel_event: threading.Event | None = None,
        rich_style_counts: dict[int, int] | None = None,
        safety_report: SafetyReport | None = None,
        doc_unique_results: dict[str, TranslationResult] | None = None,
    ) -> str:
        row_pattern = re.compile(rf"(<row\b{XML_TAG_ATTRS}>)(.*?)(</row>)", re.DOTALL)
        cell_pattern = re.compile(rf"<c(\b{XML_TAG_ATTRS}?)(?:>(.*?)</c>|/>)", re.DOTALL)

        def row_repl(row_match):
            if cancel_event and cancel_event.is_set():
                raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

            row_start = row_match.group(1)
            row_content = row_match.group(2)
            row_end = row_match.group(3)

            # First pass over the row: gather text for row context
            row_texts = []
            cells_data = []

            for c_match in cell_pattern.finditer(row_content):
                attrs = c_match.group(1)
                body = c_match.group(2) or ""

                r_match = re.search(r'r="([A-Z0-9]+)"', attrs)
                cell_ref = r_match.group(1) if r_match else ""

                t_match = re.search(r't="([a-zA-Z0-9]+)"', attrs)
                cell_type = t_match.group(1) if t_match else ""

                s_match = re.search(r's="(\d+)"', attrs)
                style_attr = f' s="{s_match.group(1)}"' if s_match else ""

                has_formula = bool(_FORMULA_TAG_RE.search(body))
                cell_text = ""
                is_text_cell = False
                shared_idx: int | None = None

                if not has_formula:
                    if cell_type == "s":
                        v_match = re.search(r"<v>(\d+)</v>", body)
                        if v_match:
                            s_idx = int(v_match.group(1))
                            if 0 <= s_idx < len(shared_strings):
                                cell_text = shared_strings[s_idx]
                                is_text_cell = True
                                shared_idx = s_idx
                    elif cell_type == "inlineStr":
                        t_matches = re.findall(rf"<t\b{XML_TAG_ATTRS}>(.*?)</t>", body, re.DOTALL)
                        cell_text = unescape_xml("".join(t_matches))
                        is_text_cell = True

                # Exclude cell coordinates (e.g. "B4:") so identical repeated rows share cache entries
                if is_text_cell and cell_text.strip():
                    row_texts.append(cell_text.strip())

                cells_data.append(
                    {
                        "full_match": c_match.group(0),
                        "start": c_match.start(),
                        "end": c_match.end(),
                        "ref": cell_ref,
                        "type": cell_type,
                        "style_attr": style_attr,
                        "text": cell_text,
                        "is_text": is_text_cell,
                        "shared_idx": shared_idx,
                    }
                )

            row_context_str = " | ".join(row_texts[:8]) if row_texts else None

            # Second pass: translate and replace text cells
            new_row_content = ""
            last_idx = 0

            for cell in cells_data:
                if cancel_event and cancel_event.is_set():
                    raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

                new_row_content += row_content[last_idx : cell["start"]]

                if cell["is_text"] and cell["text"].strip():
                    raw_text = cell["text"]
                    stats["total"] += 1

                    if should_translate(raw_text, direction):
                        if cancel_event and cancel_event.is_set():
                            raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

                        progress_state["current"] += 1
                        cur_idx = progress_state["current"]
                        total_items = progress_state["total"]

                        if progress_cb:
                            progress_cb(
                                cur_idx,
                                total_items,
                                f'[{cur_idx}/{total_items}] {sheet_name}!{cell["ref"]}: "{raw_text[:20]}.."',
                            )

                        context = (
                            f"Sheet: {sheet_name} | Row context: {row_context_str}"
                            if row_context_str
                            else f"Sheet: {sheet_name}"
                        )
                        chunk_id = f"{cell['ref']}_{hash_text(raw_text)[:6]}"

                        use_unique_memo = doc_unique_results is not None and is_nmt_mode(
                            getattr(self.engine, "mode", None)
                        )
                        if use_unique_memo and raw_text in doc_unique_results:
                            result = doc_unique_results[raw_text]
                            if result.was_reverted and review_log_path:
                                self.engine.log_needs_review(
                                    review_log_path,
                                    f"{sheet_name}!{cell['ref']}",
                                    chunk_id,
                                    raw_text,
                                    hash_text(raw_text),
                                    reason_code=result.issues[0].code
                                    if getattr(result, "issues", None)
                                    else "TRANSLATION_FAILED",
                                    severity=result.verdict.value if hasattr(result, "verdict") else "",
                                )
                        else:
                            result = self.engine.translate_chunk(
                                text=raw_text,
                                direction=direction,
                                context=context,
                                location_id=f"{sheet_name}!{cell['ref']}",
                                chunk_id=chunk_id,
                                review_log_path=review_log_path,
                                log_cb=log_cb,
                            )
                            if isinstance(result, tuple):
                                result = TranslationResult(*result)
                            if use_unique_memo:
                                doc_unique_results[raw_text] = result

                        if cancel_event and cancel_event.is_set():
                            raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

                        res_issues = getattr(result, "issues", None) or []
                        if safety_report is not None and res_issues:
                            for issue in res_issues:
                                safety_report.record_issue(
                                    issue,
                                    location=f"{sheet_name}!{cell['ref']}",
                                    chunk_id=chunk_id,
                                    source_text=raw_text,
                                )

                        if result.was_translated:
                            stats["translated"] += 1
                            s_idx = cell.get("shared_idx")
                            if rich_style_counts and s_idx is not None and s_idx in rich_style_counts:
                                stats["formatting_flattened"] = stats.get("formatting_flattened", 0) + 1
                                if safety_report is not None:
                                    safety_report.record_formatting_flattened(
                                        f"{sheet_name}!{cell['ref']}", rich_style_counts[s_idx]
                                    )
                            new_cell_xml = create_inline_str_cell_dom(
                                ref=cell["ref"],
                                style_attr=cell["style_attr"],
                                translated_text=result.text,
                            )
                            new_row_content += new_cell_xml
                            last_idx = cell["end"]
                            continue
                        elif result.was_reverted:
                            stats["reverted"] += 1
                    else:
                        stats["skipped"] += 1
                        if direction == "en2ja" and contains_latin(raw_text) and contains_japanese(raw_text):
                            stats["mixed_skipped"] = stats.get("mixed_skipped", 0) + 1
                            if safety_report is not None:
                                safety_report.record_issue(
                                    VerificationIssue(
                                        code="MIXED_LANG_SKIPPED",
                                        severity=Verdict.NEEDS_CHECK,
                                        expected="translated_mixed_text",
                                        found="skipped_mixed_en_ja",
                                        message="Mixed English+Japanese cell skipped in en2ja mode.",
                                        location=f"{sheet_name}!{cell['ref']}",
                                    ),
                                    location=f"{sheet_name}!{cell['ref']}",
                                    chunk_id=f"{cell['ref']}_{hash_text(raw_text)[:6]}",
                                    source_text=raw_text,
                                )

                new_row_content += cell["full_match"]
                last_idx = cell["end"]

            new_row_content += row_content[last_idx:]
            return row_start + new_row_content + row_end

        return row_pattern.sub(row_repl, sheet_xml)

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

        stats: dict[str, Any] = {"total": 0, "translated": 0, "reverted": 0, "skipped": 0}
        report = SafetyReport(
            input_path=input_path,
            output_path=output_path,
            direction=direction,
            include_source_text=bool(getattr(self.engine, "include_source_text", False)),
        )
        work_dir = tempfile.mkdtemp(prefix="trans_xlsx_")

        try:
            report.set_skipped_parts(scan_skipped_ooxml_parts(input_path, "xlsx", direction))
            if log_cb:
                log_cb(f"[*] Extracting Excel archive: {os.path.basename(input_path)}...")
            self.extract_zip(input_path, work_dir, policy=self.policy)

            if cancel_event and cancel_event.is_set():
                raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

            shared_strings_file = os.path.join(work_dir, "xl", "sharedStrings.xml")
            shared_strings, rich_style_counts, used_ss_fallback = self._parse_shared_strings_with_meta(
                shared_strings_file
            )
            if used_ss_fallback:
                report.record_issue(
                    VerificationIssue(
                        code="BACKEND_XML_PARSE_FALLBACK",
                        severity=Verdict.NEEDS_CHECK,
                        expected="lxml_dom_parse",
                        found="regex_fallback",
                        message="sharedStrings.xml fell back from lxml DOM to regex parsing.",
                        location="xl/sharedStrings.xml",
                    ),
                    location="xl/sharedStrings.xml",
                )
            if log_cb:
                log_cb(f"[*] Loaded {len(shared_strings)} shared string entries.")

            sheets_dir = os.path.join(work_dir, "xl", "worksheets")
            if not os.path.exists(sheets_dir):
                self.pack_zip(work_dir, output_path)
                report.apply_to_stats(stats)
                stats["report_path"] = report.write_if_needed(output_path)
                return stats

            sheet_files = sorted([f for f in os.listdir(sheets_dir) if f.startswith("sheet") and f.endswith(".xml")])

            if log_cb:
                log_cb(f"[*] Scanning {len(sheet_files)} worksheet(s) for translatable cells...")

            # 1. Pre-scan for exact translatable count
            total_translatable = self._count_translatable_cells(sheets_dir, shared_strings, direction)
            if log_cb:
                log_cb(f"[*] Found {total_translatable} cell(s) matching translation direction '{direction}'.")

            progress_state = {"current": 0, "total": max(1, total_translatable)}
            doc_unique_results: dict[str, TranslationResult] = {}
            if supports_nmt_batch(self.engine):
                doc_unique_results.update(
                    self.engine.translate_nmt_batch(
                        shared_strings, direction, review_log_path=review_log_path, log_cb=log_cb
                    )
                )

            # 2. Process worksheets with live cell updates
            for filename in sheet_files:
                if cancel_event and cancel_event.is_set():
                    raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")
                sheet_path = os.path.join(sheets_dir, filename)
                sheet_label = filename.replace(".xml", "")

                self.validate_xml_part_size(sheet_path)
                with open(sheet_path, encoding="utf-8") as f:
                    xml_data = f.read()

                # Security: check for XXE / prohibited entity or DTD declarations
                try:
                    parse_xml_safely(xml_data)
                except TranslatorError:
                    raise
                except Exception as exc:
                    if log_cb:
                        log_cb(f"  [!] XML safety scan error on {filename}: {exc}")
                    report.record_issue(
                        VerificationIssue(
                            code="BACKEND_XML_PARSE_FALLBACK",
                            severity=Verdict.NEEDS_CHECK,
                            expected="valid_xml",
                            found="parse_error",
                            message=f"XML safety parse fallback occurred on {filename}.",
                            location=filename,
                        ),
                        location=filename,
                    )

                processed_xml = self._process_sheet_xml(
                    sheet_xml=xml_data,
                    sheet_name=sheet_label,
                    shared_strings=shared_strings,
                    direction=direction,
                    review_log_path=review_log_path,
                    stats=stats,
                    progress_state=progress_state,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                    rich_style_counts=rich_style_counts,
                    safety_report=report,
                    doc_unique_results=doc_unique_results,
                )

                with open(sheet_path, "w", encoding="utf-8") as f:
                    f.write(processed_xml)

                self.engine.save_cache_atomically(log_cb=log_cb)

            if cancel_event and cancel_event.is_set():
                raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

            if progress_cb:
                progress_cb(progress_state["total"], progress_state["total"], "Packing translated Excel file...")
            if log_cb:
                log_cb(f"[*] Packing translated Excel workbook into {os.path.basename(output_path)}...")

            self.pack_zip(work_dir, output_path)
            report.apply_to_stats(stats)
            stats["report_path"] = report.write_if_needed(output_path)

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.engine.flush_model()

        return stats
