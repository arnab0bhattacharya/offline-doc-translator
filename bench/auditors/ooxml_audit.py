"""
bench/auditors/ooxml_audit.py
=============================
Deterministic OOXML archive, formatting, formula, chart, speaker-note,
and error-category auditor comparing translated documents against inputs.
"""

import os
import re
import zipfile
from typing import Any

from lxml import etree

from engine.core import contains_japanese, hash_text
from formats.xml_utils import NS_XML, parse_xml_safely

from .text_audit import (
    check_cut_off_output,
    check_prohibition_polarity,
    count_wrapper_or_placeholder_leaks,
    evaluate_numeric_check,
)

_PROCESSED_DOCX_PREFIXES = ("header", "footer", "footnotes", "endnotes")


def _xml_unit_text_and_styles(p_elem: etree._Element) -> tuple[str, list[str], int]:
    """
    Inspects one <w:p> or <a:p> paragraph element.
    Returns (joined_text_excluding_fields, distinct_non_empty_run_style_sigs, missing_xml_space_count).
    """
    texts: list[str] = []
    style_sigs: set[str] = set()
    missing_xml_space = 0

    for r_elem in p_elem.xpath("./*[local-name()='r']"):
        t_nodes = r_elem.xpath("./*[local-name()='t']")
        r_text = "".join(t.text or "" for t in t_nodes)
        for t in t_nodes:
            val = t.text or ""
            if val and (val[0].isspace() or val[-1].isspace()) and t.get(f"{{{NS_XML}}}space") != "preserve":
                missing_xml_space += 1
        if r_text:
            texts.append(r_text)
            rpr_list = r_elem.xpath("./*[local-name()='rPr']")
            if rpr_list:
                rpr = rpr_list[0]
                is_bold = bool(rpr.xpath("./*[local-name()='b']")) or rpr.get("b") == "1"
                is_italic = bool(rpr.xpath("./*[local-name()='i']")) or rpr.get("i") == "1"
                clr_nodes = rpr.xpath(".//*[local-name()='color' or local-name()='srgbClr']")
                clr = ""
                if clr_nodes:
                    clr = clr_nodes[0].get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val") or (
                        clr_nodes[0].get("val") or ""
                    )
                sig = f"b={int(is_bold)},i={int(is_italic)},c={clr}"
            else:
                sig = "plain"
            style_sigs.add(sig)

    return "".join(texts), sorted(style_sigs), missing_xml_space


def _parse_review_log_entries(review_log_path: str | None) -> tuple[set[tuple[str, str]], bool]:
    """Parses (location, chunk_id) pairs from .needs_review.log and verifies privacy default."""
    if not review_log_path or not os.path.isfile(review_log_path):
        return set(), True

    entries: set[tuple[str, str]] = set()
    privacy_ok = True
    loc_re = re.compile(r"^Location:\s*([^|]+?)\s*\|\s*Chunk ID:\s*(\S+)")
    with open(review_log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = loc_re.match(line.strip())
            if m:
                entries.add((m.group(1).strip(), m.group(2).strip()))
            if contains_japanese(line):
                privacy_ok = False
    return entries, privacy_ok


def _read_shared_strings(z: zipfile.ZipFile) -> list[str]:
    """Loads xl/sharedStrings.xml strings from an XLSX zip archive."""
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    root, _ = parse_xml_safely(z.read("xl/sharedStrings.xml"))
    return [
        "".join(t.text or "" for t in si.xpath(".//*[local-name()='t']"))
        for si in root.xpath(".//*[local-name()='si']")
    ]


def _extract_xlsx_cells(z: zipfile.ZipFile, sheet_part: str, shared: list[str]) -> dict[str, dict[str, Any]]:
    """Extracts cell coordinates -> metadata/value from an XLSX worksheet XML part."""
    root, _ = parse_xml_safely(z.read(sheet_part))
    cells: dict[str, dict[str, Any]] = {}
    for c_elem in root.xpath(".//*[local-name()='c']"):
        ref = c_elem.get("r") or ""
        if not ref:
            continue
        cell_type = c_elem.get("t") or ""
        style = c_elem.get("s") or ""
        f_nodes = c_elem.xpath("./*[local-name()='f']")
        v_nodes = c_elem.xpath("./*[local-name()='v']")
        formula = (f_nodes[0].text or "") if f_nodes else None
        raw_val = (v_nodes[0].text or "") if v_nodes else None

        text = ""
        is_text = False
        missing_space = 0
        if formula is None:
            if cell_type == "s" and raw_val is not None and raw_val.isdigit():
                s_idx = int(raw_val)
                if 0 <= s_idx < len(shared):
                    text = shared[s_idx]
                    is_text = True
            elif cell_type == "inlineStr":
                t_nodes = c_elem.xpath("./*[local-name()='is']//*[local-name()='t']")
                text = "".join(t.text or "" for t in t_nodes)
                is_text = True
                for t in t_nodes:
                    val = t.text or ""
                    if val and (val[0].isspace() or val[-1].isspace()) and t.get(f"{{{NS_XML}}}space") != "preserve":
                        missing_space += 1

        cells[ref] = {
            "type": cell_type,
            "style": style,
            "formula": formula,
            "raw_val": raw_val,
            "text": text,
            "is_text": is_text,
            "missing_space": missing_space,
        }
    return cells


def _extract_chart_strings(z: zipfile.ZipFile, chart_part: str) -> list[str]:
    """Extracts chart title, axis titles, series names, and category labels from a chart XML part."""
    root, _ = parse_xml_safely(z.read(chart_part))
    items: list[str] = [
        title_t.text.strip()
        for title_t in root.xpath(".//*[local-name()='title']//*[local-name()='t']")
        if title_t.text and title_t.text.strip()
    ]
    items.extend(
        tx_v.text.strip()
        for tx_v in root.xpath(".//*[local-name()='ser']/*[local-name()='tx']//*[local-name()='v']")
        if tx_v.text and tx_v.text.strip()
    )
    items.extend(
        cat_v.text.strip()
        for cat_v in root.xpath(".//*[local-name()='cat']//*[local-name()='v']")
        if cat_v.text and cat_v.text.strip()
    )
    return items


def audit_document_pair(
    input_path: str,
    output_path: str,
    doc_spec: dict[str, Any],
    review_log_path: str | None = None,
    suppress_text_details: bool = False,
) -> dict[str, Any]:
    """
    Audits one (input, output) translated document and returns counts for:
      - wrong_number_values
      - untranslated_text (with sub-breakdown: skipped_part / reverted_logged / silent)
      - cut_off_output
      - lost_formatting
      - l10n_qa_diagnostics (prohibition polarity, leaks, repeated consistency, review log privacy)
    """
    wrong_number_values = 0
    untranslated_skipped_part = 0
    untranslated_reverted_logged = 0
    untranslated_silent = 0
    cut_off_output = 0
    lost_formatting = 0
    negation_mismatches = 0
    wrapper_or_placeholder_leaks = 0
    inconsistent_term_groups = 0
    findings: list[dict[str, Any]] = []

    review_entries, review_privacy_ok = _parse_review_log_entries(review_log_path)

    def _record_finding(bucket: str, part: str, coord: str, reason: str) -> None:
        item: dict[str, Any] = {"bucket": bucket, "part": part, "coord": coord, "reason": reason}
        if not suppress_text_details:
            findings.append(item)

    if not os.path.isfile(output_path):
        return {
            "wrong_number_values": 0,
            "untranslated_text": 1,
            "untranslated_breakdown": {"skipped_part": 0, "reverted_logged": 0, "silent": 1},
            "cut_off_output": 0,
            "lost_formatting": 1,
            "l10n_qa_diagnostics": {
                "negation_prohibition_mismatches": 0,
                "placeholder_or_wrapper_leaks": 0,
                "inconsistent_repeated_cells": 0,
                "review_log_privacy_ok": review_privacy_ok,
            },
            "findings": [{"bucket": "lost_formatting", "part": "archive", "coord": "-", "reason": "output_missing"}],
        }

    fmt = str(doc_spec.get("format") or os.path.splitext(input_path)[1].lstrip(".")).lower()
    in_units: dict[tuple[str, str], str] = {}
    out_units: dict[tuple[str, str], str] = {}
    processed_unit_coords: set[tuple[str, str]] = set()
    unit_location_aliases: dict[tuple[str, str], str] = {}

    with zipfile.ZipFile(input_path, "r") as zin, zipfile.ZipFile(output_path, "r") as zout:
        corrupt_member = zout.testzip()
        if corrupt_member is not None:
            lost_formatting += 1
            _record_finding("lost_formatting", corrupt_member, "-", "corrupt_zip_member")

        # Validate all XML files inside output archive parse cleanly
        for name in zout.namelist():
            if name.endswith(".xml"):
                try:
                    parse_xml_safely(zout.read(name))
                except Exception:
                    lost_formatting += 1
                    _record_finding("lost_formatting", name, "-", "invalid_output_xml")

        in_names = set(zin.namelist())
        out_names = set(zout.namelist())

        if fmt == "docx":
            candidate_parts = sorted(
                n
                for n in in_names
                if n.startswith("word/")
                and n.endswith(".xml")
                and not n.startswith("word/styles")
                and not n.startswith("word/_rels/")
            )
            for part in candidate_parts:
                base = os.path.basename(part)
                is_processed = base == "document.xml" or base.startswith(_PROCESSED_DOCX_PREFIXES)
                in_root, _ = parse_xml_safely(zin.read(part))
                out_paras: list[etree._Element] = []
                if part in out_names:
                    out_root, _ = parse_xml_safely(zout.read(part))
                    out_paras = out_root.xpath(".//*[local-name()='p']")
                in_paras = in_root.xpath(".//*[local-name()='p']")

                for idx, p_in in enumerate(in_paras):
                    in_txt, in_styles, _ = _xml_unit_text_and_styles(p_in)
                    if not in_txt.strip() or not contains_japanese(in_txt):
                        continue
                    coord = str(idx)
                    in_units[(part, coord)] = in_txt
                    unit_location_aliases[(part, coord)] = base
                    if is_processed:
                        processed_unit_coords.add((part, coord))

                    if idx < len(out_paras):
                        out_txt, out_styles, missing_sp = _xml_unit_text_and_styles(out_paras[idx])
                        out_units[(part, coord)] = out_txt
                        if missing_sp > 0:
                            lost_formatting += missing_sp
                            _record_finding("lost_formatting", part, coord, "missing_xml_space_preserve")
                        if len(in_styles) >= 2 and out_txt.strip() and not contains_japanese(out_txt):
                            if len(out_styles) < len(in_styles):
                                lost_formatting += 1
                                _record_finding("lost_formatting", part, coord, "collapsed_mixed_run_formatting")
                    else:
                        out_units[(part, coord)] = in_txt
                        lost_formatting += 1
                        _record_finding("lost_formatting", part, coord, "missing_output_paragraph")

        elif fmt == "pptx":
            slide_parts = sorted(n for n in in_names if n.startswith("ppt/slides/slide") and n.endswith(".xml"))
            notes_parts = sorted(
                n for n in in_names if n.startswith("ppt/notesSlides/notesSlide") and n.endswith(".xml")
            )
            chart_parts = sorted(n for n in in_names if n.startswith("ppt/charts/chart") and n.endswith(".xml"))

            for part in slide_parts:
                slide_label = os.path.basename(part).replace(".xml", "")
                in_root, _ = parse_xml_safely(zin.read(part))
                out_root, _ = parse_xml_safely(zout.read(part)) if part in out_names else (None, False)

                in_flds = len(in_root.xpath(".//*[local-name()='fld']"))
                out_flds = len(out_root.xpath(".//*[local-name()='fld']")) if out_root is not None else 0
                if in_flds != out_flds:
                    lost_formatting += 1
                    _record_finding("lost_formatting", part, "fld", "modified_slide_field_count")

                in_paras = in_root.xpath(".//*[local-name()='p']")
                out_paras = out_root.xpath(".//*[local-name()='p']") if out_root is not None else []
                for idx, p_in in enumerate(in_paras):
                    in_txt, in_styles, _ = _xml_unit_text_and_styles(p_in)
                    if not in_txt.strip() or not contains_japanese(in_txt):
                        continue
                    coord = str(idx)
                    in_units[(part, coord)] = in_txt
                    unit_location_aliases[(part, coord)] = slide_label
                    processed_unit_coords.add((part, coord))

                    if idx < len(out_paras):
                        out_txt, out_styles, missing_sp = _xml_unit_text_and_styles(out_paras[idx])
                        out_units[(part, coord)] = out_txt
                        if missing_sp > 0:
                            lost_formatting += missing_sp
                            _record_finding("lost_formatting", part, coord, "missing_xml_space_preserve")
                        if len(in_styles) >= 2 and out_txt.strip() and not contains_japanese(out_txt):
                            if len(out_styles) < len(in_styles):
                                lost_formatting += 1
                                _record_finding("lost_formatting", part, coord, "collapsed_mixed_run_formatting")
                    else:
                        out_units[(part, coord)] = in_txt

            for part in notes_parts:
                in_root, _ = parse_xml_safely(zin.read(part))
                out_root, _ = parse_xml_safely(zout.read(part)) if part in out_names else (None, False)
                in_paras = in_root.xpath(".//*[local-name()='p']")
                out_paras = out_root.xpath(".//*[local-name()='p']") if out_root is not None else []
                for idx, p_in in enumerate(in_paras):
                    in_txt, _, _ = _xml_unit_text_and_styles(p_in)
                    if not in_txt.strip() or not contains_japanese(in_txt):
                        continue
                    coord = str(idx)
                    in_units[(part, coord)] = in_txt
                    unit_location_aliases[(part, coord)] = os.path.basename(part)
                    if idx < len(out_paras):
                        out_txt, _, _ = _xml_unit_text_and_styles(out_paras[idx])
                        out_units[(part, coord)] = out_txt
                    else:
                        out_units[(part, coord)] = in_txt

            for part in chart_parts:
                in_items = [s for s in _extract_chart_strings(zin, part) if contains_japanese(s)]
                out_items = _extract_chart_strings(zout, part) if part in out_names else []
                for idx, s_in in enumerate(in_items):
                    coord = f"chart_{idx}"
                    in_units[(part, coord)] = s_in
                    unit_location_aliases[(part, coord)] = os.path.basename(part)
                    out_units[(part, coord)] = out_items[idx] if idx < len(out_items) else s_in

        elif fmt == "xlsx":
            in_shared = _read_shared_strings(zin)
            out_shared = _read_shared_strings(zout)
            sheet_parts = sorted(n for n in in_names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))

            # Repeated-source consistency tracker across spreadsheet cells
            repeated_translations: dict[str, set[str]] = {}

            for part in sheet_parts:
                sheet_label = os.path.basename(part).replace(".xml", "")
                in_cells = _extract_xlsx_cells(zin, part, in_shared)
                out_cells = _extract_xlsx_cells(zout, part, out_shared) if part in out_names else {}

                for ref, c_in in in_cells.items():
                    c_out = out_cells.get(ref)
                    if c_out is None:
                        if c_in["formula"] is not None or c_in["raw_val"] is not None:
                            wrong_number_values += 1
                            _record_finding("wrong_number_values", part, ref, "missing_numeric_or_formula_cell")
                        continue

                    if c_in["formula"] is not None:
                        if c_out["formula"] != c_in["formula"]:
                            wrong_number_values += 1
                            _record_finding("wrong_number_values", part, ref, "formula_corrupted")
                        continue

                    if not c_in["is_text"] and c_in["raw_val"] is not None:
                        if c_out["raw_val"] != c_in["raw_val"]:
                            wrong_number_values += 1
                            _record_finding("wrong_number_values", part, ref, "numeric_cell_corrupted")
                        continue

                    src_txt = c_in["text"]
                    if not src_txt.strip() or not contains_japanese(src_txt):
                        continue

                    in_units[(part, ref)] = src_txt
                    out_txt = c_out["text"] if c_out["is_text"] else ""
                    out_units[(part, ref)] = out_txt
                    processed_unit_coords.add((part, ref))
                    unit_location_aliases[(part, ref)] = f"{sheet_label}!{ref}"

                    if c_out["missing_space"] > 0:
                        lost_formatting += c_out["missing_space"]
                        _record_finding("lost_formatting", part, ref, "missing_xml_space_preserve")
                    if c_in["style"] and c_out["style"] != c_in["style"]:
                        lost_formatting += 1
                        _record_finding("lost_formatting", part, ref, "lost_cell_style_attribute")
                    if out_txt.strip() and not contains_japanese(out_txt):
                        repeated_translations.setdefault(src_txt.strip(), set()).add(out_txt.strip())

            inconsistent_term_groups = sum(1 for vals in repeated_translations.values() if len(vals) > 1)

            # Untouched Excel parts: sheet tab names, cell comments, charts
            if "xl/workbook.xml" in in_names:
                in_wb, _ = parse_xml_safely(zin.read("xl/workbook.xml"))
                out_wb, _ = (
                    parse_xml_safely(zout.read("xl/workbook.xml")) if "xl/workbook.xml" in out_names else (None, False)
                )
                out_sheet_names = (
                    [s.get("name") or "" for s in out_wb.xpath(".//*[local-name()='sheet']")]
                    if out_wb is not None
                    else []
                )
                for idx, s_elem in enumerate(in_wb.xpath(".//*[local-name()='sheet']")):
                    sname = s_elem.get("name") or ""
                    if contains_japanese(sname):
                        coord = f"sheet_{idx + 1}"
                        in_units[("xl/workbook.xml", coord)] = sname
                        out_units[("xl/workbook.xml", coord)] = (
                            out_sheet_names[idx] if idx < len(out_sheet_names) else sname
                        )
                        unit_location_aliases[("xl/workbook.xml", coord)] = "workbook.xml"

            for comment_part in sorted(n for n in in_names if n.startswith("xl/comments") and n.endswith(".xml")):
                in_cm, _ = parse_xml_safely(zin.read(comment_part))
                out_cm, _ = parse_xml_safely(zout.read(comment_part)) if comment_part in out_names else (None, False)
                out_texts = (
                    [
                        "".join(t.text or "" for t in cm.xpath(".//*[local-name()='t']"))
                        for cm in out_cm.xpath(".//*[local-name()='comment']")
                    ]
                    if out_cm is not None
                    else []
                )
                for idx, cm in enumerate(in_cm.xpath(".//*[local-name()='comment']")):
                    ref = cm.get("ref") or str(idx)
                    c_txt = "".join(t.text or "" for t in cm.xpath(".//*[local-name()='t']"))
                    if contains_japanese(c_txt):
                        in_units[(comment_part, ref)] = c_txt
                        out_units[(comment_part, ref)] = out_texts[idx] if idx < len(out_texts) else c_txt
                        unit_location_aliases[(comment_part, ref)] = os.path.basename(comment_part)

            for chart_part in sorted(n for n in in_names if n.startswith("xl/charts/chart") and n.endswith(".xml")):
                in_items = [s for s in _extract_chart_strings(zin, chart_part) if contains_japanese(s)]
                out_items = _extract_chart_strings(zout, chart_part) if chart_part in out_names else []
                for idx, s_in in enumerate(in_items):
                    coord = f"chart_{idx}"
                    in_units[(chart_part, coord)] = s_in
                    out_units[(chart_part, coord)] = out_items[idx] if idx < len(out_items) else s_in
                    unit_location_aliases[(chart_part, coord)] = os.path.basename(chart_part)

    # Evaluate untranslated_text, generic cut_off_output, and placeholder/wrapper leaks across all Japanese units
    long_specs_by_coord: dict[tuple[str, str], dict[str, Any]] = {}
    for lspec in doc_spec.get("long_paragraph_checks", []):
        coord = str(lspec.get("cell_ref", lspec.get("unit_index", "")))
        long_specs_by_coord[(lspec["part"], coord)] = lspec

    for key, src_txt in in_units.items():
        part, coord = key
        out_txt = out_units.get(key, "")
        alias = unit_location_aliases.get(key, part)
        expected_chunk_id = f"{coord}_{hash_text(src_txt)[:6]}" if fmt == "xlsx" else hash_text(src_txt)[:8]

        if not out_txt.strip() or contains_japanese(out_txt):
            if key not in processed_unit_coords:
                untranslated_skipped_part += 1
                _record_finding("untranslated_text", part, coord, "skipped_xml_part")
            elif (alias, expected_chunk_id) in review_entries or (part, expected_chunk_id) in review_entries:
                untranslated_reverted_logged += 1
                _record_finding("untranslated_text", part, coord, "reverted_with_review_log")
            else:
                untranslated_silent += 1
                _record_finding("untranslated_text", part, coord, "silent_untranslated")
            continue

        wrapper_or_placeholder_leaks += count_wrapper_or_placeholder_leaks(out_txt)
        is_cut, cut_reason = check_cut_off_output(src_txt, out_txt, long_spec=long_specs_by_coord.get(key))
        if is_cut:
            cut_off_output += 1
            _record_finding("cut_off_output", part, coord, cut_reason or "truncated")

    # Evaluate targeted numeric expectations only where translation attempted English (not untranslated verbatim)
    for nspec in doc_spec.get("numeric_checks", []):
        coord = str(nspec.get("cell_ref", nspec.get("unit_index", "")))
        key = (nspec["part"], coord)
        out_txt = out_units.get(key, "")
        if not out_txt.strip() or contains_japanese(out_txt):
            continue
        if not evaluate_numeric_check(out_txt, nspec):
            wrong_number_values += 1
            _record_finding("wrong_number_values", nspec["part"], coord, f"failed_{nspec.get('kind')}")

    # Evaluate safety warning / prohibition polarity preservation
    for pspec in doc_spec.get("prohibition_checks", []):
        coord = str(pspec.get("cell_ref", pspec.get("unit_index", "")))
        key = (pspec["part"], coord)
        out_txt = out_units.get(key, "")
        if not out_txt.strip() or contains_japanese(out_txt):
            continue
        if not check_prohibition_polarity(out_txt, list(pspec.get("expected_negation_any", []))):
            negation_mismatches += 1
            _record_finding("l10n_negation", pspec["part"], coord, "lost_prohibition_polarity")

    total_untranslated = untranslated_skipped_part + untranslated_reverted_logged + untranslated_silent

    return {
        "translatable_units_discovered": len(in_units),
        "wrong_number_values": wrong_number_values,
        "untranslated_text": total_untranslated,
        "untranslated_breakdown": {
            "skipped_part": untranslated_skipped_part,
            "reverted_logged": untranslated_reverted_logged,
            "silent": untranslated_silent,
        },
        "cut_off_output": cut_off_output,
        "lost_formatting": lost_formatting,
        "l10n_qa_diagnostics": {
            "negation_prohibition_mismatches": negation_mismatches,
            "placeholder_or_wrapper_leaks": wrapper_or_placeholder_leaks,
            "inconsistent_repeated_cells": inconsistent_term_groups,
            "review_log_privacy_ok": review_privacy_ok,
        },
        "findings": findings,
    }
