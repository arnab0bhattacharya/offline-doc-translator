"""
formats/part_inventory.py
=========================
Scans OOXML ZIP archives (.docx, .pptx, .xlsx) to discover non-empty text
inside currently untranslated document parts so nothing is skipped silently.

Privacy-safe: records part type, archive path, item count, and whether script
matching the direction exists — never raw document text.
"""

from __future__ import annotations

import zipfile
from typing import Any

from formats.xml_utils import parse_xml_safely


def _count_text_nodes(xml_bytes: bytes, xpaths: list[str]) -> tuple[int, list[str]]:
    """Counts non-empty text items matching any xpath in an XML part."""
    try:
        root, _ = parse_xml_safely(xml_bytes)
    except Exception:
        return 0, []
    texts: list[str] = []
    for xp in xpaths:
        for node in root.xpath(xp):
            val = (node.text or "").strip() if hasattr(node, "text") else str(node).strip()
            if val:
                texts.append(val)
    return len(texts), texts


def _matches_direction(texts: list[str], direction: str) -> bool:
    from engine.core import should_translate

    return any(should_translate(t, direction) for t in texts)


def scan_skipped_ooxml_parts(zip_path: str, fmt: str, direction: str) -> list[dict[str, Any]]:
    """
    Inspects an input OOXML archive and returns metadata for every skipped XML part
    that contains translatable text for `direction`.
    """
    skipped: list[dict[str, Any]] = []
    fmt = fmt.lower().lstrip(".")

    with zipfile.ZipFile(zip_path, "r") as z:
        names = sorted(z.namelist())

        if fmt == "docx":
            rules = [
                ("comment", lambda n: n.startswith("word/comments") and n.endswith(".xml"), [".//*[local-name()='t']"]),
                (
                    "chart",
                    lambda n: n.startswith("word/charts/") and n.endswith(".xml"),
                    [
                        ".//*[local-name()='title']//*[local-name()='t']",
                        ".//*[local-name()='ser']/*[local-name()='tx']//*[local-name()='v']",
                        ".//*[local-name()='cat']//*[local-name()='v']",
                    ],
                ),
                (
                    "smartart",
                    lambda n: n.startswith("word/diagrams/") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "doc_properties",
                    lambda n: n == "docProps/core.xml",
                    [
                        ".//*[local-name()='title' or local-name()='subject' or local-name()='description' or local-name()='keywords']"
                    ],
                ),
            ]
        elif fmt == "pptx":
            rules = [
                (
                    "speaker_notes",
                    lambda n: n.startswith("ppt/notesSlides/notesSlide") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "chart",
                    lambda n: n.startswith("ppt/charts/chart") and n.endswith(".xml"),
                    [
                        ".//*[local-name()='title']//*[local-name()='t']",
                        ".//*[local-name()='ser']/*[local-name()='tx']//*[local-name()='v']",
                        ".//*[local-name()='cat']//*[local-name()='v']",
                    ],
                ),
                (
                    "smartart",
                    lambda n: n.startswith("ppt/diagrams/") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "comment",
                    lambda n: n.startswith("ppt/comments/") and n.endswith(".xml"),
                    [".//*[local-name()='text']"],
                ),
                (
                    "slide_master",
                    lambda n: n.startswith("ppt/slideMasters/") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "slide_layout",
                    lambda n: n.startswith("ppt/slideLayouts/") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "notes_master",
                    lambda n: n.startswith("ppt/notesMasters/") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "handout_master",
                    lambda n: n.startswith("ppt/handoutMasters/") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "doc_properties",
                    lambda n: n == "docProps/core.xml",
                    [
                        ".//*[local-name()='title' or local-name()='subject' or local-name()='description' or local-name()='keywords']"
                    ],
                ),
            ]
        elif fmt == "xlsx":
            # Sheet tab names in xl/workbook.xml handled separately (attribute values)
            if "xl/workbook.xml" in names:
                try:
                    wb_root, _ = parse_xml_safely(z.read("xl/workbook.xml"))
                    tab_names = [s.get("name") or "" for s in wb_root.xpath(".//*[local-name()='sheet']")]
                    trans_tabs = [t for t in tab_names if _matches_direction([t], direction)]
                    if trans_tabs:
                        skipped.append(
                            {"part_type": "sheet_tab_name", "path": "xl/workbook.xml", "item_count": len(trans_tabs)}
                        )
                except Exception:
                    pass

            # Worksheet print headers/footers
            for name in names:
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                    count, texts = _count_text_nodes(
                        z.read(name),
                        [
                            ".//*[local-name()='oddHeader' or local-name()='oddFooter' or local-name()='evenHeader' or local-name()='evenFooter' or local-name()='firstHeader' or local-name()='firstFooter']"
                        ],
                    )
                    if count and _matches_direction(texts, direction):
                        skipped.append({"part_type": "header_footer", "path": name, "item_count": count})

            rules = [
                (
                    "comment",
                    lambda n: (
                        (n.startswith("xl/comments") or n.startswith("xl/threadedComments/")) and n.endswith(".xml")
                    ),
                    [".//*[local-name()='t' or local-name()='text']"],
                ),
                (
                    "chart",
                    lambda n: n.startswith("xl/charts/chart") and n.endswith(".xml"),
                    [
                        ".//*[local-name()='title']//*[local-name()='t']",
                        ".//*[local-name()='ser']/*[local-name()='tx']//*[local-name()='v']",
                        ".//*[local-name()='cat']//*[local-name()='v']",
                    ],
                ),
                (
                    "drawing_shape",
                    lambda n: n.startswith("xl/drawings/drawing") and n.endswith(".xml"),
                    [".//*[local-name()='t']"],
                ),
                (
                    "doc_properties",
                    lambda n: n == "docProps/core.xml",
                    [
                        ".//*[local-name()='title' or local-name()='subject' or local-name()='description' or local-name()='keywords']"
                    ],
                ),
            ]
        else:
            return skipped

        for part_type, predicate, xpaths in rules:
            for name in names:
                if not predicate(name):
                    continue
                count, texts = _count_text_nodes(z.read(name), xpaths)
                if count and _matches_direction(texts, direction):
                    skipped.append({"part_type": part_type, "path": name, "item_count": count})

    return skipped
