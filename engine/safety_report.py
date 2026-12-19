"""
engine/safety_report.py
=======================
Privacy-safe per-document translation safety report collector and JSON writer.

Records value mismatches, non-blocking warnings, truncation events, leftover
untranslated text, mixed-language skips, flattened multi-style paragraphs,
glossary issues, backend errors, and skipped document parts.

Writes `<output>.report.json` ONLY when at least one issue or skipped part exists.
Raw source text is never included unless `include_source_text=True`.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

from engine.value_verifier import Verdict, VerificationIssue


def get_report_path(output_path: str) -> str:
    """Returns companion report JSON path alongside the translated output file."""
    base, _ = os.path.splitext(output_path)
    return f"{base}.report.json"


@dataclass
class SafetyReport:
    input_path: str = ""
    output_path: str = ""
    direction: str = ""
    include_source_text: bool = False
    issues: list[dict[str, Any]] = field(default_factory=list)
    skipped_parts: list[dict[str, Any]] = field(default_factory=list)
    formatting_flattened_items: list[dict[str, Any]] = field(default_factory=list)

    warnings: int = 0
    truncated: int = 0
    numbers_flagged: int = 0
    untranslated_leaks: int = 0
    mixed_skipped: int = 0
    formatting_flattened: int = 0
    glossary_issues: int = 0
    backend_errors: int = 0

    def record_issue(
        self,
        issue: VerificationIssue,
        location: str = "",
        chunk_id: str = "",
        source_text: str | None = None,
    ) -> None:
        loc = location or issue.location
        entry: dict[str, Any] = {
            "code": issue.code,
            "severity": issue.severity.value if isinstance(issue.severity, Verdict) else str(issue.severity),
            "location": loc,
            "chunk_id": chunk_id,
            "expected": issue.expected,
            "found": issue.found,
            "message": issue.message,
        }
        if self.include_source_text and source_text is not None:
            entry["source_text"] = source_text
        self.issues.append(entry)

        if entry["severity"] in (Verdict.NEEDS_CHECK.value, Verdict.DEFINITE_MISMATCH.value):
            self.warnings += 1
        code = issue.code
        if code in (
            "SCALE_MISMATCH",
            "MISSING_VALUE",
            "SIGN_MISMATCH",
            "AMBIGUOUS_SIGN",
            "CURRENCY_MISMATCH",
            "UNIT_MISMATCH",
            "DATE_SWAP",
            "DATE_MISMATCH",
            "QUARTER_MISMATCH",
            "PERCENT_MISMATCH",
            "MISSING_CURRENCY",
            "EXTRA_VALUE",
        ):
            self.numbers_flagged += 1
        elif code in ("OUTPUT_TRUNCATED", "INPUT_TRUNCATED", "LINE_SPLIT_MISMATCH"):
            self.truncated += 1
        elif code == "UNTRANSLATED_TEXT":
            self.untranslated_leaks += 1
        elif code == "MIXED_LANG_SKIPPED":
            self.mixed_skipped += 1
        elif code.startswith("GLOSSARY_"):
            self.glossary_issues += 1
        elif code.startswith("BACKEND_"):
            self.backend_errors += 1

    def record_formatting_flattened(self, location: str, style_count: int) -> None:
        self.formatting_flattened += 1
        self.formatting_flattened_items.append({"location": location, "distinct_run_styles": style_count})

    def set_skipped_parts(self, parts: list[dict[str, Any]]) -> None:
        self.skipped_parts = list(parts)

    def has_findings(self) -> bool:
        return bool(
            self.issues
            or self.skipped_parts
            or self.formatting_flattened_items
            or self.warnings
            or self.truncated
            or self.numbers_flagged
            or self.untranslated_leaks
            or self.mixed_skipped
            or self.formatting_flattened
            or self.glossary_issues
            or self.backend_errors
        )

    def apply_to_stats(self, stats: dict[str, Any]) -> None:
        stats["warnings"] = self.warnings
        stats["truncated"] = self.truncated
        stats["numbers_flagged"] = self.numbers_flagged
        stats["untranslated_leaks"] = self.untranslated_leaks
        stats["mixed_skipped"] = self.mixed_skipped
        stats["formatting_flattened"] = self.formatting_flattened
        stats["glossary_issues"] = self.glossary_issues
        stats["backend_errors"] = self.backend_errors
        stats["skipped_parts"] = list(self.skipped_parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "input_file": os.path.basename(self.input_path) if self.input_path else "",
            "output_file": os.path.basename(self.output_path) if self.output_path else "",
            "direction": self.direction,
            "include_source_text": self.include_source_text,
            "summary": {
                "warnings": self.warnings,
                "truncated": self.truncated,
                "numbers_flagged": self.numbers_flagged,
                "untranslated_leaks": self.untranslated_leaks,
                "mixed_skipped": self.mixed_skipped,
                "formatting_flattened": self.formatting_flattened,
                "glossary_issues": self.glossary_issues,
                "backend_errors": self.backend_errors,
                "skipped_parts_count": len(self.skipped_parts),
            },
            "skipped_parts": self.skipped_parts,
            "formatting_flattened_items": self.formatting_flattened_items,
            "issues": self.issues,
        }

    def write_if_needed(self, output_path: str) -> str | None:
        """Writes `<output>.report.json` atomically ONLY if findings exist."""
        if not output_path or not self.has_findings():
            return None
        self.output_path = output_path
        report_path = get_report_path(output_path)
        out_dir = os.path.dirname(os.path.abspath(report_path))
        os.makedirs(out_dir, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        fd, tmp_path = tempfile.mkstemp(prefix=".report_", suffix=".json", dir=out_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_path, report_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return report_path
