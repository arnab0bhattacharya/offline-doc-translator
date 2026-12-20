"""
formats/base.py
===============
Abstract base class defining the contract for all document format handlers.
"""

import os
import re
import shutil
import tempfile
import threading
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from engine.core import (
    TranslationResult,
    contains_japanese,
    contains_latin,
    hash_text,
    is_nmt_mode,
    should_translate,
    unescape_xml,
)
from engine.errors import ErrorCode, TranslatorError
from engine.safety_report import SafetyReport
from engine.security_policy import DEFAULT_POLICY, DocumentSecurityPolicy
from engine.value_verifier import Verdict, VerificationIssue
from formats.xml_utils import detect_mixed_run_formatting, mutate_paragraph_text_nodes_lxml

if TYPE_CHECKING:
    from engine.core import TranslationEngine

# Module-level constants for zip bomb protection (derived from DEFAULT_POLICY)
MAX_EXTRACTED_BYTES = DEFAULT_POLICY.max_extracted_bytes
MAX_ARCHIVE_ENTRIES = DEFAULT_POLICY.max_archive_entries
MAX_SINGLE_ENTRY_BYTES = DEFAULT_POLICY.max_single_entry_bytes

# Regex pattern for XML tag attribute matching that handles quoted attributes with '>'
XML_TAG_ATTRS = r'(?:[^>"\']|"[^"]*"|\'[^\']*\')*'


class ZipSecurityError(TranslatorError, zipfile.BadZipFile):
    """Raised when an archive violates document security policies (zip bomb, traversal, disk limits)."""

    def __init__(
        self,
        detail: str = "",
        code: ErrorCode = ErrorCode.E04,
        original_exc: Exception | None = None,
    ):
        super().__init__(code=code, detail=detail, original_exc=original_exc)


class BaseFormatHandler(ABC):
    """Base class for document format translation handlers."""

    def __init__(
        self,
        engine: "TranslationEngine",
        policy: DocumentSecurityPolicy | None = None,
    ):
        self.engine = engine
        self.policy = policy or DEFAULT_POLICY

    @abstractmethod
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
        """
        Translates the document from input_path to output_path.

        Args:
            input_path: Absolute or relative path to source document.
            output_path: Path where translated document should be saved.
            direction: 'ja2en' or 'en2ja'.
            review_log_path: Path for audit log of skipped/failed items.
            progress_cb: Optional callback func(current_step, total_steps, message).
            log_cb: Optional callback func(log_message).
            cancel_event: Optional threading.Event to signal cooperative cancellation.

        Returns:
            Dict with statistics: {"total": int, "translated": int, "reverted": int, "skipped": int}
        """
        pass

    def validate_input_file(self, input_path: str) -> None:
        """Validates that input file exists and does not exceed policy maximum input size."""
        if not os.path.exists(input_path):
            raise TranslatorError(ErrorCode.E04, detail=f"Input file not found: '{input_path}'.")
        file_size = os.path.getsize(input_path)
        if file_size > self.policy.max_input_bytes:
            raise TranslatorError(
                ErrorCode.E04,
                detail=(
                    f"Input file '{os.path.basename(input_path)}' ({file_size / 1024 / 1024:.1f} MB) "
                    f"exceeds maximum allowed size ({self.policy.max_input_bytes / 1024 / 1024:.0f} MB)."
                ),
            )

    def validate_xml_part_size(self, file_path: str) -> None:
        """Validates that an uncompressed XML part does not exceed policy limit."""
        if os.path.exists(file_path):
            part_size = os.path.getsize(file_path)
            if part_size > self.policy.max_xml_part_bytes:
                raise TranslatorError(
                    ErrorCode.E04,
                    detail=(
                        f"XML part '{os.path.basename(file_path)}' ({part_size / 1024 / 1024:.1f} MB) "
                        f"exceeds maximum allowed size ({self.policy.max_xml_part_bytes / 1024 / 1024:.0f} MB)."
                    ),
                )

    @staticmethod
    def extract_zip(
        archive_path: str,
        target_dir: str,
        policy: DocumentSecurityPolicy | None = None,
    ) -> None:
        """Extracts an OOXML archive with disk-aware decompression-bomb protection."""
        pol = policy or DEFAULT_POLICY
        target_root = os.path.abspath(target_dir)
        if os.path.exists(target_root):
            shutil.rmtree(target_root, ignore_errors=True)
        os.makedirs(target_root, exist_ok=True)

        try:
            with zipfile.ZipFile(archive_path, "r") as z:
                members = z.infolist()

                # 1. Check entry count
                if len(members) > pol.max_archive_entries:
                    raise ZipSecurityError(
                        detail=(
                            f"Archive has {len(members)} entries (max {pol.max_archive_entries}). "
                            f"Refusing to extract — possible zip bomb."
                        ),
                        code=ErrorCode.E04,
                    )

                # 2. Check total declared uncompressed size, single-entry size, and compression ratio
                total_uncompressed = 0
                for member in members:
                    if member.file_size > pol.max_single_entry_bytes:
                        raise ZipSecurityError(
                            detail=(
                                f"Archive member '{member.filename}' is {member.file_size / 1024 / 1024:.0f} MB "
                                f"(max {pol.max_single_entry_bytes / 1024 / 1024:.0f} MB)."
                            ),
                            code=ErrorCode.E04,
                        )

                    if member.compress_size > 0 and pol.max_compression_ratio > 0:
                        ratio = member.file_size / member.compress_size
                        if ratio > pol.max_compression_ratio:
                            raise ZipSecurityError(
                                detail=(
                                    f"Archive member '{member.filename}' exceeds maximum compression ratio "
                                    f"({ratio:.1f}:1 > {pol.max_compression_ratio:.0f}:1). "
                                    f"Refusing to extract — possible zip bomb."
                                ),
                                code=ErrorCode.E04,
                            )

                    total_uncompressed += member.file_size

                # 3. Check total uncompressed size limit
                if total_uncompressed > pol.max_extracted_bytes:
                    raise ZipSecurityError(
                        detail=(
                            f"Archive total uncompressed size is {total_uncompressed / 1024 / 1024:.0f} MB "
                            f"(max {pol.max_extracted_bytes / 1024 / 1024:.0f} MB). "
                            f"Refusing to extract — possible zip bomb."
                        ),
                        code=ErrorCode.E04,
                    )

                # 4. Usable free disk space check
                try:
                    probe_dir = target_root if os.path.exists(target_root) else os.path.dirname(target_root)
                    free_disk_bytes = shutil.disk_usage(probe_dir).free
                except OSError:
                    free_disk_bytes = float("inf")

                required_disk_bytes = total_uncompressed + pol.min_free_disk_after_extract_bytes
                if required_disk_bytes > free_disk_bytes:
                    raise ZipSecurityError(
                        detail=(
                            f"Insufficient disk space for archive extraction: required "
                            f"{required_disk_bytes / 1024 / 1024:.1f} MB (archive: {total_uncompressed / 1024 / 1024:.1f} MB + "
                            f"reserve: {pol.min_free_disk_after_extract_bytes / 1024 / 1024:.1f} MB), "
                            f"available: {free_disk_bytes / 1024 / 1024:.1f} MB."
                        ),
                        code=ErrorCode.E04,
                    )

                # 5. Path traversal check (Zip Slip)
                for member in members:
                    normalized_name = member.filename.replace("\\", "/")
                    member_path = os.path.abspath(os.path.join(target_root, normalized_name))
                    if os.path.commonpath([target_root, member_path]) != target_root:
                        raise ZipSecurityError(
                            detail=f"Unsafe archive member: {member.filename}",
                            code=ErrorCode.E04,
                        )

                z.extractall(target_root)

        except zipfile.BadZipFile as bzf:
            if os.path.exists(target_root):
                shutil.rmtree(target_root, ignore_errors=True)
            if isinstance(bzf, ZipSecurityError):
                raise
            raise ZipSecurityError(
                detail=f"Corrupted or invalid zip archive '{os.path.basename(archive_path)}': {bzf}",
                code=ErrorCode.E04,
                original_exc=bzf,
            ) from bzf
        except Exception:
            if os.path.exists(target_root):
                shutil.rmtree(target_root, ignore_errors=True)
            raise

    @staticmethod
    def pack_zip(source_dir: str, output_archive: str) -> None:
        """Writes, integrity-checks, and atomically replaces an OOXML archive."""
        out_dir = os.path.dirname(os.path.abspath(output_archive))
        os.makedirs(out_dir, exist_ok=True)
        fd, temp_archive = tempfile.mkstemp(prefix=".translated_", suffix=".zip", dir=out_dir)
        os.close(fd)
        try:
            with zipfile.ZipFile(temp_archive, "w", zipfile.ZIP_DEFLATED) as z:
                for root, _, files in os.walk(source_dir):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, source_dir)
                        z.write(file_path, arcname)

            with zipfile.ZipFile(temp_archive, "r") as z:
                if z.testzip() is not None:
                    raise ZipSecurityError(
                        detail="Translated archive failed integrity validation.",
                        code=ErrorCode.E04,
                    )
            os.replace(temp_archive, output_archive)
        finally:
            if os.path.exists(temp_archive):
                os.remove(temp_archive)

    # ── Shared OOXML Text-Unit Processing ─────────────────────────

    @staticmethod
    def count_translatable_paragraphs_in_xml(
        xml_str: str,
        tag_prefix: str,
        direction: str,
    ) -> int:
        """
        Counts total translatable paragraphs in an OOXML XML string.
        tag_prefix is 'w' for Word (.docx) or 'a' for PowerPoint (.pptx).
        Robust against arbitrarily nested paragraphs (e.g. textboxes, shapes).
        """
        total = 0
        p_open = rf"<{tag_prefix}:p\b{XML_TAG_ATTRS}(?<!/)>"
        innermost_p = re.compile(
            rf"({p_open})((?:(?!{p_open}).)*?)(</{tag_prefix}:p>)",
            re.DOTALL,
        )
        t_pattern = re.compile(rf"<{tag_prefix}:t\b{XML_TAG_ATTRS}>(.*?)</{tag_prefix}:t>", re.DOTALL)

        current_xml = xml_str
        while True:
            matches = list(innermost_p.finditer(current_xml))
            if not matches:
                break
            for m in matches:
                t_matches = t_pattern.findall(m.group(2))
                full_text = unescape_xml("".join(t_matches)).strip()
                if full_text and should_translate(full_text, direction):
                    total += 1
            current_xml = innermost_p.sub("__P__", current_xml)
        return total

    @staticmethod
    def extract_paragraph_text_nodes(
        p_content: str,
        tag_prefix: str,
    ) -> tuple[str, list[Any]]:
        """
        Extracts unescaped aggregated text and regex match objects for <prefix:t> nodes.
        tag_prefix is 'w' for Word (.docx) or 'a' for PowerPoint (.pptx).
        """
        t_pattern = re.compile(rf"(<{tag_prefix}:t\b{XML_TAG_ATTRS}>)(.*?)(</{tag_prefix}:t>)", re.DOTALL)
        t_matches = list(t_pattern.finditer(p_content))
        if not t_matches:
            return "", []
        full_text = unescape_xml("".join(m.group(2) for m in t_matches))
        return full_text, t_matches

    def _translate_and_replace_text_nodes(
        self,
        full_text: str,
        t_matches: list[Any],
        p_content: str,
        direction: str,
        context: str | Callable[[str], str | None] | None,
        part_name: str,
        review_log_path: str | None,
        stats: dict[str, int],
        progress_state: dict[str, Any],
        progress_cb: Callable[[int, int, str], None] | None,
        log_cb: Callable[[str], None] | None,
        tag_prefix: str,
        recent_paragraphs: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        extra_nsmap: dict[str, str] | None = None,
        safety_report: SafetyReport | None = None,
        doc_unique_results: dict[str, TranslationResult] | None = None,
    ) -> str | None:
        """
        Shared logic for translating and replacing text units within an OOXML paragraph:
        1. Validates text and checks should_translate.
        2. Dispatches progress callback.
        3. Calls self.engine.translate_chunk with context and error handling.
        4. On translation: replaces first <tag_prefix:t> node with translated text
           (marked xml:space="preserve") and empties subsequent nodes.
        5. Updates stats and optional sliding context list (recent_paragraphs).

        Returns:
            Modified p_content string if translated, or None if skipped/reverted/unmodified.
        """
        if cancel_event and cancel_event.is_set():
            raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

        if not t_matches or not full_text or not full_text.strip():
            return None

        if len(full_text) > self.policy.max_text_chunk_chars:
            raise TranslatorError(
                ErrorCode.E04,
                detail=(
                    f"Text chunk length ({len(full_text)} chars) exceeds maximum allowed limit "
                    f"({self.policy.max_text_chunk_chars} chars)."
                ),
            )

        stats["total"] += 1

        if not should_translate(full_text, direction):
            stats["skipped"] += 1
            if direction == "en2ja" and contains_latin(full_text) and contains_japanese(full_text):
                stats["mixed_skipped"] = stats.get("mixed_skipped", 0) + 1
                if safety_report is not None:
                    safety_report.record_issue(
                        VerificationIssue(
                            code="MIXED_LANG_SKIPPED",
                            severity=Verdict.NEEDS_CHECK,
                            expected="translated_mixed_text",
                            found="skipped_mixed_en_ja",
                            message="Mixed English+Japanese paragraph skipped in en2ja mode.",
                            location=part_name,
                        ),
                        location=part_name,
                        chunk_id=hash_text(full_text)[:8],
                        source_text=full_text,
                    )
            if recent_paragraphs is not None:
                recent_paragraphs.append(full_text.strip())
                if len(recent_paragraphs) > 2:
                    recent_paragraphs.pop(0)
            return None

        if cancel_event and cancel_event.is_set():
            raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

        progress_state["current"] += 1
        cur_idx = progress_state["current"]
        total_items = progress_state["total"]

        if progress_cb:
            progress_cb(cur_idx, total_items, f'[{cur_idx}/{total_items}] {part_name}: "{full_text[:20]}.."')

        context_str = context(full_text) if callable(context) else context
        chunk_id = hash_text(full_text)[:8]

        use_unique_memo = doc_unique_results is not None and is_nmt_mode(getattr(self.engine, "mode", None))
        if use_unique_memo and full_text in doc_unique_results:
            result = doc_unique_results[full_text]
            if result.was_reverted and review_log_path:
                self.engine.log_needs_review(
                    review_log_path,
                    part_name,
                    chunk_id,
                    full_text,
                    hash_text(full_text),
                    reason_code=result.issues[0].code if getattr(result, "issues", None) else "TRANSLATION_FAILED",
                    severity=result.verdict.value if hasattr(result, "verdict") else "",
                )
        else:
            result = self.engine.translate_chunk(
                text=full_text,
                direction=direction,
                context=context_str,
                location_id=part_name,
                chunk_id=chunk_id,
                review_log_path=review_log_path,
                log_cb=log_cb,
            )
            if isinstance(result, tuple):
                result = TranslationResult(*result)
            if use_unique_memo:
                doc_unique_results[full_text] = result

        if cancel_event and cancel_event.is_set():
            raise TranslatorError(ErrorCode.E09, detail="Translation cancelled by user.")

        res_issues = getattr(result, "issues", None) or []
        if safety_report is not None and res_issues:
            for issue in res_issues:
                safety_report.record_issue(
                    issue,
                    location=part_name,
                    chunk_id=chunk_id,
                    source_text=full_text,
                )

        if result.was_reverted:
            stats["reverted"] += 1
            if recent_paragraphs is not None:
                recent_paragraphs.append(full_text.strip())
                if len(recent_paragraphs) > 2:
                    recent_paragraphs.pop(0)
            return None

        if result.was_translated:
            stats["translated"] += 1

            if recent_paragraphs is not None:
                recent_paragraphs.append(result.text.strip())
                if len(recent_paragraphs) > 2:
                    recent_paragraphs.pop(0)

            style_count = detect_mixed_run_formatting(
                p_content=p_content,
                tag_prefix=tag_prefix,
                extra_nsmap=extra_nsmap,
            )
            if style_count > 1:
                stats["formatting_flattened"] = stats.get("formatting_flattened", 0) + 1
                if safety_report is not None:
                    safety_report.record_formatting_flattened(part_name, style_count)

            # Primary and exclusive safe path: lxml DOM mutation with complete namespace awareness
            dom_mutated = mutate_paragraph_text_nodes_lxml(
                p_content=p_content,
                tag_prefix=tag_prefix,
                translated_text=result.text,
                extra_nsmap=extra_nsmap,
            )
            if dom_mutated is not None:
                return dom_mutated

            raise TranslatorError(
                ErrorCode.E04, detail=f"Failed DOM mutation for text unit in {part_name}: no valid text nodes found."
            )

        return None
