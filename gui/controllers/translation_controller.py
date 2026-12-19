"""
gui/controllers/translation_controller.py
=========================================
Bridges UI events with the background TranslationQueue.
"""

import os
import time
from collections.abc import Callable
from typing import Any

from engine.cache import CachePolicy
from engine.core import TranslationMode
from engine.queue_manager import JobStatus, TranslationJob, TranslationQueue


class TranslationController:
    """
    Manages translation queue interactions, job submissions, and callback routing.
    """

    def __init__(
        self,
        on_job_update: Callable[[TranslationJob], None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ):
        self.on_job_update = on_job_update
        self.on_log = on_log
        self._current_batch_ids: set[str] = set()
        self._batch_start_time: float | None = None
        self.default_cache_policy: CachePolicy = CachePolicy.ENCRYPTED_PERSISTENT
        self.last_review_log: str | None = None
        self.completed_review_logs: list[str] = []

        self.queue = TranslationQueue(
            on_job_update=self._handle_job_update,
            on_log=self._handle_log,
        )

    def _handle_job_update(self, job: TranslationJob) -> None:
        if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            if getattr(job, "review_log_path", None):
                self.last_review_log = job.review_log_path
                if os.path.exists(job.review_log_path) and os.path.getsize(job.review_log_path) > 0:
                    if job.review_log_path not in self.completed_review_logs:
                        self.completed_review_logs.append(job.review_log_path)

        if self.on_job_update:
            try:
                self.on_job_update(job)
            except Exception:
                pass

    def _handle_log(self, job_id: str, message: str) -> None:
        if self.on_log:
            try:
                self.on_log(job_id, message)
            except Exception:
                pass

    def add_job(
        self,
        input_path: str,
        output_path: str,
        direction: str,
        mode: TranslationMode | str,
        model_name: str,
        glossary: dict[str, str],
        include_source_text: bool = False,
        cache_policy: CachePolicy | str | None = None,
    ) -> str:
        """Enqueues a single translation job."""
        effective_cache_policy = cache_policy if cache_policy is not None else self.default_cache_policy
        return self.queue.add_job(
            input_path=input_path,
            output_path=output_path,
            direction=direction,
            mode=mode,
            model_name=model_name,
            glossary=glossary,
            include_source_text=include_source_text,
            cache_policy=effective_cache_policy,
        )

    def start_batch(
        self,
        input_files: list[str] | list[dict[str, Any]],
        direction: str = "ja2en",
        mode: TranslationMode | str = TranslationMode.MACHINE_TRANSLATION,
        model_name: str = "gemma4:e2b-it-qat",
        glossary: dict[str, str] | None = None,
        include_source_text: bool = False,
        cache_policy: CachePolicy | str | None = None,
    ) -> list[tuple[str, str, str]]:
        """
        Calculates output paths and adds multiple documents to the queue.
        Supports list of file path strings or list of specification dicts:
        {"path": str, "direction": str, "mode": TranslationMode|str, "model_name": str}.
        Returns list of (job_id, input_path, output_path).
        """
        if not self._current_batch_ids or self.is_batch_complete():
            self._current_batch_ids = set()
            self._batch_start_time = time.time()

        effective_glossary = glossary or {}
        effective_cache_policy = cache_policy if cache_policy is not None else self.default_cache_policy
        dispatched: list[tuple[str, str, str]] = []
        for item in input_files:
            if isinstance(item, dict):
                input_path = item["path"]
                item_direction = item.get("direction", direction)
                item_mode = item.get("mode", mode)
                item_model = item.get("model_name", model_name)
            else:
                input_path = item
                item_direction = direction
                item_mode = mode
                item_model = model_name

            if not os.path.exists(input_path):
                continue
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_{item_direction}{ext}"

            job_id = self.add_job(
                input_path=input_path,
                output_path=output_path,
                direction=item_direction,
                mode=item_mode,
                model_name=item_model,
                glossary=effective_glossary,
                include_source_text=include_source_text,
                cache_policy=effective_cache_policy,
            )
            dispatched.append((job_id, input_path, output_path))
            self._current_batch_ids.add(job_id)
        return dispatched

    def get_current_batch_ids(self) -> set[str]:
        """Returns the set of job IDs in the current active batch."""
        return set(self._current_batch_ids)

    @property
    def is_busy(self) -> bool:
        """Returns True if any translation job is currently running or queued in the background."""
        jobs = self.queue.get_all_jobs()
        return any(j.status in (JobStatus.QUEUED, JobStatus.RUNNING) for j in jobs)

    def is_batch_complete(self, batch_ids: set[str] | None = None) -> bool:
        """Returns True if all jobs in the batch have reached a terminal status."""
        ids = batch_ids if batch_ids is not None else self._current_batch_ids
        if not ids:
            return False
        terminal = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
        for jid in ids:
            job = self.get_job(jid)
            if job is None or job.status not in terminal:
                return False
        return True

    def get_batch_summary(self, batch_ids: set[str] | None = None) -> dict[str, Any]:
        """
        Calculates aggregate statistics across all jobs in the given or current batch.
        """
        ids = batch_ids if batch_ids is not None else self._current_batch_ids
        jobs = [self.get_job(jid) for jid in ids]
        valid_jobs = [j for j in jobs if j is not None]

        completed = [j for j in valid_jobs if j.status == JobStatus.COMPLETED]
        failed = [j for j in valid_jobs if j.status == JobStatus.FAILED]
        cancelled = [j for j in valid_jobs if j.status == JobStatus.CANCELLED]

        total_translated = sum((j.result or {}).get("translated", 0) for j in completed)
        total_reverted = sum((j.result or {}).get("reverted", 0) for j in completed)
        total_skipped = sum((j.result or {}).get("skipped", 0) for j in completed)
        total_chunks = sum((j.result or {}).get("total", 0) for j in completed)
        total_warnings = sum((j.result or {}).get("warnings", 0) for j in completed)
        total_truncated = sum((j.result or {}).get("truncated", 0) for j in completed)
        total_flattened = sum((j.result or {}).get("formatting_flattened", 0) for j in completed)
        total_skipped_parts = sum(len((j.result or {}).get("skipped_parts") or []) for j in completed)

        start_times = [j.started_at for j in valid_jobs if j.started_at is not None]
        end_times = [j.completed_at for j in valid_jobs if j.completed_at is not None]

        if start_times and end_times:
            elapsed = max(0.0, max(end_times) - min(start_times))
        elif self._batch_start_time is not None:
            elapsed = max(0.0, time.time() - self._batch_start_time)
        else:
            elapsed = 0.0

        secs = max(0, round(elapsed))
        m, s = divmod(secs, 60)
        formatted_time = f"{m}m {s:02d}s" if m > 0 else f"{s}s"

        review_logs = [
            j.review_log_path
            for j in completed
            if j.review_log_path and os.path.exists(j.review_log_path) and os.path.getsize(j.review_log_path) > 0
        ]
        report_paths = [
            rp
            for j in completed
            for rp in [(j.result or {}).get("report_path")]
            if rp and os.path.exists(rp) and os.path.getsize(rp) > 0
        ]

        output_paths = [j.output_path for j in completed if j.output_path and os.path.exists(j.output_path)]
        common_dir = ""
        if output_paths:
            try:
                if len(output_paths) == 1:
                    common_dir = os.path.dirname(os.path.abspath(output_paths[0]))
                else:
                    cd = os.path.commonpath([os.path.abspath(p) for p in output_paths])
                    common_dir = os.path.dirname(cd) if os.path.isfile(cd) else cd
            except Exception:
                common_dir = os.path.dirname(os.path.abspath(output_paths[0]))

        files_line = f"Files: {len(completed)} completed, {len(failed)} failed"
        if cancelled:
            files_line += f", {len(cancelled)} cancelled"

        chunk_parts = [f"{total_translated} translated"]
        if total_reverted > 0:
            chunk_parts.append(f"{total_reverted} reverted")
        if total_skipped > 0:
            chunk_parts.append(f"{total_skipped} skipped")
        chunks_line = f"Chunks: {', '.join(chunk_parts)}"

        extra_parts = []
        if total_warnings > 0:
            extra_parts.append(f"{total_warnings} warning{'s' if total_warnings != 1 else ''}")
        if total_truncated > 0:
            extra_parts.append(f"{total_truncated} truncated")
        if total_flattened > 0:
            extra_parts.append(f"{total_flattened} formatting flattened")
        if total_skipped_parts > 0:
            extra_parts.append(f"{total_skipped_parts} skipped document part{'s' if total_skipped_parts != 1 else ''}")

        if review_logs:
            num = len(review_logs)
            rev_line = (
                f"Review logs: {num} file{'s' if num != 1 else ''} {'have' if num != 1 else 'has'} items to review"
            )
            if extra_parts:
                rev_line += f" ({', '.join(extra_parts)})"
        elif extra_parts:
            rev_line = f"Review report: {', '.join(extra_parts)}"
        else:
            rev_line = "Review report: No issues detected in translated parts (0 skipped parts)"

        formatted_text = f"≡ Batch Summary\n{files_line}\n{chunks_line}\nTotal time: {formatted_time}\n{rev_line}"

        return {
            "total_files": len(valid_jobs),
            "completed_count": len(completed),
            "failed_count": len(failed),
            "cancelled_count": len(cancelled),
            "translated_chunks": total_translated,
            "reverted_chunks": total_reverted,
            "skipped_chunks": total_skipped,
            "total_chunks": total_chunks,
            "warnings_count": total_warnings,
            "truncated_count": total_truncated,
            "formatting_flattened_count": total_flattened,
            "skipped_parts_count": total_skipped_parts,
            "elapsed_seconds": elapsed,
            "formatted_time": formatted_time,
            "review_log_paths": review_logs,
            "report_paths": report_paths,
            "output_paths": output_paths,
            "common_dir": common_dir,
            "formatted_text": formatted_text,
            "jobs": valid_jobs,
        }

    def cancel_job(self, job_id: str) -> bool:
        """Cancels a queued or running job."""
        return self.queue.cancel_job(job_id)

    def clear_completed(self) -> None:
        """Removes completed and failed jobs from queue history."""
        self.queue.clear_completed()

    def get_job(self, job_id: str) -> TranslationJob | None:
        """Returns a job by ID."""
        return self.queue.get_job(job_id)

    def get_all_jobs(self) -> list[TranslationJob]:
        """Returns all jobs in order."""
        return self.queue.get_all_jobs()

    def shutdown(self) -> None:
        """Stops worker thread gracefully."""
        self.queue.shutdown()
