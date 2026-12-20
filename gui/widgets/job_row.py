"""
gui/widgets/job_row.py
======================
Reusable widget representing a single active, queued, or completed translation job row.
"""

import os
import time
from collections.abc import Callable
from tkinter import messagebox

import customtkinter as ctk

from engine.platform_utils import open_file_in_os, open_folder_in_os
from engine.queue_manager import JobStatus, TranslationJob, format_eta
from gui.theme import THEME


class JobRow(ctk.CTkFrame):
    """
    Renders and manages a single job row in the translation queue.
    """

    _output_path: str = ""
    _review_log_path: str = ""
    open_file_button: ctk.CTkButton | None = None
    open_folder_button: ctk.CTkButton | None = None
    review_button: ctk.CTkButton | None = None
    cancel_button: ctk.CTkButton | None = None
    actions_frame: ctk.CTkFrame | None = None
    st_label: ctk.CTkLabel | None = None
    progress_bar: ctk.CTkProgressBar | None = None
    name_label: ctk.CTkLabel | None = None
    badge_label: ctk.CTkLabel | None = None
    direction_badge: ctk.CTkLabel | None = None
    engine_badge: ctk.CTkLabel | None = None

    def __init__(self, master, job: TranslationJob, on_cancel: Callable[[str], None] | None = None, **kwargs):
        super().__init__(master, fg_color=THEME["staging_bg"], corner_radius=8, **kwargs)
        self.job_id = job.id
        self.on_cancel = on_cancel
        self._output_path = getattr(job, "output_path", "")
        self._review_log_path = getattr(job, "review_log_path", "")

        ext = os.path.splitext(job.input_path)[1].lower().replace(".", "").upper()
        bcolor = THEME.get(f"badge_{ext.lower()}", THEME["primary"])

        # Format Badge
        self.badge_label = ctk.CTkLabel(
            self,
            text=f" {ext} ",
            font=ctk.CTkFont(size=9, weight="bold"),
            fg_color=bcolor,
            corner_radius=4,
            text_color="#FFFFFF",
        )
        self.badge_label.pack(side="left", padx=(8, 6), pady=8)

        # File Name
        name = os.path.basename(job.input_path)
        self.name_label = ctk.CTkLabel(
            self,
            text=name,
            font=ctk.CTkFont(size=11, weight="bold"),
            width=180,
            anchor="w",
            text_color=THEME["text_primary"],
        )
        self.name_label.pack(side="left", padx=4)

        # Direction Badge
        dir_val = getattr(job, "direction", "ja2en") or "ja2en"
        dir_disp = "JA → EN" if dir_val == "ja2en" else "EN → JA"
        self.direction_badge = ctk.CTkLabel(
            self,
            text=f" {dir_disp} ",
            font=ctk.CTkFont(size=9, weight="bold"),
            fg_color=THEME["btn_secondary"],
            text_color=THEME["btn_sec_text"],
            corner_radius=4,
        )
        self.direction_badge.pack(side="left", padx=(2, 4))

        # Engine Badge
        mode_val = getattr(job, "mode", "") or ""
        mode_str = mode_val.value if hasattr(mode_val, "value") else str(mode_val)
        is_mt = "machine" in mode_str.lower() or "nmt" in mode_str.lower() or "madlad" in mode_str.lower()
        if is_mt:
            engine_text = "⚡ MT"
        else:
            model = getattr(job, "model_name", "") or "AI"
            short_model = model.split(":")[0]
            engine_text = f"★ {short_model}"
        self.engine_badge = ctk.CTkLabel(
            self,
            text=f" {engine_text} ",
            font=ctk.CTkFont(size=9, weight="bold"),
            fg_color=THEME["btn_secondary"],
            text_color=THEME["btn_sec_text"],
            corner_radius=4,
        )
        self.engine_badge.pack(side="left", padx=(0, 6))

        # Progress Bar
        self.progress_bar = ctk.CTkProgressBar(self, height=8, corner_radius=4)
        self.progress_bar.set(0)
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=8)

        # Status Label
        self.st_label = ctk.CTkLabel(
            self, text="Queued", font=ctk.CTkFont(size=10), width=180, anchor="w", text_color=THEME["text_secondary"]
        )
        self.st_label.pack(side="left", padx=4)

        # Actions Container Frame (right side)
        self.actions_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.actions_frame.pack(side="right", padx=6)

        # Cancel Button
        self.cancel_button = ctk.CTkButton(
            self.actions_frame,
            text="✕",
            width=24,
            height=22,
            font=ctk.CTkFont(size=10),
            fg_color=THEME["error"],
            hover_color=THEME["cancel_hover"],
            command=self._handle_cancel,
        )
        self.cancel_button.pack(side="right")

        # Micro Action Buttons (displayed after job completion)
        self.open_file_button = ctk.CTkButton(
            self.actions_frame,
            text="▤",
            width=24,
            height=22,
            font=ctk.CTkFont(size=11),
            fg_color=THEME["btn_secondary"],
            hover_color=THEME["btn_sec_hover"],
            text_color=THEME["btn_sec_text"],
            command=self._handle_open_file,
        )

        self.open_folder_button = ctk.CTkButton(
            self.actions_frame,
            text="▣",
            width=24,
            height=22,
            font=ctk.CTkFont(size=11),
            fg_color=THEME["btn_secondary"],
            hover_color=THEME["btn_sec_hover"],
            text_color=THEME["btn_sec_text"],
            command=self._handle_open_folder,
        )

        self.review_button = ctk.CTkButton(
            self.actions_frame,
            text="⚠",
            width=24,
            height=22,
            font=ctk.CTkFont(size=11),
            fg_color=THEME["warning"],
            hover_color=THEME["review_hover"],
            command=self._handle_open_review,
        )

        # Aliases for dictionary-style compatibility
        self.row = self
        self.progress = self.progress_bar
        self.status_label = self.st_label
        self.cancel_btn = self.cancel_button
        self.open_file_btn = self.open_file_button
        self.open_folder_btn = self.open_folder_button
        self.review_btn = self.review_button

        self.update_job(job)

    def __getitem__(self, key: str):
        aliases = {
            "row": self.row,
            "progress": self.progress,
            "status_label": self.status_label,
            "cancel_btn": self.cancel_btn,
            "open_file_btn": self.open_file_btn,
            "open_folder_btn": self.open_folder_btn,
            "review_btn": self.review_btn,
            "direction_badge": self.direction_badge,
            "engine_badge": self.engine_badge,
        }
        if key in aliases:
            return aliases[key]
        raise KeyError(key)

    def _handle_cancel(self):
        if self.on_cancel:
            self.cancel_button.configure(state="disabled")
            self.on_cancel(self.job_id)

    def _handle_open_file(self):
        target = self._output_path
        if not target or not os.path.exists(target):
            messagebox.showwarning("File Not Found", f"Output file does not exist:\n{target}")
            return
        try:
            open_file_in_os(target)
        except Exception as e:
            messagebox.showerror("Cannot Open File", str(e))

    def _handle_open_folder(self):
        target = self._output_path
        if not target:
            return
        try:
            open_folder_in_os(target, select_file=True)
        except Exception as e:
            messagebox.showerror("Cannot Open Folder", str(e))

    def _handle_open_review(self):
        target = self._review_log_path
        report_target = getattr(self, "_report_path", "")
        opened = False
        for path in (target, report_target):
            if isinstance(path, (str, os.PathLike)) and path and os.path.exists(path):
                try:
                    open_file_in_os(path)
                    opened = True
                except Exception as e:
                    messagebox.showerror("Cannot Open Review Report", str(e))
                    return
        if not opened:
            messagebox.showinfo("No Review Report", "No review log or report was generated for this job.")

    def update_job(self, job: TranslationJob) -> None:
        """Applies updated status, progress, and error display for the job."""
        self._output_path = getattr(job, "output_path", "") or self._output_path
        self._review_log_path = getattr(job, "review_log_path", "") or self._review_log_path
        raw_result = getattr(job, "result", None)
        res_report = raw_result.get("report_path") if isinstance(raw_result, dict) else None
        prev_report = getattr(self, "_report_path", "")
        self._report_path = (
            res_report
            if isinstance(res_report, (str, os.PathLike)) and res_report
            else (prev_report if isinstance(prev_report, (str, os.PathLike)) else "")
        )

        pct = job.progress / 100.0
        self.progress_bar.set(pct)

        if job.status == JobStatus.QUEUED:
            self.st_label.configure(text="⏳ Queued", text_color=THEME["text_secondary"], cursor="")
            self.st_label.unbind("<Button-1>")
            if hasattr(self, "open_file_button"):
                self.open_file_button.pack_forget()
                self.open_folder_button.pack_forget()
                self.review_button.pack_forget()
            if hasattr(self, "cancel_button"):
                self.cancel_button.pack(side="right")
                self.cancel_button.configure(state="normal")
        elif job.status == JobStatus.RUNNING:
            eta_str = getattr(job, "eta_str", "")
            if not eta_str and job.started_at and job.progress > 0 and job.progress < 100.0:
                elapsed = max(0.0, time.time() - job.started_at)
                rem = elapsed * (100.0 - job.progress) / job.progress
                eta_str = format_eta(rem)

            msg = job.progress_message or ""
            if len(msg) > 20:
                msg = msg[:18] + "..."

            if eta_str:
                status_text = f"↻ {job.progress:.0f}% ({eta_str}) {msg}".strip()
            else:
                status_text = f"↻ {job.progress:.0f}% {msg}".strip()

            self.st_label.configure(text=status_text, text_color=THEME["primary"], cursor="")
            self.st_label.unbind("<Button-1>")
            if hasattr(self, "open_file_button"):
                self.open_file_button.pack_forget()
                self.open_folder_button.pack_forget()
                self.review_button.pack_forget()
            if hasattr(self, "cancel_button"):
                self.cancel_button.pack(side="right")
                if getattr(job, "cancel_event", None) and job.cancel_event.is_set():
                    self.cancel_button.configure(state="disabled")
                else:
                    self.cancel_button.configure(state="normal")
        elif job.status == JobStatus.COMPLETED:
            elapsed = ""
            if job.started_at and job.completed_at:
                secs = max(0, int(job.completed_at - job.started_at))
                m, s = divmod(secs, 60)
                elapsed = f" ({m:02d}:{s:02d})"

            stats = raw_result if isinstance(raw_result, dict) else {}
            reverted = stats.get("reverted", 0)
            skipped = stats.get("skipped", 0)
            translated = stats.get("translated", 0)
            warnings = stats.get("warnings", 0)
            truncated = stats.get("truncated", 0)
            flattened = stats.get("formatting_flattened", 0)
            skipped_parts = len(stats.get("skipped_parts") or [])
            has_attention = bool(reverted or warnings or truncated or flattened or skipped_parts)

            suffix_parts = []
            if reverted > 0:
                suffix_parts.append(f"⚠ {reverted} reverted")
            if warnings > 0:
                suffix_parts.append(f"{warnings} warnings")
            if truncated > 0:
                suffix_parts.append(f"{truncated} cut-off")
            if flattened > 0:
                suffix_parts.append(f"{flattened} style flattened")
            if skipped_parts > 0:
                suffix_parts.append(f"{skipped_parts} skipped parts")
            if skipped > 0:
                suffix_parts.append(f"{skipped} skipped")
            suffix = f" — {', '.join(suffix_parts)}" if suffix_parts else ""

            if "translated" in stats:
                prefix = "⚠ Done with issues" if has_attention else "✅ Done"
                status_text = f"{prefix}{elapsed} — {translated} translated{suffix}"
            else:
                status_text = f"✅ Done{elapsed}"

            self.st_label.configure(
                text=status_text,
                text_color=THEME["warning"] if has_attention else THEME["success"],
                cursor="",
            )
            self.st_label.unbind("<Button-1>")
            self.progress_bar.set(1.0)

            if hasattr(self, "cancel_button"):
                self.cancel_button.configure(state="disabled")
                self.cancel_button.pack_forget()

            if hasattr(self, "open_file_button"):
                self.open_file_button.pack(side="left", padx=2)
                self.open_folder_button.pack(side="left", padx=2)
                has_review_file = (
                    isinstance(self._review_log_path, (str, os.PathLike))
                    and bool(self._review_log_path)
                    and os.path.exists(self._review_log_path)
                    and os.path.getsize(self._review_log_path) > 0
                )
                report_path = getattr(self, "_report_path", "")
                has_report_file = (
                    isinstance(report_path, (str, os.PathLike))
                    and bool(report_path)
                    and os.path.exists(report_path)
                    and os.path.getsize(report_path) > 0
                )
                if has_review_file or has_report_file:
                    self.review_button.pack(side="left", padx=2)
                else:
                    self.review_button.pack_forget()
        elif job.status == JobStatus.FAILED:
            if hasattr(self, "open_file_button"):
                self.open_file_button.pack_forget()
                self.open_folder_button.pack_forget()
                self.review_button.pack_forget()
            if hasattr(self, "cancel_button"):
                self.cancel_button.pack(side="right")
                self.cancel_button.configure(state="disabled")

            if job.error and hasattr(job.error, "title"):
                err_display = job.error.title
            else:
                err_display = job.error_message or "Failed"
            if len(err_display) > 22:
                err_display = err_display[:20] + "..."
            self.st_label.configure(text=f"❌ {err_display}", text_color=THEME["error"])

            if job.error and hasattr(job.error, "format_user_dialog"):
                self.st_label.configure(cursor="hand2")
                err_obj = job.error
                self.st_label.bind(
                    "<Button-1>",
                    lambda e, eo=err_obj: messagebox.showerror(
                        f"Translation Error [{eo.code.value}]",
                        eo.format_user_dialog(),
                    ),
                )
            elif job.error_message:
                self.st_label.configure(cursor="hand2")
                err_msg = job.error_message
                self.st_label.bind(
                    "<Button-1>",
                    lambda e, msg=err_msg: messagebox.showerror(
                        "Translation Error",
                        msg,
                    ),
                )
        elif job.status == JobStatus.CANCELLED:
            self.st_label.configure(text="⛔ Cancelled", text_color=THEME["text_secondary"], cursor="")
            self.st_label.unbind("<Button-1>")
            if hasattr(self, "open_file_button"):
                self.open_file_button.pack_forget()
                self.open_folder_button.pack_forget()
                self.review_button.pack_forget()
            if hasattr(self, "cancel_button"):
                self.cancel_button.pack(side="right")
                self.cancel_button.configure(state="disabled")
