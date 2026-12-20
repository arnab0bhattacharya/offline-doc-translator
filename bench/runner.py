"""
bench/runner.py
===============
Executes documents through the real translation pipeline (`execute_translation`)
using isolated temporary caches while capturing:
  - Wall-clock seconds per document
  - Time to first translated result (including preflight & cold model load)
  - Peak memory RSS (process + OS high-water mark + external Ollama RSS delta)
  - Physical model forward calls vs. cache hits vs. reverted chunks
  - Post-translation OOXML & localization audit error counts
"""

import contextlib
import hashlib
import json
import os
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import psutil

from engine.backend_base import TranslationBackend
from engine.cache import CachePolicy
from engine.core import TranslationMode, mask_numbers
from engine.logging import TranslationLogEvent, TranslationLogger
from engine.run_job import execute_translation

from .auditors.ooxml_audit import audit_document_pair

try:
    import resource
except ImportError:
    resource = None


class FakeBenchmarkBackend(TranslationBackend):
    """
    Deterministic offline stand-in used ONLY when real weights/Ollama are unavailable
    or `--engine fake` is explicitly requested. Never pretends to be a real model.
    """

    name = "fake_simulated"
    is_real_model = False

    def is_available(self) -> bool:
        return True

    def is_ready(self, direction: str) -> bool:
        return direction in ("ja2en", "en2ja")

    def unload(self) -> None:
        return None

    def translate(
        self,
        text: str,
        direction: str,
        placeholder_map: dict[str, str] | None = None,
        context: str | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> tuple[str | None, float]:
        t0 = time.perf_counter()
        # Deterministic pure-ASCII simulated translation preserving masked tokens or numeric digits
        time.sleep(0.002)
        if placeholder_map:
            tokens = " ".join(placeholder_map.keys())
            out = f"[SIMULATED-{direction.upper()}] {tokens} complete."
        else:
            _, nums = mask_numbers(text)
            preserved = " ".join(nums.values())
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
            out = (
                f"[SIMULATED-{direction.upper()} {digest}] {preserved} "
                f"Business content simulation ({len(text)} src chars)."
            ).strip()
        return out, time.perf_counter() - t0


class CountingBackendProxy:
    """
    Transparently wraps a TranslationBackend to record physical model calls
    and timestamp of the first completed backend output.
    """

    def __init__(self, inner: Any, on_first_result: Callable[[], None]):
        self._inner = inner
        self._on_first_result = on_first_result
        self.name = getattr(inner, "name", "unknown")
        self.backend_calls = 0
        self.model_forward_calls = 0
        self._patched_stack = ExitStack()
        self._installed = False

    def _install_forward_counters(self) -> None:
        if self._installed:
            return
        self._installed = True

        # Count vectorized batches for MADLADBackend
        if hasattr(self._inner, "translate_batch"):
            orig_batch = self._inner.translate_batch

            def _wrapped_batch(*args: Any, **kwargs: Any) -> Any:
                self.model_forward_calls += 1
                try:
                    return orig_batch(*args, **kwargs)
                finally:
                    self._on_first_result()

            self._inner.translate_batch = _wrapped_batch

        # Count HTTP /api/generate calls (excluding keep_alive=0 unloads) for LLMBackend
        if self.name == "llm":
            import requests as _req

            orig_post = _req.post

            def _wrapped_post(url: str, *args: Any, **kwargs: Any) -> Any:
                payload = kwargs.get("json") or {}
                is_unload = (
                    str(url).endswith("/api/generate") and payload.get("keep_alive") == 0 and not payload.get("prompt")
                )
                if str(url).endswith("/api/generate") and not is_unload:
                    self.model_forward_calls += 1
                resp = orig_post(url, *args, **kwargs)
                if str(url).endswith("/api/generate") and not is_unload:
                    self._on_first_result()
                return resp

            self._patched_stack.enter_context(patch("engine.backend_llm.requests.post", side_effect=_wrapped_post))

    def close(self) -> None:
        self._patched_stack.close()

    def is_available(self) -> bool:
        return bool(self._inner.is_available())

    def is_ready(self, direction: str) -> bool:
        return bool(self._inner.is_ready(direction))

    def is_model_loaded(self) -> bool:
        if hasattr(self._inner, "is_model_loaded"):
            return bool(self._inner.is_model_loaded())
        return False

    def unload(self) -> Any:
        if hasattr(self._inner, "unload"):
            return self._inner.unload()
        return None

    def translate_single(self, *args: Any, **kwargs: Any) -> Any:
        self._install_forward_counters()
        self.backend_calls += 1
        has_sub_counter = hasattr(self._inner, "translate_batch") or self.name == "llm"
        if not has_sub_counter:
            self.model_forward_calls += 1
        res = self._inner.translate_single(*args, **kwargs)
        self._on_first_result()
        return res

    def translate(
        self,
        text: str,
        direction: str,
        placeholder_map: dict[str, str] | None = None,
        context: str | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> tuple[str | None, float]:
        self._install_forward_counters()
        self.backend_calls += 1
        has_sub_counter = hasattr(self._inner, "translate_batch") or self.name == "llm"
        if not has_sub_counter:
            self.model_forward_calls += 1
        res = self._inner.translate(
            text=text,
            direction=direction,
            placeholder_map=placeholder_map,
            context=context,
            log_cb=log_cb,
        )
        self._on_first_result()
        return res


def _get_ollama_processes_rss_bytes() -> int:
    """Sums current RSS bytes across local Ollama daemon and runner processes."""
    total = 0
    self_pid = os.getpid()
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid == self_pid:
                continue
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if (
                "ollama" in name
                or "llama-server" in name
                or "ollama_llama_server" in cmd
                or "ollama runner" in cmd
                or "/ollama/" in cmd
                or "\\ollama\\" in cmd
            ):
                total += int(proc.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return total


def _get_os_peak_rss_mb() -> float | None:
    """Returns process high-water mark RSS in MiB when exposed by host OS."""
    proc = psutil.Process()
    mem = proc.memory_info()
    if hasattr(mem, "peak_wset"):
        return round(float(mem.peak_wset) / (1024 * 1024), 2)
    if resource is not None:
        maxrss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes, Linux reports KiB
        divisor = (1024 * 1024) if os.uname().sysname == "Darwin" else 1024.0
        return round(maxrss_kb / divisor, 2)
    return None


class _MemorySampler:
    """Background RSS sampler measuring Python process + external Ollama memory."""

    def __init__(self, track_ollama: bool = False, interval_sec: float = 0.025):
        self._track_ollama = track_ollama
        self._interval = interval_sec
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_self_mb = self._current_self_mb()
        self.peak_self_mb = self.baseline_self_mb
        self.baseline_ollama_mb = round(_get_ollama_processes_rss_bytes() / (1024 * 1024), 2) if track_ollama else 0.0
        self.peak_ollama_mb = self.baseline_ollama_mb
        self.peak_combined_mb = self.baseline_self_mb + self.baseline_ollama_mb

    def _current_self_mb(self) -> float:
        return round(float(self._proc.memory_info().rss) / (1024 * 1024), 2)

    def start(self) -> None:
        def _loop() -> None:
            tick = 0
            while not self._stop.is_set():
                self_mb = self._current_self_mb()
                if self_mb > self.peak_self_mb:
                    self.peak_self_mb = self_mb
                if self._track_ollama and (tick % 4 == 0):
                    ol_mb = round(_get_ollama_processes_rss_bytes() / (1024 * 1024), 2)
                    if ol_mb > self.peak_ollama_mb:
                        self.peak_ollama_mb = ol_mb
                    if self_mb + ol_mb > self.peak_combined_mb:
                        self.peak_combined_mb = round(self_mb + ol_mb, 2)
                elif self_mb > self.peak_combined_mb:
                    self.peak_combined_mb = self_mb
                tick += 1
                self._stop.wait(self._interval)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        end_self_mb = self._current_self_mb()
        return {
            "baseline_self_rss_mb": self.baseline_self_mb,
            "peak_self_rss_mb": max(self.peak_self_mb, end_self_mb),
            "post_run_self_rss_mb": end_self_mb,
            "os_process_hwm_rss_mb": _get_os_peak_rss_mb(),
            "baseline_ollama_rss_mb": self.baseline_ollama_mb if self._track_ollama else None,
            "peak_ollama_rss_mb": self.peak_ollama_mb if self._track_ollama else None,
            "peak_combined_rss_mb": self.peak_combined_mb
            if self._track_ollama
            else max(self.peak_self_mb, end_self_mb),
        }


def run_single_document(
    input_path: str,
    doc_spec: dict[str, Any],
    direction: str,
    engine_spec: dict[str, Any],
    output_dir: str,
    suppress_text_details: bool = False,
) -> dict[str, Any]:
    """Runs one document through execute_translation() and audits output + performance."""
    mode = engine_spec["mode"]
    model_name = engine_spec["model_name"]
    is_fake = not engine_spec["is_real_model"]
    track_ollama = engine_spec["kind"] == "real_ollama"

    out_name = f"translated_{os.path.basename(input_path)}"
    out_path = os.path.join(output_dir, out_name)
    review_log_path = f"{out_path}.needs_review.log"

    first_result_at: list[float] = []
    cache_hits = 0
    captured_engine: list[Any] = []
    proxy_holder: list[CountingBackendProxy] = []

    t0 = time.perf_counter()

    def _mark_first() -> None:
        if not first_result_at:
            first_result_at.append(time.perf_counter() - t0)

    logger = TranslationLogger(name="bench_logger", min_level="info")

    def _on_log(ev: TranslationLogEvent) -> None:
        nonlocal cache_hits
        if ev.category == "cache":
            cache_hits += 1
            _mark_first()
        elif ev.category == "translation":
            _mark_first()

    logger.subscribe(_on_log)

    def _on_engine(eng: Any) -> None:
        captured_engine.append(eng)
        if is_fake:
            raw_backend: Any = FakeBenchmarkBackend()
        else:
            raw_backend = eng.get_backend(mode)
        proxy = CountingBackendProxy(raw_backend, on_first_result=_mark_first)
        proxy_holder.append(proxy)
        eng.set_backend(proxy, mode=mode)

    sampler = _MemorySampler(track_ollama=track_ollama)
    sampler.start()
    try:
        with ExitStack() as stack:
            if is_fake:
                stack.enter_context(patch("engine.run_job.run_mt_preflight"))
                stack.enter_context(patch("engine.run_job.run_preflight"))

            stats = execute_translation(
                input_path=input_path,
                output_path=out_path,
                direction=direction,
                mode=mode,
                model_name=model_name,
                glossary={},
                include_source_text=False,
                logger=logger,
                cache_policy=CachePolicy.ENCRYPTED_PERSISTENT,
                on_engine_created=_on_engine,
            )
    finally:
        for proxy in proxy_holder:
            proxy.close()
        for eng in captured_engine:
            with contextlib.suppress(Exception):
                eng.unload_backends()
        elapsed_sec = time.perf_counter() - t0
        mem_stats = sampler.stop()

    audit = audit_document_pair(
        input_path=input_path,
        output_path=out_path,
        doc_spec=doc_spec,
        review_log_path=review_log_path if os.path.isfile(review_log_path) else None,
        suppress_text_details=suppress_text_details,
    )

    model_calls = proxy_holder[0].model_forward_calls if proxy_holder else 0
    backend_calls = proxy_holder[0].backend_calls if proxy_holder else 0
    ttfr = round(first_result_at[0], 4) if first_result_at else round(elapsed_sec, 4)

    return {
        "filename": os.path.basename(input_path),
        "format": doc_spec.get("format"),
        "seconds": round(elapsed_sec, 4),
        "time_to_first_result_sec": ttfr,
        "memory": mem_stats,
        "model_calls": model_calls,
        "backend_dispatch_calls": backend_calls,
        "cache_hits": cache_hits,
        "engine_stats": stats,
        "audit": audit,
    }


def run_benchmark_suite(
    suite_name: str,
    suite_dir: str,
    engine_spec: dict[str, Any],
    suppress_text_details: bool = False,
    warm_cache_dir: str | None = None,
    formats_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Runs matching documents in a suite directory inside an isolated temporary cache."""
    exp_path = os.path.join(suite_dir, "expectations.json")
    with open(exp_path, encoding="utf-8") as f:
        expectations: dict[str, Any] = json.load(f)

    direction = str(expectations.get("direction", "ja2en"))
    docs = list(expectations.get("documents", []))
    if formats_filter:
        docs = [d for d in docs if str(d.get("format", "")).lower() in formats_filter]

    prev_cache_env = os.environ.get("TRANSLATION_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix=f"bench_{suite_name}_") as tmp_root:
        cache_dir = warm_cache_dir or os.path.join(tmp_root, "cache")
        out_dir = os.path.join(tmp_root, "outputs")
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        os.environ["TRANSLATION_CACHE_DIR"] = cache_dir

        try:
            doc_results: list[dict[str, Any]] = []
            for doc_spec in docs:
                in_path = os.path.join(suite_dir, doc_spec["filename"])
                res = run_single_document(
                    input_path=in_path,
                    doc_spec=doc_spec,
                    direction=direction,
                    engine_spec=engine_spec,
                    output_dir=out_dir,
                    suppress_text_details=suppress_text_details,
                )
                doc_results.append(res)
        finally:
            if prev_cache_env is None:
                os.environ.pop("TRANSLATION_CACHE_DIR", None)
            else:
                os.environ["TRANSLATION_CACHE_DIR"] = prev_cache_env

    sec_list = [d["seconds"] for d in doc_results]
    ttfr_list = [d["time_to_first_result_sec"] for d in doc_results]
    peak_self_list = [d["memory"]["peak_self_rss_mb"] for d in doc_results]
    peak_comb_list = [d["memory"]["peak_combined_rss_mb"] for d in doc_results]

    totals = {
        "documents": len(doc_results),
        "total_seconds": round(sum(sec_list), 4),
        "mean_seconds_per_doc": round(statistics.mean(sec_list), 4) if sec_list else 0.0,
        "median_seconds_per_doc": round(statistics.median(sec_list), 4) if sec_list else 0.0,
        "first_doc_ttfr_sec": ttfr_list[0] if ttfr_list else 0.0,
        "mean_ttfr_sec": round(statistics.mean(ttfr_list), 4) if ttfr_list else 0.0,
        "peak_self_rss_mb": round(max(peak_self_list), 2) if peak_self_list else 0.0,
        "peak_combined_rss_mb": round(max(peak_comb_list), 2) if peak_comb_list else 0.0,
        "model_calls": sum(d["model_calls"] for d in doc_results),
        "backend_dispatch_calls": sum(d["backend_dispatch_calls"] for d in doc_results),
        "cache_hits": sum(d["cache_hits"] for d in doc_results),
        "error_counts": {
            "wrong_number_values": sum(d["audit"]["wrong_number_values"] for d in doc_results),
            "untranslated_text": sum(d["audit"]["untranslated_text"] for d in doc_results),
            "cut_off_output": sum(d["audit"]["cut_off_output"] for d in doc_results),
            "lost_formatting": sum(d["audit"]["lost_formatting"] for d in doc_results),
        },
        "untranslated_breakdown": {
            "skipped_part": sum(d["audit"]["untranslated_breakdown"]["skipped_part"] for d in doc_results),
            "reverted_logged": sum(d["audit"]["untranslated_breakdown"]["reverted_logged"] for d in doc_results),
            "silent": sum(d["audit"]["untranslated_breakdown"]["silent"] for d in doc_results),
        },
        "l10n_qa_diagnostics": {
            "negation_prohibition_mismatches": sum(
                d["audit"]["l10n_qa_diagnostics"]["negation_prohibition_mismatches"] for d in doc_results
            ),
            "placeholder_or_wrapper_leaks": sum(
                d["audit"]["l10n_qa_diagnostics"]["placeholder_or_wrapper_leaks"] for d in doc_results
            ),
            "inconsistent_repeated_cells": sum(
                d["audit"]["l10n_qa_diagnostics"]["inconsistent_repeated_cells"] for d in doc_results
            ),
            "review_log_privacy_ok": all(
                d["audit"]["l10n_qa_diagnostics"]["review_log_privacy_ok"] for d in doc_results
            ),
        },
    }

    return {
        "suite": suite_name,
        "sealed": suppress_text_details,
        "totals": totals,
        "per_document": doc_results,
    }


def resolve_engines(
    requested_engine: str, sys_report: dict[str, Any], require_real: bool = False
) -> list[dict[str, Any]]:
    """
    Resolves concrete engine configurations from CLI selection and host availability.
    Raises RuntimeError if require_real=True and no real engine is ready.
    """
    madlad_info = sys_report["models"]["madlad"]
    ollama_sel = sys_report["models"]["ollama"]["selected"]

    madlad_spec = {
        "kind": "real_madlad",
        "label": "REAL MADLAD-400 3B (CTranslate2)",
        "is_real_model": True,
        "mode": TranslationMode.MACHINE_TRANSLATION,
        "model_name": "madlad400-3b-ct2-int8",
    }
    ollama_spec = {
        "kind": "real_ollama",
        "label": f"REAL Ollama ({ollama_sel.get('model_name')})",
        "is_real_model": True,
        "mode": TranslationMode.AI_TRANSLATION,
        "model_name": ollama_sel.get("model_name") or "gemma4:e2b-it-qat",
    }
    fake_spec = {
        "kind": "fake_simulated",
        "label": "FAKE SIMULATED MODEL (NO REAL WEIGHTS - NOT REAL QUALITY OR SPEED)",
        "is_real_model": False,
        "mode": TranslationMode.MACHINE_TRANSLATION,
        "model_name": "fake_simulated",
    }

    chosen: list[dict[str, Any]] = []
    if requested_engine == "madlad":
        if madlad_info["ready"]:
            chosen.append(madlad_spec)
        elif not require_real:
            chosen.append({**fake_spec, "fallback_reason": "MADLAD weights or runtime not installed"})
    elif requested_engine == "ollama":
        if ollama_sel["ready"]:
            chosen.append(ollama_spec)
        elif not require_real:
            chosen.append({**fake_spec, "fallback_reason": ollama_sel.get("reason", "Ollama not ready")})
    elif requested_engine == "both":
        if madlad_info["ready"]:
            chosen.append(madlad_spec)
        if ollama_sel["ready"]:
            chosen.append(ollama_spec)
        if not chosen and not require_real:
            chosen.append({**fake_spec, "fallback_reason": "Neither MADLAD nor Ollama is installed/running"})
    elif requested_engine == "fake":
        if require_real:
            raise RuntimeError("--engine fake cannot be combined with --require-real.")
        chosen.append({**fake_spec, "fallback_reason": "Explicitly requested via --engine fake"})
    else:  # "auto"
        if madlad_info["ready"]:
            chosen.append(madlad_spec)
        if ollama_sel["ready"]:
            chosen.append(ollama_spec)
        if not chosen and not require_real:
            chosen.append({**fake_spec, "fallback_reason": "No local real model detected in auto mode"})

    if require_real and not any(spec["is_real_model"] for spec in chosen):
        raise RuntimeError(
            "No real local translation model is ready "
            f"(MADLAD ready={madlad_info['ready']}, Ollama ready={ollama_sel['ready']}: {ollama_sel.get('reason')})."
        )

    return chosen
