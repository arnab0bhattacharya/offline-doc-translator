#!/usr/bin/env python3
"""
bench/run.py
============
Single cross-platform command to benchmark Offline Document Translator on
Linux and Windows, recording host hardware, install footprint, speed,
time-to-first-result, peak RAM, model calls, and localization error counts.

Usage:
    python bench/run.py
    python bench/run.py --engine auto --repeats 2
    python bench/run.py --engine fake
    python bench/run.py --compare bench/results/run1.json bench/results/run2.json
"""

import argparse
import datetime
import json
import os
import statistics
import sys
from typing import Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bench.corpus.generate import (
    PUBLIC_DIR,
    generate_public_corpus,
    resolve_heldout_dir,
    verify_heldout_seal,
)
from bench.runner import resolve_engines, run_benchmark_suite
from bench.system_probe import collect_system_report

RESULTS_DIR = os.path.join(PROJECT_ROOT, "bench", "results")


def _configure_utf8_stdio() -> None:
    """Ensures UTF-8 safe console output across Windows cp1252 and Linux terminals."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _ensure_corpora_ready(suite_choice: str, rebuild_public: bool) -> list[tuple[str, str, bool]]:
    """
    Ensures selected benchmark corpora exist and verifies the sealed held-out folder.
    Returns list of (suite_name, suite_dir, suppress_text_details).
    """
    suites: list[tuple[str, str, bool]] = []
    if suite_choice in ("public", "all"):
        pub_exp = os.path.join(PUBLIC_DIR, "expectations.json")
        if rebuild_public or not os.path.isfile(pub_exp):
            generate_public_corpus(PUBLIC_DIR)
        suites.append(("public", PUBLIC_DIR, False))

    if suite_choice in ("heldout", "all"):
        heldout_dir = resolve_heldout_dir()
        heldout_exp = os.path.join(heldout_dir, "expectations.json")
        if not os.path.isfile(heldout_exp):
            raise FileNotFoundError(
                f"Sealed held-out suite not found at '{heldout_dir}'. "
                "Restore bench/corpus/heldout_do_not_edit or set OFFLINE_TRANSLATOR_HELDOUT_DIR."
            )
        seal_ok, seal_issues = verify_heldout_seal(heldout_dir)
        if not seal_ok:
            print(f"[!] WARNING: Sealed held-out integrity check failed: {'; '.join(seal_issues)}")
        suites.append(("heldout_do_not_edit", heldout_dir, True))

    return suites


def _aggregate_run(suite_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Combines public and heldout suite totals into one overall run summary."""
    all_docs = [doc for s in suite_results for doc in s["per_document"]]
    sec_list = [d["seconds"] for d in all_docs]
    ttfr_list = [d["time_to_first_result_sec"] for d in all_docs]
    peak_self = [d["memory"]["peak_self_rss_mb"] for d in all_docs]
    peak_comb = [d["memory"]["peak_combined_rss_mb"] for d in all_docs]

    return {
        "documents": len(all_docs),
        "total_seconds": round(sum(sec_list), 4),
        "mean_seconds_per_doc": round(statistics.mean(sec_list), 4) if sec_list else 0.0,
        "first_doc_ttfr_sec": ttfr_list[0] if ttfr_list else 0.0,
        "mean_ttfr_sec": round(statistics.mean(ttfr_list), 4) if ttfr_list else 0.0,
        "peak_self_rss_mb": round(max(peak_self), 2) if peak_self else 0.0,
        "peak_combined_rss_mb": round(max(peak_comb), 2) if peak_comb else 0.0,
        "model_calls": sum(d["model_calls"] for d in all_docs),
        "backend_dispatch_calls": sum(d["backend_dispatch_calls"] for d in all_docs),
        "cache_hits": sum(d["cache_hits"] for d in all_docs),
        "error_counts": {
            "wrong_number_values": sum(s["totals"]["error_counts"]["wrong_number_values"] for s in suite_results),
            "untranslated_text": sum(s["totals"]["error_counts"]["untranslated_text"] for s in suite_results),
            "cut_off_output": sum(s["totals"]["error_counts"]["cut_off_output"] for s in suite_results),
            "lost_formatting": sum(s["totals"]["error_counts"]["lost_formatting"] for s in suite_results),
        },
        "untranslated_breakdown": {
            "skipped_part": sum(s["totals"]["untranslated_breakdown"]["skipped_part"] for s in suite_results),
            "reverted_logged": sum(s["totals"]["untranslated_breakdown"]["reverted_logged"] for s in suite_results),
            "silent": sum(s["totals"]["untranslated_breakdown"]["silent"] for s in suite_results),
        },
        "l10n_qa_diagnostics": {
            "negation_prohibition_mismatches": sum(
                s["totals"]["l10n_qa_diagnostics"]["negation_prohibition_mismatches"] for s in suite_results
            ),
            "placeholder_or_wrapper_leaks": sum(
                s["totals"]["l10n_qa_diagnostics"]["placeholder_or_wrapper_leaks"] for s in suite_results
            ),
            "inconsistent_repeated_cells": sum(
                s["totals"]["l10n_qa_diagnostics"]["inconsistent_repeated_cells"] for s in suite_results
            ),
            "review_log_privacy_ok": all(
                s["totals"]["l10n_qa_diagnostics"]["review_log_privacy_ok"] for s in suite_results
            ),
        },
    }


def _compute_run_pair_delta(agg_a: dict[str, Any], agg_b: dict[str, Any]) -> dict[str, Any]:
    """Computes timing, memory, model call, and error-count deltas between two run summaries."""
    sec_a = agg_a["mean_seconds_per_doc"]
    sec_b = agg_b["mean_seconds_per_doc"]
    sec_diff_pct = round(abs(sec_a - sec_b) / max(sec_a, sec_b, 1e-6) * 100.0, 2)

    mem_a = agg_a["peak_combined_rss_mb"]
    mem_b = agg_b["peak_combined_rss_mb"]
    mem_diff_pct = round(abs(mem_a - mem_b) / max(mem_a, mem_b, 1e-6) * 100.0, 2)

    return {
        "mean_sec_per_doc": [sec_a, sec_b],
        "sec_per_doc_diff_pct": sec_diff_pct,
        "peak_rss_mb": [mem_a, mem_b],
        "peak_rss_diff_pct": mem_diff_pct,
        "model_calls": [agg_a["model_calls"], agg_b["model_calls"]],
        "model_calls_delta": abs(agg_a["model_calls"] - agg_b["model_calls"]),
        "error_counts_a": agg_a["error_counts"],
        "error_counts_b": agg_b["error_counts"],
        "error_count_deltas": {
            k: abs(agg_a["error_counts"][k] - agg_b["error_counts"][k]) for k in agg_a["error_counts"]
        },
    }


def compare_reports(report_a: dict[str, Any], report_b: dict[str, Any]) -> dict[str, Any]:
    """Computes deltas between two benchmark JSON runs to verify repeatability."""
    comparisons: list[dict[str, Any]] = []
    runs_a = {r["engine"]["kind"]: r for r in report_a.get("engine_runs", [])}
    runs_b = {r["engine"]["kind"]: r for r in report_b.get("engine_runs", [])}

    for kind in sorted(set(runs_a) & set(runs_b)):
        delta = _compute_run_pair_delta(
            runs_a[kind]["repeats"][0]["overall"],
            runs_b[kind]["repeats"][0]["overall"],
        )
        comparisons.append(
            {
                "engine_kind": kind,
                "is_real_model": runs_a[kind]["engine"]["is_real_model"],
                **delta,
            }
        )
    return {"compared_engines": comparisons}


def _print_report(report: dict[str, Any]) -> None:
    """Prints a readable summary of hardware, install footprint, speed, RAM, and errors."""
    sys_info = report["system"]
    os_info = sys_info["os"]
    hw = sys_info["hardware"]
    inst = sys_info["install_size"]

    print("=" * 78)
    print("  OFFLINE DOCUMENT TRANSLATOR - BENCHMARK & QA REPORT")
    print("=" * 78)
    print(f"  Timestamp     : {report['timestamp_utc']}")
    print(
        f"  System / OS   : {os_info['system']} {os_info['release']} ({os_info['machine']}) | Python {os_info['python_version']}"
    )
    print(f"  CPU           : {hw['cpu_name']} ({hw['physical_cores']} cores / {hw['logical_threads']} threads)")
    print(
        f"  RAM / Disk    : {hw['ram_total_gb']} GB total ({hw['ram_available_gb']} GB free) | Disk free: {hw['disk_free_gb']} GB"
    )
    cuda_desc = f"CUDA ({hw['cuda_device_name']}, {hw['cuda_vram_gb']} GB VRAM)" if hw["cuda_available"] else "CPU-only"
    print(f"  GPU / Compute : {', '.join(hw['gpus'])} | {cuda_desc}")
    print(
        f"  Install Size  : App source={inst['repo_source_mb']} MB"
        f" | Built bundle={inst['dist_bundle_mb'] if inst['dist_bundle_mb'] is not None else 'not built'}"
        f" | MADLAD={inst['madlad_disk_mb']} MB"
        f" | Ollama models={inst['ollama_models_mb'] if inst['ollama_models_mb'] is not None else 'n/a'} MB"
        f" | Measured total={inst['total_measured_mb']} MB"
    )
    print("-" * 78)

    for er in report["engine_runs"]:
        eng = er["engine"]
        if not eng["is_real_model"]:
            print("  [!] WARNING: FAKE SIMULATED MODEL RESULT - NOT A REAL TRANSLATION MODEL")
            print(f"  [!] Reason : {eng.get('fallback_reason', 'simulated')}")
        else:
            print(f"  [OK] Engine: {eng['label']}")

        for rep in er["repeats"]:
            ov = rep["overall"]
            errs = ov["error_counts"]
            ub = ov["untranslated_breakdown"]
            qa = ov["l10n_qa_diagnostics"]
            tag = "FAKE" if not eng["is_real_model"] else "REAL"
            print(f"  Run #{rep['repeat_index']} [{tag}] ({ov['documents']} docs):")
            print(
                f"    Speed / Latency : {ov['mean_seconds_per_doc']:.3f} sec/doc "
                f"(total {ov['total_seconds']:.2f}s) | Time to 1st result: {ov['first_doc_ttfr_sec']:.3f}s"
            )
            print(
                f"    Peak Memory     : {ov['peak_self_rss_mb']:.1f} MB (process) "
                f"| {ov['peak_combined_rss_mb']:.1f} MB (combined incl. Ollama)"
            )
            print(
                f"    Model Activity  : {ov['model_calls']} model forward calls "
                f"({ov['backend_dispatch_calls']} dispatches, {ov['cache_hits']} cache hits)"
            )
            print(
                f"    Error Counts    : wrong_number_values={errs['wrong_number_values']} "
                f"| untranslated_text={errs['untranslated_text']} "
                f"(skipped_part={ub['skipped_part']}, logged={ub['reverted_logged']}, silent={ub['silent']}) "
                f"| cut_off_output={errs['cut_off_output']} "
                f"| lost_formatting={errs['lost_formatting']}"
            )
            print(
                f"    L10n QA Extras  : negation_mismatches={qa['negation_prohibition_mismatches']} "
                f"| placeholder/wrapper_leaks={qa['placeholder_or_wrapper_leaks']} "
                f"| repeated_cell_drift={qa['inconsistent_repeated_cells']} "
                f"| review_log_privacy_ok={qa['review_log_privacy_ok']}"
            )
            for s in rep["suites"]:
                st = s["totals"]
                se = st["error_counts"]
                print(
                    f"      - Suite [{s['suite']}]: {st['mean_seconds_per_doc']:.3f}s/doc, "
                    f"calls={st['model_calls']}, cache={st['cache_hits']}, "
                    f"nums={se['wrong_number_values']}, untrans={se['untranslated_text']}, "
                    f"cut={se['cut_off_output']}, fmt={se['lost_formatting']}"
                )
        if er.get("repeatability"):
            rp = er["repeatability"]
            print(
                f"  Repeatability   : sec/doc diff={rp['sec_per_doc_diff_pct']}% | "
                f"peak RAM diff={rp['peak_rss_diff_pct']}% | "
                f"calls delta={rp['model_calls_delta']} | "
                f"error deltas={rp['error_count_deltas']}"
            )
        print("-" * 78)


def run_benchmark(
    requested_engine: str = "auto",
    ollama_model: str = "auto",
    suite: str = "all",
    formats: set[str] | None = None,
    repeats: int = 1,
    require_real: bool = False,
    rebuild_corpus: bool = False,
    json_out: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Programmatic entry point returning the full benchmark report dict."""
    suites = _ensure_corpora_ready(suite_choice=suite, rebuild_public=rebuild_corpus)
    sys_report = collect_system_report(PROJECT_ROOT, requested_ollama_model=ollama_model)
    engines = resolve_engines(requested_engine, sys_report, require_real=require_real)

    engine_runs: list[dict[str, Any]] = []
    for eng_spec in engines:
        serializable_eng = {
            "kind": eng_spec["kind"],
            "label": eng_spec["label"],
            "is_real_model": eng_spec["is_real_model"],
            "mode": eng_spec["mode"].value,
            "model_name": eng_spec["model_name"],
            "fallback_reason": eng_spec.get("fallback_reason"),
        }
        repeats_out: list[dict[str, Any]] = []
        for rep_idx in range(1, max(1, repeats) + 1):
            suite_results = [
                run_benchmark_suite(
                    suite_name=s_name,
                    suite_dir=s_dir,
                    engine_spec=eng_spec,
                    suppress_text_details=suppress,
                    formats_filter=formats,
                )
                for s_name, s_dir, suppress in suites
            ]
            repeats_out.append(
                {
                    "repeat_index": rep_idx,
                    "overall": _aggregate_run(suite_results),
                    "suites": suite_results,
                }
            )
        entry: dict[str, Any] = {"engine": serializable_eng, "repeats": repeats_out}
        if len(repeats_out) >= 2:
            entry["repeatability"] = _compute_run_pair_delta(repeats_out[0]["overall"], repeats_out[1]["overall"])
        engine_runs.append(entry)

    ts = datetime.datetime.now(datetime.UTC)
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": ts.isoformat(),
        "system": sys_report,
        "engine_runs": engine_runs,
    }

    if json_out is not None:
        out_path = os.path.abspath(json_out)
    else:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        stamp = ts.strftime("%Y%m%dT%H%M%SZ")
        tag = "real" if any(er["engine"]["is_real_model"] for er in engine_runs) else "fake"
        out_path = os.path.join(RESULTS_DIR, f"bench_{stamp}_{sys.platform}_{tag}.json")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    report["report_path"] = out_path

    if not quiet:
        _print_report(report)
        print(f"  Saved JSON report: {out_path}")

    return report


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Run cross-platform speed, memory, and localization QA benchmarks for Offline Document Translator."
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "madlad", "ollama", "both", "fake"),
        default="auto",
        help="Engine mode to benchmark (default: auto).",
    )
    parser.add_argument(
        "--model",
        default="auto",
        help="Ollama model name (default: auto -> pinned gemma4:e2b-it-qat).",
    )
    parser.add_argument(
        "--formats",
        default="all",
        help="Comma-separated formats to include (e.g. docx,pptx or all; default: all).",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "public", "heldout"),
        default="all",
        help="Benchmark corpus split to run (default: all).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of isolated cold-cache runs per engine (default: 1).",
    )
    parser.add_argument(
        "--require-real",
        action="store_true",
        help="Exit non-zero instead of falling back to the fake simulated model when no real model is ready.",
    )
    parser.add_argument(
        "--rebuild-corpus",
        action="store_true",
        help="Regenerate public benchmark documents before running (never edits heldout_do_not_edit).",
    )
    parser.add_argument("--json-out", help="Optional custom output path for the JSON report.")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("RUN_A_JSON", "RUN_B_JSON"),
        help="Compare two previously saved JSON benchmark reports for repeatability.",
    )
    args = parser.parse_args()

    if args.compare:
        with open(args.compare[0], encoding="utf-8") as fa:
            rep_a = json.load(fa)
        with open(args.compare[1], encoding="utf-8") as fb:
            rep_b = json.load(fb)
        diff = compare_reports(rep_a, rep_b)
        print(json.dumps(diff, indent=2))
        return 0

    fmt_filter: set[str] | None = None
    if args.formats and args.formats.strip().lower() != "all":
        fmt_filter = {part.strip().lower().lstrip(".") for part in args.formats.split(",") if part.strip()}

    try:
        run_benchmark(
            requested_engine=args.engine,
            ollama_model=args.model,
            suite=args.suite,
            formats=fmt_filter,
            repeats=args.repeats,
            require_real=args.require_real,
            rebuild_corpus=args.rebuild_corpus,
            json_out=args.json_out,
        )
    except RuntimeError as err:
        print(f"[!] Benchmark aborted: {err}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
