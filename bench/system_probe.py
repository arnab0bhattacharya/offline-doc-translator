"""
bench/system_probe.py
=====================
Collects host OS, hardware specifications, model readiness, and multi-layer
disk install footprint telemetry on both Linux and Windows without mutating
user home directories or downloading anything over the network.
"""

import glob
import importlib.util
import os
import platform
import sys
from typing import Any

import requests

from engine.madlad_manager import (
    APP_FOLDER_NAME,
    MADLAD_3B_DIR_NAME,
    MODELS_SUBDIR,
    TOTAL_MODEL_BYTES_APPROX,
    check_madlad_installed,
)
from engine.ollama_manager import find_ollama_binary
from engine.system_specs import get_hardware_specs

PINNED_OLLAMA_MODEL = "gemma4:e2b-it-qat"


def _dir_size_bytes(path: str, ignore_names: set[str] | None = None) -> tuple[int, int]:
    """Returns (total_bytes, file_count) under path without following symlinks."""
    if not path or not os.path.isdir(path):
        return 0, 0

    total = 0
    count = 0
    ignored = ignore_names or set()
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if d not in ignored]
        for fname in files:
            if fname in ignored:
                continue
            fpath = os.path.join(root, fname)
            if os.path.islink(fpath):
                continue
            try:
                total += os.path.getsize(fpath)
                count += 1
            except OSError:
                pass
    return total, count


def resolve_madlad_dir_readonly() -> str:
    """Computes the MADLAD-400 3B directory path without creating folders on disk."""
    env_dir = os.environ.get("MADLAD_MODELS_DIR") or os.environ.get("NLLB_MODELS_DIR")
    if env_dir:
        models_root = os.path.abspath(env_dir)
    elif sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        models_root = os.path.join(os.environ["LOCALAPPDATA"], APP_FOLDER_NAME, MODELS_SUBDIR)
    else:
        models_root = os.path.join(os.path.expanduser("~"), ".offline-translator", MODELS_SUBDIR)
    return os.path.join(models_root, MADLAD_3B_DIR_NAME)


def probe_madlad_status() -> dict[str, Any]:
    """Checks MADLAD runtime libraries and local model weights without loading weights."""
    ct2_installed = importlib.util.find_spec("ctranslate2") is not None
    sp_installed = importlib.util.find_spec("sentencepiece") is not None
    model_dir = resolve_madlad_dir_readonly()
    weights_valid = check_madlad_installed(model_dir, exact_sizes=True) if os.path.isdir(model_dir) else False
    disk_bytes, _ = _dir_size_bytes(model_dir) if os.path.isdir(model_dir) else (0, 0)

    hardware_device = "unavailable"
    hardware_compute = "unavailable"
    hardware_desc = "CTranslate2 not installed"
    if ct2_installed:
        try:
            from engine.backend_madlad import detect_hardware

            hardware_device, hardware_compute, hardware_desc = detect_hardware()
        except Exception as err:
            hardware_desc = f"Hardware probe error: {err}"

    return {
        "ctranslate2_installed": ct2_installed,
        "sentencepiece_installed": sp_installed,
        "model_dir": model_dir,
        "weights_installed_valid": weights_valid,
        "ready": bool(ct2_installed and sp_installed and weights_valid),
        "disk_bytes": disk_bytes,
        "expected_manifest_bytes": TOTAL_MODEL_BYTES_APPROX,
        "compute_device": hardware_device,
        "compute_type": hardware_compute,
        "hardware_description": hardware_desc,
    }


def probe_ollama_status(ollama_url: str = "http://localhost:11434") -> dict[str, Any]:
    """Inspects local Ollama binary availability, service status, and pulled models."""
    binary = find_ollama_binary()
    url = ollama_url.rstrip("/")
    running = False
    models: list[dict[str, Any]] = []
    error: str | None = None

    try:
        resp = requests.get(f"{url}/api/tags", timeout=2.5)
        if resp.status_code == 200:
            running = True
            for entry in resp.json().get("models", []):
                name = entry.get("name") or entry.get("model") or ""
                if name:
                    models.append(
                        {
                            "name": name,
                            "size_bytes": int(entry.get("size") or 0),
                            "details": entry.get("details") or {},
                        }
                    )
        else:
            error = f"HTTP {resp.status_code} from {url}/api/tags"
    except Exception as err:
        error = str(err)

    return {
        "binary_path": binary,
        "url": url,
        "running": running,
        "models": models,
        "total_models_bytes": sum(m["size_bytes"] for m in models) if running else None,
        "error": None if running else error,
    }


def select_ollama_model(
    ollama_info: dict[str, Any],
    requested_model: str = "auto",
) -> dict[str, Any]:
    """Resolves the target Ollama model cleanly (exact/prefix match or auto fallback)."""
    models: list[dict[str, Any]] = ollama_info.get("models", [])
    if not ollama_info.get("running") or not models:
        return {
            "ready": False,
            "model_name": None,
            "size_bytes": None,
            "is_pinned_default": False,
            "reason": ollama_info.get("error") or "No Ollama models available.",
        }

    def _find_match(target: str) -> dict[str, Any] | None:
        for m in models:
            m_name = m["name"]
            if m_name == target or m_name.startswith(f"{target}:") or target.startswith(f"{m_name}:"):
                return m
        return None

    if requested_model and requested_model != "auto":
        matched = _find_match(requested_model)
        if matched is None:
            names = [m["name"] for m in models]
            return {
                "ready": False,
                "model_name": requested_model,
                "size_bytes": None,
                "is_pinned_default": False,
                "reason": f"Model '{requested_model}' not found in local Ollama inventory: {names}",
            }
        return {
            "ready": True,
            "model_name": matched["name"],
            "size_bytes": matched["size_bytes"],
            "is_pinned_default": PINNED_OLLAMA_MODEL in matched["name"],
            "details": matched.get("details", {}),
            "reason": "matched_requested",
        }

    pinned = _find_match(PINNED_OLLAMA_MODEL)
    if pinned is not None:
        return {
            "ready": True,
            "model_name": pinned["name"],
            "size_bytes": pinned["size_bytes"],
            "is_pinned_default": True,
            "details": pinned.get("details", {}),
            "reason": "pinned_default",
        }

    names = [m["name"] for m in models]
    return {
        "ready": False,
        "model_name": PINNED_OLLAMA_MODEL,
        "size_bytes": None,
        "is_pinned_default": False,
        "installed_other_models": names,
        "reason": (
            f"Pinned Ollama model '{PINNED_OLLAMA_MODEL}' not pulled "
            f"(found {names}; pass --model <name> to benchmark another pulled model)."
        ),
    }


def measure_install_footprint(
    project_root: str,
    madlad_info: dict[str, Any],
    ollama_info: dict[str, Any],
) -> dict[str, Any]:
    """Measures disk usage cleanly split by app source, venv, built bundle, and model weights."""
    ignore_dirs = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", "dist", "build", "installer", "results"}
    src_bytes = 0
    src_files = 0
    for sub in ("engine", "formats", "gui", "tests", "bench", "assets"):
        sub_path = os.path.join(project_root, sub)
        b, c = _dir_size_bytes(sub_path, ignore_names=ignore_dirs)
        src_bytes += b
        src_files += c

    for root_name in (
        "main.py",
        "build.py",
        "lint.py",
        "conftest.py",
        "pyproject.toml",
        "requirements.txt",
        "README.md",
        "GOALS.md",
        "LICENSE",
        "Launch_App.bat",
        "launch_app.sh",
    ):
        rp = os.path.join(project_root, root_name)
        if os.path.isfile(rp):
            try:
                src_bytes += os.path.getsize(rp)
                src_files += 1
            except OSError:
                pass

    dist_dir = os.path.join(project_root, "dist", "OfflineTranslator")
    dist_bundle_bytes, _ = _dir_size_bytes(dist_dir) if os.path.isdir(dist_dir) else (None, 0)

    archive_candidates = glob.glob(os.path.join(project_root, "dist", "OfflineTranslator-*"))
    archive_bytes = None
    archive_path = None
    for cand in sorted(archive_candidates):
        if cand.endswith((".tar.gz", ".zip")) and os.path.isfile(cand):
            archive_path = cand
            archive_bytes = os.path.getsize(cand)
            break

    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    python_env_bytes = None
    if in_venv:
        python_env_bytes, _ = _dir_size_bytes(sys.prefix, ignore_names={"__pycache__"})

    madlad_bytes = int(madlad_info.get("disk_bytes") or 0)
    ollama_bytes = ollama_info.get("total_models_bytes")

    # Total footprint sums installed app (built bundle if present, else source+venv) plus local model weights
    app_bytes = dist_bundle_bytes if dist_bundle_bytes is not None else (src_bytes + (python_env_bytes or 0))
    total_bytes = app_bytes + madlad_bytes + (ollama_bytes or 0)

    return {
        "repo_source_bytes": src_bytes,
        "repo_source_mb": round(src_bytes / (1024 * 1024), 2),
        "repo_file_count": src_files,
        "in_virtualenv": in_venv,
        "python_env_bytes": python_env_bytes,
        "python_env_mb": round(python_env_bytes / (1024 * 1024), 2) if python_env_bytes is not None else None,
        "dist_bundle_built": dist_bundle_bytes is not None,
        "dist_bundle_bytes": dist_bundle_bytes,
        "dist_bundle_mb": round(dist_bundle_bytes / (1024 * 1024), 2) if dist_bundle_bytes is not None else None,
        "dist_archive_path": archive_path,
        "dist_archive_bytes": archive_bytes,
        "dist_archive_mb": round(archive_bytes / (1024 * 1024), 2) if archive_bytes is not None else None,
        "madlad_disk_bytes": madlad_bytes,
        "madlad_disk_mb": round(madlad_bytes / (1024 * 1024), 2),
        "madlad_expected_bytes": TOTAL_MODEL_BYTES_APPROX,
        "ollama_models_bytes": ollama_bytes,
        "ollama_models_mb": round(ollama_bytes / (1024 * 1024), 2) if ollama_bytes is not None else None,
        "total_measured_bytes": total_bytes,
        "total_measured_mb": round(total_bytes / (1024 * 1024), 2),
    }


def collect_system_report(
    project_root: str,
    requested_ollama_model: str = "auto",
    ollama_url: str = "http://localhost:11434",
) -> dict[str, Any]:
    """Collects complete host OS, CPU/RAM/GPU hardware, model status, and install size report."""
    hw = get_hardware_specs(project_root)
    madlad_info = probe_madlad_status()
    ollama_info = probe_ollama_status(ollama_url=ollama_url)
    selected_ollama = select_ollama_model(ollama_info, requested_model=requested_ollama_model)
    install_info = measure_install_footprint(project_root, madlad_info, ollama_info)

    return {
        "os": {
            "platform": sys.platform,
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
        },
        "hardware": {
            "cpu_name": hw.cpu_name,
            "physical_cores": hw.physical_cores,
            "logical_threads": hw.logical_threads,
            "recommended_threads": hw.recommended_threads,
            "ram_total_gb": round(hw.ram_total_gb, 2),
            "ram_available_gb": round(hw.ram_available_gb, 2),
            "ram_percent_used": round(hw.ram_percent_used, 1),
            "disk_total_gb": round(hw.disk_total_gb, 2),
            "disk_free_gb": round(hw.disk_free_gb, 2),
            "gpus": hw.gpus,
            "cuda_available": hw.cuda_available,
            "cuda_device_name": hw.cuda_device_name,
            "cuda_vram_gb": hw.cuda_vram_gb,
        },
        "models": {
            "madlad": madlad_info,
            "ollama": {
                **ollama_info,
                "selected": selected_ollama,
            },
        },
        "install_size": install_info,
    }
