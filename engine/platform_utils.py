"""
engine/platform_utils.py
========================
Cross-platform OS helpers for opening files/folders and resolving user directories.
"""

import os
import subprocess
import sys


def open_file_in_os(path: str) -> None:
    """Opens a file in the host operating system's default application."""
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        try:
            subprocess.Popen(["xdg-open", path])
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Could not find 'xdg-open'. Please install the 'xdg-utils' package to open files."
            ) from exc


def open_folder_in_os(path: str, select_file: bool = False) -> None:
    """Opens a directory in the host file manager, selecting the file when supported."""
    abs_path = os.path.abspath(path)
    target_dir = os.path.dirname(abs_path) if (select_file or os.path.isfile(abs_path)) else abs_path

    if sys.platform == "win32":
        if select_file and os.path.exists(abs_path):
            subprocess.Popen(["explorer", "/select,", abs_path])
        elif os.path.exists(target_dir):
            subprocess.Popen(["explorer", target_dir])
    elif sys.platform == "darwin":
        if select_file and os.path.exists(abs_path):
            subprocess.Popen(["open", "-R", abs_path])
        elif os.path.exists(target_dir):
            subprocess.Popen(["open", target_dir])
    else:
        open_target = target_dir if os.path.exists(target_dir) else abs_path
        try:
            subprocess.Popen(["xdg-open", open_target])
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Could not find 'xdg-open'. Please install the 'xdg-utils' package to open folders."
            ) from exc
