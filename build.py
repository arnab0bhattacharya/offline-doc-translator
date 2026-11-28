"""
build.py
========
Cross-platform build script to create a standalone executable using PyInstaller
for Windows and Linux, plus optional portable release packaging (--package).

Usage:
    python build.py
    python build.py --package

Output:
    Windows: dist/OfflineTranslator/OfflineTranslator.exe
    Linux:   dist/OfflineTranslator/OfflineTranslator
"""

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(PROJECT_ROOT, "dist")
BUILD_DIR = os.path.join(PROJECT_ROOT, "build")

APP_NAME = "OfflineTranslator"

HIDDEN_IMPORTS = [
    "customtkinter",
    "darkdetect",
    "PIL",
    "PIL.Image",
    "PIL.ImageTk",
    "psutil",
    "requests",
    "certifi",
    "urllib3",
    "urllib3.util.ssl_",
    "tqdm",
    "ctranslate2",
    "sentencepiece",
    "lxml",
    "lxml.etree",
    "lxml._elementpath",
    "defusedxml",
    "cryptography",
    "fitz",
    "pymupdf",
    "engine",
    "engine.core",
    "engine.cache",
    "engine.cache_locations",
    "engine.errors",
    "engine.logging",
    "engine.preflight",
    "engine.backend_base",
    "engine.backend_madlad",
    "engine.backend_llm",
    "engine.madlad_manager",
    "engine.ollama_manager",
    "engine.platform_utils",
    "engine.queue_manager",
    "engine.run_job",
    "engine.security_policy",
    "engine.system_specs",
    "formats",
    "formats.base",
    "formats.registry",
    "formats.xml_utils",
    "formats.pptx_handler",
    "formats.xlsx_handler",
    "formats.docx_handler",
    "formats.pdf_handler",
    "gui",
    "gui.app",
    "gui.theme",
    "gui.dnd_helper",
    "gui.controllers",
    "gui.controllers.translation_controller",
    "gui.views",
    "gui.views.documents_view",
    "gui.views.quick_view",
    "gui.views.system_view",
    "gui.widgets",
    "gui.widgets.job_row",
    "gui.widgets.staged_file_list",
]


def find_customtkinter_path() -> str:
    """Find the customtkinter package installation path."""
    try:
        import customtkinter

        return os.path.dirname(customtkinter.__file__)
    except ImportError:
        print("[!] customtkinter not installed. Run: pip install customtkinter")
        sys.exit(1)


def has_tkinterdnd2() -> bool:
    """Returns True if tkinterdnd2 is installed in the active environment."""
    try:
        import tkinterdnd2  # noqa: F401

        return True
    except ImportError:
        return False


def build_pyinstaller_command(
    ctk_path: str,
    target_platform: str | None = None,
    include_tkdnd: bool | None = None,
) -> list[str]:
    """Constructs the cross-platform PyInstaller command list."""
    plat = target_platform or sys.platform
    data_sep = ";" if plat == "win32" else ":"
    tkdnd_enabled = has_tkinterdnd2() if include_tkdnd is None else include_tkdnd

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--name",
        APP_NAME,
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
    ]

    if plat == "win32":
        icon_path = os.path.join(PROJECT_ROOT, "assets", "icon.ico")
        if os.path.exists(icon_path):
            cmd.extend(["--icon", icon_path])
            print(f"  [OK] Using icon: {icon_path}")

    hidden_imports = list(HIDDEN_IMPORTS)
    if tkdnd_enabled:
        hidden_imports.append("tkinterdnd2")
        cmd.extend(["--collect-all", "tkinterdnd2"])

    for imp in hidden_imports:
        cmd.extend(["--hidden-import", imp])

    # Add customtkinter data files (theme JSON, etc.)
    cmd.extend(["--add-data", f"{ctk_path}{data_sep}customtkinter/"])

    # Add project packages and assets as data
    for pkg in ["engine", "formats", "gui", "assets"]:
        pkg_path = os.path.join(PROJECT_ROOT, pkg)
        if os.path.isdir(pkg_path):
            cmd.extend(["--add-data", f"{pkg_path}{data_sep}{pkg}/"])

    cmd.append(os.path.join(PROJECT_ROOT, "main.py"))
    return cmd


def _make_executable(file_path: str) -> None:
    """Marks a shell script or binary executable on POSIX systems."""
    if os.name == "posix" and os.path.exists(file_path):
        st = os.stat(file_path)
        os.chmod(file_path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)  # noqa: S103


def _write_linux_bundle_helpers(bundle_dir: str) -> None:
    """Creates Linux launch and desktop integration helper scripts in bundle_dir."""
    launch_sh = os.path.join(bundle_dir, "launch_app.sh")
    with open(launch_sh, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'exec "$APP_DIR/OfflineTranslator" "$@"\n'
        )
    _make_executable(launch_sh)

    install_sh = os.path.join(bundle_dir, "install_desktop.sh")
    with open(install_sh, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"\n'
            'ICONS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"\n'
            'mkdir -p "$APPS_DIR" "$ICONS_DIR"\n'
            'if [ -f "$APP_DIR/assets/icon.png" ]; then\n'
            '    cp "$APP_DIR/assets/icon.png" "$ICONS_DIR/offline-doc-translator.png"\n'
            "fi\n"
            'cat > "$APPS_DIR/offline-doc-translator.desktop" <<EOF\n'
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Offline Document Translator\n"
            "Comment=Translate Japanese and English Office documents locally\n"
            'Exec="$APP_DIR/OfflineTranslator"\n'
            "Icon=offline-doc-translator\n"
            "Terminal=false\n"
            "Categories=Office;Utility;\n"
            "StartupNotify=true\n"
            "EOF\n"
            "if command -v update-desktop-database >/dev/null 2>&1; then\n"
            '    update-desktop-database "$APPS_DIR" || true\n'
            "fi\n"
            'echo "Installed desktop menu shortcut in $APPS_DIR/offline-doc-translator.desktop"\n'
        )
    _make_executable(install_sh)

    uninstall_sh = os.path.join(bundle_dir, "uninstall_desktop.sh")
    with open(uninstall_sh, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"\n'
            'ICONS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"\n'
            'rm -f "$APPS_DIR/offline-doc-translator.desktop" "$ICONS_DIR/offline-doc-translator.png"\n'
            "if command -v update-desktop-database >/dev/null 2>&1; then\n"
            '    update-desktop-database "$APPS_DIR" || true\n'
            "fi\n"
            'echo "Removed desktop menu shortcut."\n'
        )
    _make_executable(uninstall_sh)


def package_dist(bundle_dir: str) -> str:
    """Packages the built PyInstaller directory into a platform-appropriate archive."""
    arch = (platform.machine() or "x86_64").lower()
    if arch in ("amd64", "x64"):
        arch = "x86_64"

    for doc_name in ("README.md", "LICENSE"):
        src = os.path.join(PROJECT_ROOT, doc_name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(bundle_dir, doc_name))

    if sys.platform == "win32":
        bat_src = os.path.join(PROJECT_ROOT, "Launch_App.bat")
        if os.path.isfile(bat_src):
            shutil.copy2(bat_src, os.path.join(bundle_dir, "Launch_App.bat"))
        archive_path = os.path.join(DIST_DIR, f"{APP_NAME}-windows-{arch}.zip")
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(bundle_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, DIST_DIR)
                    zf.write(full_path, rel_path)
        return archive_path

    _write_linux_bundle_helpers(bundle_dir)
    archive_path = os.path.join(DIST_DIR, f"{APP_NAME}-linux-{arch}.tar.gz")
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(bundle_dir, arcname=APP_NAME)
    return archive_path


def build(package: bool = False) -> None:
    print("=" * 60)
    print(f"  Building {APP_NAME} (PyInstaller One-Dir Mode)")
    print("=" * 60)

    try:
        import PyInstaller

        print(f"  [OK] PyInstaller {PyInstaller.__version__}")
    except ImportError:
        print("[!] PyInstaller not installed. Run: pip install pyinstaller")
        sys.exit(1)

    ctk_path = find_customtkinter_path()
    print(f"  [OK] CustomTkinter at: {ctk_path}")

    bundle_dir = os.path.join(DIST_DIR, APP_NAME)
    for d in [BUILD_DIR, bundle_dir]:
        if os.path.exists(d):
            print(f"  [*] Cleaning {d}...")
            shutil.rmtree(d, ignore_errors=True)

    cmd = build_pyinstaller_command(ctk_path=ctk_path)

    print("\n  [*] Running PyInstaller...\n")
    result = subprocess.run(cmd, check=False, cwd=PROJECT_ROOT)

    if result.returncode != 0:
        print(f"\n[!] Build FAILED with exit code {result.returncode}")
        sys.exit(1)

    # Copy requirements.txt into dist for reference
    req_src = os.path.join(PROJECT_ROOT, "requirements.txt")
    req_dst = os.path.join(bundle_dir, "requirements.txt")
    if os.path.exists(req_src):
        shutil.copy2(req_src, req_dst)

    # Copy assets into dist root for easy access
    assets_src = os.path.join(PROJECT_ROOT, "assets")
    assets_dst = os.path.join(bundle_dir, "assets")
    if os.path.exists(assets_src):
        if os.path.exists(assets_dst):
            shutil.rmtree(assets_dst, ignore_errors=True)
        shutil.copytree(assets_src, assets_dst)

    # Clean up intermediate build directory
    if os.path.exists(BUILD_DIR):
        print("  [*] Cleaning up intermediate build scratch files...")
        shutil.rmtree(BUILD_DIR, ignore_errors=True)

    exe_name = f"{APP_NAME}.exe" if sys.platform == "win32" else APP_NAME
    exe_path = os.path.join(bundle_dir, exe_name)
    _make_executable(exe_path)
    if sys.platform != "win32":
        _write_linux_bundle_helpers(bundle_dir)

    archive_path = package_dist(bundle_dir) if package else None

    print("\n" + "=" * 65)
    print("  BUILD SUCCESSFUL!")
    print("=" * 65)
    print("\n  [PROGRAM EXECUTABLE]")
    print(f"  Path: {exe_path}")
    if sys.platform == "win32":
        print("  Or simply double-click: Launch_App.bat")
    else:
        print("  Or run: ./launch_app.sh")
    if archive_path:
        print("\n  [PACKAGED RELEASE ARCHIVE]")
        print(f"  Archive: {archive_path}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Offline Document Translator standalone package.")
    parser.add_argument("--package", action="store_true", help="Create compressed release archive (.tar.gz / .zip)")
    parsed = parser.parse_args()
    build(package=parsed.package)
