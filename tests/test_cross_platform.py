"""
tests/test_cross_platform.py
============================
Cross-platform compatibility tests ensuring Linux and Windows behavior,
packaging commands, drag-and-drop parsing, fonts, BMP symbols, file filters,
and hardware/OS helpers work cleanly from one shared codebase.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import build
from engine.platform_utils import open_file_in_os, open_folder_in_os
from engine.system_specs import query_cpu_name, query_installed_gpus
from gui.dnd_helper import parse_tkdnd_drop_data
from gui.theme import UI_ICONS, get_mono_font_family


class TestCrossPlatformBuildAndPackaging(unittest.TestCase):
    """Verifies PyInstaller command separators and Linux bundle helpers."""

    def test_build_pyinstaller_command_linux_vs_windows(self):
        linux_cmd = build.build_pyinstaller_command(
            ctk_path="/usr/lib/python/customtkinter",
            target_platform="linux",
            include_tkdnd=True,
        )
        add_data_args = [linux_cmd[i + 1] for i, tok in enumerate(linux_cmd) if tok == "--add-data"]
        self.assertTrue(any(arg == "/usr/lib/python/customtkinter:customtkinter/" for arg in add_data_args))
        self.assertTrue(all(";" not in arg for arg in add_data_args))
        self.assertNotIn("--icon", linux_cmd)
        self.assertIn("tkinterdnd2", linux_cmd)

        win_cmd = build.build_pyinstaller_command(
            ctk_path=r"C:\Python\Lib\site-packages\customtkinter",
            target_platform="win32",
            include_tkdnd=True,
        )
        win_data_args = [win_cmd[i + 1] for i, tok in enumerate(win_cmd) if tok == "--add-data"]
        self.assertTrue(any(arg.endswith(";customtkinter/") for arg in win_data_args))
        self.assertIn("--icon", win_cmd)
        self.assertIn("tkinterdnd2", win_cmd)

    def test_write_linux_bundle_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            build._write_linux_bundle_helpers(td)
            launch_sh = os.path.join(td, "launch_app.sh")
            install_sh = os.path.join(td, "install_desktop.sh")
            uninstall_sh = os.path.join(td, "uninstall_desktop.sh")
            self.assertTrue(os.path.isfile(launch_sh))
            self.assertTrue(os.path.isfile(install_sh))
            self.assertTrue(os.path.isfile(uninstall_sh))

            with open(install_sh, encoding="utf-8") as f:
                install_content = f.read()
            self.assertIn("offline-doc-translator.desktop", install_content)
            self.assertIn("Exec=", install_content)


class TestCrossPlatformFontsIconsAndFilters(unittest.TestCase):
    """Verifies cross-platform fonts, BMP-only Tk symbols, and file dialog filters."""

    def test_get_mono_font_family_per_platform(self):
        with patch("sys.platform", "win32"):
            self.assertEqual(get_mono_font_family(), "Consolas")
        with patch("sys.platform", "darwin"):
            self.assertEqual(get_mono_font_family(), "Menlo")
        with patch("sys.platform", "linux"):
            fam = get_mono_font_family()
            self.assertNotEqual(fam, "Consolas")
            self.assertTrue(len(fam) > 0)

    def test_ui_icons_and_source_code_are_strictly_bmp(self):
        for key, symbol in UI_ICONS.items():
            for ch in symbol:
                self.assertLessEqual(ord(ch), 0xFFFF, f"UI_ICONS['{key}'] has non-BMP char {hex(ord(ch))}")

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for folder in ("engine", "formats", "gui"):
            root_dir = os.path.join(project_root, folder)
            for dirpath, _, filenames in os.walk(root_dir):
                for fn in filenames:
                    if not fn.endswith(".py"):
                        continue
                    fpath = os.path.join(dirpath, fn)
                    with open(fpath, encoding="utf-8") as f:
                        content = f.read()
                    for idx, ch in enumerate(content):
                        self.assertLessEqual(
                            ord(ch),
                            0xFFFF,
                            f"Non-BMP character {hex(ord(ch))} found at offset {idx} in {fpath}",
                        )

    def test_file_dialog_filters_avoid_semicolon_globs(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel_path in (
            os.path.join("gui", "widgets", "staged_file_list.py"),
            os.path.join("gui", "views", "system_view.py"),
        ):
            with open(os.path.join(project_root, rel_path), encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("*.pptx;*.xlsx", content)
            self.assertNotIn("*.log;*.txt", content)


class TestCrossPlatformDnDAndOSHelpers(unittest.TestCase):
    """Verifies TkDnD drop list parsing, OS openers, and Linux hardware discovery."""

    def test_parse_tkdnd_drop_data_formats(self):
        raw = "{/home/user/My Docs/report.docx} /home/user/slides.pptx file:///home/user/My%20Sheet.xlsx"
        parsed = parse_tkdnd_drop_data(None, raw)
        self.assertEqual(
            parsed,
            [
                "/home/user/My Docs/report.docx",
                "/home/user/slides.pptx",
                "/home/user/My Sheet.xlsx",
            ],
        )

    def test_platform_openers_win32_linux_darwin(self):
        with (
            patch("os.startfile", create=True) as mock_startfile,
            patch("subprocess.Popen") as mock_popen,
            patch("os.path.exists", return_value=True),
            patch("os.path.isfile", return_value=True),
        ):
            with patch("sys.platform", "win32"):
                open_file_in_os(r"C:\docs\a.docx")
                mock_startfile.assert_called_with(r"C:\docs\a.docx")
                open_folder_in_os(r"C:\docs\a.docx", select_file=True)
                mock_popen.assert_called_with(["explorer", "/select,", os.path.abspath(r"C:\docs\a.docx")])

            mock_popen.reset_mock()
            posix_sample = os.path.join(tempfile.gettempdir(), "a.docx")
            with patch("sys.platform", "linux"):
                open_file_in_os(posix_sample)
                mock_popen.assert_called_with(["xdg-open", posix_sample])
                open_folder_in_os(posix_sample, select_file=True)
                mock_popen.assert_called_with(["xdg-open", os.path.dirname(os.path.abspath(posix_sample))])

            mock_popen.reset_mock()
            with patch("sys.platform", "darwin"):
                open_file_in_os(posix_sample)
                mock_popen.assert_called_with(["open", posix_sample])
                open_folder_in_os(posix_sample, select_file=True)
                mock_popen.assert_called_with(["open", "-R", os.path.abspath(posix_sample)])

    def test_linux_xdg_open_missing_raises_actionable_error(self):
        posix_sample = os.path.join(tempfile.gettempdir(), "a.docx")
        with (
            patch("sys.platform", "linux"),
            patch("subprocess.Popen", side_effect=FileNotFoundError("xdg-open")),
        ):
            with self.assertRaises(FileNotFoundError) as ctx:
                open_file_in_os(posix_sample)
            self.assertIn("xdg-utils", str(ctx.exception))

    def test_linux_cpu_and_gpu_detection_fallbacks(self):
        with (
            patch("sys.platform", "linux"),
            patch("builtins.open", side_effect=OSError("no proc")),
            patch("subprocess.check_output", return_value="Architecture: aarch64\nModel name: Cortex-A76\n"),
        ):
            self.assertEqual(query_cpu_name(), "Cortex-A76")

        with (
            patch("sys.platform", "linux"),
            patch("subprocess.check_output", return_value="NVIDIA GeForce RTX 4060\n"),
        ):
            gpus = query_installed_gpus()
            self.assertEqual(gpus, ["NVIDIA GeForce RTX 4060"])

        mock_lspci_out = "00:02.0 VGA compatible controller: Intel Corporation UHD Graphics\n"
        with (
            patch("sys.platform", "linux"),
            patch("subprocess.check_output", side_effect=[FileNotFoundError("no nvidia-smi"), mock_lspci_out]),
        ):
            gpus = query_installed_gpus()
            self.assertEqual(gpus, ["Intel Corporation UHD Graphics"])

        # Mocked non-existent /sys/class/drm -> fallback cleanly
        with (
            patch("sys.platform", "linux"),
            patch("subprocess.check_output", side_effect=FileNotFoundError("none")),
            patch("os.path.isdir", return_value=False),
        ):
            self.assertEqual(query_installed_gpus(), ["Integrated Graphics"])

    def test_app_icon_retains_photo_reference_on_linux(self):
        from gui.app import TranslatorApp

        app = MagicMock(spec=TranslatorApp)
        app.root = MagicMock()
        app._icon_photo = None
        fake_img = MagicMock()

        with (
            patch("sys.platform", "linux"),
            patch("os.path.isfile", side_effect=lambda p: p.endswith("icon.png")),
            patch("PIL.Image.open", return_value=MagicMock()),
            patch("PIL.ImageTk.PhotoImage", return_value=fake_img),
        ):
            TranslatorApp._setup_window_icon(app)

        app.root.iconbitmap.assert_not_called()
        app.root.iconphoto.assert_called_once_with(True, fake_img)
        self.assertIs(app._icon_photo, fake_img)


if __name__ == "__main__":
    unittest.main()
