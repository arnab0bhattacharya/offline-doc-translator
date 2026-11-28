"""
gui/dnd_helper.py
=================
Cross-platform drag-and-drop integration for CustomTkinter/Tkinter.
Uses tkinterdnd2 across Linux (XDND) and Windows (OLE), with a native
Windows ctypes WM_DROPFILES fallback when tkinterdnd2 is unavailable.
"""

import ctypes
import sys
import urllib.parse
from collections.abc import Callable

import customtkinter as ctk

WM_DROPFILES = 0x0233
GWLP_WNDPROC = -4


def is_point_in_widget(widget, screen_x: int, screen_y: int) -> bool:
    """Returns True if the given absolute screen coordinates fall inside the widget."""
    try:
        if not widget or not widget.winfo_exists() or not widget.winfo_ismapped():
            return False
        rx = widget.winfo_rootx()
        ry = widget.winfo_rooty()
        w = widget.winfo_width()
        h = widget.winfo_height()
        return (rx <= screen_x <= rx + w) and (ry <= screen_y <= ry + h)
    except Exception:
        return False


def _normalize_dropped_path(raw_path: str) -> str:
    """Normalizes raw TkDnD file paths and file:// URIs on Linux/Windows."""
    path = raw_path.strip().strip("{}")
    if path.startswith("file://"):
        parsed = urllib.parse.urlparse(path)
        path = urllib.parse.unquote(parsed.path)
        # On Windows file:///C:/foo gives /C:/foo
        if sys.platform == "win32" and len(path) >= 3 and path[0] == "/" and path[2] == ":":
            path = path[1:]
    return path


def parse_tkdnd_drop_data(widget, raw_data: str) -> list[str]:
    """Parses <<Drop>> event.data across Linux and Windows, handling spaces and file:// URIs."""
    if not raw_data:
        return []
    raw_items: list[str]
    try:
        if widget is not None and hasattr(widget, "tk") and hasattr(widget.tk, "splitlist"):
            raw_items = list(widget.tk.splitlist(raw_data))
        else:
            raw_items = _split_tcl_brace_list(raw_data)
    except Exception:
        raw_items = _split_tcl_brace_list(raw_data)

    cleaned: list[str] = []
    for item in raw_items:
        norm = _normalize_dropped_path(str(item))
        if norm:
            cleaned.append(norm)
    return cleaned


def _split_tcl_brace_list(raw_data: str) -> list[str]:
    """Splits a Tcl-style list containing brace-quoted and whitespace-separated items."""
    items: list[str] = []
    current: list[str] = []
    in_braces = False
    for ch in raw_data:
        if ch == "{" and not in_braces:
            if current:
                token = "".join(current).strip()
                if token:
                    items.append(token)
                current = []
            in_braces = True
        elif ch == "}" and in_braces:
            token = "".join(current)
            if token:
                items.append(token)
            current = []
            in_braces = False
        elif ch.isspace() and not in_braces:
            if current:
                token = "".join(current).strip()
                if token:
                    items.append(token)
                current = []
        else:
            current.append(ch)
    if current:
        token = "".join(current).strip()
        if token:
            items.append(token)
    return items


def create_dnd_root() -> ctk.CTk:
    """
    Creates a CustomTkinter root window with tkinterdnd2 initialized when available.
    Falls back gracefully to standard ctk.CTk() if tkinterdnd2 cannot load.
    """
    try:
        from tkinterdnd2 import TkinterDnD

        class CTkDnD(ctk.CTk, TkinterDnD.DnDWrapper):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.dnd_available = False
                try:
                    self.TkdndVersion = TkinterDnD._require(self)
                    self.dnd_available = True
                except Exception:
                    self.dnd_available = False

        return CTkDnD()
    except Exception:
        root = ctk.CTk()
        root.dnd_available = False
        return root


def register_tkdnd_drop(
    widget,
    on_drop_files: Callable[[list[str], int, int], None],
) -> bool:
    """
    Registers a widget as a cross-platform TkDnD file drop target.
    Returns True if registration succeeded, False otherwise.
    """
    if widget is None or not hasattr(widget, "drop_target_register"):
        return False
    try:
        toplevel = widget.winfo_toplevel()
        if hasattr(toplevel, "dnd_available") and not toplevel.dnd_available:
            return False
    except Exception:
        pass

    try:
        widget.drop_target_register("DND_Files")

        def _handle_drop(event):
            raw_data = getattr(event, "data", "")
            files = parse_tkdnd_drop_data(widget, raw_data)
            if files:
                sx = int(getattr(event, "x_root", 0) or 0)
                sy = int(getattr(event, "y_root", 0) or 0)
                on_drop_files(files, sx, sy)

        widget.dnd_bind("<<Drop>>", _handle_drop)
        return True
    except Exception:
        return False


class WindowsDropHook:
    """Subclasses HWND window procedure to intercept WM_DROPFILES on Windows."""

    def __init__(self, root_widget, on_drop_callback: Callable[[list[str], int, int], None]):
        self.root_widget = root_widget
        self.on_drop_callback = on_drop_callback
        self.hwnd: int | None = None
        self._orig_wndproc = None
        self._wndproc_cb = None
        self._is_hooked = False

    def hook(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32

            # Determine 64-bit vs 32-bit types
            if ctypes.sizeof(ctypes.c_void_p) == 8:
                WNDPROC_TYPE = ctypes.WINFUNCTYPE(
                    ctypes.c_int64, wintypes.HWND, wintypes.UINT, ctypes.c_uint64, ctypes.c_int64
                )
                SetWindowLongPtr = user32.SetWindowLongPtrW
                SetWindowLongPtr.restype = ctypes.c_void_p
                SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                CallWindowProc = user32.CallWindowProcW
                CallWindowProc.restype = ctypes.c_int64
                CallWindowProc.argtypes = [
                    ctypes.c_void_p,
                    wintypes.HWND,
                    wintypes.UINT,
                    ctypes.c_uint64,
                    ctypes.c_int64,
                ]
            else:
                WNDPROC_TYPE = ctypes.WINFUNCTYPE(
                    ctypes.c_long, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
                )
                SetWindowLongPtr = user32.SetWindowLongW
                SetWindowLongPtr.restype = ctypes.c_void_p
                SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                CallWindowProc = user32.CallWindowProcW
                CallWindowProc.restype = ctypes.c_long
                CallWindowProc.argtypes = [
                    ctypes.c_void_p,
                    wintypes.HWND,
                    wintypes.UINT,
                    wintypes.WPARAM,
                    wintypes.LPARAM,
                ]

            self.root_widget.update_idletasks()
            wid = self.root_widget.winfo_id()
            self.hwnd = user32.GetAncestor(wid, 2) or wid

            shell32.DragAcceptFiles(self.hwnd, True)

            def _py_wndproc(hwnd, msg, wparam, lparam):
                if msg == WM_DROPFILES:
                    hdrop = wparam
                    pt = wintypes.POINT()
                    shell32.DragQueryPoint(hdrop, ctypes.byref(pt))
                    user32.ClientToScreen(hwnd, ctypes.byref(pt))
                    screen_x, screen_y = pt.x, pt.y

                    num_files = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
                    files: list[str] = []
                    for i in range(num_files):
                        length = shell32.DragQueryFileW(hdrop, i, None, 0)
                        buf = ctypes.create_unicode_buffer(length + 1)
                        shell32.DragQueryFileW(hdrop, i, buf, length + 1)
                        if buf.value:
                            files.append(buf.value)
                    shell32.DragFinish(hdrop)

                    if files and self.on_drop_callback:
                        # Schedule on Tk event loop safely
                        try:
                            self.root_widget.after(
                                0,
                                lambda f=files, sx=screen_x, sy=screen_y: self.on_drop_callback(f, sx, sy),
                            )
                        except Exception:
                            pass
                    return 0

                return CallWindowProc(self._orig_wndproc, hwnd, msg, wparam, lparam)

            self._wndproc_cb = WNDPROC_TYPE(_py_wndproc)
            self._orig_wndproc = SetWindowLongPtr(
                self.hwnd, GWLP_WNDPROC, ctypes.cast(self._wndproc_cb, ctypes.c_void_p)
            )
            self._is_hooked = True
            return True
        except Exception:
            return False

    def unhook(self):
        if not self._is_hooked or not self.hwnd or not self._orig_wndproc:
            return
        try:
            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32
            shell32.DragAcceptFiles(self.hwnd, False)
            if ctypes.sizeof(ctypes.c_void_p) == 8:
                user32.SetWindowLongPtrW(self.hwnd, GWLP_WNDPROC, self._orig_wndproc)
            else:
                user32.SetWindowLongW(self.hwnd, GWLP_WNDPROC, self._orig_wndproc)
        except Exception:
            pass
        finally:
            self._is_hooked = False
