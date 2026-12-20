"""
gui package initialization (lazy exports so headless callers can import gui.* without Tk).
"""

__all__ = ["TranslatorApp", "launch_gui"]


def __getattr__(name: str):
    if name in __all__:
        from .app import TranslatorApp, launch_gui

        return TranslatorApp if name == "TranslatorApp" else launch_gui
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
