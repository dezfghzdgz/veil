"""System-wide shortcuts (work even when Veil is in the background).

Ctrl+Shift+H  hide me now (cover the whole picture) / show again
Ctrl+Shift+V  voice changer on / off
Ctrl+Shift+F  next filter preset (cycles the layers on/off)
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QThread, Signal

KEYS = {1: ("hide", ord("H")), 2: ("voice", ord("V")), 3: ("next", ord("F"))}
MOD_CONTROL, MOD_SHIFT, MOD_NOREPEAT = 0x2, 0x4, 0x4000
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012


class Hotkeys(QThread):
    triggered = Signal(str)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.tid = None

    def run(self):
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        self.tid = ctypes.windll.kernel32.GetCurrentThreadId()
        bad = []
        for hid, (name, vk) in KEYS.items():
            if not user32.RegisterHotKey(None, hid, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, vk):
                bad.append(name)
        if bad:
            self.failed.emit(",".join(bad))
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam in KEYS:
                self.triggered.emit(KEYS[msg.wParam][0])
        for hid in KEYS:
            user32.UnregisterHotKey(None, hid)

    def stop(self):
        if sys.platform == "win32" and self.tid:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self.tid, WM_QUIT, 0, 0)
        self.wait(1000)
