"""Virtual camera output.

Veil Camera  - our own DirectShow camera (built from the MIT "softcam" project
               in GitHub Actions, renamed to "Veil Camera"). Needs a one-time
               registration (Windows asks for admin once). No OBS needed.
OBS          - fallback through pyvirtualcam + OBS Virtual Camera.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
import time

import cv2
import numpy as np

from . import core

CLSID = "{76D74C94-749B-41EC-977D-913C3F0B469B}"
DEVICE_NAME = "Veil Camera"


def _bundled_dll(arch):
    p = os.path.join(core.resource_dir(), "vcam", arch, "softcam.dll")
    return p if os.path.isfile(p) else None


def _installed_dll(arch):
    return os.path.join(core.data_dir(), "vcam", arch, "softcam.dll")


def veil_supported():
    return sys.platform == "win32" and _bundled_dll("x64") is not None


def is_registered():
    if sys.platform != "win32":
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"CLSID\{CLSID}\InprocServer32") as k:
            path, _ = winreg.QueryValueEx(k, "")
        return os.path.isfile(path)
    except OSError:
        return False


def register(timeout=60):
    """Copy the DLLs to a fixed place and register them (one UAC prompt)."""
    lines = ["@echo off"]
    for arch, regsvr in (("x64", r"%windir%\System32\regsvr32.exe"), ("x86", r"%windir%\SysWOW64\regsvr32.exe")):
        src = _bundled_dll(arch)
        if not src:
            continue
        dst = _installed_dll(arch)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            if not os.path.isfile(dst) or os.path.getsize(dst) != os.path.getsize(src):
                shutil.copy2(src, dst)
        except OSError:
            pass  # in use by a running app - the existing copy is fine
        lines.append(f'"{regsvr}" /s "{dst}"')
    bat = os.path.join(core.data_dir(), "vcam", "register.bat")
    with open(bat, "w", encoding="utf-8") as f:
        f.write("\r\n".join(lines) + "\r\n")
    r = ctypes.windll.shell32.ShellExecuteW(None, "runas", "cmd.exe", f'/c "{bat}"', None, 0)
    if r <= 32:
        return False  # user said no
    t0 = time.time()
    while time.time() - t0 < timeout:
        if is_registered():
            return True
        time.sleep(0.5)
    return is_registered()


class VeilCamera:
    def __init__(self, width, height, fps):
        self.width, self.height = width - width % 4, height - height % 4
        self.device = DEVICE_NAME
        dll_path = _installed_dll("x64") if os.path.isfile(_installed_dll("x64")) else _bundled_dll("x64")
        self.dll = ctypes.CDLL(dll_path)
        self.dll.scCreateCamera.restype = ctypes.c_void_p
        self.dll.scCreateCamera.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        self.dll.scSendFrame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.dll.scDeleteCamera.argtypes = [ctypes.c_void_p]
        self.dll.scIsConnected.restype = ctypes.c_bool
        self.dll.scIsConnected.argtypes = [ctypes.c_void_p]
        # framerate 0 = send every frame right away (we are paced by the webcam)
        self.cam = self.dll.scCreateCamera(self.width, self.height, 0.0)
        if not self.cam:
            raise RuntimeError("Veil Camera is already used by another program (is Veil open twice?)")

    def send(self, frame_bgr):
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        buf = np.ascontiguousarray(frame_bgr)
        self.dll.scSendFrame(self.cam, buf.ctypes.data)

    def connected(self):
        try:
            return bool(self.dll.scIsConnected(self.cam))
        except Exception:
            return False

    def close(self):
        if self.cam:
            self.dll.scDeleteCamera(self.cam)
            self.cam = None


class ObsCamera:
    def __init__(self, width, height, fps):
        import pyvirtualcam
        self.cam = pyvirtualcam.Camera(width=width, height=height, fps=fps,
                                       fmt=pyvirtualcam.PixelFormat.BGR, print_fps=False)
        self.width, self.height, self.device = width, height, self.cam.device

    def send(self, frame_bgr):
        self.cam.send(frame_bgr)

    def connected(self):
        return None

    def close(self):
        self.cam.close()


def open_camera(backend, width, height, fps):
    """backend: 'veil' or 'obs'. Raises with a readable message on failure."""
    if backend == "veil":
        if not veil_supported():
            raise RuntimeError("Veil Camera is not part of this build")
        if not is_registered():
            raise PermissionError("needs_register")
        return VeilCamera(width, height, fps)
    return ObsCamera(width, height, fps)
