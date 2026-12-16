"""Camera -> tracker -> filters -> preview + virtual camera, on a background thread."""
from __future__ import annotations

import math
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from . import core
from .filters import Renderer, draw_debug, draw_dummy_head, dummy_state
from .tracker import HeadTracker


def list_cameras():
    """[(index, name)] - real names on Windows via DirectShow when available."""
    names = []
    if sys.platform == "win32":
        try:
            from pygrabber.dshow_graph import FilterGraph
            names = FilterGraph().get_input_devices()
        except Exception:
            names = []
    if names:
        return [(i, n) for i, n in enumerate(names)]
    return [(i, f"Camera {i + 1}") for i in range(4)]


def open_camera(index, w, h, fps):
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame = lower delay
    ok, _ = cap.read()
    if not ok:
        cap.release()
        return None
    return cap


class Engine(QThread):
    frame_ready = Signal(QImage)
    stats = Signal(dict)
    status = Signal(str, str)      # kind (info|loading|error|ok), text key or message
    progress = Signal(str, float)

    def __init__(self, settings, layers_provider):
        super().__init__()
        self.settings = settings
        self.layers_provider = layers_provider
        self.running = True
        self._reopen = True
        self._rebuild = True
        self._lock = threading.Lock()
        self.renderer = Renderer()
        self.vcam = None
        self.vcam_error = None
        self.demo = False

    # called from the UI thread
    def request_reopen(self):
        self._reopen = True

    def request_rebuild(self):
        self._rebuild = True

    def stop(self):
        self.running = False
        self.wait(3000)

    # ------------------------------------------------------------------
    def _vcam_sync(self, w, h, fps):
        want = bool(self.settings.get("vcam"))
        if want and self.vcam is None:
            try:
                import pyvirtualcam
                self.vcam = pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                                print_fps=False)
                self.vcam_error = None
                self.status.emit("ok", "vcam_on:" + self.vcam.device)
            except Exception as e:
                self.vcam = None
                self.settings["vcam"] = False
                self.vcam_error = str(e)
                self.status.emit("error", "vcam_fail:" + str(e))
        elif self.vcam is not None and (not want or self.vcam.width != w or self.vcam.height != h):
            try:
                self.vcam.close()
            except Exception:
                pass
            self.vcam = None
            if not want:
                self.status.emit("info", "vcam_off")

    def run(self):
        # 1) models
        self.status.emit("loading", "loading_models")
        try:
            paths = core.ensure_models(lambda t, p: self.progress.emit(t, p))
        except Exception as e:
            self.status.emit("error", "models_fail:" + str(e))
            paths = {k: core.model_path(k) for k in core.MODELS}

        tracker = None
        cap = None
        fps_t, fps_n, fps = time.monotonic(), 0, 0.0
        demo_t0 = time.monotonic()
        while self.running:
            s = self.settings
            w, h = (int(x) for x in s.get("resolution", "1280x720").split("x"))
            target_fps = int(s.get("fps", 30))

            if self._rebuild or tracker is None:
                self._rebuild = False
                if tracker:
                    tracker.close()
                try:
                    if paths.get("face"):
                        tracker = HeadTracker(paths["face"], paths.get("pose_full"), paths.get("pose_lite"),
                                              quality=s.get("quality", "max"),
                                              hold_seconds=float(s.get("hold_seconds", 1.5)),
                                              smoothing=float(s.get("smoothing", 0.5)))
                    else:
                        tracker = HeadTracker(None, None)
                except Exception as e:
                    self.status.emit("error", "tracker_fail:" + str(e))
                    tracker = HeadTracker(None, None)

            if self._reopen:
                self._reopen = False
                if cap:
                    cap.release()
                self.status.emit("loading", "opening_camera")
                cap = open_camera(int(s.get("camera_index", 0)), w, h, target_fps)
                self.demo = cap is None
                tracker.reset()
                self.status.emit("error" if self.demo else "ok", "no_camera" if self.demo else "camera_ok")

            t0 = time.perf_counter()
            if self.demo:
                # no camera: animated dummy head so filters can still be tried
                time.sleep(1 / 30)
                tt = time.monotonic() - demo_t0
                st = dummy_state(w, h, yaw=75 * math.sin(tt * 0.9), pitch=-6 + 6 * math.sin(tt * 0.7),
                                 roll=6 * math.sin(tt * 0.5), dist=62)
                frame = draw_dummy_head(w, h, st)
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.status.emit("error", "camera_lost")
                    time.sleep(0.5)
                    self._reopen = True
                    continue
                if frame.shape[1] != w or frame.shape[0] != h:
                    w, h = frame.shape[1], frame.shape[0]
                st = tracker.update(frame)

            layers = self.layers_provider()
            out = self.renderer.render(frame, st, layers)
            proc_ms = (time.perf_counter() - t0) * 1000

            # virtual camera (what Discord / Teams / OBS see)
            self._vcam_sync(w, h, target_fps)
            if self.vcam is not None:
                try:
                    send = cv2.flip(out, 1) if s.get("mirror_output") else out
                    self.vcam.send(send)
                except Exception as e:
                    self.status.emit("error", "vcam_fail:" + str(e))
                    self.vcam = None
                    self.settings["vcam"] = False

            # preview
            prev = out
            if s.get("debug"):
                prev = out.copy()
                draw_debug(prev, st)
            if s.get("mirror_preview", True):
                prev = cv2.flip(prev, 1)
            if prev.shape[1] > 960:
                sc = 960 / prev.shape[1]
                prev = cv2.resize(prev, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
            img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
            self.frame_ready.emit(img)

            fps_n += 1
            now = time.monotonic()
            if now - fps_t >= 0.5:
                fps = fps_n / (now - fps_t)
                fps_n, fps_t = 0, now
                self.stats.emit({"fps": fps, "ms": proc_ms, "source": st.source if st.ok else "none",
                                 "yaw": st.yaw_deg if st.ok else 0.0, "demo": self.demo,
                                 "vcam": self.vcam is not None, "size": f"{w}x{h}"})

        if cap:
            cap.release()
        if self.vcam:
            self.vcam.close()
        if tracker:
            tracker.close()
