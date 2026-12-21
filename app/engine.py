"""Camera -> adjustments -> tracker -> filters -> framing -> preview + virtual camera.

Runs on a background thread. Every step is guarded: an error in one frame is
logged and the loop carries on; repeated errors reopen the camera and rebuild
the tracker instead of crashing the app.
"""
from __future__ import annotations

import collections
import copy
import math
import sys
import time
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from . import core, vcam
from .shield import FaceSweep, apply_shield, build_cover_mask, privacy_active
from .filters import Renderer, draw_debug, draw_dummy_head, dummy_seg, dummy_state, has_avatar, needs_segmentation
from .learn import Learner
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
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    for be in backends:
        try:
            cap = cv2.VideoCapture(index, be)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame = lower delay
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
        except Exception:
            core.log("camera open failed", traceback.format_exc())
    return None


def scale_state(st, k):
    """Tracking ran on a k-times smaller picture: move everything to full size."""
    if abs(k - 1.0) < 1e-6 or st.K is None:
        return st
    st.K = st.K.copy()
    st.K[0, 0] *= k
    st.K[1, 1] *= k
    st.K[0, 2] *= k
    st.K[1, 2] *= k
    if st.face_pts3 is not None:
        st.face_pts3 = st.face_pts3 * k
        st.face_pts = st.face_pts3[:, :2]
    elif st.face_pts is not None:
        st.face_pts = st.face_pts * k
    if st.keypoints:
        st.keypoints = {a: np.asarray(b) * k for a, b in st.keypoints.items()}
    if st.hands:
        st.hands = {a: {"img": v["img"] * k, "world": v["world"]} for a, v in st.hands.items()}
    if st.pose_all is not None:
        st.pose_all = st.pose_all * np.array([k, k, 1.0])
    if st.face_all is not None:
        st.face_all = st.face_all * k
    return st


def upscale(img, w, h, sharp=0.5):
    """Lanczos upscale + contrast-adaptive sharpening (same idea as AMD FSR 1 / CAS)."""
    up = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if sharp <= 0.01:
        return up
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    return cv2.addWeighted(up, 1.0 + sharp, blur, -sharp, 0)


class Adjust:
    """Brightness / contrast / saturation / low light / sharpen, cheap (LUT based)."""

    def __init__(self):
        self.key = None
        self.lut = None

    def apply(self, frame, s):
        b = float(s.get("brightness", 0.0))
        c = float(s.get("contrast", 1.0))
        g = 0.6 if s.get("low_light") else 1.0
        key = (b, c, g)
        if key != self.key:
            x = np.arange(256, dtype=np.float32) / 255.0
            x = np.power(x, g)
            x = (x - 0.5) * c + 0.5 + b * 0.35
            self.lut = np.clip(x * 255, 0, 255).astype(np.uint8)
            self.key = key
        if key != (0.0, 1.0, 1.0):
            frame = cv2.LUT(frame, self.lut)
        sat = float(s.get("saturation", 1.0))
        if abs(sat - 1.0) > 0.02:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=sat)
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        sh = float(s.get("sharpen", 0.0))
        if sh > 0.02:
            bl = cv2.GaussianBlur(frame, (0, 0), 1.6)
            frame = cv2.addWeighted(frame, 1 + sh, bl, -sh, 0)
        return frame


class Framing:
    """Digital zoom that follows your head (like 'Center Stage')."""

    def __init__(self):
        self.cx = self.cy = None

    def apply(self, frame, st, s):
        zoom = float(s.get("zoom", 1.0))
        follow = bool(s.get("auto_frame", False))
        if zoom <= 1.01 and not follow:
            self.cx = None
            return frame
        h, w = frame.shape[:2]
        zoom = max(zoom, 1.15) if follow else zoom
        cw, ch = int(w / zoom), int(h / zoom)
        tx, ty = w / 2, h / 2
        if follow and st.ok:
            p = st.project([(0, 1.0, 0)])[0]
            if np.isfinite(p).all():
                tx, ty = float(p[0]), float(p[1]) + ch * 0.08
        if self.cx is None:
            self.cx, self.cy = tx, ty
        k = 0.08  # smooth camera move
        self.cx += (tx - self.cx) * k
        self.cy += (ty - self.cy) * k
        x0 = int(np.clip(self.cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(self.cy - ch / 2, 0, h - ch))
        return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)


class Segmenter:
    def __init__(self, path):
        from mediapipe.tasks.python import BaseOptions, vision
        import mediapipe as mp
        self.mp = mp
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        ))
        self.ts = 0
        self.prev = None

    def __call__(self, frame, st):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (256, int(256 * h / w)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self.ts += 33
        res = self.seg.segment_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.ts)
        masks = res.confidence_masks
        m = masks[-1].numpy_view().astype(np.float32)
        if m.ndim == 3:
            m = m[..., 0]
        # some models output "background" - flip if the head area reads as background
        if st is not None and st.ok:
            p = st.project([(0, 0, 0)])[0] * (m.shape[1] / w)
            x, y = int(np.clip(p[0], 0, m.shape[1] - 1)), int(np.clip(p[1], 0, m.shape[0] - 1))
            if m[y, x] < 0.3 and m.mean() > 0.5:
                m = 1 - m
        if self.prev is not None and self.prev.shape == m.shape:
            m = 0.6 * m + 0.4 * self.prev  # less flicker
        self.prev = m
        mm = cv2.resize((m * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(mm, (7, 7), 0)

    def close(self):
        try:
            self.seg.close()
        except Exception:
            pass


class Engine(QThread):
    frame_ready = Signal(QImage)
    stats = Signal(dict)
    status = Signal(str, str)      # kind (info|loading|error|ok), key[:extra]
    progress = Signal(str, float)

    def __init__(self, settings, layers_provider):
        super().__init__()
        self.settings = settings
        self.layers_provider = layers_provider
        self.running = True
        self._reopen = True
        self._rebuild = True
        self._vcam_reset = False
        self.renderer = Renderer()
        self.learner = Learner()
        self.renderer.learn = self.learner
        self.calib = None              # running calibrate.Session
        self.adjust = Adjust()
        self.framing = Framing()
        self.vcam = None
        self.vcam_blocked = False
        self.demo = False
        self.segmenter = None
        self.sweep = None
        self.buffer = collections.deque()
        self.hidden = False        # "hide me now" - whole picture covered
        self.pro = False           # set by the UI from the licence

    def request_reopen(self):
        self._reopen = True

    def request_rebuild(self):
        self._rebuild = True

    def request_vcam_reset(self):
        self.vcam_blocked = False
        self._vcam_reset = True

    def stop(self):
        self.running = False
        self.wait(4000)

    # ------------------------------------------------------------------
    def _close_vcam(self):
        if self.vcam is not None:
            try:
                self.vcam.close()
            except Exception:
                pass
        self.vcam = None

    VCAM_SIZE = (1280, 720)   # fixed: Discord & co. break when a camera changes size while open

    def _vcam_sync(self, w, h, fps):
        want = bool(self.settings.get("vcam")) and not self.vcam_blocked
        if self._vcam_reset:
            self._vcam_reset = False
            self._close_vcam()
        if want and self.vcam is None:
            now = time.monotonic()
            if now < getattr(self, "_vcam_retry_at", 0):
                return
            backend = self.settings.get("vcam_backend", "veil")
            vw, vh = self.VCAM_SIZE
            try:
                self.vcam = vcam.open_camera(backend, vw, vh, fps)
                self._vcam_fails = 0
                self.status.emit("ok", "vcam_on:" + self.vcam.device)
            except PermissionError:
                self.vcam_blocked = True
                self.status.emit("info", "vcam_register")
            except Exception as e:
                # busy (old Veil still closing, second copy...) - keep trying quietly
                self._vcam_fails = getattr(self, "_vcam_fails", 0) + 1
                self._vcam_retry_at = now + 3.0
                core.log("vcam failed", traceback.format_exc())
                if self._vcam_fails == 1 or "not part of this build" in str(e):
                    self.status.emit("error", f"vcam_fail:{backend}:{e}")
                if "not part of this build" in str(e):
                    self.vcam_blocked = True
        elif self.vcam is not None and not want:
            self._close_vcam()
            self.status.emit("info", "vcam_off")

    def _vcam_frame(self, img):
        """Fit any picture into the fixed camera size (crop to 16:9, no black bars)."""
        vw, vh = self.VCAM_SIZE
        h, w = img.shape[:2]
        if (w, h) == (vw, vh):
            return img
        sc = max(vw / w, vh / h)
        nw, nh = max(vw, int(round(w * sc))), max(vh, int(round(h * sc)))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
        x, y = (nw - vw) // 2, (nh - vh) // 2
        return r[y:y + vh, x:x + vw]

    def _vcam_keepalive(self, text):
        """No webcam picture right now - keep Discord's camera alive with a card."""
        self._vcam_sync(*self.VCAM_SIZE, 30)
        if self.vcam is None:
            return
        vw, vh = self.VCAM_SIZE
        img = np.full((vh, vw, 3), (38, 30, 34), np.uint8)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
        cv2.putText(img, text, ((vw - tw) // 2, (vh + th) // 2), cv2.FONT_HERSHEY_DUPLEX, 1.1, (235, 235, 240), 2, cv2.LINE_AA)
        try:
            self.vcam.send(img)
        except Exception:
            self._close_vcam()

    @staticmethod
    def _hide_frame(out):
        q = cv2.resize(out, None, fx=0.03, fy=0.03, interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (0, 0), 2)
        o = cv2.resize(q, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
        return (o * 0.45).astype(np.uint8)

    @staticmethod
    def _paused_text(o):
        h, w = o.shape[:2]
        sc = max(0.6, w / 1280 * 1.1)
        txt = "VEIL  -  PAUSED"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, 2)
        cv2.putText(o, txt, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_DUPLEX, sc, (235, 235, 240), 2, cv2.LINE_AA)
        return o

    @staticmethod
    def _watermark(out):
        h, w = out.shape[:2]
        sc = max(0.45, w / 1280 * 0.6)
        txt = "veil"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, 1)
        x, y = w - tw - int(14 * sc * 2), h - int(14 * sc * 2)
        cv2.putText(out, txt, (x + 1, y + 1), cv2.FONT_HERSHEY_DUPLEX, sc, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, (245, 245, 245), 1, cv2.LINE_AA)
        return out

    def _emit(self, out, st, s, w, h, target_fps):
        ow, oh = getattr(self, "_out_size", (w, h))
        if out.shape[1] != ow or out.shape[0] != oh:
            out = upscale(out, ow, oh, float(s.get("upscale_sharp", 0.5)))
            w, h = ow, oh
        if self.hidden:
            out = self._hide_frame(out)
        # virtual camera (what Discord / Teams / OBS see)
        self._vcam_sync(w, h, target_fps)
        if self.vcam is not None:
            try:
                send = self._vcam_frame(cv2.flip(out, 1) if s.get("mirror_output") else out)
                if self.hidden:
                    send = self._paused_text(send.copy())
                if not self.pro:
                    send = self._watermark(send.copy())
                self.vcam.send(send)
            except Exception as e:
                core.log("vcam send", traceback.format_exc())
                self._close_vcam()
                self._vcam_retry_at = time.monotonic() + 2.0
        prev = out
        if s.get("debug"):
            prev = out.copy()
            draw_debug(prev, st)
        if s.get("mirror_preview", True):
            prev = cv2.flip(prev, 1)
        if self.hidden:
            prev = self._paused_text(prev.copy())
        if prev.shape[1] > 960:
            sc = 960 / prev.shape[1]
            prev = cv2.resize(prev, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.frame_ready.emit(img)

    def _build_tracker(self, paths, old):
        if old:
            old.close()
        s = self.settings
        hold = 1e9 if s.get("hold_forever") else float(s.get("hold_seconds", 1.5))
        try:
            if paths.get("face"):
                t = HeadTracker(paths["face"], paths.get("pose_full"), paths.get("pose_lite"),
                                quality=s.get("quality", "max"), hold_seconds=hold,
                                smoothing=float(s.get("smoothing", 0.5)), hand_model=paths.get("hand"))
                t.learn = self.learner if s.get("learning", True) else None
                return t
        except Exception as e:
            core.log("tracker failed", traceback.format_exc())
            self.status.emit("error", "tracker_fail:" + str(e))
        return HeadTracker(None, None, hold_seconds=hold)

    def run(self):
        try:
            self._run()
        except Exception:
            core.log("engine crashed", traceback.format_exc())
            self.status.emit("error", "engine_crash")

    def _run(self):
        self.status.emit("loading", "loading_models")
        try:
            paths = core.ensure_models(lambda t, p: self.progress.emit(t, p))
        except Exception as e:
            core.log("models", traceback.format_exc())
            self.status.emit("error", "models_fail:" + str(e))
            paths = {k: core.model_path(k) for k in core.MODELS}

        tracker = None
        cap = None
        fps_t, fps_n, fps = time.monotonic(), 0, 0.0
        demo_t0 = time.monotonic()
        errors = 0
        while self.running:
            try:
                s = self.settings
                w, h = (int(x) for x in s.get("resolution", "1280x720").split("x"))
                target_fps = int(s.get("fps", 30))

                if self._rebuild or tracker is None:
                    self._rebuild = False
                    tracker = self._build_tracker(paths, tracker)

                if self._reopen:
                    self._reopen = False
                    if cap:
                        cap.release()
                    self.buffer.clear()
                    self.status.emit("loading", "opening_camera")
                    cap = open_camera(int(s.get("camera_index", 0)), w, h, target_fps)
                    self.demo = cap is None
                    tracker.reset()
                    self.status.emit("error" if self.demo else "ok", "no_camera" if self.demo else "camera_ok")

                t0 = time.perf_counter()
                layers = self.layers_provider()
                pmode = s.get("privacy", "standard")          # off | standard | max
                shield_on = pmode != "off" and privacy_active(layers) and not has_avatar(layers)
                seg_needed = needs_segmentation(layers) or (shield_on and pmode == "max")
                faces = []
                if self.demo:
                    time.sleep(1 / 30)
                    tt = time.monotonic() - demo_t0
                    st = dummy_state(w, h, yaw=170 * math.sin(tt * 0.6), pitch=-6 + 6 * math.sin(tt * 0.7),
                                     roll=6 * math.sin(tt * 0.5), dist=62)
                    st.locked = True
                    frame = draw_dummy_head(w, h, st)
                    self._out_size = (w, h)
                    st.seg = dummy_seg(frame, w, h) if seg_needed else None
                else:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self.status.emit("error", "camera_lost")
                        for _ in range(5):
                            self._vcam_keepalive("VEIL  -  reconnecting camera")
                            time.sleep(0.1)
                        self._reopen = True
                        continue
                    out_w, out_h = frame.shape[1], frame.shape[0]
                    self._out_size = (out_w, out_h)
                    # render resolution (lower = faster, upscaled at the end)
                    rs = float(s.get("render_scale", 1.0))
                    if rs < 0.99:
                        frame = cv2.resize(frame, (int(out_w * rs) // 2 * 2, int(out_h * rs) // 2 * 2), interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]
                    frame = self.adjust.apply(frame, s)
                    # tracking runs on a small copy - the models work at ~256 px anyway
                    tw = int(s.get("track_width", 640))
                    k = min(1.0, tw / w)
                    small = cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 0.99 else frame
                    full = has_avatar(layers) or bool(s.get("debug")) or self.calib is not None
                    tracker.pose_every = 1 if full else int(s.get("pose_every", 2))
                    tracker.want_body = full
                    tracker.want_hands = full and bool(s.get("track_hands", True))
                    t1 = time.perf_counter()
                    st = scale_state(copy.copy(tracker.update(small, full=frame)), 1.0 / k)
                    self.t_track = (time.perf_counter() - t1) * 1000
                    cal = self.calib
                    if cal is not None:
                        cal.feed(st)
                    st.seg = None
                    if seg_needed and paths.get("seg"):
                        try:
                            if self.segmenter is None:
                                self.segmenter = Segmenter(paths["seg"])
                            st.seg = self.segmenter(frame, st)
                        except Exception:
                            core.log("segmentation", traceback.format_exc())
                    if shield_on and paths.get("facedet"):
                        try:
                            if self.sweep is None:
                                self.sweep = FaceSweep(paths["facedet"])
                            self._sweep_n = getattr(self, "_sweep_n", 0) + 1
                            # every 3rd frame (or every frame while unsure)
                            if self._sweep_n % 3 == 0 or not st.locked or not hasattr(self, "_faces"):
                                self._faces = [(x / k, y / k, bw / k, bh / k) for (x, y, bw, bh) in self.sweep(small)]
                            faces = self._faces
                        except Exception:
                            core.log("face sweep", traceback.format_exc())

                # safety delay: hold a few frames so a head found now also
                # gets the filter on the frames just before it
                delay = int(s.get("safety_delay", 2)) if (shield_on and not self.demo) else 0
                self.buffer.append((frame, st, faces))
                while len(self.buffer) > delay:
                    frame_o, st_o, faces_o = self.buffer.popleft()
                    borrowed = False
                    if not st_o.locked:
                        later = next((b[1] for b in self.buffer if b[1].locked), None)
                        if later is not None:
                            seg_keep = st_o.seg
                            st_o = copy.copy(later)
                            st_o.seg = seg_keep
                            borrowed = True
                    t2 = time.perf_counter()
                    out = self.renderer.render(frame_o, st_o, layers)
                    self.t_render = (time.perf_counter() - t2) * 1000
                    if shield_on:
                        locked = st_o.locked and not (borrowed and pmode == "max")
                        cmask = build_cover_mask(out.shape, st_o, locked, faces_o, st_o.seg, pmode,
                                                 bool(s.get("cover_others", True)))
                        out = apply_shield(out, cmask, s.get("shield_style", "pixel"))
                    out = self.framing.apply(out, st_o, s)
                    self._emit(out, st_o, s, w, h, target_fps)
                proc_ms = (time.perf_counter() - t0) * 1000

                fps_n += 1
                now = time.monotonic()
                if now - fps_t >= 0.5:
                    fps = fps_n / (now - fps_t)
                    fps_n, fps_t = 0, now
                    conn = self.vcam.connected() if self.vcam is not None else None
                    self.stats.emit({"fps": fps, "ms": proc_ms, "t_track": getattr(self, "t_track", 0.0),
                                     "t_render": getattr(self, "t_render", 0.0), "source": st.source if st.ok else "none",
                                     "yaw": st.yaw_deg if st.ok else 0.0, "demo": self.demo,
                                     "vcam": self.vcam is not None, "vcam_connected": conn,
                                     "size": f"{w}x{h}"})
                errors = 0
            except Exception:
                errors += 1
                core.log(f"frame error #{errors}", traceback.format_exc())
                time.sleep(0.02)
                if errors in (30, 120):
                    self.status.emit("error", "recovering")
                    self._reopen = True
                    self._rebuild = True

        if cap:
            cap.release()
        self._close_vcam()
        if tracker:
            tracker.close()
        if self.segmenter:
            self.segmenter.close()
        if self.sweep:
            self.sweep.close()
        self.learner.save()
