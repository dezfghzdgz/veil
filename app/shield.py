"""Privacy shield - fail closed.

The filter tracker can be wrong for a moment (somebody walks in, the camera
loses you, a second person appears). The shield makes sure that in those
moments a face is covered by *something* rather than shown:

1. A separate face detector looks at every frame. Any face that is not the
   one our filter sits on gets covered (also other people, optional).
2. When the tracker is not sure where your head is, the area where it could
   be is covered (estimated head region, or - in Maximum mode - every pixel
   of the person, using the person mask).
3. Safety delay: frames are held back 1-3 frames. When the head is found,
   the frames still waiting get the filter too, so even the first frames of
   you walking back in are filtered.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .filters import region_mask

PRIVACY_TYPES = ("glitch_censor", "pixelate", "blur", "noise", "void", "image", "visor", "colormap")


def privacy_active(layers):
    return any(L.enabled and L.fdef.type in PRIVACY_TYPES for L in layers)


class FaceSweep:
    """Independent face detector (BlazeFace) - a second pair of eyes."""

    def __init__(self, path):
        from mediapipe.tasks.python import BaseOptions, vision
        import mediapipe as mp
        self.mp = mp
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=0.35,
            min_suppression_threshold=0.3,
        ))
        self.ts = 0

    def __call__(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.ts += 33
        res = self.det.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.ts)
        out = []
        for d in res.detections or []:
            b = d.bounding_box
            out.append((b.origin_x, b.origin_y, b.width, b.height))
        return out

    def close(self):
        try:
            self.det.close()
        except Exception:
            pass


def _cover(out, mask, style):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    roi = out[y0:y1, x0:x1]
    if style == "black":
        cov = np.zeros_like(roi)
    elif style == "blur":
        q = cv2.resize(roi, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA) if min(roi.shape[:2]) > 20 else roi
        q = cv2.GaussianBlur(q, (0, 0), 3)
        cov = cv2.resize(q, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:  # pixel
        cells = max(4, min(14, roi.shape[1] // 18))
        small = cv2.resize(roi, (cells, max(3, int(cells * roi.shape[0] / max(1, roi.shape[1])))), interpolation=cv2.INTER_AREA)
        cov = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = mask[y0:y1, x0:x1] > 0
    roi[m] = cov[m]


def head_center_px(st):
    p = st.project([(0, -1.0, -3.0)])[0]
    return p if np.isfinite(p).all() else None


def build_cover_mask(shape, st, locked, faces, seg, mode, cover_others):
    """Mask (255 = must be hidden) for this frame. mode: standard | max."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    hc = head_center_px(st) if st.ok else None

    # 1) faces the filter is not sitting on
    for (x, y, bw, bh) in faces:
        cx, cy = x + bw / 2, y + bh / 2
        ours = locked and hc is not None and abs(hc[0] - cx) < bw * 0.9 and abs(hc[1] - cy) < bh * 1.1
        if ours:
            continue
        if not locked or cover_others:
            g = 0.35
            x0, y0 = int(max(0, x - bw * g)), int(max(0, y - bh * (g + 0.2)))
            x1, y1 = int(min(w, x + bw * (1 + g))), int(min(h, y + bh * (1 + g)))
            cv2.ellipse(mask, ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)), 0, 0, 360, 255, -1)

    # 2) not sure where the head is -> hide where it could be
    if not locked:
        if st.ok:
            m = region_mask(st, shape, "head")
            mask = cv2.max(mask, cv2.dilate(m, np.ones((25, 25), np.uint8)))
        if mode == "max" and seg is not None:
            mask = cv2.max(mask, (seg > 90).astype(np.uint8) * 255)
    return mask


def apply_shield(out, cover_mask, style):
    if cover_mask is not None and cover_mask.any():
        _cover(out, cover_mask, style)
    return out
