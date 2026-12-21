"""The tracker learns YOU, a little more every session (stored locally only).

* Face template  - your own frontal face shape (478 points). Face filters are
                   laid out on it, so they fit your nose, eyes and jaw.
* Body offset    - where your head sits relative to your shoulders. Used when
                   your head leaves the picture: the better this is, the more
                   exactly the filter stays where your head really is.
* Stats          - how many frames were learned (shown in Settings).

Nothing leaves the computer.
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from . import core
from .calibrate import Profile

PATH = os.path.join(core.data_dir(), "learned.json")


def umeyama(src, dst):
    """Similarity transform dst ≈ s*R@src + t (3D)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(U @ Vt)) or 1.0
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / max((a ** 2).sum(), 1e-9)
    return s, R, md - s * R @ ms


class Learner:
    def __init__(self):
        self.template = None        # 478x3, frontal, centred, face width = 1
        self.n_face = 0
        self.k_up = 0.48
        self.k_side = 0.0
        self.n_body = 0
        self.profile = Profile()
        self._last_save = time.time()
        try:
            with open(PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("template"):
                self.template = np.array(d["template"], np.float64)
            self.n_face = int(d.get("n_face", 0))
            self.k_up = float(d.get("k_up", 0.48))
            self.k_side = float(d.get("k_side", 0.0))
            self.n_body = int(d.get("n_body", 0))
            self.profile = Profile(d.get("profile"))
        except Exception:
            pass

    def body_offset(self):
        return self.k_up, self.k_side

    def observe(self, st, pose_kp, pose_world, K):
        try:
            if st.face_pts3 is not None and st.locked and st.source == "face":
                self._learn_face(st)
                if pose_kp and all(k in pose_kp and pose_kp[k][1] > 0.6 for k in ("shoulder_l", "shoulder_r")):
                    self._learn_body(st, pose_kp)
            if time.time() - self._last_save > 30:
                self.save()
        except Exception:
            pass

    def _learn_face(self, st):
        P = st.face_pts3.copy()
        R, _ = cv2.Rodrigues(st.rvec.reshape(3, 1))
        # only learn from fairly frontal views (best quality)
        fwd = R @ np.array([0, 0, -1.0])
        if fwd[2] > -0.85:
            return
        P = (P - P.mean(0)) @ R            # undo head rotation -> frontal
        width = np.linalg.norm(P[454] - P[234])
        if width < 1e-6:
            return
        P /= width
        if self.template is None:
            self.template = P
        else:
            s, Ra, t = umeyama(P, self.template)
            P = (s * (Ra @ P.T)).T + t
            a = 1.0 / min(self.n_face + 2, 300)  # slows down as it learns
            self.template = self.template * (1 - a) + P * a
        self.n_face += 1

    def _learn_body(self, st, pose_kp):
        sh2 = (pose_kp["shoulder_l"][0] + pose_kp["shoulder_r"][0]) / 2
        if all(k in pose_kp and pose_kp[k][1] > 0.5 for k in ("hip_l", "hip_r")):
            hip2 = (pose_kp["hip_l"][0] + pose_kp["hip_r"][0]) / 2
            up2 = sh2 - hip2
        else:
            return
        L2 = float(up2 @ up2)
        if L2 < 100:
            return
        head = st.project([(0, 0, 0)])[0]
        d = head - sh2
        side2 = np.array([-up2[1], up2[0]])
        ku, ks = float(d @ up2 / L2), float(d @ side2 / L2)
        if not (0.15 < ku < 1.2 and abs(ks) < 0.5):
            return
        a = 1.0 / min(self.n_body + 2, 500)
        self.k_up = self.k_up * (1 - a) + ku * a
        self.k_side = self.k_side * (1 - a) + ks * a
        self.n_body += 1

    def save(self):
        self._last_save = time.time()
        try:
            d = {"n_face": self.n_face, "k_up": self.k_up, "k_side": self.k_side, "n_body": self.n_body,
                 "profile": self.profile.to_dict(),
                 "template": self.template.round(5).tolist() if self.template is not None else None}
            tmp = PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f)
            os.replace(tmp, PATH)
        except Exception:
            pass

    def reset(self):
        self.template, self.n_face, self.k_up, self.k_side, self.n_body = None, 0, 0.48, 0.0, 0
        self.profile = Profile()
        try:
            os.remove(PATH)
        except OSError:
            pass
