"""Whole-body solver for avatars - no sensors, just the webcam.

MediaPipe gives two things per joint: an accurate 2D point in the picture and a
rough 3D guess (world landmarks, noisy in depth). This module combines them:

* learns YOUR bone lengths (upper arm, forearm, thigh, shin, foot)
* rebuilds every limb from the precise 2D point + known length, so depth comes
  from geometry instead of guessing ("how long does the bone look vs. how long
  it really is" -> how much it points toward / away from the camera)
* keeps joints anatomically possible (knees don't bend forward, nothing bends
  more than a real joint can)
* joints that are hidden or outside the picture keep their last direction
  RELATIVE TO YOUR TORSO (so they turn with you) and slowly relax to a natural
  pose; MediaPipe's own guess is mixed in by how much it trusts it
* per-joint smoothing that is light when you move fast and strong when still
"""
from __future__ import annotations

import math

import numpy as np

CHAINS = [
    ("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r"),
    ("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("ankle_l", "heel_l"), ("ankle_l", "toe_l"),
    ("hip_r", "knee_r"), ("knee_r", "ankle_r"), ("ankle_r", "heel_r"), ("ankle_r", "toe_r"),
]
ROOTS = ("shoulder_l", "shoulder_r", "hip_l", "hip_r")
# natural direction of each bone in the torso frame (x = your left, y = up, z = toward camera)
REST = {
    ("shoulder_l", "elbow_l"): (0.25, -1.0, 0.05), ("elbow_l", "wrist_l"): (0.12, -1.0, 0.25),
    ("shoulder_r", "elbow_r"): (-0.25, -1.0, 0.05), ("elbow_r", "wrist_r"): (-0.12, -1.0, 0.25),
    ("hip_l", "knee_l"): (0.04, -1.0, 0.0), ("knee_l", "ankle_l"): (0.0, -1.0, -0.03),
    ("hip_r", "knee_r"): (-0.04, -1.0, 0.0), ("knee_r", "ankle_r"): (0.0, -1.0, -0.03),
    ("ankle_l", "heel_l"): (0.0, -0.4, -0.6), ("ankle_l", "toe_l"): (0.05, -0.3, 1.0),
    ("ankle_r", "heel_r"): (0.0, -0.4, -0.6), ("ankle_r", "toe_r"): (-0.05, -0.3, 1.0),
}
DEFAULT_LEN = {"shoulder": 0.29, "elbow": 0.26, "hip": 0.43, "knee": 0.42}
MAX_BEND = math.radians(155)
HOLD = 1.0       # s - keep the last seen direction
RELAX = 1.5      # s - then ease into the natural pose over this long


def _n(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _conf(vis, inside):
    c = float(np.clip((vis - 0.35) / 0.45, 0, 1))
    return c if inside else c * 0.25


class _Euro:
    def __init__(self, min_cut=1.6, beta=4.0):
        self.min_cut, self.beta = min_cut, beta
        self.x = self.dx = None
        self.t = None

    def __call__(self, x, t, extra_smooth=1.0):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        a_d = 1 / (1 + 1 / (2 * math.pi * 1.0 * dt))
        self.dx = self.dx + a_d * ((x - self.x) / dt - self.dx)
        cut = (self.min_cut + self.beta * float(np.linalg.norm(self.dx))) / extra_smooth
        a = 1 / (1 + 1 / (2 * math.pi * cut * dt))
        self.x = self.x + a * (x - self.x)
        return self.x


class BodySolver:
    def __init__(self, bones=None):
        self.fixed = dict(bones or {})  # measured in the calibration
        self.reset()

    def reset(self):
        self.L = dict(self.fixed)      # learned bone lengths (m)
        self.s = None                  # metres per pixel
        self.held = {}                 # chain -> (dir in torso frame, time last seen)
        self.sign = {}                 # chain -> last depth sign
        self.f = {}
        self.last = None

    # ---------------------------------------------------------- helpers
    @staticmethod
    def torso(W):
        """Torso frame: columns = (your left, up, toward camera) in camera axes (y down)."""
        hip_c = (W["hip_l"] + W["hip_r"]) / 2
        sh_c = (W["shoulder_l"] + W["shoulder_r"]) / 2
        up = _n(sh_c - hip_c)
        side = (W["shoulder_l"] - W["shoulder_r"]) + (W["hip_l"] - W["hip_r"])
        side = _n(side - up * (side @ up))
        fwd = np.cross(side, up)
        return np.column_stack([side, up, fwd]), hip_c

    def _len(self, a, b):
        key = (a.split("_")[0], b.split("_")[0])
        if key in self.L:
            return self.L[key]
        return DEFAULT_LEN.get(a.split("_")[0], 0.08 if "toe" in b else 0.06)

    # ---------------------------------------------------------- main
    def update(self, kp2d, world, t, size):
        """kp2d: name -> (px array, visibility); world: name -> metres (MediaPipe world).
        Returns a refined dict in the same axes, plus _conf and _est."""
        if not world or not all(k in world for k in ROOTS):
            return world
        w, h = size
        inside = {k: (v[0][0] >= 0 and v[0][1] >= 0 and v[0][0] < w and v[0][1] < h) for k, v in kp2d.items()}
        conf = {k: _conf(kp2d[k][1], inside[k]) if k in kp2d else 0.0 for k in world if not k.startswith("_")}
        R, origin = self.torso(world)

        # metres per pixel from the torso (the most stable part of you)
        ratios = []
        for a, b in (("shoulder_l", "shoulder_r"), ("shoulder_l", "hip_l"), ("shoulder_r", "hip_r"), ("hip_l", "hip_r")):
            if conf.get(a, 0) > 0.6 and conf.get(b, 0) > 0.6:
                d_img = np.linalg.norm(kp2d[a][0] - kp2d[b][0])
                d_w = np.linalg.norm((world[a] - world[b])[:2])
                if d_img > 8:
                    ratios.append(d_w / d_img)
        if ratios:
            r = float(np.median(ratios))
            self.s = r if self.s is None else self.s * 0.9 + r * 0.1

        # learn bone lengths from confident, fully visible bones
        for a, b in CHAINS:
            if conf.get(a, 0) > 0.75 and conf.get(b, 0) > 0.75:
                key = (a.split("_")[0], b.split("_")[0])
                l = float(np.linalg.norm(world[b] - world[a]))
                rate = 0.001 if key in self.fixed else 0.01
                if 0.03 < l < 0.7:
                    self.L[key] = l if key not in self.L else self.L[key] * (1 - rate) + l * rate

        out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in world.items()}
        est = set()
        for a, b in CHAINS:
            if a not in out or b not in world:
                continue
            L = self._len(a, b)
            c = min(conf.get(a, 0), conf.get(b, 0)) if a not in ROOTS else conf.get(b, 0)
            mp_dir = _n(world[b] - world[a])
            geo = None
            if c > 0.5 and self.s and a in kp2d and b in kp2d:
                d = (kp2d[b][0] - kp2d[a][0]) * self.s
                dl = float(np.linalg.norm(d))
                if dl >= L:
                    geo = np.array([d[0], d[1], 0.0]) * (L / dl)
                else:
                    dz_mp = world[b][2] - world[a][2]
                    dz = math.sqrt(L * L - dl * dl)
                    sg = np.sign(dz_mp) if abs(dz_mp) > 0.25 * dz else self.sign.get((a, b), np.sign(dz_mp) or 1.0)
                    self.sign[(a, b)] = sg
                    geo = np.array([d[0], d[1], sg * dz])
                geo = _n(geo)
            if geo is not None:
                meas = _n(geo * 0.75 + mp_dir * 0.25)
                self.held[(a, b)] = (R.T @ meas, t)
                dvec = meas * c + mp_dir * (1 - c)
            else:
                # hidden / outside the picture: last direction relative to your torso, then relax
                rest = _n(np.array(REST.get((a, b), (0, -1, 0))))
                if (a, b) in self.held:
                    loc, t0 = self.held[(a, b)]
                    k = float(np.clip((t - t0 - HOLD) / RELAX, 0, 1))
                    loc = _n(loc * (1 - k) + rest * k)
                else:
                    loc = rest
                fallback = R @ loc
                trust = conf.get(b, 0) * 0.8
                dvec = _n(mp_dir * trust + fallback * (1 - trust))
                est.add(b)
            dvec = _n(dvec)
            # anatomy: max bend and no forward-bending knee
            par = next(((p, q) for p, q in CHAINS if q == a), None)
            if par and par[0] in out:
                pd = _n(out[a] - out[par[0]])
                ang = math.acos(float(np.clip(pd @ dvec, -1, 1)))
                if ang > MAX_BEND:
                    axis = _n(np.cross(pd, dvec)) if np.linalg.norm(np.cross(pd, dvec)) > 1e-6 else R[:, 0]
                    import cv2
                    dvec = cv2.Rodrigues((axis * MAX_BEND).reshape(3, 1))[0] @ pd
                if a.startswith("knee"):
                    fwd = R[:, 2]
                    bend = (dvec - pd) @ fwd
                    if bend > 0.05:
                        dvec = _n(dvec - fwd * (bend - 0.05))
            out[b] = out[a] + dvec * L
        # per-joint smoothing (stronger for guessed joints)
        for k in list(out):
            if k.startswith("_") or not isinstance(out[k], np.ndarray):
                continue
            f = self.f.setdefault(k, _Euro())
            out[k] = f(out[k], t, extra_smooth=3.0 if k in est else 1.0)
        out["_vis"] = world.get("_vis", {})
        out["_conf"] = conf
        out["_est"] = est
        self.last = out
        return out
