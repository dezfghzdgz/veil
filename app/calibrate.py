"""Getting to know YOU: face measurements, the guided calibration and the
translation of your face into avatar expressions.

features()  - raw numbers from one frame (eye opening, mouth, smile, gaze)
Profile     - your personal ranges (saved locally with the learned data)
Session     - the guided calibration, fed by the engine frame by frame
ExprMapper  - features + profile -> avatar expressions
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

STEPS = [("look", 3.0), ("eyes", 2.5), ("mouth", 2.0), ("smile", 2.0), ("turn", 6.0), ("arms", 4.0)]
PREP = 1.6                      # s to read the instruction before measuring
OPTIONAL = {"arms"}


def features(blend, face3):
    f = {}
    b = blend or {}
    if b:
        f["bl_l"], f["bl_r"] = b.get("eyeBlinkLeft", 0.0), b.get("eyeBlinkRight", 0.0)
        f["jaw"] = b.get("jawOpen", 0.0)
        f["smile"] = (b.get("mouthSmileLeft", 0.0) + b.get("mouthSmileRight", 0.0)) / 2
    if face3 is not None and len(face3) >= 468:
        P = np.asarray(face3)[:, :2]
        d = lambda a, c: float(np.linalg.norm(P[a] - P[c]))
        wl, wr = max(d(263, 362), 1e-6), max(d(33, 133), 1e-6)
        face_h = max(d(10, 152), 1e-6)
        # lid distance against the face HEIGHT: does not change when you turn sideways
        f["ear_l"] = (d(386, 374) + d(385, 380)) / 2 / face_h
        f["ear_r"] = (d(159, 145) + d(158, 153)) / 2 / face_h
        f["side"] = wl / (wl + wr)                    # 0.5 = frontal
        f["mar"] = d(13, 14) / face_h
        f["wide"] = d(61, 291) / max(d(234, 454), 1e-6)
        if len(face3) >= 478:
            gx, gy = [], []
            for iris, a, c in ((468, 33, 133), (473, 362, 263)):
                ax = P[c] - P[a]
                L = float(np.linalg.norm(ax)) + 1e-6
                u = ax / L
                rel = P[iris] - (P[a] + P[c]) / 2
                gx.append(float(rel @ u) / L)
                gy.append(float(rel @ np.array([-u[1], u[0]])) / L)
            f["gx"], f["gy"] = sum(gx) / 2, sum(gy) / 2
    return f


class Profile:
    """neutral / full value for every feature. Missing = learned on the fly."""

    def __init__(self, d=None):
        d = d or {}
        self.neutral = {k: float(v) for k, v in d.get("neutral", {}).items()}
        self.full = {k: float(v) for k, v in d.get("full", {}).items()}
        self.head = [float(v) for v in d.get("head", [0, 0, 0])]     # your relaxed head pose (rotation vector)
        self.bones = {tuple(k.split("-")): float(v) for k, v in d.get("bones", {}).items()}
        self.ts = float(d.get("ts", 0))

    def to_dict(self):
        return {"neutral": self.neutral, "full": self.full, "head": self.head, "ts": self.ts,
                "bones": {"-".join(k): v for k, v in self.bones.items()}}

    @property
    def done(self):
        return self.ts > 0


class Session:
    """state: prep | measure | retry | done"""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.i = 0
        self.neutral, self.full, self.bones, self.head = {}, {}, {}, [0, 0, 0]
        self.skipped = []
        self.finished = False
        self._begin()

    def _begin(self, retry=False):
        self.tries = getattr(self, "tries", 0) + 1 if retry else 0
        self.t0 = self.t_seen = self.clock()
        self.state = "retry" if retry else "prep"
        self.got = 0.0
        self.last = None
        self.buf, self.rv, self.bn = {}, [], {}
        self.yaws = [0.0, 0.0]

    @property
    def step(self):
        return STEPS[self.i][0] if self.i < len(STEPS) else "done"

    @property
    def progress(self):
        return 1.0 if self.finished else min(1.0, self.got / STEPS[self.i][1])

    def stalled(self):
        """Measuring, but the face / arms were not visible for a while."""
        return self.clock() - max(self.t_seen, self.t0 + PREP) > 1.2

    def skip(self):
        if not self.finished:
            self.skipped.append(self.step)
            self._next()

    def _next(self):
        self.i += 1
        if self.i >= len(STEPS):
            self.finished, self.state = True, "done"
        else:
            self._begin()

    def feed(self, st):
        if self.finished:
            return
        now = self.clock()
        if self.state in ("prep", "retry"):
            if now - self.t0 < PREP + (1.0 if self.state == "retry" else 0):
                return
            self.state, self.last = "measure", now
        dt = min(0.2, now - self.last)
        self.last = now
        if self.step == "arms":
            B = st.body or {}
            c = B.get("_conf", {})
            from .body import CHAINS
            ok = all(c.get(k, 0) > 0.7 for k in ("shoulder_l", "elbow_l", "wrist_l", "shoulder_r", "elbow_r", "wrist_r"))
            if ok:
                raw = getattr(st, "body_raw", None) or B
                for a, b in CHAINS:
                    if c.get(a, 0) > 0.7 and c.get(b, 0) > 0.7:
                        self.bn.setdefault((a.split("_")[0], b.split("_")[0]), []).append(float(np.linalg.norm(raw[b] - raw[a])))
                self.got += dt
                self.t_seen = now
        else:
            f = features(st.blend, getattr(st, "face_expr", None) if getattr(st, "face_expr", None) is not None else st.face_pts3) if st.ok and st.source == "face" else {}
            if "ear_l" in f and "bl_l" in f:            # only time with a clearly visible face counts
                for k, v in f.items():
                    self.buf.setdefault(k, []).append(v)
                self.rv.append(np.asarray(st.rvec, float).ravel())
                if self.step == "turn":
                    self.yaws = [min(self.yaws[0], st.yaw_deg), max(self.yaws[1], st.yaw_deg)]
                self.got += dt
                self.t_seen = now
        if self.got >= STEPS[self.i][1]:
            self._finish_step()

    def _finish_step(self):
        q = lambda k, p: float(np.percentile(self.buf[k], p))
        n = self.neutral
        ok = True
        if self.step == "look":
            for k in self.buf:
                self.neutral[k] = q(k, 50)
            for s in "lr":                              # a blink during the step must not count
                n["ear_" + s], n["bl_" + s] = q("ear_" + s, 60), q("bl_" + s, 40)
            self.head = np.clip(np.median(self.rv, axis=0), -0.4, 0.4).tolist()
        elif self.step == "eyes" and "ear_l" in n:
            for s in "lr":
                e, b = q("ear_" + s, 30), q("bl_" + s, 70)
                if e < n["ear_" + s] * 0.75 or b > n["bl_" + s] + 0.2:
                    self.full["ear_" + s] = min(e, n["ear_" + s] * 0.8)
                    self.full["bl_" + s] = max(b, n["bl_" + s] + 0.2)
                else:
                    ok = False
        elif self.step == "mouth" and "mar" in n:
            m, jw = q("mar", 75), q("jaw", 75)
            ok = m > n["mar"] + 0.04 or jw > n["jaw"] + 0.15
            if ok:
                self.full["mar"], self.full["jaw"] = max(m, n["mar"] + 0.06), max(jw, n["jaw"] + 0.2)
        elif self.step == "smile" and "smile" in n:
            m, wd = q("smile", 75), q("wide", 75)
            ok = m > n["smile"] + 0.12 or wd > n["wide"] + 0.02
            if ok:
                self.full["smile"], self.full["wide"] = max(m, n["smile"] + 0.2), max(wd, n["wide"] + 0.03)
        elif self.step == "turn":
            ok = self.yaws[1] - self.yaws[0] > 35
        elif self.step == "arms":
            self.bones = {k: float(np.median(v)) for k, v in self.bn.items() if len(v) > 5}
        if ok:
            self._next()
        elif self.tries >= 2:          # don't torture anyone: sensible defaults instead
            self.skip()
        else:
            self._begin(retry=True)

    def profile(self):
        p = Profile()
        p.neutral, p.full, p.head, p.bones = dict(self.neutral), dict(self.full), list(self.head), dict(self.bones)
        p.ts = time.time() if self.neutral else 0
        return p


def map_basic(b):
    """Mouth shapes and moods straight from the blendshapes."""
    g = lambda k: float(b.get(k, 0.0))
    smile = (g("mouthSmileLeft") + g("mouthSmileRight")) / 2
    c = lambda v: float(np.clip(v, 0, 1))
    return {
        "oh": c(g("mouthFunnel") * 1.6), "ou": c(g("mouthPucker") * 1.4),
        "ee": c((g("mouthStretchLeft") + g("mouthStretchRight")) * 1.2), "ih": c(smile * 0.6 * (1 - g("jawOpen"))),
        "angry": c(((g("browDownLeft") + g("browDownRight")) / 2 - 0.2) * 1.8),
        "sad": c(((g("mouthFrownLeft") + g("mouthFrownRight")) / 2 - 0.15) * 2.0),
        "surprised": c(g("browInnerUp") * 0.6 + (g("eyeWideLeft") + g("eyeWideRight")) / 2 - 0.35),
    }


class ExprMapper:
    """The open-eye / closed-mouth level follows light, glasses and camera
    position, but ONLY from frames where the eye really is open. An eye can
    never "learn" itself shut, and a single eye that seems closed for seconds
    is treated as a wrong reference and repaired."""

    HEAL_ONE, HEAL_BOTH = 2.5, 10.0

    def __init__(self, profile=None):
        self.p = profile or Profile()
        self.ref = dict(self.p.neutral)
        self.start = {}
        self.shut = {"l": 0.0, "r": 0.0}
        self.t = None

    def _ref(self, k, v, warm=15):
        """Reference value; without a calibration the first frames decide."""
        if k in self.ref:
            return self.ref[k]
        s = self.start.setdefault(k, [])
        s.append(v)
        if len(s) >= warm:
            self.ref[k] = float(np.median(s))
        return float(np.median(s))

    def _follow(self, k, v, rate):
        if k in self.ref:
            self.ref[k] += (v - self.ref[k]) * rate

    def _eye(self, s, f):
        """0 = open, 1 = closed; plus the blendshape-only opinion."""
        o = self._ref("ear_" + s, f["ear_" + s])
        # ratio learned in the calibration, applied to the current reference
        n, full = self.p.neutral.get("ear_" + s), self.p.full.get("ear_" + s)
        ratio = full / n if n and full else 0.35
        geo = (o - f["ear_" + s]) / max(o * (1 - ratio), 1e-6)
        if "bl_" + s not in f:
            return geo, geo
        o2 = self._ref("bl_" + s, f["bl_" + s])
        n, full = self.p.neutral.get("bl_" + s), self.p.full.get("bl_" + s)
        rng = (full - n) if n is not None and full else max(0.35, 0.65 - o2)
        bs = (f["bl_" + s] - o2) / max(rng, 0.15)
        return 0.5 * np.clip(geo, 0, 1.2) + 0.5 * np.clip(bs, 0, 1.2), bs

    def _range(self, k, v, rng):
        n = self._ref(k, v)
        n0, full = self.p.neutral.get(k), self.p.full.get(k)
        x = (v - n) / ((full - n0) if n0 is not None and full else rng)
        if x < 0.2:
            self._follow(k, v, 0.01)
        return float(np.clip((x - 0.1) / 0.8, 0, 1))

    def __call__(self, blend, face3, t=None):
        f = features(blend, face3)
        t = time.monotonic() if t is None else t
        dt = 0.0 if self.t is None else float(np.clip(t - self.t, 0, 0.2))
        self.t = t
        e = map_basic(blend or {})
        e.update(blinkLeft=0.0, blinkRight=0.0, aa=0.0, happy=0.0, _look_x=0.0, _look_y=0.0)
        if "ear_l" in f:
            (cl, bl), (cr, br) = self._eye("l", f), self._eye("r", f)
            # references move only while the eye is open
            for s, c in (("l", cl), ("r", cr)):
                if c < 0.35:
                    self.shut[s] = 0.0
                    self._follow("ear_" + s, f["ear_" + s], 0.01)
                    self._follow("bl_" + s, f["bl_" + s], 0.01) if "bl_" + s in f else None
                elif c > 0.5:
                    self.shut[s] += dt
            one = (cl > 0.5) != (cr > 0.5)
            for s, c in (("l", cl), ("r", cr)):
                if c > 0.5 and self.shut[s] > (self.HEAL_ONE if one else self.HEAL_BOTH):
                    self._follow("ear_" + s, f["ear_" + s], 0.15)
                    self._follow("bl_" + s, f["bl_" + s], 0.15) if "bl_" + s in f else None
            side = f["side"]
            if side > 0.60:                 # head turned: trust the eye facing the camera
                cr = cl
            elif side < 0.40:
                cl = cr
            elif abs(cl - cr) > 0.3:        # a wink only when both measurements agree on it
                if not ((cl > cr) == (bl > br) and abs(bl - br) > 0.25):
                    cl = cr = min(cl, cr)
            else:                           # people blink with both eyes
                cl = cr = (cl + cr) / 2
            e["blinkLeft"] = float(np.clip((cl - 0.35) / 0.4, 0, 1))
            e["blinkRight"] = float(np.clip((cr - 0.35) / 0.4, 0, 1))
            e["aa"] = self._range("mar", f["mar"], 0.20)
        if "jaw" in f:
            j = self._range("jaw", f["jaw"], 0.5)
            e["aa"] = 0.5 * (e["aa"] + j) if "mar" in f else j
        if "smile" in f:
            s = self._range("smile", f["smile"], 0.5)
            w = self._range("wide", f["wide"], 0.09) if "wide" in f and abs(f["side"] - 0.5) < 0.08 else s
            e["happy"] = 0.65 * s + 0.35 * w
        if "gx" in f and max(e["blinkLeft"], e["blinkRight"]) < 0.5:
            cx, cy = self._ref("gx", f["gx"]), self._ref("gy", f["gy"])
            self._follow("gx", f["gx"], 0.0005)
            self._follow("gy", f["gy"], 0.0005)
            e["_look_x"] = float(np.clip((f["gx"] - cx) / 0.18, -1, 1))
            e["_look_y"] = float(np.clip(-(f["gy"] - cy) / 0.10, -1, 1))
        # Anime "happy" also closes the eyes. Keep them open while smiling and
        # never add a blink on top of eyes that the smile already half closed.
        e["happy"] *= 0.45
        for k in ("blinkLeft", "blinkRight"):
            e[k] *= 1 - e["happy"]
        e["aa"] *= 1 - 0.4 * e["happy"]
        return e


def neutral_head(R_cam, profile):
    """Head rotation relative to how you normally sit (camera above / beside the screen)."""
    if profile is None or not profile.done:
        return R_cam
    return R_cam @ cv2.Rodrigues(np.array(profile.head, float).reshape(3, 1))[0].T
