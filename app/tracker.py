"""Head tracker that keeps working when you turn your head.

Pipeline (per frame):
  1. Face landmarks (MediaPipe Face Landmarker, 478 points)  -> best quality
  2. Body keypoints (MediaPipe Pose: nose, eyes, ears, mouth) -> works in profile
  3. Optical flow on the last known head region               -> bridges short gaps
  4. Hold + predict (constant velocity), then fade out        -> never "pops" off

All sources feed one 3D head pose (rotation + translation, solved with PnP
against a small 3D head model), which is smoothed with a One Euro filter.
Filters are drawn in head space, so they rotate with the head and wrap
around to the side of the head in profile.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

# --------------------------------------------------------------------------
# 3D head model (centimetres). OpenCV camera convention: x right, y down,
# z away from the camera. Origin = centre of the head (between the ears).
# "_r" = the person's right side (left side of a non-mirrored image).
# --------------------------------------------------------------------------
MODEL = {
    "nose":    (0.0, 0.3, -10.6),
    "bridge":  (0.0, -3.2, -9.4),
    "chin":    (0.0, 7.6, -8.2),
    "eye_r":   (-3.2, -3.1, -7.9),
    "eye_l":   (3.2, -3.1, -7.9),
    "mouth_r": (-2.4, 3.7, -8.4),
    "mouth_l": (2.4, 3.7, -8.4),
    "cheek_r": (-6.9, -0.6, -4.0),
    "cheek_l": (6.9, -0.6, -4.0),
    "ear_r":   (-7.6, -1.2, 0.6),
    "ear_l":   (7.6, -1.2, 0.6),
}

# MediaPipe face mesh indices -> model keys (pairs are averaged)
FACE_IDX = {
    "nose": (1,),
    "bridge": (168,),
    "chin": (152,),
    "eye_r": (33, 133),
    "eye_l": (263, 362),
    "mouth_r": (61,),
    "mouth_l": (291,),
    "cheek_r": (234,),
    "cheek_l": (454,),
}
EYE_R_CONTOUR = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
EYE_L_CONTOUR = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]

# MediaPipe pose indices -> model keys
POSE_IDX = {
    "nose": 0,
    "eye_l": 2,
    "eye_r": 5,
    "ear_l": 7,
    "ear_r": 8,
    "mouth_l": 9,
    "mouth_r": 10,
}
BODY_IDX = {"shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14, "wrist_l": 15, "wrist_r": 16,
            "hip_l": 23, "hip_r": 24, "knee_l": 25, "knee_r": 26, "ankle_l": 27, "ankle_r": 28,
            "heel_l": 29, "heel_r": 30, "toe_l": 31, "toe_r": 32}
MIRROR = {"eye_l": "eye_r", "eye_r": "eye_l", "ear_l": "ear_r", "ear_r": "ear_l",
          "mouth_l": "mouth_r", "mouth_r": "mouth_l", "shoulder_l": "shoulder_r", "shoulder_r": "shoulder_l",
          "hip_l": "hip_r", "hip_r": "hip_l", "elbow_l": "elbow_r", "elbow_r": "elbow_l", "wrist_l": "wrist_r", "wrist_r": "wrist_l",
          "knee_l": "knee_r", "knee_r": "knee_l", "ankle_l": "ankle_r", "ankle_r": "ankle_l",
          "heel_l": "heel_r", "heel_r": "heel_l", "toe_l": "toe_r", "toe_r": "toe_l"}
RY180 = np.diag([-1.0, 1.0, -1.0])


# --------------------------------------------------------------------------
# One Euro filter: smooth when still, responsive when moving fast.
# --------------------------------------------------------------------------
class OneEuro:
    def __init__(self, min_cutoff=1.2, beta=0.04, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


def rvec_to_quat(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    q = np.empty(4)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q[0] = 0.25 * s
        q[1] = (R[2, 1] - R[1, 2]) / s
        q[2] = (R[0, 2] - R[2, 0]) / s
        q[3] = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q[:] = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q[:] = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q[:] = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return q / np.linalg.norm(q)


def quat_to_rvec(q):
    w, x, y, z = q / np.linalg.norm(q)
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3)


def rot_angle_between(rv1, rv2):
    R1, _ = cv2.Rodrigues(np.asarray(rv1, dtype=np.float64).reshape(3, 1))
    R2, _ = cv2.Rodrigues(np.asarray(rv2, dtype=np.float64).reshape(3, 1))
    c = (np.trace(R1.T @ R2) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rot_delta(rv_from, rv_to):
    """Angular change (axis*angle, camera frame) that turns rv_from into rv_to."""
    R1 = cv2.Rodrigues(np.asarray(rv_from, dtype=np.float64).reshape(3, 1))[0]
    R2 = cv2.Rodrigues(np.asarray(rv_to, dtype=np.float64).reshape(3, 1))[0]
    return cv2.Rodrigues(R2 @ R1.T)[0].reshape(3)


def rot_apply(omega, rv):
    """Turn pose rv by the angular change omega."""
    Rd = cv2.Rodrigues(np.asarray(omega, dtype=np.float64).reshape(3, 1))[0]
    R = cv2.Rodrigues(np.asarray(rv, dtype=np.float64).reshape(3, 1))[0]
    return cv2.Rodrigues(Rd @ R)[0].reshape(3)


def camera_matrix(w, h, hfov_deg=60.0):
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


@dataclass
class HeadState:
    ok: bool = False
    rvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tvec: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 60.0]))
    K: np.ndarray | None = None
    source: str = "none"          # face | body | flow | hold | none
    alpha: float = 0.0            # 0..1 visibility (fades out when truly lost)
    face_pts: np.ndarray | None = None  # 478x2 pixel landmarks when the face mesh is valid
    keypoints: dict | None = None # model key -> (x, y) pixel used this frame (debug)
    face_pts3: np.ndarray | None = None  # 478x3 (x px, y px, depth px)
    blend: dict | None = None     # 52 face blendshapes (mouth, eyes, brows)
    body: dict | None = None      # body-model 3D points (metres, camera axes)
    hands: dict | None = None     # {"l"/"r": {"img": 21x2 px, "world": 21x3 m}}
    pose_all: np.ndarray | None = None   # 33 x (x px, y px, visibility) - overlay only
    face_expr: np.ndarray | None = None  # face points without the display smoothing
    body_raw: dict | None = None         # body before the solver (used by the calibration)
    facing: str = "none"                 # front | side | back | none
    face_all: np.ndarray | None = None   # face mesh points even when the head pose came from the body
    locked: bool = False          # True only when face or body actually sees the head this frame
    seg: np.ndarray | None = None # person mask 0..255 (uint8), set by the engine when needed

    @property
    def yaw_deg(self):
        R, _ = cv2.Rodrigues(self.rvec.reshape(3, 1))
        fwd = R @ np.array([0, 0, -1.0])  # head "forward" in camera space
        return math.degrees(math.atan2(fwd[0], -fwd[2]))

    def project(self, pts3):
        pts3 = np.asarray(pts3, dtype=np.float64).reshape(-1, 3)
        out, _ = cv2.projectPoints(pts3, self.rvec.reshape(3, 1), self.tvec.reshape(3, 1), self.K, None)
        return out.reshape(-1, 2)

    def to_camera(self, pts3):
        R, _ = cv2.Rodrigues(self.rvec.reshape(3, 1))
        return (np.asarray(pts3, dtype=np.float64).reshape(-1, 3) @ R.T) + self.tvec.reshape(1, 3)

    def rotate(self, vecs3):
        R, _ = cv2.Rodrigues(self.rvec.reshape(3, 1))
        return np.asarray(vecs3, dtype=np.float64).reshape(-1, 3) @ R.T


QUALITY = {
    # pose model, run pose every frame?, face confidence
    "fast": ("lite", False),
    "balanced": ("full", False),
    "max": ("full", True),
}


class HeadTracker:
    def __init__(self, face_model: str | None, pose_model_full: str | None,
                 pose_model_lite: str | None = None, quality="max",
                 hold_seconds=1.5, smoothing=0.5, hand_model: str | None = None):
        self.quality = quality
        self.hold_seconds = hold_seconds
        self.set_smoothing(smoothing)
        self.face = None
        self.face_crop = None
        self.pose = None
        self._last_ts = -1
        self.learn = None
        self.hands = None
        self.want_hands = False
        if face_model:
            self._init_detectors(face_model, pose_model_full, pose_model_lite)
            if hand_model:
                try:
                    from mediapipe.tasks.python import BaseOptions, vision
                    self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=hand_model),
                        running_mode=vision.RunningMode.VIDEO, num_hands=2,
                        min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.45,
                        min_tracking_confidence=0.45))
                except Exception:
                    self.hands = None
        self.reset()

    # ---------------------------------------------------------------- setup
    def _init_detectors(self, face_model, pose_full, pose_lite):
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp_image = __import__("mediapipe").Image
        self._mp_fmt = __import__("mediapipe").ImageFormat
        mk = lambda: vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_model),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        ))
        self.face = mk()
        # second copy that looks at a sharp, full-resolution crop of your face
        try:
            self.face_crop = mk()
        except Exception:
            self.face_crop = None
        which = QUALITY.get(self.quality, QUALITY["max"])[0]
        pose_path = pose_full if (which == "full" or not pose_lite) else pose_lite
        if pose_path:
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=pose_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.4,
                min_pose_presence_confidence=0.4,
                min_tracking_confidence=0.4,
            ))

    def set_smoothing(self, s):
        """s: 0 = raw/fast, 1 = very smooth."""
        s = float(np.clip(s, 0, 1))
        self.smoothing = s
        min_cut = 4.0 - 2.8 * s       # even at max smoothing it keeps up with fast moves
        beta = 0.08 - 0.05 * s
        self.f_t = OneEuro(min_cut, beta * 1.5)
        self.f_q = OneEuro(min_cut, beta * 60)
        self.f_face = OneEuro(min_cut * 1.5, beta)

    def reset(self):
        self.state = HeadState()
        self._face_box = None
        self._pts_f = None
        self._bl_f = None
        self.raw_rvec = None
        self.raw_tvec = None
        self.vel_t = np.zeros(3)
        self.vel_r = np.zeros(3)
        self.last_good_t = None
        self.last_time = None
        self.prev_gray = None
        self.flow_pts = None
        self.K = None
        self.prev_q = None
        self.rejects = 0
        self._unlocked_since = None
        for f in (self.f_t, self.f_q, self.f_face):
            f.reset()

    def close(self):
        for d in (self.face, self.pose, self.hands, getattr(self, "face_crop", None)):
            try:
                d and d.close()
            except Exception:
                pass

    # ---------------------------------------------------------------- detect
    def _run_pose(self, img, ts_ms, w, h):
        pr = self.pose.detect_for_video(img, ts_ms)
        if not pr.pose_landmarks:
            self._pose_all = None
            return None, None
        lm = pr.pose_landmarks[0]
        # all 33 points for the "show tracking points" overlay
        self._pose_all = np.array([(p.x * w, p.y * h, min(getattr(p, "visibility", 1.0) or 0.0,
                                                          getattr(p, "presence", 1.0) or 1.0)) for p in lm])
        pose_kp = {}
        for k, i in list(POSE_IDX.items()) + list(BODY_IDX.items()):
            p = lm[i]
            vis = min(getattr(p, "visibility", 1.0) or 0.0, getattr(p, "presence", 1.0) or 1.0)
            # keep points outside the picture too: the body model still
            # knows where the head is when it is above / beside the frame
            if math.isfinite(p.x) and math.isfinite(p.y) and -1.5 <= p.x <= 2.5 and -1.5 <= p.y <= 2.5:
                pose_kp[k] = (np.array([p.x * w, p.y * h]), float(vis))
        pose_world = None
        if getattr(pr, "pose_world_landmarks", None):
            wl = pr.pose_world_landmarks[0]
            pose_world = {k: np.array([wl[i].x, wl[i].y, wl[i].z])
                          for k, i in list(POSE_IDX.items()) + list(BODY_IDX.items())}
            pose_world["_vis"] = {k: pose_kp[k][1] for k in pose_kp}
        return pose_kp, pose_world

    def _match_hands(self, res, pose_kp, w, h):
        """Which detected hand is the left / right one (by the body model's wrists)."""
        out = {}
        if not res or not res.hand_landmarks:
            return out
        for i, lm in enumerate(res.hand_landmarks):
            img = np.array([(p.x * w, p.y * h) for p in lm])
            world = np.array([(p.x, p.y, p.z) for p in res.hand_world_landmarks[i]]) if res.hand_world_landmarks else None
            side = None
            if pose_kp and "wrist_l" in pose_kp and "wrist_r" in pose_kp:
                dl = np.linalg.norm(img[0] - pose_kp["wrist_l"][0])
                dr = np.linalg.norm(img[0] - pose_kp["wrist_r"][0])
                side = "l" if dl < dr else "r"
            elif res.handedness:
                # the label assumes a mirrored selfie picture - ours is not mirrored
                side = "r" if res.handedness[i][0].category_name == "Left" else "l"
            if side and world is not None and side not in out:
                out[side] = {"img": img, "world": world}
        return out

    CROP = 384

    def _detect_crop(self, ts_ms, w, h):
        """Run the face mesh on a square crop of the FULL-resolution frame around
        last frame's face: ~3-4x more pixels on the face than the small frame,
        so the points are sharper and calmer. None = use the normal path."""
        full = getattr(self, "_full", None)
        box = getattr(self, "_face_box", None)
        if box is None:
            box = self._predicted_face_box(w, h)
        if self.face_crop is None or full is None or box is None:
            return None
        kf = full.shape[1] / w
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * 1.9 * kf
        if side < 24:
            return None
        cx, cy = (x0 + x1) / 2 * kf, (y0 + y1) / 2 * kf
        sc = self.CROP / side
        M = np.array([[sc, 0, self.CROP / 2 - cx * sc], [0, sc, self.CROP / 2 - cy * sc]])
        crop = cv2.warpAffine(full, M, (self.CROP, self.CROP), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        try:
            fr = self.face_crop.detect_for_video(self._mp_image(image_format=self._mp_fmt.SRGB, data=rgb), ts_ms)
        except Exception:
            return None
        if not fr.face_landmarks:
            return None
        lm = fr.face_landmarks[0]
        u = np.array([(p.x * self.CROP, p.y * self.CROP, p.z * self.CROP) for p in lm], dtype=np.float64)
        pts = np.empty_like(u)
        pts[:, 0] = ((u[:, 0] - self.CROP / 2) / sc + cx) / kf
        pts[:, 1] = ((u[:, 1] - self.CROP / 2) / sc + cy) / kf
        pts[:, 2] = u[:, 2] / sc / kf
        # face must stay inside the crop - otherwise let the full-frame detector re-find it
        if u[:, :2].min() < 2 or u[:, :2].max() > self.CROP - 2:
            return None
        self._last_blend = ({c.category_name: float(c.score) for c in fr.face_blendshapes[0]}
                            if getattr(fr, "face_blendshapes", None) else None)
        return pts

    def _predicted_face_box(self, w, h):
        """Face not seen: where WILL it appear? Take the head position we still
        know from the body (also when you stand with your back to the camera)
        and look exactly there, so the face is caught the moment you turn."""
        st = self.state
        if not st.ok or st.K is None:
            return None
        self._pred_n = getattr(self, "_pred_n", 0) + 1
        if abs(st.yaw_deg) > 120 and self._pred_n % 2:
            return None            # back to camera: check every 2nd frame
        try:
            P = st.project([(-7.5, -2, -3), (7.5, -2, -3), (0, -11, -4), (0, 9, -7), (0, -2, -11)])
        except Exception:
            return None
        if not np.isfinite(P).all():
            return None
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        if x1 < 0 or y1 < 0 or x0 > w or y0 > h or x1 - x0 < 6:
            return None
        return (x0, y0, x1, y1)

    def _smooth_face(self, pts, t):
        """One-Euro filter per point: strong when still (no jitter), almost none
        when the point moves fast (blinks, mouth, quick turns)."""
        prev = getattr(self, "_pts_f", None)
        if prev is None or prev[0].shape != pts.shape or t - prev[2] > 0.3:
            self._pts_f = (pts.copy(), np.full(len(pts), 0.6), t)
            return pts
        x, sig, t0 = prev
        dt = max(1e-3, t - t0)
        # whole head moving (turns, steps): follow it at once, smooth only the wobble on top
        shift = np.median(pts[:, :2] - x[:, :2], axis=0)
        base = x.copy()
        base[:, :2] += shift
        d = np.linalg.norm(pts[:, :2] - base[:, :2], axis=1)
        # learn how big the normal jitter is, then: small moves = jitter (smooth hard),
        # moves well above it = real (blink, mouth) -> follow instantly
        sig = sig * 0.97 + np.minimum(d, 3 * max(float(np.median(sig)), 0.3)) * 0.03
        s_ = np.maximum(sig, 0.3)
        a_min = 1 / (1 + 1 / (2 * np.pi * 1.2 * dt))
        wgt = np.clip((d - 1.2 * s_) / (2.5 * s_), 0, 1)
        a = (a_min + (1 - a_min) * wgt)[:, None]
        out = base + a * (pts - base)
        dx = sig
        self._pts_f = (out, dx, t)
        return out

    def _smooth_blend(self, b, t):
        if not b:
            return b
        prev = getattr(self, "_bl_f", None)
        if prev is None or t - prev[1] > 0.3:
            self._bl_f = (dict(b), t)
            return b
        old, t0 = prev
        dt = max(1e-3, t - t0)
        out = {}
        for k, v in b.items():
            o = old.get(k, v)
            fast = k.startswith(("eyeBlink", "jaw", "mouthClose"))
            cut = (6.0 if fast else 3.0) + 40.0 * abs(v - o)
            a = 1 / (1 + 1 / (2 * np.pi * cut * dt))
            out[k] = o + a * (v - o)
        self._bl_f = (out, t)
        return out

    def _detect(self, frame_bgr, ts_ms):
        """Face mesh and body model run at the same time (two threads)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = self._mp_image(image_format=self._mp_fmt.SRGB, data=rgb)
        face_kp, face_pts = None, None
        self._frame_no = getattr(self, "_frame_no", 0) + 1
        every = max(1, int(getattr(self, "pose_every", 1)))
        need_pose = self.pose is not None and (
            (QUALITY.get(self.quality, QUALITY["max"])[1] and self._frame_no % every == 0)
            or not getattr(self, "_had_face", False)
            or abs(self.state.yaw_deg) > 35
        )
        fut = hfut = None
        if not hasattr(self, "_pool"):
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=2)
        if need_pose:
            fut = self._pool.submit(self._run_pose, img, ts_ms, w, h)
        if self.hands is not None and self.want_hands:
            hfut = self._pool.submit(self.hands.detect_for_video, img, ts_ms)

        fr = None
        face_pts = self._detect_crop(ts_ms, w, h)
        if face_pts is None:
            fr = self.face.detect_for_video(img, ts_ms)
            if fr.face_landmarks:
                lm = fr.face_landmarks[0]
                face_pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lm], dtype=np.float64)
                self._last_blend = ({c.category_name: float(c.score) for c in fr.face_blendshapes[0]}
                                    if getattr(fr, "face_blendshapes", None) else None)
        if face_pts is not None:
            face_pts = self._smooth_face(face_pts, ts_ms / 1000.0)
            self._last_blend = self._smooth_blend(self._last_blend, ts_ms / 1000.0)
            face_kp = {k: face_pts[list(idx), :2].mean(axis=0) for k, idx in FACE_IDX.items()}
            # where to cut the sharp crop next frame
            x0, y0 = face_pts[:, :2].min(0)
            x1, y1 = face_pts[:, :2].max(0)
            self._face_box = (x0, y0, x1, y1)
        else:
            self._last_blend = None
            self._face_box = None
            self._pts_f = None
        self._had_face = face_kp is not None

        if fut is not None:
            pose_kp, pose_world = fut.result()
            self._pose_cache = (pose_kp, pose_world)
        else:
            pose_kp, pose_world = getattr(self, "_pose_cache", (None, None))
        self._last_world = pose_world
        self._last_hands = self._match_hands(hfut.result(), pose_kp, w, h) if hfut is not None else None
        return face_kp, face_pts, pose_kp

    # ---------------------------------------------------------------- update
    def update(self, frame_bgr, ts_ms: int | None = None, full=None) -> HeadState:
        """full: the same frame at full resolution (sharper face crop)."""
        self._full = full
        h, w = frame_bgr.shape[:2]
        if self.K is None or self.K[0, 2] * 2 != w:
            self.K = camera_matrix(w, h)
        if ts_ms is None:
            ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_ts:
            ts_ms = self._last_ts + 1
        self._last_ts = ts_ms
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.face is not None:
            face_kp, face_pts, pose_kp = self._detect(frame_bgr, ts_ms)
        else:
            face_kp = face_pts = pose_kp = None
        st = self.update_from_keypoints(face_kp, face_pts, pose_kp, ts_ms / 1000.0, gray, (w, h),
                                        pose_world=getattr(self, "_last_world", None))
        return st

    def _solve(self, kp: dict, use_guess: bool):
        keys = [k for k in kp if k in MODEL]
        if len(keys) < 4:
            return None
        obj = np.array([MODEL[k] for k in keys], dtype=np.float64)
        img = np.array([kp[k] for k in keys], dtype=np.float64)
        flags = cv2.SOLVEPNP_ITERATIVE
        if use_guess and self.raw_rvec is not None:
            rv = self.raw_rvec.reshape(3, 1).copy()
            tv = self.raw_tvec.reshape(3, 1).copy()
            ok, rv, tv = cv2.solvePnP(obj, img, self.K, None, rv, tv, True, flags)
        else:
            if len(keys) >= 6:
                ok, rv, tv = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_SQPNP)
            else:
                ok, rv, tv = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_EPNP)
                if ok:
                    ok, rv, tv = cv2.solvePnP(obj, img, self.K, None, rv, tv, True, flags)
        if not ok:
            return None
        rv, tv = rv.reshape(3), tv.reshape(3)
        if not (8.0 < tv[2] < 400.0):
            return None
        proj, _ = cv2.projectPoints(obj, rv.reshape(3, 1), tv.reshape(3, 1), self.K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean()
        # error relative to head size in pixels
        head_px = self.K[0, 0] * 15.0 / tv[2]
        if err > head_px * 0.25:
            return None
        return rv, tv, err

    def _solve_body3d(self, pose_kp, world, dt, face_seen=False):
        """Full 360° head pose from the body model's 3D landmarks.

        The body model sometimes mixes up front and back (it then 'sees' a face
        on the back of the head). Both readings are built and the one closest
        to where the head was a moment ago wins."""
        keys = [k for k in POSE_IDX if k in world and k in pose_kp and k in MODEL]
        if len(keys) < 4:
            return None
        M = np.array([MODEL[k] for k in keys])
        W = np.array([world[k] for k in keys]) * 100.0
        Mc, Wc = M - M.mean(axis=0), W - W.mean(axis=0)
        U, _, Vt = np.linalg.svd(Mc.T @ Wc)
        d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        cands = [(R, False), (R @ RY180, True)]

        def fit(Rc, mirrored):
            P, Q = [], []
            for k in keys:
                src = MIRROR.get(k, k) if mirrored else k
                if src not in pose_kp:
                    continue
                P.append(pose_kp[src][0])
                Q.append((Rc @ np.array(MODEL[k]))[:2])
            P, Q = np.array(P), np.array(Q)
            if len(P) < 3:
                return None
            pm, qm = P.mean(axis=0), Q.mean(axis=0)
            den = np.sum((Q - qm) ** 2)
            if den > 6.0:
                k_ = np.sum((P - pm) * (Q - qm)) / den
                z = self.K[0, 0] / k_ if k_ > 1e-3 else None
            else:
                z = None
            if z is None or not (15 < z < 400):
                z = float(self.raw_tvec[2]) if self.raw_tvec is not None else 70.0
            k_ = self.K[0, 0] / z
            c = pm - k_ * qm
            tv = np.array([(c[0] - self.K[0, 2]) * z / self.K[0, 0], (c[1] - self.K[1, 2]) * z / self.K[1, 1], z])
            return cv2.Rodrigues(Rc)[0].reshape(3), tv

        if self.raw_rvec is not None:
            pred = rot_apply(self.vel_r * dt, self.raw_rvec)
            Rc, mir = min(cands, key=lambda c: rot_angle_between(pred, cv2.Rodrigues(c[0])[0]))
        else:
            # no history: the face detector sees faces up to ~60°, so if it sees
            # nothing, the reading that faces the camera is the wrong one
            def turn(Rc):
                f = Rc @ np.array([0, 0, -1.0])
                return math.degrees(math.acos(np.clip(-f[2], -1, 1)))
            if not face_seen:
                ok = [c for c in cands if turn(c[0]) > 55]
                Rc, mir = ok[0] if len(ok) == 1 else min(cands, key=lambda c: turn(c[0]))
            else:
                Rc, mir = min(cands, key=lambda c: turn(c[0]))
        res = fit(Rc, mir)
        if res is None:
            return None
        return res[0], res[1], 0.0

    def _solve_shoulders(self, pose_kp, world, dt):
        """Head pose from the torso when the head itself is not visible."""
        need = ("shoulder_l", "shoulder_r")
        if not all(k in world and k in pose_kp for k in need):
            return None
        if min(pose_kp[k][1] for k in need) < 0.4:
            return None
        wl, wr = world["shoulder_l"] * 100, world["shoulder_r"] * 100
        X = wl - wr
        if np.linalg.norm(X) < 5:
            return None
        X /= np.linalg.norm(X)
        sh_mid = (wl + wr) / 2
        hips = all(k in world and k in pose_kp for k in ("hip_l", "hip_r"))
        D = ((world["hip_l"] + world["hip_r"]) * 50 - sh_mid) if hips else np.array([0, 1.0, 0])
        Y = D - (D @ X) * X
        if np.linalg.norm(Y) < 1e-6:
            return None
        Y /= np.linalg.norm(Y)
        Z = np.cross(X, Y)
        R = np.column_stack([X, Y, Z])
        cands = [R, R @ RY180]
        if self.raw_rvec is not None:
            pred = rot_apply(self.vel_r * dt, self.raw_rvec)
            R = min(cands, key=lambda c: rot_angle_between(pred, cv2.Rodrigues(c)[0]))
        # 2D head centre above the shoulders along the torso direction
        p_l, p_r = pose_kp["shoulder_l"][0], pose_kp["shoulder_r"][0]
        sh2 = (p_l + p_r) / 2
        if hips:
            hip2 = (pose_kp["hip_l"][0] + pose_kp["hip_r"][0]) / 2
            up2 = sh2 - hip2
            torso_cm = np.linalg.norm((D)[:2])
            torso_px = np.linalg.norm(up2)
        else:
            up2 = np.array([0.0, -1.0]) * np.linalg.norm(p_l - p_r) * 1.4
            torso_cm = torso_px = 0
        k_up, k_side = (self.learn.body_offset() if self.learn is not None else (0.48, 0.0))
        side2 = np.array([-up2[1], up2[0]])
        head2 = sh2 + up2 * k_up + side2 * k_side
        sw_cm = np.linalg.norm((wl - wr)[:2])
        sw_px = np.linalg.norm(p_l - p_r)
        if sw_cm > 14 and sw_px > 8:
            z = self.K[0, 0] * sw_cm / sw_px
        elif torso_cm > 15 and torso_px > 8:
            z = self.K[0, 0] * torso_cm / torso_px
        else:
            z = float(self.raw_tvec[2]) if self.raw_tvec is not None else 80.0
        if not (15 < z < 500):
            return None
        tv = np.array([(head2[0] - self.K[0, 2]) * z / self.K[0, 0], (head2[1] - self.K[1, 2]) * z / self.K[1, 1], z])
        return cv2.Rodrigues(R)[0].reshape(3), tv, 0.0

    def _accept(self, rv, tv, t):
        """Reject sudden flips (PnP ambiguity) unless they persist for a few frames."""
        if self.raw_rvec is not None and self.last_good_t is not None and t - self.last_good_t < 0.5:
            if rot_angle_between(self.raw_rvec, rv) > 55:
                self.rejects += 1
                if self.rejects < 8:
                    return False
        self.rejects = 0
        return True

    def update_from_keypoints(self, face_kp, face_pts, pose_kp, t, gray=None, size=None, pose_world=None):
        """Fuse detections into one head pose. Usable without MediaPipe (tests)."""
        if self.K is None and size is not None:
            self.K = camera_matrix(*size)
        dt = 1 / 30 if self.last_time is None else max(1e-3, t - self.last_time)
        self.last_time = t
        source, solved, kp_used = None, None, None

        # 1) face mesh (+ visible ears from the body model)
        if face_kp is not None:
            kp = dict(face_kp)
            if pose_kp:
                for ear in ("ear_l", "ear_r"):
                    if ear in pose_kp and pose_kp[ear][1] > 0.75:
                        kp[ear] = pose_kp[ear][0]
            solved = self._solve(kp, use_guess=True) or self._solve(face_kp, use_guess=False)
            if solved:
                source, kp_used = "face", kp

        # 2) body (profile, looking away, back to the camera)
        if solved is None and pose_kp:
            kp = {k: v[0] for k, v in pose_kp.items() if k in MODEL and v[1] > 0.6}
            W_, H_ = (self.K[0, 2] * 2, self.K[1, 2] * 2)
            head_in = [k for k in POSE_IDX if k in pose_kp
                       and -0.03 * W_ <= pose_kp[k][0][0] <= 1.03 * W_ and -0.03 * H_ <= pose_kp[k][0][1] <= 1.03 * H_]
            if pose_world and len(head_in) >= 3:
                solved = self._solve_body3d(pose_kp, pose_world, dt, face_seen=face_kp is not None)
                kp = {k: v[0] for k, v in pose_kp.items() if k in MODEL}
            if solved is None and pose_world:
                # head out of the picture / hidden: work it out from shoulders + hips
                solved = self._solve_shoulders(pose_kp, pose_world, dt)
                if solved:
                    kp = {k: v[0] for k, v in pose_kp.items() if k in BODY_IDX}
            if solved is None and not pose_world and len(kp) >= 5:
                solved = self._solve(kp, use_guess=True)
            if solved:
                source, kp_used = "body", kp
            elif len(kp) >= 1 and self.raw_tvec is not None:
                # too few points for full 3D: slide the previous pose so its
                # projected points line up with what we still see
                self._shift_to(kp)
                source, kp_used = "body", kp
                self.last_good_t = t

        if solved is not None:
            rv, tv, _ = solved
            if self._accept(rv, tv, t):
                if self.raw_tvec is not None:
                    self.vel_t = 0.6 * self.vel_t + 0.4 * (tv - self.raw_tvec) / dt
                    self.vel_r = 0.6 * self.vel_r + 0.4 * rot_delta(self.raw_rvec, rv) / dt
                self.raw_rvec, self.raw_tvec = rv, tv
            else:
                # we still see the head - keep rotation, follow its position
                self._shift_to(kp_used)
            self.last_good_t = t

        # 3) optical flow / 4) hold + predict
        if source is None:
            moved = self._flow(gray) if gray is not None else False
            if moved:
                source = "flow"
                self.last_good_t = t if self.last_good_t is None else self.last_good_t
            elif self.raw_tvec is not None:
                source = "hold"
                since = t - (self.last_good_t or t)
                decay = max(0.0, 1.0 - since / max(self.hold_seconds, 0.1))
                self.raw_tvec = self.raw_tvec + self.vel_t * dt * decay
                self.raw_rvec = rot_apply(self.vel_r * dt * decay * 0.5, self.raw_rvec)
                self.vel_t *= 0.85
                self.vel_r *= 0.85

        st = self.state
        st.K = self.K
        if self.raw_tvec is None:
            st.ok, st.alpha, st.source, st.locked = False, 0.0, "none", False
            self.prev_gray = gray
            return st

        # alpha: 1 while tracked, fade after hold time
        since = t - (self.last_good_t or t)
        if source in ("face", "body"):
            target_alpha = 1.0
        elif source == "flow" and since < self.hold_seconds * 2:
            target_alpha = 1.0
        elif since < self.hold_seconds:
            target_alpha = 1.0
        else:
            target_alpha = 0.0
        if target_alpha >= st.alpha:
            st.alpha = target_alpha          # appear instantly - never a half-visible frame
        else:
            st.alpha = st.alpha + (target_alpha - st.alpha) * min(1.0, dt * 4)
        locked = source in ("face", "body")
        if locked and self._unlocked_since is not None and t - self._unlocked_since > 0.12:
            # coming back after a gap: jump straight to the new position (no smoothing lag)
            self.f_t.reset()
            self.f_q.reset()
            self.f_face.reset()
            self.prev_q = None
        self._unlocked_since = None if locked else (self._unlocked_since if self._unlocked_since is not None else t)
        st.locked = locked
        if st.alpha < 0.02 and target_alpha == 0.0:
            self.raw_tvec = None
            self.raw_rvec = None
            st.ok, st.source, st.locked = False, "none", False
            for f in (self.f_t, self.f_q, self.f_face):
                f.reset()
            self.prev_gray = gray
            return st

        # smoothing (quaternion keeps rotations continuous)
        q = rvec_to_quat(self.raw_rvec)
        if self.prev_q is not None and np.dot(q, self.prev_q) < 0:
            q = -q
        self.prev_q = q
        qs = self.f_q(q, t)
        st.rvec = quat_to_rvec(qs)
        st.tvec = self.f_t(self.raw_tvec, t)
        st.ok = True
        st.source = source or "hold"
        st.keypoints = kp_used
        if face_pts is not None and source == "face":
            fp3 = np.asarray(face_pts, dtype=np.float64)
            if fp3.shape[1] == 2:
                fp3 = np.hstack([fp3, np.zeros((len(fp3), 1))])
            st.face_expr = fp3            # expressions need fast eyelids, not extra smoothing
            sm = self.f_face(fp3, t)
            st.face_pts, st.face_pts3 = sm[:, :2], sm
        else:
            st.face_pts = st.face_pts3 = st.face_expr = None
        st.blend = getattr(self, "_last_blend", None) if source == "face" else None
        st.body = pose_world
        if pose_world and getattr(self, "want_body", False) and size is not None:
            # avatars: rebuild the whole body from 2D + learned bone lengths
            bones = self.learn.profile.bones if self.learn is not None else {}
            if not hasattr(self, "body_solver") or self.body_solver.fixed != bones:
                from .body import BodySolver
                self.body_solver = BodySolver(bones)
            st.body_raw = pose_world
            try:
                st.body = self.body_solver.update(pose_kp or {}, pose_world, t, size)
            except Exception:
                st.body = pose_world
        st.pose_all = getattr(self, "_pose_all", None) if pose_kp else None
        if st.ok:
            ay = abs(st.yaw_deg)
            st.facing = "front" if ay < 55 else ("side" if ay < 125 else "back")
        st.face_all = None if face_pts is None else np.asarray(face_pts)[:, :2]
        hands = getattr(self, "_last_hands", None)
        if hands is not None:
            now = t
            self._hand_hold = getattr(self, "_hand_hold", {})
            for k, v in hands.items():
                self._hand_hold[k] = (now, v)
            st.hands = {k: v for k, (tt, v) in self._hand_hold.items() if now - tt < 0.35}
        else:
            st.hands = None
        if self.learn is not None:
            self.learn.observe(st, pose_kp, pose_world, self.K)
        if st.face_pts is None:
            self.f_face.reset()

        # refresh flow points from the current head region
        if gray is not None and source in ("face", "body"):
            self._seed_flow(gray, st)
        self.prev_gray = gray
        return st

    def _shift_to(self, kp):
        keys = [k for k in kp if k in MODEL]
        if not keys:
            return
        obj = np.array([MODEL[k] for k in keys])
        proj, _ = cv2.projectPoints(obj, self.raw_rvec.reshape(3, 1), self.raw_tvec.reshape(3, 1), self.K, None)
        d = np.array([kp[k] for k in keys]).mean(axis=0) - proj.reshape(-1, 2).mean(axis=0)
        z = self.raw_tvec[2]
        self.raw_tvec = self.raw_tvec + np.array([d[0] * z / self.K[0, 0], d[1] * z / self.K[1, 1], 0.0])

    # ---------------------------------------------------------------- optical flow
    def _head_rect(self, st, w, h):
        corners = []
        for x in (-8, 8):
            for y in (-11, 9):
                for z in (-10, 4):
                    corners.append((x, y, z))
        p = st.project(corners) if st.K is not None else None
        if p is None:
            return None
        x0, y0 = np.clip(p.min(axis=0), 0, [w - 1, h - 1]).astype(int)
        x1, y1 = np.clip(p.max(axis=0), 0, [w - 1, h - 1]).astype(int)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        return x0, y0, x1, y1

    def _seed_flow(self, gray, st):
        h, w = gray.shape[:2]
        r = self._head_rect(st, w, h)
        if r is None:
            self.flow_pts = None
            return
        x0, y0, x1, y1 = r
        mask = np.zeros_like(gray)
        mask[y0:y1, x0:x1] = 255
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=60, qualityLevel=0.01, minDistance=6, mask=mask)
        self.flow_pts = pts

    def _flow(self, gray):
        if self.prev_gray is None or self.flow_pts is None or self.raw_tvec is None or len(self.flow_pts) < 6:
            return False
        nxt, stt, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.flow_pts, None,
                                               winSize=(21, 21), maxLevel=3)
        good_old = self.flow_pts[stt.reshape(-1) == 1]
        good_new = nxt[stt.reshape(-1) == 1]
        if len(good_new) < 6:
            self.flow_pts = None
            return False
        M, inl = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None:
            return False
        scale = math.hypot(M[0, 0], M[1, 0])
        roll = math.atan2(M[1, 0], M[0, 0])
        if not (0.8 < scale < 1.25):
            return False
        # move the head centre the same way the tracked patch moved
        c = self.raw_tvec
        cx = self.K[0, 0] * c[0] / c[2] + self.K[0, 2]
        cy = self.K[1, 1] * c[1] / c[2] + self.K[1, 2]
        nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        z = c[2] / scale
        self.raw_tvec = np.array([(nx - self.K[0, 2]) * z / self.K[0, 0], (ny - self.K[1, 2]) * z / self.K[1, 1], z])
        R, _ = cv2.Rodrigues(self.raw_rvec.reshape(3, 1))
        Rz = cv2.Rodrigues(np.array([[0.0], [0.0], [roll]]))[0]
        self.raw_rvec = cv2.Rodrigues(Rz @ R)[0].reshape(3)
        self.flow_pts = good_new.reshape(-1, 1, 2)
        return True
