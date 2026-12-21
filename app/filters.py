"""Filter engine: every filter is drawn in 3D head space, so it turns with the head.

Filter types (filter.json "type"):
  glitch_censor  blocky censor band across the eyes, eye cut-outs, glitch lines
  pixelate       mosaic over face / whole head
  blur           blur over face / whole head
  noise          TV static over face / whole head
  visor          glowing band over the eyes
  image          your PNG pinned to the face (flat, or wrapped around the head)
  bg_blur        blur everything behind you
  bg_color       replace the background with a colour (+ optional scanlines / grid)
  bg_image       replace the background with your picture
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
import uuid
import zipfile
from dataclasses import dataclass, field

import cv2
import numpy as np

from .tracker import MODEL, EYE_L_CONTOUR, EYE_R_CONTOUR, HeadState

# Head surface (elliptic cylinder around the head, cm)
HEAD_A = 8.4    # half width
HEAD_B = 10.4   # half depth (front of the face)

ANCHORS = {
    "eyes": (0.0, -3.1, 0.0),
    "face": (0.0, 0.5, 0.0),
    "forehead": (0.0, -7.2, 0.0),
    "mouth": (0.0, 3.8, 0.0),
    "chin": (0.0, 7.0, 0.0),
}

# UI schema: (key, label_key, kind, min, max)
TYPE_PARAMS = {
    "glitch_censor": [
        ("intensity", "p_glitch", "float", 0.0, 1.0),
        ("height", "p_height", "float", 0.5, 2.0),
        ("width", "p_width", "float", 0.5, 1.3),
        ("offset_y", "p_offset_y", "float", -4.0, 4.0),
        ("eyes", "p_eyes", "bool", 0, 1),
        ("nose", "p_nose", "bool", 0, 1),
        ("color", "p_color", "color", 0, 0),
    ],
    "pixelate": [
        ("strength", "p_strength", "float", 0.0, 1.0),
        ("area", "p_area", "choice:face,head", 0, 0),
    ],
    "blur": [
        ("strength", "p_strength", "float", 0.0, 1.0),
        ("area", "p_area", "choice:face,head", 0, 0),
    ],
    "noise": [
        ("strength", "p_strength", "float", 0.0, 1.0),
        ("area", "p_area", "choice:face,head", 0, 0),
    ],
    "visor": [
        ("height", "p_height", "float", 0.5, 2.0),
        ("glow", "p_glow", "float", 0.0, 1.0),
        ("color", "p_color", "color", 0, 0),
    ],
    "void": [
        ("area", "p_area", "choice:face,head", 0, 0),
        ("eye_glow", "p_eye_glow", "float", 0.0, 1.0),
        ("color", "p_color", "color", 0, 0),
    ],
    "colormap": [
        ("palette", "p_palette", "choice:thermal,night,ocean,pink", 0, 0),
        ("area", "p_area", "choice:face,head", 0, 0),
    ],
    "vhs": [
        ("strength", "p_strength", "float", 0.0, 1.0),
    ],
    "stickers": [
        ("size", "p_size", "float", 0.4, 2.0),
    ],
    "model3d": [
        ("anchor", "p_anchor", "choice:head_top,forehead,eyes,nose,mouth,chin", 0, 0),
        ("size", "p_size", "float", 0.2, 3.0),
        ("offset_y", "p_offset_y", "float", -12.0, 12.0),
        ("offset_z", "p_offset_z", "float", -8.0, 8.0),
        ("rot_x", "p_tilt", "float", -90.0, 90.0),
        ("occlude", "p_occlude", "bool", 0, 1),
    ],
    "avatar": [
        ("framing", "p_framing", "choice:auto,bust,full", 0, 0),
        ("background", "p_background", "choice:scene3d,blur,room,image,color,green", 0, 0),
        ("scene", "p_scene", "choice:neon,studio,sunset,space,city", 0, 0),
        ("bg_file", "p_bg_file", "file", 0, 0),
        ("bg_color", "p_color", "color", 0, 0),
        ("follow", "p_follow", "bool", 0, 1),
        ("size", "p_size", "float", 0.5, 2.0),
    ],
    "bg_blur": [
        ("strength", "p_strength", "float", 0.0, 1.0),
    ],
    "bg_color": [
        ("color", "p_color", "color", 0, 0),
        ("grid", "p_grid", "bool", 0, 1),
        ("edge_glow", "p_edge_glow", "float", 0.0, 1.0),
    ],
    "bg_image": [
        ("dim", "p_dim", "float", 0.0, 1.0),
    ],
    "image": [
        ("size", "p_size", "float", 0.3, 2.5),
        ("offset_y", "p_offset_y", "float", -8.0, 8.0),
        ("anchor", "p_anchor", "choice:eyes,face,forehead,mouth,chin", 0, 0),
        ("wrap", "p_wrap", "bool", 0, 1),
        ("around", "p_around", "float", 0.0, 170.0),
    ],
}

DEFAULT_PARAMS = {
    "glitch_censor": {"intensity": 0.55, "height": 1.0, "width": 1.0, "offset_y": 0.0, "eyes": True, "nose": True, "color": "#050505", "seed": 7},
    "pixelate": {"strength": 0.6, "area": "face"},
    "blur": {"strength": 0.7, "area": "face"},
    "noise": {"strength": 0.8, "area": "face"},
    "visor": {"height": 1.0, "glow": 0.7, "color": "#18f0ff"},
    "void": {"area": "head", "eye_glow": 0.8, "color": "#ff2240"},
    "colormap": {"palette": "thermal", "area": "head"},
    "vhs": {"strength": 0.6},
    "stickers": {"size": 1.0},
    "model3d": {"model": "model.glb", "anchor": "head_top", "size": 1.0, "offset_y": 0.0, "offset_z": 0.0,
                "rot_x": 0.0, "occlude": True},
    "avatar": {"framing": "auto", "model": "model.vrm", "background": "scene3d", "scene": "neon", "bg_file": "", "bg_color": "#1b1530", "follow": True, "size": 1.0},
    "bg_blur": {"strength": 0.7},
    "bg_color": {"color": "#0b0d1a", "grid": True, "edge_glow": 0.6, "glow_color": "#ff2bd6"},
    "bg_image": {"dim": 0.0},
    "image": {"size": 1.0, "offset_y": 0.0, "anchor": "eyes", "wrap": True, "around": 0.0},
}


def hex_to_bgr(h):
    h = (h or "#000000").lstrip("#")
    if len(h) != 6:
        return (0, 0, 0)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# ----------------------------------------------------------------------------
# Filter definitions + library on disk
# ----------------------------------------------------------------------------
@dataclass
class FilterDef:
    id: str
    name: str
    type: str
    path: str
    author: str = ""
    tags: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    image: str | None = None
    builtin: bool = False
    parts: list = field(default_factory=list)
    _img_cache: np.ndarray | None = None

    def full_params(self):
        p = dict(DEFAULT_PARAMS.get(self.type, {}))
        p.update(self.params or {})
        return p

    def load_image(self):
        if self._img_cache is None and self.image:
            fp = os.path.join(self.path, self.image)
            img = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
                elif img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                # keep memory sane
                m = max(img.shape[:2])
                if m > 1024:
                    s = 1024 / m
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            self._img_cache = img
        return self._img_cache

    def to_json(self):
        d = {"id": self.id, "name": self.name, "type": self.type, "author": self.author,
             "tags": self.tags, "params": self.params}
        if self.image:
            d["image"] = self.image
        if self.parts:
            d["parts"] = self.parts
        return d


def load_filter_dir(path, builtin=False):
    fp = os.path.join(path, "filter.json")
    with open(fp, "r", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("type") not in TYPE_PARAMS:
        raise ValueError(f"Unknown filter type: {d.get('type')}")
    return FilterDef(
        id=d.get("id") or os.path.basename(path), name=d.get("name") or os.path.basename(path),
        type=d["type"], path=path, author=d.get("author", ""), tags=list(d.get("tags", [])),
        params=d.get("params", {}), image=d.get("image"), builtin=builtin, parts=list(d.get("parts", [])),
    )


class Library:
    def __init__(self, builtin_dir, user_dir):
        self.builtin_dir = builtin_dir
        self.user_dir = user_dir
        os.makedirs(user_dir, exist_ok=True)
        self.filters: list[FilterDef] = []
        self.reload()

    def reload(self):
        out = []
        for base, builtin in ((self.builtin_dir, True), (self.user_dir, False)):
            if not os.path.isdir(base):
                continue
            for name in sorted(os.listdir(base)):
                p = os.path.join(base, name)
                if os.path.isfile(os.path.join(p, "filter.json")):
                    try:
                        out.append(load_filter_dir(p, builtin))
                    except Exception as e:  # broken filter shouldn't kill the app
                        print("Skipping filter", p, e)
        self.filters = out

    def get(self, fid):
        for f in self.filters:
            if f.id == fid:
                return f
        return None

    def _new_dir(self, base_name):
        safe = "".join(c for c in base_name if c.isalnum() or c in "-_ ").strip() or "filter"
        d = os.path.join(self.user_dir, f"{safe}-{uuid.uuid4().hex[:6]}")
        os.makedirs(d)
        return d

    def add_from_image(self, image_path, name=None):
        name = name or os.path.splitext(os.path.basename(image_path))[0]
        d = self._new_dir(name)
        ext = os.path.splitext(image_path)[1].lower() or ".png"
        shutil.copy(image_path, os.path.join(d, "overlay" + ext))
        fdef = FilterDef(id="user-" + uuid.uuid4().hex[:8], name=name, type="image", path=d,
                         author="You", tags=["mine"], params=dict(DEFAULT_PARAMS["image"]),
                         image="overlay" + ext)
        self.save(fdef)
        self.reload()
        return self.get(fdef.id)

    def add_avatar(self, vrm_path, name=None):
        from .avatar import VRM
        VRM(vrm_path)  # validates (raises on a broken file)
        name = name or os.path.splitext(os.path.basename(vrm_path))[0]
        d = self._new_dir(name)
        shutil.copy(vrm_path, os.path.join(d, "model.vrm"))
        fdef = FilterDef(id="user-" + uuid.uuid4().hex[:8], name=name, type="avatar", path=d, author="You",
                         tags=["mine", "avatar"], params=dict(DEFAULT_PARAMS["avatar"]))
        self.save(fdef)
        self.reload()
        return self.get(fdef.id)

    def add_model3d(self, glb_path, name=None):
        from .avatar import VRM
        VRM(glb_path, allow_plain=True)  # validates
        name = name or os.path.splitext(os.path.basename(glb_path))[0]
        d = self._new_dir(name)
        shutil.copy(glb_path, os.path.join(d, "model.glb"))
        fdef = FilterDef(id="user-" + uuid.uuid4().hex[:8], name=name, type="model3d", path=d, author="You",
                         tags=["mine", "3d"], params=dict(DEFAULT_PARAMS["model3d"]))
        self.save(fdef)
        self.reload()
        return self.get(fdef.id)

    def import_package(self, pkg_path):
        """Import a .veil / .zip package (folder with filter.json inside)."""
        d = self._new_dir(os.path.splitext(os.path.basename(pkg_path))[0])
        with zipfile.ZipFile(pkg_path) as z:
            for m in z.infolist():
                target = os.path.normpath(os.path.join(d, m.filename))
                if not target.startswith(os.path.normpath(d)):
                    raise ValueError("Unsafe path in package")
            z.extractall(d)
        if not os.path.isfile(os.path.join(d, "filter.json")):
            subs = [s for s in os.listdir(d) if os.path.isfile(os.path.join(d, s, "filter.json"))]
            if len(subs) == 1:
                inner = os.path.join(d, subs[0])
                for item in os.listdir(inner):
                    shutil.move(os.path.join(inner, item), d)
                os.rmdir(inner)
        f = load_filter_dir(d)
        if self.get(f.id):
            f.id = f.id + "-" + uuid.uuid4().hex[:4]
        f.tags = list(set(f.tags) | {"mine"})
        self.save(f)
        self.reload()
        return self.get(f.id)

    def export_package(self, fdef, out_path):
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(fdef.path):
                for fn in files:
                    full = os.path.join(root, fn)
                    z.write(full, os.path.relpath(full, fdef.path))

    def duplicate(self, fdef, params):
        d = self._new_dir(fdef.name)
        if fdef.image:
            shutil.copy(os.path.join(fdef.path, fdef.image), os.path.join(d, fdef.image))
        for fn in os.listdir(fdef.path):
            if fn != "filter.json" and os.path.isfile(os.path.join(fdef.path, fn)):
                shutil.copy(os.path.join(fdef.path, fn), os.path.join(d, fn))
        nf = FilterDef(id="user-" + uuid.uuid4().hex[:8], name=fdef.name + " (mine)", type=fdef.type,
                       path=d, author="You", tags=list(set(fdef.tags) | {"mine"}), params=dict(params),
                       image=fdef.image, parts=list(fdef.parts))
        self.save(nf)
        self.reload()
        return self.get(nf.id)

    def save(self, fdef):
        with open(os.path.join(fdef.path, "filter.json"), "w", encoding="utf-8") as f:
            json.dump(fdef.to_json(), f, indent=2, ensure_ascii=False)

    def delete(self, fdef):
        if fdef.builtin:
            return False
        shutil.rmtree(fdef.path, ignore_errors=True)
        self.reload()
        return True


@dataclass
class Layer:
    fdef: FilterDef
    params: dict
    opacity: float = 1.0
    enabled: bool = True
    uid: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
NOSE_IDX = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 129, 358, 49, 279,
            115, 344, 217, 437, 236, 456, 198, 420]


def nose_poly(st, grow=1.3):
    """Convex outline of the nose in pixels (generous, works for big noses)."""
    if st.face_pts is not None:
        p = st.face_pts[NOSE_IDX]
    else:
        if facing(st, np.array([[0, -1.5, -10.0]]), np.array([[0, 0, -1.0]]))[0] < -0.2:
            return None
        model = [(0, -3.6, -9.6), (-1.6, -2.4, -9.0), (1.6, -2.4, -9.0), (-2.4, 0.6, -8.8), (2.4, 0.6, -8.8),
                 (0, 0.4, -12.2), (-1.2, 1.4, -10.6), (1.2, 1.4, -10.6), (0, 1.6, -10.0)]
        p = st.project(model)
    c = p.mean(axis=0)
    p = c + (p - c) * grow
    return cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)


def surface_point(theta, y, a=HEAD_A, b=HEAD_B):
    """Point on the head cylinder. theta=0 faces the camera when the head does."""
    return np.array([a * math.sin(theta), y, -b * math.cos(theta)])


_sp = surface_point


def surface_normal(theta, a=HEAD_A, b=HEAD_B):
    n = np.array([math.sin(theta) / a, 0.0, -math.cos(theta) / b])
    return n / np.linalg.norm(n)


def facing(st: HeadState, pts_head, normals_head):
    """Cosine between surface normal and direction to the camera (>0 = visible)."""
    pc = st.to_camera(pts_head)
    nc = st.rotate(normals_head)
    view = -pc / np.linalg.norm(pc, axis=1, keepdims=True)
    return np.sum(nc * view, axis=1)


FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def region_mask(st: HeadState, shape, area="face"):
    """Filled mask of the face (or whole head) as seen from the camera.
    Uses the real face outline when the face mesh is visible (follows jaw,
    cheeks, expressions), the 3D head shape otherwise."""
    h, w = shape[:2]
    if st.face_pts is not None:
        oval = st.face_pts[FACE_OVAL].astype(np.float64)
        c = st.face_pts[[1, 168]].mean(axis=0)
        v = oval - c
        if area == "head":
            up = v[:, 1] < 0
            v = v * np.where(up, 1.55, 1.12)[:, None]
            v[:, 0] *= 1.12
        else:
            v = v * 1.06
        mask = np.zeros((h, w), np.uint8)
        pts = (c + v).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA)
        if area == "head":
            mask = cv2.max(mask, _head_mask(st, shape))
        return mask
    if area == "head":
        return _head_mask(st, shape)
    return _shape_mask(st, shape, area)


def _head_mask(st, shape):
    return _shape_mask(st, shape, "head")


def _shape_mask(st, shape, area):
    h, w = shape[:2]
    if area == "head":
        thetas = np.radians(np.arange(-180, 181, 12))
        ys = np.linspace(-12.5, 10.5, 11)
    else:
        thetas = np.radians(np.arange(-80, 81, 10))
        ys = np.linspace(-8.5, 9.0, 9)
    pts = []
    for y in ys:
        k = math.sqrt(max(0.05, 1 - (y / 12.5) ** 2)) if area == "head" else math.sqrt(max(0.25, 1 - (y / 11.5) ** 2))
        for th in thetas:
            p = surface_point(th, y, HEAD_A * k, (HEAD_B - 0.5) * k)
            pts.append(p)
    pts = np.array(pts)
    if area != "head":
        n = np.array([surface_normal(th) for _ in ys for th in thetas])
        vis = facing(st, pts, n) > -0.15
        pts = pts[vis]
    mask = np.zeros((h, w), np.uint8)
    if len(pts) < 3:
        return mask
    p2 = st.project(pts)
    p2 = p2[np.isfinite(p2).all(axis=1)]
    if len(p2) < 3:
        return mask
    hull = cv2.convexHull(p2.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(mask, hull, 255, lineType=cv2.LINE_AA)
    return mask


def roi_of(mask, pad=0):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    h, w = mask.shape[:2]
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + 1 + pad), min(h, ys.max() + 1 + pad))


def blend_mask(dst, src, mask, alpha):
    """dst = dst*(1-a*m) + src*(a*m), only inside the mask's bounding box."""
    r = roi_of(mask)
    if r is None or alpha <= 0:
        return
    x0, y0, x1, y1 = r
    m = (mask[y0:y1, x0:x1].astype(np.float32) * (alpha / 255.0))[..., None]
    d = dst[y0:y1, x0:x1].astype(np.float32)
    s = src[y0:y1, x0:x1].astype(np.float32) if src.shape[:2] == dst.shape[:2] else src.astype(np.float32)
    dst[y0:y1, x0:x1] = (d * (1 - m) + s * m).astype(np.uint8)


def blend_color(dst, color_bgr, mask, alpha, scanlines=False):
    """Paint a flat colour through a mask (only touches the mask's bounding box)."""
    r = roi_of(mask)
    if r is None or alpha <= 0:
        return
    x0, y0, x1, y1 = r
    m = (mask[y0:y1, x0:x1].astype(np.float32) * (alpha / 255.0))[..., None]
    c = np.empty((y1 - y0, x1 - x0, 3), np.float32)
    c[:] = color_bgr
    if scanlines:
        c[(3 - y0 % 3) % 3::3] += 14
    d = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = np.clip(d * (1 - m) + c * m, 0, 255).astype(np.uint8)


def eye_polys(st: HeadState, scale=1.35):
    """Eye cut-out polygons in pixels (real eye contours when the face mesh is valid)."""
    polys = []
    if st.face_pts is not None:
        for idx in (EYE_R_CONTOUR, EYE_L_CONTOUR):
            p = st.face_pts[idx]
            c = p.mean(axis=0)
            p = c + (p - c) * np.array([scale * 1.08, scale * 1.6])
            polys.append(p)
        return polys
    for key, side in (("eye_r", -1), ("eye_l", 1)):
        ex, ey, ez = MODEL[key]
        normal = np.array([0.35 * side, 0, -1.0])
        normal /= np.linalg.norm(normal)
        if facing(st, np.array([[ex, ey, ez]]), normal[None])[0] < 0.15:
            continue
        pts = []
        for a in np.linspace(0, 2 * math.pi, 18, endpoint=False):
            s = math.sin(a)
            pts.append((ex + 1.7 * math.cos(a), ey + 0.75 * s * abs(s) ** 0.35, ez - 0.4))
        polys.append(st.project(pts))
    return polys


# ----------------------------------------------------------------------------
# Renderer
# ----------------------------------------------------------------------------
BG_TYPES = ("bg_blur", "bg_color", "bg_image")
FRAME_TYPES = ("vhs", "avatar")          # whole-picture effects, drawn even without a head


def needs_segmentation(layers):
    return any(L.enabled and (L.fdef.type in BG_TYPES or
                              (L.fdef.type == "avatar" and L.params.get("background") == "room")) for L in layers)


def has_avatar(layers):
    return any(L.enabled and L.fdef.type == "avatar" for L in layers)


class Renderer:
    def __init__(self):
        self.t0 = time.monotonic()
        self.learn = None          # set by the engine (personal face template)
        self._mesh = None
        self._mesh_failed = False
        self._avatars = {}

    def render(self, frame, st: HeadState, layers: list[Layer]):
        out = frame.copy()
        t = time.monotonic() - self.t0
        for L in layers:
            if not L.enabled or L.opacity <= 0:
                continue
            if L.fdef.type in FRAME_TYPES:
                a = float(L.opacity)
            elif L.fdef.type in BG_TYPES:
                a = float(L.opacity)
                if st.seg is None:
                    continue
            else:
                if not st.ok or st.alpha <= 0.01:
                    continue
                a = float(L.opacity) * st.alpha
            try:
                fn = getattr(self, "_r_" + L.fdef.type)
                fn(out, st, L.params, a, t, L)
            except Exception as e:  # a bad custom filter must not freeze the camera
                print("Filter error", L.fdef.name, e)
        return out

    # -------------------------------------------------------- glitch censor
    def _censor_mask(self, st, shape, p, t):
        h, w = shape[:2]
        rng = np.random.default_rng(int(p.get("seed", 7)))
        height = float(p.get("height", 1.0))
        width = float(p.get("width", 1.0))
        oy = float(p.get("offset_y", 0.0))
        y_mid = -3.0 + oy
        half = 2.6 * height
        th_max = math.radians(100 * width)
        ncol = 18
        step_y = 1.2
        thetas = np.linspace(-th_max, th_max, ncol + 1)
        # stable irregular top/bottom edges (blocky like a broken censor bar)
        tops = y_mid - half - step_y * rng.integers(0, 3, ncol) * (rng.random(ncol) < 0.45)
        bots = y_mid + half + step_y * rng.integers(0, 3, ncol) * (rng.random(ncol) < 0.4)
        # a few tall "towers" on top
        for _ in range(2):
            c = int(rng.integers(ncol // 4, ncol - ncol // 4))
            wcol = int(rng.integers(2, 4))
            tops[c:c + wcol] -= step_y * rng.integers(1, 3)
        # glitch: occasionally a column jumps for a moment
        inten = float(p.get("intensity", 0.5))
        tick = int(t * (6 + 18 * inten))
        g = np.random.default_rng(tick)
        if inten > 0:
            jump = g.random(ncol) < 0.12 * inten
            tops = tops - jump * step_y * g.integers(1, 3, ncol)
            jump2 = g.random(ncol) < 0.10 * inten
            bots = bots + jump2 * step_y * g.integers(1, 2, ncol)

        mask = np.zeros((h, w), np.uint8)
        mids = (thetas[:-1] + thetas[1:]) / 2

        def surface_point(th, y):
            # wider than the head and with a bulge in front, so a nose
            # (any size) stays behind the bar when you turn
            return _sp(th, y, HEAD_A + 0.4, HEAD_B + 0.7 + 2.0 * math.exp(-(th / 0.45) ** 2))
        pts = np.array([surface_point(m, y_mid) for m in mids])
        nrm = np.array([surface_normal(m) for m in mids])
        vis = facing(st, pts, nrm)
        for i in range(ncol):
            if vis[i] < -0.05:
                continue
            a0, a1 = thetas[i], thetas[i + 1]
            quad = [surface_point(a0, tops[i]), surface_point(a1, tops[i]),
                    surface_point(a1, bots[i]), surface_point(a0, bots[i])]
            q2 = st.project(quad)
            if not np.isfinite(q2).all():
                continue
            # slight overlap avoids hairline gaps between blocks
            c = q2.mean(axis=0)
            q2 = c + (q2 - c) * 1.04
            cv2.fillConvexPoly(mask, np.round(q2).astype(np.int32), 255, lineType=cv2.LINE_8)
        if p.get("nose", True):
            poly = nose_poly(st)
            if poly is not None:
                cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255, lineType=cv2.LINE_AA)
        if p.get("eyes", True):
            for poly in eye_polys(st):
                cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 0, lineType=cv2.LINE_AA)
        return mask

    def _r_glitch_censor(self, out, st, p, a, t, L):
        mask = self._censor_mask(st, out.shape, p, t)
        r = roi_of(mask, pad=4)
        if r is None:
            return
        # flat colour with faint CRT scanlines
        blend_color(out, hex_to_bgr(p.get("color", "#050505")), mask, a, scanlines=True)
        inten = float(p.get("intensity", 0.5))
        if inten <= 0:
            return
        x0, y0, x1, y1 = r
        bw, bh = x1 - x0, y1 - y0
        g = np.random.default_rng(int(t * (8 + 20 * inten)) + 991)
        n = int(1 + 5 * inten)
        ext = int(bw * 0.15)
        X0, X1 = max(0, x0 - ext), min(out.shape[1], x1 + ext)
        for _ in range(n):
            if g.random() > 0.35 + 0.6 * inten:
                continue
            sh = int(g.integers(2, max(3, int(bh * 0.12))))
            sy = int(g.integers(y0, max(y0 + 1, y1 - sh)))
            dx = int(g.integers(-1, 2) * g.integers(3, max(4, int(bw * 0.08 * inten) + 4)))
            if dx == 0:
                continue
            strip = out[sy:sy + sh, X0:X1]
            strip[:] = np.roll(strip, dx, axis=1)
            # colour fringe on the moved strip
            strip[..., 2] = np.roll(strip[..., 2], int(np.sign(dx) * 2), axis=1)

    # -------------------------------------------------------- region filters
    def _r_pixelate(self, out, st, p, a, t, L):
        mask = region_mask(st, out.shape, p.get("area", "face"))
        r = roi_of(mask, pad=2)
        if r is None:
            return
        x0, y0, x1, y1 = r
        roi = out[y0:y1, x0:x1]
        s = float(p.get("strength", 0.6))
        cells = int(max(3, 26 - 22 * s))
        small = cv2.resize(roi, (cells, max(2, int(cells * roi.shape[0] / max(1, roi.shape[1])))), interpolation=cv2.INTER_AREA)
        pix = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        full = out.copy()
        full[y0:y1, x0:x1] = pix
        blend_mask(out, full, mask, a)

    def _r_blur(self, out, st, p, a, t, L):
        mask = region_mask(st, out.shape, p.get("area", "face"))
        r = roi_of(mask, pad=2)
        if r is None:
            return
        x0, y0, x1, y1 = r
        roi = out[y0:y1, x0:x1]
        s = float(p.get("strength", 0.7))
        # blur at quarter size = cheap and strong
        q = cv2.resize(roi, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        k = int(3 + 28 * s) | 1
        q = cv2.GaussianBlur(q, (k, k), 0)
        bl = cv2.resize(q, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
        full = out.copy()
        full[y0:y1, x0:x1] = bl
        m = cv2.GaussianBlur(mask, (9, 9), 0)
        blend_mask(out, full, m, a)

    def _r_noise(self, out, st, p, a, t, L):
        mask = region_mask(st, out.shape, p.get("area", "face"))
        r = roi_of(mask, pad=2)
        if r is None:
            return
        x0, y0, x1, y1 = r
        hh, ww = y1 - y0, x1 - x0
        g = np.random.default_rng(int(t * 30))
        n = g.integers(0, 255, (max(1, hh // 3), max(1, ww // 3)), dtype=np.uint8)
        n = cv2.resize(n, (ww, hh), interpolation=cv2.INTER_NEAREST)
        noise = cv2.cvtColor(n, cv2.COLOR_GRAY2BGR)
        full = out.copy()
        full[y0:y1, x0:x1] = noise
        blend_mask(out, full, mask, a * float(p.get("strength", 0.8)))

    # -------------------------------------------------------- visor
    def _r_visor(self, out, st, p, a, t, L):
        hgt = float(p.get("height", 1.0))
        y0, y1 = -3.1 - 1.3 * hgt, -3.1 + 1.0 * hgt
        th = np.radians(np.linspace(-95, 95, 21))
        mask = np.zeros(out.shape[:2], np.uint8)
        for i in range(len(th) - 1):
            m = (th[i] + th[i + 1]) / 2
            if facing(st, surface_point(m, -3)[None], surface_normal(m)[None])[0] < -0.05:
                continue
            q = st.project([surface_point(th[i], y0), surface_point(th[i + 1], y0),
                            surface_point(th[i + 1], y1), surface_point(th[i], y1)])
            cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 255, lineType=cv2.LINE_AA)
        if roi_of(mask) is None:
            return
        col = hex_to_bgr(p.get("color", "#18f0ff"))
        blend_color(out, tuple(c * 0.35 for c in col), mask, a * 0.92)
        glow = float(p.get("glow", 0.7))
        if glow > 0:
            gx0, gy0, gx1, gy1 = roi_of(mask, pad=24)
            sub = mask[gy0:gy1, gx0:gx1]
            edge = cv2.morphologyEx(sub, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            small = cv2.resize(edge, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 2.5)
            g = cv2.resize(small, (sub.shape[1], sub.shape[0]))
            g = cv2.add(g, edge)
            glow_m = np.zeros_like(mask)
            glow_m[gy0:gy1, gx0:gx1] = np.clip(g.astype(np.float32) * (1.5 * glow), 0, 255).astype(np.uint8)
            blend_color(out, col, glow_m, a)
        # scan line moving across the visor
        r = roi_of(mask)
        x0, yy0, x1, yy1 = r
        sx = int(x0 + (x1 - x0) * ((t * 0.6) % 1.0))
        line = np.zeros_like(mask)
        cv2.line(line, (sx, yy0), (sx, yy1), 255, max(2, (x1 - x0) // 40))
        line = cv2.bitwise_and(line, mask)
        blend_color(out, col, line, a * 0.8)

    # -------------------------------------------------------- void / colormap / vhs
    def _r_void(self, out, st, p, a, t, L):
        """Faceless: the head becomes a dark shape with two glowing eyes."""
        mask = region_mask(st, out.shape, p.get("area", "head"))
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        blend_color(out, (8, 8, 10), mask, a)
        g = float(p.get("eye_glow", 0.8))
        if g <= 0:
            return
        col = hex_to_bgr(p.get("color", "#ff2240"))
        em = np.zeros(out.shape[:2], np.uint8)
        for key, side in (("eye_r", -1), ("eye_l", 1)):
            ex, ey, ez = MODEL[key]
            if facing(st, np.array([[ex, ey, ez]]), np.array([[0.35 * side, 0, -1.0]]))[0] < 0.1:
                continue
            poly = st.project([(ex + 1.5 * math.cos(q), ey + 0.45 * math.sin(q), ez - 1.0) for q in np.linspace(0, 6.28, 16)])
            cv2.fillPoly(em, [np.round(poly).astype(np.int32)], 255, cv2.LINE_AA)
        r = roi_of(em, pad=40)
        if r is None:
            return
        x0, y0, x1, y1 = r
        sub = em[y0:y1, x0:x1]
        glow = cv2.GaussianBlur(sub, (0, 0), 6)
        glow = cv2.max(glow, sub)
        gm = np.zeros_like(em)
        gm[y0:y1, x0:x1] = np.clip(glow.astype(np.float32) * (1.2 * g + 0.3), 0, 255).astype(np.uint8)
        gm = cv2.bitwise_and(gm, mask)
        blend_color(out, col, gm, a)

    _PALETTES = {"thermal": cv2.COLORMAP_INFERNO, "night": cv2.COLORMAP_DEEPGREEN, "ocean": cv2.COLORMAP_OCEAN,
                 "pink": cv2.COLORMAP_MAGMA}

    def _r_colormap(self, out, st, p, a, t, L):
        mask = region_mask(st, out.shape, p.get("area", "head"))
        r = roi_of(mask, pad=2)
        if r is None:
            return
        x0, y0, x1, y1 = r
        g = cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        # coarse + equalised = shape stays, identity goes
        small = cv2.resize(g, (max(4, (x1 - x0) // 10), max(4, (y1 - y0) // 10)), interpolation=cv2.INTER_AREA)
        small = cv2.equalizeHist(small)
        g = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        cm = cv2.applyColorMap(g, self._PALETTES.get(p.get("palette", "thermal"), cv2.COLORMAP_INFERNO))
        full = out.copy()
        full[y0:y1, x0:x1] = cm
        blend_mask(out, full, mask, a)

    def _r_vhs(self, out, st, p, a, t, L):
        s = float(p.get("strength", 0.6)) * a
        if s <= 0:
            return
        h, w = out.shape[:2]
        g = np.random.default_rng(int(t * 24))
        sh = max(1, int(3 * s))
        b, gch, r = cv2.split(out)
        r = np.roll(r, sh, axis=1)
        b = np.roll(b, -sh, axis=1)
        o = cv2.merge([b, gch, r])
        o[::2] = (o[::2] * (1 - 0.18 * s)).astype(np.uint8)
        for _ in range(int(1 + 3 * s)):
            y = int(g.integers(0, h - 4))
            hh = int(g.integers(2, 10))
            o[y:y + hh] = np.roll(o[y:y + hh], int(g.integers(-20, 20) * s), axis=1)
        n = g.integers(0, int(30 * s) + 1, (h // 2, w // 2), dtype=np.uint8)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_NEAREST)
        o = cv2.add(o, cv2.merge([n, n, n]))
        out[:] = o

    # -------------------------------------------------------- stickers (Snapchat-style)
    _sprites = {}

    def _sprite(self, fdef, name):
        key = (fdef.path, name)
        if key not in self._sprites:
            img = cv2.imread(os.path.join(fdef.path, name), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            self._sprites[key] = img
        return self._sprites[key]

    def _r_stickers(self, out, st, p, a, t, L):
        if st.face_pts is not None:
            P = st.face_pts
            er, el, mouth = P[[33, 133]].mean(0), P[[263, 362]].mean(0), P[[13, 14]].mean(0)
            lips = float(np.linalg.norm(P[13] - P[14]))
        else:
            if facing(st, np.array([[0, 0, -10.5]]), np.array([[0, 0, -1.0]]))[0] < 0.05:
                return  # face turned away
            er, el, mouth = st.project([MODEL["eye_r"], MODEL["eye_l"], (0, 3.8, -9.0)])
            lips = 0.0
        mid = (er + el) / 2
        X, V = el - er, mouth - mid
        lx, lv = float(np.linalg.norm(X)), float(np.linalg.norm(V))
        if lv < 2:
            return
        ex = X / max(lx, 1e-6)
        ey = V / lv
        L_ = max(lx, lv * 0.9)
        mouth_open = (st.blend or {}).get("jawOpen", 0.0) > 0.25 or lips / lv > 0.12
        size = float(p.get("size", 1.0))
        for part in L.fdef.parts:
            if part.get("show") == "mouth_open" and not mouth_open:
                continue
            img = self._sprite(L.fdef, part["image"])
            if img is None:
                continue
            ih, iw = img.shape[:2]
            c = mid + float(part.get("u", 0)) * X * size + float(part.get("v", 0)) * V * size
            wpx = float(part.get("w", 1.0)) * lx * size
            hpx = float(part.get("w", 1.0)) * L_ * size * ih / iw
            r = math.radians(float(part.get("rot", 0)))
            ax = ex * math.cos(r) + ey * math.sin(r)
            ay = -ex * math.sin(r) + ey * math.cos(r)
            if part.get("flip"):
                img = img[:, ::-1]
            quad = np.array([c - ax * wpx / 2 - ay * hpx / 2, c + ax * wpx / 2 - ay * hpx / 2,
                             c + ax * wpx / 2 + ay * hpx / 2, c - ax * wpx / 2 + ay * hpx / 2])
            self._warp_patch(out, np.ascontiguousarray(img), quad, a * float(part.get("alpha", 1.0)))

    # -------------------------------------------------------- 3D accessory
    def _r_model3d(self, out, st, p, a, t, L):
        path = os.path.join(L.fdef.path, L.fdef.params.get("model") or "model.glb")
        key = ("acc", path)
        if key not in self._avatars:
            from .model3d import Accessory
            self._avatars[key] = Accessory(path)
        self._avatars[key].render(out, st, p, a)

    # -------------------------------------------------------- 3D avatar
    def _avatar_for(self, fdef):
        path = os.path.join(fdef.path, fdef.params.get("model") or "model.vrm")
        if path not in self._avatars:
            from .avatar import AvatarRenderer
            self._avatars[path] = AvatarRenderer(path)
        return self._avatars[path]

    def _r_avatar(self, out, st, p, a, t, L):
        h, w = out.shape[:2]
        av = self._avatar_for(L.fdef)
        R = cv2.Rodrigues(st.rvec.reshape(3, 1))[0] if st.ok else None
        if self.learn is not None:
            av.set_profile(self.learn.profile)
        av.drive(R, st.blend if st.ok else None, st.body, t=t, hands=st.hands,
                 face3=(st.face_expr if st.face_expr is not None else st.face_pts3) if st.ok else None)
        # render the avatar at most ~960 px wide and scale up (fast at 1080p)
        rk = min(1.0, 960.0 / w)
        fr = p.get("framing", "auto")
        if fr == "auto":
            vis = (st.body or {}).get("_vis", {})
            # whole figure as soon as your knees are in the picture
            fr = "full" if min(vis.get("knee_l", 0), vis.get("knee_r", 0)) > 0.6 else "bust"
        img = av.render(int(w * rk), int(h * rk), full_body=fr == "full")
        if rk < 1.0:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        # background: you are never visible behind the avatar
        bg_mode = p.get("background", "scene3d")
        bg = None
        if bg_mode == "scene3d":
            try:
                if getattr(self, "_scene", None) is None:
                    from .scene3d import Scene3D
                    self._scene = Scene3D()
                cam = (0.0, 0.0)
                if st.ok:
                    c = st.project([(0, 0, 0)])[0]
                    if np.isfinite(c).all():
                        cam = ((c[0] / w - 0.5) * 2.0, (c[1] / h - 0.45) * 2.0)
                sw, sh = int(w * rk) // 2 * 2, int(h * rk) // 2 * 2
                bg = self._scene.render(sw, sh, p.get("scene", "neon"), cam, t)
                if (sw, sh) != (w, h):
                    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
            except Exception:
                from . import core
                core.log("scene3d", __import__("traceback").format_exc())
                bg = None
        elif bg_mode == "image":
            bg = self._bg_from_file(p.get("bg_file", ""), w, h, t)
        if bg is not None:
            pass
        elif bg_mode == "room" and st.seg is not None:
            sm = cv2.resize(out, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            m = cv2.resize(st.seg, (w // 4, h // 4))
            m = cv2.dilate((m > 60).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
            sm = cv2.inpaint(sm, m, 5, cv2.INPAINT_TELEA)
            sm = cv2.GaussianBlur(sm, (0, 0), 2)
            bg = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
        elif bg_mode == "color":
            c = np.array(hex_to_bgr(p.get("bg_color", "#1b1530")), np.float32)
            grad = np.linspace(1.15, 0.7, h, dtype=np.float32)[:, None, None]
            bg = np.clip(c[None, None, :] * grad, 0, 255).astype(np.uint8).repeat(w, axis=1)
        elif bg_mode == "green":
            bg = np.zeros_like(out)
            bg[:] = (0, 255, 0)
        else:
            q = cv2.resize(out, (max(8, w // 24), max(8, h // 24)), interpolation=cv2.INTER_AREA)
            q = cv2.GaussianBlur(q, (0, 0), 1.5)
            bg = (cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR) * 0.8).astype(np.uint8)
        # place the avatar where your head is (or centred)
        M = np.float32([[1, 0, 0], [0, 1, 0]])
        size = float(p.get("size", 1.0))
        if fr == "full":
            # whole figure always stays in the picture: walk left/right with you, never zoom in
            x = 0.0
            if p.get("follow", True) and st.ok:
                c = st.project([(0, 0, 0)])[0]
                if np.isfinite(c).all():
                    x = float(np.clip(c[0] / w - 0.5, -0.4, 0.4)) * w * 0.8
            self._av_x = getattr(self, "_av_x", x) * 0.75 + x * 0.25
            self._av_place = None
            M = np.float32([[size, 0, w / 2 * (1 - size) + self._av_x], [0, size, h * 0.98 * (1 - size)]])
        elif p.get("follow", True) and st.ok:
            hs = av.head_screen(w, h)
            up = st.project([(0, -1.0, -2.0)])[0]
            top = st.project([(0, -17.0, -2.0)])[0]
            user_size = float(np.linalg.norm(top - up))
            if hs and hs[2] > 1 and np.isfinite(up).all():
                k = float(np.clip(user_size / hs[2] * size, 0.35, 3.0))
                tx, ty = up[0] - k * hs[0], up[1] - k * hs[1]
                prev = getattr(self, "_av_place", None)
                cur = np.array([k, tx, ty])
                cur = cur if prev is None else prev * 0.7 + cur * 0.3
                self._av_place = cur
                k, tx, ty = cur
                M = np.float32([[k, 0, tx], [0, k, ty]])
        elif size != 1.0:
            M = np.float32([[size, 0, w / 2 * (1 - size)], [0, size, h * (1 - size)]])
        if not np.allclose(M, [[1, 0, 0], [0, 1, 0]]):
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        al = (img[..., 3:4].astype(np.float32) / 255.0) * a
        out[:] = (bg.astype(np.float32) * (1 - al) + img[..., :3].astype(np.float32) * al).astype(np.uint8)

    def _bg_from_file(self, path, w, h, t):
        """Your own picture or looping video as the background."""
        if not path or not os.path.isfile(path):
            return None
        cache = getattr(self, "_bgfile", None)
        if cache is None or cache[0] != path:
            ext = os.path.splitext(path)[1].lower()
            if ext in (".mp4", ".mov", ".webm", ".avi", ".mkv", ".gif"):
                cache = (path, cv2.VideoCapture(path), None)
            else:
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                cache = (path, None, img)
            self._bgfile = cache
        _, cap, img = cache
        if cap is not None:
            ok, img = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = cap.read()
            if not ok:
                return None
        if img is None:
            return None
        ih, iw = img.shape[:2]
        sc = max(w / iw, h / ih)
        r = cv2.resize(img, (int(iw * sc + 1), int(ih * sc + 1)), interpolation=cv2.INTER_AREA)
        y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
        return r[y0:y0 + h, x0:x0 + w]

    # -------------------------------------------------------- background
    @staticmethod
    def _bg_mask(st, a):
        """255 = background (inverted person mask), soft edges."""
        inv = 255 - st.seg
        return inv, a

    def _r_bg_blur(self, out, st, p, a, t, L):
        bgm, a = self._bg_mask(st, a)
        s = float(p.get("strength", 0.7))
        q = cv2.resize(out, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        k = int(5 + 40 * s) | 1
        q = cv2.GaussianBlur(q, (k, k), 0)
        bl = cv2.resize(q, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
        blend_mask(out, bl, bgm, a)

    def _r_bg_color(self, out, st, p, a, t, L):
        bgm, a = self._bg_mask(st, a)
        h, w = out.shape[:2]
        key = ("bgc", w, h, p.get("color"), bool(p.get("grid", True)))
        if getattr(self, "_bg_cache_key", None) != key:
            bg = np.zeros((h, w, 3), np.uint8)
            bg[:] = hex_to_bgr(p.get("color", "#0b0d1a"))
            if p.get("grid", True):
                gc = tuple(min(255, c + 40) for c in hex_to_bgr(p.get("color", "#0b0d1a")))
                step = max(24, w // 28)
                for x in range(0, w, step):
                    cv2.line(bg, (x, 0), (x, h), gc, 1)
                for y in range(0, h, step):
                    cv2.line(bg, (0, y), (w, y), gc, 1)
                bg[::3] = (bg[::3] * 0.8).astype(np.uint8)
            self._bg_cache_key, self._bg_cache = key, bg
        blend_mask(out, self._bg_cache, bgm, a)
        glow = float(p.get("edge_glow", 0.0))
        if glow > 0:
            q = cv2.resize(st.seg, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            edge = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            edge = cv2.GaussianBlur(edge, (0, 0), 2)
            edge = cv2.resize(edge, (w, h))
            edge = cv2.bitwise_and(edge, bgm)
            blend_color(out, hex_to_bgr(p.get("glow_color", "#ff2bd6")), np.clip(edge.astype(np.float32) * 2 * glow, 0, 255).astype(np.uint8), a)

    def _r_bg_image(self, out, st, p, a, t, L):
        img = L.fdef.load_image()
        if img is None:
            return
        bgm, a = self._bg_mask(st, a)
        h, w = out.shape[:2]
        ih, iw = img.shape[:2]
        s = max(w / iw, h / ih)
        r = cv2.resize(img[..., :3], (int(iw * s + 1), int(ih * s + 1)), interpolation=cv2.INTER_AREA)
        y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
        bg = r[y0:y0 + h, x0:x0 + w]
        dim = float(p.get("dim", 0.0))
        if dim > 0:
            bg = (bg * (1 - 0.8 * dim)).astype(np.uint8)
        blend_mask(out, bg, bgm, a)

    # -------------------------------------------------------- image
    def _r_image(self, out, st, p, a, t, L):
        img = L.fdef.load_image()
        if img is None:
            return
        # glued to the real face mesh when we can see the face
        if st.face_pts3 is not None and not p.get("around") and not self._mesh_failed:
            try:
                if self._mesh is None:
                    from .facegl import FaceMeshOverlay
                    self._mesh = FaceMeshOverlay()
                from .facegl import frontal_template
                tmpl = self.learn.template if (self.learn is not None and self.learn.template is not None) \
                    else frontal_template(st.face_pts3, st.rvec)
                self._mesh.render(out, st.face_pts3, tmpl, img, id(L.fdef), p, a)
                return
            except Exception as e:
                print("face mesh overlay failed, falling back", e)
                self._mesh_failed = True
        ih, iw = img.shape[:2]
        size = float(p.get("size", 1.0))
        width_cm = 17.0 * size
        height_cm = width_cm * ih / iw
        ax, ay, _ = ANCHORS.get(p.get("anchor", "eyes"), ANCHORS["eyes"])
        cy = ay + float(p.get("offset_y", 0.0))
        y_top, y_bot = cy - height_cm / 2, cy + height_cm / 2
        if p.get("wrap", True):
            # wrap the picture around the head surface in vertical strips
            th_half = min(math.radians(170), (width_cm / 2) / ((HEAD_A + HEAD_B) / 2))
            if p.get("around"):
                th_half = math.radians(float(p["around"]))  # wrap this far round the head (degrees each side)
            n = 14
            ths = np.linspace(-th_half, th_half, n + 1)
            for i in range(n):
                m = (ths[i] + ths[i + 1]) / 2
                f = facing(st, surface_point(m, cy)[None], surface_normal(m)[None])[0]
                if f < -0.02:
                    continue
                sx0 = int(iw * i / n)
                sx1 = int(iw * (i + 1) / n)
                if sx1 <= sx0:
                    continue
                dst = st.project([surface_point(ths[i], y_top), surface_point(ths[i + 1], y_top),
                                  surface_point(ths[i + 1], y_bot), surface_point(ths[i], y_bot)])
                self._warp_patch(out, img[:, sx0:sx1], dst, a * min(1.0, f * 4 + 0.2))
        else:
            z = -HEAD_B - 0.3
            corners = [(ax - width_cm / 2, y_top, z), (ax + width_cm / 2, y_top, z),
                       (ax + width_cm / 2, y_bot, z), (ax - width_cm / 2, y_bot, z)]
            f = facing(st, np.array([[ax, cy, z]]), np.array([[0, 0, -1.0]]))[0]
            if f <= 0.05:
                return
            self._warp_patch(out, img, st.project(corners), a * min(1.0, f * 3))

    @staticmethod
    def _warp_patch(out, src_bgra, dst_quad, alpha):
        if alpha <= 0.01 or not np.isfinite(dst_quad).all():
            return
        h, w = out.shape[:2]
        x0, y0 = np.floor(dst_quad.min(axis=0)).astype(int)
        x1, y1 = np.ceil(dst_quad.max(axis=0)).astype(int) + 1
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        sh, sw = src_bgra.shape[:2]
        src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
        dst = np.float32(dst_quad - [x0, y0])
        H = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(src_bgra, H, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        am = (warped[..., 3:4].astype(np.float32) / 255.0) * alpha
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (roi * (1 - am) + warped[..., :3].astype(np.float32) * am).astype(np.uint8)


# ----------------------------------------------------------------------------
# Debug overlay + dummy head (thumbnails / demo without a camera)
# ----------------------------------------------------------------------------
POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
              (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
              (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]
HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


FACE_LOOPS = [
    (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
     150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109),                          # face
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),               # eye
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),            # eye
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146),  # outer lips
    (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95),   # inner lips
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),  # brows
]


def draw_debug(img, st: HeadState):
    """Everything the tracker sees: face mesh, whole-body skeleton, both hands.
    Full dots = seen, rings = guessed (hidden or outside the picture)."""
    h, w = img.shape[:2]
    th = max(1, int(round(w / 640)))
    # face mesh: all points + outlines of eyes, brows, lips, face and the irises
    if st.face_all is not None:
        F = st.face_all
        for x, y in F[:468]:
            cv2.circle(img, (int(x), int(y)), th, (110, 210, 140), -1)
        for loop in FACE_LOOPS:
            pts = np.round(F[list(loop)]).astype(np.int32)
            cv2.polylines(img, [pts], True, (150, 255, 180), th, cv2.LINE_AA)
        if len(F) >= 478:
            for c, r in ((468, (469, 471)), (473, (474, 476))):
                rad = max(2, int(np.linalg.norm(F[r[0]] - F[r[1]]) / 2))
                cv2.circle(img, (int(F[c][0]), int(F[c][1])), rad, (255, 230, 90), th, cv2.LINE_AA)
    # body skeleton
    if st.pose_all is not None:
        P = st.pose_all
        for a, b in POSE_LINES:
            v = min(P[a, 2], P[b, 2])
            col = (255, 200, 70) if v > 0.6 else (90, 150, 255)
            cv2.line(img, (int(P[a, 0]), int(P[a, 1])), (int(P[b, 0]), int(P[b, 1])), col, 2 * th if v > 0.6 else th, cv2.LINE_AA)
        for i, (x, y, v) in enumerate(P):
            inside = 0 <= x < w and 0 <= y < h
            if v > 0.6 and inside:
                cv2.circle(img, (int(x), int(y)), 4 * th, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), 4 * th, (255, 160, 40), th, cv2.LINE_AA)
            else:
                cv2.circle(img, (int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))), 5 * th, (80, 140, 255), th, cv2.LINE_AA)
    # hands + fingers
    for side, hd in (st.hands or {}).items():
        H = hd["img"]
        col = (255, 120, 220) if side == "l" else (120, 220, 255)
        for a, b in HAND_LINES:
            cv2.line(img, (int(H[a, 0]), int(H[a, 1])), (int(H[b, 0]), int(H[b, 1])), col, th + 1, cv2.LINE_AA)
        for x, y in H:
            cv2.circle(img, (int(x), int(y)), 3 * th, (255, 255, 255), -1, cv2.LINE_AA)
    if not st.ok:
        return
    # compass (seen from above): which way your head points - green front, yellow side, red back
    cx, cy, r = 46 * th, h - 46 * th, 32 * th
    fcol = {"front": (90, 230, 120), "side": (60, 200, 255), "back": (80, 80, 255)}.get(st.facing, (160, 160, 160))
    cv2.circle(img, (cx, cy), r, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, fcol, th, cv2.LINE_AA)
    cv2.circle(img, (cx, cy - r + 4 * th), 3 * th, (200, 200, 200), -1, cv2.LINE_AA)     # camera
    yaw = math.radians(st.yaw_deg)
    tip = (int(cx + math.sin(yaw) * r * 0.8), int(cy - math.cos(yaw) * r * 0.8))
    cv2.arrowedLine(img, (cx, cy), tip, fcol, 2 * th, cv2.LINE_AA, tipLength=0.35)
    col = {"face": (90, 230, 120), "body": (60, 190, 255), "flow": (255, 180, 60), "hold": (160, 160, 160)}.get(st.source, (200, 200, 200))
    o = st.project([(0, 0, 0), (6, 0, 0), (0, -6, 0), (0, 0, -12)])
    o = np.round(o).astype(int)
    cv2.line(img, tuple(o[0]), tuple(o[1]), (60, 60, 255), 2, cv2.LINE_AA)
    cv2.line(img, tuple(o[0]), tuple(o[2]), (60, 255, 60), 2, cv2.LINE_AA)
    cv2.line(img, tuple(o[0]), tuple(o[3]), (255, 120, 60), 2, cv2.LINE_AA)
    ring = st.project([surface_point(a, -3) for a in np.radians(np.arange(-180, 181, 10))])
    cv2.polylines(img, [np.round(ring).astype(np.int32)], False, col, 1, cv2.LINE_AA)


def dummy_state(w, h, yaw=20.0, pitch=-5.0, roll=0.0, dist=55.0):
    from .tracker import camera_matrix
    K = camera_matrix(w, h)
    Rx = cv2.Rodrigues(np.array([[math.radians(pitch)], [0.0], [0.0]]))[0]
    Ry = cv2.Rodrigues(np.array([[0.0], [math.radians(yaw)], [0.0]]))[0]
    Rz = cv2.Rodrigues(np.array([[0.0], [0.0], [math.radians(roll)]]))[0]
    R = Rz @ Ry @ Rx
    st = HeadState(ok=True, rvec=cv2.Rodrigues(R)[0].reshape(3), tvec=np.array([0.0, 2.0, dist]),
                   K=K, source="face", alpha=1.0)
    return st


def draw_dummy_head(w, h, st: HeadState, bg=(34, 30, 38)):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    # soft vignette
    yy, xx = np.mgrid[0:h, 0:w]
    v = 1 - 0.35 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2
    img = (img * v[..., None]).astype(np.uint8)
    if st is None:
        return img
    # shoulders
    sh = st.project([(-22, 24, 2), (22, 24, 2), (26, 40, 2), (-26, 40, 2)])
    cv2.fillConvexPoly(img, np.round(sh).astype(np.int32), (70, 62, 78), cv2.LINE_AA)
    neck = st.project([(-4.5, 6, -1), (4.5, 6, -1), (5, 20, 0), (-5, 20, 0)])
    cv2.fillConvexPoly(img, np.round(neck).astype(np.int32), (120, 140, 175), cv2.LINE_AA)
    # head silhouette
    pts = []
    for y in np.linspace(-12.5, 10.5, 16):
        k = math.sqrt(max(0.03, 1 - (y / 12.6) ** 2))
        for th in np.radians(np.arange(-180, 181, 12)):
            pts.append(surface_point(th, y, 7.8 * k, 9.6 * k))
    p2 = st.project(pts)
    hull = cv2.convexHull(p2.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(img, hull, (140, 165, 205), cv2.LINE_AA)
    # hair cap
    hp = []
    for y in np.linspace(-12.5, -5.5, 8):
        k = math.sqrt(max(0.03, 1 - (y / 12.6) ** 2))
        for th in np.radians(np.arange(-180, 181, 12)):
            hp.append(surface_point(th, y, 8.1 * k, 9.9 * k))
    hp2 = st.project(hp)
    cv2.fillConvexPoly(img, cv2.convexHull(hp2.astype(np.float32)).astype(np.int32), (60, 48, 40), cv2.LINE_AA)
    # face features (only if facing camera)
    feats = {"eye_r": (-1, (40, 40, 40)), "eye_l": (1, (40, 40, 40))}
    for key, (side, col) in feats.items():
        ex, ey, ez = MODEL[key]
        if facing(st, np.array([[ex, ey, ez]]), np.array([[0.35 * side, 0, -1.0]]))[0] > 0.1:
            poly = st.project([(ex + 1.4 * math.cos(a), ey + 0.6 * math.sin(a), ez - 0.3) for a in np.linspace(0, 6.28, 16)])
            cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (245, 245, 245), cv2.LINE_AA)
            iris = st.project([(ex + 0.55 * math.cos(a), ey + 0.55 * math.sin(a), ez - 0.4) for a in np.linspace(0, 6.28, 12)])
            cv2.fillPoly(img, [np.round(iris).astype(np.int32)], (60, 90, 150), cv2.LINE_AA)
    mo = st.project([(-2.2, 3.8, -8.6), (0, 4.4, -8.9), (2.2, 3.8, -8.6)])
    if facing(st, np.array([[0, 4, -8.6]]), np.array([[0, 0, -1.0]]))[0] > 0.1:
        cv2.polylines(img, [np.round(mo).astype(np.int32)], False, (70, 80, 150), 2, cv2.LINE_AA)
    ears = {"ear_r": -1, "ear_l": 1}
    for key, side in ears.items():
        ex, ey, ez = MODEL[key]
        if facing(st, np.array([[ex, ey, ez]]), np.array([[side, 0, 0.0]]))[0] > 0.0:
            poly = st.project([(ex + 0.3 * side, ey + 2.4 * math.sin(a), ez + 1.3 * math.cos(a)) for a in np.linspace(0, 6.28, 14)])
            cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (120, 145, 190), cv2.LINE_AA)
    return img


def dummy_seg(img, w, h):
    """Person mask for the dummy head (everything that differs from the empty backdrop)."""
    empty = draw_dummy_head(w, h, None)
    d = cv2.absdiff(img, empty).max(axis=2)
    m = (d > 6).astype(np.uint8) * 255
    m[int(h * 0.9):] = np.maximum(m[int(h * 0.9):], 0)
    return cv2.GaussianBlur(m, (5, 5), 0)


def make_thumbnail(renderer: Renderer, fdef: FilterDef, size=(320, 240), yaw=22.0):
    w, h = size
    if fdef.type == "avatar":
        try:
            from .avatar import AvatarRenderer
            av = AvatarRenderer(os.path.join(fdef.path, fdef.params.get("model") or "model.vrm"))
            R = cv2.Rodrigues(np.array([[0.0], [math.radians(-yaw)], [0.0]]))[0]
            for k in range(8):
                av.drive(R, {"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6}, None, t=1.0)
            img = av.render(w, h)
            bg = np.zeros((h, w, 3), np.uint8)
            bg[:] = (48, 30, 40)
            al = img[..., 3:4] / 255.0
            return (bg * (1 - al) + img[..., :3] * al).astype(np.uint8)
        except Exception as e:
            print("avatar thumbnail", e)
    st = dummy_state(w, h, yaw=yaw, dist=48.0)
    base = draw_dummy_head(w, h, st)
    if fdef.type in BG_TYPES:
        st.seg = dummy_seg(base, w, h)
        # a little "room" behind the dummy so background filters show something
        room = base.copy()
        cv2.rectangle(room, (int(w * 0.06), int(h * 0.12)), (int(w * 0.3), int(h * 0.55)), (70, 110, 150), -1)
        cv2.rectangle(room, (int(w * 0.72), int(h * 0.2)), (int(w * 0.95), int(h * 0.8)), (60, 140, 90), -1)
        base = np.where(st.seg[..., None] > 128, base, room)
    layer = Layer(fdef=fdef, params=fdef.full_params())
    return renderer.render(base, st, [layer])
