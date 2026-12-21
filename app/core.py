"""Paths, settings, model download."""
from __future__ import annotations

import json
import os
import sys
import urllib.request

APP_NAME = "Veil"
VERSION = "0.10.0"


def resource_dir():
    """Folder with bundled files (PyInstaller) or the project folder."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_dir():
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    d = os.path.join(base, APP_NAME)
    os.makedirs(d, exist_ok=True)
    return d


BUILTIN_FILTERS = os.path.join(resource_dir(), "app", "builtin_filters")
USER_FILTERS = os.path.join(data_dir(), "filters")
SETTINGS_FILE = os.path.join(data_dir(), "settings.json")

MODELS = {
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    "pose_full": ("pose_landmarker_full.task",
                  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"),
    "pose_lite": ("pose_landmarker_lite.task",
                  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
    "hand": ("hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
    "facedet": ("blaze_face_short_range.tflite",
                "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"),
    "seg": ("selfie_segmenter.tflite",
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
}
LOG_FILE = os.path.join(data_dir(), "veil.log")


def log(title, text=""):
    """Append to veil.log (kept under ~1 MB)."""
    try:
        if os.path.isfile(LOG_FILE) and os.path.getsize(LOG_FILE) > 1_000_000:
            os.replace(LOG_FILE, LOG_FILE + ".old")
        import time as _t
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{_t.strftime('%Y-%m-%d %H:%M:%S')}] {title}\n{text}\n")
    except Exception:
        pass


def model_path(key):
    fn = MODELS[key][0]
    for d in (os.path.join(resource_dir(), "models"), os.path.join(data_dir(), "models")):
        p = os.path.join(d, fn)
        if os.path.isfile(p) and os.path.getsize(p) > 1000:
            return p
    return None


def ensure_models(progress=None):
    """Download missing models into the data folder. progress(text, 0..1)."""
    out_dir = os.path.join(data_dir(), "models")
    os.makedirs(out_dir, exist_ok=True)
    keys = list(MODELS)
    for i, key in enumerate(keys):
        if model_path(key):
            continue
        try:
            _download(key, out_dir, i, len(keys), progress)
        except Exception as e:
            log("model download failed: " + key, repr(e))
            if key == "face":
                raise
    if progress:
        progress("Ready", 1.0)
    return {k: model_path(k) for k in keys}


def _download(key, out_dir, i, n, progress):
    fn, url = MODELS[key]
    tmp = os.path.join(out_dir, fn + ".part")
    if progress:
        progress(f"Downloading {fn}", i / n)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(f"Downloading {fn}", (i + done / total) / n)
    os.replace(tmp, os.path.join(out_dir, fn))


DEFAULTS = {
    "camera_index": 0,
    "resolution": "1280x720",  # 1080p is possible, 720p keeps tracking fast
    "fps": 30,
    "quality": "max",           # fast | balanced | max
    "hold_seconds": 1.5,
    "smoothing": 0.5,
    "mirror_preview": True,
    "mirror_output": False,
    "debug": False,
    "vcam": True,
    "vcam_backend": "veil",     # veil | obs
    "hold_forever": True,
    "learning": True,
    "perf_mode": "balanced",    # speed | balanced | quality | custom
    "track_width": 640,         # tracking runs on a copy this wide
    "pose_every": 2,            # body model every Nth frame while the face is visible
    "render_scale": 1.0,        # render at this size, upscale to the camera size
    "upscale_sharp": 0.5,
    "privacy": "standard",      # off | standard | max
    "safety_delay": 2,          # frames held back so a found head is filtered on earlier frames too
    "cover_others": True,       # hide faces of other people too
    "shield_style": "pixel",    # pixel | blur | black
    "brightness": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "sharpen": 0.0,
    "low_light": False,
    "zoom": 1.0,
    "auto_frame": False,
    "language": "cs" if (__import__("locale").getlocale()[0] or "").lower().startswith(("cs", "czech")) else "en",
    "accent": "#8b5cf6",
    "layers": [],
    "onboarded": False,
    "close_to_tray": True,
    "voice_on": False,
    "voice": "natural",
    "voice_engine": "classic",  # classic | ai
    "voice_quality": "quality", # quality (~45 ms) | fast (~25 ms)
    "voice_amount": 1.0,
    "voice_semitones": 0.0,
    "voice_gain": 1.0,
    "voice_in_gain": 1.0,
    "voice_agc": True,
    "voice_gate": 0.012,
    "auto_update": True,
    "track_hands": True,
    "voice_in": None,
    "voice_out": None,
    "voice_monitor": False,
    "voice_profile": None,
    "ai_model": None,
    "license": {},               # [{id, params, opacity, enabled}]
}


class Settings(dict):
    def __init__(self):
        super().__init__(DEFAULTS)
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                self.update(json.load(f))
        except Exception:
            pass
        if not self.get("_m_bg3d"):
            # avatars get the new 3D backgrounds by default
            for d in self.get("layers", []) or []:
                pr = d.get("params") if isinstance(d, dict) else None
                if isinstance(pr, dict) and "model" in pr and pr.get("background", "blur") == "blur":
                    pr["background"] = "scene3d"
                    pr.setdefault("scene", "neon")
            self["_m_bg3d"] = True
        if not self.get("_m_vcam8"):
            # older versions switched the camera off after any error - turn it back on once
            self["vcam"] = True
            self["_m_vcam8"] = True

    def save(self):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(dict(self), f, indent=2)
        except Exception as e:
            print("Settings save failed", e)
