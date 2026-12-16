"""Free / Pro.

Licence keys are sold and checked by Lemon Squeezy (it is the seller of
record, so EU VAT and invoices are handled for you). Set STORE_URL once the
product exists. Checks are online with a 14-day offline grace period.

Free  : tracking, privacy shield (always free - safety is not a paywall),
        6 filters, 6 voices, Veil Camera with a small watermark
Pro   : every filter + importing your own, background replacement,
        auto framing, 1080p / 60 fps, all voices, AI voices, no watermark
"""
from __future__ import annotations

import json
import platform
import time
import urllib.parse
import urllib.request

from . import core

STORE_URL = ""            # e.g. https://veil.lemonsqueezy.com/buy/xxxx  (empty = "coming soon")
API = "https://api.lemonsqueezy.com/v1/licenses/"
GRACE_DAYS = 14

FREE_FILTERS = {"glitch-censor", "blur-face", "pixel-face", "background-blur", "void-face", "smiley"}
PRO_TYPES = {"bg_image", "bg_color"}


def _post(endpoint, data):
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(API + endpoint, data=body, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())


BETA = True               # beta: everything unlocked for testers (switch off when the store opens)


def is_pro(settings):
    if BETA:
        return True
    lic = settings.get("license") or {}
    if not lic.get("key") or not lic.get("valid"):
        return False
    return time.time() - float(lic.get("checked", 0)) < GRACE_DAYS * 86400


def activate(settings, key):
    """Returns (ok, message)."""
    key = key.strip()
    try:
        r = _post("activate", {"license_key": key, "instance_name": platform.node() or "Veil"})
    except Exception as e:
        core.log("licence activate", repr(e))
        return False, "network"
    if not r.get("activated"):
        return False, r.get("error") or "invalid"
    settings["license"] = {"key": key, "instance": (r.get("instance") or {}).get("id"), "valid": True,
                           "checked": time.time()}
    settings.save()
    return True, "ok"


def revalidate(settings):
    lic = settings.get("license") or {}
    if not lic.get("key"):
        return
    try:
        r = _post("validate", {"license_key": lic["key"], "instance_id": lic.get("instance") or ""})
        lic["valid"] = bool(r.get("valid"))
        lic["checked"] = time.time()
        settings["license"] = lic
        settings.save()
    except Exception:
        pass  # offline: keep working inside the grace period


def deactivate(settings):
    lic = settings.get("license") or {}
    try:
        if lic.get("key") and lic.get("instance"):
            _post("deactivate", {"license_key": lic["key"], "instance_id": lic["instance"]})
    except Exception:
        pass
    settings["license"] = {}
    settings.save()


def filter_allowed(fdef, pro):
    if pro:
        return True
    if not fdef.builtin:
        return False            # importing own filters is Pro
    return fdef.id in FREE_FILTERS


def voice_allowed(name, pro):
    from .voice import FREE_VOICES
    return pro or name in FREE_VOICES
