"""In-app updates from GitHub Releases (the build workflow publishes them).

Check -> download the new zip -> a small script waits for Veil to close,
copies the new files over the old ones and starts Veil again.
Settings, filters and learned data live in %APPDATA% and are not touched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from . import core

REPO = "dezfghzdgz/veil"
API = f"https://api.github.com/repos/{REPO}/releases/latest"


def _ver(v):
    return tuple(int(x) for x in v.lstrip("v").split(".") if x.isdigit())


def check():
    """-> (newer_version, download_url, notes) or None."""
    req = urllib.request.Request(API, headers={"Accept": "application/vnd.github+json", "User-Agent": "Veil"})
    with urllib.request.urlopen(req, timeout=10) as r:
        d = json.loads(r.read().decode())
    tag = d.get("tag_name", "")
    if not tag or _ver(tag) <= _ver(core.VERSION):
        return None
    for a in d.get("assets", []):
        if a.get("name", "").lower().endswith(".zip"):
            return tag.lstrip("v"), a["browser_download_url"], d.get("body") or ""
    return None


def download_and_install(url, progress=None):
    """Only works in the installed app (Veil.exe)."""
    if not getattr(sys, "frozen", False):
        raise RuntimeError("Updates work in the installed Veil.exe only")
    tmp = tempfile.mkdtemp(prefix="veil-update-")
    zpath = os.path.join(tmp, "veil.zip")
    req = urllib.request.Request(url, headers={"User-Agent": "Veil"})
    with urllib.request.urlopen(req, timeout=60) as r, open(zpath, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
            if progress and total:
                progress(done / total)
    new_dir = os.path.join(tmp, "new")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(new_dir)
    # the zip may contain a top folder
    entries = os.listdir(new_dir)
    if len(entries) == 1 and os.path.isdir(os.path.join(new_dir, entries[0])):
        new_dir = os.path.join(new_dir, entries[0])
    if not os.path.isfile(os.path.join(new_dir, "Veil.exe")):
        raise RuntimeError("Update package is missing Veil.exe")
    app_dir = os.path.dirname(sys.executable)
    bat = os.path.join(tmp, "update.bat")
    with open(bat, "w", encoding="utf-8") as f:
        f.write("@echo off\r\n")
        f.write(f"timeout /t 2 /nobreak >nul\r\n")
        f.write(f":wait\r\ntasklist /FI \"PID eq {os.getpid()}\" | find \"{os.getpid()}\" >nul && (timeout /t 1 >nul & goto wait)\r\n")
        f.write(f"robocopy \"{new_dir}\" \"{app_dir}\" /E /NFL /NDL /NJH /NJS /R:3 /W:1 >nul\r\n")
        f.write(f"start \"\" \"{os.path.join(app_dir, 'Veil.exe')}\"\r\n")
    subprocess.Popen(["cmd.exe", "/c", bat], creationflags=0x08000000)  # no console window
    return True
