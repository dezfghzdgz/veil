"""Community gallery - filters made by other people, right in the app.

The list lives in the Veil GitHub repo (community/index.json). Anyone can
send a filter (export .veil -> "Share" opens the submit page); approved
filters appear for everybody.
"""
from __future__ import annotations

import json
import os
import tempfile
import urllib.request

RAW = "https://raw.githubusercontent.com/dezfghzdgz/veil/main/community/"
SUBMIT_URL = "https://github.com/dezfghzdgz/veil/issues/new?title=New+filter:+&body=Attach+your+.veil+file+here+and+say+what+it+does."


def fetch_index():
    req = urllib.request.Request(RAW + "index.json", headers={"User-Agent": "Veil"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode()).get("filters", [])


def fetch_bytes(rel):
    req = urllib.request.Request(RAW + rel, headers={"User-Agent": "Veil"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()


def download_package(rel):
    data = fetch_bytes(rel)
    path = os.path.join(tempfile.mkdtemp(prefix="veil-comm-"), os.path.basename(rel))
    with open(path, "wb") as f:
        f.write(data)
    return path
