"""3D accessories on your head (.glb / .gltf binary): a unicorn horn, a halo,
a helmet... anything made in Blender. They sit on the tracked 3D head and
turn with it; a hidden head shape hides the parts that are behind your head.

Model units: metres, Y up, front = +Z (glTF default, Blender export default).
"""
from __future__ import annotations

import json
import math
import struct

import cv2
import moderngl
import numpy as np

from .avatar import AvatarRenderer
from .gl import context

ANCHORS3D = {
    "head_top": (0.0, -11.5, 0.0),
    "forehead": (0.0, -7.2, -9.2),
    "eyes": (0.0, -3.1, -9.6),
    "nose": (0.0, 0.3, -11.0),
    "mouth": (0.0, 3.8, -9.2),
    "chin": (0.0, 7.8, -8.4),
    "head": (0.0, 0.0, 0.0),
}

OCC_VS = """
#version 330
uniform mat4 mvp; in vec3 in_pos;
void main(){ gl_Position = mvp * vec4(in_pos, 1.0); }
"""
OCC_FS = """
#version 330
out vec4 f; void main(){ f = vec4(0.0); }
"""


def k_projection(K, w, h, near=1.0, far=1000.0):
    """OpenGL projection matching camera intrinsics (units: cm)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([
        [2 * fx / w, 0, 1 - 2 * cx / w, 0],
        [0, 2 * fy / h, 2 * cy / h - 1, 0],
        [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
        [0, 0, -1, 0]], np.float64)


def _ellipsoid(a=8.0, b=10.2, c=12.0, n=24):
    pts, idx = [], []
    for i in range(n + 1):
        th = math.pi * i / n
        for j in range(n):
            ph = 2 * math.pi * j / n
            pts.append((a * math.sin(th) * math.cos(ph), c * math.cos(th), b * math.sin(th) * math.sin(ph)))
    for i in range(n):
        for j in range(n):
            p0, p1 = i * n + j, i * n + (j + 1) % n
            q0, q1 = p0 + n, p1 + n
            idx += [p0, q0, p1, p1, q0, q1]
    return np.array(pts, np.float32), np.array(idx, np.uint32)


class Accessory:
    def __init__(self, path):
        self.r = AvatarRenderer(path, allow_plain=True)
        self.ctx = context()
        self.occ = self.ctx.program(vertex_shader=OCC_VS, fragment_shader=OCC_FS)
        v, i = _ellipsoid()
        v[:, 1] -= 1.0
        v[:, 2] += 0.5
        self.occ_vao = self.ctx.vertex_array(self.occ, [(self.ctx.buffer(v.tobytes()), "3f", "in_pos")],
                                             index_buffer=self.ctx.buffer(i.tobytes()), index_element_size=4)
        G = self.r.prepare()
        # model bounds -> centre the model on its own base
        mins, maxs = [], []
        for p in self.r.prims:
            pos = (G[p["node"]][:3, :3] @ p["base"].T).T + G[p["node"]][:3, 3]
            mins.append(pos.min(0))
            maxs.append(pos.max(0))
        self.lo, self.hi = np.min(mins, 0), np.max(maxs, 0)
        self.G = G

    def render(self, out, st, p, alpha):
        h, w = out.shape[:2]
        S = np.diag([1.0, -1.0, -1.0])
        R, _ = cv2.Rodrigues(st.rvec.reshape(3, 1))
        head = np.eye(4)
        head[:3, :3] = R
        head[:3, 3] = st.tvec
        # model (m, glTF) -> head (cm): scale, flip, place at anchor, user tweaks
        sc = float(p.get("size", 1.0)) * 100.0
        rot = cv2.Rodrigues(np.radians([[float(p.get("rot_x", 0))], [float(p.get("rot_y", 0))], [float(p.get("rot_z", 0))]]))[0]
        A = np.array(ANCHORS3D.get(p.get("anchor", "head_top"), ANCHORS3D["head_top"])) + \
            np.array([float(p.get("offset_x", 0)), float(p.get("offset_y", 0)), float(p.get("offset_z", 0))])
        base = np.eye(4)
        centre = np.array([(self.lo[0] + self.hi[0]) / 2, self.lo[1], (self.lo[2] + self.hi[2]) / 2])
        base[:3, 3] = -centre
        M = np.eye(4)
        M[:3, :3] = S @ rot * sc
        M[:3, 3] = A
        model = head @ M @ base
        cv2gl = np.diag([1.0, -1.0, -1.0, 1.0])
        proj = k_projection(st.K, w, h)
        vp = (proj @ cv2gl).astype(np.float32)
        root = model.astype(np.float32)
        occ_mvp = (proj @ cv2gl @ head).astype(np.float32)

        def pre():
            if not p.get("occlude", True):
                return
            self.r.fbo.color_mask = (False, False, False, False)
            self.occ["mvp"].write(occ_mvp.T.tobytes())
            self.ctx.disable(moderngl.CULL_FACE)
            self.occ_vao.render()
            self.r.fbo.color_mask = (True, True, True, True)
        # only read back the area the model can cover
        corners = np.array([[x, y, z, 1] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1])
                            for z in (self.lo[2], self.hi[2])])
        cam = (cv2gl @ model @ corners.T)
        if (cam[2] >= -1).any():
            return  # behind the camera
        clip = proj @ cam
        xy = clip[:2] / clip[3]
        px = (xy[0] * 0.5 + 0.5) * w
        py = (1 - (xy[1] * 0.5 + 0.5)) * h
        x0, x1 = int(max(0, px.min() - 4)), int(min(w, px.max() + 4))
        y0, y1 = int(max(0, py.min() - 4)), int(min(h, py.max() + 4))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        img = self.r._draw(w, h, vp, root, self.G, pre=pre, read=(x0, y0, x1, y1))
        am = (img[..., 3:4].astype(np.float32) / 255.0) * alpha
        dst = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (dst * (1 - am) + img[..., :3].astype(np.float32) * am).astype(np.uint8)


# ----------------------------------------------------------------------------
# Tiny GLB writer (for the built-in accessories, generated in code)
# ----------------------------------------------------------------------------
def write_glb(path, meshes):
    """meshes: list of (positions Nx3, normals Nx3, indices Mx3, rgba)."""
    bin_parts, views, accessors, gl_meshes, materials, nodes = [], [], [], [], [], []
    off = 0

    def add(arr, target, comp, typ):
        nonlocal off
        b = arr.tobytes()
        pad = (-len(b)) % 4
        bin_parts.append(b + b"\0" * pad)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b), "target": target})
        off += len(b) + pad
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": len(arr), "type": typ}
        if typ == "VEC3":
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for mi, (pos, nrm, idx, rgba) in enumerate(meshes):
        a_p = add(pos.astype(np.float32), 34962, 5126, "VEC3")
        a_n = add(nrm.astype(np.float32), 34962, 5126, "VEC3")
        a_i = add(idx.astype(np.uint32).reshape(-1), 34963, 5125, "SCALAR")
        materials.append({"pbrMetallicRoughness": {"baseColorFactor": list(rgba), "metallicFactor": 0.1, "roughnessFactor": 0.6},
                          "doubleSided": True})
        gl_meshes.append({"primitives": [{"attributes": {"POSITION": a_p, "NORMAL": a_n}, "indices": a_i, "material": mi}]})
        nodes.append({"mesh": mi})
    binb = b"".join(bin_parts)
    j = {"asset": {"version": "2.0", "generator": "Veil"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
         "nodes": nodes, "meshes": gl_meshes, "materials": materials, "accessors": accessors, "bufferViews": views,
         "buffers": [{"byteLength": len(binb)}]}
    jb = json.dumps(j).encode()
    jb += b" " * ((-len(jb)) % 4)
    total = 12 + 8 + len(jb) + 8 + len(binb)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A) + jb)
        f.write(struct.pack("<II", len(binb), 0x004E4942) + binb)


def lathe(profile, n=32, twist=0.0):
    """Surface of revolution around Y. profile: [(radius, y)]."""
    pts, nrm, idx = [], [], []
    for i, (r, y) in enumerate(profile):
        for j in range(n):
            a = 2 * math.pi * j / n + twist * y
            pts.append((r * math.cos(a), y, r * math.sin(a)))
            nrm.append((math.cos(a), 0.25, math.sin(a)))
    for i in range(len(profile) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            idx += [(a, a + n, b), (b, a + n, b + n)]
    nrm = np.array(nrm)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.array(pts), nrm, np.array(idx)
