"""3D avatar (VRM 0.x / 1.0 - e.g. made for free in VRoid Studio).

Driven by the tracker:
  * head + neck   <- 360° head pose (works even with your back to the camera)
  * face          <- 52 face blendshapes (blink, mouth, brows, smile, eyes)
  * chest + arms  <- body model (shoulders, elbows, wrists)
  * idle breathing when nothing moves, so the avatar never freezes

Rendered on the GPU (moderngl): skinning in the vertex shader, toon shading.
"""
from __future__ import annotations

import json
import math
import os
import struct

import cv2
import moderngl
import numpy as np

from .gl import context, look_at, mat_to_quat, perspective, quat_to_mat, shortest_arc, slerp

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NORM_MAX = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}

# MediaPipe blendshapes -> VRM expressions
def map_expressions(b):
    g = lambda k: float(b.get(k, 0.0))
    smile = (g("mouthSmileLeft") + g("mouthSmileRight")) / 2
    frown = (g("mouthFrownLeft") + g("mouthFrownRight")) / 2
    brow_down = (g("browDownLeft") + g("browDownRight")) / 2
    wide = (g("eyeWideLeft") + g("eyeWideRight")) / 2
    jaw = g("jawOpen")
    e = {
        "blinkLeft": np.clip((g("eyeBlinkLeft") - 0.15) / 0.55, 0, 1),
        "blinkRight": np.clip((g("eyeBlinkRight") - 0.15) / 0.55, 0, 1),
        "aa": np.clip(jaw * 1.6 - g("mouthFunnel") * 0.5, 0, 1),
        "oh": np.clip(g("mouthFunnel") * 1.6, 0, 1),
        "ou": np.clip(g("mouthPucker") * 1.4, 0, 1),
        "ee": np.clip((g("mouthStretchLeft") + g("mouthStretchRight")) * 1.2, 0, 1),
        "ih": np.clip(smile * 0.6 * (1 - jaw), 0, 1),
        "happy": np.clip((smile - 0.25) * 1.6, 0, 1),
        "angry": np.clip((brow_down - 0.2) * 1.8, 0, 1),
        "sad": np.clip((frown - 0.15) * 2.0, 0, 1),
        "surprised": np.clip((g("browInnerUp") * 0.6 + wide) - 0.35, 0, 1),
    }
    # eyes look direction (person's left = avatar's left)
    e["_look_x"] = (g("eyeLookOutLeft") - g("eyeLookInLeft") + g("eyeLookInRight") - g("eyeLookOutRight")) / 2
    e["_look_y"] = ((g("eyeLookUpLeft") + g("eyeLookUpRight")) - (g("eyeLookDownLeft") + g("eyeLookDownRight"))) / 2
    return e


class ExprCalib:
    """Learns the range of YOUR face (how far you open the mouth, how wide you
    smile, how open your eyes are) and maps it to 0..1. Uses the face
    blendshapes AND the geometry of the face mesh, whichever is stronger."""

    def __init__(self):
        self.lo, self.hi = {}, {}

    def norm(self, k, v, min_range=0.25, lo0=0.0, hi0=None):
        lo = self.lo.get(k, lo0)
        hi = self.hi.get(k, lo0 + min_range if hi0 is None else hi0)
        # neutral: slowly follows the lowest values; max: remembers peaks, slowly forgets
        lo = lo + (v - lo) * (0.02 if v < lo + 0.05 else 0.003)
        hi = max(hi * 0.9995 + lo * 0.0005, v)
        self.lo[k], self.hi[k] = lo, hi
        return float(np.clip((v - lo) / max(hi - lo, min_range), 0, 1))

    def __call__(self, blend, face3):
        e = map_expressions(blend or {})
        b = blend or {}
        if b:
            e["blinkLeft"] = max(e["blinkLeft"], self.norm("bl", b.get("eyeBlinkLeft", 0)) ** 1.5)
            e["blinkRight"] = max(e["blinkRight"], self.norm("br", b.get("eyeBlinkRight", 0)) ** 1.5)
            e["aa"] = max(e["aa"], self.norm("jaw", b.get("jawOpen", 0), 0.3))
            sm = (b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2
            e["happy"] = max(e["happy"], float(np.clip((self.norm("smile", sm, 0.3) - 0.2) / 0.8, 0, 1)))
        if face3 is not None and len(face3) >= 468:
            P = face3[:, :2]
            d = lambda a, c: float(np.linalg.norm(P[a] - P[c]))
            ear_l = d(386, 374) / max(d(263, 362), 1e-6)   # eye openness (person's left)
            ear_r = d(159, 145) / max(d(33, 133), 1e-6)
            mar = d(13, 14) / max(d(61, 291), 1e-6)         # mouth openness
            wide = d(61, 291) / max(d(234, 454), 1e-6)      # smile width
            # eyes: 1 = closed
            ol = self.norm("ear_l", ear_l, 0.08, 0.12, 0.28)
            orr = self.norm("ear_r", ear_r, 0.08, 0.12, 0.28)
            e["blinkLeft"] = max(e["blinkLeft"], float(np.clip((0.45 - ol) / 0.35, 0, 1)))
            e["blinkRight"] = max(e["blinkRight"], float(np.clip((0.45 - orr) / 0.35, 0, 1)))
            e["aa"] = max(e["aa"], self.norm("mar", mar, 0.25, 0.02, 0.5) ** 0.9)
            e["happy"] = max(e["happy"], float(np.clip((self.norm("wide", wide, 0.06, 0.36, 0.46) - 0.35) / 0.55, 0, 1)))
        # eyes: where the irises really are (more precise than the blendshape guess)
        if face3 is not None and len(face3) >= 478:
            P = face3[:, :2]
            gx, gy = [], []
            for iris, a, c, up, dn in ((468, 33, 133, 159, 145), (473, 263, 362, 386, 374)):
                ax = P[c] - P[a]
                L = float(np.linalg.norm(ax)) + 1e-6
                u = ax / L
                rel = P[iris] - (P[a] + P[c]) / 2
                gx.append(float(rel @ u) / L)
                gy.append(float((P[iris] - (P[up] + P[dn]) / 2) @ np.array([-u[1], u[0]])) / L)
            # person's left/right eye axes point opposite ways -> flip the second one
            x = (gx[0] - gx[1]) / 2
            y = (gy[0] - gy[1]) / 2
            cx = self.lo.get("gx0", x) * 0.995 + x * 0.005     # learn your "looking straight" point
            cy = self.lo.get("gy0", y) * 0.995 + y * 0.005
            self.lo["gx0"], self.lo["gy0"] = cx, cy
            if max(e.get("blinkLeft", 0), e.get("blinkRight", 0)) < 0.5:
                e["_look_x"] = float(np.clip((x - cx) / 0.18, -1, 1))
                e["_look_y"] = float(np.clip(-(y - cy) / 0.08, -1, 1))
        # laughing = mouth open + smiling at once
        e["happy"] = max(e["happy"], min(e["aa"], e["happy"] + 0.3) if e["happy"] > 0.3 else 0.0)
        # avoid blinking while smiling hard squints both eyes on some models: keep it natural
        return e


# ------------------------------------------------------------------ loading
def _trs(n):
    if "matrix" in n:
        return np.array(n["matrix"], np.float64).reshape(4, 4).T
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(n.get("rotation", [0, 0, 0, 1])) @ np.diag(n.get("scale", [1, 1, 1]))
    M[:3, 3] = n.get("translation", [0, 0, 0])
    return M


class VRM:
    def __init__(self, path, allow_plain=False):
        data = open(path, "rb").read()
        magic, _, _ = struct.unpack("<III", data[:12])
        if magic != 0x46546C67:
            raise ValueError("Not a .vrm / .glb file")
        pos, self.j, self.bin = 12, None, b""
        while pos < len(data):
            ln, typ = struct.unpack("<II", data[pos:pos + 8])
            chunk = data[pos + 8:pos + 8 + ln]
            if typ == 0x4E4F534A:
                self.j = json.loads(chunk.decode("utf-8"))
            elif typ == 0x004E4942:
                self.bin = chunk
            pos += 8 + ln
        j = self.j
        ext = j.get("extensions", {})
        self.version = 1 if "VRMC_vrm" in ext else 0
        self.plain = "VRMC_vrm" not in ext and "VRM" not in ext
        if self.plain and not allow_plain:
            raise ValueError("This .glb is not a VRM avatar")
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.nodes = j["nodes"]
        self.parent = {}
        for i, n in enumerate(self.nodes):
            for c in n.get("children", []):
                self.parent[c] = i
        self.local_rest = [_trs(n) for n in self.nodes]
        self.order = []
        roots = j["scenes"][j.get("scene", 0)]["nodes"] if j.get("scenes") else [i for i in range(len(self.nodes)) if i not in self.parent]

        def walk(i):
            self.order.append(i)
            for c in self.nodes[i].get("children", []):
                walk(c)
        for r in roots:
            walk(r)
        self.global_rest = self._globals({})
        # humanoid bones
        if self.plain:
            self.bones, self.expr, self.textures, self.constraints, self.aims = {}, {}, {}, [], []
            return
        if self.version == 1:
            hb = ext["VRMC_vrm"]["humanoid"]["humanBones"]
            self.bones = {k: v["node"] for k, v in hb.items()}
        else:
            self.bones = {b["bone"]: b["node"] for b in ext["VRM"]["humanoid"]["humanBones"]}
        # expressions -> [(mesh, target, weight)]
        self.expr = {}
        if self.version == 1:
            ex = ext["VRMC_vrm"].get("expressions", {})
            for group in ("preset", "custom"):
                for name, e in ex.get(group, {}).items():
                    binds = [(self.nodes[b["node"]].get("mesh"), b["index"], float(b.get("weight", 1)))
                             for b in e.get("morphTargetBinds", [])]
                    self.expr[name] = [b for b in binds if b[0] is not None]
        else:
            m0 = {"a": "aa", "i": "ih", "u": "ou", "e": "ee", "o": "oh", "blink": "blink", "blink_l": "blinkLeft",
                  "blink_r": "blinkRight", "joy": "happy", "angry": "angry", "sorrow": "sad", "fun": "relaxed"}
            for g in ext["VRM"].get("blendShapeMaster", {}).get("blendShapeGroups", []):
                name = m0.get((g.get("presetName") or "").lower(), g.get("name", "").lower())
                self.expr[name] = [(b["mesh"], b["index"], float(b.get("weight", 100)) / 100) for b in g.get("binds", [])]
        self.textures = {}
        # VRMC_node_constraint (twist bones etc.): dest follows source by weight
        self.constraints = []
        for i, n in enumerate(self.nodes):
            c = n.get("extensions", {}).get("VRMC_node_constraint", {}).get("constraint", {})
            for kind in ("rotation", "roll"):
                if kind in c:
                    self.constraints.append((i, c[kind]["source"], float(c[kind].get("weight", 1.0))))
        self.aims = []
        AX = {"PositiveX": (1, 0, 0), "NegativeX": (-1, 0, 0), "PositiveY": (0, 1, 0), "NegativeY": (0, -1, 0),
              "PositiveZ": (0, 0, 1), "NegativeZ": (0, 0, -1)}
        for i, n in enumerate(self.nodes):
            c = n.get("extensions", {}).get("VRMC_node_constraint", {}).get("constraint", {})
            if "aim" in c:
                self.aims.append((i, c["aim"]["source"], np.array(AX.get(c["aim"].get("aimAxis", "PositiveX"), (1, 0, 0)), float),
                                  float(c["aim"].get("weight", 1.0))))

    # -------------------------------------------------------------- accessors
    def acc(self, idx):
        a = self.j["accessors"][idx]
        dt = np.dtype(COMP[a["componentType"]])
        n = NCOMP[a["type"]]
        count = a["count"]
        if "bufferView" in a:
            bv = self.j["bufferViews"][a["bufferView"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            stride = bv.get("byteStride", 0)
            if stride and stride != dt.itemsize * n:
                arr = np.ndarray((count, n), dtype=dt, buffer=self.bin, offset=off, strides=(stride, dt.itemsize)).copy()
            else:
                arr = np.frombuffer(self.bin, dtype=dt, count=count * n, offset=off).reshape(count, n).copy()
        else:
            arr = np.zeros((count, n), dt)
        sp = a.get("sparse")
        if sp:
            ib = sp["indices"]
            ibv = self.j["bufferViews"][ib["bufferView"]]
            idt = np.dtype(COMP[ib["componentType"]])
            ind = np.frombuffer(self.bin, dtype=idt, count=sp["count"],
                                offset=ibv.get("byteOffset", 0) + ib.get("byteOffset", 0))
            vb = sp["values"]
            vbv = self.j["bufferViews"][vb["bufferView"]]
            vals = np.frombuffer(self.bin, dtype=dt, count=sp["count"] * n,
                                 offset=vbv.get("byteOffset", 0) + vb.get("byteOffset", 0)).reshape(-1, n)
            arr = arr.copy()
            arr[ind] = vals
        if a.get("normalized") and dt.type in NORM_MAX:
            arr = arr.astype(np.float32) / NORM_MAX[dt.type]
        return arr

    def image(self, idx):
        if idx in self.textures:
            return self.textures[idx]
        tex = self.j["textures"][idx]
        src = tex.get("source")
        img = None
        if src is not None:
            im = self.j["images"][src]
            if "bufferView" in im:
                bv = self.j["bufferViews"][im["bufferView"]]
                raw = np.frombuffer(self.bin, np.uint8, count=bv["byteLength"], offset=bv.get("byteOffset", 0))
                img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None:
            img = np.full((4, 4, 4), 255, np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        if max(img.shape[:2]) > 2048:
            s = 2048 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        self.textures[idx] = img
        return img

    # -------------------------------------------------------------- pose
    def _globals(self, rot_override, local_override=None):
        """rot_override: node -> 3x3 global rotation (bones we pose)."""
        G = [None] * len(self.nodes)
        local_override = local_override or {}
        self._last_local = {}
        for i in self.order:
            p = self.parent.get(i)
            PG = G[p] if p is not None else np.eye(4)
            L = self.local_rest[i].copy()
            if i in rot_override:
                # wanted global rotation -> local rotation
                L[:3, :3] = PG[:3, :3].T @ rot_override[i]
            elif i in local_override:
                L[:3, :3] = local_override[i]
            self._last_local[i] = L[:3, :3]
            G[i] = PG @ L
        return G

    def posed_globals(self, rot_override):
        G = self._globals(rot_override)
        if not (self.constraints or self.aims) or not rot_override:
            return G
        lo = {}
        for dst, src, wgt in self.constraints:
            rest_src = self.local_rest[src][:3, :3]
            delta = rest_src.T @ self._last_local.get(src, rest_src)
            q = mat_to_quat(delta)
            dq = quat_to_mat(slerp(np.array([0, 0, 0, 1.0]), q, wgt))
            lo[dst] = self.local_rest[dst][:3, :3] @ dq
        if not self.aims:
            return self._globals(rot_override, lo)
        G1 = self._globals(rot_override, lo)
        for dst, src, axis, wgt in self.aims:
            p = self.parent.get(dst)
            PR = G1[p][:3, :3] if p is not None else np.eye(3)
            cur = PR @ self.local_rest[dst][:3, :3]
            d_now = cur @ axis
            want = G1[src][:3, 3] - G1[dst][:3, 3]
            if np.linalg.norm(want) < 1e-6:
                continue
            Rg = shortest_arc(d_now, want) @ cur
            q = slerp(mat_to_quat(cur), mat_to_quat(Rg), wgt)
            lo[dst] = PR.T @ quat_to_mat(q)
        return self._globals(rot_override, lo)


VS = """
#version 330
uniform mat4 viewproj;
uniform mat4 root;
uniform sampler2D joints;
uniform int skinned;
uniform mat4 nodemat;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv; in vec4 in_j; in vec4 in_w;
out vec3 v_nrm; out vec2 v_uv;
mat4 J(float i){ int r=int(i); return mat4(texelFetch(joints, ivec2(0,r),0), texelFetch(joints, ivec2(1,r),0),
                                          texelFetch(joints, ivec2(2,r),0), texelFetch(joints, ivec2(3,r),0)); }
void main(){
  mat4 M = nodemat;
  if (skinned==1) { M = J(in_j.x)*in_w.x + J(in_j.y)*in_w.y + J(in_j.z)*in_w.z + J(in_j.w)*in_w.w; }
  vec4 p = root * M * vec4(in_pos,1.0);
  v_nrm = normalize(mat3(root*M) * in_nrm);
  v_uv = in_uv;
  gl_Position = viewproj * p;
}
"""
FS = """
#version 330
uniform sampler2D tex; uniform vec4 color; uniform vec3 shade; uniform int alphamode; uniform float cutoff;
uniform vec3 light;
in vec3 v_nrm; in vec2 v_uv; out vec4 f;
void main(){
  vec4 c = texture(tex, v_uv) * color;
  if (alphamode==1 && c.a < cutoff) discard;
  float nl = dot(normalize(v_nrm), normalize(light));
  float lit = smoothstep(-0.15, 0.15, nl);
  vec3 col = mix(c.rgb*shade, c.rgb, lit);
  float rim = pow(1.0 - max(dot(normalize(v_nrm), vec3(0,0,1)), 0.0), 3.0);
  col += rim * 0.08;
  f = vec4(col, alphamode==0 ? 1.0 : c.a);
}
"""


class AvatarRenderer:
    """Load once, then pose(...) + render(...) every frame."""

    def __init__(self, path, allow_plain=False):
        self.vrm = VRM(path, allow_plain=allow_plain)
        v = self.vrm
        self.ctx = context()
        ctx = self.ctx
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.white = ctx.texture((1, 1), 4, bytes([255, 255, 255, 255]))
        self.gltex = {}
        self.prims = []      # dict per primitive
        self.mesh_weights = {}
        self.fbo = None
        self.size = None
        j = v.j
        # which node uses which mesh / skin
        mesh_nodes = [(i, n["mesh"], n.get("skin")) for i, n in enumerate(v.nodes) if "mesh" in n]
        for node_i, mi, skin in mesh_nodes:
            mesh = j["meshes"][mi]
            for p in mesh["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                a = p["attributes"]
                pos = v.acc(a["POSITION"]).astype(np.float32)
                nrm = v.acc(a["NORMAL"]).astype(np.float32) if "NORMAL" in a else np.tile([0, 0, 1], (len(pos), 1)).astype(np.float32)
                uv = v.acc(a["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in a else np.zeros((len(pos), 2), np.float32)
                jj = v.acc(a["JOINTS_0"]).astype(np.float32) if "JOINTS_0" in a else np.zeros((len(pos), 4), np.float32)
                ww = v.acc(a["WEIGHTS_0"]).astype(np.float32) if "WEIGHTS_0" in a else np.tile([1, 0, 0, 0], (len(pos), 1)).astype(np.float32)
                ww = ww / np.maximum(ww.sum(axis=1, keepdims=True), 1e-6)
                idx = v.acc(p["indices"]).astype(np.uint32).reshape(-1) if "indices" in p else np.arange(len(pos), dtype=np.uint32)
                targets = [v.acc(t["POSITION"]).astype(np.float32) for t in p.get("targets", []) if "POSITION" in t]
                vbo_pos = ctx.buffer(pos.tobytes(), dynamic=bool(targets))
                vbo_rest = ctx.buffer(np.hstack([nrm, uv, jj, ww]).astype(np.float32).tobytes())
                ibo = ctx.buffer(idx.tobytes())
                vao = ctx.vertex_array(self.prog, [(vbo_pos, "3f", "in_pos"), (vbo_rest, "3f 2f 4f 4f", "in_nrm", "in_uv", "in_j", "in_w")],
                                       index_buffer=ibo, index_element_size=4)
                mat = j["materials"][p["material"]] if "material" in p else {}
                pbr = mat.get("pbrMetallicRoughness", {})
                ti = pbr.get("baseColorTexture", {}).get("index")
                mt = mat.get("extensions", {}).get("VRMC_materials_mtoon", {})
                shade = mt.get("shadeColorFactor", [0.82, 0.78, 0.86])
                if self.vrm.version == 0:
                    shade = [0.8, 0.76, 0.84]
                am = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}.get(mat.get("alphaMode", "OPAQUE"), 0)
                self.prims.append(dict(vao=vao, vbo=vbo_pos, base=pos, targets=targets, mesh=mi, node=node_i, skin=skin,
                                       tex=self._tex(ti), color=pbr.get("baseColorFactor", [1, 1, 1, 1]),
                                       shade=np.clip(np.array(shade[:3]) / max(1e-3, max(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])), 0, 1),
                                       alpha=am, cutoff=float(mat.get("alphaCutoff", 0.5)),
                                       double=bool(mat.get("doubleSided", False)), dirty=False))
        self.skins = j.get("skins", [])
        self.ibm = [v.acc(s["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) if "inverseBindMatrices" in s
                    else np.tile(np.eye(4), (len(s["joints"]), 1, 1)) for s in self.skins]
        self.joint_tex = [ctx.texture((4, len(s["joints"])), 4, dtype="f4") for s in self.skins]
        for t in self.joint_tex:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        # pose state (smoothed)
        self.q = {}           # bone -> quaternion (global delta)
        self.expr_w = {}
        self.t0 = 0.0
        g = self.vrm.global_rest
        hb = self.vrm.bones
        self.head_pos = g[hb["head"]][:3, 3] if "head" in hb else np.array([0, 1.4, 0])
        self.G = g
        self.flip = self.vrm.version == 0   # VRM 0.x faces -Z

    def _tex(self, ti):
        if ti is None:
            return self.white
        if ti not in self.gltex:
            img = self.vrm.image(ti)
            t = self.ctx.texture((img.shape[1], img.shape[0]), 4, np.ascontiguousarray(img[::-1]).tobytes())
            t.build_mipmaps()
            t.repeat_x = t.repeat_y = True
            self.gltex[ti] = t
        return self.gltex[ti]

    # -------------------------------------------------------------- driving
    def _set(self, bone, R, k):
        if bone not in self.vrm.bones:
            return
        q = mat_to_quat(R)
        self.q[bone] = slerp(self.q.get(bone, np.array([0, 0, 0, 1.0])), q, k)

    FINGERS = {"Thumb": [(1, 2), (2, 3), (3, 4)], "Index": [(5, 6), (6, 7), (7, 8)], "Middle": [(9, 10), (10, 11), (11, 12)],
               "Ring": [(13, 14), (14, 15), (15, 16)], "Little": [(17, 18), (18, 19), (19, 20)]}

    def _finger_bones(self, side, finger):
        if finger == "Thumb":
            names = ["Metacarpal", "Proximal", "Distal"] if self.vrm.version == 1 else ["Proximal", "Intermediate", "Distal"]
        else:
            names = ["Proximal", "Intermediate", "Distal"]
        return [f"{side}{finger}{n}" for n in names]

    def _drive_hand(self, side, s_, hand, S, smooth):
        hb, G = self.vrm.bones, self.vrm.global_rest
        F = np.diag([-1.0, 1.0, -1.0]) if self.flip else np.eye(3)
        pos = lambda b: F @ G[hb[b]][:3, 3]
        hand_b = f"{side}Hand"
        need = [hand_b, f"{side}MiddleProximal", f"{side}IndexProximal", f"{side}LittleProximal"]
        if not all(b in hb for b in need):
            return
        W = hand["world"]
        tgt_dir = S @ (W[9] - W[0])
        tgt_side = S @ (W[5] - W[17])
        rest_dir = pos(f"{side}MiddleProximal") - pos(hand_b)
        rest_side = pos(f"{side}IndexProximal") - pos(f"{side}LittleProximal")

        def frame(d, sd):
            d = d / (np.linalg.norm(d) + 1e-9)
            sd = sd - d * (sd @ d)
            sd = sd / (np.linalg.norm(sd) + 1e-9)
            return np.column_stack([d, sd, np.cross(d, sd)])
        Rh = frame(tgt_dir, tgt_side) @ frame(rest_dir, rest_side).T
        self._set(hand_b, Rh, smooth)
        for finger, pairs in self.FINGERS.items():
            bones = self._finger_bones(side, finger)
            if not all(b in hb for b in bones):
                continue
            for i, (a, b) in enumerate(pairs):
                bone = bones[i]
                if i + 1 < len(bones):
                    rd = pos(bones[i + 1]) - pos(bone)
                else:
                    rd = pos(bone) - pos(bones[i - 1])
                cur = Rh @ (rd / (np.linalg.norm(rd) + 1e-9))
                tg = S @ (W[b] - W[a])
                self._set(bone, shortest_arc(cur, tg) @ Rh, min(0.85, smooth + 0.2))

    def _relax_hand(self, side):
        """Hand not seen: let it follow the forearm, fingers softly curled."""
        hb = self.vrm.bones
        lo = f"{side}LowerArm"
        if f"{side}Hand" not in hb:
            return
        q_arm = self.q.get(lo, np.array([0, 0, 0, 1.0]))
        self.q[f"{side}Hand"] = slerp(self.q.get(f"{side}Hand", q_arm), q_arm, 0.25)
        qh = self.q[f"{side}Hand"]
        sgn = 1.0 if side == "left" else -1.0
        for finger in self.FINGERS:
            for i, b in enumerate(self._finger_bones(side, finger)):
                if b not in hb:
                    continue
                curl = 0.0 if finger == "Thumb" else 0.25 * (i + 1)
                # curl around the hand's forward axis (fingers bend toward the palm)
                Rc = cv2.Rodrigues(np.array([[0.0], [0.0], [-sgn * curl]]))[0]
                tgt = mat_to_quat(quat_to_mat(qh) @ Rc)
                self.q[b] = slerp(self.q.get(b, qh), tgt, 0.25)

    def drive(self, head_R_cam=None, blend=None, body=None, t=0.0, smooth=0.55, hands=None, face3=None):
        """head_R_cam: head rotation in camera coords (x right, y down, z away).
        body: dict of body-model world points (metres, camera axes) or None."""
        S = np.diag([1.0, -1.0, -1.0])
        F = np.diag([-1.0, 1.0, -1.0]) if self.flip else np.eye(3)   # VRM0 is turned around
        breathe = 0.02 * math.sin(t * 1.6)
        # head + neck
        if head_R_cam is not None:
            Rg = S @ head_R_cam @ S
            q = mat_to_quat(Rg)
            self._set("neck", quat_to_mat(slerp(np.array([0, 0, 0, 1.0]), q, 0.35)), smooth)
            self._set("head", Rg, smooth)
        # chest from shoulders (lean / twist), arms from elbows + wrists
        rest_dirs = {}
        G = self.vrm.global_rest
        hb = self.vrm.bones

        def rest_dir(a, b):
            if a in hb and b in hb:
                d = (F @ (G[hb[b]][:3, 3] - G[hb[a]][:3, 3]))
                return d / (np.linalg.norm(d) + 1e-9)
            return None
        def frame(side_v, up_v):
            u = up_v / (np.linalg.norm(up_v) + 1e-9)
            sd = side_v - u * (side_v @ u)
            sd = sd / (np.linalg.norm(sd) + 1e-9)
            return np.column_stack([sd, u, np.cross(sd, u)])
        I4 = np.array([0, 0, 0, 1.0])
        chest_R = hips_R = np.eye(3)
        if body and all(k in body for k in ("shoulder_l", "shoulder_r", "hip_l", "hip_r")):
            sh_c = (body["shoulder_l"] + body["shoulder_r"]) / 2
            hp_c = (body["hip_l"] + body["hip_r"]) / 2
            up_v = S @ (sh_c - hp_c)
            # whole-body turn + lean comes from the hips, the rest of the twist from the chest
            hips_R = frame(S @ (body["hip_l"] - body["hip_r"]), up_v)
            chest_R = frame(S @ (body["shoulder_l"] - body["shoulder_r"]), up_v)
            hips_R = quat_to_mat(slerp(I4, mat_to_quat(hips_R), 0.85))
            chest_R = quat_to_mat(slerp(I4, mat_to_quat(chest_R), 0.9))
        elif body and all(k in body for k in ("shoulder_l", "shoulder_r")):
            sv = S @ (body["shoulder_l"] - body["shoulder_r"])
            sv[1] *= 0.6
            chest_R = shortest_arc(np.array([1.0, 0, 0]), sv)
        chest_R = chest_R @ cv2.Rodrigues(np.array([[breathe], [0.0], [0.0]]))[0]
        self._set("hips", hips_R, smooth)
        self._set("spine", quat_to_mat(slerp(mat_to_quat(hips_R), mat_to_quat(chest_R), 0.5)), smooth)
        self._set("chest", chest_R, smooth)
        for side, s in (("left", "l"), ("right", "r")):
            up = f"{side}UpperArm"
            lo = f"{side}LowerArm"
            d_up = rest_dir(up, lo)
            d_lo = rest_dir(lo, f"{side}Hand")
            if d_up is None:
                continue
            tgt_up = tgt_lo = None
            if body and all(k in body for k in (f"shoulder_{s}", f"elbow_{s}", f"wrist_{s}")):
                tgt_up = S @ (body[f"elbow_{s}"] - body[f"shoulder_{s}"])
                tgt_lo = S @ (body[f"wrist_{s}"] - body[f"elbow_{s}"])
            if tgt_up is None:
                # relaxed arms instead of the T-pose
                sx = 1.0 if (d_up[0] > 0) else -1.0
                tgt_up = np.array([0.32 * sx, -1.0, 0.08])
                tgt_lo = np.array([0.18 * sx, -1.0, 0.25])
            Rup = shortest_arc(d_up, tgt_up)
            self._set(up, Rup, smooth)
            if d_lo is not None:
                self._set(lo, shortest_arc(d_lo, tgt_lo), smooth)
        # legs + feet (the body solver also gives a sensible guess for hidden legs)
        if body and all(k in body for k in ("hip_l", "hip_r")):
            vis = body.get("_vis", {})
            solved = "_conf" in body
            for side, s_ in (("left", "l"), ("right", "r")):
                if not (solved or all(vis.get(f"{j}_{s_}", 0) > 0.6 for j in ("hip", "knee", "ankle"))):
                    continue
                if not all(f"{j}_{s_}" in body for j in ("hip", "knee", "ankle")):
                    continue
                du = rest_dir(f"{side}UpperLeg", f"{side}LowerLeg")
                dl = rest_dir(f"{side}LowerLeg", f"{side}Foot")
                if du is not None:
                    self._set(f"{side}UpperLeg", shortest_arc(du, S @ (body[f"knee_{s_}"] - body[f"hip_{s_}"])), smooth)
                if dl is not None:
                    Rl = shortest_arc(dl, S @ (body[f"ankle_{s_}"] - body[f"knee_{s_}"]))
                    self._set(f"{side}LowerLeg", Rl, smooth)
                    df = rest_dir(f"{side}Foot", f"{side}Toes")
                    if df is not None and f"toe_{s_}" in body:
                        tf = S @ (body[f"toe_{s_}"] - body[f"ankle_{s_}"])
                        cur = Rl @ df
                        self._set(f"{side}Foot", shortest_arc(cur, tf) @ Rl, smooth)
        # hands + fingers
        for side, s_ in (("left", "l"), ("right", "r")):
            if hands and s_ in hands:
                self._drive_hand(side, s_, hands[s_], S, smooth)
            else:
                self._relax_hand(side)
        # expressions
        if blend or face3 is not None:
            if not hasattr(self, "calib"):
                self.calib = ExprCalib()
            e = self.calib(blend, face3)
            for k, v in e.items():
                if k.startswith("_"):
                    continue
                fast = k.startswith("blink")      # blinks must be instant
                self.expr_w[k] = self.expr_w.get(k, 0.0) * (0.1 if fast else 0.3) + float(v) * (0.9 if fast else 0.7)
            yaw = float(np.clip(e["_look_x"], -1, 1)) * 0.3
            pitch = float(np.clip(e["_look_y"], -1, 1)) * 0.2
            Re = cv2.Rodrigues(np.array([[-pitch], [yaw], [0.0]]))[0]
            if head_R_cam is not None:
                Re = (S @ head_R_cam @ S) @ Re
            self._set("leftEye", Re, 0.7)
            self._set("rightEye", Re, 0.7)
        else:
            # idle blink so the avatar looks alive
            ph = (t % 4.0)
            bl = 1.0 if ph < 0.12 else 0.0
            for k in list(self.expr_w):
                self.expr_w[k] *= 0.8
            self.expr_w["blink"] = bl

    # -------------------------------------------------------------- render
    def render(self, w, h, framing=1.0, full_body=False):
        ctx = self.ctx
        if self.size != (w, h):
            self.fbo = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4)],
                                       depth_attachment=ctx.depth_renderbuffer((w, h)))
            self.size = (w, h)
        v = self.vrm
        F = np.diag([-1.0, 1.0, -1.0]) if self.flip else np.eye(3)
        over = {}
        G0 = v.global_rest
        for bone, q in self.q.items():
            n = v.bones[bone]
            over[n] = F.T @ quat_to_mat(q) @ F @ G0[n][:3, :3]
        G = v.posed_globals(over)
        # morph weights per mesh
        weights = {}
        for name, val in self.expr_w.items():
            if val < 0.01:
                continue
            for mi, ti, wt in v.expr.get(name, []):
                weights.setdefault(mi, {})
                weights[mi][ti] = min(1.0, weights[mi].get(ti, 0.0) + val * wt)
        for p in self.prims:
            ws = weights.get(p["mesh"])
            if p["targets"] and (ws or p["dirty"]):
                pos = p["base"].copy()
                for ti, wv in (ws or {}).items():
                    if ti < len(p["targets"]):
                        pos += p["targets"][ti] * wv
                p["vbo"].write(pos.tobytes())
                p["dirty"] = bool(ws)
        for si, s in enumerate(self.skins):
            mats = np.stack([G[jn] @ self.ibm[si][k] for k, jn in enumerate(s["joints"])])  # (n,4,4)
            cols = mats.transpose(0, 2, 1).reshape(len(s["joints"]), 16).astype(np.float32)  # column-major rows
            self.joint_tex[si].write(cols.tobytes())
        # camera: head and shoulders
        hp = F @ self.head_pos
        aspect = w / h
        if full_body:
            cy = hp[1] * 0.52
            dist = hp[1] * 2.3 * framing
            eye = np.array([0, cy + 0.05, dist])
            view = look_at(eye, [0, cy, 0])
        else:
            dist = 0.95 * framing
            eye = np.array([0, hp[1] + 0.02, dist])
            view = look_at(eye, [0, hp[1] - 0.04, 0])
        proj = perspective(30, aspect, 0.05, 20)
        vp = (proj @ view)
        root = np.eye(4, dtype=np.float32)
        root[:3, :3] = F
        self.last_vp, self.last_root, self.last_G = vp, root, G
        return self._draw(w, h, vp, root, G)

    def prepare(self, rot_override=None):
        """Pose + morphs + joints without drawing (used by 3D accessories)."""
        G = self.vrm.posed_globals(rot_override or {}) if not self.vrm.plain else self.vrm.global_rest
        self.G = G
        for si, s in enumerate(self.skins):
            mats = np.stack([G[jn] @ self.ibm[si][k] for k, jn in enumerate(s["joints"])])
            self.joint_tex[si].write(mats.transpose(0, 2, 1).reshape(len(s["joints"]), 16).astype(np.float32).tobytes())
        return G

    def _draw(self, w, h, vp, root, G, pre=None, read=None):
        ctx = self.ctx
        if self.size != (w, h):
            self.fbo = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4)],
                                       depth_attachment=ctx.depth_renderbuffer((w, h)))
            self.size = (w, h)
        self.fbo.use()
        ctx.clear(0, 0, 0, 0)
        ctx.enable(moderngl.DEPTH_TEST)
        self.prog["viewproj"].write(vp.T.astype(np.float32).tobytes())
        self.prog["root"].write(root.T.astype(np.float32).tobytes())
        self.prog["light"].value = (0.3, 0.6, 0.8)
        self.prog["joints"].value = 1
        self.prog["tex"].value = 0
        if pre is not None:
            pre()
        for passno in (0, 1):
            for p in self.prims:
                blend = p["alpha"] == 2
                if (passno == 0) == blend:
                    continue
                if blend:
                    ctx.enable(moderngl.BLEND)
                    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                else:
                    ctx.disable(moderngl.BLEND)
                if p["double"]:
                    ctx.disable(moderngl.CULL_FACE)
                else:
                    ctx.enable(moderngl.CULL_FACE)
                ctx.front_face = "ccw"
                if p["skin"] is not None:
                    self.joint_tex[p["skin"]].use(1)
                    self.prog["skinned"].value = 1
                else:
                    self.prog["skinned"].value = 0
                self.prog["nodemat"].write(G[p["node"]].T.astype(np.float32).tobytes())
                p["tex"].use(0)
                self.prog["color"].value = tuple(p["color"])
                self.prog["shade"].value = tuple(float(x) for x in p["shade"])
                self.prog["alphamode"].value = p["alpha"]
                self.prog["cutoff"].value = p["cutoff"]
                p["vao"].render()
        ctx.disable(moderngl.BLEND)
        if read is None:
            raw = self.fbo.read(components=4)
            img = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[::-1]
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
        x0, y0, x1, y1 = read
        raw = self.fbo.read(viewport=(x0, h - y1, x1 - x0, y1 - y0), components=4)
        img = np.frombuffer(raw, np.uint8).reshape(y1 - y0, x1 - x0, 4)[::-1]
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)

    def head_screen(self, w, h):
        """Pixel position + size (px of ~16 cm) of the avatar's head in the last render."""
        v = self.vrm
        if "head" not in v.bones:
            return None
        p = self.last_G[v.bones["head"]][:3, 3] + np.array([0, 0.08, 0])
        q = np.array([p[0], p[1] + 0.16, p[2], 1.0])
        pp = []
        for pt in (np.append(p, 1.0), q):
            c = self.last_vp @ self.last_root @ pt
            pp.append(((c[0] / c[3] * 0.5 + 0.5) * w, (1 - (c[1] / c[3] * 0.5 + 0.5)) * h))
        (x, y), (_, y2) = pp
        return x, y, abs(y - y2)
