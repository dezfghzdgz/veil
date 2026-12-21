"""Builds Veil's own original avatars (Ember, Yoru, Holly).

Skeleton, face and base body come from pixiv's free VRM sample (modification and
redistribution allowed). Hair shape, hair colours, eyes, clothes and accessories
are designed here. Run:  PYTHONPATH=. python tools/make_avatars.py
"""
import copy, json, os, shutil, struct, sys
import cv2
import numpy as np
from app.gl import context

SRC = "app/builtin_filters/mika/model.vrm"
A = lambda *x: np.array(x, np.float64)
rgb = lambda h: A(*[int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0


class Doc:
    def __init__(self, path):
        d = open(path, "rb").read()
        n = struct.unpack("<I", d[12:16])[0]
        self.j = json.loads(d[20:20 + n])
        b = d[20 + n + 8:]
        self.views = [b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in self.j["bufferViews"]]
        self.J = self.j["skins"][0]["joints"]
        hb = self.j["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        self.bone = {k: self.J.index(v["node"]) for k, v in hb.items() if v["node"] in self.J}
        self.meshes_new = []

    def acc(self, i):
        a = self.j["accessors"][i]
        v = self.j["bufferViews"][a["bufferView"]]
        t = {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[a["componentType"]]
        c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        assert v.get("byteStride", np.dtype(t).itemsize * c) == np.dtype(t).itemsize * c
        return np.frombuffer(self.views[a["bufferView"]], t, a["count"] * c, a.get("byteOffset", 0)).reshape(-1, c).copy()

    def put(self, i, arr):
        a = self.j["accessors"][i]
        b = bytearray(self.views[a["bufferView"]])
        raw = arr.astype("<f4").tobytes()
        o = a.get("byteOffset", 0)
        b[o:o + len(raw)] = raw
        self.views[a["bufferView"]] = bytes(b)
        a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()

    def img(self, i):
        return cv2.imdecode(np.frombuffer(self.views[self.j["images"][i]["bufferView"]], np.uint8), cv2.IMREAD_COLOR)

    def set_img(self, i, im, jpg=False):
        im = np.clip(im, 0, 255).astype(np.uint8)
        ok, e = cv2.imencode(".jpg" if jpg else ".png", im, [cv2.IMWRITE_JPEG_QUALITY, 93] if jpg else [])
        self.views[self.j["images"][i]["bufferView"]] = e.tobytes()
        self.j["images"][i]["mimeType"] = "image/jpeg" if jpg else "image/png"

    def view(self, raw):
        self.views.append(raw)
        self.j["bufferViews"].append({"buffer": 0})
        return len(self.views) - 1

    def add_acc(self, arr, comp, typ):
        self.j["accessors"].append({"bufferView": self.view(arr.tobytes()), "componentType": comp, "count": len(arr), "type": typ,
                                    **({"min": arr.min(0).tolist(), "max": arr.max(0).tolist()} if typ == "VEC3" else {})})
        return len(self.j["accessors"]) - 1

    def prim(self, mesh, color, color2=None, shade=0.72):
        """mesh = (pos, uv, tris, weights: list of {bone: w})"""
        P, uv, T, W = mesh
        P = P.astype(np.float32)
        N = np.zeros_like(P)
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        for k in range(3):
            np.add.at(N, T[:, k], fn)
        # weld the seam so shading is smooth
        _, inv = np.unique(np.round(P, 5), axis=0, return_inverse=True)
        inv = inv.ravel()
        S = np.zeros((inv.max() + 1, 3)); np.add.at(S, inv, N); N = S[inv]
        N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        jj = np.zeros((len(P), 4), np.uint16); ww = np.zeros((len(P), 4), np.float32)
        for i, d in enumerate(W):
            for k, (b, w) in enumerate(sorted(d.items(), key=lambda x: -x[1])[:4]):
                jj[i, k], ww[i, k] = self.bone[b], w
        ww /= ww.sum(1, keepdims=True)
        c1, c2 = rgb(color), rgb(color2 or color)
        g = np.linspace(0, 1, 64)[:, None]; g = g * g * (3 - 2 * g)
        im = ((c1 * (1 - g) + c2 * g)[:, None, ::-1] * 255).repeat(4, 1).astype(np.uint8)
        self.j["images"].append({"bufferView": self.view(cv2.imencode(".png", im)[1].tobytes()), "mimeType": "image/png"})
        self.j["textures"].append({"sampler": len(self.j["samplers"]) - 1, "source": len(self.j["images"]) - 1})
        m = copy.deepcopy(self.j["materials"][3])
        ti = {"index": len(self.j["textures"]) - 1, "texCoord": 0}
        m["name"] = "Veil_%d" % len(self.j["materials"])
        m["pbrMetallicRoughness"].update(baseColorTexture=ti, baseColorFactor=[1, 1, 1, 1])
        m.pop("normalTexture", None)
        mt = m["extensions"]["VRMC_materials_mtoon"]
        mt["shadeMultiplyTexture"] = {"index": ti["index"]}; mt["shadeColorFactor"] = [shade, shade * .96, min(1, shade * 1.12)]
        self.j["materials"].append(m)
        self.meshes_new.append({"attributes": {"POSITION": self.add_acc(P, 5126, "VEC3"), "NORMAL": self.add_acc(N, 5126, "VEC3"),
                                               "TEXCOORD_0": self.add_acc(uv.astype(np.float32), 5126, "VEC2"),
                                               "JOINTS_0": self.add_acc(jj, 5123, "VEC4"), "WEIGHTS_0": self.add_acc(ww, 5126, "VEC4")},
                                "indices": self.add_acc(T.reshape(-1, 1).astype(np.uint32), 5125, "SCALAR"), "material": len(self.j["materials"]) - 1})

    def save(self, path, name):
        j = self.j
        if self.meshes_new:
            j["meshes"].append({"name": "Outfit", "primitives": self.meshes_new})
            j["nodes"].append({"name": "Outfit", "mesh": len(j["meshes"]) - 1, "skin": 0})
            j["scenes"][0]["nodes"].append(len(j["nodes"]) - 1)
        me = j["extensions"]["VRMC_vrm"]["meta"]
        me.update(name=name, authors=["Veil", "pixiv Inc. (base model)"]); me.pop("thumbnailImage", None)
        out, off = b"", 0
        parts = []
        for v, raw in zip(j["bufferViews"], self.views):
            v["byteOffset"], v["byteLength"] = off, len(raw)
            pad = raw + b"\0" * (-len(raw) % 4)
            parts.append(pad); off += len(pad)
        out = b"".join(parts)
        j["buffers"] = [{"byteLength": len(out)}]
        js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                    + struct.pack("<II", len(out), 0x004E4942) + out)

    # ---- painting by 3D position
    def posmap(self, prim, size):
        p = self.j["meshes"][0]["primitives"][prim]
        P, UV = self.acc(p["attributes"]["POSITION"]), self.acc(p["attributes"]["TEXCOORD_0"])
        idx = self.acc(p["indices"]).astype(np.uint32)
        N = self.acc(p["attributes"]["NORMAL"])
        c = context()
        pr = c.program(vertex_shader="#version 330\nin vec2 u;in vec3 p;in float n;out vec4 q;void main(){q=vec4(p,n);gl_Position=vec4(u*2.-1.,0,1);}",
                       fragment_shader="#version 330\nin vec4 q;out vec4 o;void main(){o=q;}")
        w, h = size
        fb = c.framebuffer([c.texture((w, h), 4, dtype="f4")]); fb.use(); c.viewport = (0, 0, w, h)
        import moderngl
        c.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        fb.clear(99, 99, 99, 0)
        va = c.vertex_array(pr, [(c.buffer(np.hstack([UV % 1.0001, P, N[:, 2:]]).astype("f4").tobytes()), "2f 3f 1f", "u", "p", "n")], c.buffer(idx.tobytes()))
        va.render()
        M = np.frombuffer(fb.read(components=4, dtype="f4"), "f4").reshape(h, w, 4).copy()
        for _ in range(4):            # bleed over seams
            hole = M[..., 0] > 50
            D = cv2.erode(M, np.ones((3, 3)))
            M[hole] = D[hole]
        return M


def paint(im, mask, color, keep=0.0):
    m = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8), 0, 1)[..., None]
    c = rgb(color)[::-1] * 255
    return im * (1 - m) + (c * (1 - keep) + im * keep) * m


def tint(im, stops, vertical=False, gain=1.0):
    """Recolour by brightness; stops = dark -> light."""
    g = im.astype(np.float32).max(2)
    lo, hi = np.percentile(g, 2), np.percentile(g, 99)
    x = np.clip((g - lo) / max(hi - lo, 1), 0, 1) * gain
    C = np.array([rgb(s)[::-1] * 255 for s in stops]); xs = np.linspace(0, 1, len(C))
    return np.dstack([np.interp(x, xs, C[:, k]) for k in range(3)])


# ---- mesh helpers -----------------------------------------------------------
def grid(P, closed=True, flip=False):
    """P: rows x cols x 3 -> pos, uv, tris (v runs along rows)"""
    r, c = P.shape[:2]
    if closed:
        P = np.concatenate([P, P[:, :1]], 1); c += 1
    uv = np.stack(np.meshgrid(np.linspace(0, 1, c), np.linspace(.02, .98, r)), -1).reshape(-1, 2)
    i = np.arange((r - 1) * c).reshape(r - 1, c)[:, :-1].ravel()
    T = np.vstack([np.c_[i, i + c, i + 1], np.c_[i + 1, i + c, i + c + 1]])
    return P.reshape(-1, 3), uv, T[:, ::-1] if flip else T


def sweep(path, radius, n=14, squash=1.0):
    """tube along a path"""
    path = np.asarray(path, float); R = []
    d = np.gradient(path, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d[0], A(0, 0, 1) if abs(d[0][2]) < .9 else A(1, 0, 0))
    for p, t, r in zip(path, d, radius):
        u = u - t * (u @ t); u /= np.linalg.norm(u); v = np.cross(t, u)
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
        R.append(p + r * (np.cos(a) * u + np.sin(a) * v * squash))
    return grid(np.array(R), flip=True)


def spline(pts, n=24):
    pts = np.asarray(pts, float); t = np.linspace(0, len(pts) - 1, n); out = []
    Q = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    for x in t:
        i = min(int(x), len(pts) - 2); f = x - i; a, b, c, d = Q[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3))
    return np.array(out)


def ball(c, r, sy=1.0, n=18):
    a = np.linspace(0.001, np.pi - .001, n)[:, None]; b = np.linspace(0, 2 * np.pi, n * 2, endpoint=False)[None]
    return grid(np.stack([c[0] + r * np.sin(a) * np.cos(b), c[1] + r * sy * np.cos(a) * np.ones_like(b), c[2] - r * np.sin(a) * np.sin(b)], -1))


def mirror(m):
    P, uv, T = m
    return P * A(-1, 1, 1), uv, T[:, ::-1]


def w(mesh, f):
    return (*mesh, [f(p) for p in mesh[0]] if callable(f) else [f] * len(mesh[0]))


sst = lambda a, b, x: float(np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1)))


def skirt(top=.985, bottom=.77, r0=(.128, .108), r1=(.235, .205), pleats=18, n=216, layers=14):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); R = []
    for i in range(layers):
        t = i / (layers - 1); k = t ** .8
        z = np.abs(((a * pleats / (2 * np.pi)) % 1) - .3); z = np.where(z > .5, 1 - z, z)
        amp = 1 + (.5 - z * 2) * .10 * t
        rx, rz = r0[0] + (r1[0] - r0[0]) * k, r0[1] + (r1[1] - r0[1]) * k
        R.append(np.stack([np.sin(a) * rx * amp, np.full(n, top + (bottom - top) * t), np.cos(a) * rz * amp + .004], -1))
    def wt(p):
        d = sst(.93, .74, p[1]) * .55
        l = sst(-.06, .06, p[0])
        return {"hips": 1 - d, "leftUpperLeg": d * l + 1e-4, "rightUpperLeg": d * (1 - l) + 1e-4}
    return w(grid(np.array(R)), wt)


def band(mesh_y, r0, thick, W, n=48, h=.02, z0=0.0):
    a = np.linspace(np.pi, 3 * np.pi, n + 1)
    return w(sweep(np.stack([np.sin(a) * r0[0], np.full(n + 1, mesh_y), np.cos(a) * r0[1] + z0], -1), np.full(n + 1, thick), 12, h / thick), W)


def sleeve(side, y, z, x0=.2, x1=.5, r0=.05, r1=.052):
    s = 1 if side == "left" else -1
    t = np.linspace(0, 1, 22); x = x0 + (x1 - x0) * t
    r = r0 + (r1 - r0) * t + .005 * np.sin(t * 19) * (t > .15); r[-3:] = [r1 * .95, r1 * .72, r1 * .68]
    m = sweep(np.stack([x * s, np.full(22, y), np.full(22, z)], -1), r, 20)
    return m, side


# ---- the characters -----------------------------------------------------------
def build(name, title, cfg):
    d = Doc(SRC); j = d.j
    G = {}                                             # rest positions of nodes
    par = {c: i for i, n in enumerate(j["nodes"]) for c in n.get("children", [])}
    def gp(i):
        t = np.zeros(3)
        while i is not None:
            t = t + np.array(j["nodes"][i].get("translation", [0, 0, 0])); i = par.get(i)
        return t
    hb = {k: gp(v["node"]) for k, v in j["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items()}
    for i in (1, 6, 10, 16, 17, 18):                   # maps Veil does not use
        if i < len(j["images"]):
            d.set_img(i, np.full((4, 4, 3), (255, 128, 128) if i in (1, 6, 16) else 0, np.uint8))
    # hair, brows, eyes
    H = cfg["hair"]
    for i in (5, 15):
        d.set_img(i, tint(d.img(i), H))
    d.set_img(13, tint(np.full((8, 8, 3), 90, np.uint8), [H[0], H[0]]))
    d.set_img(8, tint(d.img(8), cfg["eyes"]))
    # hair shape
    ph = j["meshes"][2]["primitives"][0]
    ai = ph["attributes"]["POSITION"]; P = d.acc(ai).astype(np.float64)
    c = cfg.get("cut")
    if c:
        y0, k, pull = c
        lo = P[:, 1] < y0; dy = (y0 - P[lo, 1])
        P[lo, 1] = y0 - .055 * (1 - np.exp(-dy / .055 * k * 2.2))
        f = 1 - pull * np.clip(dy / .25, 0, 1)
        P[lo, 0] *= f; P[lo, 2] = (P[lo, 2] + .02) * f - .02
        for x in ph.get("targets", []):
            pass
        d.put(ai, P.astype(np.float32))
        # short hair belongs to the head, not to the long-hair bones
        s2 = j["skins"][j["nodes"][2]["skin"]]["joints"]; hj = s2.index(j["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["head"]["node"])
        JJ = d.acc(ph["attributes"]["JOINTS_0"]); WW = d.acc(ph["attributes"]["WEIGHTS_0"])
        JJ[:] = 0; JJ[:, 0] = hj; WW[:] = 0; WW[:, 0] = 1
        aj = j["accessors"][ph["attributes"]["JOINTS_0"]]; b = bytearray(d.views[aj["bufferView"]]); o = aj.get("byteOffset", 0)
        b[o:o + JJ.nbytes] = JJ.tobytes(); d.views[aj["bufferView"]] = bytes(b)
        d.put(ph["attributes"]["WEIGHTS_0"], WW)
        [j["accessors"][ph["attributes"]["WEIGHTS_0"]].pop(k, 0) for k in ("min", "max")]
    # shirt: crop + colour + print
    prims = j["meshes"][0]["primitives"]
    im = d.img(4).astype(np.float32); M = d.posmap(3, (im.shape[1], im.shape[0]))
    X, Y, Z, NZ = [M[..., k] for k in range(4)]
    base = np.clip((im / 250.0 - .8) * 1.6 + .68, .55, 1) * 255
    im = base * (rgb(cfg["top"])[::-1])
    for m, col in cfg["top_paint"](X, Y, Z, NZ):
        im = paint(im, m & (X < 50), col)
    d.set_img(4, im)
    ai = prims[3]["attributes"]["POSITION"]; P = d.acc(ai).astype(np.float64)
    lo = P[:, 1] < 1.02; P[lo, 1] = 1.02 - (1.02 - P[lo, 1]) * cfg.get("crop", .35)
    k = np.clip((1.12 - P[:, 1]) / .14, 0, 1) * .16; P[:, 0] *= 1 - k * (np.abs(P[:, 0]) < .2); d.put(ai, P.astype(np.float32))
    # shorts, shoes
    d.set_img(2, np.clip(d.img(2).astype(np.float32) * 2.2 + 90, 0, 255) * rgb(cfg["shorts"])[::-1])
    s = d.img(3).astype(np.float32); g = s.max(2, keepdims=True) / 255
    d.set_img(3, (rgb(cfg["shoes"][0])[::-1] * (1 - g) + rgb(cfg["shoes"][1])[::-1] * g) * 255)
    # body: tights / socks / gloves painted by position
    im = cv2.resize(d.img(0), (2048, 2048)).astype(np.float32); M = d.posmap(0, (2048, 2048))
    X, Y, Z, NZ = [M[..., k] for k in range(4)]
    for m, col in cfg["body_paint"](X, Y, Z, NZ):
        im = paint(im, m & (X < 50), col, .12)
    d.set_img(0, im, jpg=True)
    cfg["extras"](d, hb)
    out = f"app/builtin_filters/{name}"; os.makedirs(out, exist_ok=True)
    d.save(f"{out}/model.vrm", title)
    with open("app/builtin_filters/mika/LICENSE.txt", encoding="utf-8") as f:
        lic = f.read()
    with open(f"{out}/LICENSE.txt", "w", encoding="utf-8") as f:
        f.write(f"{title}: original design by Veil, built on the model below (modified).\n\n" + lic)
    F = json.load(open("app/builtin_filters/mika/filter.json")); F.update(id=name, name=f"{title} (3D avatar)", author="Veil")
    F["params"].update(scene=cfg["scene"], framing="full"); json.dump(F, open(f"{out}/filter.json", "w"), indent=2)
    print(name, os.path.getsize(f"{out}/model.vrm") // 1024, "kB")


def arm_w(side):
    def f(p):
        k = sst(EL - .03, EL + .03, abs(p[0]))
        s = sst(.12, .2, abs(p[0]))
        return {f"{side}UpperArm": (1 - k) * s + 1e-4, f"{side}LowerArm": k, "upperChest": (1 - k) * (1 - s)}
    return f


EL = .33


def add_sleeves(d, hb, color, cuff, r=(.052, .056), x0=.2):
    global EL
    EL = abs(hb["leftLowerArm"][0]); wr = abs(hb["leftHand"][0])
    for side in ("left", "right"):
        m, _ = sleeve(side, hb[f"{side}LowerArm"][1], hb[f"{side}LowerArm"][2], x0, wr - .01, *r)
        d.prim(w(m, arm_w(side)), color)
        s = 1 if side == "left" else -1
        c = sweep([[s * x, hb[f"{side}LowerArm"][1], hb[f"{side}LowerArm"][2]] for x in (wr - .035, wr - .03, wr - .008, wr - .003)], [r[1] * .6, r[1] * .8, r[1] * .8, r[1] * .55], 20)
        d.prim(w(c, arm_w(side)), cuff)


HEAD = {"head": 1.0}
bolt = np.array([[.012, .055], [-.03, -.008], [-.004, -.008], [-.016, -.058], [.032, .012], [.005, .012]])


def poly(X, Y, pts, cx, cy, s=1.0):
    ins = np.zeros(X.shape, bool); q = pts * s + [cx, cy]
    for a, b in zip(q, np.roll(q, -1, 0)):
        ins ^= ((a[1] > Y) != (b[1] > Y)) & (X < (b[0] - a[0]) * (Y - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
    return ins


star = np.array([[np.sin(a) * r, np.cos(a) * r] for a, r in zip(np.arange(8) * np.pi / 4, [.055, .016] * 4)])


def ember(d, hb):
    add_sleeves(d, hb, "#243447", "#ff9b3d")
    d.prim(band(.945, (.150, .122), .012, {"hips": .4, "spine": .6}, h=.022), "#ff9b3d")
    d.prim(band(1.318, (.066, .062), .015, {"upperChest": .8, "neck": .2}, h=.024, z0=-.012), "#243447")
    # headphones
    a = np.linspace(-1.62, 1.62, 40)
    d.prim(w(sweep(np.stack([np.sin(a) * .137, 1.488 + np.cos(a) * .147, np.full(40, -.012)], -1), np.full(40, .010), 12, 1.6), HEAD), "#1b2430")
    for s in (1, -1):
        for x, r, col in ((.118, .044, "#1b2430"), (.137, .036, "#ff9b3d"), (.147, .022, "#38d6c4")):
            m = sweep([[s * (x + k), 1.478, -.012] for k in (0, .002, .014, .017)], [r * .6, r, r, .001], 28)
            d.prim(w(m, HEAD), col)


def yoru(d, hb):
    d.prim(skirt(bottom=.775), "#8f7be8", "#4b3aa8")
    d.prim(band(.985, (.133, .113), .009, {"hips": 1.0}, h=.018), "#1a1838")
    for s in (1, -1):
        # ears
        for k, col, col2, off in ((1.0, "#1d2a6b", "#2f58b8", 0), (.62, "#f5a6c8", "#ffd0e2", .010)):
            n = 14; R = []
            for t in np.linspace(0, 1, n):
                c = A(s * (.066 + .030 * t), 1.578 + .098 * t * (k * .4 + .6), -.012 + off - .012 * t)
                wd = .040 * k * (1 - t) ** .72 + .0008; dp = .016 * k * (1 - t) + .0005
                b = np.linspace(0, 2 * np.pi, 20, endpoint=False)[:, None]
                R.append(c + np.cos(b) * wd * A(.93, -s * .36, 0) + np.sin(b) * dp * A(0, 0, -1))
            d.prim(w(grid(np.array(R), flip=True), HEAD), col2, col) if k == 1 else d.prim(w(grid(np.array(R), flip=True), HEAD), col, col2)
        # twin tails (three strands each), softly follow the chest
        for q, (ox, oz, L, rr) in enumerate(((0, 0, 1.0, .036), (.022, .018, .86, .026), (-.008, -.03, .92, .028))):
            path = spline([[s * .098, 1.548, -.045], [s * (.165 + ox), 1.545, -.055 + oz * .5], [s * (.205 + ox), 1.42, -.06 + oz],
                           [s * (.20 + ox), 1.22, -.07 + oz], [s * (.235 + ox * 1.6), 1.548 - .50 * L, -.075 + oz], [s * (.215 + ox * 2), 1.548 - .66 * L, -.05 + oz]], 36)
            t = np.linspace(0, 1, 36); r = rr * np.minimum(1, .35 + t * 5) * (1 - t ** 3) ** .8 + .0006
            d.prim(w(sweep(path, r, 14, .7), lambda p: {"head": 1 - .55 * sst(1.40, 1.05, p[1]), "upperChest": .55 * sst(1.40, 1.05, p[1]) + 1e-4}), "#24347f", "#4fd8ea")
        d.prim(w(ball([s * .112, 1.549, -.048], .021), HEAD), "#ffd166")
    a = np.linspace(0, 2 * np.pi, 41)
    d.prim(w(sweep(np.stack([np.sin(a) * .049, np.full(41, 1.345), np.cos(a) * .049 - .018], -1), np.full(41, .0055), 10, 1.6), {"neck": 1.0}), "#1a1838")
    d.prim(w(ball([0, 1.333, .036], .010), {"neck": 1.0}), "#ffd166")


def holly(d, hb):
    add_sleeves(d, hb, "#f6ecd9", "#c94f5f", r=(.056, .064))
    d.prim(skirt(bottom=.76, r1=(.215, .19), pleats=12), "#2f6b52", "#1f4c3a")
    d.prim(band(.985, (.133, .113), .009, {"hips": 1.0}, h=.018), "#6b3d2a")
    # scarf
    for y, r, t in ((1.318, .070, .022), (1.343, .060, .019)):
        d.prim(band(y, (r, r * .95), t, {"upperChest": .6, "neck": .4}, h=.030, z0=-.012), "#c94f5f")
    p = spline([[.030, 1.325, .062], [.050, 1.27, .118], [.055, 1.18, .146], [.058, 1.08, .150]], 20)
    d.prim(w(sweep(p, np.r_[.012, np.full(18, .024), .020], 14, .4), {"upperChest": .7, "chest": .3}), "#c94f5f", "#f6ecd9")
    # beret
    R = []
    for t in np.linspace(0, 1, 18):
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        r = np.interp(t, [0, .12, .4, .75, 1], [.118, .124, .156, .11, .002]); y = np.interp(t, [0, .12, .4, .75, 1], [0, .014, .034, .062, .068])
        q = np.stack([np.sin(a) * r, np.full(40, y), np.cos(a) * r], -1); th = -.16
        q = np.stack([q[:, 0] * np.cos(th) - q[:, 1] * np.sin(th), q[:, 0] * np.sin(th) + q[:, 1] * np.cos(th), q[:, 2]], -1)
        R.append(q + A(-.010, 1.553, -.036))
    d.prim(w(grid(np.array(R), flip=True), HEAD), "#245a45", "#2f7359")
    d.prim(w(ball([.003, 1.628, -.036], .021), HEAD), "#f6ecd9")
    for x, y in ((.103, 1.545), (.112, 1.522)):
        d.prim(w(ball([x, y, .062], .010), HEAD), "#e2475b")


CH = {
    "ember": ("Ember", dict(scene="city", hair=["#8c2a1e", "#e8553a", "#ff9a62"], eyes=["#042b2b", "#0c8f86", "#8ffff0"], cut=(1.40, 1.0, .30),
        top="#2b3d54", crop=.45, shorts="#1c232d", shoes=("#e0702a", "#f4f1ea"),
        top_paint=lambda X, Y, Z, N: [((np.abs(X) < .055) & (Z > 0), "#f4f1ea"), (poly(X, Y, bolt, 0, 1.17, .85) & (Z > 0), "#ff9b3d"),
                                      (poly(X, Y, bolt, 0, 1.16, 1.7) & (Z <= 0), "#ff9b3d"), (np.abs(np.abs(X) - .058) < .004, "#ff9b3d"), (np.abs(X) > .27, "#ff9b3d")],
        body_paint=lambda X, Y, Z, N: [((Y < .84) & (np.abs(X) < .3), "#1f2732"), ((Y < .84) & (np.abs(X) > .118) & (np.abs(Z) < .016), "#ff9b3d")],
        extras=ember)),
    "yoru": ("Yoru", dict(scene="space", hair=["#141c4d", "#2c3f9c", "#5a86e0"], eyes=["#0a3a2c", "#23b98a", "#c8ffe6"], cut=(1.36, 1.0, .30),
        top="#25224a", crop=.30, shorts="#1a1838", shoes=("#25224a", "#b9a8ff"),
        top_paint=lambda X, Y, Z, N: [(poly(X, Y, star, .0, 1.175, .95) & (Z > 0), "#ffd166"), (poly(X, Y, star, .062, 1.225, .35) & (Z > 0), "#b9a8ff"),
                                      (poly(X, Y, star, -.06, 1.12, .3) & (Z > 0), "#b9a8ff"), (np.abs(X) > .285, "#8f7be8"), ((Y > 1.318) & (np.abs(X) < .12), "#8f7be8")],
        body_paint=lambda X, Y, Z, N: [((Y < .64) & (np.abs(X) < .3), "#25224a"), ((np.abs(Y - .632) < .012) & (np.abs(X) < .3), "#b9a8ff"),
                                       ((np.abs(X) > .40), "#25224a"), (np.abs(np.abs(X) - .405) < .007, "#b9a8ff")], extras=yoru)),
    "holly": ("Holly", dict(scene="studio", hair=["#a8476a", "#e283a2", "#ffc4d3"], eyes=["#3a1c05", "#b56a1c", "#ffe0a0"],
        top="#f6ecd9", crop=.30, shorts="#1f4c3a", shoes=("#5a3324", "#a8714f"),
        top_paint=lambda X, Y, Z, N: [((np.abs(Y - 1.20 - .010 * np.sign(np.sin(X * 160))) < .009), "#c94f5f"), ((np.abs(Y - 1.165) < .004), "#2f6b52"),
                                      ((np.abs(Y - 1.13 + .010 * np.sign(np.sin(X * 160))) < .009), "#c94f5f")],
        body_paint=lambda X, Y, Z, N: [((Y < .84) & (np.abs(X) < .3), "#4a3b3a")], extras=holly)),
}
if __name__ == "__main__":
    for k in sys.argv[1:] or CH:
        build(k, *CH[k])
