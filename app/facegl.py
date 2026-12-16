"""Face filters glued to the real face mesh (478 points) on the GPU.

The picture is laid out on YOUR frontal face template (learned over time),
then every triangle follows your face: open the mouth, raise the brows,
squint - the filter moves with it. Around the face the mesh continues as a
rigid ring so masks bigger than the face still sit right.
"""
from __future__ import annotations

import cv2
import moderngl
import numpy as np

from .gl import context
from .learn import umeyama

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
ANCHOR_IDX = {"eyes": [33, 133, 263, 362], "face": [1], "forehead": [10], "mouth": [13, 14], "chin": [152]}

VS = """
#version 330
in vec3 in_pos; in vec2 in_uv; out vec2 v_uv;
void main(){ v_uv = in_uv; gl_Position = vec4(in_pos, 1.0); }
"""
FS = """
#version 330
uniform sampler2D tex; in vec2 v_uv; out vec4 f;
void main(){
  if (v_uv.x < 0.0 || v_uv.x > 1.0 || v_uv.y < 0.0 || v_uv.y > 1.0) discard;
  f = texture(tex, v_uv);
}
"""


def frontal_template(face3, rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    P = (face3 - face3.mean(0)) @ R
    return P / max(np.linalg.norm(P[454] - P[234]), 1e-6)


def _triangulate(pts2):
    x0, y0 = pts2.min(0) - 1
    x1, y1 = pts2.max(0) + 1
    sub = cv2.Subdiv2D((int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1 - x0)) + 2, int(np.ceil(y1 - y0)) + 2))
    for p in pts2:
        sub.insert((float(p[0]), float(p[1])))
    tl = sub.getTriangleList().reshape(-1, 3, 2)
    # map triangle corners back to point indices (nearest point)
    flat = tl.reshape(-1, 2)
    d = ((flat[:, None, :] - pts2[None, :, :]) ** 2).sum(-1)
    idx = d.argmin(1)
    ok = d[np.arange(len(flat)), idx] < 1.0
    idx = idx.reshape(-1, 3)
    good = ok.reshape(-1, 3).all(1)
    tris = idx[good]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    return tris.astype(np.uint32)


class FaceMeshOverlay:
    def __init__(self):
        self.ctx = context()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.tex = {}
        self.fbo = None
        self.size = None
        self.tkey = None
        self.tris = None
        self.tmpl = None

    def _template(self, template):
        key = id(template), template.shape, float(template[0, 0])
        if self.tkey == key:
            return
        T = template.copy()
        c = T[:, :2].mean(0)
        oval = T[FACE_OVAL]
        rings = []
        for k in (1.3, 1.7, 2.3, 3.0):
            r = oval.copy()
            r[:, :2] = c + (oval[:, :2] - c) * k
            r[:, 2] = oval[:, 2].mean()
            rings.append(r)
        self.tmpl = np.vstack([T] + rings)
        # Subdiv needs scale; work in a 1000x space
        p2 = (self.tmpl[:, :2] - self.tmpl[:, :2].min(0)) * 1000
        self.tris = _triangulate(p2)
        self.tkey = key

    def _texture(self, key, img_bgra):
        if key not in self.tex:
            rgba = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2RGBA)
            t = self.ctx.texture((rgba.shape[1], rgba.shape[0]), 4, np.ascontiguousarray(rgba).tobytes())
            t.build_mipmaps()
            t.repeat_x = t.repeat_y = False
            self.tex[key] = t
        return self.tex[key]

    def render(self, out, face3, template, img_bgra, tex_key, p, alpha):
        h, w = out.shape[:2]
        self._template(template)
        T = self.tmpl
        nf = len(face3)
        s, R, t = umeyama(T[:nf], face3)
        ring = (s * (R @ T[nf:].T)).T + t
        V = np.vstack([face3, ring])
        # picture rectangle on the template
        ih, iw = img_bgra.shape[:2]
        width = float(p.get("size", 1.0)) * 17.0 / 14.0
        height = width * ih / iw
        ay = T[ANCHOR_IDX.get(p.get("anchor", "eyes"), [1]), 1].mean() + float(p.get("offset_y", 0.0)) / 14.0
        cx = T[168, 0]
        u = (T[:, 0] - (cx - width / 2)) / width
        v = (T[:, 1] - (ay - height / 2)) / height
        # clip space
        zc = V[:nf, 2].mean()
        span = max(np.ptp(V[:, 2]), 1.0) * 2
        pos = np.stack([V[:, 0] / w * 2 - 1, 1 - V[:, 1] / h * 2, np.clip((V[:, 2] - zc) / span, -0.99, 0.99)], 1)
        data = np.hstack([pos, np.stack([u, 1 - v], 1)]).astype(np.float32)
        ctx = self.ctx
        if self.size != (w, h):
            self.fbo = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4)],
                                       depth_attachment=ctx.depth_renderbuffer((w, h)))
            self.size = (w, h)
        vbo = ctx.buffer(data.tobytes())
        ibo = ctx.buffer(self.tris.tobytes())
        vao = ctx.vertex_array(self.prog, [(vbo, "3f 2f", "in_pos", "in_uv")], index_buffer=ibo, index_element_size=4)
        self.fbo.use()
        ctx.clear(0, 0, 0, 0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        self._texture(tex_key, img_bgra).use(0)
        vao.render()
        # read back only the area the mesh covers (much faster at 1080p)
        x0 = int(max(0, np.floor(V[:, 0].min())))
        x1 = int(min(w, np.ceil(V[:, 0].max()) + 1))
        y0 = int(max(0, np.floor(V[:, 1].min())))
        y1 = int(min(h, np.ceil(V[:, 1].max()) + 1))
        vao.release()
        vbo.release()
        ibo.release()
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        raw = self.fbo.read(viewport=(x0, h - y1, x1 - x0, y1 - y0), components=4)
        rgba = np.frombuffer(raw, np.uint8).reshape(y1 - y0, x1 - x0, 4)[::-1]
        am = (rgba[..., 3].astype(np.float32) / 255.0 * alpha)[..., None]
        src = rgba[..., 2::-1].astype(np.float32)  # RGBA -> BGR
        dst = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (dst * (1 - am) + src * am).astype(np.uint8)
