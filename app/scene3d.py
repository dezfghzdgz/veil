"""3D backgrounds for avatars, drawn on the GPU.

Each scene is a small 3D world (floor, walls, sky...) computed per pixel in a
shader. The virtual camera moves a little with your head, so the background
has real depth / parallax - it feels like the avatar stands in a room.
"""
from __future__ import annotations

import numpy as np

from .gl import context

SCENES = ["studio", "neon", "sunset", "space", "city"]

_VS = """
#version 330
in vec2 p;
out vec2 uv;
void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }
"""

_FS = """
#version 330
in vec2 uv;
out vec4 o;
uniform vec2 res;
uniform vec2 cam;      // head offset (-1..1) -> parallax
uniform float time;
uniform int scene;
uniform vec3 tint;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float grid(vec2 p, float w) {
    vec2 g = abs(fract(p - 0.5) - 0.5) / fwidth(p);
    return 1.0 - clamp(min(g.x, g.y) - w, 0.0, 1.0);
}

void main() {
    vec2 q = (uv * res * 2.0 - res) / res.y;
    vec3 ro = vec3(cam.x * 0.9, 1.45 - cam.y * 0.35, 4.2);
    vec3 ta = vec3(cam.x * 0.25, 1.25, 0.0);
    vec3 fw = normalize(ta - ro), rt = normalize(cross(fw, vec3(0, 1, 0))), up = cross(rt, fw);
    vec3 rd = normalize(q.x * rt + q.y * up + 1.7 * fw);
    vec3 col = vec3(0);

    // nearest of: floor y=0, back wall z=-3, side walls x=+-4.5, ceiling y=4.2
    float tf = rd.y < 0.0 ? -ro.y / rd.y : 1e9;
    float tb = rd.z < 0.0 ? (-3.0 - ro.z) / rd.z : 1e9;
    float ts = abs(rd.x) > 1e-4 ? (sign(rd.x) * 4.5 - ro.x) / rd.x : 1e9;
    float tc = rd.y > 0.0 ? (4.2 - ro.y) / rd.y : 1e9;
    bool open_sky = (scene == 2 || scene == 3 || scene == 4);
    if (open_sky) { tb = 1e9; ts = 1e9; tc = 1e9; }
    float t = min(min(tf, tb), min(ts, tc));
    vec3 pos = ro + rd * t;
    bool hf = tf < 1e8 && t == tf, hb = tb < 1e8 && t == tb, hs = ts < 1e8 && t == ts;

    if (scene == 0) {                         // STUDIO - soft photo studio
        vec3 base = tint * 0.9 + 0.1;
        if (hf) {
            float d = length(pos.xz - vec2(0.0, -0.5));
            col = base * (0.55 + 0.35 * exp(-d * d * 0.25));
            col *= 0.85 + 0.15 * smoothstep(-3.0, 2.0, pos.z);
        } else {
            float h = clamp(pos.y / 4.2, 0.0, 1.0);
            col = base * mix(0.85, 0.45, h);
            float spot = exp(-pow(length(pos.xy - vec2(0.0, 1.6)), 2.0) * 0.35);
            col += base * 0.35 * spot * (hb ? 1.0 : 0.0);
            if (hs) col *= 0.75;
        }
        col *= 1.0 - 0.25 * length(uv - 0.5);
    } else if (scene == 1) {                  // NEON - cyberpunk room
        vec3 c1 = vec3(1.0, 0.15, 0.75), c2 = vec3(0.1, 0.85, 1.0);
        col = vec3(0.02, 0.015, 0.04);
        if (hf) {
            float g = grid(pos.xz * 1.2, 0.0);
            col += mix(c2, c1, smoothstep(-3.0, 3.0, pos.z)) * g * 0.8 * exp(-t * 0.12);
            col += c1 * 0.08 * exp(-length(pos.xz) * 0.5);
        } else if (hb) {
            for (int i = 0; i < 3; i++) {
                float y = 1.0 + float(i) * 1.1;
                float s = exp(-abs(pos.y - y) * 30.0) * (0.75 + 0.25 * sin(time * 2.0 + float(i)));
                col += (i == 1 ? c2 : c1) * s * 1.6;
            }
            col += vec3(0.05, 0.02, 0.09) * noise(pos.xy * 3.0);
        } else if (hs) {
            float s = exp(-abs(fract(pos.z * 0.5) - 0.5) * 40.0) * step(0.4, pos.y) * step(pos.y, 3.6);
            col += (pos.x > 0.0 ? c2 : c1) * s * 0.9;
        } else {
            col += c2 * 0.15 * grid(pos.xz * 0.6, 0.0);
        }
        col += vec3(0.25, 0.05, 0.35) * 0.18 * (1.0 - exp(-t * 0.08));   // haze
    } else if (scene == 2) {                  // SUNSET - synthwave
        vec3 sky = mix(vec3(1.0, 0.45, 0.25), vec3(0.18, 0.05, 0.35), clamp(rd.y * 2.2 + 0.1, 0.0, 1.0));
        vec2 sp = rd.xy - vec2(cam.x * 0.02, 0.12);
        float sun = smoothstep(0.24, 0.235, length(sp));
        float bands = step(0.5, fract((sp.y + 0.3) * 22.0 + time * 0.3)) + step(0.06, sp.y);
        col = sky + vec3(1.0, 0.75, 0.3) * sun * clamp(bands, 0.0, 1.0);
        float m = noise(vec2(rd.x * 9.0, 1.0)) * 0.08 + noise(vec2(rd.x * 23.0, 4.0)) * 0.03;
        if (rd.y < m && rd.y > 0.0) col = vec3(0.12, 0.03, 0.18);   // mountains
        if (hf) {
            float g = grid(vec2(pos.x, pos.z + time * 0.8) * 1.0, 0.0);
            col = vec3(0.05, 0.0, 0.08) + vec3(1.0, 0.2, 0.8) * g * exp(-t * 0.05);
            col = mix(col, sky, 1.0 - exp(-t * 0.015));
        }
    } else if (scene == 3) {                  // SPACE
        vec3 d = rd;
        col = vec3(0.01, 0.01, 0.03);
        vec2 sv = vec2(atan(d.z, d.x), asin(d.y)) * 60.0;
        float st = hash(floor(sv));
        col += vec3(1.0) * step(0.985, st) * (0.6 + 0.4 * sin(time * 3.0 + st * 40.0)) * 0.8;
        float neb = noise(d.xy * 3.0 + d.z) * noise(d.yz * 5.0 + 1.3);
        col += mix(vec3(0.3, 0.1, 0.6), vec3(0.1, 0.4, 0.8), noise(d.xz * 2.0)) * neb * 0.6;
        vec2 pc = d.xy - vec2(0.45 - cam.x * 0.03, 0.25);
        float pl = smoothstep(0.17, 0.165, length(pc));
        vec3 pcol = vec3(0.9, 0.55, 0.35) * (0.4 + 0.6 * clamp(dot(normalize(vec3(pc, 0.1)), normalize(vec3(-1, 1, 1))), 0.0, 1.0));
        col = mix(col, pcol, pl);
        if (hf) {                                         // glassy platform
            float r = length(pos.xz - vec2(0.0, -0.3));
            float disc = smoothstep(2.2, 2.15, r);
            col = mix(col, vec3(0.08, 0.1, 0.18) + vec3(0.2, 0.6, 1.0) * exp(-abs(r - 2.15) * 25.0), disc);
        }
    } else {                                  // CITY - night skyline from a rooftop
        col = mix(vec3(0.05, 0.04, 0.12), vec3(0.01, 0.01, 0.04), clamp(rd.y * 2.0, 0.0, 1.0));
        float x = rd.x / max(0.2, -rd.z) * 6.0 + cam.x * 0.4;
        float id = floor(x);
        float hgt = 0.05 + hash(vec2(id, 2.0)) * 0.22;
        if (rd.y < hgt && rd.y > -0.05) {
            col = vec3(0.03, 0.03, 0.06);
            vec2 w = vec2(fract(x) * 6.0, rd.y * 90.0);
            float lit = step(0.6, hash(floor(w) + id * 7.0)) * step(0.25, fract(w.x)) * step(0.3, fract(w.y));
            col += vec3(1.0, 0.8, 0.45) * lit * 0.8;
        }
        if (hf) {
            col = vec3(0.07, 0.07, 0.09) * (1.0 + 0.3 * noise(pos.xz * 4.0));
            col += vec3(1.0, 0.75, 0.4) * 0.15 * exp(-length(pos.xz) * 0.6);
            if (pos.z < -2.5) col = vec3(0.03);                 // roof edge
        }
    }
    o = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.95)), 1.0);
}
"""


class Scene3D:
    def __init__(self):
        self.ctx = context()
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        vb = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.vao = self.ctx.vertex_array(self.prog, [(vb, "2f", "p")])
        self.fbo = None
        self.size = None
        self.cam = np.zeros(2)

    def render(self, w, h, scene="studio", cam=(0.0, 0.0), t=0.0, tint=(0.75, 0.72, 0.8)):
        """Returns a BGR picture of the scene."""
        if self.size != (w, h):
            if self.fbo is not None:
                self.fbo.release()
            self.fbo = self.ctx.simple_framebuffer((w, h))
            self.size = (w, h)
        self.cam = self.cam * 0.85 + np.clip(np.asarray(cam, float), -1.2, 1.2) * 0.15
        import moderngl
        self.fbo.use()
        self.ctx.viewport = (0, 0, w, h)
        # other GL users (avatar, 3D accessories) leave depth test / culling on
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self.prog["res"].value = (float(w), float(h))
        self.prog["cam"].value = tuple(float(v) for v in self.cam)
        if "time" in self.prog:
            self.prog["time"].value = float(t)
        self.prog["scene"].value = SCENES.index(scene) if scene in SCENES else 0
        if "tint" in self.prog:
            self.prog["tint"].value = tuple(float(v) for v in tint)
        self.vao.render(mode=0x0005)  # TRIANGLE_STRIP
        data = self.fbo.read(components=3)
        img = np.frombuffer(data, np.uint8).reshape(h, w, 3)[::-1]
        return img[..., ::-1].copy()
