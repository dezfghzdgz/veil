"""AI voice conversion (RVC v2, ONNX) - experimental.

Needs two ONNX files the user imports once:
  * a content encoder (ContentVec / HuBERT, 16 kHz in, features out)
  * a voice model (RVC v2 exported to ONNX, e.g. by the open-source
    "VC Client"), with inputs feats / p_len / pitch / pitchf / sid

Runs on the graphics card through DirectML (NVIDIA, AMD and Intel on
Windows), falls back to CPU. Works on ~0.5 s chunks in a background thread,
so the audio callback never waits: expect ~0.4-0.7 s delay.

Only use voices you have the rights to (your own, or licensed ones).
"""
from __future__ import annotations

import math
import queue
import threading
import traceback

import numpy as np

from . import core
from .voice import SR, yin_f0

AI_SR_IN = 16000
CHUNK_S = 0.5
CONTEXT_S = 0.15
XFADE_S = 0.03


def _session(path):
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prov = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail] + ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=so, providers=prov)


def _resample(x, sr_in, sr_out):
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * sr_out / sr_in))
    t_in = np.linspace(0, 1, len(x), endpoint=False)
    t_out = np.linspace(0, 1, n, endpoint=False)
    return np.interp(t_out, t_in, x).astype(np.float32)


def coarse_pitch(f0):
    f0_min, f0_max = 50.0, 1100.0
    mel_min, mel_max = 1127 * math.log(1 + f0_min / 700), 1127 * math.log(1 + f0_max / 700)
    mel = 1127 * np.log(1 + f0 / 700)
    c = np.where(mel > 0, (mel - mel_min) * 254 / (mel_max - mel_min) + 1, 1)
    return np.clip(np.rint(c), 1, 255).astype(np.int64)


class AIVoice:
    def __init__(self, model_info, profile, semitones=0.0):
        """model_info: {"voice": path, "encoder": path, "target_f0": Hz or None}"""
        self.enc = _session(model_info["encoder"])
        self.vc = _session(model_info["voice"])
        meta = {}
        try:
            meta = self.vc.get_modelmeta().custom_metadata_map or {}
        except Exception:
            pass
        import json
        info = {}
        for v in meta.values():
            try:
                info.update(json.loads(v))
            except Exception:
                pass
        self.out_sr = int(info.get("samplingRate") or model_info.get("sr") or 40000)
        self.in_names = [i.name for i in self.vc.get_inputs()]
        self.enc_in = self.enc.get_inputs()[0]
        # auto transpose from calibration: bring the user's pitch to the voice's pitch
        user_f0 = (profile or {}).get("f0") or 130.0
        tgt = model_info.get("target_f0")
        auto = 12 * math.log2(tgt / user_f0) if tgt else 0.0
        self.transpose = auto + semitones
        self.inq: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)
        self.outbuf = np.zeros(0, np.float32)
        self.lock = threading.Lock()
        self.history = np.zeros(int(SR * CONTEXT_S), np.float32)
        self.prev_tail = None
        self.acc = np.zeros(0, np.float32)
        self.alive = True
        self.th = threading.Thread(target=self._worker, daemon=True)
        self.th.start()

    def close(self):
        self.alive = False

    # called from the audio callback - must never block
    def process(self, x):
        try:
            self.inq.put_nowait(x.copy())
        except queue.Full:
            pass
        n = len(x)
        with self.lock:
            if len(self.outbuf) >= n:
                y, self.outbuf = self.outbuf[:n], self.outbuf[n:]
                return y
        return np.zeros(n, np.float32)

    def _features(self, a16):
        shape = self.enc_in.shape
        inp = a16[None, None, :] if len(shape) == 3 else a16[None, :]
        feats = self.enc.run(None, {self.enc_in.name: inp.astype(np.float32)})[0]
        if feats.ndim == 3 and feats.shape[1] in (256, 768) and feats.shape[2] not in (256, 768):
            feats = feats.transpose(0, 2, 1)  # -> [1, T, C]
        return feats

    def _convert(self, audio48):
        a16 = _resample(audio48, SR, AI_SR_IN)
        pad = (-len(a16)) % 320                      # encoder stride
        a16 = np.pad(a16, (0, pad))
        feats = self._features(a16)
        feats = np.repeat(feats, 2, axis=1)  # 50 -> 100 frames per second
        T = feats.shape[1]
        f0 = yin_f0(_resample(audio48, SR, SR), SR, frame=1024, hop=SR // 100)
        f0 = np.interp(np.linspace(0, len(f0) - 1, T), np.arange(len(f0)), f0) if len(f0) else np.zeros(T)
        f0 = f0 * 2 ** (self.transpose / 12)
        feed = {}
        for name in self.in_names:
            n = name.lower()
            if "feat" in n or n == "phone":
                feed[name] = feats.astype(np.float32)
            elif "len" in n:
                feed[name] = np.array([T], np.int64)
            elif n in ("pitchf", "nsff0") or n.endswith("f0f"):
                feed[name] = f0[None, :].astype(np.float32)
            elif "pitch" in n:
                feed[name] = coarse_pitch(f0)[None, :]
            elif "sid" in n or "speaker" in n:
                feed[name] = np.array([0], np.int64)
            elif "rnd" in n or "noise" in n:
                feed[name] = np.random.randn(1, 192, T).astype(np.float32)
        out = self.vc.run(None, feed)[0].reshape(-1)
        return _resample(out, self.out_sr, SR)

    def _worker(self):
        need = int(SR * CHUNK_S)
        xf = int(SR * XFADE_S)
        while self.alive:
            try:
                c = self.inq.get(timeout=0.5)
            except queue.Empty:
                continue
            self.acc = np.concatenate([self.acc, c])
            if len(self.acc) < need:
                continue
            chunk, self.acc = self.acc[:need], self.acc[need:]
            try:
                full = np.concatenate([self.history, chunk])
                y = self._convert(full)
                if len(y) < len(full):
                    y = np.pad(y, (0, len(full) - len(y)))
                h = len(self.history)
                seg = y[h - xf: h + need].copy()          # need + xf samples
                if self.prev_tail is not None:
                    r = np.linspace(0, 1, xf, dtype=np.float32)
                    seg[:xf] = seg[:xf] * r + self.prev_tail * (1 - r)
                y, self.prev_tail = seg[:need], seg[need:]
            except Exception:
                core.log("AI convert", traceback.format_exc())
                y = np.zeros(need, np.float32)
            self.history = np.concatenate([self.history, chunk])[-len(self.history):]
            with self.lock:
                self.outbuf = np.concatenate([self.outbuf, y.astype(np.float32)])[-SR * 3:]
