"""Real-time voice changer.

Classic engine (CPU, ~25-35 ms): STFT phase vocoder that moves pitch and
formants separately - pitch via the excitation, formants via a cepstral
spectral envelope. That is why "female" doesn't sound like a chipmunk: the
voice gets higher AND the "size" of the throat changes, by an amount worked
out from YOUR calibration recording.

AI engine (GPU, ~300 ms): RVC-style ONNX model (see voice_ai.py).

Output goes to a virtual cable (VB-Audio "CABLE Input"); Discord then uses
"CABLE Output" as its microphone.
"""
from __future__ import annotations

import math
import threading
import time
import traceback
from collections import deque

import numpy as np

from . import core

SR = 48000


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def yin_f0(x, sr=SR, fmin=60, fmax=500, frame=2048, hop=512, thresh=0.15):
    """Fundamental frequency per frame (0 = unvoiced). Plain YIN."""
    x = np.asarray(x, dtype=np.float32)
    tmin, tmax = int(sr / fmax), int(sr / fmin)
    out = []
    for s in range(0, len(x) - frame - tmax, hop):
        f = x[s:s + frame + tmax]
        if np.sqrt(np.mean(f[:frame] ** 2)) < 0.01:
            out.append(0.0)
            continue
        # difference function via FFT autocorrelation
        w = f[:frame]
        d = np.zeros(tmax + 1, np.float32)
        energy = np.cumsum(np.concatenate([[0.0], f ** 2]))
        n = 1 << int(np.ceil(np.log2(len(f) + frame)))
        corr = np.fft.irfft(np.fft.rfft(f, n) * np.conj(np.fft.rfft(w, n)), n)[:tmax + 1]
        for tau in range(1, tmax + 1):
            d[tau] = energy[frame] - energy[0] + energy[tau + frame] - energy[tau] - 2 * corr[tau]
        cm = np.ones_like(d)
        cs = np.cumsum(d[1:])
        cm[1:] = d[1:] * np.arange(1, tmax + 1) / np.maximum(cs, 1e-9)
        tau = None
        for t in range(tmin, tmax):
            if cm[t] < thresh:
                while t + 1 < tmax and cm[t + 1] < cm[t]:
                    t += 1
                tau = t
                break
        if tau is None:
            out.append(0.0)
            continue
        # parabolic refinement
        if 1 <= tau < tmax:
            a, b, c = cm[tau - 1], cm[tau], cm[tau + 1]
            den = a - 2 * b + c
            tau = tau + (0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0)
        out.append(sr / tau)
    return np.array(out)


def spectral_centroid(x, sr=SR):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((X * f).sum() / max(X.sum(), 1e-9))


def calibrate(x, sr=SR):
    """Voice profile from a few spoken sentences."""
    x = np.asarray(x, np.float32)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 0.004:
        raise ValueError("too_quiet")
    x = x * (0.5 / peak)          # quiet microphones are fine - normalise first
    f0 = yin_f0(x, sr)
    voiced = f0[f0 > 0]
    if len(voiced) < 10:
        raise ValueError("too_quiet")
    med = float(np.median(voiced))
    lo, hi = float(np.percentile(voiced, 10)), float(np.percentile(voiced, 90))
    # rough "vocal tract size": centroid of voiced audio relative to pitch
    seg = x[: min(len(x), sr * 8)]
    cent = spectral_centroid(seg, sr)
    return {"f0": med, "f0_lo": lo, "f0_hi": hi, "centroid": cent, "ts": time.time()}


# --------------------------------------------------------------------------
# Voices (relative to the calibrated voice)
# --------------------------------------------------------------------------
# target_f0: wanted average pitch (Hz) or None (= keep), formant: tract scale
VOICES = {
    "natural":  {"target_f0": None, "formant": 1.00, "fx": []},
    "female":   {"target_f0": 215,  "formant": 1.17, "fx": ["air"]},
    "male":     {"target_f0": 105,  "formant": 0.86, "fx": []},
    "child":    {"target_f0": 290,  "formant": 1.30, "fx": []},
    "troll":    {"target_f0": 68,   "formant": 0.72, "fx": ["growl"]},
    "demon":    {"target_f0": 60,   "formant": 0.80, "fx": ["double", "growl", "reverb"]},
    "robot":    {"target_f0": None, "formant": 1.00, "fx": ["robot", "metal"]},
    "android":  {"target_f0": None, "formant": 1.05, "fx": ["robot", "metal", "radio"]},
    "radio":    {"target_f0": None, "formant": 1.00, "fx": ["radio"]},
    "whisper":  {"target_f0": None, "formant": 1.05, "fx": ["whisper"]},
    "chipmunk": {"target_f0": 420,  "formant": 1.45, "fx": []},
    "giant":    {"target_f0": 80,   "formant": 0.65, "fx": ["reverb"]},
    "ghost":    {"target_f0": None, "formant": 1.10, "fx": ["whisper", "reverb"]},
    "anon":     {"target_f0": 92,   "formant": 0.82, "fx": ["metal"]},
}
FREE_VOICES = ("natural", "robot", "radio", "female", "male", "anon")


def voice_params(name, profile, amount=1.0, extra_semitones=0.0):
    v = VOICES.get(name, VOICES["natural"])
    f0 = (profile or {}).get("f0") or 130.0
    if v["target_f0"]:
        ratio = v["target_f0"] / f0
    else:
        ratio = 1.0
    ratio = float(np.clip(ratio, 0.35, 3.5))
    pitch = ratio ** amount * 2 ** (extra_semitones / 12)
    # formants: if the user is already close to the target, move formants less
    form = v["formant"]
    if v["target_f0"]:
        need = abs(math.log(ratio)) / max(abs(math.log(v["target_f0"] / 130.0)), 1e-3)
        form = 1 + (form - 1) * float(np.clip(need, 0.25, 1.2))
    formant = form ** amount
    return pitch, formant, v["fx"]


# --------------------------------------------------------------------------
# Streaming processor
# --------------------------------------------------------------------------
class Shifter:
    """Streaming STFT pitch + formant shifter (mono float32)."""

    def __init__(self, sr=SR, n=2048, hop=512):
        self.sr, self.n, self.hop = sr, n, hop
        self.win = np.hanning(n).astype(np.float32)
        self.inbuf = np.zeros(n, np.float32)
        self.outbuf = np.zeros(n, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.prev_phase = np.zeros(n // 2 + 1)
        self.out_phase = np.zeros(n // 2 + 1)
        self.k = np.arange(n // 2 + 1)
        self.expected = 2 * np.pi * hop * self.k / n
        self.norm = 1.0 / (np.sum(self.win ** 2) / hop)
        self.lifter = int(32 * n / 1024)
        self.pitch, self.formant, self.fx = 1.0, 1.0, []
        self.rng = np.random.default_rng(1)
        self.robot_phase = 0.0

    def set(self, pitch, formant, fx):
        self.pitch, self.formant, self.fx = float(pitch), float(formant), list(fx)

    def _envelope(self, mag):
        logm = np.log(mag + 1e-7)
        cep = np.fft.irfft(logm)
        cep[self.lifter:-self.lifter] = 0
        return np.exp(np.fft.rfft(cep).real[: len(mag)])

    def _frame(self, frame):
        X = np.fft.rfft(frame * self.win)
        mag, ph = np.abs(X), np.angle(X)
        dphi = ph - self.prev_phase - self.expected
        self.prev_phase = ph
        dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
        true_bin = self.k + dphi * self.n / (2 * np.pi * self.hop)

        p, f = self.pitch, self.formant
        bypass = abs(p - 1) < 1e-3 and abs(f - 1) < 1e-3 and not any(x in self.fx for x in ("robot", "whisper"))
        if bypass:
            out_mag = mag
            out_freq = true_bin
        else:
            env = self._envelope(mag)
            exc = mag / (env + 1e-9)
            src = self.k / p
            exc_s = np.interp(src, self.k, exc, right=0.0)
            freq_s = np.interp(src, self.k, true_bin, right=0.0) * p
            env_s = np.interp(self.k / f, self.k, env, right=env[-1] * 0.1)
            out_mag = exc_s * env_s
            out_freq = freq_s
        if "robot" in self.fx:
            # constant phase per frame = buzz at sr/hop, then shift that by pitch
            out = out_mag * np.where(self.k % 2 == 0, 1.0, -1.0)  # pulse in the window centre
        elif "whisper" in self.fx:
            out = out_mag * np.exp(1j * self.rng.uniform(-np.pi, np.pi, len(out_mag)))
        else:
            self.out_phase = self.out_phase + 2 * np.pi * self.hop * out_freq / self.n
            self.out_phase = (self.out_phase + np.pi) % (2 * np.pi) - np.pi
            out = out_mag * np.exp(1j * self.out_phase)
        y = np.fft.irfft(out, self.n).astype(np.float32) * self.win * self.norm
        return y

    def process(self, x):
        """Feed any number of samples, get the same number back (latency = n)."""
        x = np.asarray(x, np.float32)
        self.pending = np.concatenate([self.pending, x])
        out = []
        while len(self.pending) >= self.hop:
            chunk = self.pending[: self.hop]
            self.pending = self.pending[self.hop:]
            self.inbuf = np.concatenate([self.inbuf[self.hop:], chunk])
            y = self._frame(self.inbuf)
            self.outbuf += y
            out.append(self.outbuf[: self.hop].copy())
            self.outbuf = np.concatenate([self.outbuf[self.hop:], np.zeros(self.hop, np.float32)])
        if not out:
            return np.zeros(0, np.float32)
        return np.concatenate(out)


class PostFX:
    """Colour effects after the shifter."""

    def __init__(self, sr=SR):
        self.sr = sr
        self.delay = np.zeros(int(sr * 0.6), np.float32)
        self.dpos = 0
        self.lp = 0.0
        self.hp_x = 0.0
        self.hp_y = 0.0
        self.ring = 0.0
        self.combs = [np.zeros(int(sr * d), np.float32) for d in (0.0297, 0.0371, 0.0411, 0.0437)]
        self.cpos = [0, 0, 0, 0]

    def _biquad_band(self, x, lo, hi):
        # cheap: one-pole high-pass then one-pole low-pass, per sample (vectorised with lfilter-like loop)
        a_hp = math.exp(-2 * math.pi * lo / self.sr)
        a_lp = math.exp(-2 * math.pi * hi / self.sr)
        y = np.empty_like(x)
        hx, hy, lp = self.hp_x, self.hp_y, self.lp
        for i, s in enumerate(x):
            hy = a_hp * (hy + s - hx)
            hx = s
            lp = (1 - a_lp) * hy + a_lp * lp
            y[i] = lp
        self.hp_x, self.hp_y, self.lp = hx, hy, lp
        return y

    def __call__(self, x, fx, dry=None):
        if "radio" in fx:
            x = self._biquad_band(x, 350, 3200)
            x = np.tanh(x * 4.0) * 0.5
        if "growl" in fx:
            t = (np.arange(len(x)) + self.ring) / self.sr
            self.ring += len(x)
            x = x * (0.75 + 0.25 * np.sin(2 * np.pi * 42 * t))
            x = np.tanh(x * 2.2) * 0.6
        if "metal" in fx:
            t = (np.arange(len(x)) + self.ring) / self.sr
            self.ring += len(x)
            x = 0.55 * x + 0.45 * x * np.sin(2 * np.pi * 70 * t)
        if "double" in fx and dry is not None and len(dry) == len(x):
            x = 0.7 * x + 0.3 * dry
        if "air" in fx:
            x = x * 1.05
        if "reverb" in fx:
            out = x.copy()
            for ci, buf in enumerate(self.combs):
                L = len(buf)
                pos = self.cpos[ci]
                for i in range(len(x)):
                    v = buf[pos]
                    buf[pos] = x[i] + v * 0.72
                    out[i] += v * 0.18
                    pos = (pos + 1) % L
                self.cpos[ci] = pos
            x = out
        return x


# --------------------------------------------------------------------------
# Devices + engine
# --------------------------------------------------------------------------
def list_devices():
    ins, outs = [], []
    try:
        import sounddevice as sd
        hostapis = sd.query_hostapis()
        for i, d in enumerate(sd.query_devices()):
            api = hostapis[d["hostapi"]]["name"]
            if "MME" not in api and "WASAPI" not in api:
                continue  # one list, no duplicates
            name = d["name"]
            if d["max_input_channels"] > 0:
                ins.append((i, name, api))
            if d["max_output_channels"] > 0:
                outs.append((i, name, api))
    except Exception:
        core.log("audio devices", traceback.format_exc())
    return ins, outs


def find_cable():
    """Index of VB-Audio 'CABLE Input' (where we play), or None."""
    _, outs = list_devices()
    for i, n, api in outs:
        if "cable input" in n.lower():
            return i
    for i, n, api in outs:
        if "virtual" in n.lower() and "cable" in n.lower():
            return i
    return None


def record(seconds, device=None, sr=SR):
    import sounddevice as sd
    x = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    return x[:, 0]


class VoiceEngine:
    """Mic -> shifter/AI -> post fx -> virtual cable (+ optional monitor)."""

    def __init__(self, settings):
        self.s = settings
        self.stream = None
        self.monitor = None
        self.lock = threading.Lock()
        self.shifter = Shifter()
        self.post = PostFX()
        self.fx = []
        self.ai = None
        self.level_in = 0.0
        self.level_out = 0.0
        self.mon_q = deque(maxlen=48)
        self.error = None
        self.muted = False
        self._agc = 1.0
        self._gate = 0.0

    def running(self):
        return self.stream is not None

    def apply_voice(self):
        v = self.s.get("voice", "natural")
        pitch, form, fx = voice_params(v, self.s.get("voice_profile"), float(self.s.get("voice_amount", 1.0)),
                                       float(self.s.get("voice_semitones", 0.0)))
        with self.lock:
            self.shifter.set(pitch, form, fx)
            self.fx = fx

    def start(self):
        import sounddevice as sd
        self.stop()
        n = 1024 if self.s.get("voice_quality", "quality") == "fast" else 2048
        self.shifter = Shifter(n=n, hop=n // 4)
        self.post = PostFX()
        self.apply_voice()
        out_dev = self.s.get("voice_out")
        if out_dev is None:
            out_dev = find_cable()
        if out_dev is None:
            raise RuntimeError("no_cable")
        in_dev = self.s.get("voice_in")
        if self.s.get("voice_engine") == "ai" and self.s.get("ai_model"):
            from .voice_ai import AIVoice
            try:
                self.ai = AIVoice(self.s.get("ai_model"), self.s.get("voice_profile"),
                                  float(self.s.get("ai_semitones", 0.0)))
            except Exception as e:
                core.log("AI voice", traceback.format_exc())
                self.ai = None
                self.error = "ai_fail:" + str(e)

        def cb(indata, outdata, frames, t, status):
            try:
                x = indata[:, 0].astype(np.float32) * float(self.s.get("voice_in_gain", 1.0))
                rms = float(np.sqrt(np.mean(x ** 2)))
                # automatic gain: quiet mics get louder (speech only, max x8)
                if self.s.get("voice_agc", True) and rms > 0.004:
                    want = min(8.0, max(0.5, 0.07 / rms))
                    self._agc = self._agc * 0.97 + want * 0.03
                x = x * (self._agc if self.s.get("voice_agc", True) else 1.0)
                # noise gate: silence between words stays silent (no hiss, no robot buzz)
                gate = float(self.s.get("voice_gate", 0.012))
                level = rms * (self._agc if self.s.get("voice_agc", True) else 1.0)
                self._gate = min(1.0, self._gate + 0.25) if level > gate else max(0.0, self._gate - 0.08)
                x = x * self._gate
                self.level_in = float(np.sqrt(np.mean(x ** 2)))
                if self.muted:
                    y = np.zeros_like(x)
                elif self.ai is not None:
                    y = self.ai.process(x)
                else:
                    with self.lock:
                        y = self.shifter.process(x)
                        y = self.post(y, self.fx, dry=x)
                    if len(y) < frames:
                        y = np.concatenate([np.zeros(frames - len(y), np.float32), y])
                y = np.clip(y[:frames] * float(self.s.get("voice_gain", 1.0)), -1, 1)
                self.level_out = float(np.sqrt(np.mean(y ** 2)))
                outdata[:, 0] = y
                if outdata.shape[1] > 1:
                    outdata[:, 1:] = y[:, None]
                if self.monitor is not None:
                    self.mon_q.append(y.copy())
            except Exception:
                outdata[:] = 0
                core.log("voice callback", traceback.format_exc())

        out_ch = max(1, min(2, sd.query_devices(out_dev)["max_output_channels"]))
        self.stream = sd.Stream(samplerate=SR, blocksize=256, dtype="float32", channels=(1, out_ch),
                                device=(in_dev, out_dev), latency="low", callback=cb)
        self.stream.start()
        if self.s.get("voice_monitor"):
            self._start_monitor()

    def _start_monitor(self):
        import sounddevice as sd

        def mcb(outdata, frames, t, status):
            buf = np.zeros(frames, np.float32)
            filled = 0
            while filled < frames and self.mon_q:
                c = self.mon_q.popleft()
                take = min(len(c), frames - filled)
                buf[filled:filled + take] = c[:take]
                filled += take
            outdata[:, 0] = buf
            if outdata.shape[1] > 1:
                outdata[:, 1:] = buf[:, None]
        try:
            dev = self.s.get("voice_monitor_dev")
            ch = max(1, min(2, sd.query_devices(dev if dev is not None else sd.default.device[1])["max_output_channels"]))
            self.monitor = sd.OutputStream(samplerate=SR, blocksize=256, channels=ch, dtype="float32",
                                           device=dev, latency="low", callback=mcb)
            self.monitor.start()
        except Exception:
            core.log("monitor", traceback.format_exc())
            self.monitor = None

    def stop(self):
        for st in (self.stream, self.monitor):
            if st is not None:
                try:
                    st.stop()
                    st.close()
                except Exception:
                    pass
        self.stream = self.monitor = None
        self.ai = None


def process_offline(x, voice, profile, amount=1.0, semis=0.0, sr=SR):
    """For the preview button and tests."""
    sh, post = Shifter(sr), PostFX(sr)
    p, f, fx = voice_params(voice, profile, amount, semis)
    sh.set(p, f, fx)
    out = []
    for s in range(0, len(x), 256):
        c = x[s:s + 256].astype(np.float32)
        y = sh.process(c)
        out.append(post(y, fx, dry=c[: len(y)] if len(y) == len(c) else None))
    return np.concatenate(out) if out else np.zeros(0, np.float32)
