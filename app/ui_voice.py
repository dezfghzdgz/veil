"""Voice page: calibration, voices, AI, devices."""
from __future__ import annotations

import os
import traceback
import webbrowser

import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
)

from . import core, license
from .i18n import tr
from .icons import icon

CABLE_URL = "https://vb-audio.com/Cable/"
VOICE_ORDER = ["natural", "female", "male", "anon", "robot", "radio", "troll", "demon", "child",
               "android", "whisper", "chipmunk", "giant", "ghost"]


class Worker(QThread):
    done = Signal(object, object)   # result, error

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(), None)
        except Exception as e:
            core.log("worker", traceback.format_exc())
            self.done.emit(None, e)


def _label(t, obj=None):
    l = QLabel(t)
    if obj:
        l.setObjectName(obj)
    l.setWordWrap(True)
    return l


class VoicePage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        s = win.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 22, 26, 22)
        top = QHBoxLayout()
        top.addWidget(_label(tr("nav_voice"), "h1"))
        top.addStretch()
        self.onoff = QPushButton()
        self.onoff.setObjectName("primary")
        self.onoff.clicked.connect(win.toggle_voice)
        top.addWidget(self.onoff)
        outer.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.viewport().setObjectName("vp")
        host = QWidget()
        host.setObjectName("scrollhost")
        lay = QVBoxLayout(host)
        lay.setSpacing(14)
        lay.setContentsMargins(0, 8, 0, 0)

        # status: cable + meters
        st = self._card(lay, "live", tr("v_status"))
        self.cable_line = _label("", "muted")
        st.addWidget(self.cable_line)
        cab = QHBoxLayout()
        self.cable_btn = QPushButton(tr("v_get_cable"))
        self.cable_btn.clicked.connect(lambda: webbrowser.open(CABLE_URL))
        cab.addWidget(self.cable_btn)
        cab.addStretch()
        st.addLayout(cab)
        self.meter_in = QProgressBar()
        self.meter_out = QProgressBar()
        for m, t in ((self.meter_in, tr("v_mic")), (self.meter_out, tr("v_out"))):
            m.setTextVisible(False)
            m.setFixedHeight(6)
            r = QHBoxLayout()
            l = QLabel(t)
            l.setFixedWidth(90)
            r.addWidget(l)
            r.addWidget(m)
            st.addLayout(r)

        # calibration
        cal = self._card(lay, "cam", tr("v_calibrate"))
        cal.addWidget(_label(tr("v_cal_help"), "muted"))
        self.read_text = _label(tr("v_cal_text"))
        self.read_text.setStyleSheet("background:#1a1a24; border-radius:10px; padding:12px; font-size:14px;")
        cal.addWidget(self.read_text)
        r = QHBoxLayout()
        self.cal_btn = QPushButton(tr("v_record"))
        self.cal_btn.setObjectName("primary")
        self.cal_btn.clicked.connect(self.calibrate)
        r.addWidget(self.cal_btn)
        self.cal_bar = QProgressBar()
        self.cal_bar.setTextVisible(False)
        self.cal_bar.setFixedHeight(6)
        self.cal_bar.hide()
        r.addWidget(self.cal_bar, 1)
        self.cal_result = _label("", "muted")
        r.addWidget(self.cal_result, 1)
        cal.addLayout(r)

        # voices
        vc = self._card(lay, "library", tr("v_voices"))
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        vc.addLayout(self.grid)
        self._sl(vc, tr("v_amount"), 0.0, 1.5, s.get("voice_amount", 1.0), "voice_amount", tr("v_amount_help"))
        self._sl(vc, tr("v_semis"), -12, 12, s.get("voice_semitones", 0.0), "voice_semitones")
        self._sl(vc, tr("v_gain"), 0.2, 2.5, s.get("voice_gain", 1.0), "voice_gain")
        pr = QHBoxLayout()
        self.preview_btn = QPushButton(tr("v_preview"))
        self.preview_btn.setIcon(icon("play", size=14))
        self.preview_btn.clicked.connect(self.preview)
        pr.addWidget(self.preview_btn)
        pr.addWidget(_label(tr("v_preview_help"), "muted"), 1)
        vc.addLayout(pr)

        # engine
        en = self._card(lay, "settings", tr("v_engine"))
        self.engine_cb = QComboBox()
        self.engine_cb.addItem(tr("v_classic"), "classic")
        self.engine_cb.addItem(tr("v_ai") + ("" if win.pro else "  · PRO"), "ai")
        self.engine_cb.setCurrentIndex(1 if s.get("voice_engine") == "ai" else 0)
        self.engine_cb.currentIndexChanged.connect(self._engine_changed)
        self._row(en, tr("v_engine"), self.engine_cb, tr("v_engine_help"))
        q = QComboBox()
        q.addItem(tr("v_q_quality"), "quality")
        q.addItem(tr("v_q_fast"), "fast")
        q.setCurrentIndex(1 if s.get("voice_quality") == "fast" else 0)
        q.currentIndexChanged.connect(lambda i: self._set("voice_quality", q.itemData(i), restart=True))
        self._row(en, tr("v_quality"), q, tr("v_quality_help"))
        self.ai_box = QWidget()
        al = QVBoxLayout(self.ai_box)
        al.setContentsMargins(0, 0, 0, 0)
        al.addWidget(_label(tr("v_ai_help"), "muted"))
        m = s.get("ai_model") or {}
        self.ai_voice = QLineEdit(m.get("voice", ""))
        self.ai_enc = QLineEdit(m.get("encoder", ""))
        self.ai_f0 = QLineEdit(str(m.get("target_f0") or ""))
        self.ai_f0.setPlaceholderText("220")
        for le, lab, flt in ((self.ai_voice, tr("v_ai_model"), "*.onnx"), (self.ai_enc, tr("v_ai_encoder"), "*.onnx")):
            rr = QHBoxLayout()
            rr.addWidget(QLabel(lab))
            rr.addWidget(le, 1)
            b = QPushButton("…")
            b.clicked.connect(lambda _=0, le=le, flt=flt: self._pick(le, flt))
            rr.addWidget(b)
            al.addLayout(rr)
        rr = QHBoxLayout()
        rr.addWidget(QLabel(tr("v_ai_f0")))
        rr.addWidget(self.ai_f0)
        save = QPushButton(tr("v_ai_save"))
        save.clicked.connect(self._save_ai)
        rr.addStretch()
        rr.addWidget(save)
        al.addLayout(rr)
        en.addWidget(self.ai_box)

        # devices
        dv = self._card(lay, "upload", tr("v_devices"))
        from .voice import list_devices
        ins, outs = list_devices()
        self.in_cb = QComboBox()
        self.in_cb.addItem(tr("v_default"), None)
        for i, n, api in ins:
            if "cable" not in n.lower():
                self.in_cb.addItem(n, i)
        self.in_cb.setCurrentIndex(max(0, self.in_cb.findData(s.get("voice_in"))))
        self.in_cb.currentIndexChanged.connect(lambda i: self._set("voice_in", self.in_cb.itemData(i), restart=True))
        self._row(dv, tr("v_mic"), self.in_cb)
        self.out_cb = QComboBox()
        self.out_cb.addItem(tr("v_auto_cable"), None)
        for i, n, api in outs:
            self.out_cb.addItem(n, i)
        self.out_cb.setCurrentIndex(max(0, self.out_cb.findData(s.get("voice_out"))))
        self.out_cb.currentIndexChanged.connect(lambda i: self._set("voice_out", self.out_cb.itemData(i), restart=True))
        self._row(dv, tr("v_out"), self.out_cb, tr("v_out_help"))
        agc = QCheckBox()
        agc.setChecked(bool(s.get("voice_agc", True)))
        agc.toggled.connect(lambda v: self._set("voice_agc", v))
        self._row(dv, tr("v_agc"), agc, tr("v_agc_help"))
        self._sl(dv, tr("v_in_gain"), 0.5, 6.0, s.get("voice_in_gain", 1.0), "voice_in_gain")
        self._sl(dv, tr("v_gate"), 0.0, 0.05, s.get("voice_gate", 0.012), "voice_gate", tr("v_gate_help"))
        mon = QCheckBox()
        mon.setChecked(bool(s.get("voice_monitor")))
        mon.toggled.connect(lambda v: self._set("voice_monitor", v, restart=True))
        self._row(dv, tr("v_monitor"), mon, tr("v_monitor_help"))

        lay.addStretch()
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)

        self.timer = QTimer(self, interval=80)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self.refresh()

    # ---------------------------------------------------------------- helpers
    def _card(self, lay, ic, title):
        card = QFrame()
        card.setObjectName("card")
        v = QVBoxLayout(card)
        v.setContentsMargins(18, 14, 18, 14)
        v.setSpacing(10)
        h = QHBoxLayout()
        il = QLabel()
        il.setPixmap(icon(ic, size=18).pixmap(18, 18))
        h.addWidget(il)
        h.addWidget(_label(title, "h2"))
        h.addStretch()
        v.addLayout(h)
        lay.addWidget(card)
        return v

    def _row(self, v, text, w, help_text=None):
        from .ui import help_dot
        r = QHBoxLayout()
        r.addWidget(QLabel(text))
        if help_text:
            r.addWidget(help_dot(help_text))
        r.addStretch()
        if isinstance(w, QComboBox):
            w.setMinimumWidth(260)
        r.addWidget(w)
        v.addLayout(r)

    def _sl(self, v, text, lo, hi, val, key, help_text=None):
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 1000)
        s.setValue(int((float(val) - lo) / (hi - lo) * 1000))
        s.setFixedWidth(260)

        def ch(x):
            self.win.settings[key] = round(lo + (hi - lo) * x / 1000, 3)
            self.win.voice.apply_voice()
        s.valueChanged.connect(ch)
        s.sliderReleased.connect(self.win.settings.save)
        self._row(v, text, s, help_text)

    def _set(self, key, value, restart=False):
        self.win.settings[key] = value
        self.win.settings.save()
        if restart and self.win.voice.running():
            self.win.start_voice()

    def _pick(self, le, flt):
        fn, _ = QFileDialog.getOpenFileName(self, "ONNX", "", f"ONNX ({flt})")
        if fn:
            le.setText(fn)

    def _save_ai(self):
        try:
            f0 = float(self.ai_f0.text()) if self.ai_f0.text().strip() else None
        except ValueError:
            f0 = None
        v, e = self.ai_voice.text().strip(), self.ai_enc.text().strip()
        if not (os.path.isfile(v) and os.path.isfile(e)):
            QMessageBox.warning(self, tr("v_ai"), tr("v_ai_missing"))
            return
        self._set("ai_model", {"voice": v, "encoder": e, "target_f0": f0}, restart=True)
        self.win.show_toast(tr("saved"))

    def _engine_changed(self, i):
        val = self.engine_cb.itemData(i)
        if val == "ai" and not self.win.pro:
            self.engine_cb.blockSignals(True)
            self.engine_cb.setCurrentIndex(0)
            self.engine_cb.blockSignals(False)
            self.win.show_pro()
            return
        self._set("voice_engine", val, restart=True)
        self.ai_box.setVisible(val == "ai")

    # ---------------------------------------------------------------- actions
    def refresh(self):
        s = self.win.settings
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        cur = s.get("voice", "natural")
        for i, v in enumerate(VOICE_ORDER):
            locked = not license.voice_allowed(v, self.win.pro)
            b = QPushButton(tr("voice_" + v) + ("  · PRO" if locked else ""))
            b.setObjectName("tag")
            b.setCheckable(True)
            b.setChecked(v == cur)
            b.setMinimumHeight(38)
            b.clicked.connect(lambda _=0, v=v, locked=locked: self.pick_voice(v, locked))
            self.grid.addWidget(b, i // 5, i % 5)
        prof = s.get("voice_profile")
        self.cal_result.setText(tr("v_your_voice").format(f0=round(prof["f0"])) if prof else tr("v_not_calibrated"))
        self.ai_box.setVisible(s.get("voice_engine") == "ai")
        self.onoff.setText(tr("v_turn_off") if self.win.voice.running() else tr("v_turn_on"))
        from .voice import find_cable
        try:
            has = find_cable() is not None
        except Exception:
            has = False
        self.cable_line.setText(tr("v_cable_ok") if has else tr("v_cable_missing"))
        self.cable_btn.setVisible(not has)

    def pick_voice(self, v, locked):
        if locked:
            self.win.show_pro()
            self.refresh()
            return
        self.win.settings["voice"] = v
        self.win.settings.save()
        self.win.voice.apply_voice()
        self.refresh()

    def calibrate(self):
        from .voice import calibrate, record
        self.cal_btn.setEnabled(False)
        self.cal_bar.show()
        self.cal_bar.setValue(0)
        self._t = 0
        self._cal_timer = QTimer(self, interval=100)
        self._cal_timer.timeout.connect(lambda: self.cal_bar.setValue(min(100, int((self._inc()) / 60 * 100))))
        self._cal_timer.start()
        was = self.win.voice.running()
        self.win.voice.stop()
        dev = self.win.settings.get("voice_in")
        self.worker = Worker(lambda: calibrate(record(6.0, dev)))

        def done(prof, err):
            self._cal_timer.stop()
            self.cal_bar.hide()
            self.cal_btn.setEnabled(True)
            if err is not None:
                QMessageBox.warning(self, tr("v_calibrate"), tr("v_cal_fail"))
            else:
                self.win.settings["voice_profile"] = prof
                self.win.settings.save()
                self.win.voice.apply_voice()
            if was:
                self.win.start_voice()
            self.refresh()
        self.worker.done.connect(done)
        self.worker.start()

    def _inc(self):
        self._t += 1
        return self._t

    def preview(self):
        from .voice import process_offline, record
        import sounddevice as sd
        self.preview_btn.setEnabled(False)
        s = self.win.settings
        was = self.win.voice.running()
        self.win.voice.stop()

        def job():
            x = record(3.0, s.get("voice_in"))
            y = process_offline(x, s.get("voice", "natural"), s.get("voice_profile"),
                                float(s.get("voice_amount", 1.0)), float(s.get("voice_semitones", 0.0)))
            sd.play(np.clip(y * float(s.get("voice_gain", 1.0)), -1, 1), 48000)
            sd.wait()
        self.win.show_toast(tr("v_speak_now"))
        self.worker = Worker(job)

        def done(_, err):
            self.preview_btn.setEnabled(True)
            if was:
                self.win.start_voice()
        self.worker.done.connect(done)
        self.worker.start()

    def _tick(self):
        v = self.win.voice
        self.meter_in.setValue(int(min(1.0, v.level_in * 6) * 100))
        self.meter_out.setValue(int(min(1.0, v.level_out * 6) * 100))
