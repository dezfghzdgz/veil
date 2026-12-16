"""Veil Pro page + first-run guide."""
from __future__ import annotations

import webbrowser

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from . import core, license
from .i18n import tr
from .icons import icon

PRICES = {"month": "€4.99", "year": "€29.99", "lifetime": "€49"}


def _l(t, obj=None):
    l = QLabel(t)
    if obj:
        l.setObjectName(obj)
    l.setWordWrap(True)
    return l


class ProPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        v = QVBoxLayout(self)
        v.setContentsMargins(26, 22, 26, 22)
        v.setSpacing(16)
        v.addWidget(_l("Veil Pro", "h1"))
        state = _l(tr("beta_unlocked") if license.BETA else (tr("pro_active") if win.pro else tr("pro_free")),
                   "chipOn" if win.pro else "chip")
        state.setWordWrap(False)
        row = QHBoxLayout()
        row.addWidget(state)
        row.addStretch()
        v.addLayout(row)

        # comparison
        card = QFrame()
        card.setObjectName("card")
        g = QGridLayout(card)
        g.setContentsMargins(18, 14, 18, 14)
        g.setHorizontalSpacing(30)
        g.setVerticalSpacing(10)
        g.addWidget(_l("", "h2"), 0, 0)
        g.addWidget(_l(tr("pro_col_free"), "h2"), 0, 1)
        g.addWidget(_l("Pro", "h2"), 0, 2)
        rows = [
            ("pro_r_tracking", "✔", "✔"), ("pro_r_shield", "✔", "✔"), ("pro_r_vcam", tr("pro_watermark"), "✔"),
            ("pro_r_filters", "6", tr("pro_all")), ("pro_r_own", "–", "✔"), ("pro_r_bg", tr("pro_blur_only"), "✔"),
            ("pro_r_frame", "–", "✔"), ("pro_r_res", "720p 30", "1080p 60"),
            ("pro_r_voices", "6", tr("pro_all")), ("pro_r_ai", "–", "✔"),
        ]
        for i, (k, a, b) in enumerate(rows, 1):
            g.addWidget(_l(tr(k)), i, 0)
            g.addWidget(_l(a, "muted"), i, 1)
            g.addWidget(_l(b), i, 2)
        v.addWidget(card)

        # prices
        pr = QHBoxLayout()
        for key in ("month", "year", "lifetime"):
            c = QFrame()
            c.setObjectName("card")
            cl = QVBoxLayout(c)
            cl.setContentsMargins(18, 14, 18, 14)
            cl.addWidget(_l(tr("price_" + key), "muted"))
            p = _l(PRICES[key], "h1")
            cl.addWidget(p)
            if key == "lifetime":
                cl.addWidget(_l(tr("price_best"), "muted"))
            pr.addWidget(c)
        v.addLayout(pr)

        buy = QPushButton(tr("pro_buy") if license.STORE_URL else tr("pro_soon"))
        buy.setObjectName("primary")
        buy.setEnabled(bool(license.STORE_URL))
        buy.clicked.connect(lambda: webbrowser.open(license.STORE_URL))

        keyrow = QHBoxLayout()
        self.key = QLineEdit()
        self.key.setPlaceholderText(tr("pro_key_ph"))
        keyrow.addWidget(self.key, 1)
        act = QPushButton(tr("pro_activate"))
        act.clicked.connect(self.activate)
        keyrow.addWidget(act)
        keyrow.addWidget(buy)
        v.addLayout(keyrow)
        if win.pro:
            de = QPushButton(tr("pro_deactivate"))
            de.clicked.connect(self.deactivate)
            r2 = QHBoxLayout()
            r2.addStretch()
            r2.addWidget(de)
            v.addLayout(r2)
        v.addStretch()

    def activate(self):
        ok, msg = license.activate(self.win.settings, self.key.text())
        if ok:
            QMessageBox.information(self, "Veil Pro", tr("pro_thanks"))
            self.win.on_license_changed()
        else:
            QMessageBox.warning(self, "Veil Pro", tr("pro_key_bad") + (f"\n\n{msg}" if msg not in ("invalid",) else ""))

    def deactivate(self):
        license.deactivate(self.win.settings)
        self.win.on_license_changed()


class FirstRun(QDialog):
    """Short guide on the first start: camera -> virtual camera -> voice -> first filter."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Veil")
        self.setMinimumSize(620, 440)
        self.setObjectName("root")
        v = QVBoxLayout(self)
        v.setContentsMargins(26, 22, 26, 18)
        self.stack = QStackedWidget()
        v.addWidget(self.stack, 1)

        # 1 welcome
        p = QWidget()
        l = QVBoxLayout(p)
        l.addWidget(_l(tr("fr_welcome"), "h1"))
        l.addWidget(_l(tr("fr_welcome_text")))
        lang = QComboBox()
        lang.addItem("English", "en")
        lang.addItem("Čeština", "cs")
        lang.setCurrentIndex(max(0, lang.findData(win.settings.get("language", "en"))))
        lang.currentIndexChanged.connect(lambda i: self._lang(lang.itemData(i)))
        l.addWidget(lang)
        l.addStretch()
        self.stack.addWidget(p)

        # 2 virtual camera
        p = QWidget()
        l = QVBoxLayout(p)
        l.addWidget(_l(tr("fr_cam"), "h1"))
        l.addWidget(_l(tr("fr_cam_text")))
        b = QPushButton(tr("vcam_install"))
        b.setObjectName("primary")
        b.clicked.connect(win.install_veil_camera)
        l.addWidget(b, 0, Qt.AlignLeft)
        l.addStretch()
        self.stack.addWidget(p)

        # 3 voice
        p = QWidget()
        l = QVBoxLayout(p)
        l.addWidget(_l(tr("fr_voice"), "h1"))
        l.addWidget(_l(tr("fr_voice_text")))
        b = QPushButton(tr("v_get_cable"))
        b.clicked.connect(lambda: webbrowser.open("https://vb-audio.com/Cable/"))
        l.addWidget(b, 0, Qt.AlignLeft)
        l.addStretch()
        self.stack.addWidget(p)

        # 4 first filter
        p = QWidget()
        l = QVBoxLayout(p)
        l.addWidget(_l(tr("fr_filter"), "h1"))
        l.addWidget(_l(tr("fr_filter_text")))
        row = QHBoxLayout()
        for fid in ("glitch-censor", "blur-face", "void-face", "smiley"):
            f = win.library.get(fid)
            if not f:
                continue
            fb = QPushButton(f.name)
            fb.setObjectName("tag")
            fb.setMinimumHeight(40)
            fb.clicked.connect(lambda _=0, f=f: (win.add_layer(f), self.finish()))
            row.addWidget(fb)
        l.addLayout(row)
        l.addStretch()
        self.stack.addWidget(p)

        nav = QHBoxLayout()
        self.skip = QPushButton(tr("fr_skip"))
        self.skip.clicked.connect(self.finish)
        nav.addWidget(self.skip)
        nav.addStretch()
        self.step = QLabel()
        nav.addWidget(self.step)
        self.next = QPushButton(tr("fr_next"))
        self.next.setObjectName("primary")
        self.next.clicked.connect(self.go_next)
        nav.addWidget(self.next)
        v.addLayout(nav)
        self._upd()

    def _lang(self, lang):
        self.win.settings["language"] = lang
        self.win.settings.save()
        from .i18n import set_lang
        set_lang(lang)

    def _upd(self):
        i = self.stack.currentIndex()
        self.step.setText(f"{i + 1} / {self.stack.count()}")
        self.next.setText(tr("fr_done") if i == self.stack.count() - 1 else tr("fr_next"))

    def go_next(self):
        i = self.stack.currentIndex()
        if i == self.stack.count() - 1:
            self.finish()
            return
        self.stack.setCurrentIndex(i + 1)
        self._upd()

    def finish(self):
        self.win.settings["onboarded"] = True
        self.win.settings.save()
        self.accept()
