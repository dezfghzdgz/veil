"""Guided calibration window: live picture, one instruction at a time."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from .calibrate import STEPS, Session
from .i18n import tr


class CalibDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.session = None
        self._seen = None
        self.setWindowTitle(tr("cal_title"))
        self.setObjectName("root")
        self.setMinimumSize(720, 640)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 18)
        v.setSpacing(10)
        self.pic = QLabel(alignment=Qt.AlignCenter)
        self.pic.setMinimumSize(640, 360)
        v.addWidget(self.pic, 1)
        self.head = QLabel(tr("cal_title"), alignment=Qt.AlignCenter)
        self.head.setObjectName("h1")
        v.addWidget(self.head)
        self.text = QLabel(tr("cal_intro"), alignment=Qt.AlignCenter)
        self.text.setWordWrap(True)
        v.addWidget(self.text)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        v.addWidget(self.bar)
        nav = QHBoxLayout()
        self.b_skip = QPushButton(tr("cal_later"))
        self.b_skip.clicked.connect(self._skip)
        nav.addWidget(self.b_skip)
        nav.addStretch()
        self.count = QLabel("")
        nav.addWidget(self.count)
        self.b_go = QPushButton(tr("cal_start"))
        self.b_go.setObjectName("primary")
        self.b_go.clicked.connect(self._go)
        nav.addWidget(self.b_go)
        v.addLayout(nav)
        win.engine.frame_ready.connect(self._frame)
        self.timer = QTimer(self, interval=60)
        self.timer.timeout.connect(self._tick)
        self.finished.connect(self._close)

    def _frame(self, img):
        self.pic.setPixmap(QPixmap.fromImage(img).scaled(self.pic.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def _go(self):
        if self.session is not None and self.session.finished:
            self.accept()
            return
        self.session = Session()
        self.win.engine.calib = self.session
        self.b_go.hide()
        self.b_skip.setText(tr("cal_skip"))
        self.timer.start()
        self._tick()

    def _skip(self):
        if self.session is None or self.session.finished:
            self.reject()
        else:
            self.session.skip()

    def _tick(self):
        s = self.session
        if s.finished:
            self.timer.stop()
            self.win.engine.calib = None
            p = s.profile()
            if p.done:
                self.win.engine.learner.profile = p
                self.win.engine.learner.save()
            QApplication.beep()
            self.head.setText(tr("cal_done" if p.done else "cal_nothing"))
            self.text.setText(tr("cal_done_text") if p.done else "")
            self.bar.setValue(100)
            self.count.setText("")
            self.b_skip.hide()
            self.b_go.setText(tr("cal_close"))
            self.b_go.show()
            return
        key = (s.step, s.state)
        if key != self._seen:
            # sound when a step ends: with closed eyes you can't see the text
            if self._seen is not None and self._seen[0] != s.step or s.state == "retry":
                QApplication.beep()
            self._seen = key
        self.head.setText(tr("cal_" + s.step))
        if s.state == "retry":
            self.text.setText(tr("cal_retry"))
        elif s.state == "measure" and s.stalled():
            self.text.setText(tr("cal_no_arms" if s.step == "arms" else "cal_no_face"))
        else:
            self.text.setText(tr("cal_" + s.step + "_text"))
        self.bar.setValue(int(s.progress * 100))
        self.count.setText(f"{s.i + 1} / {len(STEPS)}")

    def _close(self, *_):
        self.timer.stop()
        self.win.engine.calib = None
        try:
            self.win.engine.frame_ready.disconnect(self._frame)
        except (RuntimeError, TypeError):
            pass
