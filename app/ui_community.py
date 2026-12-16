"""Community page: filters from other people, one click to add."""
from __future__ import annotations

import webbrowser

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from . import community
from .i18n import tr
from .icons import icon
from .ui_voice import Worker


def _l(t, obj=None):
    l = QLabel(t)
    if obj:
        l.setObjectName(obj)
    return l


class CommunityPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        v = QVBoxLayout(self)
        v.setContentsMargins(26, 22, 26, 22)
        v.setSpacing(14)
        top = QHBoxLayout()
        top.addWidget(_l(tr("nav_community"), "h1"))
        top.addStretch()
        rf = QPushButton(tr("refresh"))
        rf.clicked.connect(self.load)
        top.addWidget(rf)
        share = QPushButton(tr("share_filter"))
        share.setObjectName("primary")
        share.setIcon(icon("upload", "#ffffff", 16))
        share.clicked.connect(self.share)
        top.addWidget(share)
        v.addLayout(top)
        self.status = _l(tr("loading"), "muted")
        v.addWidget(self.status)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.viewport().setObjectName("vp")
        host = QWidget()
        host.setObjectName("scrollhost")
        self.grid = QGridLayout(host)
        self.grid.setSpacing(14)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        sc.setWidget(host)
        v.addWidget(sc, 1)
        self.loaded = False

    def showEvent(self, e):
        super().showEvent(e)
        if not self.loaded:
            self.load()

    def load(self):
        self.loaded = True
        self.status.setText(tr("loading"))

        def job():
            items = community.fetch_index()
            for it in items:
                try:
                    it["_thumb"] = community.fetch_bytes(it["thumb"]) if it.get("thumb") else None
                except Exception:
                    it["_thumb"] = None
            return items
        self.worker = Worker(job)
        self.worker.done.connect(self._show)
        self.worker.start()

    def _show(self, items, err):
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        if err is not None:
            self.status.setText(tr("comm_offline"))
            return
        self.status.setText(tr("comm_count").format(n=len(items)))
        for i, it in enumerate(items):
            card = QFrame()
            card.setObjectName("card")
            card.setFixedWidth(250)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 8, 8, 10)
            img = QLabel()
            if it.get("_thumb"):
                pm = QPixmap()
                pm.loadFromData(it["_thumb"])
                img.setPixmap(pm.scaled(234, 170, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            cl.addWidget(img)
            row = QHBoxLayout()
            col = QVBoxLayout()
            col.addWidget(_l(it.get("name", "?"), "h2"))
            col.addWidget(_l(it.get("author", ""), "muted"))
            row.addLayout(col, 1)
            b = QPushButton(tr("get"))
            b.setObjectName("primary")
            b.clicked.connect(lambda _=0, it=it: self.get(it))
            row.addWidget(b)
            cl.addLayout(row)
            self.grid.addWidget(card, i // 4, i % 4)

    def get(self, it):
        try:
            path = community.download_package(it["package"])
            f = self.win.library.import_package(path)
            self.win._after_library_change(f"{tr('added')}: {f.name}")
            self.win.try_filter(f)
        except Exception as e:
            QMessageBox.warning(self, tr("nav_community"), str(e))

    def share(self):
        QMessageBox.information(self, tr("share_filter"), tr("share_help"))
        webbrowser.open(community.SUBMIT_URL)
