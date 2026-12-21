"""Veil desktop UI (PySide6)."""
from __future__ import annotations

import os
import traceback

import cv2
from PySide6.QtCore import QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QStackedWidget, QToolButton, QToolTip, QVBoxLayout, QWidget,
)

from PySide6.QtWidgets import QSystemTrayIcon

from . import core, license
from .engine import Engine, list_cameras
from .hotkeys import Hotkeys
from .voice import VoiceEngine
from .filters import TYPE_PARAMS, Layer, Library, Renderer, make_thumbnail
from .i18n import set_lang, tr
from .icons import icon


def qss(accent):
    return f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", "Inter", sans-serif; font-size: 13px; color: #ececf1; }}
QMainWindow, #root {{ background: #0c0c11; }}
#sidebar {{ background: #111118; border-right: 1px solid #1f1f29; }}
#logo {{ font-size: 20px; font-weight: 700; letter-spacing: 1px; }}
#navbtn {{ border: none; text-align: left; padding: 10px 14px; border-radius: 10px; background: transparent; color: #a3a3b2; font-weight: 600; }}
#navbtn:hover {{ background: #1a1a24; color: #ececf1; }}
#navbtn:checked {{ background: #1e1e2b; color: #ffffff; border-left: 3px solid {accent}; padding-left: 11px; }}
#card {{ background: #15151d; border: 1px solid #22222d; border-radius: 16px; }}
#card:hover {{ border: 1px solid #2e2e3c; }}
#preview {{ background: #08080b; border-radius: 14px; }}
#h1 {{ font-size: 22px; font-weight: 700; }}
#h2 {{ font-size: 14px; font-weight: 700; color: #ffffff; }}
#muted {{ color: #8d8d9c; }}
#chip {{ background: #1c1c26; border-radius: 11px; padding: 4px 10px; color: #c9c9d4; font-weight: 600; }}
#chipOn {{ background: {accent}; border-radius: 11px; padding: 4px 10px; color: white; font-weight: 600; }}
QPushButton {{ background: #1f1f2a; border: 1px solid #2a2a37; border-radius: 10px; padding: 8px 14px; font-weight: 600; }}
QPushButton:hover {{ background: #262633; }}
QPushButton#primary {{ background: {accent}; border: none; color: white; }}
QPushButton#primary:hover {{ background: {QColor(accent).lighter(115).name()}; }}
QPushButton#tag {{ border-radius: 14px; padding: 5px 12px; background: #17171f; }}
QPushButton#tag:checked {{ background: {accent}; border-color: {accent}; color: white; }}
QToolButton {{ background: transparent; border: none; border-radius: 8px; padding: 4px; }}
QToolButton:hover {{ background: #24242f; }}
QToolButton#help {{ color: #7c7c8c; font-weight: 700; border: 1px solid #33333f; border-radius: 9px; min-width: 16px; max-width: 16px; min-height: 16px; max-height: 16px; padding: 0; font-size: 11px; }}
QLineEdit, QComboBox {{ background: #17171f; border: 1px solid #2a2a37; border-radius: 10px; padding: 7px 10px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: #17171f; border: 1px solid #2a2a37; selection-background-color: {accent}; }}
QSlider::groove:horizontal {{ height: 4px; background: #2a2a37; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QCheckBox::indicator {{ width: 34px; height: 18px; border-radius: 9px; background: #2a2a37; }}
QCheckBox::indicator:checked {{ background: {accent}; }}
QScrollArea {{ border: none; background: transparent; }}
#scrollhost {{ background: transparent; }}
#vp {{ background: transparent; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #2a2a37; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
#layerRow {{ background: #1a1a23; border-radius: 12px; border: 1px solid transparent; }}
#layerRowSel {{ background: #1f1f2c; border-radius: 12px; border: 1px solid {accent}; }}
#banner {{ background: {accent}; border-radius: 12px; }}
#toast {{ background: #23232f; border: 1px solid #33333f; border-radius: 12px; padding: 10px 16px; font-weight: 600; }}
QMenu {{ background: #17171f; border: 1px solid #2a2a37; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 7px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: #262633; }}
QProgressBar {{ background: #1c1c26; border: none; border-radius: 3px; height: 6px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
QToolTip {{ background: #1f1f2a; color: #ececf1; border: 1px solid #33333f; border-radius: 8px; padding: 8px; }}
"""


def app_icon():
    from PySide6.QtGui import QIcon
    p = os.path.join(core.resource_dir(), "assets", "icon.png")
    return QIcon(p) if os.path.isfile(p) else icon("shield", "#c4b5fd", 32)


def help_dot(text):
    b = QToolButton()
    b.setObjectName("help")
    b.setText("?")
    b.setToolTip(text)
    b.clicked.connect(lambda: QToolTip.showText(b.mapToGlobal(QPoint(0, 18)), text, b))
    return b


def tool(name, tip, cb, size=18):
    b = QToolButton()
    b.setIcon(icon(name, size=size))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tip)
    b.clicked.connect(cb)
    return b


def label(text, obj=None):
    l = QLabel(text)
    if obj:
        l.setObjectName(obj)
    return l


def cv_to_pixmap(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    q = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    return QPixmap.fromImage(q)


class Preview(QLabel):
    def __init__(self):
        super().__init__()
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img = None

    def set_image(self, img: QImage):
        self._img = img
        self._redraw()

    def resizeEvent(self, e):
        self._redraw()
        super().resizeEvent(e)

    def _redraw(self):
        if self._img is None:
            return
        pm = QPixmap.fromImage(self._img).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pm)


# ---------------------------------------------------------------------------
class ParamEditor(QWidget):
    changed = Signal()

    def __init__(self, layer: Layer, on_save):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.layer = layer
        head = QHBoxLayout()
        head.addWidget(label(layer.fdef.name, "h2"))
        head.addStretch()
        save = QPushButton(tr("save_mine"))
        save.setIcon(icon("save", size=16))
        save.clicked.connect(lambda: on_save(layer))
        head.addWidget(save)
        lay.addLayout(head)
        lay.addLayout(self._slider_row(tr("opacity"), 0, 1, layer.opacity, lambda v: setattr(layer, "opacity", v)))
        for key, lk, kind, lo, hi in TYPE_PARAMS.get(layer.fdef.type, []):
            val = layer.params.get(key)
            if kind == "float":
                lay.addLayout(self._slider_row(tr(lk), lo, hi, float(val), self._setter(key)))
            elif kind == "bool":
                row = QHBoxLayout()
                row.addWidget(label(tr(lk)))
                row.addStretch()
                cb = QCheckBox()
                cb.setChecked(bool(val))
                cb.toggled.connect(self._setter(key))
                row.addWidget(cb)
                lay.addLayout(row)
            elif kind == "color":
                row = QHBoxLayout()
                row.addWidget(label(tr(lk)))
                row.addStretch()
                btn = QPushButton()
                btn.setFixedSize(46, 26)
                btn.setStyleSheet(f"background:{val}; border-radius:8px; border:1px solid #444;")

                def pick(_=False, b=btn, k=key):
                    c = QColorDialog.getColor(QColor(self.layer.params.get(k, "#000000")), self)
                    if c.isValid():
                        self.layer.params[k] = c.name()
                        b.setStyleSheet(f"background:{c.name()}; border-radius:8px; border:1px solid #444;")
                btn.clicked.connect(pick)
                row.addWidget(btn)
                lay.addLayout(row)
            elif kind == "file":
                row = QHBoxLayout()
                row.addWidget(label(tr(lk)))
                row.addStretch()
                fb = QPushButton(os.path.basename(val) if val else tr("choose_file"))
                fb.setMaximumWidth(180)

                def pickf(_=False, b=fb, k=key):
                    f, _x = QFileDialog.getOpenFileName(self, tr(lk), "", tr("media_files") + " (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.mp4 *.mov *.webm *.mkv *.avi)")
                    if f:
                        self.layer.params[k] = f
                        if k == "bg_file":
                            self.layer.params["background"] = "image"
                        b.setText(os.path.basename(f))
                        self.changed.emit()
                fb.clicked.connect(pickf)
                row.addWidget(fb)
                lay.addLayout(row)
            elif kind.startswith("choice:"):
                opts = kind.split(":", 1)[1].split(",")
                row = QHBoxLayout()
                row.addWidget(label(tr(lk)))
                row.addStretch()
                cbx = QComboBox()
                for o in opts:
                    cbx.addItem(tr(o), o)
                if val in opts:
                    cbx.setCurrentIndex(opts.index(val))
                cbx.currentIndexChanged.connect(lambda i, c=cbx, k=key: self.layer.params.__setitem__(k, c.itemData(i)))
                row.addWidget(cbx)
                lay.addLayout(row)

    def _setter(self, key):
        def f(v):
            self.layer.params[key] = v
            self.changed.emit()
        return f

    def _slider_row(self, text, lo, hi, val, cb):
        row = QHBoxLayout()
        l = label(text)
        l.setFixedWidth(110)
        row.addWidget(l)
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 1000)
        s.setValue(int((val - lo) / (hi - lo) * 1000) if hi > lo else 0)
        s.valueChanged.connect(lambda x: cb(lo + (hi - lo) * x / 1000))
        row.addWidget(s)
        return row


# ---------------------------------------------------------------------------
class LivePage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        root = QHBoxLayout(self)
        root.setContentsMargins(22, 22, 22, 22)
        root.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(12)
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(14, 8, 8, 8)
        self.banner_text = label("")
        self.banner_text.setStyleSheet("font-weight:700; color:white;")
        bl.addWidget(self.banner_text)
        bl.addStretch()
        b_add = QPushButton(tr("add"))
        b_add.clicked.connect(win.keep_trying)
        b_cancel = QPushButton(tr("cancel"))
        b_cancel.clicked.connect(win.stop_trying)
        bl.addWidget(b_add)
        bl.addWidget(b_cancel)
        self.banner.hide()
        left.addWidget(self.banner)

        self.preview = Preview()
        left.addWidget(self.preview, 1)

        chips = QHBoxLayout()
        chips.setSpacing(8)
        self.chip_src = label("", "chip")
        self.chip_fps = label("", "chip")
        self.chip_ms = label("", "chip")
        self.chip_vcam = label("", "chip")
        for c in (self.chip_src, self.chip_fps, self.chip_ms):
            chips.addWidget(c)
        chips.addStretch()
        self.chip_voice = QPushButton()
        self.chip_voice.setObjectName("tag")
        self.chip_voice.setCheckable(True)
        self.chip_voice.clicked.connect(win.toggle_voice)
        chips.addWidget(self.chip_voice)
        chips.addWidget(self.chip_vcam)
        self.hide_btn = QPushButton()
        self.hide_btn.setIcon(icon("eye_off", "#ffffff", 16))
        self.hide_btn.setToolTip("Ctrl+Shift+H")
        self.hide_btn.clicked.connect(win.toggle_hidden)
        chips.addWidget(self.hide_btn)
        left.addLayout(chips)
        self.status_line = label("", "muted")
        left.addWidget(self.status_line)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        left.addWidget(self.progress)
        root.addLayout(left, 1)

        # right panel
        panel = QFrame()
        panel.setObjectName("card")
        panel.setFixedWidth(360)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(16, 16, 16, 16)
        pl.setSpacing(10)
        h = QHBoxLayout()
        h.addWidget(label(tr("layers"), "h2"))
        h.addWidget(help_dot(tr("layers_help")))
        h.addStretch()
        h.addWidget(tool("plus", tr("open_library"), lambda: win.go(1)))
        pl.addLayout(h)
        self.layer_box = QVBoxLayout()
        self.layer_box.setSpacing(6)
        pl.addLayout(self.layer_box)
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background:#24242f;")
        pl.addWidget(sep)
        self.editor_host = QVBoxLayout()
        pl.addLayout(self.editor_host)
        pl.addStretch()
        root.addWidget(panel)
        self.selected_uid = None
        self.refresh_layers()
        self.update_hide_btn()
        self.update_voice_chip()

    def update_hide_btn(self):
        hidden = self.win.engine.hidden
        self.hide_btn.setText(" " + (tr("show_me") if hidden else tr("hide_me")))
        self.hide_btn.setStyleSheet("background:#dc2626; border:none; color:white;" if hidden else "")

    def update_voice_chip(self):
        on = self.win.voice.running()
        v = self.win.settings.get("voice", "natural")
        self.chip_voice.setChecked(on)
        self.chip_voice.setText(("● " if on else "○ ") + tr("nav_voice") + (f" · {tr('voice_' + v)}" if on else ""))

    def refresh_layers(self):
        while self.layer_box.count():
            it = self.layer_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        layers = self.win.layers
        if not layers:
            empty = QVBoxLayout()
            w = QWidget()
            w.setLayout(empty)
            empty.addWidget(label(tr("no_layers"), "muted"), 0, Qt.AlignHCenter)
            b = QPushButton(tr("open_library"))
            b.setObjectName("primary")
            b.clicked.connect(lambda: self.win.go(1))
            empty.addWidget(b, 0, Qt.AlignHCenter)
            self.layer_box.addWidget(w)
        for i, L in enumerate(reversed(layers)):
            idx = len(layers) - 1 - i
            row = QFrame()
            row.setObjectName("layerRowSel" if L.uid == self.selected_uid else "layerRow")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(6, 4, 4, 4)
            rl.setSpacing(2)
            rl.addWidget(tool("eye" if L.enabled else "eye_off", tr("toggle"), lambda _=0, L=L: self._toggle(L), 16))
            name = QPushButton(L.fdef.name)
            name.setStyleSheet("background:transparent;border:none;text-align:left;padding:4px;")
            name.clicked.connect(lambda _=0, L=L: self.select(L.uid))
            rl.addWidget(name, 1)
            rl.addWidget(tool("up", tr("move_up"), lambda _=0, j=idx: self.win.move_layer(j, +1), 16))
            rl.addWidget(tool("down", tr("move_down"), lambda _=0, j=idx: self.win.move_layer(j, -1), 16))
            rl.addWidget(tool("x", tr("remove"), lambda _=0, L=L: self.win.remove_layer(L), 16))
            self.layer_box.addWidget(row)
        if self.selected_uid not in [L.uid for L in layers] and self.win.trying is None:
            self.selected_uid = layers[-1].uid if layers else None
        self._show_editor()

    def select(self, uid):
        self.selected_uid = uid
        self.refresh_layers()

    def _toggle(self, L):
        L.enabled = not L.enabled
        self.win.persist_layers()
        self.refresh_layers()

    def _show_editor(self):
        while self.editor_host.count():
            it = self.editor_host.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        L = next((x for x in self.win.layers if x.uid == self.selected_uid), None)
        if L is None and self.win.trying is not None:
            L = self.win.trying
        if L is None:
            return
        ed = ParamEditor(L, self.win.save_layer_as_filter)
        ed.changed.connect(self.win.persist_layers_later)
        self.editor_host.addWidget(ed)

    def set_trying(self, L):
        if L is None:
            self.banner.hide()
        else:
            self.banner_text.setText(f"{tr('trying')}: {L.fdef.name}")
            self.banner.show()
        self._show_editor()

    def on_stats(self, s):
        src = "demo" if s.get("demo") else s.get("source", "none")
        dot = {"demo": "#c084fc", "face": "#4ade80", "body": "#38bdf8", "flow": "#fbbf24", "hold": "#a1a1aa"}.get(src, "#ef4444")
        self.chip_src.setText(f"<span style='color:{dot}'>●</span> {tr('src_' + src)}")
        self.chip_fps.setText(f"{s.get('fps', 0):.0f} fps")
        self.chip_ms.setText(f"{s.get('ms', 0):.0f} ms")
        self.chip_ms.setToolTip(f"{tr('t_track')}: {s.get('t_track', 0):.0f} ms\n{tr('t_render')}: {s.get('t_render', 0):.0f} ms")
        self.chip_vcam.setObjectName("chipOn" if s.get("vcam") else "chip")
        txt = tr("vcam")
        if s.get("vcam") and s.get("vcam_connected"):
            txt += " · " + tr("in_use")
        self.chip_vcam.setText(("● " if s.get("vcam") else "○ ") + txt)
        self.chip_vcam.style().unpolish(self.chip_vcam)
        self.chip_vcam.style().polish(self.chip_vcam)


# ---------------------------------------------------------------------------
class FilterCard(QFrame):
    def __init__(self, win, fdef, thumb):
        super().__init__()
        self.setObjectName("card")
        self.setFixedWidth(250)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 10)
        v.setSpacing(6)
        img = QLabel()
        img.setPixmap(thumb)
        img.setStyleSheet("border-radius:10px;")
        v.addWidget(img)
        row = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(label(fdef.name, "h2"))
        sub = tr("builtin") if fdef.builtin else (fdef.author or tr("tag_mine"))
        if not license.filter_allowed(fdef, win.pro):
            sub = "PRO · " + sub
        col.addWidget(label(sub, "muted"))
        row.addLayout(col, 1)
        row.addWidget(tool("play", tr("try"), lambda: win.try_filter(fdef), 16))
        add = QToolButton()
        add.setIcon(icon("plus", "#ffffff", 16))
        add.setToolTip(tr("add"))
        add.setStyleSheet(f"background:{win.settings['accent']}; border-radius:9px; padding:6px;")
        add.clicked.connect(lambda: win.add_layer(fdef))
        row.addWidget(add)
        more = QToolButton()
        more.setIcon(icon("more", size=16))
        more.setPopupMode(QToolButton.InstantPopup)
        m = QMenu(more)
        m.addAction(icon("package", size=16), tr("export"), lambda: win.export_filter(fdef))
        if not fdef.builtin:
            m.addAction(icon("trash", size=16), tr("delete"), lambda: win.delete_filter(fdef))
        more.setMenu(m)
        row.addWidget(more)
        v.addLayout(row)


class LibraryPage(QWidget):
    TAGS = ["all", "avatar", "stickers", "3d", "censor", "cyberpunk", "fun", "privacy", "background", "mine"]

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.thumb_cache = {}
        self.renderer = Renderer()
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 22)
        root.setSpacing(14)
        top = QHBoxLayout()
        top.addWidget(label(tr("nav_library"), "h1"))
        top.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("search"))
        self.search.addAction(icon("search", "#8d8d9c", 16), QLineEdit.LeadingPosition)
        self.search.setFixedWidth(260)
        self.search.textChanged.connect(self.rebuild)
        top.addWidget(self.search)
        addb = QPushButton(tr("add_filter"))
        addb.setObjectName("primary")
        addb.setIcon(icon("plus", "#ffffff", 16))
        menu = QMenu(addb)
        menu.addAction(icon("image", size=16), tr("from_image"), win.add_from_image)
        menu.addAction(icon("star", size=16), tr("add_avatar"), win.add_avatar)
        menu.addAction(icon("package", size=16), tr("add_model3d"), win.add_model3d)
        menu.addAction(icon("package", size=16), tr("import_pkg"), win.import_package)
        addb.setMenu(menu)
        top.addWidget(addb)
        root.addLayout(top)

        tags = QHBoxLayout()
        tags.setSpacing(6)
        self.tag = "all"
        self.tag_btns = {}
        for t in self.TAGS:
            b = QPushButton(tr("all") if t == "all" else tr("tag_" + t))
            b.setObjectName("tag")
            b.setCheckable(True)
            b.setChecked(t == "all")
            b.clicked.connect(lambda _=0, t=t: self.set_tag(t))
            self.tag_btns[t] = b
            tags.addWidget(b)
        tags.addStretch()
        root.addLayout(tags)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_host.setObjectName("scrollhost")
        self.scroll.viewport().setObjectName("vp")
        self.grid = QGridLayout(self.grid_host)
        self.grid.setSpacing(14)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll.setWidget(self.grid_host)
        root.addWidget(self.scroll, 1)
        self._cols = 0
        self.rebuild()

    def set_tag(self, t):
        self.tag = t
        for k, b in self.tag_btns.items():
            b.setChecked(k == t)
        self.rebuild()

    def thumb(self, fdef):
        key = (fdef.id, str(sorted(fdef.params.items())) if fdef.params else "")
        if key not in self.thumb_cache:
            img = make_thumbnail(self.renderer, fdef, (234, 170))
            self.thumb_cache[key] = cv_to_pixmap(img)
        return self.thumb_cache[key]

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self.rebuild)

    def resizeEvent(self, e):
        cols = max(1, (self.scroll.viewport().width() - 10) // 264)
        if cols != self._cols:
            self.rebuild()
        super().resizeEvent(e)

    def rebuild(self):
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        q = self.search.text().strip().lower()
        items = []
        for f in self.win.library.filters:
            if self.tag != "all" and self.tag not in f.tags:
                continue
            if q and q not in f.name.lower() and not any(q in t for t in f.tags):
                continue
            items.append(f)
        self._cols = cols = max(1, (self.scroll.viewport().width() - 10) // 264)
        for i, f in enumerate(items):
            self.grid.addWidget(FilterCard(self.win, f, self.thumb(f)), i // cols, i % cols)


# ---------------------------------------------------------------------------
class SettingsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        s = win.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 22, 26, 22)
        outer.addWidget(label(tr("nav_settings"), "h1"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        host.setObjectName("scrollhost")
        scroll.viewport().setObjectName("vp")
        lay = QVBoxLayout(host)
        lay.setSpacing(14)
        lay.setContentsMargins(0, 8, 0, 0)

        # camera
        cam = self._section(lay, "cam", tr("camera"))
        self.cam_combo = QComboBox()
        for i, n in list_cameras():
            if "virtual" in n.lower():
                continue  # never loop our own output back in
            self.cam_combo.addItem(n, i)
        idx = self.cam_combo.findData(s["camera_index"])
        self.cam_combo.setCurrentIndex(max(0, idx))
        self.cam_combo.currentIndexChanged.connect(lambda i: self._set("camera_index", self.cam_combo.itemData(i), reopen=True))
        self._row(cam, tr("camera"), self.cam_combo, tr("camera_help"))
        res = QComboBox()
        for r in ("640x480", "1280x720", "1920x1080"):
            res.addItem(r + ("" if win.pro or r != "1920x1080" else "  · PRO"), r)
        res.setCurrentIndex(max(0, res.findData(s["resolution"])))
        res.currentIndexChanged.connect(lambda i: self._pro_combo(res, "resolution", "1920x1080", reopen=True))
        self._row(cam, tr("resolution"), res)
        fps = QComboBox()
        for f in (30, 60):
            fps.addItem(str(f) + ("" if win.pro or f == 30 else "  · PRO"), f)
        fps.setCurrentIndex(max(0, fps.findData(s["fps"])))
        fps.currentIndexChanged.connect(lambda i: self._pro_combo(fps, "fps", 60, reopen=True))
        self._row(cam, tr("fps"), fps)

        # performance
        pf = self._section(lay, "settings", tr("performance"))
        pm2 = QComboBox()
        for k in ("speed", "balanced", "quality"):
            pm2.addItem(tr("perf_" + k), k)
        pm2.setCurrentIndex(max(0, pm2.findData(s.get("perf_mode", "balanced"))))
        pm2.currentIndexChanged.connect(lambda i: self._perf(pm2.itemData(i)))
        self._row(pf, tr("perf_mode"), pm2, tr("perf_help"))
        rsc = QComboBox()
        for v in (1.0, 0.75, 0.5):
            rsc.addItem(f"{int(v * 100)} %", v)
        rsc.setCurrentIndex(max(0, rsc.findData(float(s.get("render_scale", 1.0)))))
        rsc.currentIndexChanged.connect(lambda i: self._set("render_scale", rsc.itemData(i)))
        self._row(pf, tr("render_scale"), rsc, tr("render_scale_help"))
        self._row(pf, tr("upscale_sharp"), self._slider(0.0, 1.0, s.get("upscale_sharp", 0.5), "upscale_sharp", live=True))

        # image
        im = self._section(lay, "image", tr("picture"))
        self._row(im, tr("brightness"), self._slider(-1.0, 1.0, s["brightness"], "brightness", live=True))
        self._row(im, tr("contrast"), self._slider(0.5, 1.5, s["contrast"], "contrast", live=True))
        self._row(im, tr("saturation"), self._slider(0.0, 2.0, s["saturation"], "saturation", live=True))
        self._row(im, tr("sharpen"), self._slider(0.0, 1.0, s["sharpen"], "sharpen", live=True))
        self._row(im, tr("low_light"), self._check("low_light"), tr("low_light_help"))
        self._row(im, tr("zoom"), self._slider(1.0, 2.5, s["zoom"], "zoom", live=True))
        af = self._check("auto_frame")
        if not win.pro:
            af.toggled.disconnect()
            af.toggled.connect(lambda v: (af.setChecked(False), win.show_pro()) if v else None)
        self._row(im, tr("auto_frame") + ("" if win.pro else "  · PRO"), af, tr("auto_frame_help"))
        reset = QPushButton(tr("reset_picture"))
        reset.clicked.connect(self._reset_picture)
        rr = QHBoxLayout()
        rr.addStretch()
        rr.addWidget(reset)
        im.addLayout(rr)

        # privacy shield
        pv = self._section(lay, "eye_off", tr("privacy"))
        pm = QComboBox()
        for k in ("off", "standard", "max"):
            pm.addItem(tr("pm_" + k), k)
        pm.setCurrentIndex(max(0, pm.findData(s.get("privacy", "standard"))))
        pm.currentIndexChanged.connect(lambda i: self._set("privacy", pm.itemData(i)))
        self._row(pv, tr("privacy_mode"), pm, tr("privacy_help"))
        dl = QComboBox()
        for n in (0, 1, 2, 3):
            dl.addItem(f"{n} ({n * 33} ms)", n)
        dl.setCurrentIndex(max(0, dl.findData(int(s.get("safety_delay", 2)))))
        dl.currentIndexChanged.connect(lambda i: self._set("safety_delay", dl.itemData(i)))
        self._row(pv, tr("safety_delay"), dl, tr("safety_delay_help"))
        self._row(pv, tr("cover_others"), self._check("cover_others"), tr("cover_others_help"))
        sty = QComboBox()
        for k in ("pixel", "blur", "black"):
            sty.addItem(tr("st_" + k), k)
        sty.setCurrentIndex(max(0, sty.findData(s.get("shield_style", "pixel"))))
        sty.currentIndexChanged.connect(lambda i: self._set("shield_style", sty.itemData(i)))
        self._row(pv, tr("shield_style"), sty)

        # tracking
        trk = self._section(lay, "eye", tr("tracking"))
        q = QComboBox()
        for k in ("fast", "balanced", "max"):
            q.addItem(tr("q_" + k), k)
        q.setCurrentIndex(max(0, q.findData(s["quality"])))
        q.currentIndexChanged.connect(lambda i: self._set("quality", q.itemData(i), rebuild=True))
        self._row(trk, tr("quality"), q, tr("quality_help"))
        self._row(trk, tr("hold"), self._slider(0.3, 6.0, s["hold_seconds"], "hold_seconds"), tr("hold_help"))
        self._row(trk, tr("hold_forever"), self._check("hold_forever", rebuild=True), tr("hold_forever_help"))
        self._row(trk, tr("smoothing"), self._slider(0.0, 1.0, s["smoothing"], "smoothing"), tr("smoothing_help"))
        self._row(trk, tr("debug"), self._check("debug"), tr("debug_help"))
        self._row(trk, tr("track_hands"), self._check("track_hands"), tr("track_hands_help"))
        lr = self.win.engine.learner
        cb = QPushButton(tr("cal_again") if lr.profile.done else tr("cal_start"))
        cb.setObjectName("primary")
        cb.clicked.connect(win.calibrate)
        self._row(trk, tr("cal_title"), cb, tr("cal_help"))
        self._row(trk, tr("learning"), self._check("learning", rebuild=True), tr("learning_help"))
        ls = QHBoxLayout()
        ls.addWidget(label(tr("learned").format(f=lr.n_face, b=lr.n_body), "muted"))
        ls.addStretch()
        rb = QPushButton(tr("learn_reset"))
        rb.clicked.connect(lambda: (lr.reset(), self.win.show_toast(tr("learn_reset_done"))))
        ls.addWidget(rb)
        trk.addLayout(ls)

        # output
        out = self._section(lay, "live", tr("output"))
        self._row(out, tr("vcam"), self._check("vcam"), tr("vcam_help"))
        be = QComboBox()
        be.addItem("Veil Camera", "veil")
        be.addItem("OBS Virtual Camera", "obs")
        be.setCurrentIndex(max(0, be.findData(s.get("vcam_backend", "veil"))))
        be.currentIndexChanged.connect(lambda i: (self._set("vcam_backend", be.itemData(i)), win.engine.request_vcam_reset()))
        self._row(out, tr("vcam_device"), be, tr("vcam_device_help"))
        inst = QPushButton(tr("vcam_install"))
        inst.clicked.connect(win.install_veil_camera)
        logs = QPushButton(tr("open_logs"))
        logs.clicked.connect(win.open_logs)
        diag = QPushButton(tr("vcam_check"))
        diag.clicked.connect(win.vcam_diagnose)
        rr2 = QHBoxLayout()
        rr2.addStretch()
        rr2.addWidget(logs)
        rr2.addWidget(diag)
        rr2.addWidget(inst)
        out.addLayout(rr2)
        self._row(out, tr("mirror_preview"), self._check("mirror_preview"))
        self._row(out, tr("close_to_tray"), self._check("close_to_tray"), tr("close_to_tray_help"))
        self._row(out, tr("mirror_output"), self._check("mirror_output"), tr("mirror_output_help"))

        # look
        look = self._section(lay, "image", tr("look"))
        lang = QComboBox()
        lang.addItem("English", "en")
        lang.addItem("Čeština", "cs")
        lang.setCurrentIndex(max(0, lang.findData(s["language"])))
        lang.currentIndexChanged.connect(lambda i: win.set_language(lang.itemData(i)))
        self._row(look, tr("language"), lang)
        acc = QHBoxLayout()
        for c in ("#8b5cf6", "#ef4444", "#22c55e", "#06b6d4", "#f59e0b", "#ec4899"):
            b = QPushButton()
            b.setFixedSize(26, 26)
            ring = "2px solid white" if c == s["accent"] else "1px solid #333"
            b.setStyleSheet(f"background:{c}; border-radius:13px; border:{ring}; padding:0;")
            b.clicked.connect(lambda _=0, c=c: win.set_accent(c))
            acc.addWidget(b)
        accw = QWidget()
        accw.setLayout(acc)
        self._row(look, tr("accent"), accw)
        up = self._section(lay, "upload", tr("updates"))
        self._row(up, tr("auto_update"), self._check("auto_update"))
        ur = QHBoxLayout()
        ur.addWidget(label(f"{core.APP_NAME} {core.VERSION}", "muted"))
        ur.addStretch()
        ub = QPushButton(tr("check_updates"))
        ub.clicked.connect(lambda: __import__("app.ui_update", fromlist=["check"]).check(self.win, quiet=False))
        ur.addWidget(ub)
        up.addLayout(ur)
        lay.addWidget(label("Mika avatar © pixiv Inc. (VRM sample, VRM Public License 1.0)", "muted"))
        lay.addStretch()
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)

    def _section(self, lay, ic, title):
        card = QFrame()
        card.setObjectName("card")
        v = QVBoxLayout(card)
        v.setContentsMargins(18, 14, 18, 14)
        v.setSpacing(10)
        h = QHBoxLayout()
        il = QLabel()
        il.setPixmap(icon(ic, size=18).pixmap(18, 18))
        h.addWidget(il)
        h.addWidget(label(title, "h2"))
        h.addStretch()
        v.addLayout(h)
        lay.addWidget(card)
        return v

    def _row(self, v, text, widget, help_text=None):
        r = QHBoxLayout()
        l = label(text)
        r.addWidget(l)
        if help_text:
            r.addWidget(help_dot(help_text))
        r.addStretch()
        if isinstance(widget, QSlider):
            widget.setFixedWidth(240)
        elif isinstance(widget, QComboBox):
            widget.setMinimumWidth(240)
        r.addWidget(widget)
        v.addLayout(r)

    def _check(self, key, rebuild=False):
        cb = QCheckBox()
        cb.setChecked(bool(self.win.settings.get(key)))
        cb.toggled.connect(lambda v: self._set(key, v, rebuild=rebuild))
        return cb

    def _slider(self, lo, hi, val, key, live=False):
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 1000)
        s.setValue(int((float(val) - lo) / (hi - lo) * 1000))
        if live:
            s.valueChanged.connect(lambda x: self.win.settings.__setitem__(key, round(lo + (hi - lo) * x / 1000, 3)))
            s.sliderReleased.connect(self.win.settings.save)
        else:
            s.sliderReleased.connect(lambda: self._set(key, round(lo + (hi - lo) * s.value() / 1000, 3), rebuild=True))
        return s

    PERF = {"speed": (480, 3, 0.67), "balanced": (640, 2, 1.0), "quality": (960, 1, 1.0)}

    def _perf(self, mode):
        tw, pe, rs = self.PERF[mode]
        self.win.settings.update({"perf_mode": mode, "track_width": tw, "pose_every": pe, "render_scale": rs})
        self.win.settings.save()
        self.win.build_ui()
        self.win.go(3)

    def _pro_combo(self, cb, key, pro_value, reopen=False):
        val = cb.currentData()
        if val == pro_value and not self.win.pro:
            cb.blockSignals(True)
            cb.setCurrentIndex(max(0, cb.findData(self.win.settings.get(key))))
            cb.blockSignals(False)
            self.win.show_pro()
            return
        self._set(key, val, reopen=reopen)

    def _reset_picture(self):
        for k in ("brightness", "contrast", "saturation", "sharpen", "low_light", "zoom", "auto_frame"):
            self.win.settings[k] = core.DEFAULTS[k]
        self.win.settings.save()
        self.win.build_ui()
        self.win.go(3)

    def _set(self, key, value, reopen=False, rebuild=False):
        self.win.settings[key] = value
        self.win.settings.save()
        if reopen:
            self.win.engine.request_reopen()
        if rebuild:
            self.win.engine.request_rebuild()
        if key == "vcam":
            self.win.sync_vcam_toggle()


# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = core.Settings()
        set_lang(self.settings.get("language", "en"))
        self.library = Library(core.BUILTIN_FILTERS, core.USER_FILTERS)
        self.layers: list[Layer] = []
        self.trying: Layer | None = None
        self._restore_layers()
        self.setWindowTitle(core.APP_NAME)
        self.setWindowIcon(app_icon())
        self.resize(1320, 820)
        self.setMinimumSize(1080, 640)
        self.pro = license.is_pro(self.settings)
        self.engine = Engine(self.settings, self.current_layers)
        self.engine.pro = self.pro
        self.voice = VoiceEngine(self.settings)
        self.build_ui()
        self.engine.frame_ready.connect(lambda img: self.live.preview.set_image(img))
        self.engine.stats.connect(lambda s: self.live.on_stats(s))
        self.engine.status.connect(self.on_status)
        self.engine.progress.connect(self.on_progress)
        self._persist_timer = QTimer(self, singleShot=True, interval=600)
        self._persist_timer.timeout.connect(self.persist_layers)
        self.engine.start()
        # system-wide shortcuts
        self.hotkeys = Hotkeys()
        self.hotkeys.triggered.connect(self.on_hotkey)
        self.hotkeys.start()
        self._setup_tray()
        self._quitting = False
        if self.settings.get("voice_on"):
            QTimer.singleShot(1500, lambda: self.start_voice(quiet=True))
        if self.settings.get("license", {}).get("key"):
            from .ui_voice import Worker
            self._lic_worker = Worker(lambda: license.revalidate(self.settings))
            self._lic_worker.done.connect(lambda *_: self.on_license_changed(rebuild=False))
            self._lic_worker.start()
        if not self.settings.get("onboarded"):
            QTimer.singleShot(400, self.first_run)
        elif self.settings.get("auto_update", True):
            from . import ui_update
            QTimer.singleShot(4000, lambda: ui_update.check(self, quiet=True))

    # ------------------------------------------------------------ layout
    def build_ui(self):
        QApplication.instance().setStyleSheet(qss(self.settings["accent"]))
        root = QWidget()
        root.setObjectName("root")
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(220)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(14, 20, 14, 16)
        sv.setSpacing(4)
        logo = QHBoxLayout()
        dot = QLabel()
        dot.setPixmap(app_icon().pixmap(28, 28))
        logo.addWidget(dot)
        logo.addWidget(label("veil", "logo"))
        logo.addStretch()
        sv.addLayout(logo)
        sv.addSpacing(18)
        self.nav = []
        for i, (ic, key) in enumerate((("live", "nav_live"), ("library", "nav_library"), ("mic", "nav_voice"),
                                       ("settings", "nav_settings"), ("star", "nav_pro"), ("upload", "nav_community"))):
            b = QPushButton("  " + tr(key))
            b.setObjectName("navbtn")
            b.setIcon(icon(ic, size=18))
            b.setIconSize(QSize(18, 18))
            b.setCheckable(True)
            b.clicked.connect(lambda _=0, i=i: self.go(i))
            sv.addWidget(b)
            self.nav.append(b)
        sv.addStretch()
        vc = QFrame()
        vc.setObjectName("card")
        vl = QVBoxLayout(vc)
        vl.setContentsMargins(12, 10, 12, 10)
        r = QHBoxLayout()
        vt = label(tr("vcam"), "h2")
        vt.setStyleSheet("font-size:12px;")
        r.addWidget(vt)
        r.addWidget(help_dot(tr("vcam_help")))
        r.addStretch()
        self.vcam_toggle = QCheckBox()
        self.vcam_toggle.setChecked(bool(self.settings.get("vcam")))
        self.vcam_toggle.toggled.connect(self._vcam_toggled)
        r.addWidget(self.vcam_toggle)
        vl.addLayout(r)
        self.vcam_note = label("Veil Camera" if self.settings.get("vcam_backend", "veil") == "veil" else "OBS Virtual Camera", "muted")
        vl.addWidget(self.vcam_note)
        sv.addWidget(vc)
        h.addWidget(side)

        from .ui_community import CommunityPage
        from .ui_pro import ProPage
        from .ui_voice import VoicePage
        self.stack = QStackedWidget()
        self.live = LivePage(self)
        self.lib_page = LibraryPage(self)
        self.voice_page = VoicePage(self)
        self.settings_page = SettingsPage(self)
        self.pro_page = ProPage(self)
        self.community_page = CommunityPage(self)
        for p in (self.live, self.lib_page, self.voice_page, self.settings_page, self.pro_page, self.community_page):
            self.stack.addWidget(p)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        self.toast = label("", "toast")
        self.toast.setParent(root)
        self.toast.hide()
        self._toast_timer = QTimer(self, singleShot=True, interval=2200)
        self._toast_timer.timeout.connect(self.toast.hide)
        self.go(getattr(self, "_page", 0))

    def go(self, i):
        self._page = i
        self.stack.setCurrentIndex(i)
        for j, b in enumerate(self.nav):
            b.setChecked(i == j)

    def show_toast(self, text):
        self.toast.setText(text)
        self.toast.adjustSize()
        cw = self.centralWidget()
        self.toast.move(cw.width() - self.toast.width() - 24, cw.height() - self.toast.height() - 24)
        self.toast.raise_()
        self.toast.show()
        self._toast_timer.start()

    def set_language(self, lang):
        self.settings["language"] = lang
        self.settings.save()
        set_lang(lang)
        self.build_ui()
        self.go(3)

    def set_accent(self, c):
        self.settings["accent"] = c
        self.settings.save()
        self.build_ui()
        self.go(3)

    # ------------------------------------------------------------ engine glue
    def current_layers(self):
        out = list(self.layers)
        if self.trying is not None:
            out.append(self.trying)
        return out

    def on_status(self, kind, msg):
        key, _, extra = msg.partition(":")
        text = tr(key)
        if key == "camera_ok":
            QTimer.singleShot(2500, self.offer_calibration)
        if key == "vcam_on":
            text = f"{tr('vcam')}: {extra}"
            self.vcam_note.setText(extra)
        if key == "vcam_register":
            if QMessageBox.question(self, tr("vcam"), tr("vcam_register_q")) == QMessageBox.Yes:
                self.install_veil_camera()
            else:
                self.settings["vcam"] = False
                self.sync_vcam_toggle()
        if key == "vcam_fail":
            backend, _, err = extra.partition(":")
            if "already used" in err:
                # another Veil (or a stuck old one) holds the camera - we retry by ourselves
                self.live.status_line.setText(tr("vcam_busy"))
                return
            hint = tr("vcam_fail_obs") if backend == "obs" else tr("vcam_fail_veil")
            QMessageBox.warning(self, tr("vcam"), hint + "\n\n" + err)
        self.live.status_line.setText(text if kind != "ok" or key != "camera_ok" else "")
        if key in ("models_fail", "tracker_fail"):
            self.live.progress.hide()
        if kind == "loading":
            self.live.status_line.setText(text)

    def on_progress(self, text, p):
        bar = self.live.progress
        if p >= 1.0:
            bar.hide()
            self.live.status_line.setText("")
        else:
            bar.show()
            bar.setValue(int(p * 100))
            self.live.status_line.setText(text)

    def _vcam_toggled(self, v):
        self.settings["vcam"] = v
        self.settings.save()
        if v:
            self.engine.request_vcam_reset()

    def install_veil_camera(self):
        from . import vcam
        if not vcam.veil_supported():
            QMessageBox.warning(self, tr("vcam"), tr("vcam_fail_veil"))
            return
        self.show_toast(tr("vcam_installing"))
        QApplication.processEvents()
        ok = False
        try:
            ok = vcam.register()
        except Exception:
            core.log("register", traceback.format_exc())
        if ok:
            self.settings["vcam"] = True
            self.settings["vcam_backend"] = "veil"
            self.settings.save()
            self.sync_vcam_toggle()
            self.engine.request_vcam_reset()
            QMessageBox.information(self, tr("vcam"), tr("vcam_installed"))
        else:
            QMessageBox.warning(self, tr("vcam"), tr("vcam_install_failed"))

    def vcam_diagnose(self):
        from . import vcam
        yes, no = "✔", "✖"
        built = vcam.veil_supported()
        reg = vcam.is_registered()
        sending = self.engine.vcam is not None
        conn = self.engine.vcam.connected() if sending else None
        lines = [
            f"{yes if built else no}  {tr('d_built')}",
            f"{yes if reg else no}  {tr('d_registered')}",
            f"{yes if self.settings.get('vcam') else no}  {tr('d_enabled')}",
            f"{yes if sending else no}  {tr('d_sending')}",
            f"{yes if conn else '–'}  {tr('d_connected')}",
            "",
        ]
        if not built:
            lines.append(tr("d_fix_build"))
        elif not reg:
            lines.append(tr("d_fix_register"))
        elif not self.settings.get("vcam"):
            lines.append(tr("d_fix_enable"))
        else:
            lines.append(tr("d_fix_discord"))
        box = QMessageBox(self)
        box.setWindowTitle(tr("vcam_check"))
        box.setText("\n".join(lines))
        fix = None
        if built and not reg:
            fix = box.addButton(tr("vcam_install"), QMessageBox.AcceptRole)
        elif built and reg and not self.settings.get("vcam"):
            fix = box.addButton(tr("d_turn_on"), QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if fix is not None and box.clickedButton() == fix:
            if not reg:
                self.install_veil_camera()
            else:
                self.settings["vcam"] = True
                self.settings["vcam_backend"] = "veil"
                self.settings.save()
                self.sync_vcam_toggle()
                self.engine.request_vcam_reset()

    def open_logs(self):
        try:
            os.startfile(core.data_dir())  # Windows
        except Exception:
            QMessageBox.information(self, "Logs", core.LOG_FILE)

    def sync_vcam_toggle(self):
        self.vcam_toggle.blockSignals(True)
        self.vcam_toggle.setChecked(bool(self.settings.get("vcam")))
        self.vcam_toggle.blockSignals(False)

    # ------------------------------------------------------------ layers
    def _restore_layers(self):
        for d in self.settings.get("layers", []):
            f = self.library.get(d.get("id"))
            if f:
                p = f.full_params()
                p.update(d.get("params", {}))
                self.layers.append(Layer(f, p, float(d.get("opacity", 1.0)), bool(d.get("enabled", True))))

    def persist_layers(self):
        self.settings["layers"] = [{"id": L.fdef.id, "params": L.params, "opacity": L.opacity, "enabled": L.enabled}
                                   for L in self.layers]
        self.settings.save()

    def persist_layers_later(self):
        self._persist_timer.start()

    def add_layer(self, fdef):
        if not license.filter_allowed(fdef, self.pro):
            self.show_pro()
            return
        L = Layer(fdef, fdef.full_params())
        self.layers = self.layers + [L]
        self.live.selected_uid = L.uid
        self.persist_layers()
        self.live.refresh_layers()
        self.show_toast(f"{tr('added')}: {fdef.name}")

    def remove_layer(self, L):
        self.layers = [x for x in self.layers if x.uid != L.uid]
        self.persist_layers()
        self.live.refresh_layers()

    def move_layer(self, idx, d):
        j = idx + d
        if 0 <= j < len(self.layers):
            ls = list(self.layers)
            ls[idx], ls[j] = ls[j], ls[idx]
            self.layers = ls
            self.persist_layers()
            self.live.refresh_layers()

    def try_filter(self, fdef):
        self.trying = Layer(fdef, fdef.full_params())
        self.live.selected_uid = None
        self.live.set_trying(self.trying)
        self.go(0)

    def keep_trying(self):
        if self.trying and not license.filter_allowed(self.trying.fdef, self.pro):
            self.stop_trying()
            self.show_pro()
            return
        if self.trying:
            L = self.trying
            self.trying = None
            self.layers = self.layers + [L]
            self.live.selected_uid = L.uid
            self.persist_layers()
            self.live.set_trying(None)
            self.live.refresh_layers()

    def stop_trying(self):
        self.trying = None
        self.live.set_trying(None)
        self.live.refresh_layers()

    # ------------------------------------------------------------ library actions
    def _after_library_change(self, toast):
        self.lib_page.rebuild()
        self.show_toast(toast)

    def save_layer_as_filter(self, L):
        nf = self.library.duplicate(L.fdef, L.params)
        self._after_library_change(f"{tr('saved')}: {nf.name}")

    def add_from_image(self):
        if not self.pro:
            self.show_pro()
            return
        fn, _ = QFileDialog.getOpenFileName(self, tr("from_image"), "", "Images (*.png *.webp *.jpg *.jpeg)")
        if fn:
            f = self.library.add_from_image(fn)
            self._after_library_change(f"{tr('added')}: {f.name}")
            self.try_filter(f)

    def add_avatar(self):
        if not self.pro:
            self.show_pro()
            return
        fn, _ = QFileDialog.getOpenFileName(self, tr("add_avatar"), "", "VRM avatar (*.vrm)")
        if not fn:
            return
        try:
            f = self.library.add_avatar(fn)
        except Exception as e:
            core.log("avatar import", traceback.format_exc())
            QMessageBox.warning(self, tr("add_avatar"), tr("avatar_bad") + "\n\n" + str(e))
            return
        self._after_library_change(f"{tr('added')}: {f.name}")
        self.try_filter(f)

    def add_model3d(self):
        fn, _ = QFileDialog.getOpenFileName(self, tr("add_model3d"), "", "3D model (*.glb *.vrm)")
        if not fn:
            return
        try:
            f = self.library.add_model3d(fn)
        except Exception as e:
            core.log("3d import", traceback.format_exc())
            QMessageBox.warning(self, tr("add_model3d"), tr("model_bad") + "\n\n" + str(e))
            return
        self._after_library_change(f"{tr('added')}: {f.name}")
        self.try_filter(f)

    def import_package(self):
        if not self.pro:
            self.show_pro()
            return
        fn, _ = QFileDialog.getOpenFileName(self, tr("import_pkg"), "", "Veil filter (*.veil *.zip)")
        if fn:
            try:
                f = self.library.import_package(fn)
                self._after_library_change(f"{tr('imported')}: {f.name}")
            except Exception as e:
                QMessageBox.warning(self, tr("import_pkg"), str(e))

    def export_filter(self, fdef):
        fn, _ = QFileDialog.getSaveFileName(self, tr("export"), f"{fdef.name}.veil", "Veil filter (*.veil)")
        if fn:
            self.library.export_package(fdef, fn)
            self.show_toast(tr("exported"))

    def delete_filter(self, fdef):
        if QMessageBox.question(self, tr("delete"), tr("delete_q")) == QMessageBox.Yes:
            self.layers = [L for L in self.layers if L.fdef.id != fdef.id]
            self.library.delete(fdef)
            self.persist_layers()
            self.live.refresh_layers()
            self.lib_page.rebuild()

    # ------------------------------------------------------------ pro / voice / hide / tray
    def first_run(self):
        from .ui_pro import FirstRun
        FirstRun(self).exec()
        set_lang(self.settings.get("language", "en"))
        self.build_ui()
        QTimer.singleShot(1200, self.offer_calibration)

    def calibrate(self):
        from .ui_calib import CalibDialog
        self.settings["calib_asked"] = True
        self.settings.save()
        CalibDialog(self).exec()

    def offer_calibration(self):
        """Once, when the camera runs and nobody has calibrated yet."""
        if (self.settings.get("calib_asked") or not self.settings.get("onboarded") or self.engine.learner.profile.done
                or self.engine.demo or QApplication.activeModalWidget() is not None or not self.isVisible()):
            return
        self.calibrate()

    def show_pro(self):
        self.go(4)
        self.show_toast(tr("pro_needed"))

    def on_license_changed(self, rebuild=True):
        self.pro = license.is_pro(self.settings)
        self.engine.pro = self.pro
        if not self.pro:
            # drop Pro-only things quietly
            self.layers = [L for L in self.layers if license.filter_allowed(L.fdef, False)]
            if not license.voice_allowed(self.settings.get("voice", "natural"), False):
                self.settings["voice"] = "natural"
            if self.settings.get("voice_engine") == "ai":
                self.settings["voice_engine"] = "classic"
            for k, v in (("auto_frame", False), ("resolution", "1280x720"), ("fps", 30)):
                if k == "resolution" and self.settings.get(k) == "1920x1080" or k == "fps" and self.settings.get(k) == 60 or k == "auto_frame" and self.settings.get(k):
                    self.settings[k] = v
                    self.engine.request_reopen()
            self.settings.save()
            self.persist_layers()
        if rebuild:
            page = getattr(self, "_page", 0)
            self.build_ui()
            self.go(page)

    def start_voice(self, quiet=False):
        try:
            self.voice.start()
            self.settings["voice_on"] = True
        except Exception as e:
            self.settings["voice_on"] = False
            core.log("voice start", traceback.format_exc())
            if not quiet:
                if str(e) == "no_cable":
                    QMessageBox.information(self, tr("nav_voice"), tr("v_cable_missing_long"))
                else:
                    QMessageBox.warning(self, tr("nav_voice"), tr("v_start_fail") + "\n\n" + str(e))
        self.settings.save()
        if getattr(self.voice, "error", None):
            self.show_toast(tr("v_ai_fallback"))
            self.voice.error = None
        self._refresh_voice_ui()

    def toggle_voice(self):
        if self.voice.running():
            self.voice.stop()
            self.settings["voice_on"] = False
            self.settings.save()
        else:
            self.start_voice()
        self._refresh_voice_ui()

    def _refresh_voice_ui(self):
        try:
            self.voice_page.refresh()
            self.live.update_voice_chip()
        except Exception:
            pass

    def toggle_hidden(self):
        self.engine.hidden = not self.engine.hidden
        self.live.update_hide_btn()
        if self.tray:
            self.tray_hide_action.setText(tr("show_me") if self.engine.hidden else tr("hide_me"))
        self.show_toast(tr("hidden_on") if self.engine.hidden else tr("hidden_off"))

    def on_hotkey(self, name):
        if name == "hide":
            self.toggle_hidden()
        elif name == "voice":
            self.toggle_voice()
        elif name == "next" and self.layers:
            on = [i for i, L in enumerate(self.layers) if L.enabled]
            nxt = (on[0] + 1) % len(self.layers) if len(on) == 1 else 0
            for i, L in enumerate(self.layers):
                L.enabled = i == nxt
            self.persist_layers()
            self.live.refresh_layers()
            self.show_toast(self.layers[nxt].fdef.name)

    def _setup_tray(self):
        self.tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(app_icon(), self)
        self.tray.setToolTip("Veil")
        m = QMenu()
        m.addAction(tr("tray_open"), self._show_window)
        self.tray_hide_action = m.addAction(tr("hide_me"), self.toggle_hidden)
        m.addAction(tr("v_toggle"), self.toggle_voice)
        m.addSeparator()
        m.addAction(tr("quit"), self.quit_app)
        self.tray.setContextMenu(m)
        self.tray.activated.connect(lambda r: self._show_window() if r == QSystemTrayIcon.Trigger else None)
        self.tray.show()

    def _show_window(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_app(self):
        self._quitting = True
        self.close()

    def closeEvent(self, e):
        busy = self.settings.get("vcam") or self.voice.running()
        if self.tray and busy and not self._quitting and self.settings.get("close_to_tray", True):
            e.ignore()
            self.hide()
            if not self.settings.get("tray_hint_shown"):
                self.tray.showMessage("Veil", tr("tray_hint"), QSystemTrayIcon.Information, 4000)
                self.settings["tray_hint_shown"] = True
                self.settings.save()
            return
        self.persist_layers()
        self.voice.stop()
        self.hotkeys.stop()
        self.engine.stop()
        if self.tray:
            self.tray.hide()
        super().closeEvent(e)
        QApplication.instance().quit()
