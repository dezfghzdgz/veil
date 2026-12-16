"""Update check + install (UI side)."""
from __future__ import annotations

from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

from . import core, update
from .i18n import tr
from .ui_voice import Worker


def check(win, quiet=True):
    w = Worker(update.check)

    def done(res, err):
        if err is not None or not res:
            if not quiet:
                QMessageBox.information(win, tr("updates"), tr("up_to_date") if err is None else tr("update_fail"))
            return
        ver, url, notes = res
        if QMessageBox.question(win, tr("updates"), tr("update_ask").format(v=ver, cur=core.VERSION)) == QMessageBox.Yes:
            install(win, url)
    w.done.connect(done)
    w.start()
    win._update_worker = w


def install(win, url):
    dlg = QProgressDialog(tr("update_downloading"), None, 0, 100, win)
    dlg.setWindowTitle(tr("updates"))
    dlg.setMinimumDuration(0)
    dlg.show()
    prog = {"p": 0.0}
    w = Worker(lambda: update.download_and_install(url, lambda p: prog.__setitem__("p", p)))

    from PySide6.QtCore import QTimer
    t = QTimer(win, interval=200)
    t.timeout.connect(lambda: dlg.setValue(int(prog["p"] * 100)))
    t.start()

    def done(ok, err):
        t.stop()
        dlg.close()
        if err is not None:
            QMessageBox.warning(win, tr("updates"), tr("update_fail") + "\n\n" + str(err))
            return
        win.quit_app()
        QApplication.instance().quit()
    w.done.connect(done)
    w.start()
    win._update_worker2 = w
