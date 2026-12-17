import faulthandler
import os
import sys
import traceback

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from app import core


def _excepthook(exc_type, exc, tb):
    # never close the app because of one bad click - log it and carry on
    core.log("UI error", "".join(traceback.format_exception(exc_type, exc, tb)))


def main():
    try:
        faulthandler.enable(open(os.path.join(core.data_dir(), "crash.log"), "a"))
    except Exception:
        pass
    sys.excepthook = _excepthook
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("Veil")
    try:
        from PySide6.QtGui import QIcon
        icon_path = os.path.join(core.resource_dir(), "assets", "icon.png")
        if os.path.isfile(icon_path):
            app.setWindowIcon(QIcon(icon_path))
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Veil.App")  # own taskbar icon
    except Exception:
        pass
    # only one Veil at a time - a second copy would fight over "Veil Camera"
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    name = "Veil-single-" + (os.environ.get("USERNAME") or os.environ.get("USER") or "u")
    probe = QLocalSocket()
    probe.connectToServer(name)
    if probe.waitForConnected(400):
        probe.write(b"show")
        probe.flush()
        probe.waitForBytesWritten(400)
        return 0
    QLocalServer.removeServer(name)
    server = QLocalServer()
    server.listen(name)
    try:
        from app.ui import MainWindow
        w = MainWindow()
        w.show()

        def _bring_up():
            c = server.nextPendingConnection()
            if c is not None:
                c.close()
            w.showNormal()
            w.raise_()
            w.activateWindow()
        server.newConnection.connect(_bring_up)
    except Exception:
        core.log("startup failed", traceback.format_exc())
        QMessageBox.critical(None, "Veil", "Veil could not start.\n\nDetails are in:\n" + core.LOG_FILE)
        return 1
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
