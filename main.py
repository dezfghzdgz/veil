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
        from app.ui import MainWindow
        w = MainWindow()
        w.show()
    except Exception:
        core.log("startup failed", traceback.format_exc())
        QMessageBox.critical(None, "Veil", "Veil could not start.\n\nDetails are in:\n" + core.LOG_FILE)
        return 1
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
