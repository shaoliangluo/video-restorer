from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from qingying.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("清影修复")
    app.setOrganizationName("QingYing")
    app.setFont(_interface_font())
    window = MainWindow()
    window.show()
    return app.exec()


def _interface_font():
    from PySide6.QtGui import QFont, QFontDatabase

    families = set(QFontDatabase.families())
    for name in ("Microsoft YaHei UI", "Microsoft YaHei", "微软雅黑", "SimHei", "DengXian", "Segoe UI"):
        if name in families:
            return QFont(name, 10)
    return QFont()
