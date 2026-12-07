APP_STYLE = """
QWidget { font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 14px; color: #1f1a14; }
QMainWindow, QWidget#root { background: #f3f0e8; }
QFrame#card { background: #fffdf8; border: 1px solid #e4ddd0; border-radius: 12px; }
QLabel#title { font-size: 22px; font-weight: 700; }
QLabel#section { font-size: 16px; font-weight: 650; }
QLabel#muted, QLabel#detail { color: #6b6256; }
QLabel#headline { font-size: 15px; font-weight: 650; }
QLabel#note { background: #fff6e8; color: #6d4a16; border-radius: 8px; padding: 8px; }
QLabel#ok { color: #0e6b4f; }
QLabel#warn { color: #8a4b08; }
QLabel#block { color: #8f2d2d; }
QLabel#stage { color: #8a8175; padding: 4px 8px; }
QLabel#stageOn { color: white; background: #0e6b4f; border-radius: 8px; padding: 4px 8px; font-weight: 650; }
QLabel#stageDone { color: #0e6b4f; padding: 4px 8px; }
QPushButton { padding: 6px 12px; background: #fff; border: 1px solid #d9d0c3; border-radius: 8px; }
QPushButton:hover { border-color: #0e6b4f; }
QPushButton#mode { background: transparent; }
QPushButton#mode:checked { background: #0e6b4f; color: white; border-color: #0e6b4f; }
QPushButton#primary { background: #0e6b4f; color: white; border: none; padding: 10px 18px; font-weight: 650; }
QPushButton#primary:disabled { background: #b7c7c0; }
QPushButton#stop { background: #8f2d2d; color: white; border: none; padding: 10px 18px; }
QLineEdit { background: white; border: 1px solid #e4ddd0; border-radius: 8px; padding: 6px 8px; }
QPlainTextEdit { background: #1f1a14; color: #f3f0e8; border-radius: 8px; }
QProgressBar { border: 1px solid #e4ddd0; border-radius: 6px; background: #f6f3ec; text-align: center; min-height: 16px; }
QProgressBar::chunk { background: #0e6b4f; border-radius: 5px; }
QScrollArea { border: none; background: transparent; }
"""
