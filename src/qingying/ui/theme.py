APP_STYLE = """
QWidget { font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 14px; color: #1f1a14; }
QMainWindow, QWidget#root { background: #f3f0e8; }
QFrame#card { background: #fffdf8; border: 1px solid #e4ddd0; border-radius: 12px; }
QLabel#title { font-size: 22px; font-weight: 700; color: #1f1a14; }
QLabel#section { font-size: 16px; font-weight: 650; color: #1f1a14; }
QLabel#muted, QLabel#detail { color: #6b6256; }
QLabel#headline { font-size: 15px; font-weight: 650; color: #1f1a14; }
QLabel#note { background: #fff6e8; color: #6d4a16; border-radius: 8px; padding: 8px; }
QLabel#ok { color: #0e6b4f; }
QLabel#warn { color: #8a4b08; }
QLabel#block { color: #8f2d2d; }
QLabel#chips { color: #1f1a14; background: #f7f3ea; border: 1px solid #e4ddd0; border-radius: 8px; padding: 8px; }
QLabel#step { color: white; background: #0e6b4f; border-radius: 9px; padding: 2px 7px; font-weight: 700; }
QLabel#pillOk { color: #0e6b4f; background: #e5f6ee; border: 1px solid #b7e0cc; border-radius: 999px; padding: 4px 10px; }
QLabel#pillWarn { color: #8a4b08; background: #fff6e8; border: 1px solid #f0d7a8; border-radius: 999px; padding: 4px 10px; }
QLabel#pillBad { color: #8f2d2d; background: #fdecec; border: 1px solid #f0c2c2; border-radius: 999px; padding: 4px 10px; }
QLabel#stage { color: #8a8175; background: transparent; padding: 4px 8px; }
QLabel#stageOn { color: white; background: #0e6b4f; border-radius: 8px; padding: 4px 8px; font-weight: 650; }
QLabel#stageDone { color: #0e6b4f; padding: 4px 8px; }
QLabel#percent { font-size: 28px; font-weight: 700; color: #0e6b4f; }
QLabel#previewImage { background: #1c1915; color: #d9d0c3; border: 1px solid #e4ddd0; border-radius: 8px; padding: 0px; }
QPushButton { padding: 6px 12px; background: #fff; color: #1f1a14; border: 1px solid #d9d0c3; border-radius: 8px; }
QPushButton:hover { border-color: #0e6b4f; }
QPushButton#mode { background: #fff; color: #1f1a14; min-width: 88px; padding: 8px 16px; }
QPushButton#mode:checked { background: #0e6b4f; color: white; border-color: #0e6b4f; }
QPushButton#primary { background: #0e6b4f; color: white; border: none; padding: 10px 18px; font-weight: 650; }
QPushButton#primary:disabled { background: #b7c7c0; color: white; }
QPushButton#stop { background: #8f2d2d; color: white; border: none; padding: 10px 18px; }
QPushButton#preset { padding: 8px 10px; color: #1f1a14; background: #fff; border: 1px solid #e4ddd0; }
QPushButton#preset:checked { background: #0e6b4f; color: white; border-color: #0e6b4f; }
QPushButton#choice { background: #fffdf8; color: #1f1a14; border: 2px solid #e4ddd0; border-radius: 10px; text-align: left; padding: 0px; }
QPushButton#choice:hover { border-color: #0e6b4f; }
QPushButton#choice:checked { background: #e7f6ef; border-color: #0e6b4f; }
QLabel#choiceTitle { font-weight: 650; color: #1f1a14; background: transparent; }
QLabel#choiceDetail { color: #6b6256; font-size: 12px; background: transparent; }
QLabel#choiceBadge { color: #0e6b4f; background: #e5f6ee; border-radius: 8px; padding: 1px 6px; font-size: 12px; }
QLabel#fieldLabel { font-weight: 650; color: #1f1a14; }
QLineEdit { background: white; color: #1f1a14; border: 1px solid #e4ddd0; border-radius: 8px; padding: 8px 12px; min-height: 36px; font-size: 15px; }
QPlainTextEdit { background: #1f1a14; color: #f3f0e8; border-radius: 8px; }
QProgressBar { border: 1px solid #e4ddd0; border-radius: 6px; background: #f6f3ec; color: #1f1a14; text-align: center; min-height: 16px; }
QProgressBar::chunk { background: #0e6b4f; border-radius: 5px; }
QScrollArea { border: none; background: transparent; }
QRadioButton, QCheckBox { color: #1f1a14; spacing: 6px; }
QSlider::groove:horizontal { height: 6px; background: #e4ddd0; border-radius: 3px; }
QSlider::handle:horizontal { width: 16px; margin: -6px 0; background: #0e6b4f; border-radius: 8px; }
"""
