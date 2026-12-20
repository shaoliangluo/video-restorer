from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget


class Card(QFrame):
    def __init__(self, title: str, step: str = ""):
        super().__init__()
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 14, 16, 14)
        self.body.setSpacing(8)
        row = QHBoxLayout()
        if step:
            badge = QLabel(step)
            badge.setObjectName("step")
            row.addWidget(badge)
        heading = QLabel(title)
        heading.setObjectName("section")
        row.addWidget(heading)
        row.addStretch(1)
        self.hint = QLabel("")
        self.hint.setObjectName("muted")
        row.addWidget(self.hint)
        host = QWidget()
        host.setLayout(row)
        self.body.addWidget(host)

    def add(self, widget):
        self.body.addWidget(widget)
        return widget


def note(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("note")
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def wrapping(text: str, name: str = "muted") -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def field_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("fieldLabel")
    return label


class ChoiceCard(QPushButton):
    """大卡片选项。点整张卡片就选中，标题和说明都在卡片里面。"""

    def __init__(self, title: str, detail: str, value: str, badge: str = ""):
        super().__init__()
        self.setObjectName("choice")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("value", value)
        self.setMinimumHeight(108)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        top = QHBoxLayout()
        self.title_label = QLabel(title)
        self.title_label.setObjectName("choiceTitle")
        self.title_label.setWordWrap(True)
        top.addWidget(self.title_label, 1)
        self.badge_label = QLabel(badge)
        self.badge_label.setObjectName("choiceBadge")
        self.badge_label.setVisible(bool(badge))
        top.addWidget(self.badge_label, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)
        self.detail_label = QLabel(detail)
        self.detail_label.setObjectName("choiceDetail")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)
        for child in (self.title_label, self.badge_label, self.detail_label):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_title(self, text: str) -> None:
        self.title_label.setText(text)

    def set_detail(self, text: str) -> None:
        self.detail_label.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt 会调用这个名字
        self.set_title(text)


class PreviewView(QLabel):
    """打开时就是一块固定高度的大预览。画面只画在这块区域里，不再改页面大小。"""

    def __init__(self, text: str):
        super().__init__(text)
        self.setObjectName("previewImage")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumHeight(480)
        self.setMaximumHeight(480)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._source = QPixmap()
        self._empty = text

    def sizeHint(self) -> QSize:
        return QSize(720, 480)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, 480)

    def clear_frame(self) -> None:
        self._source = QPixmap()
        self.setPixmap(QPixmap())
        self.setText(self._empty)

    def show_frame(self, pixmap: QPixmap) -> None:
        self._source = pixmap
        self.setText("")
        self._draw()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._draw()

    def _draw(self) -> None:
        if self._source.isNull():
            return
        rect = self.contentsRect()
        if rect.width() < 2 or rect.height() < 2:
            return
        scaled = self._source.scaled(
            rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        current = self.pixmap()
        if current is not None and not current.isNull() and current.size() == scaled.size():
            return
        self.setPixmap(scaled)


def choice_host(cards: list[ChoiceCard]) -> QWidget:
    host = QWidget()
    grid = QGridLayout(host)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(10)
    grid.setVerticalSpacing(10)
    for index, card in enumerate(cards):
        grid.addWidget(card, index // 2, index % 2)
        grid.setColumnStretch(index % 2, 1)
    return host
