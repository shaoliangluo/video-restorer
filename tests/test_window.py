import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QScrollArea

from qingying.advice import Choices, resolve
from qingying.hardware import from_specs
from qingying.media import MediaInfo
from qingying.ui.main_window import MainWindow


def _app():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    return app


def _video() -> MediaInfo:
    return MediaInfo(
        path="D:/demo/concert.avi",
        kind="video",
        width=640,
        height=480,
        fps=29.97002997,
        fps_expr="30000/1001",
        frame_count=4960,
        frame_count_estimated=False,
        duration=165.5,
        has_audio=True,
        video_codec="mpeg4",
        audio_codec="mp3",
        interlaced=True,
        vfr=False,
    )


def test_window_explains_cleanup_before_upscale(tmp_path):
    _app()
    window = MainWindow()
    source = tmp_path / "concert.avi"
    source.write_bytes(b"not a real video")
    media = MediaInfo(**{**_video().__dict__, "path": str(source)})
    window.set_hardware(from_specs("NVIDIA GeForce GTX 1650", 4096, 400, 16000, 8000))
    window.output_edit.setText(str(tmp_path))
    window.show_media(media)
    for button in window.fill_group.buttons():
        if button.property("value") == "off":
            button.setChecked(True)
    for button in window.scale_group.buttons():
        if button.property("value") == "recommend":
            button.setChecked(True)
    window.refresh()
    text = window.summary_label.text()
    assert text.index("先清理") < text.index("修复人脸") < text.index("再放大")
    assert "梳齿" in text
    assert "29.97" in text
    assert window.plan is not None
    assert window.plan.deinterlace is True
    assert window.plan.upscale == 2
    assert "128" in window.notes_label.text()
    window.close()


def test_night_fill_option_skips_face_copy(tmp_path):
    _app()
    window = MainWindow()
    source = tmp_path / "night.avi"
    source.write_bytes(b"x")
    media = MediaInfo(**{**_video().__dict__, "path": str(source)})
    window.output_edit.setText(str(tmp_path))
    window.show_media(media)
    for button in window.fill_group.buttons():
        if button.property("value") == "lift":
            button.setChecked(True)
    for button in window.scale_group.buttons():
        if button.property("value") == "none":
            button.setChecked(True)
    window.refresh()
    text = window.summary_label.text()
    assert "补光" in text
    assert "不修脸" in text
    assert "修复人脸" not in text
    assert window.plan is not None
    assert window.plan.needs_model is False
    assert window.slider.isEnabled() is False
    for button in window.fill_group.buttons():
        if button.property("value") == "off":
            button.setChecked(True)
    window.close()


def test_photo_mode_hides_framerate(tmp_path):
    _app()
    window = MainWindow()
    photo = tmp_path / "scan.jpg"
    photo.write_bytes(b"jpg")
    media = MediaInfo(
        path=str(photo),
        kind="photo",
        width=800,
        height=600,
        fps=0,
        fps_expr="1",
        frame_count=1,
        frame_count_estimated=False,
        duration=0,
        has_audio=False,
        video_codec="mjpeg",
        audio_codec="",
        interlaced=False,
        vfr=False,
    )
    window.show_media(media)
    assert window.fps_card.isVisible() is False
    assert "不去隔行" in window.summary_label.text()
    assert resolve(media, window.hardware, Choices()).output_vf is None
    window.close()


def test_window_grab_shows_the_rule(tmp_path):
    app = _app()
    window = MainWindow()
    window.resize(1180, 920)
    source = tmp_path / "concert.avi"
    source.write_bytes(b"x")
    media = MediaInfo(**{**_video().__dict__, "path": str(source)})
    window.set_hardware(from_specs("NVIDIA GeForce GTX 1650", 4096, 400, 16000, 8000))
    window.output_edit.setText(str(tmp_path))
    window.show_media(media)
    window.show()
    scroll = window.findChild(QScrollArea)
    assert scroll is not None
    scroll.ensureWidgetVisible(window.summary_label)
    app.processEvents()
    image = window.grab()
    target = tmp_path / "window.png"
    assert image.save(str(target))
    assert target.stat().st_size > 1000
    window.close()
