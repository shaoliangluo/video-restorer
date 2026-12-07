from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import QSettings, QThread, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from qingying import __version__
from qingying.advice import Choices, cleanup_help, fidelity_text, fill_help, headline, recommend_upscale, resolve
from qingying.engine import codeformer_root, locate_engine
from qingying.hardware import Hardware, detect
from qingying.media import (
    IMAGE_EXT,
    VIDEO_EXT,
    ffmpeg_filter_names,
    find_ffmpeg,
    find_ffprobe,
    format_clock,
    format_fps,
    images_in,
    kind_of,
    probe,
)
from qingying.models_mgr import download_models
from qingying.paths import job_folder, model_dir
from qingying.pipeline import Pipeline
from qingying.preflight import Check, free_bytes, inspect, models_state
from qingying.ui.theme import APP_STYLE
from qingying.ui.widgets import Card, note, wrapping

ABOUT = (
    f"清影修复 {__version__}\n\n"
    "顺序固定：先清理（去隔行、去噪、去方块），再修脸，最后才放大。\n"
    "夜间只能看到轮廓时，可以改为只补光、不修脸。补光只抬暗部，不重画人物。\n\n"
    "修脸使用 CodeFormer。它的 S-Lab License 1.0 默认只允许非商用，"
    "把模型和代码放进售卖的安装包之前，需要作者的书面许可。\n"
    "放大使用 Real-ESRGAN，代码是 BSD 许可，再分发时要保留版权声明。\n"
    "清理和合成调用独立的 FFmpeg。"
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("清影修复")
        self.resize(1120, 860)
        self.setMinimumSize(960, 700)
        self.settings = QSettings("QingYing", "清影修复")
        self.hardware = Hardware.unknown()
        self.mode = "video"
        self.video_media = None
        self.photo_media = None
        self.video_path = ""
        self.photo_paths: list[str] = []
        self.plan = None
        self.checks: list[Check] = []
        self.pipeline = None
        self.run_thread = None
        self.stop_event = threading.Event()
        self.running = False
        self.started = 0.0
        self.stats: dict = {}
        self.stage_widgets: dict[str, QLabel] = {}
        self._build()
        self.setStyleSheet(APP_STYLE)
        self._restore_settings()
        self._wire()
        self.refresh()
        self._hardware_thread = HardwareThread()
        self._hardware_thread.found.connect(self.set_hardware)
        self._hardware_thread.start()
        self.clock = QTimer(self)
        self.clock.timeout.connect(self._tick)
        self.clock.start(1000)

    def set_hardware(self, hardware: Hardware) -> None:
        self.hardware = hardware
        self.refresh()

    def show_media(self, media, count: int = 1) -> None:
        self.mode = media.kind
        self.video_btn.setChecked(media.kind == "video")
        self.photo_btn.setChecked(media.kind == "photo")
        if media.kind == "photo":
            self.photo_media = media
            self.photo_paths = [media.path] if count <= 1 else [media.path for _ in range(count)]
        else:
            self.video_media = media
            self.video_path = media.path
            self.path_edit.setText(media.path)
        self._apply_mode_visibility()
        self.refresh()

    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)
        outer.addLayout(self._header())
        outer.addLayout(self._modes())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        self.form = QVBoxLayout(holder)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(10)
        self._build_source()
        self._build_cleanup()
        self._build_fill()
        self._build_fps()
        self._build_scale()
        self._build_face()
        self._build_output()
        self._build_summary()
        self._build_checks()
        self.form.addStretch(1)
        scroll.setWidget(holder)
        outer.addWidget(scroll, 1)
        outer.addWidget(self._build_run())

    def _header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        text = QVBoxLayout()
        title = QLabel("清影修复")
        title.setObjectName("title")
        subtitle = QLabel("先清理，再修脸，最后放大。夜间轮廓可以改为只补光、不修脸。")
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        text.addWidget(title)
        text.addWidget(subtitle)
        row.addLayout(text, 1)
        about = QPushButton("关于与许可")
        about.clicked.connect(self._about)
        recheck = QPushButton("重新检查")
        recheck.clicked.connect(self.refresh)
        row.addWidget(about, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(recheck, 0, Qt.AlignmentFlag.AlignTop)
        return row

    def _modes(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.video_btn = QPushButton("旧视频")
        self.photo_btn = QPushButton("旧照片")
        for button in (self.video_btn, self.photo_btn):
            button.setObjectName("mode")
            button.setCheckable(True)
        self.video_btn.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.video_btn)
        self.mode_group.addButton(self.photo_btn)
        row.addWidget(self.video_btn)
        row.addWidget(self.photo_btn)
        row.addStretch(1)
        return row

    def _build_source(self) -> None:
        card = Card("素材")
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("还没有选择文件")
        pick = QPushButton("选择视频")
        photos = QPushButton("选择照片")
        folder = QPushButton("照片文件夹")
        pick.clicked.connect(self._choose_video)
        photos.clicked.connect(self._choose_photos)
        folder.clicked.connect(self._choose_photo_folder)
        self.pick_video = pick
        self.pick_photos = photos
        self.pick_folder = folder
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(pick)
        row.addWidget(photos)
        row.addWidget(folder)
        wrap = QWidget()
        wrap.setLayout(row)
        card.add(wrap)
        self.headline = wrapping("选择文件后，会读出分辨率、帧率、有没有声音、是不是隔行。", "headline")
        self.probe_error = wrapping("", "block")
        card.add(self.headline)
        card.add(self.probe_error)
        self.form.addWidget(card)

    def _build_cleanup(self) -> None:
        card = Card("清理")
        card.add(note("跳过清理时，后面的修脸和放大会把雪花、方块、梳齿纹当成细节一起加强，画面反而更脏。"))
        self.cleanup_group = QButtonGroup(self)
        labels = [("off", "关闭"), ("light", "轻微"), ("standard", "标准（推荐）"), ("strong", "偏强")]
        row = QHBoxLayout()
        for value, text in labels:
            button = QRadioButton(text)
            button.setProperty("value", value)
            self.cleanup_group.addButton(button)
            row.addWidget(button)
            if value == "standard":
                button.setChecked(True)
        row.addStretch(1)
        host = QWidget()
        host.setLayout(row)
        card.add(host)
        self.cleanup_help = wrapping("")
        card.add(self.cleanup_help)
        self.deint_group = QButtonGroup(self)
        deint = QHBoxLayout()
        deint_label = QLabel("去隔行")
        deint.addWidget(deint_label)
        for value, text in (("auto", "自动（推荐）"), ("on", "开"), ("off", "关")):
            button = QRadioButton(text)
            button.setProperty("value", value)
            self.deint_group.addButton(button)
            deint.addWidget(button)
            if value == "auto":
                button.setChecked(True)
        deint.addStretch(1)
        self.deint_row = QWidget()
        self.deint_row.setLayout(deint)
        card.add(self.deint_row)
        self.deint_help = wrapping("只有确认是隔行扫描才去隔行。完整帧再去一次，画面会变软。帧数保持不变，声音才对得上。")
        card.add(self.deint_help)
        self.form.addWidget(card)

    def _build_fill(self) -> None:
        card = Card("夜间补光")
        card.add(note("夜里只能看到轮廓时用。只抬暗部亮度，不重画人物。默认关闭，白天的老录像保持原流程。"))
        self.fill_group = QButtonGroup(self)
        labels = (
            ("off", "关闭"),
            ("lift", "只补光，不修脸（夜间轮廓用这个）"),
            ("lift_face", "补光后仍修脸（五官已经能看清才用）"),
        )
        for value, text in labels:
            button = QRadioButton(text)
            button.setProperty("value", value)
            self.fill_group.addButton(button)
            card.add(button)
            if value == "off":
                button.setChecked(True)
        self.fill_help = wrapping("")
        card.add(self.fill_help)
        self.form.addWidget(card)

    def _build_fps(self) -> None:
        self.fps_card = Card("帧率")
        self.fps_group = QButtonGroup(self)
        self.follow_radio = QRadioButton("跟随原片（推荐）")
        self.follow_radio.setProperty("value", "follow")
        self.interp_radio = QRadioButton("补帧至 60fps（更丝滑，耗时明显增加）")
        self.interp_radio.setProperty("value", "interp60")
        self.follow_radio.setChecked(True)
        self.fps_group.addButton(self.follow_radio)
        self.fps_group.addButton(self.interp_radio)
        self.fps_card.add(self.follow_radio)
        self.fps_card.add(self.interp_radio)
        self.fps_help = wrapping("保持与原片一致最稳妥，可以避免音画错位，也不用为补出来的画面多花时间。")
        self.fps_card.add(self.fps_help)
        self.form.addWidget(self.fps_card)

    def _build_scale(self) -> None:
        card = Card("清晰度与画幅")
        self.scale_group = QButtonGroup(self)
        self.recommend_radio = QRadioButton("按推荐倍数")
        self.none_radio = QRadioButton("不放大，只修脸")
        self.recommend_radio.setProperty("value", "recommend")
        self.none_radio.setProperty("value", "none")
        self.recommend_radio.setChecked(True)
        self.scale_group.addButton(self.recommend_radio)
        self.scale_group.addButton(self.none_radio)
        card.add(self.recommend_radio)
        card.add(self.none_radio)
        self.output_video = QWidget()
        self.output_photo = QWidget()
        self.video_out_group = self._output_group(
            self.output_video, (("keep", "保留修复后的尺寸和比例（推荐）"), ("fit1080", "输出 1080P：放进 1920×1080，补黑边，不拉伸"))
        )
        self.photo_out_group = self._output_group(
            self.output_photo, (("keep", "保留修复后的尺寸（推荐）"), ("fit2048", "长边超过 2048 时等比缩小，不拉伸"))
        )
        card.add(self.output_video)
        card.add(self.output_photo)
        self.scale_help = wrapping("放大放在清理和修脸之后。1080P 只是把画面放进常见画布，不会凭空变清晰。")
        card.add(self.scale_help)
        self.form.addWidget(card)

    def _output_group(self, host: QWidget, options: tuple[tuple[str, str], ...]) -> QButtonGroup:
        group = QButtonGroup(self)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        for value, text in options:
            button = QRadioButton(text)
            button.setProperty("value", value)
            group.addButton(button)
            layout.addWidget(button)
            if value == "keep":
                button.setChecked(True)
        return group

    def _build_face(self) -> None:
        card = Card("修脸风格")
        ends = QHBoxLayout()
        ends.addWidget(QLabel("偏锐化增强"))
        ends.addStretch(1)
        ends.addWidget(QLabel("偏自然还原（推荐靠近这边）"))
        host = QWidget()
        host.setLayout(ends)
        card.add(host)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(75)
        card.add(self.slider)
        self.face_help = wrapping("")
        card.add(self.face_help)
        self.form.addWidget(card)

    def _build_output(self) -> None:
        card = Card("成品位置")
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("选择一个文件夹，成品不会覆盖原文件")
        browse = QPushButton("选择文件夹")
        browse.clicked.connect(self._choose_output)
        row = QHBoxLayout()
        row.addWidget(self.output_edit, 1)
        row.addWidget(browse)
        host = QWidget()
        host.setLayout(row)
        card.add(host)
        card.add(wrapping("视频成品是「原名_清影.mp4」，照片是「原名_清影.png」。同名时会自动加序号。"))
        self.form.addWidget(card)

    def _build_summary(self) -> None:
        card = Card("将按这样做")
        self.summary_label = wrapping("选择文件后，这里会按顺序写出：清理、修脸、放大。", "headline")
        self.notes_label = wrapping("")
        card.add(self.summary_label)
        card.add(self.notes_label)
        self.form.addWidget(card)

    def _build_checks(self) -> None:
        card = Card("开始前")
        self.checks_host = QVBoxLayout()
        holder = QWidget()
        holder.setLayout(self.checks_host)
        card.add(holder)
        self.model_label = wrapping("")
        card.add(self.model_label)
        download = QPushButton("下载模型")
        download.clicked.connect(self._download_models)
        card.add(download)
        card.add(wrapping(
            "国内经常打不开 GitHub。下载会先试国内镜像，失败再试官网。"
            "还是失败的话，把模型文件放进上面的目录即可，用微信或网盘发给对方就行。"
            "人脸模型默认不能打进售卖安装包。"
        ))
        self.form.addWidget(card)

    def _build_run(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        self.stage_row = QHBoxLayout()
        layout.addLayout(self.stage_row)
        self._rebuild_stages()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("等待开始")
        layout.addWidget(self.progress)
        self.stats_label = wrapping("已用 --    预计剩余 --    显存 --    内存 --")
        layout.addWidget(self.stats_label)
        buttons = QHBoxLayout()
        self.start_btn = QPushButton("开始修复")
        self.start_btn.setObjectName("primary")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stop")
        self.stop_btn.setEnabled(False)
        self.restart_box = QCheckBox("重新开始（丢掉已完成的帧）")
        open_dir = QPushButton("打开成品文件夹")
        open_dir.clicked.connect(self._open_output)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self._stop)
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(self.restart_box)
        buttons.addStretch(1)
        buttons.addWidget(open_dir)
        layout.addLayout(buttons)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setFixedHeight(130)
        self.log.setPlaceholderText("运行记录会出现在这里。")
        layout.addWidget(self.log)
        return frame

    def _wire(self) -> None:
        self.video_btn.clicked.connect(lambda: self._set_mode("video"))
        self.photo_btn.clicked.connect(lambda: self._set_mode("photo"))
        for group in (
            self.cleanup_group,
            self.fill_group,
            self.deint_group,
            self.fps_group,
            self.scale_group,
            self.video_out_group,
            self.photo_out_group,
        ):
            group.buttonClicked.connect(lambda _button: self.refresh())
        self.slider.valueChanged.connect(lambda _value: self.refresh())
        self.output_edit.textChanged.connect(lambda _text: self.refresh())

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        self.video_btn.setChecked(mode == "video")
        self.photo_btn.setChecked(mode == "photo")
        self._apply_mode_visibility()
        self._rebuild_stages()
        self.refresh()

    def _apply_mode_visibility(self) -> None:
        video = self.mode == "video"
        self.pick_video.setVisible(video)
        self.pick_photos.setVisible(not video)
        self.pick_folder.setVisible(not video)
        self.fps_card.setVisible(video)
        self.deint_row.setVisible(video)
        self.deint_help.setVisible(video)
        self.output_video.setVisible(video)
        self.output_photo.setVisible(not video)

    def _rebuild_stages(self) -> None:
        while self.stage_row.count():
            item = self.stage_row.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        items = (
            [("clean", "清理拆帧"), ("audio", "抽音轨"), ("restore", "修脸放大"), ("mux", "合成")]
            if self.mode == "video"
            else [("clean", "清理"), ("restore", "修脸放大"), ("save", "保存")]
        )
        self.stage_widgets = {}
        for key, text in items:
            label = QLabel(text)
            label.setObjectName("stage")
            self.stage_widgets[key] = label
            self.stage_row.addWidget(label)
        self.stage_row.addStretch(1)

    def refresh(self) -> None:
        if self.running:
            return
        media = self._current_media()
        self._sync_dynamic_labels(media)
        self.cleanup_help.setText(cleanup_help(self.mode, self._value(self.cleanup_group, "standard")))
        fill = self._value(self.fill_group, "off")
        self.fill_help.setText(fill_help(fill, self.mode))
        self.slider.setEnabled(fill != "lift")
        if fill == "lift":
            self.face_help.setText("这一档不修脸。滑杆不起作用，避免把看不清的轮廓画成另一张脸。")
        else:
            self.face_help.setText(fidelity_text(self.slider.value(), self.mode))
        self.probe_error.setText("")
        if media is None:
            self.plan = None
            self.headline.setText("选择文件后，会读出分辨率、帧率、有没有声音、是不是隔行。" if self.mode == "video" else "选择照片后，会读出尺寸。照片没有帧率和声音，仍然先清理，再修脸，最后放大。")
            self.summary_label.setText("选择文件后，这里会按顺序写出：清理、修脸、放大。")
            self.notes_label.setText("")
        else:
            self.plan = resolve(media, self.hardware, self._choices(), ffmpeg_filter_names())
            count = len(self.photo_paths) if self.mode == "photo" else 1
            self.headline.setText(headline(media, count))
            self.summary_label.setText("\n".join(f"{index}. {step}" for index, step in enumerate(self.plan.steps, 1)))
            self.notes_label.setText("\n".join(self.plan.notes))
            self._sync_stage_label()
        self._render_checks()
        blocked = next((item for item in self.checks if item.level == "block"), None)
        self.start_btn.setEnabled(blocked is None and self.plan is not None)
        if blocked is not None:
            self.stats_label.setText(blocked.text)
            self.progress.setFormat("还不能开始")
        else:
            self.stats_label.setText("已用 --    预计剩余 --    显存 --    内存 --")
            self.progress.setFormat("等待开始")

    def _sync_dynamic_labels(self, media) -> None:
        if media and media.kind == "video":
            fps = format_fps(media.fps)
            self.follow_radio.setText(f"跟随原片 {fps} fps（推荐）")
            self.fps_help.setText(
                f"保持 {fps} fps 最稳妥，声音和画面用同一条时间轴。"
                if self._value(self.fps_group, "follow") == "follow"
                else "在相邻帧之间估算运动，补到 60fps。时长不变，所以声音仍能对齐。快速摇镜可能出现残影。"
            )
        else:
            self.follow_radio.setText("跟随原片（推荐）")
        if media:
            scale = recommend_upscale(media)
            if scale > 1:
                self.recommend_radio.setText(
                    f"按推荐：{scale} 倍，大约 {media.width * scale}×{media.height * scale}"
                )
            elif self._value(self.fill_group, "off") == "lift":
                self.recommend_radio.setText("按推荐：不再放大")
            else:
                self.recommend_radio.setText("按推荐：不再放大，只修脸")
        else:
            self.recommend_radio.setText("按推荐倍数")
        if self._value(self.fill_group, "off") == "lift":
            self.none_radio.setText("不放大")
        else:
            self.none_radio.setText("不放大，只修脸")

    def _render_checks(self) -> None:
        media = self._current_media()
        output = self.output_edit.text().strip()
        upscale = self.plan.upscale if self.plan else 1
        detector = self.plan.detector if self.plan else "retinaface_mobile0.25"
        restore_faces = self.plan.restore_faces if self.plan else True
        ready, model_message = models_state(model_dir(), upscale, detector, restore_faces)
        resume_done, resume_total = self._resume_counts()
        filters = ffmpeg_filter_names() or set()
        self.checks = inspect(
            media,
            self.plan,
            output_dir=output,
            input_ok=bool(media and Path(media.path).is_file()),
            ffmpeg_ok=find_ffmpeg() is not None,
            ffprobe_ok=find_ffprobe() is not None,
            free_bytes=free_bytes(output or str(Path.home())),
            models_message=model_message,
            models_ok=ready,
            codeformer_ok=codeformer_root() is not None,
            resume_done=resume_done,
            resume_total=resume_total,
            minterpolate_ok=find_ffmpeg() is None or "minterpolate" in filters or (self.plan is None or self.plan.fps_mode != "interp60"),
            count=len(self.photo_paths) if self.mode == "photo" else 1,
        )
        while self.checks_host.count():
            item = self.checks_host.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        for item in self.checks:
            prefix = {"ok": "可以", "warn": "注意", "block": "先处理"}[item.level]
            self.checks_host.addWidget(wrapping(f"{prefix}：{item.text}", item.level))
        folder = model_dir()
        self.model_label.setText(f"模型目录：{folder}。{model_message}")

    def _resume_counts(self) -> tuple[int, int]:
        if self.plan is None:
            return 0, 0
        identity = self._identity()
        if not identity:
            return 0, 0
        work = job_folder(identity)
        signature = work / "signature.txt"
        if not signature.exists():
            return 0, 0
        stored = signature.read_text(encoding="utf-8").strip()
        if stored != self.plan.signature and not stored.startswith(self.plan.signature + "|"):
            return 0, 0
        frames = work / "frames"
        restored = work / "restored"
        total = _count_images(frames)
        done = _count_images(restored)
        return done, total

    def _choices(self) -> Choices:
        output_group = self.video_out_group if self.mode == "video" else self.photo_out_group
        return Choices(
            cleanup=self._value(self.cleanup_group, "standard"),
            deinterlace=self._value(self.deint_group, "auto"),
            fps_mode=self._value(self.fps_group, "follow"),
            upscale_mode=self._value(self.scale_group, "recommend"),
            output_mode=self._value(output_group, "keep"),
            fidelity=self.slider.value(),
            fill=self._value(self.fill_group, "off"),
        )

    def _current_media(self):
        return self.video_media if self.mode == "video" else self.photo_media

    def _identity(self) -> str:
        if self.mode == "photo":
            return "|".join(self.photo_paths)
        return self.video_path

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", self._browse_dir(), "视频 (*.mp4 *.mov *.avi *.mkv *.wmv *.mpg *.mpeg *.webm *.m4v *.ts)")
        if path:
            self._accept_video(path)

    def _choose_photos(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择照片",
            self._browse_dir(),
            "照片 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)",
        )
        if paths:
            self._accept_photos(paths)

    def _choose_photo_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择照片文件夹", self._browse_dir())
        if folder:
            paths = [str(path) for path in images_in(folder)]
            if not paths:
                self.probe_error.setText("这个文件夹里没有支持的照片。")
                return
            self._accept_photos(paths)

    def _accept_video(self, path: str) -> None:
        if kind_of(path) != "video":
            self.probe_error.setText("这不是支持的视频文件。")
            return
        self.video_path = path
        self.path_edit.setText(path)
        self._maybe_fill_output(path)
        self._probe(path, "video")

    def _accept_photos(self, paths: list[str]) -> None:
        images = [path for path in paths if kind_of(path) == "photo"]
        if not images:
            self.probe_error.setText("没有可用的照片。")
            return
        self.photo_paths = images
        shown = Path(images[0]).name if len(images) == 1 else f"{Path(images[0]).name} 等 {len(images)} 张"
        self.path_edit.setText(shown)
        self._maybe_fill_output(images[0])
        self._probe(images[0], "photo")

    def _probe(self, path: str, kind: str) -> None:
        ffprobe = find_ffprobe()
        if not ffprobe:
            self.probe_error.setText("没有找到 ffprobe，还不能读取原片参数。")
            if kind == "video":
                self.video_media = None
            else:
                self.photo_media = None
            self.refresh()
            return
        thread = ProbeThread(path, kind, ffprobe)
        thread.finished_ok.connect(self._on_probed)
        thread.start()
        self._probe_thread = thread

    def _on_probed(self, kind: str, path: str, media, error: str) -> None:
        current = self.video_path if kind == "video" else (self.photo_paths[0] if self.photo_paths else "")
        if path != current:
            return
        if error:
            self.probe_error.setText(error)
            if kind == "video":
                self.video_media = None
            else:
                self.photo_media = None
        elif kind == "video":
            self.video_media = media
        else:
            self.photo_media = media
        self.refresh()

    def _choose_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择成品文件夹", self.output_edit.text() or self._browse_dir())
        if folder:
            self.output_edit.setText(folder)

    def _maybe_fill_output(self, path: str) -> None:
        if not self.output_edit.text().strip():
            self.output_edit.setText(str(Path(path).parent))

    def _browse_dir(self) -> str:
        text = self.output_edit.text().strip()
        if text and Path(text).exists():
            return text
        if self.video_path and Path(self.video_path).exists():
            return str(Path(self.video_path).parent)
        return str(Path.home())

    def _start(self) -> None:
        if self.running or self.plan is None:
            return
        if any(item.level == "block" for item in self.checks):
            return
        sources = list(self.photo_paths) if self.mode == "photo" else [self.video_path]
        self.stop_event = threading.Event()
        self.pipeline = Pipeline(
            kind=self.mode,
            sources=sources,
            choices=self._choices(),
            hardware=self.hardware,
            output_dir=self.output_edit.text().strip(),
            work=job_folder(self._identity()),
            stop=self.stop_event,
            on_event=lambda _event: None,
            restart=self.restart_box.isChecked(),
            engine=locate_engine(),
        )
        self.run_thread = RunThread(self.pipeline)
        self.run_thread.event.connect(self._on_event)
        self.running = True
        self.started = time.monotonic()
        self.stats = {}
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        fill = self._value(self.fill_group, "off")
        if fill == "lift":
            self._append("开始。顺序是先清理，再补光，不修脸。")
        elif fill == "lift_face":
            self._append("开始。顺序是先清理，再补光，然后修脸，最后放大。")
        else:
            self._append("开始。顺序是先清理，再修脸，最后放大。")
        self.run_thread.start()

    def _stop(self) -> None:
        if self.pipeline:
            self.pipeline.request_stop()
        self.stop_btn.setEnabled(False)
        self._append("正在停止，已经做好的帧会留着。")

    def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "stage":
            self._mark_stage(str(event.get("stage") or ""))
            self.progress.setFormat(str(event.get("label") or ""))
        elif kind == "progress":
            self.stats = event
            self._paint_progress()
        elif kind == "log":
            self._append(str(event.get("message") or ""))
        elif kind == "done":
            self.running = False
            self.stop_btn.setEnabled(False)
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.progress.setFormat("已完成")
            self._append(f"已完成。成品在 {event.get('output')}")
            self._mark_stage("done")
            self.refresh()
        elif kind == "cancelled":
            self.running = False
            self.stop_btn.setEnabled(False)
            self.progress.setFormat("已停止")
            self._append("已停止。同一套设置再次开始时，会跳过已经做好的帧。")
            self.refresh()
        elif kind == "error":
            self.running = False
            self.stop_btn.setEnabled(False)
            self.progress.setFormat("没有完成")
            self._append(str(event.get("message") or "失败了"))
            self.refresh()

    def _mark_stage(self, stage: str) -> None:
        order = list(self.stage_widgets)
        if stage == "done":
            names = {key: "stageDone" for key in order}
        elif stage in order:
            current = order.index(stage)
            names = {}
            for index, key in enumerate(order):
                if index < current:
                    names[key] = "stageDone"
                elif index == current:
                    names[key] = "stageOn"
                else:
                    names[key] = "stage"
        else:
            return
        for key, name in names.items():
            label = self.stage_widgets[key]
            label.setObjectName(name)
            label.style().unpolish(label)
            label.style().polish(label)

    def _paint_progress(self) -> None:
        done = int(self.stats.get("done") or 0)
        total = self.stats.get("total")
        if total:
            self.progress.setRange(0, int(total))
            self.progress.setValue(min(done, int(total)))
            self.progress.setFormat(f"{done} / {int(total)}")
        elif done:
            self.progress.setRange(0, 0)
        self._paint_stats()

    def _paint_stats(self) -> None:
        elapsed = time.monotonic() - self.started if self.running else self.stats.get("elapsed")
        eta = self.stats.get("eta")
        vram_used = self.stats.get("vram_used")
        vram_total = self.stats.get("vram_total") or self.hardware.vram_total_mb
        ram_used = self.stats.get("ram_used")
        ram_total = self.stats.get("ram_total") or self.hardware.ram_total_mb
        frame = self.stats.get("done")
        total = self.stats.get("total")
        frame_text = f"第 {frame}/{total} 帧" if frame and total else "帧进度等待中"
        self.stats_label.setText(
            f"{frame_text}    已用 {format_clock(elapsed)}    预计本阶段剩余 {format_clock(eta)}"
            f"    显存 {_pair(vram_used, vram_total)}    内存 {_pair(ram_used, ram_total)}"
        )

    def _tick(self) -> None:
        if self.running:
            self._paint_stats()

    def _download_models(self) -> None:
        if self.running:
            return
        folder = model_dir(create=True)
        thread = DownloadThread(folder)
        thread.event.connect(self._on_download)
        thread.start()
        self._download_thread = thread
        self._append(f"开始下载模型到 {folder}")

    def _on_download(self, event: dict) -> None:
        if event.get("type") == "log":
            self._append(str(event.get("message") or ""))
            return
        if event.get("type") == "progress":
            name = event.get("name")
            done = int(event.get("done") or 0)
            total = int(event.get("total") or 0)
            if total:
                self.progress.setRange(0, total)
                self.progress.setValue(min(done, total))
                self.progress.setFormat(f"下载 {name}")
            return
        if event.get("type") == "done":
            self._append("模型文件已就绪。")
            self.progress.setFormat("模型已下载")
            self.refresh()
            return
        self._append(str(event.get("message") or "下载失败"))
        self.refresh()

    def _append(self, message: str) -> None:
        if message:
            self.log.appendPlainText(message)

    def _open_output(self) -> None:
        folder = self.output_edit.text().strip()
        if not folder or not Path(folder).exists():
            self._append("成品文件夹还不存在。")
            return
        import os

        os.startfile(folder)  # noqa: S606 - user asked to open the folder they chose

    def _about(self) -> None:
        QMessageBox.information(self, "关于清影修复", ABOUT)

    def _restore_settings(self) -> None:
        output = self.settings.value("output", "")
        if output:
            self.output_edit.setText(str(output))
        fidelity = self.settings.value("fidelity", 75)
        try:
            self.slider.setValue(int(fidelity))
        except (TypeError, ValueError):
            self.slider.setValue(75)
        self._check_value(self.cleanup_group, str(self.settings.value("cleanup", "standard")))
        self._check_value(self.fill_group, str(self.settings.value("fill", "off")))
        self._check_value(self.deint_group, str(self.settings.value("deinterlace", "auto")))
        self._check_value(self.fps_group, str(self.settings.value("fps", "follow")))
        self._check_value(self.scale_group, str(self.settings.value("upscale", "recommend")))
        self._check_value(self.video_out_group, str(self.settings.value("video_output", "keep")))
        self._check_value(self.photo_out_group, str(self.settings.value("photo_output", "keep")))
        mode = str(self.settings.value("mode", "video"))
        self.mode = "photo" if mode == "photo" else "video"
        self.video_btn.setChecked(self.mode == "video")
        self.photo_btn.setChecked(self.mode == "photo")
        self._apply_mode_visibility()
        self._rebuild_stages()

    def _save_settings(self) -> None:
        self.settings.setValue("output", self.output_edit.text())
        self.settings.setValue("fidelity", self.slider.value())
        self.settings.setValue("cleanup", self._value(self.cleanup_group, "standard"))
        self.settings.setValue("fill", self._value(self.fill_group, "off"))
        self.settings.setValue("deinterlace", self._value(self.deint_group, "auto"))
        self.settings.setValue("fps", self._value(self.fps_group, "follow"))
        self.settings.setValue("upscale", self._value(self.scale_group, "recommend"))
        self.settings.setValue("video_output", self._value(self.video_out_group, "keep"))
        self.settings.setValue("photo_output", self._value(self.photo_out_group, "keep"))
        self.settings.setValue("mode", self.mode)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._save_settings()
        if self.pipeline and self.running:
            self.pipeline.request_stop()
        if self.run_thread and self.run_thread.isRunning():
            self.run_thread.wait(2000)
        event.accept()

    @staticmethod
    def _value(group: QButtonGroup, default: str) -> str:
        button = group.checkedButton()
        if button is None:
            return default
        return str(button.property("value") or default)

    @staticmethod
    def _check_value(group: QButtonGroup, value: str) -> None:
        for button in group.buttons():
            if button.property("value") == value:
                button.setChecked(True)
                return

    def _sync_stage_label(self) -> None:
        label = self.stage_widgets.get("restore")
        if label is None or self.plan is None:
            return
        if not self.plan.needs_model:
            label.setText("跳过修脸")
        elif not self.plan.restore_faces:
            label.setText("只放大")
        elif self.plan.upscale > 1:
            label.setText("修脸放大")
        else:
            label.setText("修脸")


class ProbeThread(QThread):
    finished_ok = Signal(str, str, object, str)

    def __init__(self, path: str, kind: str, ffprobe: str):
        super().__init__()
        self.path = path
        self.kind = kind
        self.ffprobe = ffprobe

    def run(self) -> None:
        try:
            media = probe(self.path, self.kind, self.ffprobe)
        except Exception as exc:  # noqa: BLE001
            self.finished_ok.emit(self.kind, self.path, None, str(exc))
            return
        self.finished_ok.emit(self.kind, self.path, media, "")


class RunThread(QThread):
    event = Signal(object)

    def __init__(self, pipeline: Pipeline):
        super().__init__()
        self.pipeline = pipeline

    def run(self) -> None:
        self.pipeline.on_event = self.event.emit
        self.pipeline.run()


class HardwareThread(QThread):
    found = Signal(object)

    def run(self) -> None:
        self.found.emit(detect())


class DownloadThread(QThread):
    event = Signal(object)

    def __init__(self, folder: Path):
        super().__init__()
        self.folder = folder

    def run(self) -> None:
        try:
            download_models(self.folder, self._progress, self._log)
        except Exception as exc:  # noqa: BLE001
            self.event.emit({"type": "error", "message": str(exc)})
            return
        self.event.emit({"type": "done"})

    def _progress(self, name: str, done: int, total: int) -> None:
        self.event.emit({"type": "progress", "name": name, "done": done, "total": total})

    def _log(self, message: str) -> None:
        self.event.emit({"type": "log", "message": message})


def _count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXT | VIDEO_EXT | {".png", ".jpg", ".jpeg"})


def _pair(used, total) -> str:
    if used is None and total is None:
        return "--"
    left = "--" if used is None else str(used)
    right = "--" if total is None else str(total)
    return f"{left}/{right} MB"
