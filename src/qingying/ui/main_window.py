from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import QSettings, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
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
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from qingying import __version__
from qingying.advice import (
    Choices,
    cleanup_help,
    effective_output,
    fidelity_text,
    fidelity_w,
    fill_help,
    headline,
    recommended_fidelity,
    resolve,
)
from qingying.engine import codeformer_root, infer_ready, locate_engine
from qingying.hardware import Hardware, detect
from qingying.media import (
    IMAGE_EXT,
    VIDEO_EXT,
    ffmpeg_filter_names,
    find_ffmpeg,
    find_ffprobe,
    format_clock,
    format_duration,
    format_fps,
    images_in,
    kind_of,
    unsupported_hint,
    probe,
)
from qingying.models_mgr import download_models
from qingying.paths import job_folder, model_dir
from qingying.pipeline import Pipeline
from qingying.preflight import Check, estimate_bytes, free_bytes, inspect, models_state
from qingying.ui.theme import APP_STYLE
from qingying.ui.widgets import Card, ChoiceCard, PreviewView, choice_host, field_label, note, wrapping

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
        self.resize(1520, 940)
        self.setMinimumSize(1280, 760)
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
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        outer.addLayout(self._header())
        outer.addLayout(self._modes())
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._left_column(), 8)
        body.addWidget(self._build_run(), 5)
        outer.addLayout(body, 1)

    def _left_column(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        self.form = QVBoxLayout(holder)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(10)
        self._build_source()
        self._build_face()
        self._build_scale()
        self._build_fps()
        self._build_cleanup()
        self._build_fill()
        self._build_summary()
        self._build_checks()
        self.form.addStretch(1)
        scroll.setWidget(holder)
        return scroll

    def _header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        text = QVBoxLayout()
        title = QLabel("清影修复")
        title.setObjectName("title")
        subtitle = QLabel("先看体检，再确认每一项会怎样，然后在右边看进度。")
        subtitle.setObjectName("muted")
        text.addWidget(title)
        text.addWidget(subtitle)
        row.addLayout(text)
        self.gpu_pill = QLabel("正在读取显卡")
        self.ffmpeg_pill = QLabel("FFmpeg")
        self.model_pill = QLabel("模型")
        self.disk_pill = QLabel("磁盘")
        for pill in (self.gpu_pill, self.ffmpeg_pill, self.model_pill, self.disk_pill):
            pill.setObjectName("pillWarn")
            row.addWidget(pill)
        row.addStretch(1)
        about = QPushButton("关于与许可")
        about.clicked.connect(self._about)
        recheck = QPushButton("刷新状态")
        recheck.clicked.connect(self.refresh)
        row.addWidget(recheck)
        row.addWidget(about)
        return row

    def _modes(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.video_btn = QPushButton("旧视频")
        self.photo_btn = QPushButton("旧照片")
        for button in (self.video_btn, self.photo_btn):
            button.setObjectName("mode")
            button.setCheckable(True)
            button.setMinimumWidth(96)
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
        card = Card("选择素材与成品位置", "1")
        card.hint.setText("选定后自动生成体检和做法")
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("还没有选择文件")
        self.path_edit.setMinimumHeight(40)
        pick = QPushButton("选择视频")
        photos = QPushButton("选择照片")
        folder = QPushButton("照片文件夹")
        again = QPushButton("重新体检")
        pick.clicked.connect(self._choose_video)
        photos.clicked.connect(self._choose_photos)
        folder.clicked.connect(self._choose_photo_folder)
        again.clicked.connect(self._reprobe)
        self.pick_video = pick
        self.pick_photos = photos
        self.pick_folder = folder
        card.add(self.path_edit)
        row = QHBoxLayout()
        row.addWidget(pick)
        row.addWidget(photos)
        row.addWidget(folder)
        row.addWidget(again)
        row.addStretch(1)
        wrap = QWidget()
        wrap.setLayout(row)
        card.add(wrap)
        self.probe_chips = wrapping("选择文件后，这里列出分辨率、帧率、时长、声音和预计占用。", "chips")
        self.headline = wrapping("选择文件后，会读出分辨率、帧率、有没有声音、是不是隔行。", "headline")
        self.probe_error = wrapping("", "block")
        card.add(self.probe_chips)
        card.add(self.headline)
        card.add(self.probe_error)
        self.resume_banner = note("还没有可续上的进度。开始后如果中途停止，同一套设置可以接着做。")
        card.add(self.resume_banner)
        out_label = QLabel("成品保存位置")
        out_label.setObjectName("muted")
        card.add(out_label)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("选择一个文件夹，成品不会覆盖原文件")
        self.output_edit.setMinimumHeight(40)
        browse = QPushButton("更改目录")
        browse.clicked.connect(self._choose_output)
        open_dir = QPushButton("打开文件夹")
        open_dir.clicked.connect(self._open_output)
        card.add(self.output_edit)
        out_row = QHBoxLayout()
        out_row.addWidget(browse)
        out_row.addWidget(open_dir)
        out_row.addStretch(1)
        out_host = QWidget()
        out_host.setLayout(out_row)
        card.add(out_host)
        self.product_hint = wrapping("视频成品是「原名_清影.mp4」。同名时会自动加序号。")
        card.add(self.product_hint)
        self.form.addWidget(card)

    def _build_cleanup(self) -> None:
        card = Card("清理")
        card.hint.setText("先去掉会被误认成细节的脏东西")
        self.cleanup_note = note("跳过清理时，后面的修脸和放大会把雪花、方块、梳齿纹当成细节一起加强，画面反而更脏。")
        card.add(self.cleanup_note)
        self.cleanup_group = QButtonGroup(self)
        cleanup_cards = [
            self._choice("off", "关闭", "后面的修复会把脏东西当成细节一起加强。"),
            self._choice("light", "轻微", "只去掉较明显的脏东西，细线条留得最多。"),
            self._choice("standard", "标准", "适合大多数旧素材。去掉会被误认成细节的脏东西。", "默认推荐"),
            self._choice("strong", "偏强", "脏得很重时用。细毛发、琴弦和字幕可能变软。"),
        ]
        for button in cleanup_cards:
            self.cleanup_group.addButton(button)
        cleanup_cards[2].setChecked(True)
        card.add(choice_host(cleanup_cards))
        self.cleanup_help = wrapping("")
        card.add(self.cleanup_help)
        self.deint_group = QButtonGroup(self)
        deint_cards = [
            self._choice("auto", "自动去隔行", "只有确认是隔行才处理。完整帧不会被再去一次。", "默认推荐"),
            self._choice("on", "强制去隔行", "帧数保持不变，声音才对得上。完整帧再去一次，画面会变软。"),
            self._choice("off", "不去隔行", "已经是完整帧时用这个，保持原来的一场一帧。"),
        ]
        for button in deint_cards:
            self.deint_group.addButton(button)
        deint_cards[0].setChecked(True)
        self.deint_row = choice_host(deint_cards)
        self.deint_label = field_label("去隔行")
        card.add(self.deint_label)
        card.add(self.deint_row)
        self.deint_help = wrapping("只有确认是隔行扫描才去隔行。完整帧再去一次，画面会变软。帧数保持不变，声音才对得上。")
        card.add(self.deint_help)
        self.form.addWidget(card)

    def _build_fill(self) -> None:
        card = Card("夜间补光")
        card.hint.setText("默认关闭。白天的老录像不用动这里")
        card.add(note("夜里只能看到轮廓时用。只抬暗部亮度，不重画人物。默认关闭，白天的老录像保持原流程。"))
        self.fill_group = QButtonGroup(self)
        fill_cards = [
            self._choice("off", "关闭", "白天的老录像、演出和旧照片用这个。顺序仍是清理、修脸、放大。", "默认"),
            self._choice("lift", "只补光，不修脸", "夜里只能看到轮廓时用。只抬暗部，不重画人物。纯黑处补不出五官。"),
            self._choice("lift_face", "补光后仍修脸", "五官已经能看清才用。轮廓还是糊成一团时，脸可能被改形。"),
        ]
        for button in fill_cards:
            self.fill_group.addButton(button)
        fill_cards[0].setChecked(True)
        card.add(choice_host(fill_cards))
        self.fill_help = wrapping("")
        card.add(self.fill_help)
        self.form.addWidget(card)

    def _build_fps(self) -> None:
        self.fps_card = Card("视频帧率同步策略")
        self.fps_card.hint.setText("跟随原片最不容易音画错位")
        self.fps_group = QButtonGroup(self)
        self.follow_radio = self._choice(
            "follow",
            "跟随原片帧率",
            "保持与原片一致，口型、手势和声音对齐。这是最不容易音画错位的做法。",
            "防音画错位",
        )
        self.interp_radio = self._choice(
            "interp60",
            "补帧至 60fps",
            "画面更顺，耗时会明显增加。时长不变，声音仍能对齐。快速摇镜可能出现残影。",
        )
        self.follow_radio.setChecked(True)
        self.fps_group.addButton(self.follow_radio)
        self.fps_group.addButton(self.interp_radio)
        self.fps_card.add(choice_host([self.follow_radio, self.interp_radio]))
        self.fps_help = wrapping("保持与原片一致最稳妥，可以避免音画错位，也不用为补出来的画面多花时间。")
        self.fps_card.add(self.fps_help)
        self.form.addWidget(self.fps_card)

    def _build_scale(self) -> None:
        card = Card("清晰度与画幅")
        card.hint.setText("放大在清理和修脸之后。2K、4K 和 1080P 都是画布，原片已经更大时保持原尺寸")
        self.scale_group = QButtonGroup(self)
        self.recommend_radio = self._choice(
            "recommend",
            "按画布清晰化",
            "比所选画布小才放大。用的是 2 倍模型，放到 4K 时连续做两次。放在修脸之后。",
            "默认推荐",
        )
        self.none_radio = self._choice(
            "none",
            "不放大，只修脸",
            "画面已经够大，或只想把五官修清楚时用。不再跑放大模型。",
        )
        self.recommend_radio.setChecked(True)
        self.scale_group.addButton(self.recommend_radio)
        self.scale_group.addButton(self.none_radio)
        card.add(field_label("清晰度"))
        card.add(choice_host([self.recommend_radio, self.none_radio]))
        self.output_video = QWidget()
        self.output_photo = QWidget()
        self.video_out_group = self._output_group(
            self.output_video,
            (
                (
                    "fit1080",
                    "标准 1080P 完整适配",
                    "等比放进 1920×1080，居中补黑边。原片已经更大时保持原尺寸，不压回 1080P，也不拉伸。",
                    "默认推荐",
                ),
                (
                    "fit2k",
                    "标准 2K 完整适配",
                    "等比放进 2560×1440，居中补黑边。原片已经更大时保持原尺寸，不拉伸。",
                    "",
                ),
                (
                    "fit4k",
                    "标准 4K 完整适配",
                    "等比放进 3840×2160，居中补黑边。标清会用 2 倍模型连续做两次。原片已经更大时保持原尺寸。",
                    "",
                ),
                (
                    "keep",
                    "保留原比例",
                    "不补黑边，成品保持修复后的宽高比。标清仍按推荐放大 2 倍。",
                    "",
                ),
            ),
        )
        self.photo_out_group = self._output_group(
            self.output_photo,
            (
                (
                    "keep",
                    "保留修复后的尺寸",
                    "不裁切，也不放进固定画布。照片按修完后的大小保存。",
                    "默认推荐",
                ),
                (
                    "fit2k",
                    "长边放到 2K",
                    "长边放到 2560，比例不变。已经更长的照片保持原尺寸，不压小。",
                    "",
                ),
                (
                    "fit4k",
                    "长边放到 4K",
                    "长边放到 3840，比例不变。已经更长的照片保持原尺寸，不压小。",
                    "",
                ),
            ),
        )
        card.add(self.output_video)
        card.add(self.output_photo)
        self.scale_help = wrapping(
            "放大放在清理和修脸之后。1080P、2K、4K 都是把画面放进画布，不会凭空变清晰。"
            "原片已经大于所选画布时，保持原尺寸。"
        )
        card.add(self.scale_help)
        self.form.addWidget(card)

    def _output_group(self, host: QWidget, options: tuple[tuple[str, str, str, str], ...]) -> QButtonGroup:
        group = QButtonGroup(self)
        cards = [self._choice(*item) for item in options]
        for card in cards:
            group.addButton(card)
        cards[0].setChecked(True)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(field_label("输出画面规格"))
        layout.addWidget(choice_host(cards))
        return group

    def _choice(self, value: str, title: str, detail: str, badge: str = "") -> ChoiceCard:
        return ChoiceCard(title, detail, value, badge)

    def _build_face(self) -> None:
        card = Card("人脸修复风格倾向", "2")
        card.hint.setText("数值越高越像本人原貌")
        self.fidelity_now = QLabel("当前：0.80")
        self.fidelity_now.setObjectName("headline")
        card.add(self.fidelity_now)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(50, 100)
        self.slider.setSingleStep(5)
        self.slider.setPageStep(5)
        self.slider.setValue(80)
        card.add(self.slider)
        ends = QHBoxLayout()
        left = QLabel("0.50 更锐利重绘（适合极度模糊小脸）")
        left.setObjectName("muted")
        left.setWordWrap(True)
        mid = QLabel("0.80 推荐平衡点")
        mid.setObjectName("muted")
        mid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right = QLabel("1.00 更忠于原貌（防演出/熟人变形）")
        right.setObjectName("muted")
        right.setWordWrap(True)
        right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        ends.addWidget(left, 1)
        ends.addWidget(mid, 1)
        ends.addWidget(right, 1)
        host = QWidget()
        host.setLayout(ends)
        card.add(host)
        presets = QHBoxLayout()
        self.preset_buttons = []
        for value, text in (
            (65, "0.65 极糊老带强力重绘"),
            (80, "0.80 演出/家庭录像推荐（默认）"),
            (90, "0.90 高度还原神态细节"),
            (100, "1.00 更忠于原貌"),
        ):
            button = QPushButton(text)
            button.setObjectName("preset")
            button.setCheckable(True)
            button.setProperty("value", value)
            button.clicked.connect(lambda _checked=False, chosen=value: self.slider.setValue(chosen))
            presets.addWidget(button)
            self.preset_buttons.append(button)
        preset_host = QWidget()
        preset_host.setLayout(presets)
        card.add(preset_host)
        self.face_help = wrapping("")
        card.add(self.face_help)
        self.form.addWidget(card)

    def _build_summary(self) -> None:
        card = Card("选定后将按这样做")
        self.summary_label = wrapping("选择文件后，这里会按顺序写出：清理、修脸、放大。", "headline")
        self.notes_label = wrapping("")
        card.add(self.summary_label)
        card.add(self.notes_label)
        self.form.addWidget(card)

    def _build_checks(self) -> None:
        card = Card("开始前还缺什么")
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
        frame = Card("实时进度", "3")
        frame.hint.setText("处理时看当前阶段、帧数和剩余时间")
        layout = frame.body
        self.stage_row = QHBoxLayout()
        layout.addLayout(self.stage_row)
        self._rebuild_stages()
        self.percent_label = QLabel("等待开始")
        self.percent_label.setObjectName("percent")
        layout.addWidget(self.percent_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("等待开始")
        layout.addWidget(self.progress)
        self.stats_label = wrapping("已用 --    预计剩余 --    显存 --    内存 --")
        layout.addWidget(self.stats_label)
        preview_head = QHBoxLayout()
        preview_title = QLabel("最新合成源全图预览（每 10 帧自动刷新）")
        preview_title.setObjectName("fieldLabel")
        self.preview_frame = QLabel("")
        self.preview_frame.setObjectName("muted")
        preview_head.addWidget(preview_title)
        preview_head.addStretch(1)
        preview_head.addWidget(self.preview_frame)
        layout.addLayout(preview_head)
        self.preview_image = PreviewView(
            "启动修复后，这里会显示最新修好的完整画面。\n可以确认背景、人物和五官在同一张图里，不是只剩一张脸。"
        )
        layout.addWidget(self.preview_image)
        self.preview_caption = QLabel("")
        self.preview_caption.setObjectName("muted")
        self.preview_caption.setWordWrap(True)
        layout.addWidget(self.preview_caption)
        self.compare_btn = QPushButton("按住对比原片")
        self.compare_btn.setEnabled(False)
        self.compare_btn.pressed.connect(self._show_original_preview)
        self.compare_btn.released.connect(self._show_restored_preview)
        layout.addWidget(self.compare_btn)
        self._preview_restored = ""
        self._preview_source = ""
        self._preview_frame_no = 0
        self._holding_compare = False
        self._preview_pixmap = QPixmap()
        buttons = QHBoxLayout()
        self.start_btn = QPushButton("开始修复")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumWidth(220)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stop")
        self.stop_btn.setEnabled(False)
        self.restart_box = QCheckBox("清空旧进度，从第 1 帧重新开始")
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
        self.log.setMinimumHeight(120)
        self.log.setMaximumHeight(160)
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
        self.slider.valueChanged.connect(self._on_fidelity_changed)
        self.output_edit.textChanged.connect(lambda _text: self.refresh())
        self.restart_box.toggled.connect(lambda _checked: self.refresh())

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
        self.deint_label.setVisible(video)
        self.deint_row.setVisible(video)
        self.deint_help.setVisible(video)
        self.output_video.setVisible(video)
        self.output_photo.setVisible(not video)
        if video:
            self.path_edit.setText(self.video_path)
            self.path_edit.setPlaceholderText("选择旧视频")
            self.product_hint.setText("视频成品是「原名_清影.mp4」。同名时会自动加序号。")
            self.cleanup_note.setText("跳过清理时，后面的修脸和放大会把雪花、方块、梳齿纹当成细节一起加强，画面反而更脏。")
        else:
            if len(self.photo_paths) == 1:
                shown = self.photo_paths[0]
            elif self.photo_paths:
                shown = f"{Path(self.photo_paths[0]).name} 等 {len(self.photo_paths)} 张"
            else:
                shown = ""
            self.path_edit.setText(shown)
            self.path_edit.setPlaceholderText("选择旧照片")
            self.product_hint.setText("照片成品是「原名_清影.png」。同名时会自动加序号。")
            self.cleanup_note.setText("跳过清理时，后面的修脸和放大会把颗粒和压缩方块当成纸纹上的细节，照片反而更脏。")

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
        for button in self.preset_buttons:
            button.setEnabled(fill != "lift")
            button.setChecked(button.property("value") == self.slider.value())
        weight = fidelity_w(self.slider.value())
        self.fidelity_now.setText(f"当前：{weight:.2f}")
        if fill == "lift":
            self.face_help.setText("这一档不修脸。滑杆不起作用，避免把看不清的轮廓画成另一张脸。")
        else:
            self.face_help.setText(fidelity_text(self.slider.value(), self.mode))
        self.probe_error.setText("")
        if media is None:
            self.plan = None
            self.probe_chips.setText("选择文件后，这里列出分辨率、帧率、时长、声音和预计占用。")
            self.headline.setText("选择文件后，会读出分辨率、帧率、有没有声音、是不是隔行。" if self.mode == "video" else "选择照片后，会读出尺寸。照片没有帧率和声音，仍然先清理，再修脸，最后放大。")
            self.summary_label.setText("选择文件后，这里会按顺序写出：清理、修脸、放大。")
            self.notes_label.setText("")
        else:
            self.plan = resolve(media, self.hardware, self._choices(), ffmpeg_filter_names())
            count = len(self.photo_paths) if self.mode == "photo" else 1
            self.probe_chips.setText(self._probe_line(media))
            self.headline.setText(headline(media, count))
            self.summary_label.setText("\n".join(f"{index}. {step}" for index, step in enumerate(self.plan.steps, 1)))
            self.notes_label.setText("\n".join(self.plan.notes))
            self._sync_stage_label()
        self._render_checks()
        blocked = next((item for item in self.checks if item.level == "block"), None)
        done, total = self._resume_counts()
        if done > 0 and total > 0 and done < total and not self.restart_box.isChecked():
            self.resume_banner.setText(
                f"发现上次中断：已完成 {done}/{total} 帧。不勾选下面的清空，开始后会接着做，不用从头重算。"
            )
            self.start_btn.setText("接着上次进度继续修复")
        else:
            self.resume_banner.setText("还没有可续上的进度。中途停止后，同一套设置可以接着做。")
            self.start_btn.setText("开始修复")
        self.start_btn.setEnabled(blocked is None and self.plan is not None)
        if blocked is not None:
            self.stats_label.setText(blocked.text)
            self.percent_label.setText("还不能开始")
            self.progress.setFormat("还不能开始")
        else:
            self.stats_label.setText("已用 --    预计剩余 --    显存 --    内存 --")
            self.percent_label.setText("等待开始")
            self.progress.setFormat("等待开始")

    def _probe_line(self, media) -> str:
        parts = [f"分辨率 {media.width}×{media.height}"]
        if media.kind == "video":
            parts.append(f"{format_fps(media.fps)} fps")
            if media.duration:
                parts.append(format_duration(media.duration))
            if media.frame_count:
                prefix = "约 " if media.frame_count_estimated else ""
                parts.append(f"{prefix}{media.frame_count} 帧")
            parts.append(f"音轨 {media.audio_codec}" if media.has_audio else "没有音轨")
            if media.interlaced is True:
                parts.append("隔行")
            elif media.interlaced is False:
                parts.append("完整帧")
            frames = media.frame_count or 1
            scale = self.plan.upscale if self.plan else 1
            cache = estimate_bytes(media.width, media.height, frames, scale) / (1024 ** 3)
            parts.append(f"预计临时占用约 {cache:.1f} GB")
        else:
            parts.append("静止照片，没有帧率和声音")
        return "    ·    ".join(parts)

    def _paint_status(self, models_ok: bool, ffmpeg_ok: bool, codeformer_ok: bool = True, infer_ok: bool = True) -> None:
        hardware = self.hardware
        if hardware.vram_total_mb:
            name = hardware.gpu_name or "独立显卡"
            self.gpu_pill.setText(f"{name}（{hardware.vram_total_mb / 1024:.0f} GB）")
            self._restyle(self.gpu_pill, "pillOk")
        else:
            self.gpu_pill.setText("还没有读到独显")
            self._restyle(self.gpu_pill, "pillWarn")
        self.ffmpeg_pill.setText("FFmpeg 已就绪" if ffmpeg_ok else "FFmpeg 未就绪")
        self._restyle(self.ffmpeg_pill, "pillOk" if ffmpeg_ok else "pillBad")
        if models_ok and codeformer_ok and infer_ok:
            self.model_pill.setText("模型和修脸程序已就绪")
            self._restyle(self.model_pill, "pillOk")
        elif models_ok and codeformer_ok:
            self.model_pill.setText("源码已在，缺推理环境")
            self._restyle(self.model_pill, "pillWarn")
        elif models_ok:
            self.model_pill.setText("权重已齐，缺修脸程序")
            self._restyle(self.model_pill, "pillWarn")
        else:
            self.model_pill.setText("模型待补全")
            self._restyle(self.model_pill, "pillWarn")
        free = free_bytes(self.output_edit.text().strip() or str(Path.home()))
        if free is None:
            self.disk_pill.setText("磁盘未知")
            self._restyle(self.disk_pill, "pillWarn")
        else:
            self.disk_pill.setText(f"剩余 {free / (1024 ** 3):.1f} GB")
            self._restyle(self.disk_pill, "pillOk")

    def _restyle(self, widget, name: str) -> None:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _reprobe(self) -> None:
        if self.running:
            return
        if self.mode == "video" and self.video_path:
            self._probe(self.video_path, "video")
        elif self.photo_paths:
            self._probe(self.photo_paths[0], "photo")

    def _sync_dynamic_labels(self, media) -> None:
        if media and media.kind == "video":
            fps = format_fps(media.fps)
            self.follow_radio.set_title(f"跟随原片帧率（{fps} fps）")
            self.fps_help.setText(
                f"保持 {fps} fps 最稳妥，声音和画面用同一条时间轴。"
                if self._value(self.fps_group, "follow") == "follow"
                else "在相邻帧之间估算运动，补到 60fps。时长不变，所以声音仍能对齐。快速摇镜可能出现残影。"
            )
        else:
            self.follow_radio.set_title("跟随原片帧率")
        if media:
            output_group = self.video_out_group if media.kind == "video" else self.photo_out_group
            scale, _mode = effective_output(
                media,
                self._value(self.scale_group, "recommend"),
                self._value(output_group, "keep"),
            )
            if scale >= 4:
                self.recommend_radio.set_title("按画布清晰化（4 倍）")
                self.recommend_radio.set_detail(
                    "离所选画布还差两次。2 倍模型连续做两次，分块仍是 128。4GB 显卡会比较慢。"
                )
            elif scale > 1:
                self.recommend_radio.set_title(f"按画布清晰化（{scale} 倍）")
                self.recommend_radio.set_detail(
                    f"大约放到 {media.width * scale}×{media.height * scale}。用 2 倍模型做一次，放在修脸之后。"
                )
            else:
                self.recommend_radio.set_title("按画布：不再放大")
                self.recommend_radio.set_detail("这张片子已经够大。推荐只修脸，不再跑放大模型。")
        else:
            self.recommend_radio.set_title("按画布清晰化")
            self.recommend_radio.set_detail("比所选画布小才放大。用的是 2 倍模型，放到 4K 时连续做两次。")
        if self._value(self.fill_group, "off") == "lift":
            self.none_radio.set_title("不放大")
            self.none_radio.set_detail("夜间只补光时，保持清理和补光后的尺寸。")
        else:
            self.none_radio.set_title("不放大，只修脸")
            self.none_radio.set_detail("画面已经够大，或只想把五官修清楚时用。不再跑放大模型。")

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
            infer_ok=infer_ready(),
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
        self._paint_status(
            ready,
            ffmpeg_ok=find_ffmpeg() is not None and find_ffprobe() is not None,
            codeformer_ok=codeformer_root() is not None,
            infer_ok=infer_ready(),
        )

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
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", self._browse_dir(), "视频 (*.mp4 *.mov *.avi *.mkv *.wmv *.mpg *.mpeg *.webm *.m4v *.ts);;所有文件 (*.*)")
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
        hint = unsupported_hint(path)
        if hint:
            self.probe_error.setText(hint)
            return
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
            self._prefer_natural_face(media)
        else:
            self.photo_media = media
            self._prefer_natural_face(media)
        self.refresh()

    def _prefer_natural_face(self, media) -> None:
        if media is None:
            return
        if min(media.width, media.height) > 1080:
            self.slider.setValue(recommended_fidelity(media))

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
        self._clear_preview()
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
            preview = str(event.get("preview") or "")
            if preview:
                self._remember_preview(preview, str(event.get("source") or ""), int(event.get("done") or 0))
        elif kind == "log":
            self._append(str(event.get("message") or ""))
        elif kind == "done":
            self.running = False
            self.stop_btn.setEnabled(False)
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.progress.setFormat("已完成")
            self._append(f"已完成。成品在 {event.get('output')}")
            output = str(event.get("output") or "")
            if Path(output).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                self._remember_preview(output, self._preview_source, self._preview_frame_no or 1)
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

    def _on_fidelity_changed(self, value: int) -> None:
        snapped = 50 + round((int(value) - 50) / 5) * 5
        snapped = min(100, max(50, snapped))
        if snapped != value:
            self.slider.setValue(snapped)
            return
        self.refresh()

    def _clear_preview(self) -> None:
        self._preview_restored = ""
        self._preview_source = ""
        self._preview_frame_no = 0
        self._holding_compare = False
        self._preview_pixmap = QPixmap()
        self.preview_image.clear_frame()
        self.preview_caption.setText("")
        self.preview_frame.setText("")
        self.compare_btn.setEnabled(False)

    def _remember_preview(self, restored: str, source: str, frame: int) -> None:
        self._preview_restored = restored
        if source:
            self._preview_source = source
        self._preview_frame_no = frame
        self.preview_frame.setText(f"第 {frame} 帧" if frame else "")
        self.compare_btn.setEnabled(bool(self._preview_source) and Path(self._preview_source).is_file())
        if not self._holding_compare:
            self._show_restored_preview()

    def _show_restored_preview(self) -> None:
        self._holding_compare = False
        if self._preview_restored:
            self._set_preview_pixmap(self._preview_restored, "【修复后完整全图】背景+人物已融合")

    def _show_original_preview(self) -> None:
        self._holding_compare = True
        if self._preview_source:
            self._set_preview_pixmap(self._preview_source, "【原片未修复画面】松开恢复修复图")

    def _set_preview_pixmap(self, path: str, caption: str) -> None:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            return
        self._preview_pixmap = pixmap
        self.preview_caption.setText(caption)
        self.preview_image.show_frame(pixmap)

    def _paint_progress(self) -> None:
        done = int(self.stats.get("done") or 0)
        total = self.stats.get("total")
        if total:
            whole = int(total)
            self.progress.setRange(0, whole)
            self.progress.setValue(min(done, whole))
            self.progress.setFormat(f"{done} / {whole}")
            self.percent_label.setText(f"{int(done * 100 / whole)}%" if whole else "0%")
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
        if output and "pytest" not in str(output).lower():
            self.output_edit.setText(str(output))
        fidelity = self.settings.value("fidelity", 80)
        try:
            self.slider.setValue(int(fidelity))
        except (TypeError, ValueError):
            self.slider.setValue(80)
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
