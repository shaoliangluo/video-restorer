from __future__ import annotations

from dataclasses import dataclass

from qingying.filters import CANVAS, PHOTO_LONG_EDGE, build_preprocess, output_filters, should_deinterlace, would_shrink
from qingying.hardware import Hardware
from qingying.media import MediaInfo, definition_label, format_duration, format_fps


@dataclass(frozen=True)
class Choices:
    cleanup: str = "standard"
    deinterlace: str = "auto"
    fps_mode: str = "follow"
    upscale_mode: str = "recommend"
    output_mode: str = "keep"
    fidelity: int = 80
    fill: str = "off"


@dataclass(frozen=True)
class Plan:
    kind: str
    cleanup: str
    fill: str
    restore_faces: bool
    needs_model: bool
    deinterlace: bool
    preprocess: tuple[str, ...]
    missing_filters: tuple[str, ...]
    fidelity_w: float
    fidelity_label: str
    upscale: int
    fps_mode: str
    image_framerate: str
    output_mode: str
    output_vf: str | None
    tile: int
    detector: str
    half: bool
    steps: tuple[str, ...]
    notes: tuple[str, ...]
    signature: str


def fidelity_w(slider: int) -> float:
    """滑杆 50–100 对应权重 0.50–1.00，每档 0.05，和网页工作台同一套。"""
    clamped = min(100, max(50, int(slider)))
    snapped = 50 + round((clamped - 50) / 5) * 5
    return round(min(100, max(50, snapped)) / 100, 2)


def fidelity_text(slider: int, kind: str) -> str:
    weight = fidelity_w(slider)
    if weight >= 1:
        return "1.00 更忠于原貌。伤疤、痣和细纹会留下来，适合已经清楚的照片。"
    if weight >= 0.90:
        return "0.90 高度还原神态细节。脸更接近原片，小痕迹也不容易被抹掉。"
    if weight >= 0.80:
        subject = "照片" if kind == "photo" else "演出和家庭录像"
        return f"0.80 演出/家庭录像推荐。适合{subject}。清理之后再用这一档。"
    if weight <= 0.65:
        return "0.65 更锐利重绘，适合极度模糊的小脸。清楚的五官、伤疤和细纹会被重画。"
    return "介于锐利重绘和原貌之间。数值越高越像本人原貌。"


def fill_help(mode: str, kind: str) -> str:
    if mode == "lift":
        if kind == "photo":
            return "只抬暗部，不修脸。照片没有相邻帧，降噪只用画面本身。纯黑的地方补不出五官，人物也不会被改形。"
        return "只抬暗部，不修脸。适合夜里只能看到轮廓的录像。纯黑的地方补不出五官，人物形状保持原样。"
    if mode == "lift_face":
        return "先补光。五官已经能看清时，再按修脸滑杆处理。轮廓仍然糊成一团时，脸可能被改形，请改回「只补光，不修脸」。"
    return "关闭。白天的老录像、演出和旧照片保持原来的顺序：清理，修脸，放大。"


def cleanup_help(kind: str, level: str) -> str:
    if kind == "photo":
        return {
            "off": "不清理。后面的修复会把颗粒和压缩方块当成细节一起加强。",
            "light": "只去掉较明显的颗粒和方块，纸纹和五官留得最多。",
            "standard": "适合大多数旧照片。去掉会被误认成细节的脏东西，五官尽量留住。",
            "strong": "污渍和颗粒很重时用。纸纹和细毛发可能变软。",
        }[level]
    return {
        "off": "不清理。后面的修复会把雪花、方块和梳齿纹当成细节一起加强，画面可能更脏。",
        "light": "只去掉较明显的雪花和方块，头发、琴弦和字幕留得最多。",
        "standard": "适合大多数老录像。去掉会被误认成细节的脏东西，细线条尽量留住。",
        "strong": "雪花很重时用。头发、琴弦和字幕可能变软。乐器演出更适合「标准」或「轻微」。",
    }[level]


def recommended_fidelity(media: MediaInfo) -> int:
    """Clear pictures above 1080P stay closer to the original face."""
    short_side = min(media.width, media.height)
    if short_side > 1080:
        return 100
    return 80


def upscale_factor(need: float) -> int:
    # 2 倍模型。只差一点才到画布时，剩下的交给等比适配，避免先放到 4 倍再缩回 1080P。
    if need <= 1:
        return 1
    if need <= 2.5:
        return 2
    return 4


def effective_output(media: MediaInfo, upscale_mode: str, output_mode: str) -> tuple[int, str]:
    """How many times to enlarge, and the canvas actually used.

    A source that is already larger than the chosen canvas stays at its own size.
    A smaller source is enlarged only enough to reach that canvas, at most 4x.
    """
    mode = output_mode
    if media.kind == "photo" and mode == "fit1080":
        mode = "keep"
    if media.kind == "video" and mode == "fit2048":
        mode = "keep"
    if upscale_mode == "force2":
        if media.kind == "video" and mode in CANVAS and would_shrink(media.width, media.height, mode):
            return 2, "keep"
        return 2, mode
    if upscale_mode == "none":
        if media.kind == "video" and mode in CANVAS and would_shrink(media.width, media.height, mode):
            return 1, "keep"
        if media.kind == "photo" and mode in PHOTO_LONG_EDGE:
            if max(media.width, media.height) >= PHOTO_LONG_EDGE[mode]:
                return 1, "keep"
        return 1, mode
    if media.kind == "video" and mode in CANVAS:
        if would_shrink(media.width, media.height, mode):
            return 1, "keep"
        target_w, target_h = CANVAS[mode]
        need = min(target_w / media.width, target_h / media.height)
        return upscale_factor(need), mode
    if media.kind == "photo" and mode in PHOTO_LONG_EDGE:
        target = PHOTO_LONG_EDGE[mode]
        long_edge = max(media.width, media.height)
        if long_edge >= target:
            return 1, "keep"
        return upscale_factor(target / long_edge), mode
    return recommend_upscale(media), mode


def recommend_upscale(media: MediaInfo) -> int:
    short = min(media.width, media.height)
    long_edge = max(media.width, media.height)
    if media.kind == "photo":
        if long_edge >= 1600:
            return 1
        if short <= 800:
            return 2
        return 1
    if short <= 576:
        return 2
    return 1


def resolve(
    media: MediaInfo,
    hardware: Hardware,
    choices: Choices,
    available: set[str] | None = None,
) -> Plan:
    do_deint = should_deinterlace(choices.deinterlace, media.interlaced, media.kind)
    fill = choices.fill if choices.fill in {"lift", "lift_face"} else "off"
    prep = build_preprocess(media.kind, do_deint, choices.cleanup, available, fill)
    weight = fidelity_w(choices.fidelity)
    label = "偏自然还原" if weight >= 0.62 else "偏锐化增强" if weight <= 0.45 else "介于自然和锐化之间"
    upscale, output_mode = effective_output(media, choices.upscale_mode, choices.output_mode)
    vf = output_filters(media.kind, choices.fps_mode, output_mode)
    if media.kind == "video":
        framerate = media.fps_expr or "25"
    else:
        framerate = "1"
    restore_faces = fill != "lift"
    needs_model = restore_faces or upscale > 1
    steps = _steps(media, choices, do_deint, weight, label, upscale, output_mode, fill, restore_faces)
    notes = _notes(media, hardware, choices, do_deint, upscale, output_mode, prep.missing, fill)
    signature = "|".join(
        [
            media.kind,
            choices.cleanup,
            fill,
            "1" if do_deint else "0",
            f"{weight:.2f}",
            str(upscale),
            choices.fps_mode if media.kind == "video" else "still",
            output_mode,
            ",".join(prep.filters),
        ]
    )
    return Plan(
        kind=media.kind,
        cleanup=choices.cleanup,
        fill=fill,
        restore_faces=restore_faces,
        needs_model=needs_model,
        deinterlace=do_deint,
        preprocess=prep.filters,
        missing_filters=prep.missing,
        fidelity_w=weight,
        fidelity_label=label,
        upscale=upscale,
        fps_mode=choices.fps_mode if media.kind == "video" else "follow",
        image_framerate=framerate,
        output_mode=output_mode,
        output_vf=vf,
        tile=hardware.tile,
        detector=hardware.detector,
        half=hardware.half,
        steps=tuple(steps),
        notes=tuple(notes),
        signature=signature,
    )


def headline(media: MediaInfo, count: int = 1) -> str:
    short = min(media.width, media.height)
    grade = definition_label(short)
    if media.kind == "photo":
        extra = f" · 共 {count} 张" if count > 1 else ""
        return f"检测到照片：{media.width}×{media.height}（{grade}）{extra}"
    frames = "帧数未知"
    if media.frame_count:
        prefix = "约 " if media.frame_count_estimated else ""
        frames = f"{prefix}{media.frame_count} 帧"
    audio = "有音轨" if media.has_audio else "没有音轨"
    if media.interlaced is True:
        scan = "隔行扫描"
    elif media.interlaced is False:
        scan = "完整帧"
    else:
        scan = "隔行未确认"
    length = format_duration(media.duration) if media.duration else "时长未知"
    return (
        f"检测到原片：{media.width}×{media.height}（{grade}）· "
        f"{format_fps(media.fps)} fps · {length} · {frames} · {audio} · {scan}"
    )


def _steps(media, choices, do_deint, weight, label, upscale, output_mode, fill, restore_faces) -> list[str]:
    steps = [_clean_step(media, choices.cleanup, do_deint, fill != "off")]
    if fill != "off":
        steps.append(
            "补光：用固定亮度曲线只抬暗部，路灯和窗户这类高光保持不动。"
            "每一帧用同一条曲线，人物不会被重画，也不会一帧一个样。"
        )
        steps.append("补光后再按「轻微」降一次噪，压掉提亮带出来的颗粒。")
    if media.kind == "video":
        if media.has_audio:
            steps.append("抽出音轨，合成时原样接回。清理和补光都不改时长，声音才能继续对齐。")
        else:
            steps.append("原片没有音轨，成品也没有声音。")
    if restore_faces:
        where = "补光之后的" if fill != "off" else "清理后的"
        steps.append(
            f"在{where} {media.width}×{media.height} 上修复人脸，风格{label}"
            f"（保真 {weight:.2f}，越高越贴近原片）。"
        )
    else:
        steps.append("不修脸。夜间只能看到轮廓时，修脸模型会凭空画出五官，人物就会变形。")
    if upscale > 1:
        out_w, out_h = media.width * upscale, media.height * upscale
        if restore_faces:
            extra = "这一步放在清理和修脸之后，避免把噪点当成细节一起加强。"
            if fill != "off":
                extra = "这一步放在补光和修脸之后。放大不会补出纯黑里没有的五官。"
        else:
            extra = "放大的是补光后的画面，不会凭空补出五官。"
        how = "用 2 倍模型连续做两次" if upscale >= 4 else "用 2 倍模型做一次"
        steps.append(f"再放大 {upscale} 倍，大约到 {out_w}×{out_h}。{how}。{extra}")
    elif restore_faces:
        steps.append("不放大。背景保持清理后的样子，只重绘人脸。")
    else:
        steps.append("不放大。成品就是补光并清理后的画面，人物轮廓保持原样。")
    steps.append(_finish_step(media, choices.fps_mode, output_mode, upscale, choices.output_mode))
    return steps


def _clean_step(media: MediaInfo, cleanup: str, do_deint: bool, filling: bool) -> str:
    names = {"off": "关闭", "light": "轻微", "standard": "标准", "strong": "偏强"}
    if cleanup == "off" and not do_deint and not filling:
        if media.kind == "photo":
            return "不做清理，直接进入修脸。颗粒和方块可能会被当成细节一起加强。"
        return "不做清理，直接拆帧。雪花、方块或梳齿纹可能会被当成细节一起加强。"
    parts = ["先清理："]
    if media.kind == "video":
        if do_deint:
            parts.append("检测到需要去隔行，先把梳齿纹合成完整画面。")
        elif media.interlaced is False:
            parts.append("原片已是完整帧，不去隔行。")
        else:
            parts.append("没有确认隔行，不去隔行。")
    else:
        parts.append("这是静止照片，不去隔行。")
    if filling:
        parts.append("补光前先按「轻微」降一次噪，避免提亮后把雪花当成轮廓。")
        if cleanup == "off":
            parts.append("不去方块。")
        else:
            parts.append(f"去方块按「{names[cleanup]}」。补光时不再使用更重的降噪，免得把暗部轮廓抹掉。")
    elif cleanup == "off":
        parts.append("不去噪、不去方块。")
    else:
        parts.append(f"再按「{names[cleanup]}」去掉会被误认成细节的噪点和压缩方块。")
    if media.kind == "video":
        parts.append("清理后帧数与原片一致。")
    return "".join(parts)


def _finish_step(media: MediaInfo, fps_mode: str, output_mode: str, upscale: int, asked: str = "") -> str:
    if media.kind == "photo":
        if asked != output_mode and asked in PHOTO_LONG_EDGE:
            return "原片长边已经达到所选档位，按原尺寸保存，不压小，也不拉伸。"
        if output_mode == "fit2k":
            return "长边放到 2560，比例不变，不拉伸。"
        if output_mode == "fit4k":
            return "长边放到 3840，比例不变，不拉伸。"
        if output_mode == "fit2048":
            return "保存时如果长边超过 2048，就等比缩小，不拉伸。小于 2048 的保持原样。"
        return "按修复后的尺寸保存，不放进固定画布，也不拉伸。"
    fps = format_fps(media.fps)
    if fps_mode == "interp60":
        rate = f"先按原片 {fps} fps 读取每一帧，再在相邻帧之间补到 60fps。时长不变，声音仍按原片对齐。"
    else:
        rate = f"按原片 {fps} fps 合成，不补帧。这是最不容易音画错位的做法。"
    if asked != output_mode and asked in CANVAS:
        canvas = "原片已经大于所选画布，保持原尺寸，不压小，也不拉伸。"
    elif output_mode in CANVAS:
        width, height = CANVAS[output_mode]
        fit = _bars(media.width * upscale, media.height * upscale)
        canvas = f"然后放进 {width}×{height}，{fit}。这一步只是适配画布，不是第二次 AI 放大。"
    else:
        canvas = "保留放大后的尺寸和比例，不拉成 16:9。"
    return rate + canvas


def _bars(width: int, height: int) -> str:
    if height <= 0:
        return "不足的地方补黑边，不拉伸"
    ratio = width / height
    if ratio < 1:
        return "上下补黑边，人物不会被拉高"
    if abs(ratio - 16 / 9) < 0.08:
        return "比例接近 16:9，黑边会很少，仍然不拉伸"
    return "左右补黑边，人物不会被拉宽"


def _notes(media, hardware, choices, do_deint, upscale, output_mode, missing, fill) -> list[str]:
    notes = [hardware.summary]
    if fill != "off":
        notes.append("暗部如果已经是纯黑，补光只能把身体轮廓提亮，五官补不回来。")
    if fill == "lift" and upscale > 1:
        notes.append("放大不会把纯黑的轮廓变成看得清的脸。若只想看清身形，可以改成不放大。")
    if fill == "lift_face":
        notes.append("补光后仍修脸。轮廓里还看不清五官时，脸可能被改形。看不清就改成「只补光，不修脸」。")
    if choices.cleanup == "strong" and fill != "off":
        notes.append("补光时降噪固定为轻微。去方块仍按「偏强」，细线条可能变软。")
    elif choices.cleanup == "strong":
        if media.kind == "photo":
            notes.append("偏强会把纸纹和五官细节一起抹软。")
        else:
            notes.append("偏强会把头发、琴弦、字幕一起抹软。乐器演出更适合「标准」或「轻微」。")
    if media.kind == "video" and media.interlaced is None and choices.deinterlace == "auto":
        notes.append("没能确认这是不是隔行扫描。默认不去隔行，以免把正常画面抹软。若能看到一条条梳齿纹，把去隔行改成「开」。")
    if do_deint and media.interlaced is False:
        notes.append("原片看起来已是完整帧，仍按你的选择去隔行。画面可能会变软。")
    if media.kind == "video" and choices.fps_mode == "interp60":
        if media.fps >= 50:
            notes.append("原片已经是高帧率，补到 60fps 差别很小，时间却会增加。")
        else:
            notes.append("补帧会估算运动，快速摇镜或闪光灯多的演出可能出现残影。只想稳妥就保持跟随原片。")
    if media.vfr:
        notes.append("这是可变帧率。会按平均帧率处理，合成后请听一下是否对齐。")
    long_edge = max(media.width, media.height)
    if (
        media.kind == "photo"
        and upscale > 1
        and output_mode == "fit2048"
        and long_edge * upscale > 2048
    ):
        notes.append("放大之后长边会超过 2048，保存时又会缩小。若只想要较小的成片，可以改成不放大。")
    short_side = min(media.width, media.height)
    if short_side > 1080 and fidelity_w(choices.fidelity) < 1 and fill != "lift":
        notes.append(
            "原片已经超过 1080P。修脸低于 1.00 时，清楚的五官、伤疤和细纹会被重画。"
            "这种片子建议把滑杆拨到最右边 1.00。"
        )
    if upscale >= 4:
        notes.append("放到 4 倍时，2 倍模型会连续做两次。4GB 显卡会比较慢，请让这块任务单独占用显卡。")
    if upscale == 1 and output_mode == "fit1080":
        notes.append("没有做 AI 放大。放进 1080P 只是把画面放进画布并补黑边，清晰度不会因此提高。")
    if upscale == 1 and output_mode in {"fit2k", "fit4k"} and media.kind == "video":
        label = "2K" if output_mode == "fit2k" else "4K"
        notes.append(f"没有做 AI 放大。放进 {label} 只是把画面放进画布并补黑边，清晰度不会因此提高。")
    if "deinterlace" in missing:
        notes.append("当前 FFmpeg 没有去隔行滤镜，梳齿纹还会留在画面里。")
    if "curves" in missing and fill != "off":
        notes.append("当前 FFmpeg 没有亮度曲线，无法补光。")
    if "deblock" in missing and choices.cleanup != "off":
        notes.append("当前 FFmpeg 没有去方块滤镜，仍会去噪。")
    if "hqdn3d" in missing and (choices.cleanup != "off" or fill != "off"):
        notes.append("当前 FFmpeg 没有去噪滤镜。")
    return notes
