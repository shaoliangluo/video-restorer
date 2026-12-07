from __future__ import annotations

from dataclasses import dataclass

from qingying.filters import build_preprocess, output_filters, should_deinterlace
from qingying.hardware import Hardware
from qingying.media import MediaInfo, definition_label, format_duration, format_fps


@dataclass(frozen=True)
class Choices:
    cleanup: str = "standard"
    deinterlace: str = "auto"
    fps_mode: str = "follow"
    upscale_mode: str = "recommend"
    output_mode: str = "keep"
    fidelity: int = 75


@dataclass(frozen=True)
class Plan:
    kind: str
    cleanup: str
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
    clamped = min(100, max(0, int(slider)))
    return round(0.25 + 0.60 * (clamped / 100), 2)


def fidelity_text(slider: int, kind: str) -> str:
    weight = fidelity_w(slider)
    subject = "照片" if kind == "photo" else "老录像和乐器演出"
    if weight >= 0.62:
        return f"偏自然还原。脸更接近原片，适合{subject}。清理之后再用这一档，比较不容易把噪点修成假皮肤。"
    if weight <= 0.45:
        return "偏锐化增强。细节更明显，过度时脸会发假、看着累。"
    return "介于自然和锐化之间。老片子更适合把圆点留在偏自然一侧。"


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
    prep = build_preprocess(media.kind, do_deint, choices.cleanup, available)
    weight = fidelity_w(choices.fidelity)
    label = "偏自然还原" if weight >= 0.62 else "偏锐化增强" if weight <= 0.45 else "介于自然和锐化之间"
    upscale = 1 if choices.upscale_mode == "none" else recommend_upscale(media)
    if choices.upscale_mode == "force2":
        upscale = 2
    output_mode = choices.output_mode
    if media.kind == "photo" and output_mode == "fit1080":
        output_mode = "keep"
    if media.kind == "video" and output_mode == "fit2048":
        output_mode = "keep"
    vf = output_filters(media.kind, choices.fps_mode, output_mode)
    if media.kind == "video":
        framerate = media.fps_expr or "25"
    else:
        framerate = "1"
    steps = _steps(media, choices, do_deint, weight, label, upscale, output_mode)
    notes = _notes(media, hardware, choices, do_deint, upscale, output_mode, prep.missing)
    signature = "|".join(
        [
            media.kind,
            choices.cleanup,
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


def _steps(media, choices, do_deint, weight, label, upscale, output_mode) -> list[str]:
    steps = [_clean_step(media, choices.cleanup, do_deint)]
    if media.kind == "video":
        if media.has_audio:
            steps.append("抽出音轨，合成时原样接回。清理和补帧都不改时长，声音才能继续对齐。")
        else:
            steps.append("原片没有音轨，成品也没有声音。")
    steps.append(
        f"在清理后的 {media.width}×{media.height} 上修复人脸，风格{label}"
        f"（保真 {weight:.2f}，越高越贴近原片）。"
    )
    if upscale > 1:
        out_w, out_h = media.width * upscale, media.height * upscale
        steps.append(
            f"再放大 {upscale} 倍，大约到 {out_w}×{out_h}。"
            "这一步放在清理和修脸之后，避免把噪点当成细节一起加强。"
        )
    else:
        steps.append("不放大。背景保持清理后的样子，只重绘人脸。")
    steps.append(_finish_step(media, choices.fps_mode, output_mode, upscale))
    return steps


def _clean_step(media: MediaInfo, cleanup: str, do_deint: bool) -> str:
    names = {"off": "关闭", "light": "轻微", "standard": "标准", "strong": "偏强"}
    if cleanup == "off" and not do_deint:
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
    if cleanup == "off":
        parts.append("不去噪、不去方块。")
    else:
        parts.append(f"再按「{names[cleanup]}」去掉会被误认成细节的噪点和压缩方块。")
    if media.kind == "video":
        parts.append("清理后帧数与原片一致。")
    return "".join(parts)


def _finish_step(media: MediaInfo, fps_mode: str, output_mode: str, upscale: int) -> str:
    if media.kind == "photo":
        if output_mode == "fit2048":
            return "保存时如果长边超过 2048，就等比缩小，不拉伸。小于 2048 的保持原样。"
        return "按修复后的尺寸保存，不放进固定画布，也不拉伸。"
    fps = format_fps(media.fps)
    if fps_mode == "interp60":
        rate = f"先按原片 {fps} fps 读取每一帧，再在相邻帧之间补到 60fps。时长不变，声音仍按原片对齐。"
    else:
        rate = f"按原片 {fps} fps 合成，不补帧。这是最不容易音画错位的做法。"
    if output_mode == "fit1080":
        fit = _bars(media.width * upscale, media.height * upscale)
        canvas = f"然后放进 1920×1080，{fit}。这一步只是适配画布，不是第二次 AI 放大。"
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


def _notes(media, hardware, choices, do_deint, upscale, output_mode, missing) -> list[str]:
    notes = [hardware.summary]
    if choices.cleanup == "strong":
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
    if upscale == 1 and output_mode == "fit1080":
        notes.append("没有做 AI 放大。放进 1080P 只是把画面放进画布并补黑边，清晰度不会因此提高。")
    if "deinterlace" in missing:
        notes.append("当前 FFmpeg 没有去隔行滤镜，梳齿纹还会留在画面里。")
    if "deblock" in missing and choices.cleanup != "off":
        notes.append("当前 FFmpeg 没有去方块滤镜，仍会去噪。")
    if "hqdn3d" in missing and choices.cleanup != "off":
        notes.append("当前 FFmpeg 没有去噪滤镜。")
    return notes
