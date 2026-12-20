from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from qingying.advice import Plan
from qingying.media import MediaInfo


@dataclass(frozen=True)
class Check:
    level: str
    text: str


def estimate_bytes(width: int, height: int, frames: int, upscale: int) -> int:
    pixels = max(1, width) * max(1, height)
    count = max(1, frames)
    scale = max(1, upscale)
    clean = pixels * 0.3 * count
    restored = pixels * scale * scale * 0.3 * count
    return int((clean + restored) * 1.35)


def inspect(
    media: MediaInfo | None,
    plan: Plan | None,
    *,
    output_dir: str,
    input_ok: bool,
    ffmpeg_ok: bool,
    ffprobe_ok: bool,
    free_bytes: int | None,
    models_message: str,
    models_ok: bool,
    codeformer_ok: bool,
    infer_ok: bool = True,
    resume_done: int,
    resume_total: int,
    minterpolate_ok: bool,
    count: int = 1,
) -> list[Check]:
    checks: list[Check] = []
    if not ffmpeg_ok or not ffprobe_ok:
        checks.append(Check("block", "没有找到 FFmpeg。安装后重新检查，或把 ffmpeg.exe 和 ffprobe.exe 放到程序的 tools 文件夹。"))
    if media is None:
        checks.append(Check("block", "先选择要修复的视频或照片。"))
        return checks
    if not input_ok:
        checks.append(Check("block", "找不到所选文件。"))
    if not output_dir.strip():
        checks.append(Check("block", "先选择成品保存的文件夹。"))
    else:
        folder = Path(output_dir)
        parent = folder if folder.exists() else folder.parent
        if not parent.exists():
            checks.append(Check("block", "成品文件夹的上一级不存在，请换一个位置。"))
    if _non_ascii(media.path) or _non_ascii(output_dir):
        checks.append(Check("warn", "路径里有中文或特殊符号。处理会在英文临时目录里进行，成品再保存到你选的位置。"))
    if media.kind == "video" and media.frame_count:
        need = estimate_bytes(media.width, media.height, media.frame_count, plan.upscale if plan else 1)
        if free_bytes is not None and free_bytes < need:
            checks.append(Check("block", f"磁盘剩余空间不够。这一路大约需要 {_gb(need)} GB，当前剩余 {_gb(free_bytes)} GB。"))
        elif free_bytes is not None and free_bytes < need * 2:
            checks.append(Check("warn", f"磁盘剩余不多。这一路大约需要 {_gb(need)} GB，当前剩余 {_gb(free_bytes)} GB。"))
    if plan and "deinterlace" in plan.missing_filters and plan.deinterlace:
        checks.append(Check("block", "需要去隔行，但当前 FFmpeg 没有 bwdif 或 yadif。请换一份完整的 FFmpeg，或把去隔行改成关。"))
    if plan and "curves" in plan.missing_filters and plan.fill != "off":
        checks.append(Check("block", "需要补光，但当前 FFmpeg 没有亮度曲线 curves。请换一份完整的 FFmpeg，或把夜间补光改成关。"))
    if plan and "hqdn3d" in plan.missing_filters and (plan.cleanup != "off" or plan.fill != "off"):
        checks.append(Check("block", "需要去噪，但当前 FFmpeg 没有 hqdn3d。请换一份完整的 FFmpeg，或把清理和夜间补光都改成关。"))
    if plan and plan.fps_mode == "interp60" and not minterpolate_ok:
        checks.append(Check("block", "需要补帧，但当前 FFmpeg 没有 minterpolate。请改成跟随原片，或换一份 FFmpeg。"))
    needs_model = plan.needs_model if plan is not None else True
    restore_faces = plan.restore_faces if plan is not None else True
    if needs_model and not codeformer_ok:
        if models_ok:
            checks.append(Check("block", "模型权重已经下好了。还不能开始，是因为修脸程序源码还没放进来。这些 .pth 不能代替 CodeFormer 源码，请把 third_party/CodeFormer 放到程序旁边。"))
        elif restore_faces:
            checks.append(Check("block", "还没有修脸源码。运行 scripts/setup_infer.ps1 时会先试国内镜像。也可以让朋友把 third_party/CodeFormer 文件夹用网盘发过来。商用分发前需要 S-Lab 许可。"))
        else:
            checks.append(Check("block", "还没有放大所需的源码。运行 scripts/setup_infer.ps1 时会先试国内镜像。也可以让朋友把 third_party/CodeFormer 文件夹用网盘发过来。"))
    elif needs_model and not infer_ok:
        checks.append(Check("block", "修脸源码已经在程序旁边。还不能开始，是因为没有单独的推理环境。桌面程序自己不能加载这些模型，需要旁边的 venv-infer。"))
    if needs_model and not models_ok:
        checks.append(Check("block", models_message or "还没有模型文件。点「下载模型」，打不开 GitHub 时会改走国内镜像。"))
    if resume_done > 0 and resume_total > 0 and resume_done < resume_total:
        checks.append(Check("ok", f"检测到已完成 {resume_done}/{resume_total} 帧，将从断点继续。想重做就勾选「重新开始」。"))
    elif resume_total > 0 and resume_done >= resume_total:
        checks.append(Check("ok", "修复帧已经齐了，开始后会直接合成。想重做就勾选「重新开始」。"))
    if media.kind == "photo" and count > 1:
        checks.append(Check("ok", f"将逐张处理 {count} 张照片。每张按自己的尺寸决定放大倍数，清理强度和修脸风格用同一套。"))
    if not any(item.level == "block" for item in checks):
        if plan is not None and plan.fill == "lift":
            ready = "可以开始。顺序是先清理，再补光，不修脸。"
        elif plan is not None and plan.fill == "lift_face":
            ready = "可以开始。顺序是先清理，再补光，然后修脸，最后才放大。"
        else:
            ready = "可以开始。顺序是先清理，再修脸，最后才放大。"
        checks.insert(0, Check("ok", ready))
    return checks


def models_state(
    model_dir: Path,
    upscale: int,
    detector: str = "retinaface_mobile0.25",
    restore_faces: bool = True,
) -> tuple[bool, str]:
    from qingying.models_mgr import models_ready

    return models_ready(model_dir, upscale, detector, restore_faces)


def free_bytes(path: str) -> int | None:
    target = path or str(Path.home())
    probe = Path(target)
    anchor = probe if probe.exists() else probe.parent
    if not str(anchor):
        return None
    try:
        return shutil.disk_usage(anchor if anchor.exists() else anchor.anchor).free
    except OSError:
        try:
            return shutil.disk_usage(probe.anchor).free
        except OSError:
            return None


def _non_ascii(path: str) -> bool:
    return any(ord(char) > 127 for char in path)


def _gb(value: int) -> str:
    return f"{value / (1024 ** 3):.1f}"
