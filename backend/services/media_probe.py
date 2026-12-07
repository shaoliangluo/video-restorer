"""
媒体探测模块 (media_probe.py)
调用本地 ffprobe.exe 获取原片宽高、准确帧率、时长、总帧数、音轨、VFR/隔行状态，
生成零门槛大白话推荐配置，并自动检索是否存在可断点续跑的历史任务。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from backend.config import (
    FFPROBE_EXE,
    WORKSPACE_DIR,
    detect_hardware_profile,
    resolve_binary,
)
from backend.schemas import (
    ExistingTaskSummary,
    RecommendConfig,
    VideoProbeResponse,
)

CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _would_shrink(width: int, height: int, target_w: int, target_h: int) -> bool:
    if width <= 0 or height <= 0:
        return False
    return min(target_w / width, target_h / height) < 1


def _recommend_canvas(width: int, height: int) -> str:
    """原片已经大于 1080 画布时，推荐一个不会把它压小的档位。"""
    if not _would_shrink(width, height, 1920, 1080):
        return "1080p_pad"
    if not _would_shrink(width, height, 2560, 1440):
        return "2k_pad"
    if not _would_shrink(width, height, 3840, 2160):
        return "4k_pad"
    return "native_2x"


def make_task_id(video_path: str) -> str:
    """根据规范化视频绝对路径 + 文件大小 + 修改时间生成稳定 task_id，天然绑定断点续跑。"""
    p = Path(video_path).resolve()
    stat = p.stat()
    raw = f"{str(p).lower()}|{stat.st_size}|{int(stat.st_mtime)}"
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
    safe_stem = "".join(ch if ch.isalnum() else "_" for ch in p.stem)[:20].strip("_") or "video"
    return f"{safe_stem}_{digest}"


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            f_den = float(den)
            return float(num) / f_den if f_den != 0 else 0.0
        return float(rate_str)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _format_aspect(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "未知比例"
    g = math.gcd(width, height)
    rw, rh = width // g, height // g
    ratio = width / height
    if abs(ratio - 4 / 3) < 0.06:
        return "4:3 经典老片比例"
    if abs(ratio - 16 / 9) < 0.06:
        return "16:9 宽屏比例"
    if abs(ratio - 9 / 16) < 0.06:
        return "9:16 竖屏比例"
    return f"{rw}:{rh}"


def find_existing_task(task_id: str) -> ExistingTaskSummary | None:
    """检查 workspace/<task_id> 是否存在未完成或可续跑的任务进度。"""
    task_dir = WORKSPACE_DIR / task_id
    state_file = task_dir / "task_state.json"
    if not state_file.exists():
        return None
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        final_dir = task_dir / "final_results"
        done_frames = 0
        if final_dir.exists():
            done_frames = sum(
                1 for f in final_dir.glob("*.png") if f.is_file() and f.stat().st_size > 0
            )
        total_frames = max(int(state.get("total_frames") or 0), done_frames, 1)
        status = state.get("status", "stopped")
        stage = state.get("stage", "inference")

        # 若上次已完成且最终 mp4 仍存在，则无需提示“中断续跑”，但仍返回信息供前端参考
        output_file = state.get("output_file")
        if status == "completed" and output_file and Path(output_file).exists():
            return None

        if done_frames == 0 and stage in ("precheck", "extract") and status != "running":
            # 拆帧阶段若已有 input_frames 也可续跑
            in_dir = task_dir / "input_frames"
            in_count = sum(1 for f in in_dir.glob("*.png") if f.is_file()) if in_dir.exists() else 0
            if in_count == 0:
                return None

        pct = round(min(99.9, done_frames * 100.0 / total_frames), 1)
        params = state.get("params", {})
        return ExistingTaskSummary(
            task_id=task_id,
            stage=stage,
            status=status,
            completed_frames=done_frames,
            total_frames=total_frames,
            percent=pct,
            output_dir=params.get("output_dir", ""),
            fidelity_weight=float(params.get("fidelity_weight", 0.80)),
            output_mode=params.get("output_mode", "1080p_pad"),
            bg_tile=int(params.get("bg_tile", 128)),
        )
    except Exception:
        return None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


HIK_MAGIC = (b"4HKH", b"IMKH", b"HKMI", b"HKH4")


def _is_hikvision(path: Path) -> bool:
    """海康录像按文件开头标记识别，后缀被改成 .mpg 的也能认出来。"""
    if path.suffix.lower() == ".hik":
        return True
    try:
        with open(path, "rb") as handle:
            return handle.read(4) in HIK_MAGIC
    except OSError:
        return False


def probe_video(video_path_raw: str) -> VideoProbeResponse:
    """执行 ffprobe 原片体检并生成推荐修复参数。"""
    cleaned = video_path_raw.strip().strip('"').strip("'")
    video_path = Path(cleaned)
    if not video_path.exists() or not video_path.is_file():
        raise FileNotFoundError(f"找不到文件：{cleaned}")
    if video_path.suffix.lower() in IMAGE_EXTS:
        return _probe_still(video_path)
    if _is_hikvision(video_path):
        raise RuntimeError(
            "这是海康的私有录像格式，软件不能直接读取（即使后缀是 .mpg 或 .avi，文件内容也是海康格式）。"
            "请先用海康 VSPlayer 的格式转换，把它转成 MP4 或 AVI，再放进来。"
        )

    ffprobe_bin = resolve_binary(FFPROBE_EXE, "ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("未找到 bin/ffprobe.exe，请先执行环境自检下载音视频组件。")

    cmd = [
        str(ffprobe_bin),
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"无法解析该视频文件（可能已损坏或格式不受支持）：{proc.stderr.strip()}")

    info: dict[str, Any] = json.loads(proc.stdout)
    streams = info.get("streams", [])
    fmt = info.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not v_stream:
        raise ValueError("该文件中未检测到有效的视频画面流。")

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)

    r_fps = _parse_rate(v_stream.get("r_frame_rate"))
    avg_fps = _parse_rate(v_stream.get("avg_frame_rate"))
    fps = avg_fps if avg_fps > 1.0 else (r_fps if r_fps > 1.0 else 25.0)
    fps = round(min(max(fps, 1.0), 120.0), 3)

    is_vfr = False
    if r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) > 0.5:
        is_vfr = True

    field_order = (v_stream.get("field_order") or "progressive").lower()
    is_interlaced = field_order not in ("progressive", "unknown", "")

    duration = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = v_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit() and int(nb_frames_raw) > 0:
        total_frames = int(nb_frames_raw)
    else:
        total_frames = max(1, int(round(duration * fps)))

    if duration <= 0 and total_frames > 0:
        duration = round(total_frames / fps, 2)

    has_audio = a_stream is not None
    audio_codec = a_stream.get("codec_name") if a_stream else None

    hw = detect_hardware_profile()
    default_output_dir = str(video_path.parent / "restored_output")

    # 估算临时无损 PNG 帧占用空间（原图帧 + 2倍超分帧）
    orig_mp = (width * height) / 1_000_000.0
    # 快速无损 PNG 每百万像素约 1.4MB（原图 + 4倍面积超分图 ≈ 5 倍原图面积）
    per_frame_mb = max(0.8, orig_mp * 5.0 * 1.1)
    estimated_temp_gb = round((total_frames * per_frame_mb) / 1024.0, 2)

    tips: list[str] = []
    low_res = height <= 576
    short_side = min(width, height)
    output_mode = _recommend_canvas(width, height)
    if low_res:
        tips.append(f"检测到 {width}×{height} 标清老视频，已推荐去压缩块 + 按画布放大 + 人脸精细修复")
    elif short_side > 1080:
        tips.append(f"原片 {width}×{height} 已经超过 1080P。修脸默认 1.00，伤疤、痣和细纹会留下来")
    else:
        tips.append(f"原片分辨率为 {width}×{height}，将执行背景细节增强与人像清晰化")

    canvas_tips = {
        "1080p_pad": "已推荐标准 1080P。非 16:9 会等比补黑边，不拉伸",
        "2k_pad": "原片已经大于 1080P，已推荐 2K。更大的原片不会被压小",
        "4k_pad": "原片已经大于 2K，已推荐 4K。更大的原片不会被压小",
        "native_2x": "原片已经大于 4K 画布，保持原尺寸，不再压小",
    }
    tips.append(canvas_tips[output_mode])

    if is_interlaced:
        tips.append("检测到老式隔行扫描信号，拆帧时将自动开启反交错消除横向拉丝")
    if is_vfr:
        tips.append("检测到可变帧率 (VFR)，已自动启用恒定帧率对齐防止音画不同步")

    recommend = RecommendConfig(
        # 标清源人脸信息太少，适当降低保真度让 CodeFormer 补出更清楚的五官
        fidelity_weight=0.70 if low_res else (1.00 if short_side > 1080 else 0.80),
        deblock=height <= 720,
        fps_mode="keep",
        target_fps=fps,
        output_mode=output_mode,
        bg_tile=hw["recommended_tile"],
        output_dir=default_output_dir,
        summary_text="；".join(tips) + "。",
        estimated_temp_gb=estimated_temp_gb,
    )

    task_id = make_task_id(str(video_path))
    existing = find_existing_task(task_id)

    fps_frac = str(Fraction(fps).limit_denominator(1001)) if fps else ""

    return VideoProbeResponse(
        video_path=str(video_path.resolve()),
        file_name=video_path.name,
        file_size_mb=round(video_path.stat().st_size / 1048576, 2),
        width=width,
        height=height,
        aspect_ratio=_format_aspect(width, height),
        fps=fps,
        fps_expr=fps_frac,
        is_vfr=is_vfr,
        is_interlaced=is_interlaced,
        duration=round(duration, 2),
        duration_text=_format_duration(duration),
        total_frames=total_frames,
        has_audio=has_audio,
        audio_codec=audio_codec,
        media_kind="video",
        recommend=recommend,
        existing_task_id=existing.task_id if existing else None,
        existing_task=existing,
    )


def _probe_still(image_path: Path) -> VideoProbeResponse:
    """照片没有帧率、时长和音轨。2K、4K 按长边，不放进 16:9 画布。"""
    ffprobe_bin = resolve_binary(FFPROBE_EXE, "ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("未找到 bin/ffprobe.exe，请先执行环境自检下载音视频组件。")
    proc = subprocess.run(
        [str(ffprobe_bin), "-v", "quiet", "-print_format", "json", "-show_streams", str(image_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"无法读取这张照片：{proc.stderr.strip()}")
    info: dict[str, Any] = json.loads(proc.stdout)
    stream = next((item for item in info.get("streams", []) if int(item.get("width") or 0) > 0), None)
    if not stream:
        raise RuntimeError("这张照片没有可用的画面尺寸。")
    width = int(stream["width"])
    height = int(stream["height"])
    long_edge = max(width, height)
    short_side = min(width, height)
    if long_edge >= 3840:
        output_mode = "native_2x"
        canvas_tip = "原片长边已经达到 4K，保持原尺寸，不压小"
    elif long_edge >= 2560:
        output_mode = "4k_pad"
        canvas_tip = "长边还不到 4K，已推荐把长边放到 3840。已经更大的照片不会被压小"
    elif short_side > 1080:
        output_mode = "2k_pad"
        canvas_tip = "原片已经超过 1080P，已推荐把长边放到 2560。不放进 16:9 画布"
    else:
        output_mode = "1080p_pad"
        canvas_tip = "照片默认保持原尺寸。需要更大时再选 2K 或 4K 长边，不会拉成宽屏"
    fidelity = 1.0 if short_side > 1080 else 0.8
    tips = [f"检测到照片 {width}×{height}。不去隔行，不处理帧率和声音", canvas_tip]
    if short_side > 1080:
        tips.append("照片已经超过 1080P。修脸默认 1.00，伤疤、痣和细纹会留下来")
    hw = detect_hardware_profile()
    recommend = RecommendConfig(
        fidelity_weight=fidelity,
        deblock=False,
        fps_mode="keep",
        target_fps=1,
        output_mode=output_mode,
        bg_tile=hw["recommended_tile"],
        output_dir=str(image_path.parent / "restored_output"),
        summary_text="；".join(tips) + "。",
        estimated_temp_gb=0.2,
    )
    task_id = make_task_id(str(image_path))
    existing = find_existing_task(task_id)
    return VideoProbeResponse(
        video_path=str(image_path.resolve()),
        file_name=image_path.name,
        file_size_mb=round(image_path.stat().st_size / 1048576, 2),
        width=width,
        height=height,
        aspect_ratio=_format_aspect(width, height),
        fps=0,
        fps_expr="",
        is_vfr=False,
        is_interlaced=False,
        duration=0,
        duration_text="照片",
        total_frames=1,
        has_audio=False,
        media_kind="photo",
        recommend=recommend,
        existing_task_id=existing.task_id if existing else None,
        existing_task=existing,
    )
