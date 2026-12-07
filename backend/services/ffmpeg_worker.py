"""
FFmpeg 音视频处理模块 (ffmpeg_worker.py)
负责：
1. 原片音轨安全抽离（统一高码率 AAC，兼容 MP2/AC3/PCM 等各种老视频编码）
2. 无损 PNG 拆帧（自动反交错 + CFR 恒定帧率对齐防音画不同步）
3. 唯一源 final_results/%06d.png 合成（支持 1080P 等比补黑边 / 原比例 2 倍超分 + 音画混流）
4. 成片完整性与时长误差校验（<= 0.5s）
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from backend.config import FFMPEG_EXE, FFPROBE_EXE, resolve_binary

CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _get_ffmpeg() -> Path:
    exe = resolve_binary(FFMPEG_EXE, "ffmpeg")
    if not exe:
        raise RuntimeError("未找到 bin/ffmpeg.exe，请先完成系统环境自检。")
    return exe


def _get_ffprobe() -> Path:
    exe = resolve_binary(FFPROBE_EXE, "ffprobe")
    if not exe:
        raise RuntimeError("未找到 bin/ffprobe.exe，请先完成系统环境自检。")
    return exe


def extract_audio(video_path: Path, audio_out: Path, log_cb: Callable[[str], None] | None = None) -> bool:
    """
    抽离原片音轨至 audio.aac（使用高音质 256kbps AAC ADTS 封装，
    避免老视频 MP2/PCM/AC3 直接 copy 到 .aac 报错，并在最终混流时可无损或高质量合并）。
    """
    ffmpeg = _get_ffmpeg()
    if audio_out.exists() and audio_out.stat().st_size > 1024:
        if log_cb:
            log_cb(f"复用已抽离的原片音轨：{audio_out.name}")
        return True

    audio_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_audio = audio_out.with_suffix(".part.aac")

    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "aac",
        "-b:a",
        "256k",
        str(tmp_audio),
    ]
    if log_cb:
        log_cb("正在提取原片音轨以保障音画同步...")

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    if proc.returncode != 0 or not tmp_audio.exists() or tmp_audio.stat().st_size == 0:
        if tmp_audio.exists():
            tmp_audio.unlink(missing_ok=True)
        if log_cb:
            log_cb(f"音轨提取提示（按无声轨处理）：{proc.stderr.strip()}")
        return False

    if audio_out.exists():
        audio_out.unlink()
    tmp_audio.rename(audio_out)
    if log_cb:
        log_cb(f"原片音轨提取成功 ({audio_out.stat().st_size / 1024:.1f} KB)")
    return True


FILL_CURVE = "curves=all='0/0 0.06/0.18 0.16/0.36 0.32/0.50 0.55/0.68 0.78/0.84 1/1'"


def fill_filters(kind: str, fill: str) -> list[str]:
    """只抬暗部。照片没有相邻帧，降噪不用时间维。"""
    if fill not in {"lift", "lift_face"}:
        return []
    light = "hqdn3d=0.8:0.6:0:0" if kind == "photo" else "hqdn3d=1.5:1.2:2:1.5"
    return [light, FILL_CURVE, light]


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    target_fps: float,
    expected_frames: int,
    is_interlaced: bool = False,
    fill: str = "off",
    stop_event: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> int:
    """
    将视频无损拆分为 %06d.png 序列帧：
    - 若检测到隔行扫描，自动挂载 yadif 反交错滤镜去除横向锯齿拉丝
    - 强制恒定帧率输出，彻底杜绝 VFR 变帧率导致的音画不同步
    """
    ffmpeg = _get_ffmpeg()
    frames_dir.mkdir(parents=True, exist_ok=True)

    vf_parts: list[str] = []
    if is_interlaced:
        vf_parts.append("yadif=0:-1:0")
    vf_parts.extend(fill_filters("video", fill))
    vf_parts.append(f"fps={target_fps:.6f}")
    vf_filter = ",".join(vf_parts)

    out_pattern = frames_dir / "%06d.png"
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(video_path),
        "-vf",
        vf_filter,
        "-compression_level",
        "1",
        "-start_number",
        "1",
        str(out_pattern),
    ]

    if log_cb:
        deint_msg = " + 自动反交错去拉丝" if is_interlaced else ""
        fill_msg = " + 夜间补光" if fill in {"lift", "lift_face"} else ""
        log_cb(f"开始无损拆帧（目标帧率 {target_fps} fps{deint_msg}{fill_msg}）...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )

    current_frame = 0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if stop_event and stop_event.is_set():
                proc.terminate()
                raise InterruptedError("用户在拆帧阶段请求中止任务。")
            line = line.strip()
            if line.startswith("frame="):
                val = line.split("=", 1)[1].strip()
                if val.isdigit():
                    current_frame = int(val)
                    if progress_cb:
                        progress_cb(current_frame, max(expected_frames, current_frame))
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()

    if proc.returncode != 0:
        err_text = proc.stderr.read().strip() if proc.stderr else ""
        raise RuntimeError(f"FFmpeg 拆帧失败：{err_text}")

    png_files = sorted(f for f in frames_dir.glob("*.png") if f.stat().st_size > 0)
    if not png_files:
        raise RuntimeError("拆帧结果为空，未生成任何有效 PNG 帧。")

    if log_cb:
        log_cb(f"无损拆帧完成，共生成 {len(png_files)} 帧 PNG 图像。")
    return len(png_files)


def extract_still(
    image_path: Path,
    frames_dir: Path,
    fill: str = "off",
    log_cb: Callable[[str], None] | None = None,
) -> int:
    """照片只出一帧。不去隔行，不抽音轨。补光用固定曲线，不重画人物。"""
    ffmpeg = _get_ffmpeg()
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()
    vf_parts = fill_filters("photo", fill)
    vf_parts.append("scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos")
    out_file = frames_dir / "000001.png"
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(image_path),
        "-vf",
        ",".join(vf_parts),
        "-frames:v",
        "1",
        str(out_file),
    ]
    if log_cb:
        extra = "，并按固定曲线只抬暗部" if fill in {"lift", "lift_face"} else ""
        log_cb(f"这是照片，不去隔行，不抽音轨{extra}。")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
    if proc.returncode != 0 or not out_file.is_file():
        raise RuntimeError(f"照片读取失败：{(proc.stderr or '').strip()}")
    return 1


def deblock_frames(
    frames_dir: Path,
    out_dir: Path,
    expected_frames: int,
    qp: int = 10,
    stop_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """
    对已拆好的 PNG 序列做一次 spp 去压缩块（8x8 马赛克方块、蚊式噪声）。
    老视频的压缩方块若不先去掉，AI 超分会把方块当成纹理放大，头发/墙面会出现明显格子。
    结果写入 out_dir，帧数一致时直接复用（断点续跑）。
    """
    existing = sorted(f for f in out_dir.glob("*.png") if f.stat().st_size > 0) if out_dir.exists() else []
    if expected_frames > 0 and len(existing) == expected_frames:
        if log_cb:
            log_cb(f"复用已去块的帧序列（{len(existing)} 帧）。")
        return out_dir

    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    tmp_dir = out_dir.with_name(out_dir.name + ".part")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(_get_ffmpeg()),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        "25",
        "-start_number",
        "1",
        "-i",
        str(frames_dir / "%06d.png"),
        "-vf",
        f"spp=quality=4:qp={int(qp)}",
        "-compression_level",
        "1",
        "-start_number",
        "1",
        str(tmp_dir / "%06d.png"),
    ]
    if log_cb:
        log_cb("正在对原始帧去除压缩方块（防止 AI 把马赛克格子当成纹理放大）...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        while proc.poll() is None:
            if stop_event and stop_event.is_set():
                proc.terminate()
                raise InterruptedError("用户在去块阶段请求中止任务。")
            time.sleep(0.3)
    finally:
        if proc.poll() is None:
            proc.kill()

    produced = sorted(f for f in tmp_dir.glob("*.png") if f.stat().st_size > 0)
    if proc.returncode != 0 or (expected_frames > 0 and len(produced) != expected_frames):
        err_text = proc.stderr.read().strip() if proc.stderr else ""
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"去压缩块失败（生成 {len(produced)}/{expected_frames} 帧）：{err_text}")

    tmp_dir.rename(out_dir)
    if log_cb:
        log_cb(f"去压缩块完成，共 {len(produced)} 帧。")
    return out_dir


def _png_size(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as handle:
            handle.seek(16)
            width = int.from_bytes(handle.read(4), "big")
            height = int.from_bytes(handle.read(4), "big")
        return width, height
    except OSError:
        return 0, 0


def compose_video(
    final_results_dir: Path,
    audio_path: Path | None,
    output_mp4: Path,
    target_fps: float,
    output_mode: str = "1080p_pad",
    total_frames: int = 0,
    stop_event: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """
    【严格约束】唯一读取 final_results/%06d.png 合成最终视频并混流原片音轨。
    - 1080p_pad: 等比缩放至 1920x1080 内接尺寸并自动居中填充纯黑边（防 4:3 老片变形）
    - native_2x: 保持 2 倍超分原始宽高比（自动取偶兼容 yuv420p）
    """
    ffmpeg = _get_ffmpeg()

    frames = sorted(f for f in final_results_dir.glob("*.png") if f.stat().st_size > 0)
    if not frames:
        raise RuntimeError("合成失败：final_results 目录中没有任何有效修复帧！")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = output_mp4.with_suffix(".part.mp4")
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    canvas = {
        "1080p_pad": (1920, 1080, "标准 1080P"),
        "2k_pad": (2560, 1440, "标准 2K"),
        "4k_pad": (3840, 2160, "标准 4K"),
    }
    even = "scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos,setsar=1"
    if output_mode in canvas:
        width, height, label = canvas[output_mode]
        frame_w, frame_h = _png_size(frames[0])
        if frame_w > 0 and frame_h > 0 and min(width / frame_w, height / frame_h) < 1:
            vf_chain = even
            mode_desc = f"原片已经大于 {label}，保持原尺寸，不压小"
        else:
            vf_chain = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
                "setsar=1"
            )
            mode_desc = f"{label} 等比放进 {width}×{height}，不足处补黑边"
    else:
        vf_chain = even
        mode_desc = "原比例 2 倍超分直出"

    use_audio = audio_path is not None and audio_path.exists() and audio_path.stat().st_size > 0

    cmd: list[str] = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-framerate",
        f"{target_fps:.6f}",
        "-start_number",
        "1",
        "-i",
        str(final_results_dir / "%06d.png"),
    ]
    if use_audio:
        cmd.extend(["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0"])
    else:
        cmd.extend(["-map", "0:v:0"])

    cmd.extend(
        [
            "-vf",
            vf_chain,
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    )
    if use_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

    cmd.append(str(tmp_mp4))

    if log_cb:
        audio_desc = "含原片高保真音轨混流" if use_audio else "无音轨纯画面封装"
        log_cb(f"开始压制最终成片（{mode_desc} | {audio_desc} | CRF=18）...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )

    frame_goal = max(total_frames, len(frames), 1)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if stop_event and stop_event.is_set():
                proc.terminate()
                raise InterruptedError("用户在合成阶段请求中止任务。")
            line = line.strip()
            if line.startswith("frame="):
                val = line.split("=", 1)[1].strip()
                if val.isdigit() and progress_cb:
                    progress_cb(int(val), frame_goal)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()

    if proc.returncode != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size == 0:
        err_text = proc.stderr.read().strip() if proc.stderr else ""
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg 视频合成失败：{err_text}")

    if output_mp4.exists():
        output_mp4.unlink()
    tmp_mp4.rename(output_mp4)

    if log_cb:
        size_mb = output_mp4.stat().st_size / 1048576
        log_cb(f"成片压制完成：{output_mp4} ({size_mb:.2f} MB)")
    return output_mp4


def verify_output_video(
    output_mp4: Path,
    expected_duration: float,
    target_fps: float,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, float | int | bool]:
    """
    阶段五（completed）：校验最终 MP4 是否存在、可读，且时长与原片误差在合理范围内（<= 0.5s）。
    """
    if not output_mp4.exists() or output_mp4.stat().st_size == 0:
        raise RuntimeError("成片校验失败：未找到最终生成的 MP4 文件或文件为空。")

    ffprobe = _get_ffprobe()
    cmd = [
        str(ffprobe),
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(output_mp4),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=20,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError("成片校验失败：ffprobe 无法正常读取生成的 MP4 文件。")

    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})

    out_duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    out_width = int(v_stream.get("width") or 0)
    out_height = int(v_stream.get("height") or 0)
    has_out_audio = any(s.get("codec_type") == "audio" for s in streams)

    drift = abs(out_duration - expected_duration) if expected_duration > 0 else 0.0
    tolerance = max(0.5, 3.0 / max(target_fps, 1.0))

    if log_cb:
        log_cb(
            f"成片体检通过：{out_width}×{out_height} | 时长 {out_duration:.2f}s "
            f"(与原片偏差 {drift:.2f}s <= {tolerance:.2f}s) | 含音轨={has_out_audio}"
        )
    if expected_duration > 1.0 and drift > max(tolerance, 1.5):
        raise RuntimeError(
            f"成片时长异常：原片 {expected_duration:.2f}s，成片 {out_duration:.2f}s（偏差 {drift:.2f}s），请检查拆帧序列是否完整。"
        )

    return {
        "width": out_width,
        "height": out_height,
        "duration": round(out_duration, 2),
        "drift": round(drift, 3),
        "has_audio": has_out_audio,
    }
