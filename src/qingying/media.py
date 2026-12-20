from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from qingying.paths import app_root

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".m4v", ".ts", ".mpg", ".mpeg", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_FILTER_CACHE: set[str] | None = None
_FILTER_TRIED = False


class ProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaInfo:
    path: str
    kind: str
    width: int
    height: int
    fps: float
    fps_expr: str
    frame_count: int | None
    frame_count_estimated: bool
    duration: float
    has_audio: bool
    video_codec: str
    audio_codec: str
    interlaced: bool | None
    vfr: bool


HIK_HINT = "这是海康的私有录像格式，软件不能直接读取（即使后缀是 .mpg 或 .avi，文件内容也是海康格式）。请先用海康 VSPlayer 的格式转换，把它转成 MP4 或 AVI，再放进来。"
# 海康录像文件开头的标记。后缀被改成 .mpg 的文件也靠它认出来。
HIK_MAGIC = (b"4HKH", b"IMKH", b"HKMI", b"HKH4")


def is_hikvision(path: str) -> bool:
    if Path(path).suffix.lower() == ".hik":
        return True
    try:
        with open(path, "rb") as handle:
            return handle.read(4) in HIK_MAGIC
    except OSError:
        return False


def unsupported_hint(path: str) -> str | None:
    """给读不了的专用录像格式一句明确的办法，而不是只说“不支持”。"""
    if is_hikvision(path):
        return HIK_HINT
    return None


def kind_of(path: str) -> str | None:
    suffix = Path(path).suffix.lower()
    if suffix in VIDEO_EXT:
        return "video"
    if suffix in IMAGE_EXT:
        return "photo"
    return None


def format_fps(fps: float) -> str:
    if fps <= 0:
        return "0"
    if abs(fps - 29.97) < 0.02:
        return "29.97"
    if abs(fps - round(fps)) < 0.015:
        return str(int(round(fps)))
    return f"{fps:.2f}"


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}小时{minutes}分{secs}秒"
    if minutes:
        return f"{minutes}分{secs}秒"
    return f"{secs}秒"


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def definition_label(short_edge: int) -> str:
    if short_edge <= 360:
        return "很低清"
    if short_edge <= 576:
        return "标清"
    if short_edge <= 800:
        return "接近 720P"
    if short_edge <= 1200:
        return "接近 1080P"
    return "高于 1080P"


def find_tool(name: str) -> str | None:
    env_key = "QINGYING_FFMPEG" if name.startswith("ffmpeg") else "QINGYING_FFPROBE"
    env = os.environ.get(env_key) or os.environ.get("QINGYING_FFMPEG")
    if env:
        candidate = Path(env)
        if candidate.is_dir():
            exe = candidate / f"{name}.exe"
            if exe.exists():
                return str(exe)
        if candidate.name.lower().startswith(name) and candidate.exists():
            return str(candidate)
        sibling = candidate.parent / f"{name}.exe"
        if sibling.exists():
            return str(sibling)
    bundled = app_root() / "tools" / f"{name}.exe"
    if bundled.exists():
        return str(bundled)
    found = shutil.which(name) or shutil.which(f"{name}.exe")
    return found


def find_ffmpeg() -> str | None:
    return find_tool("ffmpeg")


def find_ffprobe() -> str | None:
    return find_tool("ffprobe")


def _no_window() -> int:
    if os.name != "nt":
        return 0
    return subprocess.CREATE_NO_WINDOW


def ffmpeg_filter_names() -> set[str] | None:
    global _FILTER_CACHE, _FILTER_TRIED
    if _FILTER_TRIED:
        return _FILTER_CACHE
    _FILTER_TRIED = True
    exe = find_ffmpeg()
    if not exe:
        _FILTER_CACHE = None
        return None
    try:
        proc = subprocess.run(
            [exe, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
            creationflags=_no_window(),
        )
    except (OSError, subprocess.TimeoutExpired):
        _FILTER_CACHE = None
        return None
    text = proc.stdout or ""
    found = set()
    for name in ("bwdif", "yadif", "hqdn3d", "deblock", "curves", "minterpolate", "scale", "pad"):
        if re.search(rf"\b{name}\b", text):
            found.add(name)
    _FILTER_CACHE = found
    return found


def reset_filter_cache() -> None:
    global _FILTER_CACHE, _FILTER_TRIED
    _FILTER_CACHE = None
    _FILTER_TRIED = False


def probe(path: str, kind: str, ffprobe: str | None = None) -> MediaInfo:
    exe = ffprobe or find_ffprobe()
    if not exe:
        raise ProbeError("没有找到 ffprobe。请安装 FFmpeg，或把 ffmpeg.exe 和 ffprobe.exe 放到 tools 文件夹。")
    if not Path(path).is_file():
        raise ProbeError("找不到这个文件。")
    try:
        proc = subprocess.run(
            [exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=40,
            check=False,
            creationflags=_no_window(),
        )
    except subprocess.TimeoutExpired as exc:
        raise ProbeError("读取文件信息超时。") from exc
    except OSError as exc:
        raise ProbeError(f"无法运行 ffprobe：{exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip() or "ffprobe 没有读出信息"
        raise ProbeError(detail)
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ProbeError("ffprobe 的结果无法解析。") from exc
    return parse_ffprobe(data, path, kind)


def parse_ffprobe(data: dict, path: str, kind: str) -> MediaInfo:
    streams = data.get("streams") or []
    video = _main_video(streams)
    if video is None:
        raise ProbeError("这个文件里没有可用的画面。")
    audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    if _rotation(video) in (90, 270):
        width, height = height, width
    if width <= 0 or height <= 0:
        raise ProbeError("没有读到画面尺寸。")
    fps, fps_expr, vfr = _fps(video)
    duration = _duration(video, data.get("format") or {})
    frames, estimated = _frames(video, duration, fps, kind)
    interlaced = _interlaced(video) if kind == "video" else False
    if kind == "photo":
        fps, fps_expr, frames, estimated, duration, vfr = 0.0, "1", 1, False, 0.0, False
    return MediaInfo(
        path=path,
        kind=kind,
        width=width,
        height=height,
        fps=fps,
        fps_expr=fps_expr or "25",
        frame_count=frames,
        frame_count_estimated=estimated,
        duration=duration,
        has_audio=audio is not None and kind == "video",
        video_codec=str(video.get("codec_name") or ""),
        audio_codec=str(audio.get("codec_name") or "") if audio else "",
        interlaced=interlaced,
        vfr=vfr,
    )


def _main_video(streams: list[dict]) -> dict | None:
    for stream in streams:
        if stream.get("codec_type") != "video":
            continue
        disposition = stream.get("disposition") or {}
        if disposition.get("attached_pic"):
            continue
        return stream
    return None


def _rotation(stream: dict) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(str(tags["rotate"]))) % 360
        except ValueError:
            pass
    for item in stream.get("side_data_list") or []:
        if "rotation" not in item:
            continue
        try:
            return int(abs(float(item["rotation"]))) % 360
        except (TypeError, ValueError):
            continue
    return 0


def _ratio(text: str) -> float:
    if not text or text in {"0/0", "N/A"}:
        return 0.0
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            den_f = float(den)
            return 0.0 if den_f == 0 else float(num) / den_f
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _fps(stream: dict) -> tuple[float, str, bool]:
    avg = str(stream.get("avg_frame_rate") or "")
    raw = str(stream.get("r_frame_rate") or "")
    avg_v = _ratio(avg)
    raw_v = _ratio(raw)
    chosen = avg if avg_v > 1 else raw
    value = avg_v if avg_v > 1 else raw_v
    if value <= 1:
        return 25.0, "25", False
    vfr = avg_v > 1 and raw_v > 1 and abs(avg_v - raw_v) > 0.5
    expr = chosen if "/" in chosen and not chosen.endswith("/1") else str(int(round(value))) if abs(value - round(value)) < 0.015 else f"{value:.3f}"
    if expr.endswith("/1"):
        expr = expr.split("/", 1)[0]
    return value, expr, vfr


def _duration(stream: dict, fmt: dict) -> float:
    for source in (stream.get("duration"), fmt.get("duration")):
        try:
            value = float(source)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0.0


def _frames(stream: dict, duration: float, fps: float, kind: str) -> tuple[int | None, bool]:
    if kind == "photo":
        return 1, False
    raw = str(stream.get("nb_frames") or "")
    if raw.isdigit() and int(raw) > 0:
        return int(raw), False
    if duration > 0 and fps > 1:
        return max(1, int(round(duration * fps))), True
    return None, False


def _interlaced(stream: dict) -> bool | None:
    order = str(stream.get("field_order") or "").lower()
    if order in {"tt", "bb", "tb", "bt"}:
        return True
    if order == "progressive":
        return False
    return None


def images_in(folder: str) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXT)
