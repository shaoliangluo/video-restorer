"""
监控提取（不脑补）服务 (forensic.py)

两个功能都不调用 CodeFormer / Real-ESRGAN，所有输出像素都来自原片：
1. 人脸提取：按时间段解码原片 -> RetinaFace 找小脸 -> 按位置连成轨迹 -> 打分排序
   -> raw_faces_sorted/ 原片裁剪（不缩放、不锐化） + enhanced_view/ 多帧对齐平均后的查看图
2. 区域叠加：用户框选一块区域（如车尾）-> 逐帧跟踪对齐 -> 多帧平均或中值 -> 查看图

检测器只负责找位置，不改任何像素。enhanced_view 和叠加图只供人眼查看，原片裁剪单独保存。
"""

from __future__ import annotations

import csv
import functools
import hashlib
import html
import json
import math
import os
import subprocess
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import quote

import cv2
import numpy as np

from backend.config import FACEXLIB_DIR, FFMPEG_EXE, FFPROBE_EXE, resolve_binary

CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
TOOL_VERSION = "监控提取 v1"
HIK_MAGIC = (b"4HKH", b"IMKH", b"HKMI", b"HKH4")

SENSITIVITY_THRESHOLD = {"standard": 0.6, "high": 0.4}
MIN_FACE_PX = 6
SMALL_FACE_PX = 16
TRACK_MAX_GAP = 12
AVERAGE_RADIUS = 2
ECC_MIN_CC = 0.8
REGION_MAX_FRAMES = 250
VIEW_MIN_HEIGHT = 256


# ---------------------------------------------------------------------------- 通用小工具


def write_png(img: np.ndarray, dest: Path) -> None:
    """中文路径安全写 PNG。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{dest.name}")
    buf.tofile(str(dest))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_time(text: str | float | int | None, default: float = 0.0) -> float:
    """支持 990、16:30、16:30.5、1:02:03。"""
    if text is None:
        return default
    if isinstance(text, (int, float)):
        return float(text)
    raw = str(text).strip().replace("：", ":")
    if not raw:
        return default
    parts = raw.split(":")
    try:
        values = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"时间格式不对：{text}（示例 16:30 或 990）") from exc
    seconds = 0.0
    for value in values:
        seconds = seconds * 60 + value
    return seconds


def time_label(seconds: float) -> str:
    """文件名里用的时间，例如 16分42.3秒。"""
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    if minutes >= 60:
        return f"{minutes // 60}时{minutes % 60:02d}分{rest:04.1f}秒"
    return f"{minutes}分{rest:04.1f}秒"


def time_text(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    hours = minutes // 60
    if hours:
        return f"{hours}:{minutes % 60:02d}:{rest:04.1f}"
    return f"{minutes:02d}:{rest:04.1f}"


def is_hikvision(path: Path) -> bool:
    if path.suffix.lower() == ".hik":
        return True
    try:
        with open(path, "rb") as handle:
            return handle.read(4) in HIK_MAGIC
    except OSError:
        return False


def _ffmpeg() -> Path:
    exe = resolve_binary(FFMPEG_EXE, "ffmpeg")
    if not exe:
        raise RuntimeError("未找到 bin/ffmpeg.exe，请先完成系统环境自检。")
    return exe


def _ffprobe() -> Path:
    exe = resolve_binary(FFPROBE_EXE, "ffprobe")
    if not exe:
        raise RuntimeError("未找到 bin/ffprobe.exe，请先完成系统环境自检。")
    return exe


def _rate(text: str | None) -> float:
    if not text or text in ("0/0", "N/A"):
        return 0.0
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            return float(num) / float(den) if float(den) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


@dataclass
class SourceInfo:
    width: int
    height: int
    fps: float
    duration: float
    interlaced: bool


def probe_source(video: Path) -> SourceInfo:
    proc = subprocess.run(
        [str(_ffprobe()), "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(video)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError("无法读取这个视频，请确认它是能正常播放的 MP4 / AVI / MPG 等通用格式。")
    info = json.loads(proc.stdout)
    stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if not stream:
        raise RuntimeError("这个文件里没有视频画面。")
    # 监控转码片的 r_frame_rate 常是场频（50），按平均帧率算时间才准
    fps = _rate(stream.get("avg_frame_rate")) or _rate(stream.get("r_frame_rate")) or 25.0
    if fps > 100:
        fps = _rate(stream.get("r_frame_rate")) or 25.0
    duration = float(info.get("format", {}).get("duration") or stream.get("duration") or 0.0)
    field_order = str(stream.get("field_order") or "progressive").lower()
    return SourceInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=float(fps),
        duration=duration,
        interlaced=field_order not in ("progressive", "unknown", ""),
    )


def iter_frames(
    video: Path,
    start: float,
    end: float,
    info: SourceInfo,
    deinterlace: bool,
    stop_event: threading.Event | None = None,
) -> Iterator[np.ndarray]:
    """按时间段把原片解码成 BGR 帧，直接走管道，不落盘、不重新压缩。"""
    cmd = [
        str(_ffmpeg()),
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video),
        "-t",
        f"{max(0.04, end - start):.3f}",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
    ]
    if deinterlace:
        cmd += ["-vf", "yadif=0:-1:0"]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=CREATE_NO_WINDOW,
    )
    frame_bytes = info.width * info.height * 3
    try:
        assert proc.stdout is not None
        while True:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("已停止。")
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(info.height, info.width, 3)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def grab_frame_png(video: Path, seconds: float) -> bytes:
    """区域框选用：取某个时间点的一帧原图。"""
    proc = subprocess.run(
        [
            str(_ffmpeg()),
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, seconds):.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("这个时间点取不到画面，请确认时间没有超过视频长度。")
    return proc.stdout


# ---------------------------------------------------------------------------- 打分与几何


def sharpness(gray: np.ndarray) -> float:
    """拉普拉斯方差。先缩放到统一 64 像素高，不同大小的脸才能比较。"""
    if gray.size == 0:
        return 0.0
    h, w = gray.shape[:2]
    target_h = 64
    target_w = max(8, int(round(w * target_h / max(1, h))))
    interp = cv2.INTER_AREA if h > target_h else cv2.INTER_CUBIC
    norm = cv2.resize(gray, (target_w, target_h), interpolation=interp)
    return float(cv2.Laplacian(norm, cv2.CV_64F).var())


def exposure_score(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    over = float(np.mean(gray >= 250))
    under = float(np.mean(gray <= 10))
    score = 1.0 - min(1.0, 2.0 * (over + under))
    mean = float(gray.mean())
    if mean < 40 or mean > 215:
        score *= 0.6
    return max(0.0, score)


def frontal_score(landmarks: np.ndarray | None) -> float:
    """左右眼到鼻尖的距离越接近，越像正脸。"""
    if landmarks is None or len(landmarks) < 3:
        return 0.5
    left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    dl = float(np.linalg.norm(nose - left_eye))
    dr = float(np.linalg.norm(nose - right_eye))
    if max(dl, dr) < 1e-3:
        return 0.0
    asym = abs(dl - dr) / max(dl, dr)
    return float(np.clip(1.0 - asym * 1.5, 0.0, 1.0))


def face_score(sharp: float, face_px: float, conf: float, frontal: float, expo: float, track_len: int = 5) -> float:
    """只出现一两帧的框多半是车轮、招牌之类的误检，纹理再锐也要往后排。"""
    sharp_n = 1.0 - math.exp(-max(0.0, sharp) / 250.0)
    size_n = min(1.0, max(0.0, face_px) / 64.0)
    persist = min(1.0, max(0, track_len) / 5.0)
    total = 0.25 * sharp_n + 0.15 * size_n + 0.25 * conf + 0.10 * frontal + 0.05 * expo + 0.20 * persist
    return round(100.0 * total, 1)


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def expand_box(box: tuple[float, float, float, float], margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """向外扩边并裁到画面内。下方多留一点，把衣领和肩部带上。"""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    nx1 = int(math.floor(x1 - bw * margin))
    ny1 = int(math.floor(y1 - bh * margin))
    nx2 = int(math.ceil(x2 + bw * margin))
    ny2 = int(math.ceil(y2 + bh * margin * 1.4))
    return max(0, nx1), max(0, ny1), min(width, nx2), min(height, ny2)


class IouTracker:
    """只按位置把相邻帧的框连成同一条轨迹，不比对长相。"""

    def __init__(self, max_gap: int = TRACK_MAX_GAP) -> None:
        self.max_gap = max_gap
        self.tracks: dict[int, tuple[int, tuple[float, float, float, float]]] = {}
        self.next_id = 1

    def assign(self, frame: int, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        alive = {tid: v for tid, v in self.tracks.items() if frame - v[0] <= self.max_gap}
        pairs: list[tuple[float, int, int]] = []
        for di, box in enumerate(boxes):
            for tid, (_, tbox) in alive.items():
                overlap = iou(box, tbox)
                if overlap <= 0:
                    # 小脸走动快时框不重叠，用中心距离兜底
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    tx, ty = (tbox[0] + tbox[2]) / 2, (tbox[1] + tbox[3]) / 2
                    size = max(box[2] - box[0], box[3] - box[1], tbox[2] - tbox[0], tbox[3] - tbox[1])
                    dist = math.hypot(cx - tx, cy - ty)
                    if dist < 0.8 * size:
                        overlap = 0.05 * (1.0 - dist / (0.8 * size))
                if overlap > 0:
                    pairs.append((overlap, di, tid))
        pairs.sort(reverse=True)
        result = [0] * len(boxes)
        used_det: set[int] = set()
        used_track: set[int] = set()
        for _, di, tid in pairs:
            if di in used_det or tid in used_track:
                continue
            result[di] = tid
            used_det.add(di)
            used_track.add(tid)
        for di, box in enumerate(boxes):
            if not result[di]:
                result[di] = self.next_id
                self.next_id += 1
            self.tracks[result[di]] = (frame, box)
        return result


def align_translation(ref: np.ndarray, mov: np.ndarray) -> tuple[np.ndarray | None, float]:
    """ECC 平移对齐，返回 (2x3 矩阵, 相关系数)。对不上返回 (None, 0)。"""
    ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mov_g = cv2.cvtColor(mov, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    if ref_g.std() < 1e-3 or mov_g.std() < 1e-3:
        return None, 0.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    try:
        cc, warp = cv2.findTransformECC(ref_g, mov_g, warp, cv2.MOTION_TRANSLATION, criteria, None, 1)
    except cv2.error:
        return None, 0.0
    return warp, float(cc)


def warp_to(mov: np.ndarray, warp: np.ndarray) -> np.ndarray:
    h, w = mov.shape[:2]
    return cv2.warpAffine(mov, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


def average_aligned(ref: np.ndarray, others: list[np.ndarray], min_cc: float = ECC_MIN_CC) -> tuple[np.ndarray, int]:
    """把相邻帧对齐到参考帧后求平均。对不齐的帧直接丢掉，避免重影。"""
    h, w = ref.shape[:2]
    limit = 0.25 * min(h, w)
    stack = [ref.astype(np.float32)]
    for mov in others:
        if mov.shape != ref.shape:
            continue
        warp, cc = align_translation(ref, mov)
        if warp is None or cc < min_cc:
            continue
        if abs(float(warp[0, 2])) > limit or abs(float(warp[1, 2])) > limit:
            continue
        stack.append(warp_to(mov, warp).astype(np.float32))
    mean = np.mean(stack, axis=0)
    return np.clip(np.round(mean), 0, 255).astype(np.uint8), len(stack)


def make_view(img: np.ndarray, glare: bool = False, min_height: int = VIEW_MIN_HEIGHT) -> np.ndarray:
    """只给人眼看的查看图：Lanczos 放大 + 轻微 CLAHE（可选压高光）。"""
    h = img.shape[0]
    scale = int(min(8, max(2, math.ceil(min_height / max(1, h)))))
    view = cv2.resize(img, (img.shape[1] * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
    if glare:
        lut = np.interp(np.arange(256), [0, 140, 205, 255], [0, 120, 160, 190]).astype(np.uint8)
        view = cv2.LUT(view, lut)
    lab = cv2.cvtColor(view, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------- 人脸检测器


class FaceDetector:
    """只加载 RetinaFace，不加载 CodeFormer / Real-ESRGAN。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._torch = None

    def _load(self):
        import torch
        import facexlib.detection as fx_det
        from facexlib.detection import init_detection_model

        weight = FACEXLIB_DIR / "detection_Resnet50_Final.pth"
        if not weight.exists():
            raise RuntimeError("缺少人脸检测权重 detection_Resnet50_Final.pth，请先点击顶部「一键自动检测并补全组件」。")

        def _local(url: str, *args, **kwargs) -> str:
            name = os.path.basename(url.split("?")[0])
            local = FACEXLIB_DIR / name
            if local.exists():
                return str(local)
            raise FileNotFoundError(f"本地未找到 facexlib 权重：{local}")

        orig_load = torch.load

        @functools.wraps(orig_load)
        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        orig_url = getattr(fx_det, "load_file_from_url", None)
        torch.load = _compat_load
        if orig_url is not None:
            fx_det.load_file_from_url = _local
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = init_detection_model("retinaface_resnet50", half=False, device=device, model_rootpath=str(FACEXLIB_DIR))
        finally:
            torch.load = orig_load
            if orig_url is not None:
                fx_det.load_file_from_url = orig_url
        self._torch = torch
        return model

    def detect(self, img_bgr: np.ndarray, threshold: float) -> np.ndarray:
        with self._lock:
            if self._model is None:
                self._model = self._load()
            with self._torch.no_grad():
                dets = self._model.detect_faces(img_bgr, conf_threshold=threshold)
        if dets is None or len(dets) == 0:
            return np.zeros((0, 15), dtype=np.float32)
        return np.asarray(dets, dtype=np.float32)


face_detector = FaceDetector()


# ---------------------------------------------------------------------------- 任务


@dataclass
class Detection:
    frame: int
    t: float
    box: tuple[float, float, float, float]
    conf: float
    landmarks: np.ndarray
    track: int = 0
    sharp: float = 0.0
    face_px: float = 0.0
    frontal: float = 0.0
    expo: float = 0.0
    score: float = 0.0


@dataclass
class ForensicJob:
    job_id: str
    kind: str
    video_path: str
    out_dir: Path
    status: str = "running"
    stage_label: str = "准备中"
    percent: float = 0.0
    current: int = 0
    total: int = 0
    error_message: str | None = None
    summary: str = ""
    results: list[dict[str, Any]] = field(default_factory=list)
    logs: deque = field(default_factory=lambda: deque(maxlen=300))
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    started_at: float = field(default_factory=time.time)

    def log(self, msg: str) -> None:
        self.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def select_best(dets: list[Detection], per_track: int, max_total: int, min_gap: int = 3) -> list[Detection]:
    """每条轨迹挑最好的几张，彼此至少隔 min_gap 帧，再整体按分数排序。"""
    by_track: dict[int, list[Detection]] = {}
    for d in dets:
        by_track.setdefault(d.track, []).append(d)
    picked: list[Detection] = []
    for items in by_track.values():
        chosen: list[Detection] = []
        for d in sorted(items, key=lambda x: x.score, reverse=True):
            if all(abs(d.frame - c.frame) >= min_gap for c in chosen):
                chosen.append(d)
            if len(chosen) >= per_track:
                break
        picked.extend(chosen)
    picked.sort(key=lambda x: x.score, reverse=True)
    return picked[:max_total]


class ForensicManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ForensicJob] = {}
        self._last_id: str | None = None

    # ------------------------------------------------------------------ 状态
    def is_busy(self) -> bool:
        job = self._jobs.get(self._last_id or "")
        return bool(job and job.status in ("running", "stopping") and job.thread and job.thread.is_alive())

    def _check_free(self) -> None:
        if self.is_busy():
            raise RuntimeError("已有一个监控提取任务在运行，请等它完成或先停止。")
        from backend.services.task_manager import task_manager

        status = task_manager.get_status()
        if status is not None and status.status in ("running", "stopping"):
            raise RuntimeError("清晰化修复任务正在运行，显卡被占用。请等修复完成或先暂停，再做监控提取。")

    def status(self, job_id: str | None = None) -> dict[str, Any] | None:
        job = self._jobs.get(job_id or self._last_id or "")
        if job is None:
            return None
        return {
            "job_id": job.job_id,
            "kind": job.kind,
            "status": job.status,
            "stage_label": job.stage_label,
            "percent": round(job.percent, 1),
            "current": job.current,
            "total": job.total,
            "video_path": job.video_path,
            "out_dir": str(job.out_dir),
            "error_message": job.error_message,
            "summary": job.summary,
            "results": job.results,
            "logs": list(job.logs),
            "elapsed": int(time.time() - job.started_at),
        }

    def stop(self, job_id: str | None = None) -> dict[str, Any] | None:
        job = self._jobs.get(job_id or self._last_id or "")
        if job and job.status == "running":
            job.status = "stopping"
            job.stop_event.set()
            job.log("已发出停止信号，处理完当前帧后停止。")
        return self.status(job.job_id if job else None)

    def resolve_file(self, job_id: str, rel: str) -> Path:
        job = self._jobs.get(job_id)
        if job is None:
            raise FileNotFoundError("任务不存在或服务已重启。")
        root = job.out_dir.resolve()
        target = (root / rel).resolve()
        if root != target and root not in target.parents:
            raise PermissionError("只能读取本次提取结果目录里的文件。")
        if not target.is_file():
            raise FileNotFoundError("文件不存在。")
        return target

    def _file_url(self, job: ForensicJob, path: Path) -> str:
        rel = path.resolve().relative_to(job.out_dir.resolve()).as_posix()
        return f"/api/forensic/file?job_id={job.job_id}&rel={quote(rel)}"

    # ------------------------------------------------------------------ 启动
    def _prepare(self, kind: str, video_path: str, output_dir: str | None, folder_name: Callable[[Path], str]) -> tuple[ForensicJob, Path, SourceInfo]:
        cleaned = video_path.strip().strip('"').strip("'")
        video = Path(cleaned)
        if not video.is_file():
            raise FileNotFoundError(f"找不到文件：{cleaned}")
        if is_hikvision(video):
            raise RuntimeError("这是海康的私有录像格式，请先用海康 VSPlayer 转成 MP4 或 AVI 再提取。")
        info = probe_source(video)
        base = Path(output_dir.strip().strip('"')) if output_dir and output_dir.strip() else video.parent / "restored_output"
        out_dir = base / folder_name(video)
        job = ForensicJob(job_id=uuid.uuid4().hex[:12], kind=kind, video_path=str(video.resolve()), out_dir=out_dir)
        return job, video, info

    def _launch(self, job: ForensicJob, target: Callable[[], None]) -> dict[str, Any]:
        def _runner() -> None:
            try:
                target()
                if job.stop_event.is_set():
                    job.status = "stopped"
                    job.stage_label = "已停止"
                else:
                    job.status = "completed"
                    job.stage_label = "完成"
                    job.percent = 100.0
            except InterruptedError:
                job.status = "stopped"
                job.stage_label = "已停止"
                job.log("任务已停止，已输出的文件保留在结果目录。")
            except Exception as exc:
                job.status = "failed"
                job.stage_label = "失败"
                job.error_message = str(exc)
                job.log(f"出错：{exc}")
                job.log(traceback.format_exc(limit=3))

        with self._lock:
            self._check_free()
            job.thread = threading.Thread(target=_runner, name=f"forensic-{job.job_id}", daemon=True)
            self._jobs[job.job_id] = job
            self._last_id = job.job_id
            job.thread.start()
        return self.status(job.job_id) or {}

    def start_faces(self, req: Any) -> dict[str, Any]:
        start_s = parse_time(req.start, 0.0)
        end_raw = parse_time(req.end, 0.0)

        def _folder(video: Path) -> str:
            end_label = time_label(end_raw) if end_raw > 0 else "结尾"
            return f"{video.stem}_监控人脸_{time_label(start_s)}-{end_label}"

        job, video, info = self._prepare("faces", req.video_path, req.output_dir, _folder)
        end_s = end_raw if end_raw > 0 else info.duration
        end_s = min(end_s, info.duration) if info.duration > 0 else end_s
        if end_s - start_s < 0.04:
            raise ValueError("结束时间要晚于开始时间。")
        return self._launch(job, lambda: self._run_faces(job, video, info, start_s, end_s, req))

    def start_region(self, req: Any) -> dict[str, Any]:
        center = parse_time(req.center, 0.0)
        box = [int(round(v)) for v in req.box]

        def _folder(video: Path) -> str:
            mode = ("跟随" if req.follow else "固定") + ("中值" if req.method == "median" else "平均")
            window = f"前{float(req.before):g}后{float(req.after):g}秒"
            return f"{video.stem}_区域叠加_{time_label(center)}_{box[0]}-{box[1]}-{box[2]}-{box[3]}_{window}_{mode}"

        job, video, info = self._prepare("region", req.video_path, req.output_dir, _folder)
        x0, y0, x1, y1 = box
        x0, x1 = sorted((max(0, x0), min(info.width, x1)))
        y0, y1 = sorted((max(0, y0), min(info.height, y1)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise ValueError("框选区域太小，请至少框住 4×4 像素。")
        before = max(0.0, float(req.before))
        after = max(0.0, float(req.after))
        start_s = max(0.0, center - before)
        end_s = center + after
        if info.duration > 0:
            end_s = min(end_s, info.duration)
        if (end_s - start_s) * info.fps > REGION_MAX_FRAMES:
            raise ValueError(f"时间窗口太长，最多 {REGION_MAX_FRAMES} 帧（约 {REGION_MAX_FRAMES / info.fps:.0f} 秒）。")
        return self._launch(job, lambda: self._run_region(job, video, info, center, start_s, end_s, (x0, y0, x1, y1), req))

    # ------------------------------------------------------------------ 人脸提取
    def _run_faces(self, job: ForensicJob, video: Path, info: SourceInfo, start_s: float, end_s: float, req: Any) -> None:
        threshold = SENSITIVITY_THRESHOLD.get(req.sensitivity, 0.6)
        margin = float(req.margin)
        per_track = int(req.per_track)
        max_total = int(req.max_total)
        det_scale = 2 if max(info.width, info.height) <= 960 else 1
        deinterlace = info.interlaced

        job.out_dir.mkdir(parents=True, exist_ok=True)
        job.log(f"原片 {info.width}×{info.height}，{info.fps:.2f} fps，提取 {time_text(start_s)} 到 {time_text(end_s)}。")
        job.log("这个模式不调用任何 AI 修复模型，只用人脸检测找位置，所有图片像素都来自原片。")
        if deinterlace:
            job.log("检测到隔行扫描，解码时去隔行。")
        if det_scale > 1:
            job.log("画面较小，检测时临时放大 2 倍找小脸，裁剪仍取原片像素。")

        job.stage_label = "计算源文件校验值（SHA-256）"
        source_hash = sha256_file(video)
        job.log(f"源文件 SHA-256：{source_hash}")

        job.stage_label = "第 1 遍：逐帧找人脸并打分"
        total = max(1, int(round((end_s - start_s) * info.fps)))
        job.total = total
        tracker = IouTracker()
        dets: list[Detection] = []
        t0 = time.time()
        frame_count = 0
        for idx, frame in enumerate(iter_frames(video, start_s, end_s, info, deinterlace, job.stop_event)):
            frame_count = idx + 1
            t = start_s + idx / info.fps
            probe_img = frame
            if det_scale > 1:
                probe_img = cv2.resize(frame, (info.width * det_scale, info.height * det_scale), interpolation=cv2.INTER_LANCZOS4)
            raw = face_detector.detect(probe_img, threshold)
            boxes: list[tuple[float, float, float, float]] = []
            frame_dets: list[Detection] = []
            for row in raw:
                x1, y1, x2, y2 = (float(v) / det_scale for v in row[:4])
                if min(x2 - x1, y2 - y1) < MIN_FACE_PX:
                    continue
                lm = row[5:15].reshape(5, 2) / det_scale
                frame_dets.append(Detection(frame=idx, t=t, box=(x1, y1, x2, y2), conf=float(row[4]), landmarks=lm))
                boxes.append((x1, y1, x2, y2))
            if frame_dets:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for d, tid in zip(frame_dets, tracker.assign(idx, boxes)):
                    d.track = tid
                    bx1, by1, bx2, by2 = (int(round(v)) for v in d.box)
                    patch = gray[max(0, by1) : max(0, by2), max(0, bx1) : max(0, bx2)]
                    d.sharp = sharpness(patch)
                    d.face_px = d.box[3] - d.box[1]
                    d.frontal = frontal_score(d.landmarks)
                    d.expo = exposure_score(patch)
                    dets.append(d)
            job.current = frame_count
            job.percent = min(80.0, 80.0 * frame_count / total)
            if frame_count % 100 == 0:
                speed = frame_count / max(1e-3, time.time() - t0)
                job.log(f"已扫描 {frame_count}/{total} 帧，找到 {len(dets)} 个人脸框，速度 {speed:.1f} 帧/秒。")
        if job.stop_event.is_set():
            raise InterruptedError("已停止。")
        job.log(f"扫描完成：共 {frame_count} 帧，{len(dets)} 个人脸框，{len({d.track for d in dets})} 条轨迹。")

        if not dets:
            job.summary = "这一段没有检测到人脸。可以换「高灵敏」再试，或者人脸太小、太暗，原片里本身就没有可用的脸。"
            job.log(job.summary)
            self._write_faces_outputs(job, video, info, start_s, end_s, req, source_hash, frame_count, dets, [], {})
            return

        track_len: dict[int, int] = {}
        for d in dets:
            track_len[d.track] = track_len.get(d.track, 0) + 1
        for d in dets:
            d.score = face_score(d.sharp, d.face_px, d.conf, d.frontal, d.expo, track_len[d.track])
        selected = select_best(dets, per_track, max_total)
        job.log(f"每人最多保留 {per_track} 张，共选出 {len(selected)} 张，按分数从高到低排序。")

        # 第 2 遍：只取被选中的帧和它们前后几帧，做原片裁剪和多帧平均
        job.stage_label = "第 2 遍：原片裁剪与多帧对齐平均"
        index = {(d.track, d.frame): d for d in dets}
        wants: dict[int, list[tuple[int, Detection]]] = {}
        for si, s in enumerate(selected):
            radius = AVERAGE_RADIUS if req.multi_frame else 0
            for f in range(s.frame - radius, s.frame + radius + 1):
                d = index.get((s.track, f))
                if d is not None:
                    wants.setdefault(f, []).append((si, d))
        crops: dict[int, dict[str, Any]] = {si: {"others": []} for si in range(len(selected))}
        last_needed = max(wants) if wants else -1
        for idx, frame in enumerate(iter_frames(video, start_s, end_s, info, deinterlace, job.stop_event)):
            if idx > last_needed:
                break
            for si, d in wants.get(idx, []):
                ref = selected[si]
                rx1, ry1, rx2, ry2 = expand_box(ref.box, margin, info.width, info.height)
                if d is ref:
                    crops[si]["raw"] = frame[ry1:ry2, rx1:rx2].copy()
                    crops[si]["frame"] = frame.copy()
                    crops[si]["region"] = (rx1, ry1, rx2, ry2)
                    continue
                dx = int(round((d.box[0] + d.box[2]) / 2 - (ref.box[0] + ref.box[2]) / 2))
                dy = int(round((d.box[1] + d.box[3]) / 2 - (ref.box[1] + ref.box[3]) / 2))
                nx1, ny1, nx2, ny2 = rx1 + dx, ry1 + dy, rx2 + dx, ry2 + dy
                if nx1 < 0 or ny1 < 0 or nx2 > info.width or ny2 > info.height:
                    continue
                crops[si]["others"].append(frame[ny1:ny2, nx1:nx2].copy())
            job.percent = 80.0 + 15.0 * min(1.0, (idx + 1) / max(1, last_needed + 1))

        self._write_faces_outputs(job, video, info, start_s, end_s, req, source_hash, frame_count, dets, selected, crops, track_len)

    def _write_faces_outputs(
        self,
        job: ForensicJob,
        video: Path,
        info: SourceInfo,
        start_s: float,
        end_s: float,
        req: Any,
        source_hash: str,
        frame_count: int,
        dets: list[Detection],
        selected: list[Detection],
        crops: dict[int, dict[str, Any]],
        track_len: dict[int, int] | None = None,
    ) -> None:
        job.stage_label = "写出结果与校验清单"
        raw_dir = job.out_dir / "raw_faces_sorted"
        view_dir = job.out_dir / "enhanced_view"
        frame_dir = job.out_dir / "frames"
        rows: list[dict[str, Any]] = []
        track_len = track_len or {}
        for si, s in enumerate(selected):
            item = crops.get(si, {})
            raw = item.get("raw")
            if raw is None or raw.size == 0:
                continue
            rank = len(rows) + 1
            abs_frame = int(round(s.t * info.fps))
            name = f"{rank:03d}_{time_label(s.t)}_帧{abs_frame:06d}_人{s.track:03d}_分{int(round(s.score))}"
            raw_path = raw_dir / f"{name}.png"
            write_png(raw, raw_path)
            averaged, used = (raw, 1)
            if req.multi_frame and item.get("others"):
                averaged, used = average_aligned(raw, item["others"])
            view_path = view_dir / f"{name}_查看.png"
            write_png(make_view(averaged), view_path)
            frame_path = frame_dir / f"帧{abs_frame:06d}.png"
            if not frame_path.exists() and item.get("frame") is not None:
                write_png(item["frame"], frame_path)

            notes: list[str] = []
            if s.face_px < SMALL_FACE_PX:
                notes.append(f"人脸只有 {int(s.face_px)} 像素高，五官细节不可靠")
            if track_len.get(s.track, 0) <= 1:
                notes.append("只出现 1 帧，可能是误检")
            if s.frontal < 0.4:
                notes.append("侧脸")
            if s.expo < 0.5:
                notes.append("过曝或过暗")
            if req.multi_frame and item.get("others") and used < 2:
                notes.append("相邻帧对不齐，查看图未做平均")
            rx1, ry1, rx2, ry2 = item.get("region", (0, 0, 0, 0))
            rows.append(
                {
                    "rank": rank,
                    "time": time_text(s.t),
                    "seconds": round(s.t, 3),
                    "frame": abs_frame,
                    "track": s.track,
                    "score": s.score,
                    "sharpness": round(s.sharp, 1),
                    "face_px": int(round(s.face_px)),
                    "confidence": round(s.conf, 3),
                    "frontal": round(s.frontal, 2),
                    "exposure": round(s.expo, 2),
                    "averaged_frames": used,
                    "face_box": [round(v, 1) for v in s.box],
                    "crop_box": [rx1, ry1, rx2, ry2],
                    "raw_file": raw_path.relative_to(job.out_dir).as_posix(),
                    "view_file": view_path.relative_to(job.out_dir).as_posix(),
                    "frame_file": frame_path.relative_to(job.out_dir).as_posix(),
                    "raw_sha256": sha256_file(raw_path),
                    "notes": "；".join(notes),
                }
            )
            job.results.append(
                {
                    **{k: rows[-1][k] for k in ("rank", "time", "frame", "track", "score", "face_px", "averaged_frames", "notes", "crop_box")},
                    "frame_size": [info.width, info.height],
                    "raw_url": self._file_url(job, raw_path),
                    "view_url": self._file_url(job, view_path),
                    "frame_url": self._file_url(job, frame_path),
                }
            )

        self._write_csv(job.out_dir / "faces.csv", rows)
        self._write_index_html(job.out_dir / "index.html", video, start_s, end_s, rows)
        manifest = {
            "tool": TOOL_VERSION,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source": {
                "path": str(video.resolve()),
                "size_bytes": video.stat().st_size,
                "sha256": source_hash,
                "width": info.width,
                "height": info.height,
                "fps": round(info.fps, 4),
                "duration": round(info.duration, 3),
            },
            "range": {"start": round(start_s, 3), "end": round(end_s, 3), "start_text": time_text(start_s), "end_text": time_text(end_s)},
            "params": {
                "sensitivity": req.sensitivity,
                "threshold": SENSITIVITY_THRESHOLD.get(req.sensitivity, 0.6),
                "margin": float(req.margin),
                "per_track": int(req.per_track),
                "max_total": int(req.max_total),
                "multi_frame": bool(req.multi_frame),
                "deinterlace": info.interlaced,
            },
            "counts": {
                "frames_scanned": frame_count,
                "detections": len(dets),
                "tracks": len({d.track for d in dets}),
                "exported": len(rows),
            },
            "note": (
                "raw_faces_sorted 为原片像素裁剪，未经任何放大、锐化或 AI 处理。"
                "enhanced_view 为多帧对齐平均 + Lanczos 放大 + 轻微 CLAHE，仅供人眼查看，不能替代原片。"
                "人脸检测只用于定位，不做身份识别。正式辨认请交由公安机关或司法鉴定机构。"
            ),
            "files": [{"file": r["raw_file"], "sha256": r["raw_sha256"]} for r in rows],
        }
        (job.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if rows:
            small = sum(1 for r in rows if r["face_px"] < SMALL_FACE_PX)
            job.summary = f"共导出 {len(rows)} 张人脸（{len({r['track'] for r in rows})} 条轨迹），按分数从高到低排好。"
            if small:
                job.summary += f"其中 {small} 张人脸不到 {SMALL_FACE_PX} 像素高，五官细节不可靠。"
        job.log(f"结果目录：{job.out_dir}")
        job.log("raw_faces_sorted 是原片裁剪；enhanced_view 只供查看；manifest.json 记录了源文件和每张图的校验值。")

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        headers = [
            ("rank", "排名"),
            ("time", "时间"),
            ("frame", "帧号"),
            ("track", "轨迹"),
            ("score", "总分"),
            ("sharpness", "清晰度"),
            ("face_px", "人脸像素高"),
            ("confidence", "检测置信度"),
            ("frontal", "正脸程度"),
            ("exposure", "曝光"),
            ("averaged_frames", "平均帧数"),
            ("crop_box", "裁剪框"),
            ("raw_file", "原片裁剪"),
            ("view_file", "查看图"),
            ("frame_file", "原帧"),
            ("raw_sha256", "原片裁剪SHA256"),
            ("notes", "提示"),
        ]
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([label for _, label in headers])
            for row in rows:
                writer.writerow([row.get(key, "") for key, _ in headers])

    @staticmethod
    def _write_index_html(path: Path, video: Path, start_s: float, end_s: float, rows: list[dict[str, Any]]) -> None:
        cards = []
        for r in rows:
            cards.append(
                f"""<div class="c"><div class="imgs">
<a href="{html.escape(r['raw_file'])}"><img class="px" src="{html.escape(r['raw_file'])}" title="原片裁剪"></a>
<a href="{html.escape(r['view_file'])}"><img src="{html.escape(r['view_file'])}" title="查看图"></a></div>
<div class="m"><b>#{r['rank']}</b> {html.escape(r['time'])} · 帧 {r['frame']} · 人 {r['track']} · {r['score']} 分 · {r['face_px']}px
<a href="{html.escape(r['frame_file'])}">原帧</a></div>
<div class="n">{html.escape(r['notes'])}</div></div>"""
            )
        body = "\n".join(cards) or "<p>这一段没有检测到人脸。</p>"
        path.write_text(
            f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>监控人脸提取</title>
<style>body{{font-family:"Microsoft YaHei",sans-serif;background:#111;color:#ddd;margin:20px}}
.g{{display:flex;flex-wrap:wrap;gap:12px}}.c{{background:#1c1c1c;border:1px solid #333;border-radius:8px;padding:8px;width:300px}}
.imgs{{display:flex;gap:6px;align-items:flex-start}}.imgs img{{height:128px;background:#000}}.px{{image-rendering:pixelated}}
.m{{font-size:12px;margin-top:6px}}.n{{font-size:12px;color:#f6c177;margin-top:4px}}a{{color:#8ab4f8}}</style></head>
<body><h2>监控人脸提取 · {html.escape(video.name)} · {time_text(start_s)} - {time_text(end_s)}</h2>
<p>左图：原片像素裁剪（未经任何处理）。右图：多帧对齐平均 + 放大的查看图，只供人眼查看。按分数从高到低排列。</p>
<div class="g">{body}</div></body></html>""",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------ 区域叠加
    def _run_region(
        self,
        job: ForensicJob,
        video: Path,
        info: SourceInfo,
        center: float,
        start_s: float,
        end_s: float,
        box: tuple[int, int, int, int],
        req: Any,
    ) -> None:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        pad = int(min(160, max(48, max(bw, bh)))) if req.follow else 12
        sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
        sx1, sy1 = min(info.width, x1 + pad), min(info.height, y1 + pad)
        job.out_dir.mkdir(parents=True, exist_ok=True)
        job.log(f"区域 {x0},{y0} - {x1},{y1}（{bw}×{bh} 像素），时间 {time_text(start_s)} 到 {time_text(end_s)}。")
        job.log("这个功能不调用任何 AI 修复模型，只做对齐和叠加，像素都来自原片。")

        job.stage_label = "计算源文件校验值（SHA-256）"
        source_hash = sha256_file(video)

        job.stage_label = "读取时间窗口内的帧"
        job.total = max(1, int(round((end_s - start_s) * info.fps)))
        windows: list[np.ndarray] = []
        ref_idx = 0
        ref_frame: np.ndarray | None = None
        best_gap = float("inf")
        for idx, frame in enumerate(iter_frames(video, start_s, end_s, info, info.interlaced, job.stop_event)):
            if idx >= REGION_MAX_FRAMES:
                break
            windows.append(frame[sy0:sy1, sx0:sx1].copy())
            t = start_s + idx / info.fps
            if abs(t - center) < best_gap:
                best_gap = abs(t - center)
                ref_idx = idx
                ref_frame = frame.copy()
            job.current = idx + 1
            job.percent = min(60.0, 60.0 * (idx + 1) / job.total)
        if not windows or ref_frame is None:
            raise RuntimeError("这个时间窗口里没有读到画面。")

        job.stage_label = "逐帧跟踪并对齐"
        ox, oy = x0 - sx0, y0 - sy0
        template = windows[ref_idx][oy : oy + bh, ox : ox + bw].copy()
        aligned: list[np.ndarray] = [template.astype(np.float32)]
        sharp_list: list[tuple[float, int, np.ndarray]] = [(sharpness(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)), ref_idx, template)]
        used_frames = [ref_idx]
        for i, win in enumerate(windows):
            if i == ref_idx:
                continue
            if req.follow:
                res = cv2.matchTemplate(win, template, cv2.TM_CCOEFF_NORMED)
                _, best, _, loc = cv2.minMaxLoc(res)
                if best < 0.5:
                    continue
                cx, cy = loc
            else:
                cx, cy = ox, oy
            cand = win[cy : cy + bh, cx : cx + bw]
            if cand.shape != template.shape:
                continue
            warp, cc = align_translation(template, cand)
            if warp is None or cc < 0.7:
                continue
            moved = warp_to(cand, warp)
            aligned.append(moved.astype(np.float32))
            sharp_list.append((sharpness(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY)), i, cand.copy()))
            used_frames.append(i)
            job.percent = 60.0 + 30.0 * (i + 1) / len(windows)
        if job.stop_event.is_set():
            raise InterruptedError("已停止。")

        stack = np.stack(aligned, axis=0)
        combined = np.median(stack, axis=0) if req.method == "median" else np.mean(stack, axis=0)
        stacked = np.clip(np.round(combined), 0, 255).astype(np.uint8)
        best_sharp, best_idx, best_crop = max(sharp_list, key=lambda x: x[0])
        job.log(f"共 {len(windows)} 帧，{len(aligned)} 帧对齐成功参与叠加（{'中值' if req.method == 'median' else '平均'}）。")

        job.stage_label = "写出结果与校验清单"
        outputs = [
            ("ref_raw.png", template, "参考帧原片裁剪（未处理）"),
            ("best_single_raw.png", best_crop, f"最清楚的单帧原片裁剪（第 {best_idx + 1} 帧）"),
            ("stacked.png", stacked, f"{len(aligned)} 帧对齐叠加（原尺寸）"),
            ("stacked_view.png", make_view(stacked, glare=bool(req.glare)), "叠加后放大查看图" + ("（已压高光）" if req.glare else "")),
            ("best_single_view.png", make_view(best_crop, glare=bool(req.glare)), "最清楚单帧放大查看图" + ("（已压高光）" if req.glare else "")),
        ]
        marked = ref_frame.copy()
        cv2.rectangle(marked, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 1)
        outputs.append(("ref_frame_marked.png", marked, "参考帧整幅画面（黄框为选区）"))
        files = []
        for name, img, label in outputs:
            p = job.out_dir / name
            write_png(img, p)
            files.append({"file": name, "sha256": sha256_file(p), "label": label})
            job.results.append({"label": label, "url": self._file_url(job, p), "file": name})

        manifest = {
            "tool": TOOL_VERSION,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source": {
                "path": str(video.resolve()),
                "size_bytes": video.stat().st_size,
                "sha256": source_hash,
                "width": info.width,
                "height": info.height,
                "fps": round(info.fps, 4),
            },
            "region": {"box": [x0, y0, x1, y1], "center": round(center, 3), "start": round(start_s, 3), "end": round(end_s, 3)},
            "params": {"follow": bool(req.follow), "method": req.method, "glare": bool(req.glare)},
            "counts": {"frames_read": len(windows), "frames_stacked": len(aligned)},
            "note": (
                "ref_raw 与 best_single_raw 为原片像素裁剪，未经处理。stacked 为对齐后的多帧叠加，"
                "只能压低噪点，不能生成原片没有的细节。view 图为放大后的查看图，仅供人眼查看。"
            ),
            "files": files,
        }
        (job.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        job.summary = f"{len(aligned)} 帧对齐成功参与叠加。叠加只能压低噪点，原片里没有的字和细节不会出现。"
        if len(aligned) < 3:
            job.summary = "能对齐的帧太少（不到 3 帧），叠加效果有限。可以换一个更清楚的参考时间点，或关闭「跟随移动目标」再试。"
        job.log(job.summary)
        job.log(f"结果目录：{job.out_dir}")


forensic_manager = ForensicManager()
