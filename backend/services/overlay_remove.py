"""
固定台标/水印文字去除模块 (overlay_remove.py)

老视频常在角落叠加出版社台标、频道标识。它的特点是：位置固定、整段视频不变，
而它下面的画面（人物、乐器、墙面）一直在变。利用这一点：

1. 均匀抽样整段视频的若干帧，逐像素统计时间方差；
2. “自己几乎不变、周围却在变”的像素 => 叠加层（比用固定阈值稳健）；
3. 用文字检测器在中值图上找文字框作为种子，只保留与种子相连的叠加层像素，
   避免把画面里本来就有的字（音箱上的 Marshall 等）误删；
4. 对每帧该区域做图像修补（inpaint），笔画很细，修补后几乎看不出痕迹。

只处理画面顶部区域（默认上 1/3），底部字幕不受影响。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np


MIN_FRAMES = 300


def _read(path: Path) -> np.ndarray | None:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    except Exception:
        return None


def detect_overlay_mask(
    frame_files: list[Path],
    text_detector,
    n_samples: int = 60,
    top_ratio: float = 0.34,
    log_cb: Callable[[str], None] | None = None,
) -> np.ndarray | None:
    """返回与帧同尺寸的叠加层掩码 (uint8 0/255)；没有找到固定台标时返回 None。"""
    if len(frame_files) < MIN_FRAMES:
        # 太短的视频里，背景本身也几乎没动，无法区分“固定台标”和“画面里本来就有的字”，宁可不处理
        if log_cb:
            log_cb(f"视频仅 {len(frame_files)} 帧，不足 {MIN_FRAMES} 帧，无法可靠区分台标与画面内的字，已跳过台标去除。")
        return None
    idx = np.linspace(0, len(frame_files) - 1, min(n_samples, len(frame_files))).astype(int)
    imgs = []
    for i in idx:
        im = _read(frame_files[int(i)])
        if im is not None:
            imgs.append(im.astype(np.float32))
    if len(imgs) < 15:
        return None
    stack = np.stack(imgs, 0)
    h, w = stack.shape[1:3]
    std = stack.std(axis=0).mean(axis=2)
    med = np.median(stack, axis=0).astype(np.uint8)
    del stack

    local = cv2.blur(std, (21, 21))
    ratio = std / (local + 1e-3)
    stable = (ratio < 0.55) & (local > 25)
    stable[int(h * top_ratio):] = False
    stable[:3] = False  # 顶部黑边

    if not text_detector._ensure():
        return None
    try:
        boxes, _ = text_detector._engine.text_detector(med)
    except Exception:
        return None
    if boxes is None or len(boxes) == 0:
        return None

    seeds = np.zeros((h, w), np.uint8)
    for b in boxes:
        pts = np.asarray(b, dtype=np.float32).reshape(-1, 2)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0, x1, y1 = max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 2), min(h, y1 + 2)
        if y0 >= int(h * top_ratio) or x1 <= x0 or y1 <= y0:
            continue
        # 种子框必须有明显的“固定”像素占比，画面里本来就有的字（会动）占比接近 0
        if stable[y0:y1, x0:x1].mean() >= 0.10:
            seeds[y0:y1, x0:x1] = 255
    if not seeds.any():
        return None

    # 与种子相邻（横向 30px / 纵向 10px 内）的固定像素一并算作台标，覆盖下方细小的英文行
    near = cv2.dilate(seeds, cv2.getStructuringElement(cv2.MORPH_RECT, (61, 21)))
    cand = (stable & (near > 0)).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # 去掉孤立噪点，得到“最确定”的台标核心
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    core = np.zeros_like(cand)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= 3:
            core[lab == k] = 255
    if int((core > 0).sum()) < 20:
        return None

    # 第二步：在核心附近放宽“固定”判据，补上笔画边缘和被压缩噪声弄花的像素，避免残留字影
    region = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 7)))
    loose = ((ratio < 0.7) & (local > 18) & (region > 0)).astype(np.uint8) * 255
    loose = cv2.bitwise_or(loose, core)
    loose = cv2.morphologyEx(loose, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(loose, np.ones((3, 3), np.uint8), iterations=2)
    mask = cv2.bitwise_and(mask, cv2.dilate(region, np.ones((3, 3), np.uint8)))
    ys, xs = np.where(mask > 0)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    area = int((mask > 0).sum())
    # 台标是小而扁的一块；范围过大说明把画面里的内容也圈进来了，整体放弃以免误删
    if bh > 0.14 * h or bw > 0.7 * w or area > 0.03 * h * w:
        if log_cb:
            log_cb(f"识别到的区域过大（{bw}×{bh}），不像台标，已放弃台标去除以免误删画面内容。")
        return None
    if log_cb:
        log_cb(f"自动识别到固定台标/水印文字：位置 x={xs.min()}-{xs.max()}, y={ys.min()}-{ys.max()}，共 {area} 像素。")
    return mask


def box_mask(height: int, width: int, box: list[int]) -> np.ndarray | None:
    """用户手动框选的台标区域 [x0, y0, x1, y1]（原片像素坐标）转为掩码，越界部分裁剪。"""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, x1 = sorted((max(0, x0), min(width, x1)))
    y0, y1 = sorted((max(0, y0), min(height, y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    mask = np.zeros((height, width), np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


def remove_overlay(img: np.ndarray, mask: np.ndarray | None, radius: int = 4) -> np.ndarray:
    """用图像修补抹掉掩码区域。"""
    if mask is None or mask.shape[:2] != img.shape[:2]:
        return img
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)
