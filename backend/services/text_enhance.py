"""
字幕/文字增强模块 (text_enhance.py)

通用超分模型不认识“文字”，烧录在画面里的字幕会被修得发虚。
这里先用轻量文字检测（RapidOCR 的 DB 检测器，仅检测不识别）找到字幕区域，
再对该区域单独做更适合文字的处理，其余画面仍走 AI 超分结果。
"""

from __future__ import annotations

import cv2
import numpy as np


class TextDetector:
    def __init__(self) -> None:
        self._engine = None
        self._failed = False

    def _ensure(self) -> bool:
        if self._engine is not None:
            return True
        if self._failed:
            return False
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
            return True
        except Exception:
            self._failed = True
            return False

    def detect_mask(self, img_bgr: np.ndarray, pad: int = 3) -> np.ndarray:
        """返回与输入同尺寸的文字区域掩码 (uint8, 0/255)。检测不可用时返回全 0。"""
        h, w = img_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if not self._ensure():
            return mask
        try:
            # 直接调用 DB 检测器，只检测文字框，不做识别（速度快一个数量级）
            boxes, _ = self._engine.text_detector(img_bgr)
        except Exception:
            return mask
        if boxes is None or len(boxes) == 0:
            return mask
        for box in boxes:
            pts = np.asarray(box, dtype=np.float32).reshape(-1, 2)
            x0, y0 = np.floor(pts.min(axis=0)).astype(int)
            x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 255
        return mask


def accumulate_static_text(
    cur: np.ndarray,
    neighbors: list[np.ndarray],
    mask: np.ndarray,
    diff_thr: float = 22.0,
    min_count: int = 5,
) -> np.ndarray:
    """
    静止字幕长时间多帧累积：字幕/台标在相邻几十帧内位置不变，而背景在动。
    对文字区域内每个像素，只取与当前帧接近（静止）的历史/未来样本做中值，
    压缩噪声和振铃被大幅抵消，字形边缘更干净；背景运动像素样本不足时保持原值。
    """
    neighbors = [nb for nb in neighbors if nb is not None and nb.shape == cur.shape]
    if mask is None or not mask.any() or len(neighbors) + 1 < min_count:
        return cur

    out = cur.copy()
    h, w = mask.shape[:2]
    n_lab, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    for lab in range(1, n_lab):
        bx, by, bw, bh, _ = stats[lab]
        x0, y0 = max(0, bx - 2), max(0, by - 2)
        x1, y1 = min(w, bx + bw + 2), min(h, by + bh + 2)
        roi_cur = cur[y0:y1, x0:x1].astype(np.float32)
        g_cur = cv2.GaussianBlur(cv2.cvtColor(cur[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)

        samples = [roi_cur]
        for nb in neighbors:
            roi = nb[y0:y1, x0:x1]
            g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
            stable = (np.abs(g - g_cur) < diff_thr)[..., None]
            samples.append(np.where(stable, roi.astype(np.float32), np.nan))

        stack = np.stack(samples, 0)
        count = np.sum(~np.isnan(stack[..., 0]), axis=0)
        med = np.nanmedian(stack, axis=0)
        use = ((count >= min_count) & (mask[y0:y1, x0:x1] > 0)).astype(np.float32)
        soft = cv2.GaussianBlur(use, (0, 0), 1.0)[..., None]
        blended = roi_cur * (1.0 - soft) + med * soft
        out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def sharpen_text_regions(
    img: np.ndarray,
    mask_src: np.ndarray,
    amount: float = 0.8,
    radius: float = 1.4,
) -> np.ndarray:
    """
    仅在文字区域内做边缘锐化（USM），掩码边界羽化过渡，其余画面保持 AI 超分结果不变。
    mask_src 为源分辨率掩码，会自动放大到 img 尺寸。
    """
    if mask_src is None or not mask_src.any():
        return img
    h, w = img.shape[:2]
    mask = cv2.resize(mask_src, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mask = cv2.GaussianBlur(mask, (0, 0), 3.0)[..., None]

    blur = cv2.GaussianBlur(img, (0, 0), radius)
    sharp = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
    out = img.astype(np.float32) * (1.0 - mask) + sharp.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)
