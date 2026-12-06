"""
时序稳定模块 (temporal.py)

逐帧 AI 修复的最大问题是「帧与帧之间各自脑补细节」，运动时表现为虚影、闪烁。
这里用两层办法在不引入重型视频模型的前提下抑制它：

1. TemporalFuser —— 修复前的多帧融合：
   用光流把前后相邻帧对齐到当前帧，按“对齐后是否一致”加权平均。
   静止/慢动作区域会被去噪并保持稳定（琴弦、字幕、背景），
   快速运动区域一致性差，权重自动归零，因此不会产生拖影。
   输入变稳定后，逐帧 AI 的输出自然也更稳定。

2. FaceTemporalSmoother —— 人脸专用：
   (a) 对相邻帧的五官关键点做抖动平滑，使对齐裁剪框更稳；
   (b) 在对齐后的 512 人脸空间里，对 CodeFormer 结果做时间平滑，
       仅在输入人脸本身没有变化的像素上混合上一帧结果，嘴、眼动作处不混合。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


class TemporalFuser:
    """基于 DIS 光流的运动补偿多帧融合（带一致性置信度）。"""

    def __init__(
        self,
        sigma: float = 10.0,
        near_weight: float = 0.9,
        far_weight: float = 0.65,
        motion_scale: float = 12.0,
    ) -> None:
        self.sigma = sigma
        self.near_weight = near_weight
        self.far_weight = far_weight
        self.motion_scale = motion_scale
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        key = (h, w)
        if key not in self._grid_cache:
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid_cache = {key: (gx, gy)}
        return self._grid_cache[key]

    def fuse(self, cur: np.ndarray, neighbors: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, float]:
        """
        cur: 当前帧 BGR uint8；neighbors: [(与当前帧的帧号差, 邻帧 BGR uint8), ...]
        返回 (融合后的 BGR uint8, 平均邻帧可用度 0~1)。
        """
        if not neighbors:
            return cur, 0.0

        h, w = cur.shape[:2]
        gx, gy = self._grid(h, w)
        gray_cur = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        cur_f = cur.astype(np.float32)

        acc = cur_f.copy()
        wsum = np.ones((h, w, 1), dtype=np.float32)
        usable = 0.0

        for offset, nb in neighbors:
            if nb.shape != cur.shape:
                continue
            gray_nb = cv2.cvtColor(nb, cv2.COLOR_BGR2GRAY)
            flow = self._dis.calc(gray_cur, gray_nb, None)
            warped = cv2.remap(
                nb,
                gx + flow[..., 0],
                gy + flow[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)

            resid = np.abs(warped - cur_f).mean(axis=2)
            resid = cv2.GaussianBlur(resid, (5, 5), 0)
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

            base = self.near_weight if abs(offset) <= 1 else self.far_weight
            conf = np.exp(-((resid / self.sigma) ** 2)) * np.exp(-((mag / self.motion_scale) ** 2))
            wmap = (base * conf)[..., None].astype(np.float32)

            acc += warped * wmap
            wsum += wmap
            usable += float(wmap.mean() / base)

        fused = np.clip(acc / wsum, 0, 255).round().astype(np.uint8)
        return fused, usable / max(len(neighbors), 1)


@dataclass
class _FaceTrack:
    landmarks: np.ndarray
    cropped: np.ndarray | None = None
    restored: np.ndarray | None = None


@dataclass
class FaceTemporalSmoother:
    """跨帧跟踪人脸：稳定关键点 + 对齐空间内的修复结果时间平滑。"""

    max_match_ratio: float = 2.5
    face_blend: float = 0.7
    face_sigma: float = 14.0
    _dis: object = None
    tracks: list[_FaceTrack] = field(default_factory=list)
    _pending: list[int | None] = field(default_factory=list)

    def reset(self) -> None:
        self.tracks = []
        self._pending = []

    @staticmethod
    def _eye_dist(lm: np.ndarray) -> float:
        return float(np.linalg.norm(lm[0] - lm[1])) + 1e-6

    def smooth_landmarks(self, landmarks_list: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        used: set[int] = set()
        self._pending = []
        for lm in landmarks_list:
            lm = np.asarray(lm, dtype=np.float32)
            eye = self._eye_dist(lm)
            c = lm.mean(axis=0)

            best_i, best_d = None, 1e9
            for i, tr in enumerate(self.tracks):
                if i in used:
                    continue
                d = float(np.linalg.norm(tr.landmarks.mean(axis=0) - c))
                if d < best_d:
                    best_i, best_d = i, d

            if best_i is not None and best_d < self.max_match_ratio * eye:
                used.add(best_i)
                prev = self.tracks[best_i].landmarks
                # 位移很小视为检测抖动，强平滑；位移变大视为真实运动，跟随当前帧
                a = float(np.clip(0.35 + 0.65 * (best_d / (0.12 * eye)), 0.35, 1.0))
                out.append(a * lm + (1.0 - a) * prev)
                self._pending.append(best_i)
            else:
                out.append(lm)
                self._pending.append(None)
        return out

    def _flow_blend(self, crop: np.ndarray, rest: np.ndarray, prev: "_FaceTrack") -> np.ndarray:
        """
        对齐空间(512)内的递归时间平滑：先用光流把上一帧“已修好的脸”搬到当前脸的位置，
        再按“搬运后与当前输入是否一致”混合。五官随脸移动，所以不会产生双影；
        嘴、眼睛真的在动的地方一致性差，权重自动归零。
        """
        if self._dis is None:
            self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        cur_g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        prv_g = cv2.cvtColor(prev.cropped, cv2.COLOR_BGR2GRAY)
        # 在 128 尺度上估计光流（足够描述脸的整体运动，并更抗噪），再放大到 512
        small = (128, 128)
        c_s = cv2.resize(cur_g, small, interpolation=cv2.INTER_AREA)
        p_s = cv2.resize(prv_g, small, interpolation=cv2.INTER_AREA)
        flow = self._dis.calc(c_s, p_s, None)
        flow = cv2.resize(flow, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        flow *= crop.shape[1] / small[0]

        h, w = cur_g.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x, map_y = gx + flow[..., 0], gy + flow[..., 1]
        warped_rest = cv2.remap(prev.restored, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_crop = cv2.remap(prev.cropped, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        resid = np.abs(crop.astype(np.float32) - warped_crop.astype(np.float32)).mean(axis=2)
        resid = cv2.GaussianBlur(resid, (21, 21), 0)
        # 光流本身不平滑（局部大位移）的位置也降低权重，避免嘴/眼运动处拖影
        gmag = np.hypot(*np.gradient(flow[..., 0])) + np.hypot(*np.gradient(flow[..., 1]))
        gmag = cv2.GaussianBlur(gmag.astype(np.float32), (21, 21), 0)
        wmap = self.face_blend * np.exp(-((resid / self.face_sigma) ** 2)) * np.exp(-((gmag / 1.2) ** 2))
        wmap = wmap[..., None]
        out = rest.astype(np.float32) * (1.0 - wmap) + warped_rest.astype(np.float32) * wmap
        return np.clip(out, 0, 255).astype(np.uint8)

    def smooth_faces(
        self,
        landmarks_used: list[np.ndarray],
        cropped_faces: list[np.ndarray],
        restored_faces: list[np.ndarray],
    ) -> list[np.ndarray]:
        new_tracks: list[_FaceTrack] = []
        result: list[np.ndarray] = []
        for k, (lm, crop, rest) in enumerate(zip(landmarks_used, cropped_faces, restored_faces)):
            matched = self._pending[k] if k < len(self._pending) else None
            blended = rest
            if matched is not None:
                prev = self.tracks[matched]
                if prev.cropped is not None and prev.restored is not None and prev.cropped.shape == crop.shape:
                    blended = self._flow_blend(crop, rest, prev)
            result.append(blended)
            new_tracks.append(_FaceTrack(landmarks=np.asarray(lm, dtype=np.float32), cropped=crop, restored=blended))
        self.tracks = new_tracks
        self._pending = []
        return result
