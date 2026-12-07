"""
AI 逐帧修复核心引擎 (restore_engine.py)

每一帧的处理链路（v2）：
  相邻帧光流对齐融合(去压缩噪声/稳定细节)
    -> Real-ESRGAN 4 倍背景超分（标准：realesr-general-x4v3；高质量：x4plus）
    -> RetinaFace 检测 + 关键点时间平滑 -> CodeFormer 人脸重建 -> 对齐空间时间平滑
    -> ParseNet 软蒙版融合回超分全图 (paste_faces_to_input_image(upsample_img=bg_img))
    -> 字幕/文字区域检测后单独锐化
    -> 按目标规格等比缩放，原子写入 final_results/

安全约束保持不变：
- 0 人脸帧也必须输出完整超分背景图，严禁黑底/空帧；
- 只向 final_results/ 写入完整融合全图；
- 帧级断点续跑 + .tmp 原子替换写入，使用 imdecode/imencode 兼容中文路径。
"""

from __future__ import annotations

import functools
import inspect
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as tv_functional

# 兼容垫片：修复旧版图像库对 torchvision.transforms.functional_tensor 的引用
if "torchvision.transforms.functional_tensor" not in sys.modules:
    sys.modules["torchvision.transforms.functional_tensor"] = tv_functional

from torchvision.transforms.functional import normalize as tv_normalize

from backend.archs.codeformer_arch import CodeFormer
from backend.archs.realesrgan_helper import TiledRealESRGANer
from backend.archs.rrdbnet_arch import RRDBNet
from backend.archs.srvgg_arch import SRVGGNetCompact
from backend.config import (
    CODEFORMER_MODEL_PATH,
    DEFAULT_DENOISE_STRENGTH,
    FACEXLIB_DIR,
    REALESRGAN_GENERAL_PATH,
    REALESRGAN_GENERAL_WDN_PATH,
    REALESRGAN_X4PLUS_PATH,
    check_models_status,
    detect_hardware_profile,
)
from backend.services.overlay_remove import remove_overlay
from backend.services.temporal import FaceTemporalSmoother, TemporalFuser
from backend.services.text_enhance import TextDetector, accumulate_static_text, sharpen_text_regions

# 时序融合窗口半径：每帧融合前后各 2 帧
TEMPORAL_RADIUS = 2
# 静止字幕累积窗口半径：字幕通常停留数秒，取前后各 12 帧
TEXT_RADIUS = 12
TEXT_SHARPEN_AMOUNT = 1.2
FACE_DET_THRESHOLD = 0.9


def imread_unicode(path: Path) -> np.ndarray | None:
    """支持 Windows 任意中文/特殊字符路径的 BGR 图像读取。"""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode_atomic(img: np.ndarray, dest: Path, png_compression: int = 1) -> None:
    """支持中文路径 + 原子替换写入 PNG，防止断电产生半截损坏帧。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".tmp_{dest.name}"
    ok, encoded = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, png_compression])
    if not ok:
        raise RuntimeError(f"PNG 图像编码失败：{dest.name}")
    encoded.tofile(str(tmp_path))
    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"写入临时帧文件为空：{dest.name}")
    os.replace(str(tmp_path), str(dest))


def _img2tensor_bgr(img_float01: np.ndarray) -> torch.Tensor:
    """HWC BGR [0,1] -> CHW RGB float32 Tensor"""
    rgb = cv2.cvtColor(img_float01.astype(np.float32), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float()


def _tensor2img_bgr(tensor: torch.Tensor, min_max: tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """1CHW / CHW RGB Tensor -> HWC BGR uint8"""
    t = tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
    t = (t - min_max[0]) / (min_max[1] - min_max[0])
    arr = np.transpose(t.numpy(), (1, 2, 0))  # RGB
    return cv2.cvtColor((arr * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def _even(v: float) -> int:
    n = int(round(v))
    return max(2, n - (n % 2))


class VideoRestoreEngine:
    """单例缓存模型实例，避免多次任务重复加载权重。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._codeformer_loaded = False
        self._sr_key: tuple[str, float] | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hw_profile: dict = {}
        self.codeformer_net: CodeFormer | None = None
        self.bg_upsampler: TiledRealESRGANer | None = None
        self.face_helper = None
        self.fuser = TemporalFuser()
        self.face_smoother = FaceTemporalSmoother()
        self.text_detector = TextDetector()

    # ------------------------------------------------------------------ 模型加载
    def _build_sr(self, sr_model: str, bg_tile: int, denoise: float, use_half: bool) -> TiledRealESRGANer:
        if sr_model == "x4plus":
            net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            return TiledRealESRGANer(
                scale=4,
                model_path=REALESRGAN_X4PLUS_PATH,
                model=net,
                tile=bg_tile,
                tile_pad=32,
                half=use_half,
                device=self.device,
            )
        net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu")
        return TiledRealESRGANer(
            scale=4,
            model_path=[REALESRGAN_GENERAL_PATH, REALESRGAN_GENERAL_WDN_PATH],
            dni_weight=[denoise, 1.0 - denoise],
            model=net,
            tile=bg_tile,
            tile_pad=32,
            half=use_half,
            device=self.device,
        )

    def ensure_loaded(
        self,
        bg_tile: int = 128,
        sr_model: str = "general_x4v3",
        denoise_strength: float = DEFAULT_DENOISE_STRENGTH,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        models_ok, missing = check_models_status()
        if not models_ok:
            names = ", ".join(m["name"] for m in missing)
            raise RuntimeError(f"核心模型权重缺失或未下载完整：{names}")

        with self._lock:
            self.hw_profile = detect_hardware_profile()
            self.device = torch.device("cuda" if self.hw_profile["cuda_available"] else "cpu")
            use_half = bool(self.hw_profile["use_half"])

            sr_key = (sr_model, round(float(denoise_strength), 3))
            if self._sr_key != sr_key or self.bg_upsampler is None:
                if log_cb:
                    label = "x4plus 高质量" if sr_model == "x4plus" else "通用 4 倍(标准)"
                    log_cb(
                        f"正在加载超分模型：{label} -> 设备: {self.hw_profile['gpu_name']} "
                        f"({self.hw_profile['precision_note']}, tile={bg_tile})"
                    )
                self.bg_upsampler = None
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.bg_upsampler = self._build_sr(sr_model, bg_tile, float(denoise_strength), use_half)
                self._sr_key = sr_key
            else:
                self.bg_upsampler.tile_size = bg_tile

            if not self._codeformer_loaded:
                net = CodeFormer(
                    dim_embd=512,
                    codebook_size=1024,
                    n_head=8,
                    n_layers=9,
                    connect_list=["32", "64", "128", "256"],
                ).to(self.device)
                ckpt = torch.load(str(CODEFORMER_MODEL_PATH), map_location="cpu", weights_only=False)
                state_dict = ckpt.get("params_ema") or ckpt.get("params") or ckpt
                net.load_state_dict(state_dict, strict=True)
                net.eval()
                self.codeformer_net = net
                self._init_face_helper()
                self._codeformer_loaded = True
                if log_cb:
                    log_cb("CodeFormer / RetinaFace / ParseNet 人脸模型加载完毕，显存保护已就绪。")

    def _init_face_helper(self) -> None:
        """强制 FaceRestoreHelper 从本地 models/facexlib 读取权重，并兼容 PyTorch 2.6+ torch.load。"""
        orig_torch_load = torch.load

        @functools.wraps(orig_torch_load)
        def _compat_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_torch_load(*args, **kwargs)

        torch.load = _compat_torch_load
        try:
            import facexlib.detection as fx_det
            import facexlib.parsing as fx_parse
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper

            def _local_load_from_url(url: str, model_dir: str | None = None, **kwargs) -> str:
                filename = os.path.basename(url.split("?")[0])
                local_candidate = FACEXLIB_DIR / filename
                if local_candidate.exists():
                    return str(local_candidate)
                raise FileNotFoundError(f"本地未找到 facexlib 权重：{local_candidate}")

            if hasattr(fx_det, "load_file_from_url"):
                fx_det.load_file_from_url = _local_load_from_url
            if hasattr(fx_parse, "load_file_from_url"):
                fx_parse.load_file_from_url = _local_load_from_url

            sig = inspect.signature(FaceRestoreHelper.__init__)
            helper_kwargs = {
                "upscale_factor": 4,
                "face_size": 512,
                "crop_ratio": (1, 1),
                "det_model": "retinaface_resnet50",
                "save_ext": "png",
                "use_parse": True,
                "device": self.device,
            }
            if "model_rootpath" in sig.parameters:
                helper_kwargs["model_rootpath"] = str(FACEXLIB_DIR)

            self.face_helper = FaceRestoreHelper(**helper_kwargs)
        finally:
            torch.load = orig_torch_load

        # facexlib 把检测置信度写死为 0.97，低清片里刚转头/低头的脸常在 0.88~0.96 被漏掉
        det = self.face_helper.face_det
        orig_detect = det.detect_faces

        def _detect_faces(image, conf_threshold=0.8, *args, **kwargs):
            return orig_detect(image, min(float(conf_threshold), FACE_DET_THRESHOLD), *args, **kwargs)

        det.detect_faces = _detect_faces

    # ------------------------------------------------------------------ 人脸贴回
    def _paste_faces(self, bg_img: np.ndarray, restored_faces: list[np.ndarray]) -> np.ndarray:
        """
        把 CodeFormer 结果贴回 4 倍超分底图（复刻 facexlib 的 ParseNet 软蒙版贴回），
        并在贴回前做“低频对齐”：脸只提供高频细节，整体亮度/肤色跟随周围画面。
        解决“脸清晰但发灰/偏色，边缘像贴了一张面具并带一圈影子”的问题。
        """
        fh = self.face_helper
        h_up, w_up = bg_img.shape[:2]
        out = bg_img.astype(np.float32)
        for restored_face, inv_affine in zip(restored_faces, fh.inverse_affine_matrices):
            inv_affine = inv_affine.copy()
            if fh.upscale_factor > 1:
                inv_affine[:, 2] += 0.5 * fh.upscale_factor
            inv_restored = cv2.warpAffine(restored_face, inv_affine, (w_up, h_up))

            face_input = cv2.resize(restored_face, (512, 512), interpolation=cv2.INTER_LINEAR)
            ft = _img2tensor_bgr(face_input.astype(np.float32) / 255.0)
            tv_normalize(ft, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=True)
            with torch.no_grad():
                parsed = fh.face_parse(ft.unsqueeze(0).to(self.device))[0]
            parsed = parsed.argmax(dim=1).squeeze().cpu().numpy()
            keep = [0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 255, 0, 0, 0]
            mask = np.zeros(parsed.shape, dtype=np.float32)
            for idx, val in enumerate(keep):
                mask[parsed == idx] = val
            mask = cv2.GaussianBlur(mask, (101, 101), 11)
            mask = cv2.GaussianBlur(mask, (101, 101), 11)
            mask[:10, :] = 0
            mask[-10:, :] = 0
            mask[:, :10] = 0
            mask[:, -10:] = 0
            mask = cv2.resize(mask / 255.0, restored_face.shape[:2])
            soft = cv2.warpAffine(mask, inv_affine, (w_up, h_up), flags=cv2.INTER_CUBIC)
            soft = np.clip(soft, 0.0, 1.0)

            ys, xs = np.where(soft > 0.02)
            if len(ys) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            m = soft[y0:y1, x0:x1][..., None]
            face_roi = inv_restored[y0:y1, x0:x1].astype(np.float32)
            bg_roi = out[y0:y1, x0:x1]

            # 低频对齐：只有当脸内部有足够样本时才做（以蒙版加权的方式估计）
            if float(m.sum()) > 200:
                face_lab = cv2.cvtColor(np.clip(face_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
                bg_lab = cv2.cvtColor(np.clip(bg_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
                sigma = max(6.0, 0.05 * max(y1 - y0, x1 - x0))
                w1 = m[..., 0] + 1e-4

                def _lf(img_ch: np.ndarray) -> np.ndarray:
                    # 以蒙版加权的高斯低频，避免蒙版外的黑边把低频拉偏
                    num = cv2.GaussianBlur(img_ch * w1, (0, 0), sigma)
                    den = cv2.GaussianBlur(w1, (0, 0), sigma) + 1e-6
                    return num / den

                for ch, strength in ((0, 0.6), (1, 1.0), (2, 1.0)):
                    shift = _lf(bg_lab[..., ch]) - _lf(face_lab[..., ch])
                    face_lab[..., ch] = np.clip(face_lab[..., ch] + shift * strength, 0, 255)
                face_roi = cv2.cvtColor(face_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

            out[y0:y1, x0:x1] = m * face_roi + (1.0 - m) * bg_roi
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ 单帧修复
    def restore_single_frame(
        self,
        img_bgr: np.ndarray,
        fidelity_weight: float = 0.80,
        face_upsample: bool = False,
        temporal_stabilize: bool = True,
        text_enhance: bool = True,
        text_mask: np.ndarray | None = None,
        restore_faces: bool = True,
    ) -> tuple[np.ndarray, int]:
        """
        对（已融合的）单帧执行完整修复，返回 (4 倍分辨率完整全图 BGR, 检测到的人脸数)。
        1. 无论几张人脸（含 0 faces），首先生成完整 4 倍全景超分底图 bg_img；
        2. 0 人脸时直接使用 bg_img，绝不产生黑底；
        3. 有人脸时 CodeFormer 重建后经 ParseNet 软蒙版融合回 bg_img；
        4. 返回前做尺寸与黑屏校验。
        """
        assert self.codeformer_net is not None and self.bg_upsampler is not None and self.face_helper is not None

        scale = self.bg_upsampler.scale
        h, w = img_bgr.shape[:2]
        expected_h, expected_w = h * scale, w * scale
        input_mean = float(img_bgr.mean())

        # Step A: 全景背景超分（所有帧必做）
        bg_img, _ = self.bg_upsampler.enhance(img_bgr)

        # Step B: 人脸检测。只补光时不修脸，避免把看不清的轮廓画成另一张脸。
        fh = self.face_helper
        fh.set_upscale_factor(scale)
        fh.clean_all()
        num_det_faces = 0
        if restore_faces:
            fh.read_image(img_bgr)
            num_det_faces = int(fh.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5) or 0)

        restored_img = bg_img
        if restore_faces and num_det_faces > 0:
            if temporal_stabilize:
                fh.all_landmarks_5 = self.face_smoother.smooth_landmarks(list(fh.all_landmarks_5))
            lm_used = [np.asarray(lm, dtype=np.float32).copy() for lm in fh.all_landmarks_5]

            fh.align_warp_face()
            if len(fh.cropped_faces) == 0:
                num_det_faces = 0
                self.face_smoother.reset()
            else:
                restored_faces: list[np.ndarray] = []
                for cropped_face in fh.cropped_faces:
                    cropped_face_t = _img2tensor_bgr(cropped_face / 255.0)
                    tv_normalize(cropped_face_t, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=True)
                    cropped_face_t = cropped_face_t.unsqueeze(0).to(self.device)
                    try:
                        with torch.no_grad():
                            output = self.codeformer_net(cropped_face_t, w=fidelity_weight, adain=True)[0]
                            if torch.isnan(output).any():
                                raise RuntimeError("CodeFormer output contains NaN")
                            restored_face = _tensor2img_bgr(output, min_max=(-1.0, 1.0))
                        del output
                    except Exception:
                        restored_face = cropped_face.copy()
                    restored_faces.append(restored_face.astype(np.uint8))

                if temporal_stabilize:
                    restored_faces = self.face_smoother.smooth_faces(lm_used, list(fh.cropped_faces), restored_faces)

                for restored_face in restored_faces:
                    if face_upsample:
                        try:
                            restored_face, _ = self.bg_upsampler.enhance(restored_face)
                            restored_face = cv2.resize(restored_face, (512, 512), interpolation=cv2.INTER_AREA)
                        except Exception:
                            pass
                    fh.add_restored_face(restored_face.astype(np.uint8))

                # 【关键防黑底约束】：始终在完整 4 倍超分底图 bg_img 上贴脸
                fh.get_inverse_affine(None)
                try:
                    restored_img = self._paste_faces(bg_img, [f.astype(np.uint8) for f in fh.restored_faces])
                except Exception:
                    restored_img = fh.paste_faces_to_input_image(upsample_img=bg_img)
        else:
            self.face_smoother.reset()

        fh.clean_all()

        # Step C: 字幕/文字区域单独锐化
        if text_enhance and restored_img is not None:
            try:
                if text_mask is None:
                    text_mask = self.text_detector.detect_mask(img_bgr)
                restored_img = sharpen_text_regions(restored_img, text_mask, amount=TEXT_SHARPEN_AMOUNT, radius=1.2)
            except Exception:
                pass

        # 尺寸与异常黑屏兜底
        if restored_img is None or restored_img.shape[:2] != (expected_h, expected_w):
            restored_img = (
                bg_img
                if (bg_img is not None and bg_img.shape[:2] == (expected_h, expected_w))
                else cv2.resize(img_bgr, (expected_w, expected_h), interpolation=cv2.INTER_LANCZOS4)
            )
        if input_mean > 4.0 and float(restored_img.mean()) < 0.5:
            restored_img = cv2.resize(img_bgr, (expected_w, expected_h), interpolation=cv2.INTER_LANCZOS4)

        return restored_img, num_det_faces

    # ------------------------------------------------------------------ 序列处理
    def process_frame_sequence(
        self,
        input_frames_dir: Path,
        final_results_dir: Path,
        fidelity_weight: float = 0.80,
        bg_tile: int = 128,
        face_upsample: bool = False,
        sr_model: str = "general_x4v3",
        denoise_strength: float = DEFAULT_DENOISE_STRENGTH,
        temporal_stabilize: bool = True,
        text_enhance: bool = True,
        restore_faces: bool = True,
        target_scale: float | None = None,
        overlay_mask: np.ndarray | None = None,
        stop_event: threading.Event | None = None,
        frame_cb: Callable[[int, int, int, float, Path], None] | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> tuple[int, bool]:
        """
        遍历 input_frames/ 执行逐帧修复与断点续跑。
        target_scale：输出相对原片的倍率（如 1080P 适配时为 min(1920/w, 1080/h)），
        4 倍超分结果会一次性缩放到该尺寸后落盘，避免二次插值损失。
        返回 (completed_count, stopped_early)。
        """
        self.ensure_loaded(bg_tile=bg_tile, sr_model=sr_model, denoise_strength=denoise_strength, log_cb=log_cb)
        final_results_dir.mkdir(parents=True, exist_ok=True)

        for stale_tmp in final_results_dir.glob(".tmp_*.png"):
            stale_tmp.unlink(missing_ok=True)

        frame_files = sorted(f for f in input_frames_dir.glob("*.png") if f.is_file() and f.stat().st_size > 0)
        total = len(frame_files)
        if total == 0:
            raise RuntimeError("input_frames 目录为空，无法执行逐帧修复。")

        cache: dict[int, np.ndarray] = {}

        def _get(i: int) -> np.ndarray | None:
            if i < 0 or i >= total:
                return None
            if i not in cache:
                img = imread_unicode(frame_files[i])
                if img is None:
                    return None
                if overlay_mask is not None:
                    # 先抹掉固定台标，再做融合/超分，避免 AI 把台标当成细节放大
                    img = remove_overlay(img, overlay_mask)
                cache[i] = img
            return cache[i]

        def _evict(keep_from: int) -> None:
            for k in [k for k in cache if k < keep_from]:
                del cache[k]

        skipped = 0
        processed_this_run = 0
        last_processed_pos = -10
        t_start = time.perf_counter()

        for pos, frame_path in enumerate(frame_files):
            idx = pos + 1
            out_path = final_results_dir / frame_path.name

            # 帧级断点续跑：已存在且字节数正常则直接跳过
            if out_path.exists() and out_path.stat().st_size > 1024:
                skipped += 1
                if skipped == 1 or skipped % 100 == 0 or idx == total:
                    if frame_cb:
                        frame_cb(idx, total, 0, 0.0, out_path)
                continue

            if stop_event and stop_event.is_set():
                if log_cb:
                    log_cb(f"已在第 {idx - 1}/{total} 帧处安全暂停并保存断点进度。")
                return idx - 1, True

            if skipped > 0 and processed_this_run == 0 and log_cb:
                log_cb(f"断点续跑生效：已自动跳过前 {skipped} 帧已完成画面，从 {frame_path.name} 继续修复！")

            cur = _get(pos)
            if cur is None:
                raise RuntimeError(f"无法读取原始帧文件：{frame_path}")

            t_f0 = time.perf_counter()

            # 1) 多帧融合（运动补偿去噪/稳定细节）
            src = cur
            if temporal_stabilize:
                neighbors = []
                for off in range(-TEMPORAL_RADIUS, TEMPORAL_RADIUS + 1):
                    if off == 0:
                        continue
                    nb = _get(pos + off)
                    if nb is not None:
                        neighbors.append((off, nb))
                try:
                    src, _ = self.fuser.fuse(cur, neighbors)
                except Exception:
                    src = cur

            # 静止字幕/台标：在更长时间窗口内对文字像素取中值，抵消压缩噪声
            text_mask = None
            if text_enhance:
                try:
                    text_mask = self.text_detector.detect_mask(cur)
                    if text_mask.any():
                        long_nbs = [_get(pos + off) for off in range(-TEXT_RADIUS, TEXT_RADIUS + 1) if off != 0]
                        src = accumulate_static_text(src, [n for n in long_nbs if n is not None], text_mask)
                except Exception:
                    text_mask = None

            # 人脸跟踪必须连续，出现跳帧（断点续跑/暂停）时重置
            if pos != last_processed_pos + 1:
                self.face_smoother.reset()

            # 2) 超分 + 人脸 + 文字
            restored_img, faces_cnt = self.restore_single_frame(
                img_bgr=src,
                fidelity_weight=fidelity_weight,
                face_upsample=face_upsample,
                temporal_stabilize=temporal_stabilize,
                text_enhance=text_enhance,
                text_mask=text_mask,
                restore_faces=restore_faces,
            )
            last_processed_pos = pos

            # 3) 一次性缩放到目标规格
            if target_scale:
                h0, w0 = cur.shape[:2]
                tw, th = _even(w0 * target_scale), _even(h0 * target_scale)
                if (tw, th) != (restored_img.shape[1], restored_img.shape[0]):
                    ratio = tw / restored_img.shape[1]
                    interp = cv2.INTER_AREA if ratio < 0.6 else cv2.INTER_LANCZOS4
                    restored_img = cv2.resize(restored_img, (tw, th), interpolation=interp)

            imwrite_unicode_atomic(restored_img, out_path, png_compression=1)
            processed_this_run += 1
            _evict(pos - max(TEMPORAL_RADIUS, TEXT_RADIUS if text_enhance else 0) - 1)

            if self.device.type == "cuda" and processed_this_run % 25 == 0:
                torch.cuda.empty_cache()

            elapsed_run = max(time.perf_counter() - t_start, 1e-3)
            fps_speed = round(processed_this_run / elapsed_run, 2)
            frame_sec = time.perf_counter() - t_f0

            if frame_cb:
                frame_cb(idx, total, faces_cnt, fps_speed, out_path)

            if log_cb and (processed_this_run == 1 or idx % 10 == 0 or idx == total):
                face_tip = f"检测到 {faces_cnt} 张人脸并精修融合" if faces_cnt > 0 else "0 人脸（已执行全景背景超分防黑底）"
                log_cb(
                    f"[{idx}/{total}] {frame_path.name} 完成 ({frame_sec:.2f}s/帧, 均速 {fps_speed:.2f} fps) — {face_tip}"
                )

            if stop_event and stop_event.is_set():
                if log_cb:
                    log_cb(f"收到停止指令：当前帧 {frame_path.name} 已完整落盘，安全暂停于 {idx}/{total} 帧。")
                return idx, True

        return total, False


# 全局推理引擎单例
restore_engine = VideoRestoreEngine()
