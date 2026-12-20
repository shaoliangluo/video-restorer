"""逐帧修复。输入必须已经清理过：先修脸，再放大。"""

from __future__ import annotations

import json
import shutil
import sys
import traceback
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def emit(payload: dict) -> None:
    print("QY " + json.dumps(payload, ensure_ascii=False), flush=True)


def main(job_path: str) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        restorer = Restorer(job)
        restorer.load()
        return restorer.run()
    except Exception as exc:  # noqa: BLE001 - report any load failure to the UI
        emit({"event": "error", "message": str(exc)})
        traceback.print_exc()
        return 1


class Restorer:
    def __init__(self, job: dict):
        self.job = job
        self.tile = int(job.get("tile") or 128)
        self.half = bool(job.get("half", True))
        self.upscale = max(1, int(job.get("upscale") or 1))
        self.fidelity = float(job.get("fidelity") or 0.7)
        self.restore_faces = bool(job.get("restore_faces", True))
        self.device = None
        self.net = None
        self.helper = None
        self.upsampler = None
        self.use_parse = True

    def load(self) -> None:
        if not self.restore_faces and self.upscale <= 1:
            emit({"event": "log", "message": "不修脸，也不放大。画面保持补光和清理后的样子。"})
            return
        root = self.job.get("codeformer_root") or ""
        if not root or not Path(root).is_dir():
            raise RuntimeError("没有找到 CodeFormer 源码，无法继续。")
        if root not in sys.path:
            sys.path.insert(0, root)
        model_dir = Path(self.job["model_dir"])
        face_path = model_dir / "codeformer.pth"
        if self.restore_faces and not face_path.is_file():
            raise RuntimeError(f"缺少人脸模型：{face_path}")
        if self.upscale > 1 and not (model_dir / "RealESRGAN_x2plus.pth").is_file():
            raise RuntimeError(f"缺少放大模型：{model_dir / 'RealESRGAN_x2plus.pth'}")
        if self.restore_faces:
            _install_local_weights(model_dir, root)

        import torch

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            self.half = False
        if self.restore_faces:
            from basicsr.utils.registry import ARCH_REGISTRY
            import basicsr.archs.codeformer_arch  # noqa: F401  registers CodeFormer

            net = ARCH_REGISTRY.get("CodeFormer")(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=["32", "64", "128", "256"],
            ).to(self.device)
            checkpoint = torch.load(str(face_path), map_location="cpu")
            weights = checkpoint["params_ema"] if isinstance(checkpoint, dict) and "params_ema" in checkpoint else checkpoint
            net.load_state_dict(weights, strict=True)
            net.eval()
            self.net = net
            self.helper = self._make_helper()
        if self.upscale > 1:
            self._load_upsampler()
        where = "显卡" if self.device.type == "cuda" else "处理器"
        if self.restore_faces and self.upscale > 1:
            doing = "先修脸，再放大。"
        elif self.restore_faces:
            doing = "只修脸，不放大。"
        else:
            doing = "不修脸，只放大补光后的画面。"
        emit({"event": "log", "message": f"模型已载入，使用{where}。{doing}"})

    def run(self) -> int:
        frames = _frames(Path(self.job["frames_dir"]))
        restored = Path(self.job["restored_dir"])
        restored.mkdir(parents=True, exist_ok=True)
        total = len(frames)
        if total == 0:
            emit({"event": "error", "message": "没有可修复的画面。"})
            return 1
        fallbacks = 0
        for index, frame in enumerate(frames):
            dest = restored / frame.name
            if dest.is_file() and dest.stat().st_size > 0:
                self._progress(index + 1, total, skipped=True, restored=dest, source=frame)
                continue
            image = _imread(frame)
            if image is None:
                fallbacks += 1
                shutil.copyfile(frame, dest)
                emit({"event": "log", "message": f"读不到第 {index + 1} 帧，已用清理后的画面顶上。"})
                self._progress(index + 1, total, skipped=False, restored=dest, source=frame)
                continue
            try:
                result = self.restore(image)
                _imwrite(dest, result)
            except RuntimeError as exc:
                if "显存" not in str(exc):
                    raise
                fallbacks += 1
                shutil.copyfile(frame, dest)
                emit({"event": "log", "message": f"第 {index + 1} 帧显存不足，这一帧保留清理后的画面。"})
            self._progress(index + 1, total, skipped=False, restored=dest, source=frame)
        if fallbacks == total:
            emit({"event": "error", "message": "每一帧都失败了，没有生成修复结果。"})
            return 1
        emit({"event": "done", "frames": total, "fallbacks": fallbacks})
        return 0

    def restore(self, image):
        import torch

        faced = self._restore_faces(image) if self.restore_faces else image
        if self.upscale <= 1 or self.upsampler is None:
            return faced
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self._upscale(faced)

    def _restore_faces(self, image):
        import torch
        from basicsr.utils import img2tensor, tensor2img
        from torchvision.transforms.functional import normalize

        helper = self.helper
        helper.clean_all()
        helper.read_image(image)
        try:
            helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        except TypeError:
            helper.get_face_landmarks_5(only_center_face=False)
        helper.align_warp_face()
        for cropped in helper.cropped_faces:
            tensor = img2tensor(cropped / 255.0, bgr2rgb=True, float32=True)
            normalize(tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            tensor = tensor.unsqueeze(0).to(self.device)
            try:
                with torch.inference_mode():
                    output = self.net(tensor, w=self.fidelity, adain=True)
            except RuntimeError as exc:
                if "memory" not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                raise RuntimeError("显存不足。请关闭其他占用显卡的程序，或选择不放大后再试。") from exc
            if isinstance(output, (tuple, list)):
                output = output[0]
            restored = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
            helper.add_restored_face(restored.astype("uint8"))
        if not helper.cropped_faces:
            return image
        helper.get_inverse_affine(None)
        try:
            return helper.paste_faces_to_input_image(upsample_img=None, draw_box=False)
        except Exception:
            if self.use_parse:
                self.use_parse = False
                self.helper = self._make_helper()
                return self._restore_faces(image)
            raise

    def _upscale(self, image):
        import torch

        # x2plus 每次只做真正的 2 倍。4 倍是连续做两次，中间结果不拿插值冒充。
        passes = 2 if self.upscale >= 4 else 1
        result = image
        for index in range(passes):
            result = self._enhance_once(result)
            if index + 1 < passes:
                torch.cuda.empty_cache()
        return result

    def _enhance_once(self, image):
        import torch

        last_error = None
        for attempt in range(3):
            try:
                enhanced, _mode = self.upsampler.enhance(image, outscale=2)
                return enhanced
            except RuntimeError as exc:
                last_error = exc
                if "memory" not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                if attempt == 2 or (self.tile <= 32 and not self.half):
                    break
                self.tile = max(32, self.tile // 2)
                if attempt == 1:
                    self.half = False
                self._load_upsampler()
                emit({"event": "log", "message": f"显存紧张，放大分块已降到 {self.tile}。"})
        raise RuntimeError("显存不足。请关闭其他占用显卡的程序，或选择不放大后再试。") from last_error

    def _load_upsampler(self) -> None:
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet

        try:
            from realesrgan import RealESRGANer
        except ImportError:
            from basicsr.utils.realesrgan_utils import RealESRGANer

        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        self.upsampler = RealESRGANer(
            scale=2,
            model_path=str(Path(self.job["model_dir"]) / "RealESRGAN_x2plus.pth"),
            model=model,
            tile=self.tile,
            tile_pad=10,
            pre_pad=0,
            half=self.half and torch.cuda.is_available(),
        )

    def _make_helper(self):
        from facelib.utils.face_restoration_helper import FaceRestoreHelper

        kwargs = dict(
            face_size=512,
            crop_ratio=(1, 1),
            det_model=self.job.get("detector") or "retinaface_mobile0.25",
            save_ext="png",
            use_parse=self.use_parse,
            device=self.device,
        )
        try:
            return FaceRestoreHelper(1, **kwargs)
        except TypeError:
            kwargs.pop("device", None)
            return FaceRestoreHelper(1, **kwargs)

    def _progress(self, done: int, total: int, skipped: bool, restored: Path | None = None, source: Path | None = None) -> None:
        vram_used, vram_total, ram_used, ram_total = (None, None, None, None)
        if done == 1 or done == total or done % 5 == 0:
            vram_used, vram_total, ram_used, ram_total = _sample_memory()
        payload = {
            "event": "progress",
            "frame": done,
            "total": total,
            "skipped": skipped,
            "vram_used": vram_used,
            "vram_total": vram_total,
            "ram_used": ram_used,
            "ram_total": ram_total,
        }
        if restored is not None and (done == 1 or done == total or done % 10 == 0):
            payload["preview"] = str(restored)
            payload["source"] = str(source) if source is not None else ""
        emit(payload)
        if done == 1 or done == total or done % 30 == 0:
            emit({"event": "log", "message": f"已处理 {done}/{total} 帧。"})


def _install_local_weights(model_dir: Path, codeformer_root: str) -> None:
    """把已经下好的检测模型放进 facelib 自己的目录，避免它再去连 GitHub。"""
    names = (
        "detection_mobilenet0.25_Final.pth",
        "detection_Resnet50_Final.pth",
        "parsing_parsenet.pth",
    )
    destinations = []
    try:
        import facelib

        destinations.append(Path(facelib.__file__).resolve().parent / "weights")
    except Exception:
        pass
    destinations.append(Path(codeformer_root) / "weights" / "facelib")
    for dest in destinations:
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            src = model_dir / name
            target = dest / name
            if src.is_file() and not (target.is_file() and target.stat().st_size >= src.stat().st_size):
                shutil.copyfile(src, target)


def _sample_memory():
    import subprocess

    vram_used = vram_total = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            used, total = [part.strip() for part in proc.stdout.strip().splitlines()[0].split(",")]
            vram_used, vram_total = int(float(used)), int(float(total))
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    ram_used = ram_total = None
    return vram_used, vram_total, ram_used, ram_total


def _frames(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXT)


def _imread(path: Path):
    import cv2
    import numpy as np

    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: Path, image) -> None:
    import cv2

    suffix = path.suffix.lower() or ".png"
    params = []
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, buf = cv2.imencode(suffix, image, params)
    if not ok:
        raise RuntimeError(f"写不出画面：{path.name}")
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(buf.tobytes())
    partial.replace(path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        emit({"event": "error", "message": "缺少任务文件。"})
        sys.exit(1)
    sys.exit(main(sys.argv[1]))
