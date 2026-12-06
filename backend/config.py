"""
全局配置、目录规范、模型完整性阈值与显卡自适应安全参数。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 优先托管现有的 HBuilderX 工程目录 video-restorer-user，兼容 frontend 目录
_HBX_DIR = PROJECT_ROOT / "video-restorer-user"
_ALT_FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIR = _HBX_DIR if _HBX_DIR.exists() else _ALT_FRONTEND_DIR

BIN_DIR = PROJECT_ROOT / "bin"
FFMPEG_EXE = BIN_DIR / "ffmpeg.exe"
FFPROBE_EXE = BIN_DIR / "ffprobe.exe"

MODELS_DIR = PROJECT_ROOT / "models"
CODEFORMER_MODEL_PATH = MODELS_DIR / "codeformer" / "codeformer.pth"
FACEXLIB_DIR = MODELS_DIR / "facexlib"
RETINAFACE_MODEL_PATH = FACEXLIB_DIR / "detection_Resnet50_Final.pth"
PARSENET_MODEL_PATH = FACEXLIB_DIR / "parsing_parsenet.pth"
REALESRGAN_MODEL_PATH = MODELS_DIR / "realesrgan" / "RealESRGAN_x2plus.pth"  # 旧版 2 倍模型（已不再默认使用）
REALESRGAN_X4PLUS_PATH = MODELS_DIR / "realesrgan" / "RealESRGAN_x4plus.pth"
REALESRGAN_GENERAL_PATH = MODELS_DIR / "realesrgan" / "realesr-general-x4v3.pth"
REALESRGAN_GENERAL_WDN_PATH = MODELS_DIR / "realesrgan" / "realesr-general-wdn-x4v3.pth"

WORKSPACE_DIR = PROJECT_ROOT / "workspace"
CACHE_DIR = PROJECT_ROOT / ".cache"

# 将 Torch / HuggingFace 缓存统一约束在项目盘，防止撑爆 C 盘
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))

HOST = "127.0.0.1"
PORT = 8765

# 4 个核心模型权重的完整性校验表（防止半截损坏文件导致静默黑屏或崩溃）
REQUIRED_MODELS: list[dict[str, Any]] = [
    {
        "key": "codeformer",
        "name": "codeformer.pth",
        "desc": "CodeFormer 人脸纹理修复主模型",
        "path": CODEFORMER_MODEL_PATH,
        "min_bytes": 370_000_000,
    },
    {
        "key": "retinaface",
        "name": "detection_Resnet50_Final.pth",
        "desc": "RetinaFace 高精度五官检测权重",
        "path": RETINAFACE_MODEL_PATH,
        "min_bytes": 105_000_000,
    },
    {
        "key": "parsenet",
        "name": "parsing_parsenet.pth",
        "desc": "ParseNet 人脸软蒙版边缘融合权重",
        "path": PARSENET_MODEL_PATH,
        "min_bytes": 80_000_000,
    },
    {
        "key": "realesrgan_general",
        "name": "realesr-general-x4v3.pth",
        "desc": "Real-ESRGAN 通用 4 倍超分（标准模式，速度快）",
        "path": REALESRGAN_GENERAL_PATH,
        "min_bytes": 4_500_000,
    },
    {
        "key": "realesrgan_general_wdn",
        "name": "realesr-general-wdn-x4v3.pth",
        "desc": "Real-ESRGAN 通用 4 倍超分（弱降噪权重，用于降噪强度调节）",
        "path": REALESRGAN_GENERAL_WDN_PATH,
        "min_bytes": 4_500_000,
    },
    {
        "key": "realesrgan_x4plus",
        "name": "RealESRGAN_x4plus.pth",
        "desc": "Real-ESRGAN x4plus 高质量 4 倍超分（慢速高质量模式）",
        "path": REALESRGAN_X4PLUS_PATH,
        "min_bytes": 64_000_000,
    },
]

# 默认降噪强度：时序融合已先去掉大部分压缩噪声，这里取中间值保留纹理
DEFAULT_DENOISE_STRENGTH = 0.5

# GTX 16 系显卡（TU116/TU117）在 FP16 半精度下运行 Real-ESRGAN 易溢出 NaN 产生纯黑图，必须禁用 half
NO_HALF_GPU_KEYWORDS = ("1650", "1660", "1630", "1050", "1060", "1070", "1080", "p100", "mx")


def resolve_binary(preferred: Path, fallback_name: str) -> Path | None:
    """优先使用项目 bin/ 目录下的独立工具，若不存在则回退查找系统 PATH。"""
    if preferred.exists() and preferred.stat().st_size > 1_000_000:
        return preferred
    which_hit = shutil.which(fallback_name)
    return Path(which_hit) if which_hit else None


def check_models_status() -> tuple[bool, list[dict[str, Any]]]:
    """检查 4 个本地权重是否存在且字节数达标。"""
    missing: list[dict[str, Any]] = []
    for spec in REQUIRED_MODELS:
        p: Path = spec["path"]
        exists = p.exists()
        size = p.stat().st_size if exists else 0
        if (not exists) or size < spec["min_bytes"]:
            missing.append(
                {
                    "name": spec["name"],
                    "desc": spec["desc"],
                    "path": str(p),
                    "exists": exists,
                    "current_mb": round(size / 1048576, 1),
                    "required_mb": round(spec["min_bytes"] / 1048576, 1),
                }
            )
    return len(missing) == 0, missing


def detect_hardware_profile() -> dict[str, Any]:
    """
    自动探测本机 GPU / 显存容量，并生成适配当前显卡的安全推理参数：
    - GTX 1650 (4GB): 自动锁定 use_half=False（防 FP16 NaN 黑屏）+ bg_tile=128
    - RTX 6~8GB: use_half=True + bg_tile=256
    - RTX >=10GB: use_half=True + bg_tile=400
    - CPU 兜底: use_half=False + bg_tile=128
    """
    cuda_available = False
    gpu_name = "CPU 模式（未检测到可用 CUDA 显卡）"
    vram_gb = 0.0
    use_half = False
    recommended_tile = 128
    precision_note = "CPU FP32 全精度"

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            lower_name = gpu_name.lower()

            is_no_half_gpu = any(k in lower_name for k in NO_HALF_GPU_KEYWORDS)
            if is_no_half_gpu:
                use_half = False
                precision_note = "已针对 GTX 16/10 系自动启用 FP32 防黑屏保护"
            else:
                use_half = True
                precision_note = "已启用 FP16 Tensor 半精度加速"

            if vram_gb <= 4.5:
                recommended_tile = 128
            elif vram_gb <= 8.5:
                recommended_tile = 256
            else:
                recommended_tile = 400
    except Exception as exc:
        precision_note = f"PyTorch 检测异常: {exc}"

    disk_usage = shutil.disk_usage(PROJECT_ROOT.anchor or str(PROJECT_ROOT))
    free_disk_gb = round(disk_usage.free / (1024**3), 1)

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "use_half": use_half,
        "recommended_tile": recommended_tile,
        "precision_note": precision_note,
        "free_disk_gb": free_disk_gb,
        "workspace_drive": PROJECT_ROOT.drive or str(PROJECT_ROOT),
    }
