from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from qingying.media import _no_window, find_ffmpeg, find_ffprobe
from qingying.paths import app_root, model_dir


@dataclass(frozen=True)
class EnginePaths:
    python: str
    codeformer: str | None
    ffmpeg: str | None
    ffprobe: str | None
    model_dir: str


def codeformer_root() -> str | None:
    env = os.environ.get("QINGYING_CODEFORMER")
    if env and Path(env, "basicsr").is_dir():
        return str(Path(env))
    bundled = app_root() / "third_party" / "CodeFormer"
    if (bundled / "basicsr").is_dir():
        return str(bundled)
    return None


def infer_python() -> str:
    env = os.environ.get("QINGYING_PYTHON")
    if env and Path(env).exists():
        return env
    bundled = app_root() / "venv-infer" / "Scripts" / "python.exe"
    if bundled.exists() or getattr(sys, "frozen", False):
        return str(bundled)
    return sys.executable


def infer_ready() -> bool:
    env = os.environ.get("QINGYING_PYTHON")
    if env and Path(env).is_file():
        return True
    return (app_root() / "venv-infer" / "Scripts" / "python.exe").is_file()


def locate_engine() -> EnginePaths:
    return EnginePaths(
        python=infer_python(),
        codeformer=codeformer_root(),
        ffmpeg=find_ffmpeg(),
        ffprobe=find_ffprobe(),
        model_dir=str(model_dir(create=True)),
    )


def python_env(codeformer: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    if codeformer:
        previous = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = codeformer + (os.pathsep + previous if previous else "")
    return env


def engine_status(paths: EnginePaths, timeout: int = 180) -> tuple[bool, str]:
    if not paths.codeformer:
        return False, "没有找到 CodeFormer 源码。"
    if not Path(paths.python).exists():
        return False, "没有找到推理用的 Python。"
    script = "import torch\nimport facelib\nimport basicsr.archs.codeformer_arch\nprint('ok')\n"
    try:
        proc = subprocess.run(
            [paths.python, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            env=python_env(paths.codeformer),
            cwd=paths.codeformer,
            creationflags=_no_window(),
        )
    except subprocess.TimeoutExpired:
        return False, "检查推理环境超时。PyTorch 第一次导入会比较久，可以再试一次。"
    except OSError as exc:
        return False, f"无法启动推理 Python：{exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        return False, "推理环境还不能修脸。请按 README 安装 Python 3.10 的推理环境。\n" + tail
    return True, "推理环境可用。"
