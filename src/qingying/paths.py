from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    here = Path(__file__).resolve()
    candidate = here.parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


def work_root() -> Path:
    local = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "QingYing" / "jobs"
    if str(local).isascii():
        local.mkdir(parents=True, exist_ok=True)
        return local
    for letter in "CDEF":
        drive = Path(f"{letter}:/")
        if not drive.exists():
            continue
        fallback = Path(f"{letter}:/QingYingWork/jobs")
        if str(fallback).isascii():
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
    local.mkdir(parents=True, exist_ok=True)
    return local


def model_dir(create: bool = False) -> Path:
    env = os.environ.get("QINGYING_MODELS")
    if env:
        path = Path(env)
    else:
        bundled = app_root() / "models"
        local = Path(os.environ.get("LOCALAPPDATA", str(app_root()))) / "QingYing" / "models"
        path = bundled if (bundled / "codeformer.pth").exists() else local
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def job_folder(identity: str) -> Path:
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12]
    folder = work_root() / digest
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned[:40] or "image"


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"同名成品太多，请换一个输出文件夹：{path.name}")


def _has_frames(work: Path) -> bool:
    frames = work / "frames"
    if not frames.is_dir():
        return False
    return any(frames.iterdir())


def _clear_outputs(work: Path) -> None:
    for name in ("frames", "restored", "audio.wav", "extract.done"):
        target = work / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


def prepare_job_dir(work: Path, signature: str, restart: bool) -> str:
    """Return resume, fresh, reset, or restart. Only deletes this job folder's outputs."""
    work.mkdir(parents=True, exist_ok=True)
    meta = work / "signature.txt"
    if restart:
        _clear_outputs(work)
        meta.write_text(signature, encoding="utf-8")
        return "restart"
    previous = meta.read_text(encoding="utf-8").strip() if meta.exists() else ""
    if previous == signature and _has_frames(work):
        return "resume"
    if previous and previous != signature:
        _clear_outputs(work)
        meta.write_text(signature, encoding="utf-8")
        return "reset"
    if not previous and _has_frames(work):
        _clear_outputs(work)
        meta.write_text(signature, encoding="utf-8")
        return "reset"
    meta.write_text(signature, encoding="utf-8")
    return "fresh"
