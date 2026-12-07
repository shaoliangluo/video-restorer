from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    gpu_name: str
    vram_total_mb: int | None
    vram_used_mb: int | None
    ram_total_mb: int | None
    ram_used_mb: int | None
    tile: int
    detector: str
    half: bool
    summary: str

    @staticmethod
    def unknown() -> "Hardware":
        return from_specs("", None, None, None, None)


def tile_for(vram_mb: int | None) -> int:
    if vram_mb is None or vram_mb <= 5120:
        return 128
    if vram_mb <= 7168:
        return 192
    if vram_mb <= 10240:
        return 256
    return 400


def detector_for(vram_mb: int | None) -> str:
    if vram_mb is None or vram_mb <= 6144:
        return "retinaface_mobile0.25"
    return "retinaface_resnet50"


def from_specs(
    gpu_name: str,
    vram_total_mb: int | None,
    vram_used_mb: int | None,
    ram_total_mb: int | None,
    ram_used_mb: int | None,
) -> Hardware:
    tile = tile_for(vram_total_mb)
    detector = detector_for(vram_total_mb)
    half = vram_total_mb is not None
    face = "轻量档" if detector.endswith("0.25") else "标准档"
    if vram_total_mb is None:
        summary = (
            f"还没有读到独立显卡。放大时按 {tile} 像素的小块处理，优先保证能跑完。"
            "没有独显时修脸和放大会非常慢。"
        )
    else:
        name = gpu_name or "独立显卡"
        summary = (
            f"检测到 {name}，显存 {vram_total_mb} MB。"
            f"放大时按 {tile} 像素分块，减轻显存中途不足。人脸检测用{face}。"
        )
    return Hardware(
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_used_mb=vram_used_mb,
        ram_total_mb=ram_total_mb,
        ram_used_mb=ram_used_mb,
        tile=tile,
        detector=detector,
        half=half,
        summary=summary,
    )


def _ram() -> tuple[int | None, int | None]:
    if os_name() != "nt":
        return None, None
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    total = int(status.ullTotalPhys // (1024 * 1024))
    avail = int(status.ullAvailPhys // (1024 * 1024))
    return total, total - avail


def os_name() -> str:
    import os

    return os.name


def _nvidia() -> tuple[str, int | None, int | None]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
            creationflags=_no_window(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return "", None, None
    if proc.returncode != 0 or not proc.stdout.strip():
        return "", None, None
    line = proc.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
        return "", None, None
    try:
        total = int(float(parts[1]))
        used = int(float(parts[2]))
    except ValueError:
        return parts[0], None, None
    return parts[0], total, used


def _no_window() -> int:
    import os

    if os.name != "nt":
        return 0
    return subprocess.CREATE_NO_WINDOW


def detect() -> Hardware:
    name, total, used = _nvidia()
    ram_total, ram_used = _ram()
    return from_specs(name, total, used, ram_total, ram_used)


def sample_memory() -> tuple[int | None, int | None, int | None, int | None]:
    _name, total, used = _nvidia()
    ram_total, ram_used = _ram()
    return used, total, ram_used, ram_total
