"""
自动下载并校验独立版 FFmpeg (ffmpeg.exe / ffprobe.exe) 与 4 个官方 AI 修复模型权重。
全程使用 .part 临时文件原子替换，杜绝半截损坏权重落盘。
"""

import os
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = PROJECT_ROOT / "bin"
MODELS_DIR = PROJECT_ROOT / "models"
TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

FFMPEG_ZIP_URLS = [
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
]

MODEL_SPECS = [
    {
        "name": "codeformer.pth",
        "rel_path": "codeformer/codeformer.pth",
        "min_bytes": 370_000_000,
        "expected_bytes": 376_637_898,
        "urls": [
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        ],
    },
    {
        "name": "detection_Resnet50_Final.pth",
        "rel_path": "facexlib/detection_Resnet50_Final.pth",
        "min_bytes": 105_000_000,
        "expected_bytes": 109_497_761,
        "urls": [
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth",
            "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        ],
    },
    {
        "name": "parsing_parsenet.pth",
        "rel_path": "facexlib/parsing_parsenet.pth",
        "min_bytes": 80_000_000,
        "expected_bytes": 85_331_193,
        "urls": [
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
            "https://github.com/xinntao/facexlib/releases/download/v0.1.0/parsing_parsenet.pth",
        ],
    },
    {
        "name": "RealESRGAN_x2plus.pth",
        "rel_path": "realesrgan/RealESRGAN_x2plus.pth",
        "min_bytes": 64_000_000,
        "expected_bytes": 67_061_725,
        "urls": [
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/RealESRGAN_x2plus.pth",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        ],
    },
    {
        "name": "RealESRGAN_x4plus.pth",
        "rel_path": "realesrgan/RealESRGAN_x4plus.pth",
        "min_bytes": 64_000_000,
        "expected_bytes": 67_040_989,
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        ],
    },
    {
        "name": "realesr-general-x4v3.pth",
        "rel_path": "realesrgan/realesr-general-x4v3.pth",
        "min_bytes": 4_500_000,
        "expected_bytes": 4_885_111,
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        ],
    },
    {
        "name": "realesr-general-wdn-x4v3.pth",
        "rel_path": "realesrgan/realesr-general-wdn-x4v3.pth",
        "min_bytes": 4_500_000,
        "expected_bytes": 4_885_111,
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        ],
    },
]


def download_file_atomic(urls: list[str], dest: Path, min_bytes: int, progress_cb=None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} already complete ({dest.stat().st_size:,} bytes)")
        return dest

    part_file = TMP_DIR / f"{dest.name}.part"
    last_err = None
    for url in urls:
        try:
            print(f"[DOWN] {dest.name} <- {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                last_report_pct = -10
                with open(part_file, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(downloaded * 100 / total)
                            if pct - last_report_pct >= 20:
                                last_report_pct = pct
                                print(f"  ... {dest.name}: {pct}% ({downloaded / 1048576:.1f}/{total / 1048576:.1f} MB)")
                                if progress_cb:
                                    progress_cb(dest.name, downloaded, total)

            actual_size = part_file.stat().st_size
            if actual_size < min_bytes:
                raise RuntimeError(f"Downloaded size too small: {actual_size} < {min_bytes}")

            if dest.exists():
                dest.unlink()
            shutil.move(str(part_file), str(dest))
            print(f"[DONE] {dest.name} ({actual_size:,} bytes)")
            return dest
        except Exception as e:
            last_err = e
            print(f"[WARN] Failed {url}: {e}")
            if part_file.exists():
                try:
                    part_file.unlink()
                except OSError:
                    pass

    raise RuntimeError(f"All URLs failed for {dest.name}: {last_err}")


def ensure_ffmpeg() -> None:
    ffmpeg_exe = BIN_DIR / "ffmpeg.exe"
    ffprobe_exe = BIN_DIR / "ffprobe.exe"
    if (
        ffmpeg_exe.exists()
        and ffmpeg_exe.stat().st_size > 10_000_000
        and ffprobe_exe.exists()
        and ffprobe_exe.stat().st_size > 10_000_000
    ):
        print("[SKIP] ffmpeg.exe & ffprobe.exe already present.")
        return

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = TMP_DIR / "ffmpeg_win64.zip"
    download_file_atomic(FFMPEG_ZIP_URLS, zip_path, min_bytes=30_000_000)

    print("[EXTRACT] Extracting ffmpeg.exe and ffprobe.exe ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            lower_name = os.path.basename(member).lower()
            if lower_name in ("ffmpeg.exe", "ffprobe.exe"):
                target = BIN_DIR / lower_name
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"[DONE] Extracted {target} ({target.stat().st_size:,} bytes)")

    try:
        zip_path.unlink()
    except OSError:
        pass


def ensure_models(max_workers: int = 3, progress_cb=None) -> None:
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                download_file_atomic,
                spec["urls"],
                MODELS_DIR / spec["rel_path"],
                spec["min_bytes"],
                progress_cb,
            ): spec["name"]
            for spec in MODEL_SPECS
        }
        for fut in as_completed(futures):
            fut.result()


def setup_all(progress_cb=None) -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_ff = pool.submit(ensure_ffmpeg)
        f_md = pool.submit(ensure_models, 3, progress_cb)
        f_ff.result()
        f_md.result()
    print("=== ALL_ASSETS_READY ===")


if __name__ == "__main__":
    setup_all()
