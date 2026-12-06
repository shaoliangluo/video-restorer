"""
自动下载并校验独立版 FFmpeg (ffmpeg.exe / ffprobe.exe) 与 6 个官方模型权重。
全程使用 .part 临时文件原子替换，杜绝半截损坏文件落盘；
FFmpeg 与模型都固定了版本并校验 SHA-256，内容不一致（下载损坏或被镜像调包）一律丢弃。

国内网络直连 GitHub 很慢时，可设置环境变量 GITHUB_PROXY 为加速前缀（以 / 结尾，多个用英文逗号分隔），
例如：set GITHUB_PROXY=https://ghfast.top/,https://gh-proxy.com/ 。脚本会依次试加速地址，
连不上或速度太慢就自动换下一个，最后回退到官方地址，
由于有 SHA-256 校验，即使加速服务返回了被篡改的文件也会被拒绝。
没有校验和的文件不会使用加速前缀，只从官方地址下载。
"""

import hashlib
import os
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = PROJECT_ROOT / "bin"
MODELS_DIR = PROJECT_ROOT / "models"
TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

# 固定到 gyan.dev 发布的 FFmpeg 稳定版（GitHub Release，官方公布了 SHA-256），
# 固定版本 + 校验和后，才能放心走 GITHUB_PROXY 加速且不怕被调包。
FFMPEG_ZIP_URLS = [
    "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip",
]
FFMPEG_ZIP_SHA256 = "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd"
FFMPEG_ZIP_MIN_BYTES = 100_000_000

MODEL_SPECS = [
    {
        "name": "codeformer.pth",
        "rel_path": "codeformer/codeformer.pth",
        "min_bytes": 370_000_000,
        "expected_bytes": 376_637_898,
        "sha256": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
        "urls": [
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        ],
    },
    {
        "name": "detection_Resnet50_Final.pth",
        "rel_path": "facexlib/detection_Resnet50_Final.pth",
        "min_bytes": 105_000_000,
        "expected_bytes": 109_497_761,
        "sha256": "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d",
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
        "sha256": "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2",
        "urls": [
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
            "https://github.com/xinntao/facexlib/releases/download/v0.1.0/parsing_parsenet.pth",
        ],
    },
    {
        "name": "RealESRGAN_x4plus.pth",
        "rel_path": "realesrgan/RealESRGAN_x4plus.pth",
        "min_bytes": 64_000_000,
        "expected_bytes": 67_040_989,
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        ],
    },
    {
        "name": "realesr-general-x4v3.pth",
        "rel_path": "realesrgan/realesr-general-x4v3.pth",
        "min_bytes": 4_500_000,
        "expected_bytes": 4_885_111,
        "sha256": "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        ],
    },
    {
        "name": "realesr-general-wdn-x4v3.pth",
        "rel_path": "realesrgan/realesr-general-wdn-x4v3.pth",
        "min_bytes": 4_500_000,
        "expected_bytes": 4_885_111,
        "sha256": "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        ],
    },
]


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expand_urls(urls: list[str]) -> list[str]:
    """设置了 GITHUB_PROXY 时，github.com 的下载地址先走加速前缀，失败再回退官方地址。"""
    proxies = [p.strip() for p in os.environ.get("GITHUB_PROXY", "").split(",") if p.strip()]
    if not proxies:
        return list(urls)
    proxies = [p if p.endswith("/") else p + "/" for p in proxies]
    expanded: list[str] = []
    for u in urls:
        if u.startswith("https://github.com/"):
            expanded.extend(p + u for p in proxies)
        expanded.append(u)
    return expanded


def _stream_to_part(url: str, part_file: Path, name: str, is_proxy: bool, progress_cb=None) -> None:
    """下载 url 到 part_file；part_file 已有内容时用 Range 断点续传（服务器不支持则从头来）。"""
    existing = part_file.stat().st_size if part_file.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15 if is_proxy else 60) as resp:
        length = int(resp.headers.get("Content-Length") or 0)
        if existing and getattr(resp, "status", 200) == 206:
            mode, downloaded, total = "ab", existing, existing + length
            print(f"  ... 断点续传 {name} 从 {existing / 1048576:.1f} MB 继续")
        else:
            mode, downloaded, total = "wb", 0, length
        last_report_pct = -10
        started = time.time()
        got = 0
        with open(part_file, mode) as f:
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                got += len(chunk)
                # 加速代理太慢（比直连还慢）就放弃，回退到下一个地址
                elapsed = time.time() - started
                if is_proxy and elapsed >= 15 and got / elapsed < 150_000:
                    raise RuntimeError(f"加速地址太慢（{got / elapsed / 1024:.0f} KB/s），放弃")
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct - last_report_pct >= 20:
                        last_report_pct = pct
                        print(f"  ... {name}: {pct}% ({downloaded / 1048576:.1f}/{total / 1048576:.1f} MB)")
                        if progress_cb:
                            progress_cb(name, downloaded, total)
    if total > 0 and downloaded < total:
        raise RuntimeError(f"连接中断：已下载 {downloaded} / {total} 字节")


def download_file_atomic(
    urls: list[str], dest: Path, min_bytes: int, progress_cb=None, sha256: str | None = None
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} already complete ({dest.stat().st_size:,} bytes)")
        return dest

    part_file = TMP_DIR / f"{dest.name}.part"
    last_err = None
    # 加速前缀只用于有 SHA-256 校验的文件；FFmpeg 等无校验和的文件一律只走官方地址
    for idx, url in enumerate(_expand_urls(urls) if sha256 else list(urls)):
        is_proxy = url not in urls
        # 换了下载源就不沿用上一个源留下的半截文件（第一个源保留，便于重新运行时续传）
        if idx > 0 and part_file.exists():
            try:
                part_file.unlink()
            except OSError:
                pass
        print(f"[DOWN] {dest.name} <- {url}")
        # 直连地址网络抖动时重试并断点续传；加速地址失败直接换下一个
        attempts = 1 if is_proxy else 5
        for attempt in range(1, attempts + 1):
            try:
                _stream_to_part(url, part_file, dest.name, is_proxy, progress_cb)
                actual_size = part_file.stat().st_size
                if actual_size < min_bytes:
                    raise RuntimeError(f"Downloaded size too small: {actual_size} < {min_bytes}")
                if sha256:
                    digest = _sha256_of(part_file)
                    if digest != sha256:
                        part_file.unlink()
                        raise ValueError(f"SHA-256 mismatch for {dest.name}: got {digest}, expected {sha256}")
                if dest.exists():
                    dest.unlink()
                shutil.move(str(part_file), str(dest))
                print(f"[DONE] {dest.name} ({actual_size:,} bytes)")
                return dest
            except ValueError as e:  # 校验失败：内容被调包或损坏，不重试此地址
                last_err = e
                print(f"[WARN] Failed {url}: {e}")
                break
            except Exception as e:
                last_err = e
                print(f"[WARN] Failed {url} (第 {attempt}/{attempts} 次): {e}")
                if attempt < attempts:
                    time.sleep(min(2 * attempt, 8))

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
    download_file_atomic(
        FFMPEG_ZIP_URLS, zip_path, min_bytes=FFMPEG_ZIP_MIN_BYTES, sha256=FFMPEG_ZIP_SHA256
    )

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
                spec.get("sha256"),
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
