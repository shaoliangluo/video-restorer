from __future__ import annotations

import urllib.request
from pathlib import Path

# 国内经常打不开 github.com。先走公开镜像，最后才试官网。
# 镜像只转发公开的发布文件，不要在这些地址后面带账号或令牌。
MIRRORS = (
    "https://gh-proxy.com/",
    "https://ghfast.top/",
    "https://ghproxy.net/",
)
RELEASE = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/"

# 名字、给用户看的说明、小于这个字节数就当成没下完。
MODEL_SPECS = (
    ("codeformer.pth", "人脸模型 codeformer.pth", 300_000_000),
    ("RealESRGAN_x2plus.pth", "放大模型 RealESRGAN_x2plus.pth", 50_000_000),
    ("detection_mobilenet0.25_Final.pth", "轻量人脸检测", 800_000),
    ("detection_Resnet50_Final.pth", "标准人脸检测", 50_000_000),
    ("parsing_parsenet.pth", "人脸边缘模型", 20_000_000),
)


class DownloadError(RuntimeError):
    pass


def source_urls(name: str) -> list[str]:
    official = RELEASE + name
    return [prefix + official for prefix in MIRRORS] + [official]


def required_specs(upscale: int, detector: str, restore_faces: bool = True) -> tuple[tuple[str, str, int], ...]:
    names: set[str] = set()
    if restore_faces:
        names.update({"codeformer.pth", "detection_mobilenet0.25_Final.pth", "parsing_parsenet.pth"})
        if "resnet50" in detector:
            names.add("detection_Resnet50_Final.pth")
    if upscale > 1:
        names.add("RealESRGAN_x2plus.pth")
    return tuple(item for item in MODEL_SPECS if item[0] in names)


def models_ready(
    folder: Path,
    upscale: int,
    detector: str = "retinaface_mobile0.25",
    restore_faces: bool = True,
) -> tuple[bool, str]:
    specs = required_specs(upscale, detector, restore_faces)
    if not specs:
        return True, "这一路只做清理和补光，不需要下载模型。"
    missing = []
    for name, label, minimum in specs:
        if not valid_weight(folder / name, minimum):
            missing.append(label)
    if missing:
        return False, (
            "还缺这些文件：" + "、".join(missing) + "。"
            "点「下载模型」。GitHub 打不开时会自动改走国内镜像。"
            "也可以让朋友用微信或网盘把文件发过来，放进模型目录。"
        )
    return True, "模型文件已就绪。"


def download_models(folder: Path, on_progress=None, on_log=None, fetch=None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fetch = fetch or _fetch
    for name, _label, minimum in MODEL_SPECS:
        target = folder / name
        if valid_weight(target, minimum):
            if on_log:
                on_log(f"{name} 已在，跳过。")
            if on_progress:
                on_progress(name, 1, 1)
            continue
        partial = target.with_suffix(target.suffix + ".part")
        errors: list[str] = []
        saved = False
        for url in source_urls(name):
            host = url.split("/")[2]
            if on_log:
                on_log(f"正在从 {host} 下载 {name}")
            try:
                fetch(url, partial, name, on_progress)
            except DownloadError as exc:
                errors.append(f"{host}：{exc}")
                partial.unlink(missing_ok=True)
                continue
            if valid_weight(partial, minimum):
                partial.replace(target)
                saved = True
                if on_log:
                    on_log(f"{name} 已保存。")
                break
            partial.unlink(missing_ok=True)
            errors.append(f"{host}：文件不完整")
        if not saved:
            detail = "；".join(errors[-3:])
            raise DownloadError(
                f"{name} 没有下载成功。GitHub 和镜像都不通时，"
                f"请让别人把这个文件用网盘发过来，放到 {folder}。{detail}"
            )


def valid_weight(path: Path, minimum: int) -> bool:
    if not path.is_file() or path.stat().st_size < minimum:
        return False
    with path.open("rb") as handle:
        magic = handle.read(2)
    return magic == b"PK" or (len(magic) == 2 and magic[0] == 0x80)


def _fetch(url: str, target: Path, name: str, on_progress) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "QingYing"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            with target.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if on_progress:
                        on_progress(name, done, total)
    except OSError as exc:
        raise DownloadError(str(exc)) from exc
