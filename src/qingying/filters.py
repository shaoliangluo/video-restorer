"""清理滤镜。顺序固定：去隔行，去噪，去方块。放大不在这一步。"""

from __future__ import annotations

from dataclasses import dataclass

# 比 FFmpeg hqdn3d 的默认值轻。默认值会把琴弦、字幕和头发一起抹软。
_VIDEO_DENOISE = {
    "light": "hqdn3d=1.5:1.2:2:1.5",
    "standard": "hqdn3d=2.5:2:4:3",
    "strong": "hqdn3d=5:4:7:5",
}
# 照片没有相邻帧，时间维必须是 0，否则没有意义，也更容易发糊。
_PHOTO_DENOISE = {
    "light": "hqdn3d=0.8:0.6:0:0",
    "standard": "hqdn3d=1.6:1.2:0:0",
    "strong": "hqdn3d=3.2:2.4:0:0",
}
_DEBLOCK = {
    "light": "deblock=filter=weak:block=8",
    "standard": "deblock=filter=weak:block=8",
    "strong": "deblock=filter=strong:block=8",
}


@dataclass(frozen=True)
class Preprocess:
    filters: tuple[str, ...]
    missing: tuple[str, ...]

    def chain(self) -> str | None:
        if not self.filters:
            return None
        return ",".join(self.filters)


def should_deinterlace(mode: str, interlaced: bool | None, kind: str) -> bool:
    if kind != "video":
        return False
    if mode == "on":
        return True
    if mode == "off":
        return False
    return interlaced is True


def build_preprocess(
    kind: str,
    do_deinterlace: bool,
    cleanup: str,
    available: set[str] | None = None,
) -> Preprocess:
    filters: list[str] = []
    missing: list[str] = []
    if do_deinterlace and kind == "video":
        chosen = _deinterlace_filter(available)
        if chosen:
            filters.append(chosen)
        else:
            missing.append("deinterlace")
    if cleanup != "off":
        table = _PHOTO_DENOISE if kind == "photo" else _VIDEO_DENOISE
        if available is not None and "hqdn3d" not in available:
            missing.append("hqdn3d")
        else:
            filters.append(table[cleanup])
        if available is not None and "deblock" not in available:
            missing.append("deblock")
        else:
            filters.append(_DEBLOCK[cleanup])
    return Preprocess(tuple(filters), tuple(missing))


def _deinterlace_filter(available: set[str] | None) -> str | None:
    # send_frame：一场合成一帧，帧数不变，后面的声音才对得上。
    if available is None or "bwdif" in available:
        return "bwdif=mode=send_frame:parity=auto:deint=all"
    if "yadif" in available:
        return "yadif=mode=0:parity=-1:deint=0"
    return None


def output_filters(kind: str, fps_mode: str, output_mode: str) -> str | None:
    parts: list[str] = []
    if kind == "video" and fps_mode == "interp60":
        parts.append("minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    if output_mode == "fit1080":
        parts.append("scale=1920:1080:force_original_aspect_ratio=decrease:flags=lanczos")
        parts.append("pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black")
    elif output_mode == "fit2048":
        parts.append(
            "scale=w='if(gt(iw,ih),min(2048,iw),-2)'"
            ":h='if(gt(iw,ih),-2,min(2048,ih))'"
            ":flags=lanczos"
        )
    if not parts:
        return None
    return ",".join(parts)
