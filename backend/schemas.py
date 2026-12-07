"""
前后端 REST API 请求与响应数据模型（严格对齐 TDD 第 4 节规范）。
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class SystemCheckResponse(BaseModel):
    gpu_name: str
    vram_gb: float
    cuda_available: bool
    use_half: bool
    recommended_tile: int
    precision_note: str
    free_disk_gb: float
    workspace_drive: str
    ffmpeg_ok: bool
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    models_ok: bool
    missing_models: list[dict[str, Any]] = Field(default_factory=list)


class VideoProbeRequest(BaseModel):
    video_path: str = Field(..., description="本地输入视频绝对路径")


class RecommendConfig(BaseModel):
    fidelity_weight: float = 0.80
    fps_mode: Literal["keep", "custom"] = "keep"
    target_fps: float
    output_mode: Literal["1080p_pad", "2k_pad", "4k_pad", "native_2x"] = "1080p_pad"
    bg_tile: int = 128
    deblock: bool = True
    remove_overlay: bool = True
    output_dir: str
    summary_text: str
    estimated_temp_gb: float


class ExistingTaskSummary(BaseModel):
    task_id: str
    stage: str
    status: str
    completed_frames: int
    total_frames: int
    percent: float
    output_dir: str
    fidelity_weight: float
    output_mode: str
    bg_tile: int


class VideoProbeResponse(BaseModel):
    video_path: str
    file_name: str
    file_size_mb: float
    width: int
    height: int
    aspect_ratio: str
    fps: float
    fps_expr: str
    is_vfr: bool
    is_interlaced: bool
    duration: float
    duration_text: str
    total_frames: int
    has_audio: bool
    audio_codec: str | None = None
    media_kind: Literal["video", "photo"] = "video"
    recommend: RecommendConfig
    existing_task_id: str | None = None
    existing_task: ExistingTaskSummary | None = None


class TaskStartRequest(BaseModel):
    video_path: str
    output_dir: str | None = None
    fidelity_weight: float = Field(default=0.80, ge=0.0, le=1.0)
    fps_mode: Literal["keep", "custom"] = "keep"
    target_fps: float | None = Field(default=None, gt=0.0, le=120.0)
    output_mode: Literal["1080p_pad", "2k_pad", "4k_pad", "native_2x"] = "1080p_pad"
    bg_tile: int = Field(default=128, ge=64, le=1024)
    face_upsample: bool = False
    # 清晰度引擎：general_x4v3=标准(快)，x4plus=高质量(约慢 10 倍)
    sr_model: Literal["general_x4v3", "x4plus"] = "general_x4v3"
    # 多帧时序稳定：减少虚影/闪烁，同时对压缩噪声去噪
    temporal_stabilize: bool = True
    # 字幕/文字区域：静止字幕多帧累积 + 单独锐化
    text_enhance: bool = True
    # 超分前去除压缩方块（标清/低码率老视频推荐开启）
    deblock: bool = True
    # 夜间补光：off 关闭，lift 只补光不修脸，lift_face 补光后仍修脸
    fill: Literal["off", "lift", "lift_face"] = "off"
    # 自动识别并抹掉画面顶部的固定台标/水印文字（出版社标识等）
    remove_overlay: bool = True
    # 手动框选台标区域 [x0, y0, x1, y1]（原片像素）；为空则自动识别
    overlay_box: list[int] | None = Field(default=None, min_length=4, max_length=4)
    resume: bool = True


class TaskStopRequest(BaseModel):
    task_id: str


class TaskStatusResponse(BaseModel):
    task_id: str
    video_path: str
    output_dir: str
    output_file: str | None = None
    status: Literal["idle", "running", "stopping", "stopped", "completed", "failed"]
    stage: Literal["precheck", "extract", "inference", "compose", "completed"]
    stage_label: str
    current_frame: int
    total_frames: int
    percent: float
    eta_seconds: int | None = None
    fps_speed: float | None = None
    last_faces_count: int = 0
    preview_url: str | None = None
    preview_frame: int = 0
    error_message: str | None = None
    logs: list[str] = Field(default_factory=list)


class OpenFolderRequest(BaseModel):
    path: str


class CleanWorkspaceRequest(BaseModel):
    task_id: str


class ForensicFacesRequest(BaseModel):
    video_path: str
    output_dir: str | None = None
    # 时间写 16:30、16:30.5 或秒数；end 为空表示到结尾
    start: str = "0"
    end: str = ""
    sensitivity: Literal["standard", "high"] = "standard"
    margin: float = Field(default=0.4, ge=0.1, le=1.0)
    per_track: int = Field(default=5, ge=1, le=20)
    max_total: int = Field(default=60, ge=1, le=300)
    multi_frame: bool = True


class ForensicRegionRequest(BaseModel):
    video_path: str
    output_dir: str | None = None
    center: str
    box: list[float] = Field(min_length=4, max_length=4)
    before: float = Field(default=1.0, ge=0.0, le=10.0)
    after: float = Field(default=1.0, ge=0.0, le=10.0)
    follow: bool = True
    method: Literal["mean", "median"] = "mean"
    glare: bool = True


class ForensicStopRequest(BaseModel):
    job_id: str | None = None
