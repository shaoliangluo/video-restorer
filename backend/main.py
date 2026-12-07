"""
FastAPI 本地推理与调度服务入口 (main.py)
默认监听 http://127.0.0.1:8765，CORS 仅放行本机页面（兼容 HBuilderX 内置浏览器调试），
同时静态托管 video-restorer-user 前端工程目录。
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

# 确保以任意工作目录启动时均可正确导入 backend 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    FFMPEG_EXE,
    FFPROBE_EXE,
    FRONTEND_DIR,
    HOST,
    PORT,
    WORKSPACE_DIR,
    check_models_status,
    detect_hardware_profile,
    resolve_binary,
)
from backend.schemas import (
    CleanWorkspaceRequest,
    ForensicFacesRequest,
    ForensicRegionRequest,
    ForensicStopRequest,
    OpenFolderRequest,
    SystemCheckResponse,
    TaskStartRequest,
    TaskStatusResponse,
    TaskStopRequest,
    VideoProbeRequest,
    VideoProbeResponse,
)
from backend.services.forensic import forensic_manager, grab_frame_png, parse_time
from backend.services.media_probe import probe_video
from backend.services.task_manager import task_manager

app = FastAPI(
    title="本地 AI 老视频清晰化修复服务",
    version="1.0.0",
    description="CodeFormer + RetinaFace + Real-ESRGAN 本地防踩坑老视频高清修复后端",
)

# 安全：服务只给本机页面用。
# - CORS 只放行 localhost / 127.0.0.1 的页面（任意端口，兼容 HBuilderX 内置浏览器调试），
#   这样用户浏览其他网站时，那些网页的脚本无法调用本机接口去读写本地文件。
# - 校验 Host 头，防止攻击者域名解析到 127.0.0.1 的 DNS 重绑定攻击。
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.get("/api/system/check", response_model=SystemCheckResponse)
def api_system_check() -> SystemCheckResponse:
    hw = detect_hardware_profile()
    ffmpeg_bin = resolve_binary(FFMPEG_EXE, "ffmpeg")
    ffprobe_bin = resolve_binary(FFPROBE_EXE, "ffprobe")
    models_ok, missing = check_models_status()

    return SystemCheckResponse(
        gpu_name=hw["gpu_name"],
        vram_gb=hw["vram_gb"],
        cuda_available=hw["cuda_available"],
        use_half=hw["use_half"],
        recommended_tile=hw["recommended_tile"],
        precision_note=hw["precision_note"],
        free_disk_gb=hw["free_disk_gb"],
        workspace_drive=hw["workspace_drive"],
        ffmpeg_ok=bool(ffmpeg_bin and ffprobe_bin),
        ffmpeg_path=str(ffmpeg_bin) if ffmpeg_bin else None,
        ffprobe_path=str(ffprobe_bin) if ffprobe_bin else None,
        models_ok=models_ok,
        missing_models=missing,
    )


@app.post("/api/system/repair_assets")
def api_repair_assets() -> dict:
    """若缺失 FFmpeg 或模型权重，前端可一键触发后台自动补全与完整性校验。"""
    from backend.setup_assets import setup_all

    try:
        setup_all()
        return {"ok": True, "message": "FFmpeg 与全部 4 个 AI 模型权重已补全并通过校验！"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"自动下载补全失败：{exc}") from exc


@app.post("/api/video/probe", response_model=VideoProbeResponse)
def api_video_probe(req: VideoProbeRequest) -> VideoProbeResponse:
    try:
        return probe_video(req.video_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/task/start", response_model=TaskStatusResponse)
def api_task_start(req: TaskStartRequest) -> TaskStatusResponse:
    if forensic_manager.is_busy():
        raise HTTPException(status_code=409, detail="监控提取任务正在运行，显卡被占用。请等它完成或先停止。")
    try:
        return task_manager.start_task(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/task/stop", response_model=TaskStatusResponse)
def api_task_stop(req: TaskStopRequest) -> TaskStatusResponse:
    try:
        return task_manager.stop_task(req.task_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/task/status", response_model=TaskStatusResponse)
def api_task_status(task_id: str | None = Query(default=None)) -> TaskStatusResponse:
    status = task_manager.get_status(task_id)
    if status is None:
        if task_id:
            raise HTTPException(status_code=404, detail="未找到对应的任务状态。")
        return TaskStatusResponse(
            task_id="",
            video_path="",
            output_dir="",
            status="idle",
            stage="precheck",
            stage_label="还没有任务",
            current_frame=0,
            total_frames=0,
            percent=0,
            logs=[],
        )
    return status


@app.get("/api/task/events")
async def api_task_events(task_id: str = Query(...)) -> StreamingResponse:
    """SSE 实时进度与日志流推送，同时完全兼容 /api/task/status 轮询。"""

    async def _event_gen():
        while True:
            st = task_manager.get_status(task_id)
            if st is None:
                yield f"data: {json.dumps({'error': 'task_not_found'}, ensure_ascii=False)}\n\n"
                break
            payload = st.model_dump()
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if st.status in ("completed", "failed", "stopped"):
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/api/task/preview")
def api_task_preview(task_id: str = Query(...)) -> FileResponse:
    """直接返回 final_results 最新一帧完整融合图，让用户肉眼确认无黑底、不丢背景。"""
    img_path = task_manager.get_latest_preview_file(task_id)
    if img_path is None or not img_path.exists():
        raise HTTPException(status_code=404, detail="暂无可预览的修复帧。")
    return FileResponse(
        path=str(img_path),
        media_type="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/task/input_preview")
def api_task_input_preview(task_id: str = Query(...), frame: int = Query(default=1)) -> FileResponse:
    """返回同帧号的原始未修复帧，支持前端一键按住对比「修复前 vs 修复后」。"""
    in_dir = WORKSPACE_DIR / task_id / "input_frames"
    candidate = in_dir / f"{max(1, frame):06d}.png"
    if not candidate.exists():
        pngs = sorted(in_dir.glob("*.png")) if in_dir.exists() else []
        candidate = pngs[-1] if pngs else candidate
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="暂无对应的原片帧预览。")
    return FileResponse(
        path=str(candidate),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/task/clean_temp")
def api_clean_temp(req: CleanWorkspaceRequest) -> dict:
    try:
        res = task_manager.clean_temp_frames(req.task_id)
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _forensic_call(fn, *args):
    try:
        return fn(*args)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/forensic/faces/start")
def api_forensic_faces_start(req: ForensicFacesRequest) -> dict:
    return _forensic_call(forensic_manager.start_faces, req)


@app.post("/api/forensic/region/start")
def api_forensic_region_start(req: ForensicRegionRequest) -> dict:
    return _forensic_call(forensic_manager.start_region, req)


@app.post("/api/forensic/stop")
def api_forensic_stop(req: ForensicStopRequest) -> dict:
    return forensic_manager.stop(req.job_id) or {"status": "idle"}


@app.get("/api/forensic/status")
def api_forensic_status(job_id: str | None = Query(default=None)) -> dict:
    return forensic_manager.status(job_id) or {"status": "idle", "job_id": "", "results": [], "logs": []}


@app.get("/api/forensic/file")
def api_forensic_file(job_id: str = Query(...), rel: str = Query(...)) -> FileResponse:
    path = _forensic_call(forensic_manager.resolve_file, job_id, rel)
    return FileResponse(path=str(path), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/forensic/frame")
def api_forensic_frame(video_path: str = Query(...), t: str = Query(default="0")) -> Response:
    """区域框选用：返回某个时间点的一帧原图。"""
    cleaned = video_path.strip().strip('"').strip("'")
    if not Path(cleaned).is_file():
        raise HTTPException(status_code=404, detail=f"找不到文件：{cleaned}")
    png = _forensic_call(grab_frame_png, Path(cleaned), parse_time(t, 0.0))
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/system/open_folder")
def api_open_folder(req: OpenFolderRequest) -> dict:
    """调用 Windows 资源管理器打开目录；若传入文件路径则自动高亮选中该成片文件。"""
    cleaned = req.path.strip().strip('"').strip("'")
    target = Path(cleaned)
    if not target.exists():
        # 若输出目录尚未创建，尝试先创建目录再打开
        if not target.suffix:
            target.mkdir(parents=True, exist_ok=True)
        else:
            raise HTTPException(status_code=404, detail=f"路径不存在：{cleaned}")

    if os.name == "nt":
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target.resolve())])
        else:
            os.startfile(str(target.resolve()))
    return {"ok": True, "opened": str(target.resolve())}


def _dialog_stdout(script: str) -> str:
    """文件框跑在子进程里。中文路径必须按 UTF-8 传回来，否则体检会报找不到文件。"""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=env,
    )
    return proc.stdout.strip().strip('"').strip("'")


@app.post("/api/system/select_video")
def api_select_video() -> dict:
    """Web 阶段即可弹出 Windows 原生文件选择框，无需用户手敲路径。"""
    selected = _dialog_stdout(
        "import sys; sys.stdout.reconfigure(encoding='utf-8'); "
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "p = filedialog.askopenfilename(title='选择待修复的旧录像文件', "
        "filetypes=[('视频文件', '*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.mpg *.mpeg *.m4v *.ts *.vob *.rmvb'), ('所有文件', '*.*')]); "
        "sys.stdout.write(p)"
    )
    return {"selected": bool(selected), "path": str(Path(selected)) if selected else ""}


@app.post("/api/system/select_photo")
def api_select_photo() -> dict:
    """弹出照片选择框。照片不走视频的帧率和音轨。"""
    selected = _dialog_stdout(
        "import sys; sys.stdout.reconfigure(encoding='utf-8'); "
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "p = filedialog.askopenfilename(title='选择待修复的旧照片', "
        "filetypes=[('照片', '*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff'), ('所有文件', '*.*')]); "
        "sys.stdout.write(p)"
    )
    return {"selected": bool(selected), "path": str(Path(selected)) if selected else ""}


@app.post("/api/system/select_folder")
def api_select_folder() -> dict:
    """弹出 Windows 原生文件夹选择框用于选择成片输出目录。"""
    selected = _dialog_stdout(
        "import sys; sys.stdout.reconfigure(encoding='utf-8'); "
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "p = filedialog.askdirectory(title='选择修复成片保存目录'); "
        "sys.stdout.write(p)"
    )
    return {"selected": bool(selected), "path": str(Path(selected)) if selected else ""}


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


class NoCacheStaticFiles(StaticFiles):
    """前端页面每次都向本地服务重新取，避免改了界面后浏览器仍显示旧版本。"""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response


if FRONTEND_DIR.exists():
    app.mount("/", NoCacheStaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=HOST, port=PORT, reload=False)
