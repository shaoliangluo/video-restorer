"""
单任务队列与状态机持久化服务 (task_manager.py)
严格管理 5 大流水线阶段：precheck -> extract -> inference -> compose -> completed
实时维护 task_state.json，支持断电/手动停止后的帧级断点续跑。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.config import (
    DEFAULT_DENOISE_STRENGTH,
    FFMPEG_EXE,
    FFPROBE_EXE,
    WORKSPACE_DIR,
    check_models_status,
    detect_hardware_profile,
    resolve_binary,
)
from backend.schemas import TaskStartRequest, TaskStatusResponse
from backend.services.ffmpeg_worker import (
    compose_video,
    deblock_frames,
    extract_still,
    extract_audio,
    extract_frames,
    verify_output_video,
)
from backend.services.media_probe import make_task_id, probe_video
from backend.services.overlay_remove import box_mask, detect_overlay_mask
from backend.services.restore_engine import restore_engine

STAGE_LABELS = {
    "precheck": "阶段 1/5：环境与模型完整性自检",
    "extract": "阶段 2/5：原片音轨提取与无损拆帧",
    "inference": "阶段 3/5：AI 逐帧画质与人脸修复",
    "compose": "阶段 4/5：1080P 等比合成与音画混流",
    "completed": "阶段 5/5：成片校验完成",
}


class TaskRuntime:
    def __init__(self, task_id: str, video_path: str, output_dir: str) -> None:
        self.task_id = task_id
        self.video_path = video_path
        self.output_dir = output_dir
        self.output_file: str | None = None
        self.status: str = "idle"
        self.stage: str = "precheck"
        self.current_frame: int = 0
        self.total_frames: int = 0
        self.percent: float = 0.0
        self.eta_seconds: int | None = None
        self.fps_speed: float | None = None
        self.last_faces_count: int = 0
        self.preview_frame: int = 0
        self.latest_preview_path: Path | None = None
        self.error_message: str | None = None
        self.logs: deque[str] = deque(maxlen=250)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()

    def add_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self.lock:
            self.logs.append(line)


class TaskManager:
    """保证 4GB 低显存机器同一时刻仅运行一个 GPU 推理任务，防止并发爆显存。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, TaskRuntime] = {}
        self._active_task_id: str | None = None
        self._last_task_id: str | None = None

    def _task_dir(self, task_id: str) -> Path:
        return WORKSPACE_DIR / task_id

    def _save_state_file(self, rt: TaskRuntime, extra: dict[str, Any] | None = None) -> None:
        tdir = self._task_dir(rt.task_id)
        tdir.mkdir(parents=True, exist_ok=True)
        state_path = tdir / "task_state.json"

        existing: dict[str, Any] = {}
        if state_path.exists():
            try:
                existing = json.loads(state_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}

        payload = {
            **existing,
            "task_id": rt.task_id,
            "video_path": rt.video_path,
            "output_dir": rt.output_dir,
            "output_file": rt.output_file,
            "status": rt.status,
            "stage": rt.stage,
            "current_frame": rt.current_frame,
            "total_frames": rt.total_frames,
            "percent": round(rt.percent, 2),
            "preview_frame": rt.preview_frame,
            "error_message": rt.error_message,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "recent_logs": list(rt.logs)[-60:],
        }
        if extra:
            payload.update(extra)

        tmp_state = tdir / "task_state.json.tmp"
        tmp_state.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_state.replace(state_path)

    def _load_runtime_from_disk(self, task_id: str) -> TaskRuntime | None:
        state_path = self._task_dir(task_id) / "task_state.json"
        if not state_path.exists():
            return None
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            rt = TaskRuntime(
                task_id=task_id,
                video_path=data.get("video_path", ""),
                output_dir=data.get("output_dir", ""),
            )
            rt.output_file = data.get("output_file")
            raw_status = data.get("status", "stopped")
            # 进程重启后若原状态是 running/stopping，自动修正为 stopped 可续跑态
            rt.status = "stopped" if raw_status in ("running", "stopping") else raw_status
            rt.stage = data.get("stage", "inference")
            rt.current_frame = int(data.get("current_frame") or 0)
            rt.total_frames = int(data.get("total_frames") or 0)
            rt.percent = float(data.get("percent") or 0.0)
            rt.preview_frame = int(data.get("preview_frame") or 0)
            rt.error_message = data.get("error_message")
            for lg in data.get("recent_logs", []):
                rt.logs.append(lg)

            final_dir = self._task_dir(task_id) / "final_results"
            if final_dir.exists():
                pngs = sorted(f for f in final_dir.glob("*.png") if f.stat().st_size > 0)
                if pngs:
                    rt.latest_preview_path = pngs[-1]
                    if rt.preview_frame == 0:
                        rt.preview_frame = len(pngs)
            return rt
        except Exception:
            return None

    def start_task(self, req: TaskStartRequest) -> TaskStatusResponse:
        cleaned_video = req.video_path.strip().strip('"').strip("'")
        video_path = Path(cleaned_video)
        if not video_path.exists() or not video_path.is_file():
            raise FileNotFoundError(f"找不到输入视频文件：{cleaned_video}")

        with self._lock:
            if self._active_task_id:
                active_rt = self._tasks.get(self._active_task_id)
                if active_rt and active_rt.status in ("running", "stopping") and active_rt.thread and active_rt.thread.is_alive():
                    raise RuntimeError(f"当前已有正在运行的修复任务 ({active_rt.task_id})，请等待完成或先点击停止。")

            task_id = make_task_id(str(video_path))
            output_dir = (
                req.output_dir.strip().strip('"')
                if req.output_dir and req.output_dir.strip()
                else str(video_path.parent / "restored_output")
            )

            tdir = self._task_dir(task_id)
            if not req.resume and tdir.exists():
                # 用户明确选择“重新开始（不续跑）”时清空旧工作区
                shutil.rmtree(tdir, ignore_errors=True)

            rt = TaskRuntime(task_id=task_id, video_path=str(video_path.resolve()), output_dir=output_dir)
            rt.status = "running"
            rt.stage = "precheck"
            rt.stop_event.clear()

            params_dict = {
                "output_dir": output_dir,
                "fidelity_weight": req.fidelity_weight,
                "fps_mode": req.fps_mode,
                "target_fps": req.target_fps,
                "output_mode": req.output_mode,
                "bg_tile": req.bg_tile,
                "face_upsample": req.face_upsample,
                "sr_model": req.sr_model,
                "temporal_stabilize": req.temporal_stabilize,
                "text_enhance": req.text_enhance,
                "deblock": req.deblock,
                "remove_overlay": req.remove_overlay,
                "overlay_box": req.overlay_box,
                "resume": req.resume,
            }
            self._save_state_file(rt, extra={"params": params_dict})

            worker = threading.Thread(
                target=self._run_pipeline,
                args=(rt, req),
                name=f"restore-{task_id}",
                daemon=True,
            )
            rt.thread = worker
            self._tasks[task_id] = rt
            self._active_task_id = task_id
            self._last_task_id = task_id
            worker.start()

            return self.to_status_response(rt)

    def stop_task(self, task_id: str | None = None) -> TaskStatusResponse:
        with self._lock:
            tid = task_id or self._active_task_id
            if not tid:
                raise ValueError("当前没有正在运行的任务。")
            rt = self._tasks.get(tid) or self._load_runtime_from_disk(tid)
            if not rt:
                raise ValueError(f"未找到任务：{tid}")
            if rt.status == "running":
                rt.status = "stopping"
                rt.stop_event.set()
                rt.add_log("已发出安全停止信号：等待当前帧落盘后保存进度...")
            return self.to_status_response(rt)

    def get_status(self, task_id: str | None = None) -> TaskStatusResponse | None:
        tid = task_id or self._active_task_id or self._last_task_id
        if not tid and WORKSPACE_DIR.exists():
            state_files = sorted(
                WORKSPACE_DIR.glob("*/task_state.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if state_files:
                tid = state_files[0].parent.name
                self._last_task_id = tid
        if not tid:
            return None
        rt = self._tasks.get(tid)
        if rt is None:
            rt = self._load_runtime_from_disk(tid)
            if rt is not None:
                self._tasks[tid] = rt
        if rt is None:
            return None
        return self.to_status_response(rt)

    def get_latest_preview_file(self, task_id: str) -> Path | None:
        rt = self._tasks.get(task_id)
        if rt and rt.latest_preview_path and rt.latest_preview_path.exists():
            return rt.latest_preview_path
        final_dir = self._task_dir(task_id) / "final_results"
        if not final_dir.exists():
            return None
        pngs = sorted(f for f in final_dir.glob("*.png") if f.stat().st_size > 0)
        return pngs[-1] if pngs else None

    def clean_temp_frames(self, task_id: str) -> dict[str, Any]:
        rt = self._tasks.get(task_id)
        if rt and rt.status in ("running", "stopping"):
            raise RuntimeError("任务正在运行中，无法清理临时序列帧。")
        tdir = self._task_dir(task_id)
        if not tdir.exists():
            return {"freed_mb": 0.0}

        freed_bytes = 0
        for sub in ("input_frames", "input_frames_deblock", "final_results"):
            sdir = tdir / sub
            if sdir.exists():
                for f in sdir.rglob("*"):
                    if f.is_file():
                        freed_bytes += f.stat().st_size
                shutil.rmtree(sdir, ignore_errors=True)
        audio_f = tdir / "audio.aac"
        if audio_f.exists():
            freed_bytes += audio_f.stat().st_size
            audio_f.unlink(missing_ok=True)

        return {"freed_mb": round(freed_bytes / 1048576, 1)}

    def to_status_response(self, rt: TaskRuntime) -> TaskStatusResponse:
        preview_url = None
        if rt.latest_preview_path and rt.latest_preview_path.exists():
            preview_url = f"/api/task/preview?task_id={rt.task_id}&frame={rt.preview_frame}"

        return TaskStatusResponse(
            task_id=rt.task_id,
            video_path=rt.video_path,
            output_dir=rt.output_dir,
            output_file=rt.output_file,
            status=rt.status,  # type: ignore[arg-type]
            stage=rt.stage,  # type: ignore[arg-type]
            stage_label=STAGE_LABELS.get(rt.stage, rt.stage),
            current_frame=rt.current_frame,
            total_frames=rt.total_frames,
            percent=round(rt.percent, 1),
            eta_seconds=rt.eta_seconds,
            fps_speed=rt.fps_speed,
            last_faces_count=rt.last_faces_count,
            preview_url=preview_url,
            preview_frame=rt.preview_frame,
            error_message=rt.error_message,
            logs=list(rt.logs),
        )

    def _run_pipeline(self, rt: TaskRuntime, req: TaskStartRequest) -> None:
        tdir = self._task_dir(rt.task_id)
        input_frames_dir = tdir / "input_frames"
        deblock_frames_dir = tdir / "input_frames_deblock"
        final_results_dir = tdir / "final_results"
        audio_path = tdir / "audio.aac"
        ws_output_dir = tdir / "output"
        ws_output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # ================= 阶段 1：precheck =================
            rt.stage = "precheck"
            rt.percent = 1.0
            rt.add_log("开始执行阶段一：环境、FFmpeg 与本地 4 大模型权重完整性校验...")
            self._save_state_file(rt)

            if not resolve_binary(FFMPEG_EXE, "ffmpeg") or not resolve_binary(FFPROBE_EXE, "ffprobe"):
                raise RuntimeError("缺少 bin/ffmpeg.exe 或 bin/ffprobe.exe，请先执行环境补全。")

            models_ok, missing = check_models_status()
            if not models_ok:
                missing_str = "、".join(m["name"] for m in missing)
                raise RuntimeError(f"模型文件不完整或缺失：{missing_str}")

            hw = detect_hardware_profile()
            safe_tile = req.bg_tile
            if hw["cuda_available"] and hw["vram_gb"] <= 4.5 and safe_tile > 256:
                rt.add_log(f"检测到 4GB 显存 ({hw['gpu_name']})，已将分块限制为安全值 tile=192 防爆显存。")
                safe_tile = 192
            rt.add_log(f"硬件自检通过：{hw['gpu_name']} ({hw['vram_gb']} GB) | {hw['precision_note']} | tile={safe_tile}")

            if rt.stop_event.is_set():
                raise InterruptedError("任务在自检后已按指令停止。")

            # ================= 阶段 2：extract =================
            rt.stage = "extract"
            rt.percent = 3.0
            self._save_state_file(rt)

            meta = probe_video(rt.video_path)
            is_still = meta.media_kind == "photo"
            target_fps = 1.0 if is_still else (meta.fps if req.fps_mode == "keep" or not req.target_fps else float(req.target_fps))
            rt.total_frames = meta.total_frames

            rt.add_log(
                f"原片信息：{meta.width}×{meta.height} | {meta.fps} fps | 时长 {meta.duration_text} | "
                f"预估 {meta.total_frames} 帧 | 含音轨={'是' if meta.has_audio else '否'}"
            )

            has_valid_audio = False
            if is_still:
                rt.add_log("照片任务：不抽音轨，不补帧，也不做多帧稳定。")
            elif meta.has_audio:
                has_valid_audio = extract_audio(Path(rt.video_path), audio_path, log_cb=rt.add_log)
            else:
                rt.add_log("原片不含音频流，最终压制将按纯画面无声轨封装。")

            state_file = tdir / "task_state.json"
            saved_state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
            existing_inputs = (
                sorted(f for f in input_frames_dir.glob("*.png") if f.stat().st_size > 0)
                if input_frames_dir.exists()
                else []
            )

            if req.resume and saved_state.get("extract_completed") and saved_state.get("fill", "off") == req.fill and len(existing_inputs) > 0:
                actual_frames = len(existing_inputs)
                rt.add_log(f"复用已有无损拆帧序列：共 {actual_frames} 帧 PNG。")
            else:
                if input_frames_dir.exists():
                    shutil.rmtree(input_frames_dir, ignore_errors=True)
                if deblock_frames_dir.exists():
                    shutil.rmtree(deblock_frames_dir, ignore_errors=True)

                def _on_extract_prog(cur: int, tot: int) -> None:
                    rt.current_frame = cur
                    rt.total_frames = max(tot, cur)
                    rt.percent = 3.0 + min(7.0, (cur / max(tot, 1)) * 7.0)

                if is_still:
                    actual_frames = extract_still(
                        image_path=Path(rt.video_path),
                        frames_dir=input_frames_dir,
                        fill=req.fill,
                        log_cb=rt.add_log,
                    )
                else:
                    actual_frames = extract_frames(
                        video_path=Path(rt.video_path),
                        frames_dir=input_frames_dir,
                        target_fps=target_fps,
                        expected_frames=meta.total_frames,
                        is_interlaced=meta.is_interlaced,
                        fill=req.fill,
                        stop_event=rt.stop_event,
                        progress_cb=_on_extract_prog,
                        log_cb=rt.add_log,
                    )

            rt.total_frames = actual_frames
            rt.current_frame = 0
            rt.percent = 10.0
            self._save_state_file(
                rt,
                extra={
                    "extract_completed": True,
                    "has_valid_audio": has_valid_audio,
                    "target_fps": target_fps,
                    "source_duration": meta.duration,
                    "fill": req.fill,
                },
            )

            # ================= 阶段 3：inference =================
            rt.stage = "inference"

            # 画布倍率：原片已经大于画布时不再压小；更小的片子最多放到 4 倍。
            canvas = {"1080p_pad": (1920.0, 1080.0), "2k_pad": (2560.0, 1440.0), "4k_pad": (3840.0, 2160.0)}
            if is_still:
                long_edge = max(meta.width, meta.height)
                if req.output_mode == "native_2x":
                    target_scale = 2.0
                elif req.output_mode == "2k_pad":
                    target_scale = 1.0 if long_edge >= 2560 else min(2560.0 / long_edge, 4.0)
                elif req.output_mode == "4k_pad":
                    target_scale = 1.0 if long_edge >= 3840 else min(3840.0 / long_edge, 4.0)
                else:
                    target_scale = 1.0
            elif req.output_mode in canvas:
                target_w, target_h = canvas[req.output_mode]
                need = min(target_w / meta.width, target_h / meta.height)
                target_scale = 1.0 if need < 1 else min(need, 4.0)
            else:
                target_scale = 2.0

            # 处理方案签名：参数变化后旧帧不能和新帧混用，续跑前自动清理不一致的旧结果
            pipeline_sig = {
                "engine": 5,
                "deblock": bool(req.deblock),
                "fill": req.fill,
                "still": is_still,
                "overlay": bool(req.remove_overlay),
                "sr_model": req.sr_model,
                "denoise": DEFAULT_DENOISE_STRENGTH,
                "target_scale": round(target_scale, 4),
                "fidelity": round(float(req.fidelity_weight), 3),
                "temporal": bool(req.temporal_stabilize),
                "text": bool(req.text_enhance),
                "face_upsample": bool(req.face_upsample),
            }
            if (
                final_results_dir.exists()
                and any(final_results_dir.glob("*.png"))
                and saved_state.get("pipeline_sig") != pipeline_sig
            ):
                rt.add_log("检测到修复参数/算法与上次不同，已自动清除旧参数生成的成片帧，将按新参数完整重算。")
                shutil.rmtree(final_results_dir, ignore_errors=True)

            engine_label = "x4plus 高质量" if req.sr_model == "x4plus" else "通用 4 倍(标准)"
            rt.add_log(
                f"开始阶段三：AI 逐帧清晰化修复（引擎：{engine_label} | 去压缩块={'开' if req.deblock else '关'} | "
                f"时序稳定={'开' if req.temporal_stabilize else '关'} | 字幕增强={'开' if req.text_enhance else '关'} | "
                f"风格保真度 w={req.fidelity_weight:.2f} | 共 {actual_frames} 帧）..."
            )
            self._save_state_file(rt, extra={"pipeline_sig": pipeline_sig})

            sr_input_dir = input_frames_dir
            if req.deblock:
                sr_input_dir = deblock_frames(
                    frames_dir=input_frames_dir,
                    out_dir=deblock_frames_dir,
                    expected_frames=actual_frames,
                    stop_event=rt.stop_event,
                    log_cb=rt.add_log,
                )

            overlay_mask = None
            if req.remove_overlay and req.overlay_box:
                rt.add_log(f"使用手动框选的台标区域：x={req.overlay_box[0]}-{req.overlay_box[2]}, y={req.overlay_box[1]}-{req.overlay_box[3]}，只修补区域内的文字笔画")
                overlay_mask = box_mask(meta.height, meta.width, req.overlay_box)
                if overlay_mask is None:
                    rt.add_log("手动框选的台标区域无效（超出画面或太小），已忽略，保持原画面。")
            elif req.remove_overlay:
                rt.add_log("正在分析整段视频，自动识别顶部固定台标/水印文字...")
                try:
                    overlay_mask = detect_overlay_mask(
                        sorted(f for f in sr_input_dir.glob("*.png") if f.stat().st_size > 0),
                        restore_engine.text_detector,
                        log_cb=rt.add_log,
                    )
                except Exception as exc:  # noqa: BLE001
                    rt.add_log(f"台标识别失败，已跳过（不影响修复）：{exc}")
                if overlay_mask is None:
                    rt.add_log("未发现位置固定的顶部台标，保持原画面。")

            # 台标掩码也属于处理方案：与上次不一致时，旧成片帧不能复用
            overlay_hash = (
                hashlib.md5(overlay_mask.tobytes()).hexdigest() if overlay_mask is not None else "none"
            )
            if (
                final_results_dir.exists()
                and any(final_results_dir.glob("*.png"))
                and saved_state.get("overlay_hash") != overlay_hash
            ):
                rt.add_log("台标识别结果与上次不同，已清除旧成片帧，将按新结果重算。")
                shutil.rmtree(final_results_dir, ignore_errors=True)
            self._save_state_file(rt, extra={"overlay_hash": overlay_hash})

            last_state_save = time.monotonic()

            def _on_frame_done(idx: int, tot: int, faces_cnt: int, fps_spd: float, frame_out_path: Path) -> None:
                nonlocal last_state_save
                rt.current_frame = idx
                rt.total_frames = tot
                # 推理阶段占总进度 10% ~ 90%
                rt.percent = 10.0 + (idx / max(tot, 1)) * 80.0
                rt.last_faces_count = faces_cnt
                if fps_spd > 0:
                    rt.fps_speed = fps_spd
                    remain = max(0, tot - idx)
                    rt.eta_seconds = int(round(remain / fps_spd))

                # 第 1 帧、每 10 帧、或最后 1 帧刷新前端最新预览图
                if rt.preview_frame == 0 or idx == 1 or idx % 10 == 0 or idx == tot:
                    rt.latest_preview_path = frame_out_path
                    rt.preview_frame = idx

                now = time.monotonic()
                if now - last_state_save >= 5.0 or idx == tot:
                    last_state_save = now
                    self._save_state_file(rt)

            done_cnt, stopped_early = restore_engine.process_frame_sequence(
                input_frames_dir=sr_input_dir,
                final_results_dir=final_results_dir,
                fidelity_weight=req.fidelity_weight,
                bg_tile=safe_tile,
                face_upsample=req.face_upsample,
                sr_model=req.sr_model,
                denoise_strength=DEFAULT_DENOISE_STRENGTH,
                temporal_stabilize=req.temporal_stabilize and not is_still,
                text_enhance=req.text_enhance,
                restore_faces=req.fill != "lift",
                target_scale=target_scale,
                overlay_mask=overlay_mask,
                stop_event=rt.stop_event,
                frame_cb=_on_frame_done,
                log_cb=rt.add_log,
            )

            if stopped_early or rt.stop_event.is_set():
                rt.current_frame = done_cnt
                rt.status = "stopped"
                rt.eta_seconds = None
                self._save_state_file(rt)
                return

            # ================= 阶段 4：compose =================
            rt.stage = "compose"
            rt.percent = 91.0
            rt.eta_seconds = None
            out_dir_path = Path(rt.output_dir)
            out_dir_path.mkdir(parents=True, exist_ok=True)
            src_stem = Path(rt.video_path).stem
            suffix_tag = {"1080p_pad": "1080p", "2k_pad": "2k", "4k_pad": "4k"}.get(req.output_mode, "2x")
            if is_still:
                rt.add_log("照片修复完成，正在保存成图片。不合成视频，也不加黑边。")
                self._save_state_file(rt)
                frames = sorted(path for path in final_results_dir.glob("*.png") if path.stat().st_size > 0)
                if not frames:
                    raise RuntimeError("照片修复结果为空。")
                final_mp4 = out_dir_path / f"{src_stem}_restored_{suffix_tag}.png"
                shutil.copyfile(frames[-1], final_mp4)
            else:
                rt.add_log("全部帧 AI 修复完成！进入阶段四：唯一读取 final_results 合成高清成片...")
                self._save_state_file(rt)
                final_mp4 = out_dir_path / f"{src_stem}_restored_{suffix_tag}.mp4"

                def _on_compose_prog(cur: int, tot: int) -> None:
                    rt.current_frame = min(cur, tot)
                    rt.percent = 91.0 + min(8.0, (cur / max(tot, 1)) * 8.0)

                compose_video(
                    final_results_dir=final_results_dir,
                    audio_path=audio_path if has_valid_audio else None,
                    output_mp4=final_mp4,
                    target_fps=target_fps,
                    output_mode=req.output_mode,
                    total_frames=actual_frames,
                    stop_event=rt.stop_event,
                    progress_cb=_on_compose_prog,
                    log_cb=rt.add_log,
                )

            # ================= 阶段 5：completed =================
            rt.stage = "completed"
            if not is_still:
                verify_output_video(
                    output_mp4=final_mp4,
                    expected_duration=meta.duration,
                    target_fps=target_fps,
                    log_cb=rt.add_log,
                )

            rt.output_file = str(final_mp4.resolve())
            rt.current_frame = actual_frames
            rt.percent = 100.0
            rt.status = "completed"
            rt.eta_seconds = 0
            rt.add_log(f"全部 5 阶段圆满完成！高清成片已保存至：{rt.output_file}")
            self._save_state_file(rt)

        except InterruptedError as stop_exc:
            rt.status = "stopped"
            rt.eta_seconds = None
            rt.add_log(str(stop_exc))
            self._save_state_file(rt)
        except Exception as exc:
            rt.status = "failed"
            rt.eta_seconds = None
            rt.error_message = str(exc)
            rt.add_log(f"[错误] 任务异常中止：{exc}")
            traceback.print_exc()
            self._save_state_file(rt)
        finally:
            with self._lock:
                if self._active_task_id == rt.task_id and rt.status not in ("running", "stopping"):
                    self._active_task_id = None


task_manager = TaskManager()
