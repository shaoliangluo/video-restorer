from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from qingying.advice import Choices, resolve
from qingying.engine import EnginePaths, engine_status, locate_engine, python_env
from qingying.hardware import Hardware
from qingying.media import ffmpeg_filter_names, probe
from qingying.paths import app_root, prepare_job_dir, safe_stem, unique_path
from qingying.worker import IMAGE_EXT


class Cancelled(Exception):
    pass


def _worker_script() -> Path:
    """修脸用的是旁边的 Python，它读不到打包进 exe 里的脚本，所以必须用磁盘上的 worker.py。"""
    candidates = [
        Path(__file__).with_name("worker.py"),
        app_root() / "worker.py",
        app_root() / "_internal" / "qingying" / "worker.py",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


class Pipeline:
    def __init__(
        self,
        *,
        kind: str,
        sources: list[str],
        choices: Choices,
        hardware: Hardware,
        output_dir: str,
        work: Path,
        stop,
        on_event,
        restart: bool,
        engine: EnginePaths | None = None,
    ):
        self.kind = kind
        self.sources = sources
        self.choices = choices
        self.hardware = hardware
        self.output_dir = Path(output_dir)
        self.work = work
        self.stop = stop
        self.on_event = on_event
        self.restart = restart
        self.engine = engine or locate_engine()
        self.current_proc: subprocess.Popen | None = None
        self.outputs: list[str] = []
        self._stage_started = time.monotonic()
        self._stage = ""

    def request_stop(self) -> None:
        self.stop.set()
        proc = self.current_proc
        if proc and proc.poll() is None:
            _kill_tree(proc)

    def run(self) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._check_stop()
            if self.kind == "photo":
                self._run_photos()
            else:
                self._run_video()
            self.on_event({"type": "done", "output": self.outputs[-1] if len(self.outputs) == 1 else str(self.output_dir)})
        except Cancelled:
            self.on_event({"type": "cancelled"})
        except Exception as exc:  # noqa: BLE001 - surface the failure on the run panel
            self.on_event({"type": "error", "message": str(exc)})

    def _run_video(self) -> None:
        source = self.sources[0]
        media = probe(source, "video", self.engine.ffprobe)
        available = ffmpeg_filter_names()
        plan = resolve(media, self.hardware, self.choices, available)
        self._guard_plan(plan)
        self._ensure_engine(plan.needs_model)
        signature = plan.signature + "|" + _file_token(source)
        state = prepare_job_dir(self.work, signature, self.restart)
        if state == "reset":
            self._emit_log("清理或修复设置变了，已丢掉上一轮的半成品，按新设置重新开始。")
        elif state == "resume":
            self._emit_log("检测到同一套设置的半成品，将从断点继续。")
        frames = self.work / "frames"
        restored = self.work / "restored"
        self._stage_begin("clean", "清理并拆帧")
        self._extract_video(source, frames, plan.preprocess)
        self._check_stop()
        self._stage_begin("audio", "抽音轨")
        audio = self._extract_audio(source, media.has_audio)
        self._check_stop()
        if plan.needs_model:
            self._stage_begin("restore", _restore_label(plan.restore_faces, plan.upscale))
            self._restore(frames, restored, plan)
        else:
            self._stage_begin("restore", "跳过修脸")
            self._emit_log("只补光和清理，不载入修脸模型，人物轮廓保持原样。")
            count = len(list(frames.glob("*.jpg")))
            self._emit_progress("restore", count, count)
            restored = frames
        self._check_stop()
        self._stage_begin("mux", "合成混流")
        output = unique_path(self.output_dir / f"{Path(source).stem}_清影.mp4")
        self._mux(restored, audio, plan, output, media)
        self.outputs.append(str(output))
        self._emit_log(f"成品已保存：{output}")

    def _run_photos(self) -> None:
        if not self.sources:
            raise RuntimeError("没有选择照片。")
        available = ffmpeg_filter_names()
        first = probe(self.sources[0], "photo", self.engine.ffprobe)
        preview = resolve(first, self.hardware, self.choices, available)
        signature = preview.signature + "|" + "|".join(_file_token(item) for item in self.sources)
        state = prepare_job_dir(self.work, signature, self.restart)
        if state == "reset":
            self._emit_log("设置变了，这一批照片按新设置重新处理。")
        frames = self.work / "frames"
        restored = self.work / "restored"
        frames.mkdir(parents=True, exist_ok=True)
        manifest = []
        self._stage_begin("clean", "清理照片")
        total = len(self.sources)
        engine_ready = False
        for index, source in enumerate(self.sources):
            self._check_stop()
            media = probe(source, "photo", self.engine.ffprobe)
            plan = resolve(media, self.hardware, self.choices, available)
            self._guard_plan(plan)
            if plan.needs_model and not engine_ready:
                self._ensure_engine(True)
                engine_ready = True
            name = f"{index:06d}.png"
            target = frames / name
            if not target.exists() or state in {"restart", "reset"}:
                self._emit_progress("clean", index, total)
                self._run_ffmpeg(
                    self._still_command(source, target, plan.preprocess),
                    "清理照片",
                )
            manifest.append({"frame": name, "stem": Path(source).stem, "vf": plan.output_vf, "upscale": plan.upscale, "plan": _plan_dump(plan)})
            self._emit_progress("clean", index + 1, total)
        (self.work / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        any_model = any(item["plan"]["needs_model"] for item in manifest)
        any_face = any(item["plan"]["restore_faces"] for item in manifest)
        any_scale = any(item["upscale"] > 1 for item in manifest)
        if not any_model:
            self._stage_begin("restore", "跳过修脸")
            self._emit_log("这批照片只做清理和补光，不修脸，也不放大。")
        else:
            self._stage_begin("restore", _restore_label(any_face, 2 if any_scale else 1))
        # 同一批用第一张的模型参数载入一次；每张的放大倍数若不同，按各自计划分批跑。
        groups: dict[tuple, list[dict]] = {}
        restored.mkdir(parents=True, exist_ok=True)
        for item in manifest:
            if not item["plan"]["needs_model"]:
                dest = restored / item["frame"]
                if not (state == "resume" and dest.is_file() and dest.stat().st_size > 0):
                    shutil.copyfile(frames / item["frame"], dest)
                continue
            key = (
                item["upscale"],
                item["plan"]["fidelity_w"],
                item["plan"]["tile"],
                item["plan"]["detector"],
                item["plan"]["restore_faces"],
            )
            groups.setdefault(key, []).append(item)
        done_groups = 0
        for _key, items in groups.items():
            pending = []
            for item in items:
                finished = restored / item["frame"]
                if state == "resume" and finished.is_file() and finished.stat().st_size > 0:
                    continue
                pending.append(item)
            if not pending:
                continue
            group_dir = self.work / f"group_{done_groups}"
            group_out = self.work / f"group_{done_groups}_out"
            if group_dir.exists():
                shutil.rmtree(group_dir)
            if group_out.exists():
                shutil.rmtree(group_out)
            group_dir.mkdir()
            group_out.mkdir()
            for item in pending:
                shutil.copyfile(frames / item["frame"], group_dir / item["frame"])
            self._restore_job(group_dir, group_out, pending[0]["plan"])
            for item in pending:
                produced = group_out / item["frame"]
                if not produced.exists():
                    raise RuntimeError(f"没有生成 {item['stem']} 的修复结果。")
                shutil.copyfile(produced, restored / item["frame"])
            done_groups += 1
        self._stage_begin("save", "保存")
        saved = 0
        for item in manifest:
            self._check_stop()
            source_image = restored / item["frame"]
            dest = unique_path(self.output_dir / f"{_legal_stem(item['stem'])}_清影.png")
            if item["vf"]:
                self._run_ffmpeg(self._still_command(str(source_image), dest, _split_vf(item["vf"])), "保存照片")
            else:
                shutil.copyfile(source_image, dest)
            self.outputs.append(str(dest))
            saved += 1
            self._emit_progress("save", saved, len(manifest))
            self._emit_log(f"已保存 {dest.name}")

    def _extract_video(self, source: str, frames: Path, preprocess: tuple[str, ...]) -> None:
        marker = self.work / "extract.done"
        if marker.exists() and frames.is_dir() and any(frames.glob("*.jpg")):
            count = len(list(frames.glob("*.jpg")))
            self._emit_log(f"清理后的帧已经在，共 {count} 帧，跳过拆帧。")
            self._emit_progress("clean", count, count)
            return
        if frames.exists():
            shutil.rmtree(frames)
        frames.mkdir(parents=True)
        pattern = (frames / "%06d.jpg").as_posix()
        command = [self._ffmpeg(), "-y", "-progress", "pipe:1", "-nostats", "-i", source, "-map", "0:v:0"]
        if preprocess:
            command += ["-vf", ",".join(preprocess)]
        command += ["-q:v", "3", "-start_number", "0", pattern]
        self._run_ffmpeg(command, "清理并拆帧", progress_stage="clean")
        count = len(list(frames.glob("*.jpg")))
        if count == 0:
            raise RuntimeError("拆帧结束，但没有得到画面。")
        marker.write_text(str(count), encoding="utf-8")
        self._emit_log(f"清理并拆帧完成，共 {count} 帧。")

    def _extract_audio(self, source: str, has_audio: bool) -> Path | None:
        if not has_audio:
            self._emit_log("原片没有音轨，跳过抽音轨。")
            return None
        target = self.work / "audio.wav"
        if target.exists() and target.stat().st_size > 0:
            self._emit_log("音轨已经抽过，直接使用。")
            return target
        command = [self._ffmpeg(), "-y", "-i", source, "-vn", "-map", "0:a:0", "-c:a", "pcm_s16le", str(target)]
        try:
            self._run_ffmpeg(command, "抽音轨")
        except RuntimeError as exc:
            self._emit_log(f"音轨没有抽出来，成品会没有声音。{exc}")
            if target.exists():
                target.unlink()
            return None
        if not target.exists() or target.stat().st_size == 0:
            self._emit_log("音轨没有抽出来，成品会没有声音。")
            return None
        self._emit_log("音轨已抽出，合成时会接回去。")
        return target

    def _restore(self, frames: Path, restored: Path, plan) -> None:
        self._restore_job(frames, restored, _plan_dump(plan))

    def _restore_job(self, frames: Path, restored: Path, plan: dict) -> None:
        restored.mkdir(parents=True, exist_ok=True)
        job = {
            "frames_dir": str(frames),
            "restored_dir": str(restored),
            "fidelity": plan["fidelity_w"],
            "upscale": plan["upscale"],
            "tile": plan["tile"],
            "detector": plan["detector"],
            "half": plan["half"],
            "codeformer_root": self.engine.codeformer,
            "model_dir": self.engine.model_dir,
        }
        job_path = self.work / "worker_job.json"
        job["restore_faces"] = plan.get("restore_faces", True)
        job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        worker = _worker_script()
        command = [self.engine.python, "-u", str(worker), str(job_path)]
        if job["restore_faces"]:
            self._emit_log("第一次修脸可能要下载人脸检测模型，请保持联网。")
        else:
            self._emit_log("不修脸，只放大补光后的画面。")
        self._run_worker(command, frames, restored)

    def _mux(self, restored: Path, audio: Path | None, plan, output: Path, media) -> None:
        frames = sorted(restored.glob("*.jpg"))
        if not frames:
            frames = sorted(path for path in restored.iterdir() if path.suffix.lower() in IMAGE_EXT)
        if not frames:
            raise RuntimeError("没有修复后的帧，无法合成。")
        pattern = (restored / f"%06d{frames[0].suffix}").as_posix()
        command = [
            self._ffmpeg(),
            "-y",
            "-framerate",
            plan.image_framerate,
            "-start_number",
            "0",
            "-i",
            pattern,
        ]
        if audio:
            command += ["-i", str(audio)]
        if plan.output_vf:
            command += ["-vf", plan.output_vf]
        command += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p"]
        if audio:
            command += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
        command += ["-movflags", "+faststart", str(output)]
        self._run_ffmpeg(command, "合成混流", progress_stage="mux")
        self._compare_duration(media, output)

    def _still_command(self, source: str, target: Path, preprocess: tuple[str, ...] | list[str]) -> list[str]:
        target.parent.mkdir(parents=True, exist_ok=True)
        command = [self._ffmpeg(), "-y", "-i", source]
        if preprocess:
            command += ["-vf", ",".join(preprocess)]
        command += ["-frames:v", "1", str(target)]
        return command

    def _run_ffmpeg(self, command: list[str], title: str, progress_stage: str | None = None) -> None:
        log_path = self.work / "ffmpeg.log"
        self._emit_log(f"开始{title}。")
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n" + " ".join(command) + "\n")
            proc = self._popen(command, stdout=subprocess.PIPE, stderr=log)
            assert proc.stdout is not None
            try:
                for raw in proc.stdout:
                    self._check_stop()
                    line = raw.strip()
                    if progress_stage and line.startswith("frame="):
                        try:
                            done = int(line.split("=", 1)[1])
                        except ValueError:
                            continue
                        self._emit_progress(progress_stage, done, None)
            finally:
                code = proc.wait()
                self.current_proc = None
        if self.stop.is_set():
            raise Cancelled()
        if code != 0:
            tail = _tail(log_path)
            raise RuntimeError(f"{title}失败。\n{tail}")

    def _run_worker(self, command: list[str], frames: Path, restored: Path) -> None:
        total = len([path for path in frames.iterdir() if path.suffix.lower() in IMAGE_EXT]) if frames.is_dir() else 0
        proc = self._popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=python_env(self.engine.codeformer),
            cwd=str(self.work),
        )
        assert proc.stdout is not None
        log_path = self.work / "worker.log"
        try:
            with log_path.open("a", encoding="utf-8") as log:
                for raw in proc.stdout:
                    self._check_stop()
                    line = raw.rstrip()
                    log.write(line + "\n")
                    if not line.startswith("QY "):
                        if any(word in line for word in ("Error", "Traceback", "CUDA", "out of memory")):
                            self._emit_log(line[-400:])
                        continue
                    try:
                        event = json.loads(line[3:])
                    except json.JSONDecodeError:
                        continue
                    kind = event.get("event")
                    if kind == "log":
                        self._emit_log(str(event.get("message") or ""))
                    elif kind == "progress":
                        done = int(event.get("frame") or 0)
                        whole = int(event.get("total") or total)
                        self._emit_progress(
                            "restore",
                            done,
                            whole,
                            vram_used=event.get("vram_used"),
                            vram_total=event.get("vram_total"),
                            ram_used=event.get("ram_used"),
                            ram_total=event.get("ram_total"),
                            preview=str(event.get("preview") or ""),
                            source=str(event.get("source") or ""),
                        )
                    elif kind == "error":
                        raise RuntimeError(str(event.get("message") or "修脸失败"))
        finally:
            code = proc.wait()
            self.current_proc = None
        if self.stop.is_set():
            raise Cancelled()
        if code != 0:
            raise RuntimeError(_tail(self.work / "worker.log") or "修脸进程异常结束。")

    def _compare_duration(self, media, output: Path) -> None:
        if not self.engine.ffprobe or media.duration <= 0:
            return
        try:
            probed = probe(str(output), "video", self.engine.ffprobe)
        except Exception:
            return
        if probed.duration <= 0:
            return
        delta = abs(probed.duration - media.duration)
        if delta > 0.8:
            self._emit_log(f"成品时长和原片相差 {delta:.1f} 秒，请听一下开头和结尾是否对齐。")

    def _guard_plan(self, plan) -> None:
        if "deinterlace" in plan.missing_filters and plan.deinterlace:
            raise RuntimeError("需要去隔行，但当前 FFmpeg 没有 bwdif 或 yadif。")
        if "curves" in plan.missing_filters and plan.fill != "off":
            raise RuntimeError("需要补光，但当前 FFmpeg 没有亮度曲线 curves。")
        if "hqdn3d" in plan.missing_filters and (plan.cleanup != "off" or plan.fill != "off"):
            raise RuntimeError("需要去噪，但当前 FFmpeg 没有 hqdn3d。")

    def _ensure_engine(self, needs_model: bool) -> None:
        if not needs_model:
            return
        self._emit_log("正在检查修脸和放大所需的环境。")
        ok, message = engine_status(self.engine)
        if not ok:
            raise RuntimeError(message)

    def _ffmpeg(self) -> str:
        if not self.engine.ffmpeg:
            raise RuntimeError("没有找到 FFmpeg。")
        return self.engine.ffmpeg

    def _popen(self, command, stdout, stderr, env=None, cwd=None) -> subprocess.Popen:
        self._check_stop()
        proc = subprocess.Popen(
            command,
            stdout=stdout,
            stderr=stderr,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_creation_flags(),
        )
        self.current_proc = proc
        return proc

    def _stage_begin(self, stage: str, label: str) -> None:
        self._stage = stage
        self._stage_started = time.monotonic()
        self.on_event({"type": "stage", "stage": stage, "label": label})

    def _emit_log(self, message: str) -> None:
        if message:
            self.on_event({"type": "log", "message": message})

    def _emit_progress(
        self,
        stage,
        done,
        total,
        vram_used=None,
        vram_total=None,
        ram_used=None,
        ram_total=None,
        preview: str = "",
        source: str = "",
    ) -> None:
        elapsed = time.monotonic() - self._stage_started
        eta = None
        if total and done > 0 and done < total:
            eta = elapsed / done * (total - done)
        payload = {
            "type": "progress",
            "stage": stage,
            "done": done,
            "total": total,
            "elapsed": elapsed,
            "eta": eta,
            "vram_used": vram_used,
            "vram_total": vram_total,
            "ram_used": ram_used,
            "ram_total": ram_total,
        }
        if preview:
            payload["preview"] = preview
            payload["source"] = source
        self.on_event(payload)

    def _check_stop(self) -> None:
        if self.stop.is_set():
            proc = self.current_proc
            if proc and proc.poll() is None:
                _kill_tree(proc)
            raise Cancelled()


def _plan_dump(plan) -> dict:
    return {
        "fidelity_w": plan.fidelity_w,
        "upscale": plan.upscale,
        "tile": plan.tile,
        "detector": plan.detector,
        "half": plan.half,
        "cleanup": plan.cleanup,
        "restore_faces": plan.restore_faces,
        "needs_model": plan.needs_model,
    }


def _restore_label(restore_faces: bool, upscale: int) -> str:
    if not restore_faces:
        return "只放大"
    return "修脸并放大" if upscale > 1 else "修脸"


def _split_vf(chain: str) -> list[str]:
    return [part for part in chain.split(",") if part]


def _file_token(path: str) -> str:
    stat = Path(path).stat()
    return f"{Path(path).resolve()}|{stat.st_mtime_ns}|{stat.st_size}"


def _legal_stem(stem: str) -> str:
    cleaned = stem.replace("\x00", "").strip().rstrip(". ")
    if not cleaned or any(char in cleaned for char in '<>:"/\\|?*'):
        return safe_stem(stem)
    return cleaned[:80]


def _tail(path: Path, limit: int = 20) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    useful = [line for line in lines if line.strip()]
    return "\n".join(useful[-limit:])


def _creation_flags() -> int:
    if os.name != "nt":
        return 0
    return subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            check=False,
        )
        return
    proc.kill()
