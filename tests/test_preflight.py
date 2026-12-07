from qingying.advice import Choices, resolve
from qingying.hardware import from_specs
from qingying.media import MediaInfo
from qingying.paths import prepare_job_dir, unique_path
from qingying.preflight import estimate_bytes, inspect


def _media() -> MediaInfo:
    return MediaInfo(
        path="D:/demo/concert.avi",
        kind="video",
        width=640,
        height=480,
        fps=29.97,
        fps_expr="30000/1001",
        frame_count=100,
        frame_count_estimated=False,
        duration=3.3,
        has_audio=True,
        video_codec="mpeg4",
        audio_codec="mp3",
        interlaced=True,
        vfr=False,
    )


def _plan():
    return resolve(_media(), from_specs("GTX 1650", 4096, 100, 8000, 4000), Choices())


def test_disk_estimate_grows_with_upscale():
    assert estimate_bytes(640, 480, 100, 2) > estimate_bytes(640, 480, 100, 1)


def test_missing_tools_and_models_block_start():
    checks = inspect(
        _media(),
        _plan(),
        output_dir="D:/out",
        input_ok=True,
        ffmpeg_ok=False,
        ffprobe_ok=False,
        free_bytes=10**12,
        models_message="缺少模型",
        models_ok=False,
        codeformer_ok=False,
        resume_done=0,
        resume_total=0,
        minterpolate_ok=True,
    )
    text = "\n".join(item.text for item in checks)
    assert any(item.level == "block" for item in checks)
    assert "FFmpeg" in text
    assert "CodeFormer" in text
    assert "缺少模型" in text


def test_fill_only_can_start_without_face_models():
    plan = resolve(
        _media(),
        from_specs("GTX 1650", 4096, 100, 8000, 4000),
        Choices(fill="lift", upscale_mode="none"),
    )
    checks = inspect(
        _media(),
        plan,
        output_dir="D:/out",
        input_ok=True,
        ffmpeg_ok=True,
        ffprobe_ok=True,
        free_bytes=10**12,
        models_message="缺少模型",
        models_ok=False,
        codeformer_ok=False,
        resume_done=0,
        resume_total=0,
        minterpolate_ok=True,
    )
    assert not any(item.level == "block" for item in checks)
    assert any("不修脸" in item.text for item in checks)


def test_low_disk_blocks():
    need = estimate_bytes(640, 480, 100, 2)
    checks = inspect(
        _media(),
        _plan(),
        output_dir="D:/out",
        input_ok=True,
        ffmpeg_ok=True,
        ffprobe_ok=True,
        free_bytes=need // 2,
        models_message="",
        models_ok=True,
        codeformer_ok=True,
        resume_done=0,
        resume_total=0,
        minterpolate_ok=True,
    )
    assert any("磁盘" in item.text and item.level == "block" for item in checks)


def test_resume_message():
    checks = inspect(
        _media(),
        _plan(),
        output_dir="D:/out",
        input_ok=True,
        ffmpeg_ok=True,
        ffprobe_ok=True,
        free_bytes=10**12,
        models_message="",
        models_ok=True,
        codeformer_ok=True,
        resume_done=40,
        resume_total=100,
        minterpolate_ok=True,
    )
    assert any("40/100" in item.text for item in checks)
    assert checks[0].level == "ok"


def test_job_dir_resets_when_signature_changes(tmp_path):
    work = tmp_path / "job"
    assert prepare_job_dir(work, "plan-a", False) == "fresh"
    frames = work / "frames"
    frames.mkdir()
    (frames / "000000.jpg").write_bytes(b"x")
    assert prepare_job_dir(work, "plan-a", False) == "resume"
    assert (frames / "000000.jpg").exists()
    assert prepare_job_dir(work, "plan-b", False) == "reset"
    assert not (frames / "000000.jpg").exists()
    frames.mkdir()
    (frames / "000000.jpg").write_bytes(b"y")
    assert prepare_job_dir(work, "plan-b", True) == "restart"
    assert not frames.exists()


def test_unique_path_does_not_overwrite(tmp_path):
    first = tmp_path / "片_清影.mp4"
    first.write_bytes(b"a")
    second = unique_path(first)
    assert second != first
    assert second.name == "片_清影_2.mp4"
