from qingying.advice import Choices, fidelity_text, fidelity_w, resolve
from qingying.hardware import Hardware, from_specs, tile_for
from qingying.media import MediaInfo


def _video(**overrides) -> MediaInfo:
    data = dict(
        path="D:/demo/concert.avi",
        kind="video",
        width=640,
        height=480,
        fps=29.97002997,
        fps_expr="30000/1001",
        frame_count=4960,
        frame_count_estimated=False,
        duration=165.5,
        has_audio=True,
        video_codec="mpeg4",
        audio_codec="mp3",
        interlaced=True,
        vfr=False,
    )
    data.update(overrides)
    return MediaInfo(**data)


def _photo(**overrides) -> MediaInfo:
    data = dict(
        path="D:/demo/scan.jpg",
        kind="photo",
        width=640,
        height=480,
        fps=0.0,
        fps_expr="1",
        frame_count=1,
        frame_count_estimated=False,
        duration=0.0,
        has_audio=False,
        video_codec="mjpeg",
        audio_codec="",
        interlaced=False,
        vfr=False,
    )
    data.update(overrides)
    return MediaInfo(**data)


def _gpu() -> Hardware:
    return from_specs("NVIDIA GeForce GTX 1650", 4096, 500, 16000, 8000)


def test_tile_for_4gb_is_conservative():
    assert tile_for(4096) == 128
    assert tile_for(None) == 128
    assert tile_for(12288) == 400
    hardware = _gpu()
    assert hardware.detector == "retinaface_mobile0.25"
    assert hardware.half is True


def test_default_fidelity_is_natural():
    assert fidelity_w(75) == 0.70
    assert fidelity_w(0) == 0.25
    assert fidelity_w(100) == 0.85
    assert "自然" in fidelity_text(75, "video")
    assert "锐化" in fidelity_text(0, "video")


def test_interlaced_sd_plan_cleans_before_upscale_and_keeps_fps():
    plan = resolve(_video(), _gpu(), Choices())
    text = "\n".join(plan.steps)
    assert text.index("先清理") < text.index("修复人脸") < text.index("再放大")
    assert "梳齿" in text
    assert "29.97" in text
    assert plan.image_framerate == "30000/1001"
    assert plan.upscale == 2
    assert plan.fidelity_w == 0.70
    assert plan.deinterlace is True
    assert plan.output_vf is None
    assert plan.preprocess[0].startswith("bwdif")
    assert "hqdn3d" in plan.preprocess[1]


def test_progressive_is_not_deinterlaced():
    plan = resolve(_video(interlaced=False, width=1920, height=1080), _gpu(), Choices())
    assert plan.deinterlace is False
    assert plan.upscale == 1
    assert "不去隔行" in "\n".join(plan.steps)
    assert "不放大" in "\n".join(plan.steps)


def test_interp_keeps_image_sequence_at_source_fps():
    plan = resolve(_video(), _gpu(), Choices(fps_mode="interp60", output_mode="fit1080"))
    assert plan.image_framerate == "30000/1001"
    assert plan.output_vf is not None
    assert "minterpolate=fps=60" in plan.output_vf
    assert "force_original_aspect_ratio=decrease" in plan.output_vf
    assert "左右补黑边" in "\n".join(plan.steps)


def test_photo_plan_has_no_fps_and_uses_lighter_denoise():
    plan = resolve(_photo(), _gpu(), Choices())
    text = "\n".join(plan.steps)
    assert "不去隔行" in text
    assert plan.image_framerate == "1"
    assert plan.output_vf is None
    assert any(item.endswith(":0:0") for item in plan.preprocess)
    assert not any(item.startswith("bwdif") for item in plan.preprocess)
    assert "声音" not in text


def test_night_fill_skips_face_restore_and_changes_signature():
    plain = resolve(_video(), _gpu(), Choices())
    lifted = resolve(_video(), _gpu(), Choices(fill="lift", upscale_mode="none"))
    text = "\n".join(lifted.steps)
    assert text.index("先清理") < text.index("补光") < text.index("不修脸")
    assert "修复人脸" not in text
    assert "人物轮廓保持原样" in text
    assert lifted.restore_faces is False
    assert lifted.needs_model is False
    assert lifted.fill == "lift"
    assert lifted.signature != plain.signature
    assert any("纯黑" in note for note in lifted.notes)


def test_fill_then_face_still_restores_after_the_curve():
    plan = resolve(_video(), _gpu(), Choices(fill="lift_face"))
    text = "\n".join(plan.steps)
    assert text.index("补光") < text.index("修复人脸") < text.index("再放大")
    assert plan.restore_faces is True
    assert plan.needs_model is True
    assert any(item.startswith("curves=") for item in plan.preprocess)


def test_unknown_scan_warns_instead_of_deinterlacing():
    plan = resolve(_video(interlaced=None), _gpu(), Choices())
    assert plan.deinterlace is False
    assert any("梳齿纹" in note for note in plan.notes)
