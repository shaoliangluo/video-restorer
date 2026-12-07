from qingying.media import format_duration, format_fps, parse_ffprobe


def test_parse_interlaced_ntsc_video():
    info = parse_ffprobe(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "mpeg4",
                    "width": 640,
                    "height": 480,
                    "avg_frame_rate": "30000/1001",
                    "r_frame_rate": "30000/1001",
                    "field_order": "tt",
                    "nb_frames": "4960",
                    "duration": "165.5",
                    "disposition": {"attached_pic": 0},
                },
                {"codec_type": "audio", "codec_name": "mp3"},
            ],
            "format": {"duration": "165.5"},
        },
        "D:/demo/concert.avi",
        "video",
    )
    assert info.interlaced is True
    assert info.has_audio is True
    assert info.fps_expr == "30000/1001"
    assert format_fps(info.fps) == "29.97"
    assert info.frame_count == 4960
    assert info.frame_count_estimated is False
    assert format_duration(info.duration) == "2分46秒"


def test_rotation_swaps_display_size_and_progressive_is_false():
    info = parse_ffprobe(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "25/1",
                    "r_frame_rate": "25/1",
                    "field_order": "progressive",
                    "tags": {"rotate": "90"},
                    "nb_frames": "10",
                }
            ],
            "format": {"duration": "0.4"},
        },
        "D:/demo/phone.mp4",
        "video",
    )
    assert (info.width, info.height) == (1080, 1920)
    assert info.interlaced is False
    assert info.fps_expr == "25"
    assert info.has_audio is False


def test_cover_art_is_not_the_video_stream():
    info = parse_ffprobe(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "width": 300,
                    "height": 300,
                    "disposition": {"attached_pic": 1},
                    "avg_frame_rate": "0/0",
                },
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1280,
                    "height": 720,
                    "avg_frame_rate": "30/1",
                    "r_frame_rate": "30/1",
                    "field_order": "progressive",
                    "nb_frames": "30",
                },
            ],
            "format": {"duration": "1"},
        },
        "D:/demo/clip.mp4",
        "video",
    )
    assert (info.width, info.height) == (1280, 720)


def test_photo_probe_drops_timing():
    info = parse_ffprobe(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "width": 800,
                    "height": 600,
                    "avg_frame_rate": "25/1",
                    "field_order": "progressive",
                }
            ]
        },
        "D:/demo/old.jpg",
        "photo",
    )
    assert info.kind == "photo"
    assert info.frame_count == 1
    assert info.interlaced is False
    assert info.has_audio is False
