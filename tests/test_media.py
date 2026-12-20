

def test_hik_gets_clear_hint():
    from qingying.media import kind_of, unsupported_hint

    assert kind_of(r"D:\视频\a.hik") is None
    hint = unsupported_hint(r"D:\视频\a.hik")
    assert hint and "VSPlayer" in hint and "MP4" in hint
    assert unsupported_hint(r"D:\视频\a.mp4") is None


def test_hik_content_with_mpg_suffix_is_recognised(tmp_path):
    from qingying.media import unsupported_hint

    fake = tmp_path / "a.mpg"
    fake.write_bytes(b"4HKH" + b"\x00" * 64)
    assert unsupported_hint(str(fake))
    real = tmp_path / "b.mpg"
    real.write_bytes(b"\x00\x00\x01\xba" + b"\x00" * 64)
    assert unsupported_hint(str(real)) is None
