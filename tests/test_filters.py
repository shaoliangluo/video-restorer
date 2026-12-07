from qingying.filters import build_preprocess, output_filters, should_deinterlace


def test_clean_order_is_deinterlace_then_denoise_then_deblock():
    prep = build_preprocess("video", True, "standard")
    chain = prep.chain()
    assert chain is not None
    assert chain.index("bwdif") < chain.index("hqdn3d") < chain.index("deblock")
    assert "scale=" not in chain
    assert "minterpolate" not in chain


def test_progressive_auto_does_not_deinterlace():
    assert should_deinterlace("auto", False, "video") is False
    assert should_deinterlace("auto", True, "video") is True
    assert should_deinterlace("auto", None, "video") is False
    prep = build_preprocess("video", False, "standard")
    assert prep.chain() is not None
    assert "bwdif" not in prep.chain()
    assert "hqdn3d" in prep.chain()


def test_photo_cleanup_is_spatial_and_skips_deinterlace():
    assert should_deinterlace("on", True, "photo") is False
    prep = build_preprocess("photo", True, "standard")
    chain = prep.chain()
    assert chain is not None
    assert "bwdif" not in chain
    assert "hqdn3d=1.6:1.2:0:0" in chain


def test_cleanup_off_keeps_only_deinterlace_when_needed():
    only = build_preprocess("video", True, "off").chain()
    assert only is not None
    assert only.startswith("bwdif")
    assert "hqdn3d" not in only
    assert build_preprocess("video", False, "off").chain() is None


def test_missing_deinterlace_filter_is_reported():
    prep = build_preprocess("video", True, "standard", available={"hqdn3d", "deblock"})
    assert "deinterlace" in prep.missing
    assert "bwdif" not in (prep.chain() or "")


def test_1080_canvas_keeps_aspect_and_pads():
    chain = output_filters("video", "follow", "fit1080")
    assert chain is not None
    assert "force_original_aspect_ratio=decrease" in chain
    assert "pad=1920:1080" in chain
    assert "minterpolate" not in chain


def test_interp_filter_does_not_replace_source_timing():
    chain = output_filters("video", "interp60", "keep")
    assert chain is not None
    assert chain.startswith("minterpolate=fps=60")


def test_photo_long_edge_cap_does_not_upscale():
    chain = output_filters("photo", "follow", "fit2048")
    assert chain is not None
    assert "min(2048,iw)" in chain
    assert "pad=" not in chain
