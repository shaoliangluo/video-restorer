from qingying.filters import FILL_CURVE, build_preprocess, output_filters, should_deinterlace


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


def test_night_fill_lifts_shadows_between_two_light_denoises():
    prep = build_preprocess("video", True, "standard", fill="lift")
    chain = prep.chain()
    assert chain is not None
    assert chain.index("bwdif") < chain.index("hqdn3d") < chain.index("curves=")
    assert chain.index("curves=") < chain.rindex("hqdn3d") < chain.index("deblock")
    assert chain.count("hqdn3d=1.5:1.2:2:1.5") == 2
    assert "hqdn3d=2.5" not in chain
    assert FILL_CURVE in chain
    assert "1/1" in chain


def test_photo_fill_is_spatial_and_skips_deinterlace():
    prep = build_preprocess("photo", True, "off", fill="lift")
    chain = prep.chain()
    assert chain is not None
    assert "bwdif" not in chain
    assert "deblock" not in chain
    assert chain.count("hqdn3d=0.8:0.6:0:0") == 2
    assert "curves=" in chain


def test_fill_off_keeps_the_original_cleanup_order():
    chain = build_preprocess("video", False, "strong").chain()
    assert chain is not None
    assert "curves=" not in chain
    assert "hqdn3d=5:4:7:5" in chain


def test_missing_curves_blocks_fill():
    prep = build_preprocess("video", False, "light", available={"hqdn3d", "deblock"}, fill="lift")
    assert "curves" in prep.missing
    assert "curves=" not in (prep.chain() or "")


def test_2k_and_4k_canvas_keep_aspect_and_pad():
    two_k = output_filters("video", "follow", "fit2k")
    four_k = output_filters("video", "follow", "fit4k")
    assert two_k is not None and "pad=2560:1440" in two_k
    assert four_k is not None and "pad=3840:2160" in four_k
    assert "force_original_aspect_ratio=decrease" in two_k


def test_photo_long_edge_targets_do_not_pad():
    chain = output_filters("photo", "follow", "fit4k")
    assert chain is not None
    assert "3840" in chain
    assert "pad=" not in chain


def test_photo_long_edge_cap_does_not_upscale():
    chain = output_filters("photo", "follow", "fit2048")
    assert chain is not None
    assert "min(2048,iw)" in chain
    assert "pad=" not in chain
