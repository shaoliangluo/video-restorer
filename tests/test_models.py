from qingying.models_mgr import DownloadError, download_models, models_ready, source_urls, valid_weight


def test_sources_try_china_mirrors_before_github():
    urls = source_urls("codeformer.pth")
    assert urls[0].startswith("https://gh-proxy.com/https://github.com/")
    assert urls[1].startswith("https://ghfast.top/https://github.com/")
    assert urls[2].startswith("https://ghproxy.net/https://github.com/")
    assert urls[-1] == "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
    assert all(url.endswith("/codeformer.pth") for url in urls)


def test_download_uses_the_next_mirror_when_the_first_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "qingying.models_mgr.MODEL_SPECS",
        (("codeformer.pth", "人脸模型", 10),),
    )
    seen = []

    def fetch(url, target, name, on_progress):
        seen.append(url)
        if "gh-proxy.com" in url or "ghfast.top" in url:
            raise DownloadError("超时")
        target.write_bytes(b"PK" + b"x" * 20)

    download_models(tmp_path, fetch=fetch)
    assert any("ghproxy.net" in url for url in seen)
    assert valid_weight(tmp_path / "codeformer.pth", 10)


def test_existing_file_is_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "qingying.models_mgr.MODEL_SPECS",
        (("codeformer.pth", "人脸模型", 10),),
    )
    (tmp_path / "codeformer.pth").write_bytes(b"PK" + b"x" * 20)

    def fetch(url, target, name, on_progress):
        raise AssertionError("不应再次下载")

    download_models(tmp_path, fetch=fetch)


def test_fill_without_upscale_does_not_need_weights(tmp_path):
    ok, message = models_ready(tmp_path, upscale=1, restore_faces=False)
    assert ok is True
    assert "不需要下载模型" in message


def test_ready_message_tells_user_to_pass_files_without_github(tmp_path):
    ok, message = models_ready(tmp_path, upscale=2)
    assert ok is False
    assert "网盘" in message
    assert "codeformer.pth" in message
