"""scripts/publish_release.py：已存在 Release 时先删同名旧资产再重传。"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def test_republish_deletes_stale_same_name_assets_before_upload(monkeypatch, tmp_path):
    import publish_release

    calls = []
    uploads = []
    old_asset = {"id": 11, "name": "align-Setup-0.4.35.exe"}
    other_asset = {"id": 12, "name": "keep.txt"}

    def fake_api(method, url, token, payload=None):
        calls.append((method, url, payload))
        if method == "POST" and url.endswith("/releases"):
            raise RuntimeError("POST releases -> HTTP 422: already_exists")
        if method == "GET" and url.endswith("/releases/tags/v0.4.35"):
            return {
                "id": 7,
                "upload_url": "https://uploads.github.com/repos/o/r/releases/7/assets{?name,label}",
                "html_url": "https://github.com/o/r/releases/tag/v0.4.35",
            }
        if method == "GET" and url.endswith("/releases/7/assets?per_page=100"):
            return [old_asset, other_asset]
        if method == "DELETE":
            return {}
        if method == "PATCH":
            return {"id": 7, "upload_url": "x", "html_url": "https://example.test/release"}
        raise AssertionError(f"unexpected api call {method} {url}")

    monkeypatch.setattr(publish_release, "api", fake_api)
    monkeypatch.setattr(
        publish_release, "upload_asset", lambda url, token, path: uploads.append(Path(path).name)
    )
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_REF_NAME", "v0.4.35")
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "build_info.json").write_text('{"version": "0.4.35"}', encoding="utf-8")
    setup = tmp_path / "align-Setup-0.4.35.exe"
    setup_sha = tmp_path / "align-Setup-0.4.35.exe.sha256"
    zipped = tmp_path / "align-Windows-x64-v0.4.35.zip"
    zip_sha = tmp_path / "align-Windows-x64-v0.4.35.zip.sha256"
    for path in (setup, setup_sha, zipped, zip_sha):
        path.write_text("x", encoding="utf-8")

    code = publish_release.main([str(zipped), str(zip_sha), str(setup), str(setup_sha)])

    assert code == 0
    assert ("DELETE", "https://api.github.com/repos/o/r/releases/assets/11", None) in calls
    assert not any("assets/12" in url for _, url, _ in calls)
    patch = next(p for m, _, p in calls if m == "PATCH")
    assert patch["target_commitish"] == "abc123"
    assert sorted(uploads) == sorted(p.name for p in (setup, setup_sha, zipped, zip_sha))
