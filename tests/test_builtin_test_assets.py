import os
import json
from pathlib import Path

import pytest

from PySide6.QtWidgets import QApplication


def test_builtin_test_image_resolves_to_existing_geotiff():
    from builtin_test_assets import builtin_assets_status, builtin_test_image, builtin_test_models

    path = builtin_test_image()
    if not path:
        pytest.skip("data/tif/result.tif is an optional local demo asset")
    assert os.path.isfile(path)
    # 开发机上是完整 result.tif；安装包/CI 上是随包样例 field_sample.tif
    # （DECISION-054）。两者都算合格的内置测试影像。
    assert os.path.basename(path) in {"result.tif", "field_sample.tif"}
    # 登记在册的权重并非全部随普通 git 分发（M8 权重 >100 MB 不入库），
    # 干净检出时缺该权重就是 partial；配齐才是 available。
    registered = builtin_test_models(existing_only=False)
    all_present = all(os.path.isfile(model["path"]) for model in registered)
    assert builtin_assets_status() == ("available" if all_present else "partial")


def test_builtin_test_models_include_all_registered_trained_best_weights():
    from builtin_test_assets import builtin_test_models

    models = builtin_test_models()
    expected_base = [
        "YOLO11m-seg（内置对比）",
        "YOLO11s-seg（内置对比）",
        "YOLOv8s-seg（内置对比）",
        "YOLO11s-seg（插秧期12m）",
        "YOLO11s-seg（返青期12m）",
        "YOLO11s-seg（返青期30m）",
        "YOLO11s-seg（返青期50m）",
        "YOLO11s-seg（分蘖期12m）",
        "YOLO11s-seg（分蘖期30m）",
        "YOLO11s-seg（插秧期12m｜旧版基线）",
        "YOLO11s-seg（返青期12m｜旧版基线）",
        "YOLO11s-seg（返青期30m｜旧版基线）",
        "YOLO11s-seg（返青期50m｜旧版基线）",
        "YOLO11s-seg（分蘖期12m｜旧版基线）",
        "YOLO11s-seg（分蘖期30m｜旧版基线）",
    ]
    # M8 权重 190 MB 不入普通 git（GitHub 单文件上限 100 MB），本地开发机/带权重的构建环境才有；
    # 干净检出（如 GitHub Actions 的 tests 工作流）里没有该文件时它不应出现在内置列表。
    m8_weight = Path(__file__).resolve().parents[1] / "data" / "models" / "Mask2Former_M8_e061.pt"
    expected = expected_base + (["Mask2Former M8（第61轮 · CUDA）"] if m8_weight.is_file() else [])
    assert [model["name"] for model in models] == expected
    assert len(models) == len(expected)
    assert all(model["path"].endswith(".pt") for model in models)
    assert all(os.path.isfile(model["path"]) for model in models)
    assert all(len(model["sha256"]) == 64 for model in models)


def test_launcher_exposes_builtin_image_independently_of_stale_recent_files(monkeypatch, tmp_path):
    import pyside6_app.launcher as launcher

    stale = tmp_path / "recent.json"
    stale.write_text('["D:/missing/result.tif"]', encoding="utf-8")
    monkeypatch.setattr(launcher, "RECENT_FILE", str(stale))

    entries = launcher.project_entries()
    if launcher.builtin_test_image():
        assert entries[0]["kind"] == "builtin_test"
        assert os.path.splitext(entries[0]["path"])[1].lower() in {".tif", ".tiff"}
        assert os.path.isfile(entries[0]["path"])
    else:
        assert all(entry["kind"] != "builtin_test" for entry in entries)


def test_main_window_merges_trusted_builtin_comparison_models(monkeypatch):
    from pyside6_app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow.__new__(MainWindow)
    monkeypatch.setattr(window, "_builtin_model_dir", lambda: "D:/missing/data/models")
    monkeypatch.setattr(window, "_model_registry", lambda model_dir=None: {})

    models = window._builtin_model_list()
    m8_weight = Path(__file__).resolve().parents[1] / "data" / "models" / "Mask2Former_M8_e061.pt"
    assert len(models) == (16 if m8_weight.is_file() else 15)
    assert all(model.get("trusted_builtin") for model in models)
    assert all(os.path.isfile(model["path"]) for model in models)
    assert window._is_trusted_builtin_model_path(models[0]["path"])
    assert not window._is_trusted_builtin_model_path("D:/untrusted/yolo11m_seg_best.pt")


def test_builtin_assets_report_partial_without_returning_personal_paths(monkeypatch, tmp_path):
    import builtin_test_assets as assets

    image = tmp_path / "result.tif"
    image.write_bytes(b"image")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "yolo11m_seg_best.pt").write_bytes(b"model")
    monkeypatch.setenv("ALIGN_TEST_IMAGE", str(image))
    monkeypatch.setenv("ALIGN_TEST_MODEL_DIR", str(model_dir))

    discovered = assets.discover_builtin_assets()

    assert discovered["status"] == "partial"
    assert discovered["image"] == str(image.resolve())
    assert [model["path"] for model in discovered["existing_models"]] == [
        str((model_dir / "yolo11m_seg_best.pt").resolve())
    ]
    expected_root = model_dir.resolve()
    assert all(Path(model["path"]).parent == expected_root for model in discovered["models"])


def test_builtin_assets_report_missing_when_no_env_or_packaged_asset_exists(monkeypatch, tmp_path):
    import builtin_test_assets as assets

    monkeypatch.delenv("ALIGN_TEST_IMAGE", raising=False)
    monkeypatch.delenv("ALIGN_TEST_MODEL_DIR", raising=False)
    monkeypatch.setattr(assets, "_DEFAULT_TEST_IMAGE", str(tmp_path / "missing.tif"))
    # 随包样例也存在（DECISION-054），要模拟"什么都没有"必须把它也指空
    monkeypatch.setattr(assets, "_SAMPLE_TEST_IMAGE", str(tmp_path / "missing-sample.tif"))
    monkeypatch.setattr(assets, "_DEFAULT_MODEL_DIR", str(tmp_path / "missing-models"))

    discovered = assets.discover_builtin_assets()

    assert discovered["status"] == "missing"
    assert discovered["image"] == ""
    assert discovered["models"] == []


def test_builtin_assets_use_the_model_registry_manifest(monkeypatch, tmp_path):
    import builtin_test_assets as assets

    image = tmp_path / "result.tif"
    image.write_bytes(b"image")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = model_dir / "registry-only.pt"
    model_path.write_bytes(b"model")
    (model_dir / "model_registry.json").write_text(
        json.dumps({
            "models": [{
                "name": "registry-only.pt",
                "display_name": "Registry only",
                "sha256": "a" * 64,
            }],
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("ALIGN_TEST_IMAGE", str(image))
    monkeypatch.setenv("ALIGN_TEST_MODEL_DIR", str(model_dir))

    discovered = assets.discover_builtin_assets()

    assert discovered["models"] == [{
        "name": "Registry only",
        "path": str(model_path.resolve()),
        "sha256": "a" * 64,
        "trusted_builtin": True,
    }]
    assert discovered["status"] == "available"
