import os
import json

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from pyside6_app.dialogs import ModelManagerDialog
from pyside6_app.main_window import MainWindow


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    widget = MainWindow()
    yield widget
    widget.close()
    app.processEvents()


@pytest.mark.parametrize("choice", ["restore", "fresh", "cancel", None])
def test_open_image_respects_saved_project_choice(window, monkeypatch, tmp_path, choice):
    import cache

    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    path = str(tmp_path / "field.tif")
    (tmp_path / "field.tif").write_bytes(b"source")
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    root = tmp_path / "cache" / os.path.basename(cache.project_cache_dir(path))
    root.mkdir(parents=True)
    snapshot = root / "project_state.json"
    annotations = root / "reference_lines.json"
    if choice is not None:
        snapshot.write_text("{}")
    annotations.write_text("{}")
    window._tif_path = "previous.tif"
    window.state.tif_path = window._tif_path
    restored = []
    asked = []
    monkeypatch.setattr(window, "_queue_cache_restore_after_current_worker", restored.append)
    monkeypatch.setattr(window, "_ask_open_saved_project", lambda path: asked.append(path) or choice)

    window._on_tif_load_done({
        "path": path, "rgb": rgb, "full_h": 20, "full_w": 20,
        "display_h": 20, "display_w": 20, "downsample": 1,
    })

    assert asked == ([path] if choice is not None else [])
    assert restored == ([path] if choice == "restore" else [])
    assert window.state.tif_path == ("previous.tif" if choice == "cancel" else path)
    assert snapshot.exists() == (choice in ("restore", "cancel"))
    assert annotations.exists()


def test_manager_protects_builtin_and_removes_custom_registration(window, monkeypatch, tmp_path):
    builtin = str(tmp_path / "builtin.pt")
    external = tmp_path / "external.pt"
    external.write_bytes(b"weights")
    models = [{"name": "内置", "path": builtin}, {"name": "外部", "path": str(external)}]
    monkeypatch.setattr(window, "_builtin_model_list", lambda: models[:1])
    monkeypatch.setattr(window.cfg, "config_path", lambda: str(tmp_path / "config.json"))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    window._merge_model_list(models[1:])
    dialog = ModelManagerDialog(
        window._refresh_builtin_models(), parent=window,
        is_builtin=window._is_builtin_model_for_management,
        remove_model=window._remove_custom_model,
    )
    dialog.list_widget.setCurrentRow(0)
    assert not dialog._remove_button.isEnabled()
    assert not window._remove_custom_model(builtin)
    dialog.list_widget.setCurrentRow(1)
    assert dialog.list_widget.currentItem().data(Qt.UserRole) == str(external)
    dialog._remove_button.click()
    assert dialog.list_widget.count() == 1
    assert window.task_panel.model_combo.findData(str(external)) == -1
    assert window.cfg.section("models").get("custom") == []
    persisted = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert persisted["models"]["custom"] == []
    assert external.read_bytes() == b"weights"
    dialog.close()


def test_model_manager_opens_from_crop_model_selector(window, monkeypatch):
    opened = []
    monkeypatch.setattr(window, "_on_model_manager", lambda: opened.append(True))
    window.task_panel.set_model_options([{"name": "示例", "path": "test.pt"}])
    combo = window.task_panel.model_combo
    index = combo.findData("__MANAGE_MODELS__")
    assert index >= 0
    combo.setCurrentIndex(index)
    assert opened == [True]
    assert combo.currentData() != "__MANAGE_MODELS__"


@pytest.mark.parametrize("label, choice", [
    ("恢复上次内容", "restore"), ("重新处理", "fresh"), ("取消", "cancel"),
])
def test_project_open_prompt_returns_clicked_choice(window, label, choice):
    def click_choice():
        dialog = QApplication.activeModalWidget()
        button = next((item for item in dialog.buttons() if item.text() == label), None)
        if button is None:
            dialog.reject()
        else:
            button.click()

    QTimer.singleShot(0, click_choice)
    assert window._ask_open_saved_project("field.tif") == choice


@pytest.mark.parametrize('failure', ['disk', 'rejected', 'snapshot'])
def test_failed_checkpoint_blocks_switch_until_success(window, monkeypatch, tmp_path, failure):
    # DECISION-090 / DECISION-025. An idle queue does not imply a durable save.
    import cache
    source = tmp_path / 'previous.tif'
    source.write_bytes(b'source')
    path = str(source)
    window.state.tif_path = window._tif_path = path
    monkeypatch.setattr(cache, 'CACHE_ROOT', str(tmp_path / 'cache'))
    started = []
    monkeypatch.setattr(window, '_start_background_worker', lambda *a: started.append(True))

    def fail(*args, **kwargs):
        if failure == 'rejected':
            return False
        raise OSError('disk full')

    with monkeypatch.context() as m:
        if failure == 'snapshot':
            m.setattr(cache, '_build_project_state_payload', fail)
            with pytest.raises(OSError):
                cache.request_project_state_save(path, window.state)
        else:
            m.setattr(cache, '_write_project_state_payload', fail)
            cache.request_project_state_save(path, window.state)
        assert cache.wait_for_project_state_saves(path)
        window._load_tif_path(str(tmp_path / 'next.tif'))
        assert started == []
    assert cache.save_project_state(path, window.state, stage='manual_save')
    window._load_tif_path(str(tmp_path / 'next.tif'))
    assert started == [True]
