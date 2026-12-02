# -*- coding: utf-8 -*-
"""反直觉交互契约：文案和可操作范围必须与真实行为一致。"""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QListWidgetItem, QPushButton


def _app():
    return QApplication.instance() or QApplication([])


def test_launcher_recent_item_action_does_not_claim_to_delete_file():
    """启动器只移除最近记录，不应把动作叫成会删除原文件。"""
    from pyside6_app.launcher import LauncherDialog

    _app()
    dialog = LauncherDialog()
    assert dialog.recent_remove_button.text() == "移出最近项目"
    assert "不会删除原始影像文件" in dialog.recent_remove_button.toolTip()
    dialog.close()


def test_route_export_dialog_disables_protocol_not_supported_by_current_preset():
    """不能让用户选择一个稍后必然被拒绝的协议。"""
    from pyside6_app.dialogs import RouteExportDialog

    _app()
    dialog = RouteExportDialog(
        preferred_protocol="path_txt", available_protocols=("path_txt",)
    )
    model = dialog.protocol_select.model()
    enabled = [model.item(index).isEnabled() for index in range(model.rowCount())]
    assert enabled == [True, False]
    assert "由当前机具预设决定" in dialog.protocol_hint.text()
    dialog.close()


def test_route_export_dialog_normalizes_unknown_preferred_protocol():
    """恢复旧项目或自定义预设异常时，导出框仍应落到可用协议。"""
    from pyside6_app.dialogs import RouteExportDialog

    _app()
    dialog = RouteExportDialog(preferred_protocol="unknown_protocol")
    assert dialog.protocol() == "path_txt"
    dialog.close()


def test_launcher_recent_remove_is_disabled_without_removable_selection(monkeypatch):
    from pyside6_app import launcher
    from pyside6_app.launcher import LauncherDialog

    _app()
    monkeypatch.setattr(launcher, "project_entries", lambda: [
        {"kind": "builtin_test", "label": "内置测试影像", "path": "builtin.tif"},
    ])
    dialog = LauncherDialog()
    assert dialog.list_widget.currentItem() is None
    assert dialog.recent_remove_button.isEnabled() is False
    item = QListWidgetItem("[内置测试] builtin.tif")
    item.setData(Qt.ItemDataRole.UserRole, "builtin.tif")
    item.setData(Qt.ItemDataRole.UserRole + 1, "builtin_test")
    dialog.list_widget.addItem(item)
    dialog.list_widget.setCurrentItem(item)
    assert dialog.recent_remove_button.isEnabled() is False
    dialog.close()


def test_launcher_recent_remove_is_enabled_only_for_recent_selection(monkeypatch):
    from pyside6_app import launcher
    from pyside6_app.launcher import LauncherDialog

    _app()
    monkeypatch.setattr(launcher, "project_entries", lambda: [
        {"kind": "recent", "label": "最近项目", "path": "field.tif"},
    ])
    monkeypatch.setattr(launcher.os.path, "isfile", lambda path: True)
    dialog = LauncherDialog()
    item = dialog.list_widget.item(0)
    dialog.list_widget.setCurrentItem(item)
    assert dialog.recent_remove_button.isEnabled() is True
    dialog.close()


def test_route_validation_button_explains_that_manual_check_is_optional():
    from pyside6_app.panels import TaskPanel

    _app()
    panel = TaskPanel()
    assert panel.route_validate_btn.text() == "重新检查"
    assert "完成编辑时自动检查" in panel.route_validate_btn.toolTip()
    panel.close()


def test_machine_preset_delete_requires_explicit_confirmation(monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from pyside6_app.dialogs import MachinePresetManagerDialog

    _app()
    presets = {
        "custom_1": {
            "label": "我的机具",
            "protocol": "path_txt",
            "builtin": False,
        }
    }
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.No),
    )
    dialog = MachinePresetManagerDialog(presets)
    dialog._choose("delete")
    assert dialog.action is None
    assert dialog.isVisible() is False
    dialog.close()


def test_model_folder_import_disables_accept_when_nothing_is_checked():
    from PySide6.QtWidgets import QDialog
    from pyside6_app.dialogs import ModelImportDialog

    _app()
    dialog = ModelImportDialog(
        [{"name": "last", "path": "D:/models/last.pt"}], best_only=True
    )
    box = dialog.list_widget.itemWidget(dialog.list_widget.item(0))
    box.setChecked(False)
    accept = next(
        button for button in dialog.findChildren(QPushButton)
        if button.text() == "加入选中模型"
    )
    assert accept.isEnabled() is False
    dialog._accept_selected()
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.close()


def test_model_manager_disables_accept_without_selected_model():
    from PySide6.QtWidgets import QDialog, QPushButton
    from pyside6_app.dialogs import ModelManagerDialog

    _app()
    dialog = ModelManagerDialog([])
    accept = next(button for button in dialog.findChildren(QPushButton) if button.text() == "确定")
    assert accept.isEnabled() is False
    dialog._accept_selected()
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.close()


def test_model_manager_selects_current_model_for_confirmation():
    from PySide6.QtWidgets import QPushButton
    from pyside6_app.dialogs import ModelManagerDialog

    _app()
    dialog = ModelManagerDialog(
        [{"name": "a", "path": "a.pt"}, {"name": "b", "path": "b.pt"}],
        "b.pt",
    )
    assert dialog.list_widget.currentItem().data(Qt.ItemDataRole.UserRole) == "b.pt"
    accept = next(
        button for button in dialog.findChildren(QPushButton) if button.text() == "确定"
    )
    assert accept.isEnabled() is True
    dialog.close()
