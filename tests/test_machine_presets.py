"""DECISION-076: 机具预设全自定义（注册表解析、配置校验、面板与管理流程）。"""

import pytest

from harvester_presets import (
    BUILTIN_PRESETS, CUSTOM_MACHINE_PREFIX, SCAU_MACHINE, XINGGUANG_MACHINE,
    machine_for_strategy, preset_label, preset_protocol, resolve_machine_presets,
    strategy_for_machine, valid_preset_label,
)
from xingguang_export import XINGGUANG_WAYPOINT_MODE


def test_resolve_presets_defaults_to_builtins():
    presets = resolve_machine_presets(None)
    assert list(presets) == [SCAU_MACHINE, XINGGUANG_MACHINE]
    assert presets[SCAU_MACHINE]["protocol"] == "path_txt"
    assert presets[XINGGUANG_MACHINE]["protocol"] == "xingguang_json"
    assert all(info["builtin"] for info in presets.values())


def test_resolve_presets_builtin_rename_and_custom_registration():
    presets = resolve_machine_presets({
        SCAU_MACHINE: {"label": "华南农大 4LZ 实测", "params": {}, "sources": {}},
        "custom_1": {
            "label": "我的星光机", "protocol": "xingguang_json",
            "params": {}, "sources": {},
        },
        "custom_2": {"label": "", "protocol": "path_txt"},           # 空名忽略
        "custom_3": {"label": "未知协议机", "protocol": "mqtt_v9"},   # 未知协议忽略
        "rogue": {"label": "坏键", "protocol": "path_txt"},           # 非 custom_ 前缀忽略
    })
    assert presets[SCAU_MACHINE]["label"] == "华南农大 4LZ 实测"
    assert presets["custom_1"] == {
        "label": "我的星光机", "protocol": "xingguang_json", "builtin": False,
    }
    assert "custom_2" not in presets and "custom_3" not in presets
    assert "rogue" not in presets


def test_strategy_and_machine_mapping_follow_protocol():
    presets = resolve_machine_presets({
        "custom_1": {"label": "星光二号", "protocol": "xingguang_json"},
    })
    # 星光协议默认逐点直行，但允许在界面切换到套圈转弯。
    assert strategy_for_machine(SCAU_MACHINE, presets) == "contour"
    assert strategy_for_machine("custom_1", presets) == XINGGUANG_WAYPOINT_MODE
    # 策略反查：自定义星光预设排在内置星光之后，仍回退到内置键。
    assert machine_for_strategy(XINGGUANG_WAYPOINT_MODE, presets) == XINGGUANG_MACHINE
    assert machine_for_strategy("contour", presets) == SCAU_MACHINE


def test_valid_preset_label_rules():
    assert valid_preset_label("  星光 4LZ  ") == "星光 4LZ"
    assert valid_preset_label("") == ""
    assert valid_preset_label("x" * 25) == ""


def test_config_validation_accepts_custom_preset_identity():
    from config import validate_config

    raw = {
        "harvester_presets": {
            "custom_1": {
                "label": "星光二号", "protocol": "xingguang_json",
                "params": {"cutter_width_m": 2.2}, "sources": {},
            }
        }
    }
    validate_config(raw)


@pytest.mark.parametrize("preset", [
    {"label": "", "protocol": "path_txt"},                  # 空名称
    {"label": "x" * 25, "protocol": "path_txt"},            # 超长名称
    {"label": "星光", "protocol": "mqtt_v9"},               # 未知协议
])
def test_config_validation_rejects_bad_custom_identity(preset):
    from config import ConfigValidationError, validate_config

    with pytest.raises(ConfigValidationError):
        validate_config({"harvester_presets": {"custom_1": preset}})


def test_config_validation_rejects_non_custom_prefix_key():
    from config import ConfigValidationError, validate_config

    with pytest.raises(ConfigValidationError, match=CUSTOM_MACHINE_PREFIX):
        validate_config({
            "harvester_presets": {"rogue": {"label": "坏键", "protocol": "path_txt"}}
        })


def test_builtin_preset_params_still_validate():
    from config import ConfigValidationError, validate_config

    with pytest.raises(ConfigValidationError):
        validate_config({
            "harvester_presets": {
                SCAU_MACHINE: {"params": {"cutter_width_m": -1.0}, "sources": {}}
            }
        })


def test_panel_combo_refills_and_locks_by_protocol():
    from PySide6.QtWidgets import QApplication

    from pyside6_app.panels import TaskPanel

    QApplication.instance() or QApplication([])

    panel = TaskPanel()
    presets = resolve_machine_presets({
        "custom_1": {"label": "星光二号", "protocol": "xingguang_json"},
    })
    kept = panel.set_machine_presets(presets, keep_key=SCAU_MACHINE)
    assert kept == SCAU_MACHINE
    assert panel.machine_combo.count() == 3
    assert panel.machine_combo.itemText(2) == "星光二号"

    panel.set_machine_preset("custom_1", presets)
    assert panel.machine_protocol_label.text() == "JSON V1.0"
    assert panel.turn_combo.isEnabled()
    assert panel.turn_combo.itemData(0) == XINGGUANG_WAYPOINT_MODE
    assert panel.turn_combo.itemData(1) == "contour"

    panel.set_machine_preset(SCAU_MACHINE, presets)
    assert panel.turn_combo.isEnabled()
    assert panel.turn_combo.itemData(0) == "contour"
    # 套圈优先，未特殊说明时保持默认（用户口径）。
    assert panel.turn_combo.currentData() == "contour"


def test_manager_dialog_delete_guard_for_builtins(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox

    from pyside6_app.dialogs import MachinePresetManagerDialog

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.Yes),
    )

    presets = resolve_machine_presets(None)
    dialog = MachinePresetManagerDialog(presets)
    dialog.list.setCurrentRow(0)  # 内置华南农大
    dialog._choose("delete")
    assert dialog.action is None  # 内置不可删除

    custom_presets = resolve_machine_presets({
        "custom_1": {"label": "星光二号", "protocol": "xingguang_json"},
    })
    dialog = MachinePresetManagerDialog(custom_presets)
    dialog.list.setCurrentRow(2)  # custom_1
    dialog._choose("delete")
    assert dialog.action == ("delete", "custom_1")


def test_next_custom_preset_key_skips_existing():
    from pyside6_app.main_window import MainWindow

    presets = resolve_machine_presets({
        "custom_1": {"label": "A", "protocol": "path_txt"},
        "custom_2": {"label": "B", "protocol": "path_txt"},
    })
    # 不构造窗口：该方法只读参数与注册表。
    assert MainWindow._next_custom_preset_key(None, presets) == "custom_3"
