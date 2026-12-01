"""Machine identities bound to route planning and export (DECISION-075).

预设注册表（DECISION-076）：机具预设全自定义——任意编辑、任意添加。
预设 = 名称 + 作业协议 + 农机尺寸；协议决定路线模式约束。内置华南农大与
自研星光两套预设（可编辑、不可删除），用户自定义预设可增删改。新增协议时
在 PROTOCOL_LABELS / PROTOCOL_STRATEGIES 各加一项，界面与校验自动跟随。
"""

from xingguang_export import XINGGUANG_WAYPOINT_MODE


SCAU_MACHINE = "scau"
XINGGUANG_MACHINE = "xingguang"
CUSTOM_MACHINE_PREFIX = "custom_"
REFERENCE_PARAMETER_SOURCE = "preset_reference"

# 协议注册表：当前只开放两种，后续协议在此追加。
PROTOCOL_LABELS = {
    "path_txt": "编号 TXT",
    "xingguang_json": "JSON V1.0",
}
# 协议 -> 默认路线模式；界面仍可选择该协议支持的其他路线模式。
PROTOCOL_STRATEGIES = {
    "path_txt": None,
    "xingguang_json": XINGGUANG_WAYPOINT_MODE,
}
BUILTIN_PRESETS = {
    SCAU_MACHINE: {"label": "华南农大星光农机", "protocol": "path_txt"},
    XINGGUANG_MACHINE: {"label": "自研星光农机", "protocol": "xingguang_json"},
}
# 兼容别名：既有测试与外部调用仍 import 这些名字。
MACHINE_LABELS = {key: item["label"] for key, item in BUILTIN_PRESETS.items()}
MACHINE_PROTOCOLS = {key: item["protocol"] for key, item in BUILTIN_PRESETS.items()}
MACHINE_PROTOCOL_LABELS = PROTOCOL_LABELS

MAX_PRESET_LABEL_LENGTH = 24


def valid_preset_label(label):
    text = str(label or "").strip()
    return text if 0 < len(text) <= MAX_PRESET_LABEL_LENGTH else ""


def resolve_machine_presets(section=None):
    """合并内置预设与用户配置段 -> {key: {label, protocol, builtin}}（有序）。

    配置段中内置键可覆盖 label/protocol；custom_ 前缀键为用户自定义预设，
    必须同时具备合法 label 与已知 protocol 才会注册。
    """
    presets = {
        key: {"label": item["label"], "protocol": item["protocol"], "builtin": True}
        for key, item in BUILTIN_PRESETS.items()
    }
    for key, entry in (section or {}).items():
        if not isinstance(entry, dict):
            continue
        label = valid_preset_label(entry.get("label"))
        protocol = entry.get("protocol")
        protocol = protocol if protocol in PROTOCOL_LABELS else ""
        if key in presets:
            if label:
                presets[key]["label"] = label
            if protocol:
                presets[key]["protocol"] = protocol
        elif str(key).startswith(CUSTOM_MACHINE_PREFIX) and label and protocol:
            presets[str(key)] = {"label": label, "protocol": protocol, "builtin": False}
    return presets


def preset_label(key, presets):
    return (presets.get(key) or {}).get("label") or str(key)


def preset_protocol(key, presets):
    return (presets.get(key) or {}).get("protocol") or BUILTIN_PRESETS[SCAU_MACHINE]["protocol"]


def strategy_for_machine(key, presets):
    """预设 -> 规划时的默认路线模式。"""
    locked = PROTOCOL_STRATEGIES[preset_protocol(key, presets)]
    return locked if locked else "contour"


def machine_for_strategy(strategy, presets=None):
    """路线模式 -> 首个能承载它的预设（state 未记录具体预设时的回退映射）。"""
    presets = presets or resolve_machine_presets(None)
    if strategy == XINGGUANG_WAYPOINT_MODE and XINGGUANG_MACHINE in presets:
        return XINGGUANG_MACHINE
    for key, info in presets.items():
        locked = PROTOCOL_STRATEGIES[info["protocol"]]
        if strategy == XINGGUANG_WAYPOINT_MODE:
            if locked == XINGGUANG_WAYPOINT_MODE:
                return key
        elif locked is None:
            return key
    return SCAU_MACHINE
