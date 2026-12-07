"""源码编码卫生：src/ 里不得出现被双重编码毁掉的中文提示。

背景：历史迁移把 UTF-8 中文按 GBK 解码后又存回源码，个别错误提示因此变成乱码
（还带 Windows 最佳匹配映射产生的私用区字符），用户看到的是一堆无意义符号。
这里做两道检查：
  1. 不允许出现私用区字符（U+E000–U+F8FF）——正常中文不会落到这个区间；
  2. 不允许出现「按 cp936 编码后能被当作 UTF-8 解成另一段中文」的字面量。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
CJK_RUN = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u2100-\u21ff]{3,}")


def _py_files():
    return sorted(SRC.rglob("*.py"))


def test_source_has_no_private_use_characters():
    offenders = []
    for path in _py_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if PRIVATE_USE.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert not offenders, "源码含私用区字符（典型于中文被双重编码）：\n  " + "\n  ".join(offenders)


def test_source_has_no_double_encoded_chinese_literals():
    offenders = []
    for path in _py_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            for match in CJK_RUN.finditer(line):
                chunk = match.group(0)
                try:
                    raw = chunk.encode("cp936")
                except UnicodeEncodeError:
                    continue
                try:
                    decoded = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if decoded != chunk and re.search(r"[\u4e00-\u9fff]{2,}", decoded):
                    offenders.append(
                        f"{path.relative_to(ROOT)}:{number} 现={chunk!r} 应≈{decoded!r}"
                    )
    assert not offenders, "源码含疑似双重编码的中文：\n  " + "\n  ".join(offenders)


def test_recovered_messages_are_readable():
    """回归锚点：这两条提示曾经是乱码，修复后必须是可读中文。"""
    planner = (SRC / "path_planner.py").read_text(encoding="utf-8")
    window = (SRC / "pyside6_app" / "main_window.py").read_text(encoding="utf-8")
    assert "农机兼容路径没有可导出点" in planner
    assert "路径控制点超出影像范围，禁止使用仿射外推坐标" in window
    # 界面画点阈值与导出上限共用协议常量，不再各写一个数字
    assert "if len(waypoints) <= 1000:" not in window
    assert "XINGGUANG_MAX_POINTS" in window


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
