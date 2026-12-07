# -*- coding: utf-8 -*-
"""田界闸门失败在界面上必须读成「下一步做什么」，而不是 Python 异常（DECISION-088）。

用户口径（2026-12-07 实测 v0.4.27）：自动推导把田界收紧后再点生成，界面显示
「路径规划失败: ValueError: 已确认作业线未通过田界校验：5 条候选作业线整条落在
田块边界外」并带 traceback，看不出该回哪一步。这里钉住两件事：
1. 田界闸门（plan 阶段的 "未通过田界校验"）只留闸门原因 + 可执行的下一步；
2. 其它失败照旧保留原始错误文本，不许被这条分支吞掉。
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from pyside6_app.main_window import MainWindow

GATE_ERROR = (
    "ValueError: 已确认作业线未通过田界校验：5 条候选作业线整条落在田块边界外\n"
    "Traceback (most recent call last):\n"
    '  File "path_planner.py", line 10266, in _prepare_confirmed_centerline_plan\n'
)


def _window(tmp_path, monkeypatch):
    import cache

    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    QApplication.instance() or QApplication([])
    window = MainWindow()
    window._active_plan_token = None
    window._active_plan_generation = None
    window._task_cancel_requested = False
    return window


def _failed_payload(error):
    return {"status": "failed", "error": error}


def _log_text(window):
    return "\n".join(str(entry[2]) for entry in window.log_panel._entries)


def test_plan_boundary_gate_failure_is_shown_as_guidance(tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    window.log_panel._entries.clear()

    handled = window._finish_failed_task_completion(
        "plan", _failed_payload(GATE_ERROR), "路径规划", "plan"
    )

    assert handled is True
    text = _log_text(window)
    assert "未通过田界校验" in text
    assert "5 条候选作业线整条落在田块边界外" in text
    assert "ValueError" not in text
    assert "Traceback" not in text
    assert "生成作业线" in text
    assert window.state.plan_running is False


def test_other_plan_failures_keep_the_raw_error_text(tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    window.log_panel._entries.clear()

    raw = "RuntimeError: 栅格写出失败：磁盘已满"
    handled = window._finish_failed_task_completion(
        "plan", _failed_payload(raw), "路径规划", "plan"
    )

    assert handled is True
    text = _log_text(window)
    assert raw in text
    assert "生成作业线" not in text
