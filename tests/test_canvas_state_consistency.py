"""左边任务清单与右边画布必须由同一份状态驱动（用户反复反馈的"左右不同步"）。

2026-10-26 实际反馈：缓存里 ``inference_done=True`` 而 ``mask_processed=False`` 时，
恢复流程先按状态画好识别掩膜与田块边界，随后的一致性兜底又用
``_clear_display_overlay_layers()`` 把这两层一起擦掉，结果是
「左边已经走到第 4 步掩膜优化、右边画布一片空白」。
"""
import numpy as np
import pytest
from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

import cache
from pyside6_app.main_window import MainWindow
from pyside6_app.workers import CacheRestoreWorker
from provenance import file_sha256


def _window():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._tif_rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    window.image_view.set_image(window._tif_rgb)
    window._tif_path = "dummy.tif"
    window.state.tif_path = "dummy.tif"
    return window


def _payload(*, processed_valid, mask_processed):
    return {
        "path": "dummy.tif",
        "saved": {
            "inference_done": True,
            "mask_processed": mask_processed,
            "field_boundary": [[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0]],
        },
        "processed_cache_valid": processed_valid,
        "raw_mask": np.full((8, 8), 255, dtype=np.uint8),
        "raw_ox": 0,
        "raw_oy": 0,
        "processed_mask": None,
        "processed_layers": {},
        "path_cache_valid": False,
    }


def test_restore_without_processed_mask_still_draws_field_and_recognition(monkeypatch):
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)

    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))

    viewer = window.image_view.viewer
    # 状态里"作物识别已完成、田块已圈选"，画布就必须画出这两层证据。
    assert window.state.inference_done is True
    assert window.state.mask_processed is False
    assert viewer.has_overlay_layer("field_boundary")
    assert viewer.has_overlay_layer("raw_mask")
    assert not viewer.has_overlay_layer("processed_mask")
    assert not viewer.has_overlay_layer("centerlines")
    assert window.canvas_state_mismatches() == []
    window.close()


def test_restore_without_processed_mask_advances_task_list_to_mask_step(monkeypatch):
    """左清单与画布讲的是同一件事：识别已完成、掩膜优化可执行。"""
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)

    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))

    rows = window.task_panel._task_widgets
    assert rows["draw_field"]._done is True
    assert rows["segment"]._done is True
    assert rows["process"]._done is False
    assert rows["process"]._action_btn.isEnabled()
    window.close()


def test_invalidating_inference_removes_the_recognition_layer(monkeypatch):
    """反向也要同步：状态里掩膜失效了，画布上就不许还留着识别掩膜。"""
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)
    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))
    viewer = window.image_view.viewer
    assert viewer.has_overlay_layer("raw_mask")

    window._invalidate_analysis_from("inference", "重跑识别")

    assert window.state.mask_raw is None
    assert not viewer.has_overlay_layer("raw_mask")
    # 田块边界属于上游证据层，不该被下游失效连带擦掉
    assert viewer.has_overlay_layer("field_boundary")
    assert window.canvas_state_mismatches() == []
    window.close()


@pytest.mark.parametrize("answer", [QMessageBox.No, QMessageBox.Yes])
def test_reselect_field_prompts_before_changing_the_restored_project(monkeypatch, tmp_path, answer):
    # DECISION-025/038/061: test the actual task-panel button and canvas.
    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)
    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))
    raw = window.state.mask_raw
    boundary = list(window.state.field_boundary)
    source = tmp_path / "field.tif"
    source.write_bytes(b"stable-geotiff-fixture")
    window._tif_path = str(source)
    window.state.safe_update(
        tif_path=str(source),
        source_sha256=file_sha256(str(source)),
        inference_provenance={"fingerprint": "old-inference"},
        mask_provenance={"fingerprint": "old-mask"},
        mask_processed=True,
        mask_result={"processed_mask": raw},
        centerline_catalog={"items": [{"id": "line-1", "centerline": [(2, 3), (12, 3)]}]},
        selected_centerline_ids=["line-1"],
        forbidden_regions=[[(2, 7), (4, 7), (4, 9), (2, 9)]],
        forbidden_regions_confirmed=True,
        entry_point=(2, 3),
        entry_point_locked=True,
    )
    assert cache.save_mask(str(source), raw)
    window._service_points_visible = True
    window._restore_visual_from_state()
    window._sync_task_statuses()
    window.show()
    field_card = window.task_panel._step_cards[1]
    if not field_card._expanded:
        window.task_panel._on_card_toggled(1)
    QTest.qWait(field_card._expand_duration + 20)
    viewer = window.image_view.viewer
    row = window.task_panel._task_widgets["draw_field"]
    assert row._action_btn.isVisible()
    assert row._action_btn.text() == "重选"
    for layer in ("field_boundary", "processed_mask", "centerlines", "forbidden_regions"):
        assert viewer.has_overlay_layer(layer), layer
    undo_count = len(window.state.undo_stack)
    view = viewer.capture_view_state()

    dialogs = []
    timer = QTimer(window)
    timer.setSingleShot(True)

    def answer_confirmation():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            dialogs.append((dialog.text(), dialog.defaultButton() == dialog.button(QMessageBox.No)))
            QTest.mouseClick(dialog.button(answer), Qt.LeftButton)

    timer.timeout.connect(answer_confirmation)
    timer.start(0)
    try:
        QTest.mouseClick(row._action_btn, Qt.LeftButton)
        assert dialogs, "重选按钮应在进入绘制模式前弹出确认框"
        assert "作业线" in dialogs[0][0]
        assert dialogs[0][1]
        if answer == QMessageBox.No:
            assert not window._field_drawing
            assert window.state.field_boundary == boundary
            assert window.state.mask_raw is raw
            assert viewer.has_overlay_layer("centerlines")
            assert len(window.state.undo_stack) == undo_count
            return

        assert window._field_drawing and viewer.drawing_mode
        assert window.state.field_boundary == []
        assert window.state.mask_raw is None and window.state.mask_result is None
        assert window.state.centerline_catalog == {} and not window.state.selected_centerline_ids
        assert window.state.forbidden_regions == [] and window.state.entry_point is None
        assert not viewer._overlay_group
        assert viewer._pixmap is not None
        assert viewer.capture_view_state() == view
        assert row._action_btn.text() == "圈选"
        assert not window.task_panel._task_widgets["centerline_generate"]._done
        assert len(window.state.undo_stack) == undo_count + 1
        assert window._history_checkpoint_timer.isActive()

        window._persist_completed_history_checkpoint()
        assert cache.wait_for_project_state_saves(str(source))
        restored = []
        worker = CacheRestoreWorker(str(source), window.state.source_sha256)
        worker.finished.connect(restored.append)
        worker.run()
        assert restored[0]["status"] == "completed"
        latest = restored[0]["result"]
        assert latest["saved"]["field_boundary"] == []
        assert latest["raw_mask"] is None and not latest["processed_cache_valid"]
        assert latest["saved"]["centerline_catalog"] == {}
        assert latest["history"]["undo_stack"][-1]["label"] == "重新圈选田块"

        window._on_undo()
        assert not window._field_drawing
        assert window.state.field_boundary == boundary
        assert viewer.has_overlay_layer("processed_mask")
        assert viewer.has_overlay_layer("centerlines")
        assert viewer.has_overlay_layer("field_boundary")
    finally:
        timer.stop()
        window.close()


def test_reselect_field_drops_route_preview_and_allows_a_new_boundary(monkeypatch):
    # DECISION-038/061: also cover old caches without a boundary, plus manual routes.
    window = _window()
    window.state.safe_update(
        path_points=[(2, 3), (12, 3)], path_status=[1],
        simulation_done=True, export_done=True,
    )
    window._stale_path_preview = {"full_path": [[(2, 3), (12, 3)]]}
    viewer = window.image_view.viewer
    viewer.begin_overlay_layer("route")
    viewer.draw_line(2, 3, 12, 3)
    viewer.end_overlay_layer()
    answers = []

    def confirm(*args):
        answers.append(args)
        return QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    try:
        window._on_toggle_field_drawing()
        assert len(answers) == 1
        assert window._stale_path_preview is None
        assert window.state.path_points == [] and window.state.path_status == []
        assert not window.state.simulation_done and not window.state.export_done
        assert not viewer.has_overlay_layer("route")
        assert window.canvas_state_mismatches() == []

        for point in ((1, 1), (18, 1), (18, 18), (1, 18), (1, 1)):
            window._on_viewer_mouse_pressed(*point, 1)
        assert not window._field_drawing and not viewer.drawing_mode
        assert len(window.state.field_boundary) == 4
        assert viewer.has_overlay_layer("field_boundary")
        assert not viewer.has_overlay_layer("interaction_field")
        assert not viewer.has_overlay_layer("route")
        window._on_undo()
        assert not window.state.field_boundary and not window.state.path_points
        window._on_undo()
        assert window.state.path_points == [(2, 3), (12, 3)]
    finally:
        window.close()


def test_mismatch_detector_reports_a_canvas_that_lost_its_layers(monkeypatch):
    """检测器不能是空转的：手工擦掉图层后必须能报出来。"""
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)
    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))

    window._clear_display_overlay_layers()

    problems = window.canvas_state_mismatches()
    assert any("田块边界" in item for item in problems)
    assert any("掩膜" in item for item in problems)
    window.close()


def test_repair_redraws_canvas_from_state_and_keeps_the_view(monkeypatch):
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)
    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))
    viewer = window.image_view.viewer
    before = viewer.capture_view_state()
    window._clear_display_overlay_layers()

    repaired = window._repair_canvas_if_state_disagrees(where="test")

    assert repaired is True
    assert viewer.has_overlay_layer("field_boundary")
    assert viewer.has_overlay_layer("raw_mask")
    assert window.canvas_state_mismatches() == []
    after = viewer.capture_view_state()
    assert after["transform"].m11() == pytest.approx(before["transform"].m11())
    # 重绘不能把用户看的位置跳走（亚像素级的边界补齐误差允许）
    assert abs(after["center"].x() - before["center"].x()) < 1.0
    assert abs(after["center"].y() - before["center"].y()) < 1.0
    window.close()

def test_restore_replaces_progress_text_with_a_conclusion(monkeypatch):
    """恢复结束状态条要给结论，不能停在「正在读取逐步操作历史…」。"""
    window = _window()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)
    window.progress_bar.show()

    window._restore_cache_payload(_payload(processed_valid=False, mask_processed=False))

    text = window.status_strip.lbl_phase.text()
    assert "已恢复最近项目" in text
    assert "掩膜优化" in text
    assert window.progress_bar.isHidden() is True
    window.close()
