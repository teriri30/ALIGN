"""Regression tests for PySide route editing controls."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ALIGN_DISABLE_AUTO_START", "1")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QPushButton

from pyside6_app.main_window import MainWindow
from state import AutoPathSegment, PathPoint


class DummyGeo:
    def is_ready(self):
        return False

    def pixel_distance_m(self, first, second):
        dx = second[0] - first[0]
        dy = second[1] - first[1]
        return (dx * dx + dy * dy) ** 0.5


class ReadyDummyGeo(DummyGeo):
    def is_ready(self):
        return True

    def pixel_to_lonlat(self, x, y):
        return 116.0 + float(x) * 1e-6, 30.0 - float(y) * 1e-6

    def meters_per_pixel(self, _x, _y):
        return 1.0


def _window():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.geo = DummyGeo()
    window._persist_project_state = lambda stage: None
    return window


def _segment(segment_type, status, points):
    segment = AutoPathSegment(segment_type=segment_type, status=status)
    segment.points = [PathPoint(float(x), float(y)) for x, y in points]
    return segment


def test_task_panel_has_route_edit_button_and_signal():
    window = _window()
    called = []
    window.task_panel.route_edit_requested.connect(lambda: called.append(True))

    assert hasattr(window.task_panel, "route_edit_btn")
    window.task_panel.route_edit_btn.click()

    assert called == [True]


def test_prepare_route_editing_keeps_work_polyline_in_control_points():
    window = _window()
    dense = [(float(i), 100.0) for i in range(200)]
    window.state.auto_path = [
        _segment("work", 1, dense),
        _segment("turn_reverse", 4, [(199.0, 100.0), (210.0, 120.0), (220.0, 100.0)]),
    ]

    window._prepare_route_editing()

    # 一条线原则：作业段折线点全部保留（编辑器看到的就是导出的）；
    # 非作业段仍压缩为端点弦。
    assert window.state.path_points == dense + [(220.0, 100.0)]
    assert window.state.path_status == [1] * 199 + [0]


def test_store_path_result_and_route_editor_share_the_same_control_polyline():
    window = _window()
    dense_work = [(float(i), 50.0) for i in range(100)]
    path_result = {
        "full_path": [
            dense_work,
            [(99.0, 50.0), (110.0, 65.0), (120.0, 50.0)],
        ],
        "segment_types": ["work", "turn_reverse"],
        "validation": {"valid": True},
        "is_valid": True,
    }

    window._store_path_result(path_result)
    stored_points = list(window.state.path_points)
    stored_status = list(window.state.path_status)

    window._prepare_route_editing()

    assert window.state.path_points == stored_points
    assert window.state.path_status == stored_status
    # 作业段折线全保留；turn_reverse 非完整重耕，压缩为端点弦。
    assert stored_points == dense_work + [(120.0, 50.0)]
    assert stored_status == [1] * 99 + [0]


def test_finishing_without_route_edits_keeps_automatic_route_provenance():
    """DECISION-019: visiting the editor alone does not change route provenance."""
    window = _window()
    window._store_path_result({
        "full_path": [[(10.0, 20.0), (100.0, 20.0)]],
        "segment_types": ["work"],
        "requested_strategy": "xingguang_waypoints",
        "validation": {"valid": True},
        "is_valid": True,
    })
    before = window._path_result_from_state()
    window._on_route_edit_requested()
    window._on_route_edit_requested()
    assert window._path_result_from_state() == before
    window.close()


def test_route_control_polyline_keeps_work_line_polylines():
    window = _window()
    curved_work = [
        (0.0, 0.0),
        (25.0, 3.0),
        (50.0, -2.0),
        (75.0, 4.0),
        (100.0, 0.0),
    ]
    points, statuses = window._build_route_control_polyline([
        _segment("work", 1, curved_work),
        _segment("turn", 0, [(100.0, 0.0), (108.0, 12.0), (116.0, 0.0)]),
        _segment("work", 1, [(116.0, 0.0), (140.0, -3.0), (160.0, 0.0)]),
    ])

    # 一条线原则：作业折线点一个不丢；转弯压缩为端点弦。
    assert points == [
        (0.0, 0.0),
        (25.0, 3.0),
        (50.0, -2.0),
        (75.0, 4.0),
        (100.0, 0.0),
        (116.0, 0.0),
        (140.0, -3.0),
        (160.0, 0.0),
    ]
    assert statuses == [1, 1, 1, 1, 0, 1, 1]


def test_route_control_polyline_preserves_full_harvested_retrace_vertex():
    window = _window()
    points, statuses = window._build_route_control_polyline([
        _segment("work", 1, [(0.0, 0.0), (10.0, 0.0)]),
        _segment("turn_reverse", 4, [(10.0, 0.0), (0.0, 0.0)]),
        _segment("turn_aux", 4, [(0.0, 0.0), (0.0, 10.0)]),
        _segment("work", 1, [(0.0, 10.0), (10.0, 10.0)]),
    ])

    assert points == [
        (0.0, 0.0),
        (10.0, 0.0),
        (0.0, 0.0),
        (0.0, 10.0),
        (10.0, 10.0),
    ]
    assert statuses == [1, 0, 0, 1]
    window.close()


def test_machine_file_preview_uses_outgoing_status_and_never_joins_volumes():
    window = _window()
    records = [
        {"pixel_x": 0.0, "pixel_y": 0.0, "status": 1},
        {"pixel_x": 5.0, "pixel_y": 0.0, "status": 0},
        {"pixel_x": 5.0, "pixel_y": 5.0, "status": 1},
        {"pixel_x": 20.0, "pixel_y": 20.0, "status": 0},
        {"pixel_x": 25.0, "pixel_y": 20.0, "status": 1},
        {"pixel_x": 25.0, "pixel_y": 25.0, "status": 0},
    ]

    preview = window._build_machine_route_preview(records, {
        "points_per_file": [3, 3],
        "output_files": ["C:/route/004.txt", "C:/route/005.txt"],
    })

    assert preview["point_count"] == 6
    assert preview["file_count"] == 2
    assert preview["path_result"]["segment_types"] == [
        "work", "turn", "turn", "work"
    ]
    assert [
        [(float(x), float(y)) for x, y in edge]
        for edge in preview["path_result"]["full_path"]
    ] == [
        [(0.0, 0.0), (5.0, 0.0)],
        [(5.0, 0.0), (5.0, 5.0)],
        [(20.0, 20.0), (25.0, 20.0)],
        [(25.0, 20.0), (25.0, 25.0)],
    ]
    assert "004.txt…005.txt" in preview["info"]
    window.close()


def test_machine_file_preview_replaces_continuous_route_result_rows():
    """TXT-file view must show only edges that were actually exported."""
    window = _window()
    continuous = window._normalise_path_result({
        "full_path": [
            [(0.0, 0.0), (10.0, 0.0)],
            [(10.0, 0.0), (10.0, 8.0)],
            [(10.0, 8.0), (0.0, 8.0)],
        ],
        "segment_types": ["work", "turn", "work"],
    })
    window.route_info.update_route(continuous)
    assert len(window.route_info._segments) == 3

    preview = window._build_machine_route_preview(
        [
            {"pixel_x": 0.0, "pixel_y": 0.0, "status": 1},
            {"pixel_x": 10.0, "pixel_y": 0.0, "status": 0},
        ],
        {"points_per_file": [2], "output_files": ["C:/route/001.txt"]},
    )
    window._machine_route_preview = preview
    window._show_machine_route_preview(preview)

    assert preview["path_result"]["segment_types"] == ["work"]
    assert len(window.route_info._segments) == 1
    assert window.route_info._segments[0]._label.text() == "作业线 01"
    assert "作业线 1" in window.route_info._summary.toolTip()
    assert "正式调头 0" in window.route_info._summary.toolTip()
    window.close()


def test_continuous_display_uses_solid_direct_turn_for_manual_adjustment():
    window = _window()
    result = window._normalise_path_result({
        "full_path": [
            [(0.0, 0.0), (10.0, 0.0)],
            [(10.0, 0.0), (10.0, 8.0)],
            [(10.0, 8.0), (0.0, 8.0)],
        ],
        "segment_types": ["work", "turn_aux", "work"],
    })

    info, degraded_count = window._canonical_route_display_info(result)

    assert degraded_count == 1
    assert "1条人工可调直连" in info
    assert "不可行直连" not in info
    assert result["full_path"][1] == [(10.0, 0.0), (10.0, 8.0)]
    window.close()


def test_continuous_display_draws_direct_turn_as_solid_connection(monkeypatch):
    from PySide6.QtCore import Qt
    import numpy as np

    window = _window()
    window._tif_rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    drawn = []
    labels = []
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_polyline",
        lambda points, **kwargs: drawn.append((points, kwargs)),
    )
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_text",
        lambda *args, **kwargs: labels.append((args, kwargs)),
    )

    window._show_path(window._normalise_path_result({
        "full_path": [
            [(0.0, 0.0), (10.0, 0.0)],
            [(10.0, 0.0), (10.0, 8.0)],
            [(10.0, 8.0), (0.0, 8.0)],
        ],
        "segment_types": ["work", "turn_aux", "work"],
    }))

    assert drawn[-1][1]["color"] == (70, 120, 255)
    assert drawn[-1][1]["style"] == Qt.SolidLine
    assert not any(
        len(args) > 2 and args[2] == "不可行直连"
        for args, _kwargs in labels
    )
    window.close()


def test_continuous_display_highlights_only_outside_turn_parts(monkeypatch):
    import numpy as np

    window = _window()
    window._tif_rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    window.state.field_boundary = [
        (0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)
    ]
    drawn = []
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_polyline",
        lambda points, **kwargs: drawn.append((points, kwargs)),
    )

    window._show_path(window._normalise_path_result({
        "full_path": [
            [(2.0, 5.0), (4.0, 5.0)],
            [(4.0, 5.0), (8.0, 5.0), (12.0, 5.0), (14.0, 5.0)],
        ],
        "segment_types": ["work", "turn"],
    }))

    turn_draws = [item for item in drawn if item[1].get("width") == 3]
    assert len(turn_draws) == 2
    assert turn_draws[0][0] == [(4.0, 5.0), (8.0, 5.0), (10.0, 5.0)]
    assert turn_draws[0][1]["color"] == (70, 120, 255)
    assert turn_draws[1][0] == [(10.0, 5.0), (12.0, 5.0), (14.0, 5.0)]
    assert turn_draws[1][1]["color"] == (40, 40, 255)
    window.close()


def test_route_display_marks_finish_when_no_exit_point_was_set(monkeypatch):
    """DECISION-007: show the generated finish without inventing an exit input."""
    window = _window()
    window._tif_rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    circles = []
    labels = []
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_circle",
        lambda x, y, **kwargs: circles.append(((float(x), float(y)), kwargs)),
    )
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_text",
        lambda x, y, text, **kwargs: labels.append(((float(x), float(y)), text, kwargs)),
    )

    window._show_path(window._normalise_path_result({
        "full_path": [[(0.0, 0.0), (20.0, 5.0)], [(20.0, 5.0), (45.0, 30.0)]],
        "segment_types": ["work", "turn"],
    }))

    assert window.state.exit_point is None
    assert ((45.0, 30.0), {"radius": 9, "color": (255, 80, 80)}) in circles
    assert any(text == "终点" for _position, text, _kwargs in labels)
    window.close()


def test_generated_finish_is_visible_and_draggable_as_exit_reference():
    window = _window()
    window._service_points_visible = True
    window.state.auto_path_planned = True
    window.state.entry_point = (0.0, 0.0)
    window._pipeline_result = {
        "path": window._normalise_path_result({
            "full_path": [[(0.0, 0.0), (20.0, 0.0)], [(20.0, 0.0), (30.0, 0.0)]],
            "segment_types": ["work", "exit"],
        })
    }

    assert window.state.exit_point is None
    assert window._service_point_value(("exit", 0)) == (30.0, 0.0)
    assert window._service_point_hit_test(30.0, 0.0) == ("exit", 0)

    window._set_service_point_value(("exit", 0), (31.0, 1.0))
    assert window.state.exit_point == (31.0, 1.0)
    window.close()


def test_control_route_projection_includes_entry_connector_for_txt_export():
    window = _window()
    window.state.entry_point = (-5.0, 0.0)
    segments = [
        window._route_segment_from_points(
            [(0.0, 0.0), (20.0, 0.0)], 1, {0: "turn", 1: "work"}
        )
    ]
    points, statuses = window._build_route_control_polyline(segments)

    assert points[:2] == [(-5.0, 0.0), (0.0, 0.0)]
    assert statuses[:2] == [0, 1]
    window.close()


def test_route_edit_insert_delete_drag_and_sync_auto_path():
    window = _window()
    window.state.path_points = [(0.0, 0.0), (10.0, 0.0)]
    window.state.path_status = [1]

    inserted = window._route_edit_insert_point((5.0, 2.0))
    assert inserted == 1
    assert window.state.path_points == [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
    assert window.state.path_status == [1, 1]

    window._route_edit_move_point(1, (5.0, 3.0))
    assert window.state.path_points[1] == (5.0, 3.0)

    window._sync_auto_path_from_editable_route()
    assert window.state.auto_path_planned is True
    assert window.state.auto_path_valid is False
    assert window.state.auto_path[0].segment_type == "work"
    assert len(window.state.auto_path[0].points) == 3

    window._route_edit_delete_point(1)
    assert window.state.path_points == [(0.0, 0.0), (10.0, 0.0)]
    assert window.state.path_status == [1]


def test_route_edit_can_append_free_point_and_create_a_straight_edge():
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "add_point"
    window.state.path_points = [(0.0, 0.0), (10.0, 0.0)]
    window.state.path_status = [1]
    window.state.path_geometry_modes = ["straight"]

    assert window._handle_route_edit_press(100.0, 80.0, 1) is True

    assert window.state.path_points == [
        (0.0, 0.0), (10.0, 0.0), (100.0, 80.0)
    ]
    assert window.state.path_status == [1, 1]
    assert window.state.path_geometry_modes == ["straight", "straight"]
    window.close()


def test_route_edit_switches_one_edge_between_straight_and_turn_preview():
    window = _window()
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0)
    ]
    window.state.path_status = [1, 0]
    window.state.path_geometry_modes = ["straight", "turn"]

    assert window._route_edit_set_segment_geometry_mode(1, 1, "straight") is True
    assert window.state.path_geometry_modes == ["straight", "straight"]
    window._sync_auto_path_from_editable_route()
    straight_turn = next(
        segment for segment in window.state.auto_path
        if segment.segment_type == "turn"
    )
    assert len(straight_turn.points) == 2

    assert window._route_edit_set_segment_geometry_mode(1, 1, "turn") is True
    assert window.state.path_geometry_modes == ["straight", "turn"]
    curved_turn = next(
        segment for segment in window.state.auto_path
        if segment.segment_type == "turn"
    )
    assert len(curved_turn.points) > 2
    window.close()


def test_route_edit_geometry_toolbar_targets_only_the_selected_point_edge():
    window = _window()
    window._route_edit_active = True
    window.state.path_points = [
        (0.0, 0.0), (50.0, 0.0), (100.0, 0.0), (100.0, 30.0)
    ]
    window.state.path_status = [1, 1, 0]
    window.state.path_geometry_modes = ["straight", "straight", "turn"]
    window.state.selected_type = "edge"
    window.state.selected_idx = 1

    window._on_route_edit_tool_requested("toggle_geometry")

    assert window.state.path_geometry_modes == ["straight", "turn", "turn"]
    work_records = [
        record for record in window._route_edit_segment_records()
        if record["type"] == "work"
    ]
    assert len(work_records) == 2
    assert [record["work_index"] for record in work_records] == [0, 0]
    window.close()


def test_stale_plan_worker_result_is_ignored():
    window = _window()
    window.state.project_generation = 5
    window.state.plan_running = True
    window._pipeline_result = {"path": {"sentinel": "current"}}

    window._active_plan_generation = 4
    window._on_plan_worker_done({"path": {"sentinel": "stale"}})

    assert window._pipeline_result == {"path": {"sentinel": "current"}}
    assert window.state.plan_running is True


def test_route_drag_release_commits_geometry_and_invalidates_validation():
    window = _window()
    window._route_edit_active = True
    window._route_drag_idx = 1
    window.state.path_points = [(0.0, 0.0), (5.0, 3.0), (10.0, 0.0)]
    window.state.path_status = [1, 1]
    window.state.auto_path_valid = True
    window._pipeline_result = {
        "path": {
            "full_path": [[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]],
            "validation": {"valid": True},
            "is_valid": True,
        }
    }

    window._on_viewer_mouse_released(5.0, 3.0, 1)

    assert window._route_drag_idx == -1
    assert window.state.auto_path_valid is False
    assert window._pipeline_result["path"]["full_path"][0][1] == (5.0, 3.0)
    assert window._pipeline_result["path"]["validation"]["valid"] is False


def test_route_edit_control_point_drag_is_captured_before_canvas_pan():
    window = _window()
    window._route_edit_active = True
    window.state.path_points = [(0.0, 0.0), (20.0, 0.0)]
    window.state.path_status = [1]

    assert window._service_point_direct_drag_available(0.0, 0.0) is True
    window._on_viewer_mouse_pressed(0.0, 0.0, 1)
    assert window._route_drag_idx == 0
    window._on_viewer_mouse_moved(4.0, 6.0, 1)
    window._on_viewer_mouse_released(4.0, 6.0, 1)

    assert window.state.path_points[0] == (4.0, 6.0)
    assert window._route_drag_idx == -1


def test_route_edit_whole_line_drag_is_captured_before_canvas_pan():
    """DECISION-019: whole-line mode captures the line body, not only its nodes."""
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "move_line"
    window.state.path_points = [(0.0, 0.0), (100.0, 0.0)]
    window.state.path_status = [1]

    assert window._service_point_direct_drag_available(50.0, 0.0) is True
    window._on_viewer_mouse_pressed(50.0, 0.0, 1)
    assert window._route_drag_work_index == 0
    window._on_viewer_mouse_moved(55.0, 8.0, 1)
    window._on_viewer_mouse_released(55.0, 8.0, 1)

    assert window.state.path_points == [(5.0, 8.0), (105.0, 8.0)]
    assert window._route_drag_work_index == -1
    window.close()


def test_edit_route_keeps_protocol_chord_but_simulation_turn_is_curved():
    window = _window()
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (0.0, 30.0)
    ]
    window.state.path_status = [1, 0, 1]

    window._sync_auto_path_from_editable_route()

    # The editable/export projection remains one straight 0-status chord.
    assert window.state.path_points[1:3] == [(100.0, 0.0), (100.0, 30.0)]
    turn = [segment for segment in window.state.auto_path if segment.segment_type == "turn"]
    assert len(turn) == 1
    assert len(turn[0].points) > 2
    displayed = window._pipeline_result["path"]
    displayed_turn = displayed["full_path"][1]
    assert len(displayed_turn) > 2
    assert displayed["control_full_path"][1] == [
        (100.0, 0.0), (100.0, 30.0)
    ]
    assert window._build_anim_segments({}, window.state.auto_path_segments) == window.state.auto_path_segments


def test_dragged_missing_endpoint_reconnects_work_and_turn_without_a_gap():
    """DECISION-016 v13: one shared node owns both the work end and turn start."""
    window = _window()
    window.state.path_points = [
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 30.0),
        (0.0, 30.0),
    ]
    window.state.path_status = [1, 0, 1]

    moved = (118.0, -12.0)
    assert window._route_edit_move_point(1, moved) is True
    window._sync_auto_path_from_editable_route()

    work_before, turn, work_after = window.state.auto_path
    assert work_before.segment_type == "work"
    assert turn.segment_type == "turn"
    assert work_after.segment_type == "work"
    assert len(turn.points) > 2
    assert (work_before.points[-1].pixel_x, work_before.points[-1].pixel_y) == moved
    assert (turn.points[0].pixel_x, turn.points[0].pixel_y) == moved
    assert (
        turn.points[-1].pixel_x,
        turn.points[-1].pixel_y,
    ) == (
        work_after.points[0].pixel_x,
        work_after.points[0].pixel_y,
    )
    displayed = window._pipeline_result["path"]
    assert displayed["full_path"][0][-1] == moved
    assert displayed["full_path"][1][0] == moved
    assert len(displayed["full_path"][1]) > 2
    assert displayed["control_full_path"][1] == [moved, (100.0, 30.0)]
    window.close()


def test_route_editor_can_create_a_complete_route_from_work_lines():
    """DECISION-019: manual editing can create work lines, not just drag points."""
    window = _window()

    assert window._route_edit_add_work_line((0.0, 0.0), (100.0, 0.0)) == 0
    assert window._route_edit_add_work_line((100.0, 30.0), (0.0, 30.0)) == 1
    assert window._route_edit_add_work_line((0.0, 60.0), (100.0, 60.0)) == 2

    assert window.state.path_points == [
        (0.0, 0.0), (100.0, 0.0),
        (100.0, 30.0), (0.0, 30.0),
        (0.0, 60.0), (100.0, 60.0),
    ]
    assert window.state.path_status == [1, 0, 1, 0, 1]
    assert [
        item["points"] for item in window._route_edit_work_records()
    ] == [
        [(0.0, 0.0), (100.0, 0.0)],
        [(100.0, 30.0), (0.0, 30.0)],
        [(0.0, 60.0), (100.0, 60.0)],
    ]
    window.close()


def test_route_editor_moves_deletes_reorders_and_reverses_whole_work_lines():
    """DECISION-019: structural edits reconnect adjacent turns atomically."""
    window = _window()
    for start, end in (
        ((0.0, 0.0), (100.0, 0.0)),
        ((100.0, 30.0), (0.0, 30.0)),
        ((0.0, 60.0), (100.0, 60.0)),
    ):
        window._route_edit_add_work_line(start, end)

    assert window._route_edit_translate_work_line(1, (8.0, -4.0)) is True
    assert window._route_edit_work_records()[1]["points"] == [
        (108.0, 26.0), (8.0, 26.0)
    ]
    assert window._route_edit_reverse_work_line(1) is True
    assert window._route_edit_work_records()[1]["points"] == [
        (8.0, 26.0), (108.0, 26.0)
    ]
    assert window._route_edit_reorder_work_line(1, -1) == 0
    assert window._route_edit_work_records()[0]["points"] == [
        (8.0, 26.0), (108.0, 26.0)
    ]
    assert window._route_edit_delete_work_line(1) is True
    records = window._route_edit_work_records()
    assert len(records) == 2
    assert window.state.path_status == [1, 0, 1]
    window.close()


def test_deleting_to_one_work_line_removes_all_turns_from_canonical_route():
    """The route state must contain exactly what remains in the editor."""
    window = _window()
    for start, end in (
        ((0.0, 0.0), (100.0, 0.0)),
        ((100.0, 30.0), (0.0, 30.0)),
        ((0.0, 60.0), (100.0, 60.0)),
    ):
        window._route_edit_add_work_line(start, end)

    assert window._route_edit_delete_work_line(2) is True
    assert window._route_edit_delete_work_line(1) is True

    assert window.state.path_points == [(0.0, 0.0), (100.0, 0.0)]
    assert window.state.path_status == [1]
    assert len(window.state.auto_path) == 1
    assert len(window.state.auto_path_segments) == 1
    assert window.state.auto_path[0].segment_type == "work"
    assert window._pipeline_result["path"]["segment_types"] == ["work"]
    assert window._pipeline_result["path"]["full_path"] == [
        [(0.0, 0.0), (100.0, 0.0)]
    ]
    window.close()


def test_manual_turn_waypoints_are_preserved_in_canonical_preview():
    """DECISION-019: explicit manual turn geometry is not replaced by an auto bow."""
    window = _window()
    manual_turn = [(100.0, 0.0), (118.0, 12.0), (100.0, 30.0)]
    window.state.path_points = [
        (0.0, 0.0),
        *manual_turn,
        (0.0, 30.0),
    ]
    window.state.path_status = [1, 0, 0, 1]

    window._sync_auto_path_from_editable_route()

    turn = next(
        item for item in window.state.auto_path if item.segment_type == "turn"
    )
    assert [
        (point.pixel_x, point.pixel_y) for point in turn.points
    ] == manual_turn
    assert window._pipeline_result["path"]["full_path"][1] == manual_turn
    window.close()


def test_task_panel_uses_canvas_and_route_results_without_duplicate_tool_grid():
    """DECISION-019: the planning card must not duplicate route-result actions."""
    window = _window()
    panel = window.task_panel

    assert not hasattr(panel, "route_edit_tools")
    panel.set_route_editing_active(True)
    assert panel.route_edit_btn.text() == "完成编辑"
    panel.set_route_editing_active(False)
    assert panel.route_edit_btn.text() == "编辑路线"
    window.close()


def test_route_edit_overlay_preserves_processed_mask_layers(monkeypatch):
    """DECISION-019: route editing is additive and keeps prior mask evidence."""
    window = _window()
    window._tif_rgb = np.zeros((80, 120, 3), dtype=np.uint8)
    body = np.zeros((80, 120), dtype=np.uint8)
    body[10:70, 20:100] = 255
    headland = np.zeros_like(body)
    headland[10:20, 20:100] = 255
    uncertain = np.zeros_like(body)
    uncertain[60:70, 20:100] = 255
    window.state.mask_result = {
        "processed_mask": body,
        "headland_mask": headland,
        "uncertain_residual_mask": uncertain,
    }
    window.state.path_points = [(20.0, 20.0), (100.0, 20.0)]
    window.state.path_status = [1]
    drawn_masks = []
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_mask_overlay",
        lambda mask, x=0, y=0, color=(120, 255, 140), **_kwargs:
        drawn_masks.append((mask, x, y, color)),
    )

    window._draw_route_edit_overlay()

    assert [item[0] for item in drawn_masks] == [headland, uncertain, body]
    assert drawn_masks[-1][3] == (120, 255, 140)
    window.close()


def test_route_editor_two_click_creation_and_direct_drag_move_whole_line():
    """DECISION-019: canvas creation and ordinary work-line drag stay direct."""
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "add_work"

    assert window._handle_route_edit_press(10.0, 20.0, 1) is True
    assert window._route_new_line_start == (10.0, 20.0)
    assert window._handle_route_edit_press(110.0, 20.0, 1) is True
    assert window._route_edit_work_records()[0]["points"] == [
        (10.0, 20.0), (110.0, 20.0)
    ]

    window._route_edit_mode = "select"
    assert window._handle_route_edit_press(60.0, 20.0, 1) is True
    window._on_viewer_mouse_moved(66.0, 29.0, 1)
    window._on_viewer_mouse_released(66.0, 29.0, 1)
    assert window._route_edit_work_records()[0]["points"] == [
        (16.0, 29.0), (116.0, 29.0)
    ]
    window.close()


def test_route_edit_hover_cursor_exposes_nodes_edges_and_empty_canvas():
    """DECISION-019: hover feedback shows which canvas geometry is editable."""
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "select"
    window.state.path_points = [(10.0, 20.0), (110.0, 20.0)]
    window.state.path_status = [1]
    window._sync_drawing_mode()

    window._on_viewer_mouse_moved(10.0, 20.0, 0)
    assert window.image_view.viewer.cursor().shape() == Qt.SizeAllCursor
    window._on_viewer_mouse_moved(60.0, 20.0, 0)
    assert window.image_view.viewer.cursor().shape() == Qt.PointingHandCursor
    window._on_viewer_mouse_moved(60.0, 80.0, 0)
    assert window.image_view.viewer.cursor().shape() == Qt.ArrowCursor
    window.close()


def test_route_drag_uses_dynamic_overlay_without_rebuilding_mask_evidence(monkeypatch):
    """DECISION-019: a drag frame must not rebuild the full mask overlay."""
    window = _window()
    window._route_edit_active = True
    window.state.path_points = [(10.0, 20.0), (110.0, 20.0)]
    window.state.path_status = [1]
    window._route_drag_idx = 0
    dynamic_calls = []
    monkeypatch.setattr(
        window,
        "_draw_route_edit_overlay",
        lambda: pytest.fail("drag frame rebuilt the full evidence overlay"),
    )
    monkeypatch.setattr(
        window,
        "_draw_route_edit_dynamic_overlay",
        lambda **kwargs: dynamic_calls.append(kwargs),
    )

    window._on_viewer_mouse_moved(20.0, 30.0, 1)

    assert window.state.path_points[0] == (20.0, 30.0)
    assert dynamic_calls == [{"lightweight": True}]
    window.close()


def test_empty_route_enters_two_click_work_line_creation_mode():
    """DECISION-019: an empty route remains constructible without an upper tool grid."""
    window = _window()

    window._on_route_edit_requested()

    assert window._route_edit_active is True
    assert window._route_edit_mode == "add_work"
    assert window.image_view.viewer.cursor().shape() == Qt.CrossCursor
    window.close()


def test_hand_draw_route_without_recognition_exports_after_finishing_edit(tmp_path, monkeypatch):
    from PySide6.QtCore import QPointF
    from PySide6.QtTest import QTest

    from pyproj import Transformer
    import rasterio
    from rasterio.transform import from_origin

    from geo import GeoUtils
    from integrity_check import verify_manifest
    from provenance import file_sha256

    source = tmp_path / "field.tif"
    transform = from_origin(440000, 3380000, 1, 1)
    image = np.zeros((220, 220, 3), dtype=np.uint8)
    with rasterio.open(
        source, "w", driver="GTiff", width=220, height=220, count=3,
        dtype="uint8", crs="EPSG:32650", transform=transform,
    ) as dataset:
        dataset.write(image.transpose(2, 0, 1))
    window = _window()
    window.geo = GeoUtils()
    window.geo.set_affine(
        transform, Transformer.from_crs(32650, 4326, always_xy=True), source_crs=32650,
    )
    window._tif_path = str(source)
    window.state.tif_path = str(source)
    window.state.source_sha256 = file_sha256(source)
    window._tif_rgb = image
    window.image_view.set_image(image)
    window.state.field_boundary = [(5, 5), (210, 5), (210, 210), (5, 210)]
    window.state.forbidden_regions_confirmed = True
    window.state.turn_strategy = "xingguang_waypoints"
    window.show()
    QApplication.processEvents()
    viewer = window.image_view.viewer

    def canvas_click(x, y):
        position = viewer.mapFromScene(QPointF(x, y))
        assert viewer.viewport().rect().contains(position)
        QTest.mouseClick(viewer.viewport(), Qt.LeftButton, pos=position)

    panel = window.task_panel
    planning_card = next(card for card in panel._step_cards if panel.route_edit_btn in card._rows)
    panel._on_card_toggled(panel._step_cards.index(planning_card))
    QTest.qWait(planning_card._expand_duration + 20)
    assert panel.route_edit_btn.isVisible() and panel.route_edit_btn.isEnabled()
    QTest.mouseClick(panel.route_edit_btn, Qt.LeftButton)
    assert panel.route_add_turn_btn.isVisible()
    canvas_click(35, 50)
    canvas_click(145, 50)
    panel.route_add_turn_btn.click()
    canvas_click(170, 65)
    canvas_click(170, 85)
    panel.route_add_work_btn.click()
    canvas_click(145, 105)
    canvas_click(35, 105)
    assert window.state.path_status == [1, 0, 0, 0, 1]
    assert [seg.segment_type for seg in window.state.auto_path] == ["work", "turn", "work"]
    assert len(window.state.auto_path[1].points) == 4
    assert window.state.mask_result is None
    QTest.mouseClick(panel.route_add_work_btn, Qt.LeftButton)
    assert window._route_edit_mode == "select"
    QTest.mouseClick(panel.route_add_turn_btn, Qt.LeftButton)
    QTest.keyClick(window, Qt.Key_Escape)
    assert window._route_edit_mode == "select"
    assert window.image_view.viewer.cursor().shape() == Qt.ArrowCursor

    window.state.forbidden_regions = [[(90, 40), (110, 40), (110, 60), (90, 60)]]
    panel.route_edit_btn.click()
    assert window.state.path_validation["valid"] is False
    assert any("禁行区" in issue for issue in window.state.path_validation["issues"])
    with pytest.raises(ValueError, match="硬错误|禁行区"):
        window._prepare_xingguang_export()
    panel.route_edit_btn.click()
    window.state.forbidden_regions = []
    panel.route_edit_btn.click()
    validation = window.state.path_validation.copy()
    assert validation["valid"] is True
    assert validation["crop_mask_geometric_coverage_pct"] is None
    assert validation["rolling_canopy_pct"] is None
    assert not window._route_edit_active

    result, points, _, geometry = window._prepare_xingguang_export()
    assert len(points) == 6
    monkeypatch.setenv("ALIGN_USER_DATA_DIR", str(tmp_path / "data"))
    destination = tmp_path / "output"
    destination.mkdir()
    route = destination / "manual.json"
    manifest = window._write_xingguang_export(route, result, points, geometry)
    assert route.is_file()
    assert list(destination.iterdir()) == [route]
    assert verify_manifest(manifest, verify_sources=True) == []

    import json
    from pathlib import Path

    manifest_path = Path(manifest)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["analysis"]["validation"].pop("crop_evidence_available")
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert verify_manifest(manifest) == [
        "inference provenance record is missing", "mask provenance record is missing",
    ]
    window.close()


def test_route_drag_uses_control_geometry_only_until_release(monkeypatch):
    """DECISION-019: dragging updates the preview without rebuilding curves."""
    window = _window()
    window._route_edit_active = True
    window.state.path_points = [(10.0, 20.0), (110.0, 20.0), (110.0, 50.0)]
    window.state.path_status = [1, 0]
    window._route_drag_idx = 1
    with monkeypatch.context() as patch:
        patch.setattr(
            window, "_simulation_segments_from_control_route",
            lambda *_: pytest.fail("drag frame rebuilt the physical turn preview"),
        )
        window._on_viewer_mouse_moved(120.0, 27.0, 1)
    assert window.state.path_points[1] == (120.0, 27.0)
    assert any(item.pos().x() == 120.0 and item.pos().y() == 27.0
               for item in window._route_edit_dynamic_items)
    window._on_viewer_mouse_released(125.0, 28.0, 1)
    assert window.state.path_points[1] == (125.0, 28.0)
    window.close()


def test_route_editor_appending_work_line_preserves_manual_turn_points():
    """DECISION-019: append only adds the new connector and work edge."""
    window = _window()
    points = [(10, 10), (110, 10), (135, 40), (110, 70), (10, 70)]
    window.state.path_points = points[:]
    window.state.path_status = [1, 0, 0, 1]
    window.state.path_geometry_modes = ["straight", "turn", "turn", "straight"]
    assert window._route_edit_add_work_line((10, 120), (110, 120)) == 2
    assert window.state.path_points == points + [(10, 120), (110, 120)]
    assert window.state.path_status == [1, 0, 0, 1, 0, 1]
    assert window.state.path_geometry_modes[:4] == ["straight", "turn", "turn", "straight"]
    window.close()


def test_manual_turn_point_insertion_keeps_exact_clicked_geometry():
    """DECISION-019: turn control points are free geometry, not line projection."""
    window = _window()
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (0.0, 30.0)
    ]
    window.state.path_status = [1, 0, 1]

    inserted = window._route_edit_insert_point(
        (118.0, 12.0), preserve_position=True, edge_index=1
    )
    window._sync_auto_path_from_editable_route()

    assert inserted == 2
    assert window.state.path_points[2] == (118.0, 12.0)
    turn = next(item for item in window.state.auto_path if item.segment_type == "turn")
    assert [(point.pixel_x, point.pixel_y) for point in turn.points] == [
        (100.0, 0.0), (118.0, 12.0), (100.0, 30.0)
    ]
    window.close()


def test_route_edit_keeps_inserted_work_waypoint_after_exit_and_reopen():
    """DECISION-007/019: exiting the editor must not rebuild the route from the old plan."""
    window = _window()
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (0.0, 30.0)
    ]
    window.state.path_status = [1, 0, 1]
    window._sync_auto_path_from_editable_route()

    window._on_route_edit_requested()
    inserted = window._route_edit_insert_point(
        (50.0, 12.0), preserve_position=True, edge_index=0
    )
    window.state.selected_type = "node"
    window.state.selected_idx = inserted
    window._sync_auto_path_from_editable_route()
    edited_points = list(window.state.path_points)

    window._on_route_edit_requested()
    assert window._route_edit_active is False
    assert window.state.path_points == edited_points

    window._on_route_edit_requested()
    assert window._route_edit_active is True
    assert window.state.path_points == edited_points
    assert (50.0, 12.0) in window.state.path_points
    window.close()


def test_route_edit_control_points_follow_segment_colors_and_alt_insert_does_not_whiten_line(monkeypatch):
    """DECISION-019: node colors follow outgoing status and node selection is local."""
    assert MainWindow._route_edit_control_point_color([1, 0, 1], 0) == (0, 255, 70)
    # The work/turn junction takes the color of the following turn edge.
    assert MainWindow._route_edit_control_point_color([1, 0, 1], 1) == (70, 120, 255)
    assert MainWindow._route_edit_control_point_color([1, 0, 1], 2) == (0, 255, 70)
    # The final node has no outgoing edge and inherits the preceding edge.
    assert MainWindow._route_edit_control_point_color([1, 0, 1], 3) == (0, 255, 70)

    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "select"
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (0.0, 30.0)
    ]
    window.state.path_status = [1, 0, 1]
    line_calls = []
    circle_calls = []
    text_calls = []
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_polyline",
        lambda points, **kwargs: line_calls.append((list(points), kwargs)),
    )
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_circle",
        lambda x, y, **kwargs: circle_calls.append(((x, y), kwargs)),
    )
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_text",
        lambda *args, **kwargs: text_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        "pyside6_app.main_window.QGuiApplication.keyboardModifiers",
        lambda: Qt.AltModifier,
    )

    # Alt-clicking the work segment inserts at its nearest point on the line.
    assert window._handle_route_edit_press(50.0, 0.0, 1) is True
    assert window.state.selected_type == "node"
    assert window.state.path_points[1] == (50.0, 0.0)
    assert not any(kwargs.get("color") == (255, 255, 255) for _points, kwargs in line_calls)
    assert any(kwargs.get("color") == (255, 255, 255) for _point, kwargs in circle_calls)
    assert not any(
        len(args) > 2 and str(args[2]).startswith("作业")
        for args, _kwargs in text_calls
    )
    window.close()


def test_service_endpoint_markers_share_control_point_style_and_follow_deleted_endpoints(
    monkeypatch,
):
    """DECISION-007/019: endpoint markers are shared control-node references."""
    window = _window()
    window._route_edit_active = True
    window._service_points_visible = True
    window.state.path_points = [
        (10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (50.0, 30.0)
    ]
    window.state.path_status = [1, 0, 0]
    window.state.entry_point = (10.0, 10.0)
    window.state.exit_point = (50.0, 30.0)
    window.state.entry_point_locked = True
    window.state.exit_point_locked = True

    assert window._service_point_state_value(("entry", 0)) == (10.0, 10.0)
    assert window._service_point_state_value(("exit", 0)) == (50.0, 30.0)
    assert window._service_point_control_style(("entry", 0))[0] == (0, 255, 70)
    assert window._service_point_control_style(("exit", 0))[0] == (70, 120, 255)

    circles = []
    monkeypatch.setattr(window.image_view.viewer, "clear_overlays", lambda: None)
    monkeypatch.setattr(
        window.image_view.viewer,
        "remove_overlays",
        lambda _items: None,
    )
    monkeypatch.setattr(
        window.image_view.viewer,
        "draw_circle",
        lambda x, y, **kwargs: circles.append(((float(x), float(y)), kwargs)),
    )
    monkeypatch.setattr(window.image_view.viewer, "draw_text", lambda *args, **kwargs: None)
    window._draw_service_points_overlay(clear_first=True)

    endpoint_circles = [
        item for item in circles
        if item[0] in {(10.0, 10.0), (50.0, 30.0)}
    ]
    assert endpoint_circles == [
        ((10.0, 10.0), {"radius": 6, "color": (0, 255, 70)}),
        ((50.0, 30.0), {"radius": 6, "color": (70, 120, 255)}),
    ]

    window._route_edit_delete_point(0)
    assert window.state.entry_point == (30.0, 10.0)
    window._route_edit_delete_point(len(window.state.path_points) - 1)
    assert window.state.exit_point == (30.0, 30.0)
    window.close()


def test_route_endpoint_delete_undo_restores_endpoint_references():
    """Endpoint fallback is part of the same route-edit undo transaction."""
    window = _window()
    window._route_edit_active = True
    window.state.path_points = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
    window.state.path_status = [1, 0]
    window.state.entry_point = (0.0, 0.0)
    window.state.exit_point = (20.0, 0.0)
    window.state.entry_point_locked = True
    window.state.exit_point_locked = True

    window._route_edit_delete_point(0)
    assert window.state.entry_point == (10.0, 0.0)
    window._on_undo()

    assert window.state.path_points == [
        (0.0, 0.0), (10.0, 0.0), (20.0, 0.0)
    ]
    assert window.state.entry_point == (0.0, 0.0)
    assert window.state.exit_point == (20.0, 0.0)
    window.close()


def test_deleted_final_control_node_keeps_automatic_finish_on_new_last_node():
    """An unset exit remains automatic while following the edited last node."""
    window = _window()
    window._route_edit_active = True
    window._service_points_visible = True
    window.state.path_points = [
        (0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)
    ]
    window.state.path_status = [1, 0, 1]
    window.state.entry_point = (0.0, 0.0)
    window.state.entry_point_locked = True
    window.state.exit_point = None
    window.state.auto_path_planned = True

    window._route_edit_delete_point(3)

    assert window.state.exit_point is None
    assert window._service_point_state_value(("exit", 0)) == (20.0, 0.0)
    window.close()


def test_route_redraw_undo_preserves_canvas_zoom_and_center():
    """DECISION-004: route redraws during undo keep the user's current view."""
    window = _window()
    window._tif_rgb = np.zeros((300, 400, 3), dtype=np.uint8)
    window.image_view.set_image(window._tif_rgb)
    viewer = window.image_view.viewer
    viewer.resetTransform()
    viewer.scale(3.5, 3.5)
    viewer.centerOn(180.0, 120.0)
    before_scale = viewer.get_view_scale()
    before_center = viewer.mapToScene(viewer.viewport().rect().center())

    window.state.path_points = [(0.0, 0.0), (100.0, 0.0)]
    window.state.path_status = [1]
    window._sync_auto_path_from_editable_route()
    window.state.save_route_undo("缩放回归")
    window.state.path_points = [(0.0, 0.0), (80.0, 20.0)]
    window._sync_auto_path_from_editable_route()

    window._on_undo()

    after_center = viewer.mapToScene(viewer.viewport().rect().center())
    assert viewer.get_view_scale() == pytest.approx(before_scale, rel=1e-6)
    assert after_center.x() == pytest.approx(before_center.x(), abs=0.5)
    assert after_center.y() == pytest.approx(before_center.y(), abs=0.5)
    window.close()


def test_route_edit_blank_click_clears_node_or_edge_selection(monkeypatch):
    """DECISION-019: empty canvas clicks cancel the active route selection."""
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "select"
    window.state.path_points = [(10.0, 10.0), (100.0, 10.0)]
    window.state.path_status = [1]
    window.state.selected_type = "edge"
    window.state.selected_idx = 0
    redraws = []
    monkeypatch.setattr(window, "_draw_route_edit_overlay", lambda: redraws.append(True))

    assert window._handle_route_edit_press(300.0, 300.0, 1) is True
    assert window.state.selected_type is None
    assert window.state.selected_idx == -1
    assert redraws == [True]
    window.close()


def test_research_path_export_always_uses_txt_extension(monkeypatch, tmp_path):
    """The user-facing research PATH export is always a .txt file."""
    window = _window()
    calls = {}

    def fake_dialog(_parent, title, default, file_filter):
        calls.update(title=title, default=default, file_filter=file_filter)
        return str(tmp_path / "route.path"), "PATH (*.path)"

    monkeypatch.setattr(
        "pyside6_app.main_window.QFileDialog.getSaveFileName",
        fake_dialog,
    )
    monkeypatch.setattr(
        window,
        "_export_candidate_path",
        lambda path: calls.update(exported_path=path),
    )

    window._on_export_path_format()

    assert calls["file_filter"] == "Text (*.txt)"
    assert calls["exported_path"].endswith("route.txt")
    window.close()


def test_visible_add_point_tool_keeps_exact_geometry_on_any_selected_edge():
    """DECISION-019: the visible point tool bends work or turn edges freely."""
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "add_point"
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (0.0, 30.0)
    ]
    window.state.path_status = [1, 0, 1]
    window.state.selected_type = "edge"
    window.state.selected_idx = 0

    assert window._handle_route_edit_press(50.0, 18.0, 1) is True

    assert window.state.path_points[1] == (50.0, 18.0)
    assert window.state.path_status == [1, 1, 0, 1]
    work = next(item for item in window.state.auto_path if item.segment_type == "work")
    assert [(point.pixel_x, point.pixel_y) for point in work.points] == [
        (0.0, 0.0), (50.0, 18.0), (100.0, 0.0)
    ]
    window.close()


def test_add_point_tool_drags_existing_node_without_inserting_duplicate():
    """Dragging an existing control point must never create another point."""
    window = _window()
    window._route_edit_active = True
    window._route_edit_mode = "add_point"
    window.state.path_points = [(0.0, 0.0), (100.0, 0.0)]
    window.state.path_status = [1]
    window.state.selected_type = "edge"
    window.state.selected_idx = 0

    assert window._handle_route_edit_press(0.0, 0.0, 1) is True
    assert window._route_drag_idx == 0
    assert window.state.path_points == [(0.0, 0.0), (100.0, 0.0)]

    window._on_viewer_mouse_moved(12.0, 8.0, 1)
    window._on_viewer_mouse_released(12.0, 8.0, 1)

    assert window.state.path_points == [(12.0, 8.0), (100.0, 0.0)]
    assert window.state.path_status == [1]
    window.close()


def test_structural_route_edit_shortcuts_reverse_undo_and_redo():
    """DECISION-019: low-frequency structural actions use documented shortcuts."""
    window = _window()
    window._route_edit_add_work_line((0.0, 0.0), (100.0, 0.0))
    window._route_edit_add_work_line((100.0, 30.0), (0.0, 30.0))
    original = list(window.state.path_points)
    second = window._route_edit_work_records()[1]
    window.state.selected_type = "edge"
    window.state.selected_idx = second["edge_start"]

    window._route_edit_active = True
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_R, Qt.NoModifier))
    reversed_points = list(window.state.path_points)
    assert reversed_points != original

    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Z, Qt.ControlModifier))
    assert window.state.path_points == original
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Y, Qt.ControlModifier))
    assert window.state.path_points == reversed_points
    window.close()


def test_visible_toggle_switches_the_selected_logical_segment():
    window = _window()
    window.state.path_points = [
        (0.0, 0.0), (50.0, 10.0), (100.0, 0.0), (100.0, 30.0)
    ]
    window.state.path_status = [1, 1, 0]
    window.state.selected_type = "edge"
    window.state.selected_idx = 0

    window._on_route_edit_tool_requested("toggle_status")
    assert window.state.path_status == [0, 0, 0]
    window._on_route_edit_tool_requested("toggle_status")
    assert window.state.path_status == [1, 1, 1]
    window.close()


def test_documented_shortcuts_reorder_set_status_and_delete_work_line():
    window = _window()
    for y in (0.0, 30.0, 60.0):
        window._route_edit_add_work_line((0.0, y), (100.0, y))
    window._route_edit_active = True
    middle = window._route_edit_work_records()[1]
    middle_points = list(middle["points"])
    window.state.selected_type = "edge"
    window.state.selected_idx = middle["edge_start"]

    window.keyPressEvent(
        QKeyEvent(QEvent.KeyPress, Qt.Key_Up, Qt.ControlModifier)
    )
    assert window._route_edit_work_records()[0]["points"] == middle_points

    selected_edge = window._route_edit_work_records()[0]["edge_start"]
    window.state.selected_type = "edge"
    window.state.selected_idx = selected_edge
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_0, Qt.NoModifier))
    assert window.state.path_status[selected_edge] == 0
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_1, Qt.NoModifier))
    assert window.state.path_status[selected_edge] == 1

    window.state.selected_type = "edge"
    window.state.selected_idx = selected_edge
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier))
    assert len(window._route_edit_work_records()) == 2
    window.close()


def test_route_result_edit_cards_expose_linked_actions_and_work_drag_order():
    """DECISION-019: result cards are editable views of the shared route."""
    from pyside6_app.panels import RouteInfoPanel

    app = QApplication.instance() or QApplication([])
    panel = RouteInfoPanel()
    selected = []
    actions = []
    reordered = []
    panel.edit_segment_selected.connect(lambda first, last: selected.append((first, last)))
    panel.edit_action_requested.connect(
        lambda action, first, last: actions.append((action, first, last))
    )
    panel.work_reorder_requested.connect(
        lambda source, target: reordered.append((source, target))
    )
    panel.update_editable_route([
        {
            "segment_index": 0, "type": "work", "status": 1,
            "edge_start": 0, "edge_end": 0, "node_start": 0, "node_end": 1,
            "work_index": 0, "length_m": 100.0, "point_count": 2,
        },
        {
            "segment_index": 1, "type": "turn", "status": 0,
            "edge_start": 1, "edge_end": 2, "node_start": 1, "node_end": 3,
            "work_index": -1, "length_m": 20.0, "point_count": 3,
        },
        {
            "segment_index": 2, "type": "work", "status": 1,
            "edge_start": 3, "edge_end": 3, "node_start": 3, "node_end": 4,
            "work_index": 1, "length_m": 100.0, "point_count": 2,
        },
    ])
    panel.resize(330, 260)
    panel.show()
    app.processEvents()

    assert not panel._edit_hint.isHidden()
    assert len(panel._segments) == 3
    assert [row._label.text() for row in panel._segments] == [
        "作业线 01", "正式调头 01", "作业线 02"
    ]
    assert panel._segments[0].acceptDrops() is True
    assert panel._segments[1].acceptDrops() is False
    assert "add_work_after" in panel._segments[0].available_edit_actions()
    assert "reverse_work" in panel._segments[0].available_edit_actions()
    assert "delete_work" in panel._segments[0].available_edit_actions()
    assert "validate_route" in panel._segments[0].available_edit_actions()
    assert "toggle_segment" in panel._segments[1].available_edit_actions()
    assert "delete_waypoint" in panel._segments[1].available_edit_actions()
    for index, row in enumerate(panel._segments[1:], start=1):
        previous = panel._segments[index - 1]
        assert row.y() >= previous.y() + previous.height()

    panel._segments[1].edit_clicked.emit(1, 2)
    panel._segments[1].trigger_edit_action("toggle_segment")
    panel._segments[1].trigger_edit_action("delete_waypoint", 2)
    panel._segments[0].reorder_requested.emit(0, 1)
    panel.set_edit_selection("edge", 1)

    assert selected == [(1, 2)]
    assert actions == [
        ("toggle_segment", 1, 2),
        ("delete_waypoint", 2, 2),
    ]
    assert reordered == [(0, 1)]
    assert panel._segments[1]._edit_selected is True
    panel.close()


def test_route_result_card_operations_immediately_update_shared_route_and_canvas(monkeypatch):
    """DECISION-019: card mutations update state, list, and canvas atomically."""
    window = _window()
    for y in (0.0, 30.0, 60.0):
        window._route_edit_add_work_line((0.0, y), (100.0, y))
    window._route_edit_active = True
    draws = []
    monkeypatch.setattr(window, "_draw_route_edit_overlay", lambda: draws.append(True))
    window._refresh_route_edit_info_panel()

    window.route_info.edit_segment_selected.emit(0, 0)
    assert (window.state.selected_type, window.state.selected_idx) == ("edge", 0)

    window.route_info.edit_action_requested.emit("add_waypoint", 0, 0)
    assert window.state.path_points[1] == (50.0, 0.0)
    assert window.state.selected_type == "node"
    inserted_node = window.state.selected_idx

    window.route_info.edit_action_requested.emit(
        "delete_waypoint", inserted_node, inserted_node
    )
    assert window.state.path_points[:2] == [(0.0, 0.0), (100.0, 0.0)]

    window.route_info.work_reorder_requested.emit(2, 0)
    assert window._route_edit_work_records()[0]["points"] == [
        (0.0, 60.0), (100.0, 60.0)
    ]

    first = window._route_edit_work_records()[0]
    first_points = list(first["points"])
    window.route_info.edit_action_requested.emit(
        "reverse_work", first["edge_start"], first["edge_end"]
    )
    assert window._route_edit_work_records()[0]["points"] == list(
        reversed(first_points)
    )

    first = window._route_edit_work_records()[0]
    window.route_info.edit_action_requested.emit(
        "delete_work", first["edge_start"], first["edge_end"]
    )
    assert len(window._route_edit_work_records()) == 2

    first = window._route_edit_work_records()[0]
    window.route_info.edit_action_requested.emit(
        "add_work_after", first["edge_start"], first["edge_end"]
    )
    assert window._route_edit_mode == "add_work"
    window._handle_route_edit_press(0.0, 90.0, 1)
    window._handle_route_edit_press(100.0, 90.0, 1)
    assert window._route_edit_work_records()[1]["points"] == [
        (0.0, 90.0), (100.0, 90.0)
    ]
    monkeypatch.setattr(window, "_validate_manual_route", lambda: {"valid": True})
    window.route_info.edit_action_requested.emit("validate_route", 0, 0)
    assert window.lbl_status.text() == "人工路线几何验证通过"
    assert len(draws) >= 7
    window.close()


def test_route_result_card_right_click_switches_the_whole_segment_semantics():
    window = _window()
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0), (110.0, 10.0),
        (100.0, 30.0), (0.0, 30.0),
    ]
    window.state.path_status = [1, 0, 0, 1]
    window._route_edit_active = True

    window.route_info.edit_action_requested.emit("toggle_segment", 1, 2)

    assert window.state.path_status == [1, 1, 1, 1]
    assert window.state.selected_type == "edge"
    assert window.state.selected_idx == 1
    window.close()


def test_manual_route_validation_runs_the_real_shared_validator():
    """DECISION-019: the real footprint validator accepts current manual data."""
    window = _window()
    window.geo = ReadyDummyGeo()
    mask = np.ones((160, 160), dtype=np.uint8) * 255
    window.state.path_points = [
        (10.0, 20.0), (140.0, 20.0),
        (150.0, 35.0), (140.0, 50.0), (10.0, 50.0),
    ]
    window.state.path_status = [1, 0, 0, 1]
    window.state.mask_result = {
        "processed_mask": mask,
        "main_angle": 0.0,
        "wide_bands": [],
    }
    window.state.inference_original_mask = mask
    window.state.forbidden_regions_confirmed = True

    validation = window._validate_manual_route()

    assert validation["route_geometry_source"] == "manual_control_edit_validated"
    assert validation["current_validation_complete"] is True
    assert "total_length_m" in validation
    assert "rolling_canopy_pct" in validation
    assert validation["automatic_planning_provenance_valid"] is False
    window.close()


def test_manual_route_validation_reuses_planner_validator_and_records_source(monkeypatch):
    """DECISION-019: validation certifies manual geometry without auto provenance."""
    window = _window()
    window.geo = ReadyDummyGeo()
    window.state.path_points = [
        (0.0, 0.0), (100.0, 0.0),
        (118.0, 12.0), (100.0, 30.0), (0.0, 30.0),
    ]
    window.state.path_status = [1, 0, 0, 1]
    window.state.mask_result = {
        "processed_mask": np.ones((160, 160), dtype=np.uint8) * 255,
        "main_angle": 0.37,
        "wide_bands": [],
    }
    captured = {}

    def fake_validate_path(full_path, mask, main_angle, **kwargs):
        captured["full_path"] = full_path
        captured["mask"] = mask
        captured["main_angle"] = main_angle
        captured["segment_types"] = kwargs["segment_types"]
        return {
            "valid": False,
            "issues": ["履带越界率 8.0% > 1.0%", "履带离开语义支撑区 51.4% > 5.0%"],
            "total_length_m": 230.0,
            "work_length_m": 200.0,
            "turn_length_m": 30.0,
            "entry_exit_length_m": 0.0,
        }

    monkeypatch.setattr("path_planner.validate_path", fake_validate_path)
    monkeypatch.setattr(
        window, "_manual_route_minimum_turn_radius_m", lambda *_args, **_kwargs: 1.2
    )

    validation = window._validate_manual_route()

    assert captured["main_angle"] == 0.37
    assert captured["segment_types"] == ["work", "turn", "work"]
    assert captured["full_path"][1] == [
        (100.0, 0.0), (118.0, 12.0), (100.0, 30.0)
    ]
    assert validation["valid"] is True
    assert validation["warnings"] == ["履带越界率 8.0% > 1.0%", "履带离开语义支撑区 51.4% > 5.0%"]
    assert validation["errors"] == []
    assert validation["route_geometry_source"] == "manual_control_edit_validated"
    assert validation["automatic_planning_provenance_valid"] is False
    assert window.state.path_provenance == {}
    assert window.state.path_artifact["manual_route"]["schema"] == "align.manual-route.v1"
    restored = window._path_result_from_state()
    assert restored["manual_route_edited"] is True
    assert restored["manual_route_validated"] is True
    window.close()


def test_harvester_dialog_hides_internal_wheelbase_and_source_selector():
    from PySide6.QtWidgets import QLabel
    from pyside6_app.dialogs import HarvesterParamsDialog

    dialog = HarvesterParamsDialog({
        "cutter_width_m": 2.0,
        "cutter_forward_offset_m": 1.35,
        "track_width_m": 0.35,
        "track_gauge_m": 1.30,
        "wheelbase_m": 1.80,
        "track_length_m": 1.70,
        "turn_radius_m": 0.90,
    }, source="user_measured")

    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert "轴距:" not in labels
    assert "参数来源:" not in labels
    assert not hasattr(dialog, "spin_wheelbase")
    assert not hasattr(dialog, "combo_source")
    assert "wheelbase_m" not in dialog.get_params()
