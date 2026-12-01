import json
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QDialogButtonBox


SAMPLE = [
    (117.0823781072, 36.8335370302),
    (117.0824339250, 36.8332167839),
    (117.0822363128, 36.8332126655),
    (117.0822125028, 36.8336330287),
]


def _point(lon, lat, pixel_x, pixel_y):
    return dict(lon=lon, lat=lat, pixel_x=pixel_x, pixel_y=pixel_y)


def test_xingguang_headland_turns_are_right_angled_extensions():
    """DECISION-076: 转弯线端点化——延长→横移→进入，两个直角，转向点在田头。"""
    from types import SimpleNamespace
    from path_planner import _connect_xingguang_work_lines

    state = SimpleNamespace(entry_point=None, mask_offset_x=0, mask_offset_y=0)
    lines = [[(0.0, 0.0), (100.0, 0.0)], [(0.0, 10.0), (100.0, 10.0)]]
    segments, kinds, _info = _connect_xingguang_work_lines(
        lines, state, 0.0, extension_m=2.0, mpp=0.05,
    )
    assert kinds == ["work", "turn_approach", "work"]
    turn = segments[1]
    assert len(turn) == 4
    end_prev, p1, p2, start_next = turn
    assert end_prev == (100.0, 0.0)
    assert start_next == (100.0, 10.0)
    # 延长段 2m / 0.05m每像素 = 40px，转向点在两行同一侧的延长线上。
    assert math.dist(end_prev, p1) == pytest.approx(40.0)
    assert math.dist(p2, start_next) == pytest.approx(40.0)

    def _angle_deg(a, b, c):
        v1 = (a[0] - b[0], a[1] - b[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        norm = math.hypot(*v1) * math.hypot(*v2)
        return math.degrees(math.acos(max(-1.0, min(1.0, dot / norm))))

    assert _angle_deg(end_prev, p1, p2) == pytest.approx(90.0, abs=1e-6)
    assert _angle_deg(p1, p2, start_next) == pytest.approx(90.0, abs=1e-6)

    # 延长为 0 或尺度未知时退化为端点直连（DECISION-075 旧行为）。
    segments, _, _ = _connect_xingguang_work_lines(
        lines, state, 0.0, extension_m=0.0, mpp=0.05,
    )
    assert segments[1] == [(100.0, 0.0), (100.0, 10.0)]
    segments, _, _ = _connect_xingguang_work_lines(
        lines, state, 0.0, extension_m=2.0, mpp=0.0,
    )
    assert segments[1] == [(100.0, 0.0), (100.0, 10.0)]


def test_xingguang_turn_extension_stays_short_when_line_ends_are_offset():
    """端点错位时不再靠大幅延长补偿，两侧都受短延伸上限约束。"""
    from types import SimpleNamespace
    from path_planner import _connect_xingguang_work_lines

    state = SimpleNamespace(entry_point=None, mask_offset_x=0, mask_offset_y=0)
    # 第二条线短 60px：snake 排序后两端在同一侧，但轴向错位 60px。
    lines = [[(0.0, 0.0), (200.0, 0.0)], [(0.0, 10.0), (140.0, 10.0)]]
    segments, kinds, _info = _connect_xingguang_work_lines(
        lines, state, 0.0, mpp=0.05,
    )
    assert kinds == ["work", "turn_approach", "work"]
    turn = segments[1]
    assert len(turn) == 4
    end_prev, p1, p2, start_next = turn
    assert end_prev == (200.0, 0.0)
    assert start_next == (140.0, 10.0)
    assert math.dist(end_prev, p1) * 0.05 == pytest.approx(1.1)
    assert math.dist(p2, start_next) * 0.05 == pytest.approx(1.1)
    assert turn[0] == end_prev and turn[-1] == start_next
    assert all(a != b for a, b in zip(turn, turn[1:]))


def test_xingguang_thins_dense_bend_vertices_above_terminal_min_spacing():
    """DECISION-076: 弯曲中心线折点间隔常 <1 m，星光终端要求相邻航点
    严格大于 1 m——规划侧必须抽稀，否则导出协议门禁拒绝整条路线。"""
    from types import SimpleNamespace
    from path_planner import _connect_xingguang_work_lines

    state = SimpleNamespace(entry_point=None, mask_offset_x=0, mask_offset_y=0)
    # 每 10px（0.5 m）一个折点的弯曲作业线，总长 200px = 10 m。
    dense = [(float(i * 10), math.sin(i) * 2.0) for i in range(21)]
    segments, kinds, _info = _connect_xingguang_work_lines(
        [dense], state, 0.0, extension_m=2.0, mpp=0.05,
    )
    assert kinds == ["work"]
    work = segments[0]
    assert work[0] == dense[0] and work[-1] == dense[-1]
    min_px = 1.05 / 0.05
    for index in range(1, len(work)):
        assert math.dist(work[index - 1], work[index]) >= min_px - 1e-9
    assert len(work) < len(dense)


def test_xingguang_plans_straight_transit_without_moving_work_endpoints():
    """DECISION-075: planning produces the terminal geometry before export."""
    from types import SimpleNamespace
    from path_planner import _connect_work_regions

    lines = [[(10, 20), (30, 20), (50, 20)], [(10, 30), (30, 31), (50, 30)]]
    state = SimpleNamespace(entry_point=(110, 220), mask_offset_x=100, mask_offset_y=200)
    segments, kinds, assessment, _ = _connect_work_regions(
        [{"work_lines": lines}], state=state, min_turn_radius_m=10.0,
        turn_strategy="xingguang_waypoints", global_main_angle=0.0,
        config={"include_route_finish_extension": True, "work_line_endpoint_extension_m": 10.0},
    )
    assert segments == [[(10, 20), (50, 20)], [(50, 20), (50, 30)], list(reversed(lines[1]))]
    assert kinds == ["work", "turn_approach", "work"]
    assert assessment["turn_decisions"] == []


def test_xingguang_mode_is_selected_before_planning_and_invalidates_old_path(monkeypatch):
    from pyside6_app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    combo = window.task_panel.machine_combo
    mode_index = combo.findData("xingguang")
    assert mode_index >= 0
    window.state.auto_path_planned = True
    calls = []
    monkeypatch.setattr(window, "_invalidate_analysis_from", lambda stage, reason, **kwargs: calls.append(stage))
    monkeypatch.setattr(window.state, "_persist_history_restore", lambda reason: None)
    combo.activated.emit(mode_index)
    assert calls == ["path"]
    config = window._desktop_path_planning_runtime_config()
    assert config["turn_strategy"] == "xingguang_waypoints"
    assert config["include_route_finish_extension"] is False
    assert window.task_panel.turn_combo.isEnabled()
    assert window.task_panel.turn_combo.count() == 2
    assert window.task_panel.turn_combo.itemData(1) == "contour"
    assert window.task_panel.machine_protocol_label.text() == "JSON V1.0"
    window.task_panel.turn_combo.activated.emit(1)
    assert window.state.turn_strategy == "contour"
    assert window._desktop_path_planning_runtime_config()["include_route_finish_extension"] is False
    window._on_undo()
    assert window.state.turn_strategy == "xingguang_waypoints"
    window._on_undo()
    assert window.task_panel.machine_combo.currentData() == "scau"
    assert window.task_panel.machine_protocol_label.text() == "编号 TXT"
    assert "work_line_endpoint_extension_m" not in window._desktop_path_planning_runtime_config()
    window.close()


def test_xingguang_contour_plan_exports_sampled_turns(tmp_path, monkeypatch):
    """DECISION-075/076: actual contour turns reach a single JSON output."""
    import numpy as np
    from geo import GeoUtils
    from integrity_check import verify_manifest
    from path_planner import _connect_work_regions, global_path_to_geo
    from provenance import file_sha256, make_stage_record
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from pyside6_app.main_window import MainWindow
    from xingguang_export import read_xingguang_route

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._on_machine_preset_changed("xingguang")
    window.task_panel.turn_combo.activated.emit(1)
    config = window._desktop_path_planning_runtime_config()
    assert config["turn_strategy"] == "contour"
    assert config["work_line_endpoint_extension_m"] == 0.0
    geo = GeoUtils()
    geo.set_affine(from_origin(440000, 3380000, 0.1, 0.1),
                   Transformer.from_crs(32650, 4326, always_xy=True), source_crs=32650)
    mask = np.zeros((300, 300), dtype=np.uint8)
    window.state.field_boundary = [(0, 0), (299, 0), (299, 299), (0, 299)]
    path, kinds, assessment, _ = _connect_work_regions(
        [{"work_lines": [[(60.0, y), (240.0, y)] for y in (60.0, 100.0, 140.0, 180.0, 220.0)]}],
        geo=geo, state=window.state, min_turn_radius_m=0.9, turn_strategy=config["turn_strategy"],
        config=config, global_main_angle=0.0, processed_mask=mask,
    )
    assert kinds.count("work") == 5
    assert kinds[-1] == "work"
    assert all(len(segment) > 2 for segment, kind in zip(path, kinds) if kind == "turn")
    result = {"full_path": path, "segment_types": kinds, "requested_strategy": "contour",
              "turn_assessment": assessment, "validation": {"valid": True}}
    geo_points = global_path_to_geo(path, geo, kinds)
    monkeypatch.setattr(window, "_geo_export_payload", lambda *, formal: (result, geo_points))
    source = tmp_path / "source.tif"
    source.write_bytes(b"manifest fixture")
    window._tif_path = str(source)
    window.state.source_sha256 = file_sha256(source)
    for stage in ("inference", "mask", "path"):
        setattr(window.state, f"{stage}_provenance", make_stage_record(stage, "test", {}, []))
    result, points, _, geometry = window._prepare_xingguang_export()
    assert len(points) > sum(len(segment) for segment, kind in zip(path, kinds) if kind == "work")
    assert len(points) < len(geo_points)
    monkeypatch.setenv("ALIGN_USER_DATA_DIR", str(tmp_path / "app-data"))
    output = tmp_path / "output"
    output.mkdir()
    route = output / "contour.json"
    manifest = Path(window._write_xingguang_export(route, result, points, geometry))
    assert list(output.iterdir()) == [route]
    assert len(read_xingguang_route(route)) == len(points)
    assert verify_manifest(manifest) == []
    audit = json.loads(manifest.read_text(encoding="utf-8"))["output"]
    assert audit["path_protocol"]["route_geometry"] == "sampled_contour_polyline"
    assert audit["preview_only"] is True and audit["machine_executable"] is False
    window._tif_path = None
    window.close()


def test_machine_presets_seed_from_active_config_and_save_independently(monkeypatch, tmp_path):
    """DECISION-075: isolate geometry, source, and protocol across machines and restarts."""
    import numpy as np
    from pyside6_app.main_window import MainWindow
    from pyside6_app.task_state import derive_task_statuses
    from work_band_selection import build_centerline_catalog

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"harvester": {"cutter_width_m": 2.25}}), encoding="utf-8")
    monkeypatch.setenv("ALIGN_CONFIG_PATH", str(config_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    combo = window.task_panel.machine_combo
    assert [combo.itemText(index) for index in range(combo.count())] == [
        "华南农大星光农机", "自研星光农机",
    ]
    assert window.state.harvester_params["cutter_width_m"] == 2.25
    assert window._apply_harvester_params({"cutter_width_m": 2.4}, "user_measured")
    catalog = build_centerline_catalog([{
        "region_id": "field", "work_lines": [[(1, 2), (10, 2)], [(1, 4), (10, 4)]],
    }], 0.0)
    selected = ["centerline-002"]
    confirmed = {"selected_ids": selected, "selection_confirmed": True, "selection_origin": "operator"}
    state = window.state
    state.safe_update(
        inference_done=True, mask_processed=True, mask_raw=np.ones((20, 20), dtype=np.uint8),
        mask_result={"processed_mask": np.ones((20, 20), dtype=np.uint8)},
        field_boundary=[(0, 0), (19, 0), (19, 19), (0, 19)],
        centerline_catalog=catalog, selected_centerline_ids=selected,
        centerline_selection_report=confirmed, work_band_catalog=catalog,
        selected_work_band_ids=selected, work_band_selection_report=confirmed,
        entry_point=(1, 4), entry_point_locked=True,
        auto_path_planned=True, auto_path_valid=True, path_validation={"valid": True},
        path_provenance={"fingerprint": "old"}, simulation_done=True, export_done=True,
        anim_active=True, anim_paused=True,
    )
    window.task_panel.update_centerline_selection(catalog, selected)
    monkeypatch.setattr(
        window,
        "_start_centerline_catalog_generation",
        lambda: pytest.fail("切换机具预设不得重新生成已确认中心线"),
    )
    combo.activated.emit(combo.findData("xingguang"))
    assert window.state.harvester_params["cutter_width_m"] == 2.25
    assert "暂用参数" in window.task_panel.params_summary_label.text()
    assert set(window.state.harvester_param_sources.values()) == {"preset_reference"}

    assert window._centerline_state_view() == (catalog, selected, confirmed)
    assert state.work_band_catalog == catalog
    assert state.selected_work_band_ids == selected
    assert state.entry_point == (1, 4) and state.entry_point_locked
    statuses = derive_task_statuses(state, has_image=True)
    assert statuses["centerline_generate"].status == "done"
    assert statuses["centerline_select"].status == "done"
    assert statuses["plan"].status == "available"
    assert not state.auto_path_planned and not state.auto_path_valid
    assert not state.path_validation and not state.path_provenance
    assert not state.anim_active and not state.anim_paused
    assert not state.simulation_done and not state.export_done

    window.state.auto_path_planned = True
    window.state.simulation_done = True
    window.state.export_done = True
    assert window._apply_harvester_params({"cutter_width_m": 2.6, "turn_radius_m": 1.15}, "user_entered")
    assert window._centerline_state_view() == (catalog, selected, confirmed)
    assert not window.state.auto_path_planned
    assert not window.state.simulation_done
    assert not window.state.export_done
    assert window._desktop_path_planning_runtime_config()["min_turn_radius_m"] == 1.15
    window.close()

    restarted = MainWindow()
    assert restarted.state.harvester_params["cutter_width_m"] == 2.4
    assert set(restarted.state.harvester_param_sources.values()) == {"user_measured"}
    combo = restarted.task_panel.machine_combo
    combo.activated.emit(combo.findData("xingguang"))
    assert restarted.state.harvester_params["cutter_width_m"] == 2.6
    combo.activated.emit(combo.findData("scau"))
    assert restarted.task_panel.turn_combo.isEnabled()
    assert restarted.state.turn_strategy == "contour"
    assert restarted.state.harvester_params["cutter_width_m"] == 2.4
    restarted.close()


def test_xingguang_plans_from_confirmed_catalog_without_regenerating(monkeypatch):
    """DECISION-024/072/075: confirmed geometry is the planner input, not just its IDs."""
    from types import SimpleNamespace

    import numpy as np
    import path_planner
    import rasterio
    from pyproj import Transformer
    from geo import GeoUtils
    from work_band_selection import build_centerline_catalog

    mask = np.full((100, 150), 255, dtype=np.uint8)
    line = [(20, 25), (45, 30), (125, 25)]
    catalog = build_centerline_catalog([{
        "region_id": "uniform", "band_ids": [1], "kind": "uniform_spacing",
        "work_lines": [line, [(20, 65), (125, 65)]],
    }], 0.0)
    state = SimpleNamespace(mask_offset_x=100, mask_offset_y=200, entry_point=(120, 225))
    state.field_boundary = [(100, 200), (900, 200), (900, 800), (100, 800)]
    state.harvester_params = {"cutter_width_m": 2.6}
    geo = GeoUtils()
    source = Path(__file__).resolve().parents[1] / "data" / "builtin" / "field_sample.tif"
    with rasterio.open(source) as dataset:
        geo.set_affine(dataset.transform, Transformer.from_crs(dataset.crs, 4326, always_xy=True), dataset.crs)

    def unexpected_regeneration(*args, **kwargs):
        pytest.fail("planning must not regenerate the confirmed catalog")

    monkeypatch.setattr(path_planner, "prepare_operator_centerline_plan", unexpected_regeneration)
    result = path_planner.plan_path([], mask, 0.0, geo=geo, state=state, config={
        "turn_strategy": "xingguang_waypoints", "selected_centerline_ids": ["centerline-001"],
        "_confirmed_centerline_catalog": catalog,
    })

    assert result["layout"]["centerline_catalog"] == catalog
    assert result["layout"]["centerline_selection"]["selected_ids"] == ["centerline-001"]
    assert result["planning_factors"]["harvester"]["cutter_width_m"] == 2.6
    work_segments = [
        segment for segment, kind in zip(result["full_path"], result["segment_types"]) if kind == "work"
    ]
    # DECISION-076：规划侧按星光终端 >1 m 点距抽稀——端点保持不动，
    # 间隔不足 1.05 m 的中间折点被移除（本固件中 25px≈0.29m 的中点被抽掉）。
    assert work_segments == [[(x + 100, y + 200) for x, y in (line[0], line[-1])]]
    mpp = geo.meters_per_pixel(75, 50)
    for segment in work_segments:
        for index in range(1, len(segment)):
            assert math.dist(segment[index - 1], segment[index]) * mpp > 1.0


def test_legacy_waypoint_project_does_not_carry_over_measured_sources(monkeypatch):
    """DECISION-075: old waypoint routes did not have an independent machine preset."""
    from pyside6_app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    monkeypatch.setattr(window, "_sync_cache_model_identity", lambda: True)
    monkeypatch.setattr(window, "_restore_visual_from_state", lambda: None)
    window._restore_cache_payload({
        "path": "dummy.tif",
        "saved": {
            "turn_strategy": "xingguang_waypoints",
            "turn_strategy_user_selected": True,
            "harvester_params": {"cutter_width_m": 2.25},
            "harvester_param_sources": {"cutter_width_m": "user_measured"},
            "harvester_params_confirmed": True,
            "auto_path_planned": True,
            "auto_path": [{"points": [[0, 0], [10, 0]], "segment_type": "work", "length_m": 10.0}],
        },
        "processed_cache_valid": False,
        "path_cache_valid": True,
    })
    assert window.task_panel.machine_combo.currentData() == "xingguang"
    assert window.state.harvester_params["cutter_width_m"] == 2.25
    assert set(window.state.harvester_param_sources.values()) == {"preset_reference"}
    assert window.state.auto_path_planned is False
    assert not window.state.auto_path
    window.close()


def test_xingguang_plan_checks_final_points_and_uses_same_vertices_for_export(monkeypatch):
    """DECISION-075: validate and export the planned vertices using a real GeoTIFF affine."""
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from geo import GeoUtils
    import path_planner
    from pyside6_app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    geo = GeoUtils()
    source = Path(__file__).resolve().parents[1] / "data" / "builtin" / "field_sample.tif"
    with rasterio.open(source) as dataset:
        geo.set_affine(dataset.transform, Transformer.from_crs(dataset.crs, 4326, always_xy=True), dataset.crs)
    window.geo = geo
    state = window.state
    state.turn_strategy = "xingguang_waypoints"
    state.mask_offset_x, state.mask_offset_y = 100, 200
    state.entry_point = (250, 350)
    # 边界覆盖全局（含偏移）坐标下的作业线与田头延长区。
    state.field_boundary = [(150, 300), (1000, 300), (1000, 600), (150, 600)]
    mask = np.full((600, 800), 255, dtype=np.uint8)
    state.mask_raw = mask
    lines = [[(150, 150), (650, 150)], [(150, 350), (650, 350)]]

    def prepared(*args, config, **kwargs):
        return dict(work_lines=lines, work_regions=[{"work_lines": lines}], planned_mask=mask,
                    planning_bands=[], layout={}, executed_config=config)

    monkeypatch.setattr(path_planner, "prepare_operator_centerline_plan", prepared)
    result = path_planner.plan_path([], mask, 0.0, geo=geo, state=state)
    # DECISION-076: 转弯线端点化——两行之间多出延长/横移两个转向航点。
    assert result["validation"]["xingguang_waypoint_count"] == 6
    assert not result["validation"].get("xingguang_protocol_issue")
    assert result["machine_executable"] is False
    monkeypatch.setattr(window, "_geo_export_payload", lambda *, formal: (result, result["geo_points"]))
    _, points, _, _ = window._prepare_xingguang_export()
    pixels = [(point["pixel_x"], point["pixel_y"]) for point in points]
    assert pixels[0] == (250, 350)
    assert pixels[1] == (750, 350)
    assert pixels[4] == (750, 550)
    assert pixels[5] == (250, 550)
    # 转向点在两行同一侧的延长线上：横坐标越出作业端点，纵坐标与行端点对齐。
    assert pixels[2][0] > 750 and pixels[2][1] == 350
    assert pixels[3][0] == pixels[2][0] and pixels[3][1] == 550
    extension_px = pixels[2][0] - 750
    assert extension_px == pytest.approx(1.1 / geo.meters_per_pixel(750, 350), rel=0.05)
    # 禁行区挡在延长线的横移段上（右转角在 x=750+extension_px 处）。
    turn_x = pixels[2][0]
    state.forbidden_regions = [
        [(turn_x - 5, 430), (turn_x + 5, 430), (turn_x + 5, 450), (turn_x - 5, 450)]
    ]
    blocked = path_planner.plan_path([], mask, 0.0, geo=geo, state=state)
    assert blocked["validation"]["valid"] is False
    assert "禁行区" in blocked["validation"]["xingguang_protocol_issue"]
    window.close()


def test_xingguang_simulation_rotates_at_the_waypoint(monkeypatch):
    """DECISION-012/075: turn at the waypoint with no advance along the next leg."""
    from types import SimpleNamespace
    import workflow
    from state import AppState, AutoPathSegment, PathPoint

    state = AppState()
    state.turn_strategy = "xingguang_waypoints"
    geo = SimpleNamespace(pixel_distance_m=math.dist)
    engine = workflow.AnimationEngine(state, geo)
    now = [0.0]
    monkeypatch.setattr(workflow.time, "time", lambda: now[0])
    engine.setup([AutoPathSegment(points=[PathPoint(0, 0), PathPoint(10, 0), PathPoint(10, 10)])])
    engine.seek_ratio(0.4999)
    assert engine.get_interpolated_position()[1] == pytest.approx(0.0)
    now[0] += 0.1
    engine.advance()
    now[0] += 0.1
    engine.advance()
    position, heading = engine.get_interpolated_position()
    assert position == (10, 0)
    assert 0 < heading < math.pi / 2
    for _ in range(10):
        now[0] += 0.1
        engine.advance()
    position, heading = engine.get_interpolated_position()
    assert position[0] == 10 and position[1] > 0
    assert heading == pytest.approx(math.pi / 2)


def test_xingguang_sample_round_trips_without_extra_fields(tmp_path):
    from xingguang_export import read_xingguang_route, write_xingguang_route

    destination = tmp_path / "path.json"
    write_xingguang_route(destination, SAMPLE)

    assert destination.read_bytes() == (
        b'{\n  "points": [\n'
        b'    [117.0823781072, 36.8335370302],\n'
        b'    [117.0824339250, 36.8332167839],\n'
        b'    [117.0822363128, 36.8332126655],\n'
        b'    [117.0822125028, 36.8336330287]\n  ]\n}\n'
    )
    assert read_xingguang_route(destination) == SAMPLE
    with pytest.raises(FileExistsError):
        write_xingguang_route(destination, SAMPLE[::-1])
    assert read_xingguang_route(destination) == SAMPLE


def test_xingguang_rejects_skipped_points_before_writing(tmp_path):
    from xingguang_export import write_xingguang_route

    destination = tmp_path / "path.json"
    with pytest.raises(ValueError, match="1 米"):
        write_xingguang_route(destination, [SAMPLE[0], (SAMPLE[0][0] + 0.000001, SAMPLE[0][1])])
    assert not destination.exists()


def test_xingguang_allows_continuous_named_routes_in_the_same_folder(tmp_path):
    from xingguang_export import suggest_xingguang_route_path, write_xingguang_route

    first = suggest_xingguang_route_path(tmp_path, date="20261201")
    assert first.name == f"作业路线_{tmp_path.name}_20261201.json"
    write_xingguang_route(first, SAMPLE)

    second = suggest_xingguang_route_path(tmp_path, date="20261201")
    assert second.name == f"作业路线_{tmp_path.name}_20261201_02.json"
    write_xingguang_route(second, SAMPLE[::-1])

    assert first.exists() and second.exists()
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_xingguang_route_filename_sanitizes_folder_name(tmp_path):
    from xingguang_export import suggest_xingguang_route_path, validate_xingguang_filename

    folder = tmp_path / "田块 A (东区)"
    folder.mkdir()
    route = suggest_xingguang_route_path(folder, date="20261201")
    assert route.name == "作业路线_田块_A_东区_20261201.json"
    validate_xingguang_filename(route)


def test_xingguang_chooses_folder_and_writes_one_new_route_per_export(tmp_path, monkeypatch):
    from datetime import date
    from PySide6.QtWidgets import QDialog
    from integrity_check import verify_manifest
    from provenance import file_sha256, make_stage_record
    from pyside6_app import main_window
    from xingguang_export import format_xingguang_route, read_xingguang_route

    app = QApplication.instance() or QApplication([])
    data_root = tmp_path / "app-data"
    monkeypatch.setenv("ALIGN_USER_DATA_DIR", str(data_root))
    window = main_window.MainWindow()
    source = tmp_path / "image.tif"
    source.write_bytes(b"manifest fixture")
    window._tif_path = str(source)
    window.state.source_sha256 = file_sha256(source)
    folder = tmp_path / "东区田块"
    for stage in ("inference", "mask", "path"):
        setattr(window.state, f"{stage}_provenance", make_stage_record(stage, "test", {}, []))
    folder.mkdir()
    previous = folder / "previous.JSON"
    previous.write_bytes(format_xingguang_route(SAMPLE[::-1]).encode("utf-8"))
    original = previous.read_bytes()

    points = [_point(*coordinate, i * 10, 0) for i, coordinate in enumerate(SAMPLE)]
    monkeypatch.setattr(window, "_prepare_xingguang_export", lambda: ({}, points, [], {}))
    monkeypatch.setattr(main_window.XingguangRoutePreviewDialog, "exec", lambda self: QDialog.Accepted)
    picker_starts = []
    selections = iter([str(folder), str(folder), ""])

    def choose(_parent, _title, directory=""):
        picker_starts.append(Path(directory))
        return next(selections)

    monkeypatch.setattr(main_window.QFileDialog, "getExistingDirectory", choose)
    errors = []
    monkeypatch.setattr(window, "_show_geo_export_error", lambda _name, error: errors.append(error))
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", lambda *args: ("", ""))

    try:
        for _ in range(3):
            window._on_export_xingguang_route()
        assert not errors
        assert picker_starts == [tmp_path, folder, folder]
        base = f"作业路线_东区田块_{date.today():%Y%m%d}"
        routes = [folder / f"{base}.json", folder / f"{base}_02.json"]
        assert set(folder.iterdir()) == {previous, *routes}
        assert previous.read_bytes() == original
        assert all(read_xingguang_route(path) == SAMPLE for path in routes)
        manifests = list((data_root / "export-audit" / "xingguang").rglob("*.manifest.json"))
        assert {path.name for path in manifests} == {path.name + ".manifest.json" for path in routes}
        assert all(verify_manifest(path) == [] for path in manifests)
    finally:
        window.close()


def test_xingguang_enforces_1000_point_limit_at_preview_write_and_readback(tmp_path):
    """DECISION-075: limit the final route even when every coordinate is valid."""
    from xingguang_export import prepare_xingguang_route, read_xingguang_route, write_xingguang_route

    points = [(117 + index * 0.00002, 36.0) for index in range(1001)]
    route = tmp_path / "path.json"
    write_xingguang_route(route, points[:1000])
    assert len(read_xingguang_route(route)) == 1000

    export_file = tmp_path / "oversize.json"
    with pytest.raises(ValueError, match="1001.*1000.*地块"):
        write_xingguang_route(export_file, points)
    assert not export_file.exists()

    segment = [_point(*point, index, index % 2) for index, point in enumerate(points)]
    with pytest.raises(ValueError, match="1001.*1000.*地块"):
        prepare_xingguang_route([segment], ["work"])

    rows = [f"[{lon:.10f},{lat:.10f}]" for lon, lat in points]
    export_file.write_text('{"points":[' + ",".join(rows) + "]}", encoding="utf-8")
    with pytest.raises(ValueError, match="1001.*1000.*地块"):
        read_xingguang_route(export_file)


def test_xingguang_checks_file_size_in_bytes_at_readback(tmp_path):
    from xingguang_export import format_xingguang_route, read_xingguang_route

    route = tmp_path / "path.json"
    payload = format_xingguang_route(SAMPLE).encode("utf-8").ljust(1_000_000, b" ")
    route.write_bytes(payload)
    assert read_xingguang_route(route) == SAMPLE

    route.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="1 MB"):
        read_xingguang_route(route)


def test_xingguang_reports_duplicate_coordinate_positions(tmp_path):
    from xingguang_export import write_xingguang_route

    route = tmp_path / "path.json"
    with pytest.raises(ValueError, match="第 3 点.*第 1 点.*重复"):
        write_xingguang_route(route, [SAMPLE[0], SAMPLE[1], SAMPLE[0]])
    assert not route.exists()


def test_xingguang_dialog_reports_over_limit_before_asking_for_filename(monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from pyside6_app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    pixels = [(index, index % 2) for index in range(1001)]
    points = [_point(117 + index * 0.00002, 36.0, *pixel) for index, pixel in enumerate(pixels)]
    window.state.turn_strategy = "xingguang_waypoints"
    path_result = {"full_path": [pixels], "segment_types": ["work"],
                   "requested_strategy": "xingguang_waypoints"}
    failures = []

    def fail_file_dialog(*args, **kwargs):
        pytest.fail("超限路线不应进入保存对话框")

    monkeypatch.setattr(window, "_geo_export_payload", lambda *, formal: (path_result, points))
    monkeypatch.setattr(window, "_show_geo_export_error", lambda mode, error: failures.append((mode, str(error))))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", fail_file_dialog)
    window._on_export_xingguang_route()
    assert len(failures) == 1
    assert failures[0][0] == "星光 JSON"
    assert "1001 个航点" in failures[0][1]
    assert "最多 1000 个" in failures[0][1]
    window.hide()


@pytest.mark.parametrize("content", [
    b'\xef\xbb\xbf{"points": [[117.0, 36.0], [117.01, 36.01]]}',
    b'{"points": [[117e0, 36.0], [117.01, 36.01]]}',
    b'{"points": [["117.0", 36.0], [117.01, 36.01]]}',
    b'{"points": [[117.0000000, 36.0000000], [117.0100000, 36.0100000]], "version": "1.0"}',
    b'{"Points": [[117.0000000, 36.0000000], [117.0100000, 36.0100000]]}',
    b'{"points": [[117.0000000, 36.0000000], [117.0100000, 36.0100000],]}',
    b'{"points": [[117.0000000, 36.0000000], [117.01000000, 36.0100000]]}',
    b'{"points": [[36.0000000, 117.0000000], [117.0100000, 36.0100000]]}',
    b'{"points": [[117.0000000, 36.0000000]]}',
    b'{"points": [[117.0000000, 36.0000000], [117.0100000, 36.0100000]]} {}',
])
def test_xingguang_readback_rejects_invalid_protocol(tmp_path, content):
    from xingguang_export import read_xingguang_route

    destination = tmp_path / "path.json"
    destination.write_bytes(content)
    with pytest.raises(ValueError):
        read_xingguang_route(destination)


def test_xingguang_preserves_segment_ends_and_allows_selected_contour_turn():
    """Curved connector geometry is retained only for the selected contour mode."""
    from xingguang_export import prepare_xingguang_route

    start = _point(117.0, 36.0, 0, 0)
    sample = _point(117.000001, 36.0, 1, 0)
    junction = _point(117.0001, 36.0, 100, 0)
    end = _point(117.0001, 36.0001, 100, 100)
    curve = _point(117.00011, 36.00005, 110, 50)

    assert prepare_xingguang_route([[start, sample, junction], [junction, end]], ["work", "turn"]) == [
        start, junction, end,
    ]
    with pytest.raises(ValueError, match="第 2 段.*曲线"):
        prepare_xingguang_route([[start, junction], [junction, curve, end]], ["work", "turn"])
    assert prepare_xingguang_route(
        [[start, junction], [junction, curve, end]],
        ["work", "turn"],
        allow_curved_turns=True,
    ) == [start, junction, curve, end]
    close_to_junction = _point(117.000101, 36.000001, 101, 1)
    with pytest.raises(ValueError, match="1 米"):
        prepare_xingguang_route(
            [[start, junction], [junction, close_to_junction, curve, end]],
            ["work", "turn"], allow_curved_turns=True, preserve_vertices=True,
        )
    with pytest.raises(ValueError, match="第 2 段.*不连续"):
        prepare_xingguang_route([[start, sample], [junction, end]], ["work", "turn"])


@pytest.mark.parametrize("offset_m, preserve, can_merge", [
    (0.0016, False, True), (0.1, False, False), (0.0, True, False),
])
def test_xingguang_contour_merges_short_straight_approach_joints(offset_m, preserve, can_merge):
    """DECISION-075/076: merge automatic redundant joints, not corners or manual vertices."""
    from xingguang_export import _GEOD, prepare_xingguang_route

    def point(x, y):
        lon, lat, _ = _GEOD.fwd(117.0, 36.0, 90, x)
        lon, lat, _ = _GEOD.fwd(lon, lat, 0, y)
        return _point(lon, lat, x, y)

    start, join, anchor, end = [point(x, y) for x, y in
                                [(0, 0), (3, offset_m), (3.23, 0), (3.23, 4)]]
    segments = [[start, join], [join, anchor], [anchor, end]]
    kinds = ["work", "turn_approach", "turn"]
    if can_merge:
        assert prepare_xingguang_route(segments, kinds, allow_curved_turns=True) == [start, anchor, end]
        assert prepare_xingguang_route(
            [[join, anchor], [anchor, point(8, 0)]], ["turn_approach", "work"],
            allow_curved_turns=True,
        ) == [join, point(8, 0)]
    else:
        with pytest.raises(ValueError, match="1 米"):
            prepare_xingguang_route(segments, kinds, allow_curved_turns=True, preserve_vertices=preserve)


def test_route_export_dialog_switches_equipment_and_complete_examples():
    from pyside6_app.dialogs import RouteExportDialog

    app = QApplication.instance() or QApplication([])
    dialog = RouteExportDialog()
    dialog.show()
    app.processEvents()
    assert dialog.protocol() == "path_txt"
    assert "华南农大星光农机" in dialog.protocol_select.currentText()
    assert "$PATH,0,0,4,36.8335370302,117.0823781072" in dialog.example.toPlainText()
    assert dialog.example.toPlainText().rstrip().endswith("$INFM,0,0.7,0.7,0.7,0.7,0,5,0*")

    dialog.protocol_select.setCurrentIndex(1)
    app.processEvents()
    assert dialog.protocol() == "xingguang_json"
    assert "自研星光农机" in dialog.protocol_select.currentText()
    assert '"points"' in dialog.example.toPlainText()
    assert "[117.0823781072, 36.8335370302]" in dialog.example.toPlainText()
    assert dialog.buttons.button(QDialogButtonBox.StandardButton.Save).isVisible()
    assert dialog.example.geometry().bottom() < dialog.buttons.geometry().top()
    dialog.close()


def test_xingguang_preview_displays_route_edges_and_vertices():
    from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsLineItem
    from pyside6_app.dialogs import XingguangRoutePreviewDialog

    app = QApplication.instance() or QApplication([])
    points = [_point(*coordinate, *pixel) for coordinate, pixel in zip(SAMPLE[:3], [(0, 0), (10, 0), (10, 10)])]
    dialog = XingguangRoutePreviewDialog(points, [], reference_point="track_contact_center")
    dialog.show()
    app.processEvents()
    items = dialog.view.scene().items()
    assert sum(isinstance(item, QGraphicsLineItem) for item in items) == 2
    assert sum(isinstance(item, QGraphicsEllipseItem) for item in items) == 3
    save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
    assert not save.isEnabled()
    dialog.field_review.setChecked(True)
    assert save.isEnabled()
    assert save.geometry().bottom() <= dialog.findChild(QDialogButtonBox).height()
    dialog.close()


def test_xingguang_exports_current_route_and_verifies_payload(tmp_path, monkeypatch):
    from integrity_check import verify_manifest
    from provenance import file_sha256, make_stage_record
    from pyside6_app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.state.field_boundary = [(0, 0), (100, 0), (100, 100), (0, 100)]
    export_warnings = ["履带离开语义支撑区 51.4% > 5.0%"]
    window.state.turn_strategy = "xingguang_waypoints"
    path_result = {"full_path": [[(10, 10), (50, 10)], [(50, 10), (50, 50)]],
                   "segment_types": ["work", "turn"], "validation": {"valid": True},
                   "export_boundary_warnings": export_warnings,
                   "requested_strategy": "xingguang_waypoints"}
    start = _point(*SAMPLE[0], 10, 10)
    junction = _point(*SAMPLE[1], 50, 10)
    end = _point(*SAMPLE[2], 50, 50)

    def current_payload(*, formal):
        assert formal is False
        return path_result, [start, junction, junction, end]

    monkeypatch.setattr(window, "_geo_export_payload", current_payload)
    extended_result = dict(path_result, segment_types=["work", "exit"], turn_assessment={
        "service_points": {"exit_route": {"mode": "automatic_final_work_extension"}},
    })
    monkeypatch.setattr(window, "_geo_export_payload", lambda *, formal: (extended_result, [start, junction, junction, end]))
    with pytest.raises(ValueError, match="自动延伸.*终点"):
        window._prepare_xingguang_export()
    monkeypatch.setattr(window, "_geo_export_payload", current_payload)
    source = tmp_path / "source.tif"
    source.write_bytes(b"manifest fixture")
    window._tif_path = str(source)
    window.state.source_sha256 = file_sha256(source)
    for stage in ("inference", "mask", "path"):
        setattr(window.state, f"{stage}_provenance", make_stage_record(stage, "test", {}, []))
    window.state.field_boundary = [(0, 0), (40, 0), (40, 40), (0, 40)]
    result, points, _boundary, geometry = window._prepare_xingguang_export()
    assert geometry["boundary_policy"] == "warn"
    assert geometry["field_boundary_violation_count"] == 2
    assert all("越出田块边界" in item for item in geometry["field_boundary_violations"])
    route = tmp_path / "path.json"
    data_root = tmp_path / "app-data"
    monkeypatch.setenv("ALIGN_USER_DATA_DIR", str(data_root))
    manifest = Path(window._write_xingguang_export(route, result, points, geometry))
    assert route.exists()
    assert not (tmp_path / ".align-audit").exists()
    assert manifest.is_relative_to(data_root / "export-audit")
    assert len(json.loads(route.read_text(encoding="utf-8"))["points"]) == len(points)
    assert list(tmp_path.glob("*.json")) == [route]
    assert verify_manifest(manifest) == []
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["output"]["point_count"] == 3
    assert payload["output"]["machine_executable"] is False
    assert payload["output"]["path_protocol"]["geometry_validation"]["field_boundary_violation_count"] == 2
    assert payload["analysis"]["export_boundary_warnings"] == export_warnings
    route.write_text('{"points": [[117.0000000, 36.0000000], [117.0010000, 36.0000000]]}', encoding="utf-8")
    payload["output"]["sha256"] = file_sha256(route)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert any("点数" in failure for failure in verify_manifest(manifest))

    def fail_manifest(*args, **kwargs):
        raise OSError("manifest write failed")

    monkeypatch.setattr(window, "_write_export_manifest", fail_manifest)
    retry_dir = tmp_path / "retry"
    retry_dir.mkdir()
    failed_route = retry_dir / "failed.json"
    with pytest.raises(OSError, match="manifest write failed"):
        window._write_xingguang_export(failed_route, result, points, geometry)
    assert not failed_route.exists()
    assert list(retry_dir.iterdir()) == []
    assert list((data_root / "export-audit").rglob("*.json")) == [manifest]
    window.hide()
