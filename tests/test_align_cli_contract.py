"""CLI/GUI scientific-contract regression tests (DECISION-001/002/007/011/013)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import align_cli


def test_path_config_snapshot_forces_field_trial_contract():
    config = align_cli._path_config_snapshot({"work_line_mode": "footprint_optimized"})

    assert config["work_line_mode"] == "band_centerline_with_footprint_validation"
    assert config["validation_profile"] == "field_trial"
    assert config["footprint_metric_policy"] == "report_only"
    assert config["service_point_mode"] == "reference_only"


def test_export_recomputes_geo_and_writes_manifest(tmp_path, monkeypatch):
    from state import AutoPathSegment, PathPoint

    points = [{"lon": 120.0, "lat": 30.0, "pixel_x": 1.0, "pixel_y": 2.0,
               "segment_index": 0, "point_index": 0, "segment_type": "work"},
              {"lon": 120.1, "lat": 30.1, "pixel_x": 3.0, "pixel_y": 4.0,
               "segment_index": 0, "point_index": 1, "segment_type": "work"}]
    segment = AutoPathSegment(points=[PathPoint(1.0, 2.0), PathPoint(3.0, 4.0)], segment_type="work")
    state = SimpleNamespace(
        auto_path=[segment], auto_path_planned=True, auto_path_geo=[{"lon": 0, "lat": 0}],
        path_validation={"valid": True}, auto_path_valid=True, path_artifact={},
        safe_update=lambda **kw: state.__dict__.update(kw), workflow_step=0,
    )
    ctx = SimpleNamespace(state=state, tif=str(tmp_path / "x.tif"), cfg=SimpleNamespace(snapshot=lambda: {}),
                          geo=SimpleNamespace(is_ready=lambda: True))
    ctx._verify_cached_stages = lambda strict: {"path": True}
    ctx.save = lambda *args: None
    monkeypatch.setattr("cache.source_identity", lambda tif: {})
    state.source_identity = {}
    monkeypatch.setattr("path_planner.global_path_to_geo", lambda *args, **kw: points)
    monkeypatch.setattr("path_planner.validate_geo_points", lambda coords, **kw: coords)
    monkeypatch.setattr(align_cli, "_effective_harvester_params", lambda *args: {})
    export_calls = []

    def _fake_export(coords, out_dir, **kwargs):
        export_calls.append(kwargs)
        return True, {"output_files": [str(tmp_path / "001.txt")],
                      "machine_envelope": {"checked": False, "reason": "field_boundary_missing"}}

    monkeypatch.setattr("path_planner.export_machine_compatibility_path", _fake_export)
    manifest_calls = []

    def _fake_manifest(*args, **kwargs):
        manifest_calls.append(kwargs)
        return str(tmp_path / "001.txt.manifest.json")

    monkeypatch.setattr(align_cli, "_write_export_manifest", _fake_manifest)
    (tmp_path / "001.txt").write_text("$PATH,0,2\n$PATH,120,30\n$PATH,120.1,30.1\n$INFM\n", encoding="utf-8")
    monkeypatch.setattr(align_cli.Ctx, "save", lambda *args: None)
    result = align_cli.do_export_txt(ctx, str(tmp_path), force=True)
    assert result["manifest"].endswith(".manifest.json")
    assert state.auto_path_geo == points
    # manifest 只在回读校验之后写一次
    assert len(manifest_calls) == 1
    # 导出与界面同口径：田界只提醒、禁行区透传、补算出界所需比例尺与机具参数
    assert export_calls[0]["boundary_policy"] == "warn"
    assert "meters_per_pixel" in export_calls[0] and "harvester" in export_calls[0]
    assert result["machine_envelope"]["checked"] is False


def test_export_force_does_not_bypass_path_stage_validation(monkeypatch, tmp_path):
    from state import AutoPathSegment, PathPoint

    state = SimpleNamespace(auto_path=[AutoPathSegment(points=[PathPoint(1, 2), PathPoint(2, 3)])],
        auto_path_planned=True, source_identity={}, path_validation={"valid": True}, auto_path_valid=True,
        safe_update=lambda **kw: None, path_artifact={})
    ctx = SimpleNamespace(state=state, tif=str(tmp_path / "x.tif"), geo=SimpleNamespace(is_ready=lambda: True))
    monkeypatch.setattr("cache.source_identity", lambda tif: {})
    ctx = SimpleNamespace(state=state, tif=str(tmp_path / "x.tif"), geo=SimpleNamespace(is_ready=lambda: True))
    ctx._verify_cached_stages = lambda strict: (_ for _ in ()).throw(
        align_cli.GateError("路径证据失效；请先重跑 plan", missing=["plan"]))
    with pytest.raises(align_cli.GateError, match="路径证据失效"):
        align_cli._export_risk_gate(ctx, force=True)


def test_plan_path_receives_gui_confirmed_centerline_catalog():
    import inspect
    source = inspect.getsource(align_cli.do_plan)
    assert 'runtime["_confirmed_centerline_catalog"]' in source
    assert "_path_planning_runtime(ctx, hp)" in source
    assert "_confirmed_centerline_catalog" in source
    assert "        all_bands=mr.get(\"all_bands\") or []," in source


def test_cli_loads_user_configuration(monkeypatch, tmp_path):
    """DECISION-018：命令层必须加载用户配置，不能静默跑代码默认值。"""
    from config import Config

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "_schema_version": "1.1",
        "harvester": {"track_width_m": 0.4, "track_gauge_m": 1.3},
        "path_planning": {"headland_turn_extension_m": 2.5},
    }), encoding="utf-8")
    monkeypatch.setenv("ALIGN_CONFIG_PATH", str(config_path))
    monkeypatch.setattr(Config, "_instance", None)

    cfg = align_cli._ensure_config_loaded()

    assert cfg.section("harvester")["track_width_m"] == 0.4
    assert cfg.section("path_planning")["headland_turn_extension_m"] == 2.5
    # Ctx 与 main 都必须走同一入口
    import inspect

    assert "_ensure_config_loaded()" in inspect.getsource(align_cli.Ctx.__init__)
    assert "_ensure_config_loaded()" in inspect.getsource(align_cli.main)


def test_cli_fails_closed_when_configuration_cannot_load(monkeypatch, tmp_path):
    """配置读不出来必须显式失败，不能按默认值继续跑。"""
    from config import Config

    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    monkeypatch.setenv("ALIGN_CONFIG_PATH", str(broken))
    monkeypatch.setattr(Config, "_instance", None)

    with pytest.raises(align_cli.GateError, match="配置文件加载失败"):
        align_cli._ensure_config_loaded()


def test_cold_start_records_source_identity(monkeypatch, tmp_path):
    """冷启动必须记录源文件身份，否则导出校验会误报「文件已变化」。"""
    from pathlib import Path

    from cache import source_identity

    sample = Path(__file__).resolve().parents[1] / "data" / "builtin" / "field_sample.tif"
    if not sample.is_file():
        pytest.skip("内置样例影像缺失")
    monkeypatch.setenv("ALIGN_USER_DATA_DIR", str(tmp_path))

    ctx = align_cli.Ctx(str(sample), restore=False)

    assert dict(ctx.state.source_identity) == source_identity(str(sample))
    assert ctx.state.source_identity.get("edge_sha256")
    # 加载影像阶段同样要写入
    import inspect

    assert "source_identity=_source_identity(ctx.tif)" in inspect.getsource(align_cli.do_load_image)


def test_plan_and_verify_share_path_config_builder():
    """记录侧与校验侧必须共用同一构造函数与语义掩膜推导（DECISION-001/081）。"""
    import inspect

    plan_src = inspect.getsource(align_cli.do_plan)
    verify_src = inspect.getsource(align_cli.Ctx._verify_cached_stages)
    assert "_path_planning_runtime(ctx, hp)" in plan_src
    assert "_path_stage_config(self," in verify_src
    assert "_attach_processed_mask(self)" in verify_src
    assert "_path_provenance_config(" in verify_src


def test_path_planning_runtime_mirrors_gui_keys(monkeypatch, tmp_path):
    """镜像界面 MW:351-415：运行时键齐全，规划与校验才能对上指纹。"""
    cfg = SimpleNamespace(HEADLAND_TURN_EXTENSION_M=1.1, section=lambda name: {})
    state = SimpleNamespace(
        turn_strategy="contour",
        machine_preset=None,
        forbidden_regions_confirmed=True,
        selected_centerline_ids=["centerline-001"],
        # DECISION-082：默认全选（default_all）同样写入选择 id，不能按 origin 过滤
        centerline_selection_report={"selection_origin": "default_all"},
        tif_path=str(tmp_path / "x.tif"),
        centerline_catalog={},
    )
    ctx = SimpleNamespace(state=state, cfg=cfg, tif=str(tmp_path / "x.tif"))
    monkeypatch.setattr("cache.load_operator_paths", lambda tif: {})
    monkeypatch.setattr("harvester_presets.resolve_machine_presets", lambda section: {})
    monkeypatch.setattr("harvester_presets.preset_protocol", lambda preset, presets: "path_txt")

    runtime, note = align_cli._path_planning_runtime(ctx, {"turn_radius_m": 0.9})

    assert note == ""
    assert runtime["route_order"] == "contour"
    assert runtime["headland_turn_extension_m"] == 1.1
    assert runtime["include_route_finish_extension"] is True
    assert runtime["service_point_mode"] == "reference_only"
    assert runtime["selected_centerline_ids"] == ["centerline-001"]
    snapshot = align_cli._path_config_snapshot(runtime)
    assert snapshot["work_line_mode"] == "band_centerline_with_footprint_validation"
    assert snapshot["validation_profile"] == "field_trial"
    # 语义掩膜与内部键不得进入 path_config（镜像 WK:429-454）
    evidence = dict(snapshot, planning_support_mask=np.zeros((2, 2), dtype=bool), _confirmed_centerline_catalog={})
    filtered = align_cli._path_provenance_config(evidence)
    assert "planning_support_mask" not in filtered
    assert "_confirmed_centerline_catalog" not in filtered
    assert filtered["route_order"] == "contour"


def test_cached_stage_verification_fails_closed_when_evidence_is_missing(monkeypatch, tmp_path):
    class FakeConfig:
        MIN_TURN_RADIUS_M = 1.0
        def section(self, name):
            return {}
    from state import AppState
    ctx = align_cli.Ctx.__new__(align_cli.Ctx)
    ctx.tif = str(tmp_path / "sample.tif")
    ctx.cfg = FakeConfig()
    ctx.saved = {}
    ctx.state = AppState()
    ctx.state.safe_update(inference_provenance={}, mask_provenance={}, path_provenance={})
    monkeypatch.setattr("cache.load_mask", lambda *args, **kwargs: (None, 0, 0))
    with pytest.raises(align_cli.GateError, match="识别阶段证据失效.*segment"):
        ctx._verify_cached_stages(strict=True)


def test_geographic_validation_errors_cannot_be_forced(monkeypatch, tmp_path):
    from state import AutoPathSegment, PathPoint
    points = [PathPoint(1, 2), PathPoint(3, 4)]
    state = SimpleNamespace(auto_path=[AutoPathSegment(points=points)], auto_path_planned=True,
        source_identity={}, safe_update=lambda **kw: None, path_validation={"valid": True},
        auto_path_valid=True, path_artifact={})
    ctx = SimpleNamespace(state=state, tif=str(tmp_path / "x.tif"), geo=SimpleNamespace(is_ready=lambda: True))
    ctx._verify_cached_stages = lambda strict: {"path": True}
    monkeypatch.setattr("cache.source_identity", lambda tif: {})
    monkeypatch.setattr("path_planner.global_path_to_geo", lambda *args, **kw: [])
    with pytest.raises(align_cli.GateError, match="地理坐标校验失败"):
        align_cli._export_risk_gate(ctx, force=True)


    # The JSON surface uses a separate, explicitly-labelled reference bucket.
    source = align_cli.do_plan.__code__
    assert source is not None
    import inspect
    text = inspect.getsource(align_cli.do_plan)
    assert '"reference_estimates"' in text
    assert '"label": "参考值·理论估算"' in text
    assert '"rolling_canopy_pct": round' not in text.split('"metrics": {', 1)[1].split('"reference_estimates"', 1)[0]


def test_boundary_export_warning_classifier_matches_gui():
    """DECISION-077：命令层与界面用同一套「只提醒」判定。"""
    from pyside6_app.main_window import MainWindow

    samples = [
        "履带越界率 12.3%",
        "履带离开语义支撑区 3 段",
        "整机平面包络越出田块 0.5 m",
        "路线履带越界率 4.0%",
        "农机兼容转弯直线越出田块边界：point=1",
        "work segment leaves field boundary",
        "inter-region transfer leaves field boundary",
        "转弯运动学不可行: 履带越界率 9.9%",
        "禁行区重叠 1.2 m2",
        "转弯曲率不足",
        "履带出界面积指标缺失",
    ]
    for sample in samples:
        assert align_cli._is_boundary_export_warning(sample) == \
            MainWindow._is_boundary_export_warning(sample), sample


def _gate_ctx(monkeypatch, tmp_path, validation, hard_reasons=None):
    from state import AutoPathSegment, PathPoint

    state = SimpleNamespace(
        auto_path=[AutoPathSegment(points=[PathPoint(1, 2), PathPoint(3, 4)])],
        auto_path_planned=True, source_identity={}, auto_path_valid=False,
        path_validation=validation, path_artifact={"turn_assessment": {"hard_reasons": hard_reasons or []}},
        safe_update=lambda **kw: None,
    )
    ctx = SimpleNamespace(state=state, tif=str(tmp_path / "x.tif"), geo=SimpleNamespace(is_ready=lambda: True))
    ctx._verify_cached_stages = lambda strict: {"path": True}
    monkeypatch.setattr("cache.source_identity", lambda tif: {})
    monkeypatch.setattr("path_planner.global_path_to_geo",
                        lambda *args, **kw: [{"lon": 120.0, "lat": 30.0}])
    monkeypatch.setattr("path_planner.validate_geo_points", lambda coords, **kw: coords)
    monkeypatch.setattr(align_cli, "_effective_harvester_params", lambda *args: {})
    return ctx


def test_boundary_only_invalid_route_exports_with_warnings(monkeypatch, tmp_path):
    """DECISION-077：只有田界/支撑区类诊断时不硬拦截，记录提醒供用户决定。"""
    ctx = _gate_ctx(monkeypatch, tmp_path, {"valid": False, "issues": ["履带越界率 12.3%"]})

    risks, geo_points = align_cli._export_risk_gate(ctx, force=False)

    assert geo_points
    assert ctx.export_boundary_warnings == ["履带越界率 12.3%"]


def test_non_boundary_geometry_issue_needs_explicit_acceptance(monkeypatch, tmp_path):
    """DECISION-081：几何不符（禁行区冲突/曲率不足等）只提醒，由用户确认后导出。"""
    ctx = _gate_ctx(monkeypatch, tmp_path, {"valid": False, "issues": ["禁行区重叠 1.2 m2"]})
    monkeypatch.delenv("ALIGN_EXPORT_GATE", raising=False)

    with pytest.raises(align_cli.GateError, match="确认风险后加 --force"):
        align_cli._export_risk_gate(ctx, force=False)

    risks, geo_points = align_cli._export_risk_gate(ctx, force=True)
    assert geo_points
    assert "禁行区重叠 1.2 m2" in risks


def test_fail_closed_mode_blocks_geometry_risk_even_with_force(monkeypatch, tmp_path):
    """镜像界面 fail_closed：ALIGN_EXPORT_GATE=fail_closed 时风险不可预授权。"""
    ctx = _gate_ctx(monkeypatch, tmp_path, {"valid": False, "issues": ["转弯曲率不足"]})
    monkeypatch.setenv("ALIGN_EXPORT_GATE", "fail_closed")

    with pytest.raises(align_cli.GateError, match="fail_closed"):
        align_cli._export_risk_gate(ctx, force=True)


def test_cli_load_image_without_crs_fails_closed(tmp_path):
    """DECISION-082：无投影影像必须给出干净门禁，不得抛 pyproj 堆栈。"""
    import cv2
    import numpy as np

    plain = tmp_path / "plain.png"
    cv2.imwrite(str(plain), np.zeros((8, 8, 3), dtype=np.uint8))

    ctx = align_cli.Ctx(str(plain), restore=False)

    assert ctx.crs == ""
    with pytest.raises(align_cli.GateError, match="投影"):
        align_cli.do_load_image(ctx)


def test_export_manifest_separates_geo_points_from_file_waypoints():
    """DECISION-082：清单同时记录压缩前地理点数与文件航点数；点数门禁用真实上限常量。"""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "src/align_cli.py"
    ).read_text(encoding="utf-8")
    assert '"exported_point_count"' in source
    assert "MACHINE_COMPATIBILITY_MAX_POINTS_PER_FILE" in source
    # 旧的写死上限（只查最后一个文件）不得回到代码里
    assert "路径点超过 5000" not in source


def test_cli_runtime_uses_the_shared_gui_builder():
    """DECISION-082：命令层不得自己拼运行时键，必须调用界面侧同一构造器。"""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "src/align_cli.py"
    ).read_text(encoding="utf-8")
    assert "desktop_path_planning_runtime_config" in source
    assert "restore_operator_overrides" in source
    # 旧的按 origin 过滤写法不得回到命令层
    assert 'selection_report.get("selection_origin") == "operator"' not in source
