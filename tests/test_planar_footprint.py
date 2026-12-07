import numpy as np
import pytest

from footprint_planner import validate_footprints
from harvester_geometry import planar_geometry_m


def test_pose_track_visits_use_union_inside_local_bounding_box():
    from footprint_planner import _accumulate_pose_track_visit

    visits = np.zeros((100, 120), dtype=np.uint32)
    left = np.array([[10, 20], [30, 20], [30, 40], [10, 40]], dtype=np.int32)
    right = np.array([[25, 20], [45, 20], [45, 40], [25, 40]], dtype=np.int32)

    local_shape = _accumulate_pose_track_visit(visits, left, right)

    assert local_shape[0] <= 21
    assert local_shape[1] <= 36
    assert visits[30, 15] == 1
    assert visits[30, 27] == 1
    assert visits[30, 40] == 1
    assert visits[0, 0] == 0


def _params(track_length=1.6):
    return {
        "cutter_width_m": 2.2,
        "cutter_forward_offset_m": 1.3,
        "track_width_m": 0.4,
        "track_gauge_m": 1.6,
        "wheelbase_m": 1.9,
        "track_length_m": track_length,
        "turn_radius_m": 1.0,
    }


def test_planar_geometry_uses_the_same_configured_dimensions_as_animation():
    """DECISION-011: display and validation share one planar geometry."""
    geometry = planar_geometry_m(_params())
    left = geometry["left_track"]
    right = geometry["right_track"]
    cutter = geometry["cutter_line"]
    cutter_visual = geometry["cutter_visual"]
    cutter_visual_edge = geometry["cutter_visual_edge"]
    body = geometry["body"]

    assert np.ptp(left[:, 0]) == pytest.approx(1.6)
    assert np.ptp(left[:, 1]) == pytest.approx(0.4)
    assert abs(np.mean(left[:, 1]) - np.mean(right[:, 1])) == pytest.approx(1.6)
    assert np.ptp(cutter[:, 1]) == pytest.approx(2.2)
    assert cutter[:, 0] == pytest.approx([1.3, 1.3])
    assert cutter_visual.shape == (4, 2)
    assert np.min(cutter_visual[:, 0]) == pytest.approx(np.max(body[:, 0]))
    assert np.max(cutter_visual[:, 0]) < np.max(cutter[:, 0])
    assert cutter_visual_edge[:, 0] == pytest.approx([np.max(cutter_visual[:, 0])] * 2)
    assert np.ptp(cutter_visual[:, 1]) == pytest.approx(2.2)
    assert 0.16 <= np.ptp(cutter_visual[:, 0]) <= 0.26
    assert np.ptp(body[:, 0]) == pytest.approx(1.9)


def test_track_contact_length_changes_terminal_rolling_area():
    crop = np.zeros((180, 260), dtype=np.uint8)
    crop[75:105, 165:225] = 255
    path = [[(50.0, 90.0), (160.0, 90.0)]]
    common = {
        "cutter_width_m": 0.8,
        "cutter_forward_offset_m": 0.8,
        "track_width_m": 0.20,
        "track_gauge_m": 0.0,
        "wheelbase_m": 1.0,
        "turn_radius_m": 0.5,
    }

    short = validate_footprints(
        path, crop,
        harvester={**common, "track_length_m": 0.20},
        segment_types=["turn"],
        **_metric_context(),
    )
    long = validate_footprints(
        path, crop,
        harvester={**common, "track_length_m": 1.00},
        segment_types=["turn"],
        **_metric_context(),
    )

    assert long["rolling_canopy_pct"] > short["rolling_canopy_pct"]
    assert long["track_swept_area_m2"] > short["track_swept_area_m2"]


def test_machine_candidate_validation_rejects_machine_envelope_risk(monkeypatch):
    import path_planner

    footprint = {
        "track_core_overlap_pct": 0.0,
        "planned_target_geometric_coverage_pct": 100.0,
        "track_outside_field_pct": 0.0,
        "track_outside_support_pct": 0.0,
        "track_uncertain_overlap_pct": 0.0,
        "track_forbidden_overlap_pct": 0.0,
        "machine_outside_field_pct": 0.1,
        "machine_forbidden_overlap_pct": 0.0,
    }
    monkeypatch.setattr(path_planner, "validate_footprints", lambda *_args, **_kwargs: footprint)

    result = path_planner.validate_path(
        [[(1.0, 1.0), (2.0, 1.0)]],
        np.ones((20, 20), dtype=np.uint8) * 255,
        0.0,
        geo=_Geo(),
        state=_State(),
        segment_types=["work"],
        config={
            "validation_profile": "machine_candidate",
            "max_track_core_overlap_pct": 100.0,
            "min_geometric_coverage_pct": 0.0,
        },
    )

    assert result["valid"] is False
    assert result["machine_outside_field_pct"] == pytest.approx(0.1)
    assert result["validation_limits_pct"]["machine_outside_field"] == pytest.approx(0.0)
    assert any("整机平面包络越出田块" in issue for issue in result["issues"])


def test_field_trial_core_overlap_is_report_only_by_default(monkeypatch):
    import path_planner

    footprint = {
        "track_core_overlap_pct": 99.0,
        "planned_target_geometric_coverage_pct": 100.0,
        "track_outside_field_pct": 0.0,
        "track_outside_support_pct": 0.0,
        "track_uncertain_overlap_pct": 0.0,
        "track_forbidden_overlap_pct": 0.0,
    }
    monkeypatch.setattr(
        path_planner, "validate_footprints", lambda *_args, **_kwargs: footprint
    )

    result = path_planner.validate_path(
        [[(1.0, 1.0), (20.0, 1.0)]],
        np.ones((30, 30), dtype=np.uint8) * 255,
        0.0,
        geo=_Geo(),
        state=_State(),
        segment_types=["work"],
        config={
            "validation_profile": "field_trial",
            "max_track_core_overlap_pct": 8.0,
            "min_geometric_coverage_pct": 90.0,
        },
    )

    assert result["valid"] is True
    assert result["track_core_overlap_policy"] == "report_only"
    assert not any("核心重叠" in issue for issue in result["issues"])


def test_report_only_metric_policy_keeps_low_coverage_as_a_report_field(monkeypatch):
    import path_planner

    footprint = {
        "track_core_overlap_pct": 99.0,
        "planned_target_geometric_coverage_pct": 12.0,
        "track_outside_field_pct": 0.0,
        "track_outside_support_pct": 0.0,
        "track_uncertain_overlap_pct": 0.0,
        "track_forbidden_overlap_pct": 0.0,
        "rolling_canopy_pct": 46.0,
    }
    monkeypatch.setattr(
        path_planner, "validate_footprints", lambda *_args, **_kwargs: footprint
    )

    result = path_planner.validate_path(
        [[(1.0, 1.0), (20.0, 1.0)]],
        np.ones((30, 30), dtype=np.uint8) * 255,
        0.0,
        geo=_Geo(),
        state=_State(),
        segment_types=["work"],
        config={
            "validation_profile": "field_trial",
            "footprint_metric_policy": "report_only",
            "max_track_core_overlap_pct": 8.0,
            "min_geometric_coverage_pct": 90.0,
        },
    )

    assert result["valid"] is True
    assert result["footprint_metric_policy"] == "report_only"
    assert result["rolling_canopy_pct"] == pytest.approx(46.0)
    assert not any("覆盖率" in issue for issue in result["issues"])


def test_hard_gate_metric_policy_preserves_explicit_coverage_gate():
    from footprint_planner import assess_footprint_hard_constraints

    result = assess_footprint_hard_constraints(
        {
            "valid": True,
            "track_core_overlap_pct": 0.0,
            "planned_target_geometric_coverage_pct": 12.0,
            "track_outside_field_pct": 0.0,
        },
        {
            "validation_profile": "field_trial",
            "footprint_metric_policy": "hard_gate",
            "min_geometric_coverage_pct": 90.0,
        },
    )

    assert result["valid"] is False
    assert result["footprint_metric_policy"] == "hard_gate"
    assert (
        "validation_gate_below_minimum:planned_target_geometric_coverage_pct"
        in result["hard_reasons"]
    )


def test_footprint_hard_constraints_keep_core_overlap_as_report_only_by_default():
    from footprint_planner import assess_footprint_hard_constraints

    result = assess_footprint_hard_constraints(
        {
            "valid": True,
            "track_core_overlap_pct": 99.0,
            "planned_target_geometric_coverage_pct": 100.0,
            "track_outside_field_pct": 0.0,
        },
        {
            "validation_profile": "field_trial",
            "max_track_core_overlap_pct": 8.0,
        },
    )

    assert result["valid"] is True
    assert result["track_core_overlap_policy"] == "report_only"
    assert "validation_gate_exceeded:track_core_overlap_pct" not in result["hard_reasons"]


def test_manual_edit_mode_downgrades_outside_field_to_warning_only():
    """DECISION-077: 田界越界在人工编辑模式下只提醒、不阻断；禁行区仍是硬错误。"""
    from footprint_planner import assess_footprint_hard_constraints

    metrics = {
        "valid": True,
        "track_core_overlap_pct": 0.0,
        "planned_target_geometric_coverage_pct": 100.0,
        "track_outside_field_pct": 51.4,
        "track_outside_support_pct": 51.4,
    }
    config = {
        "validation_profile": "field_trial",
        "planning_support_mask": object(),
    }

    manual = assess_footprint_hard_constraints(
        metrics, config, manual_edit_mode=True
    )
    assert manual["valid"] is True
    outside_issues = [
        issue for issue in manual["issues"]
        if "track_outside_field_pct" in issue.get("raw", "")
    ]
    assert outside_issues and all(
        issue["severity"] == "warning" for issue in outside_issues
    )
    support_issues = [
        issue for issue in manual["issues"]
        if "track_outside_support_pct" in issue.get("raw", "")
    ]
    assert support_issues and all(
        issue["severity"] == "warning" for issue in support_issues
    )

    automatic = assess_footprint_hard_constraints(
        metrics,
        {"validation_profile": "field_trial"},
    )
    assert automatic["valid"] is False
    assert any(
        issue["severity"] == "error"
        for issue in automatic["issues"]
        if "track_outside_field_pct" in issue.get("raw", "")
    )

    forbidden = assess_footprint_hard_constraints(
        {
            "valid": True,
            "track_core_overlap_pct": 0.0,
            "planned_target_geometric_coverage_pct": 100.0,
            "track_outside_field_pct": 0.0,
            "track_forbidden_overlap_pct": 1.0,
        },
        {
            "validation_profile": "field_trial",
            "forbidden_mask": object(),
        },
        manual_edit_mode=True,
    )
    assert forbidden["valid"] is False
    assert any(
        issue["severity"] == "error"
        for issue in forbidden["issues"]
        if "track_forbidden_overlap_pct" in issue.get("raw", "")
    )


@pytest.mark.parametrize("metric", [float("nan"), float("inf"), "invalid"])
def test_machine_candidate_validation_rejects_non_finite_machine_envelope_metric(monkeypatch, metric):
    import path_planner

    footprint = {
        "track_core_overlap_pct": 0.0,
        "planned_target_geometric_coverage_pct": 100.0,
        "track_outside_field_pct": 0.0,
        "track_outside_support_pct": 0.0,
        "track_uncertain_overlap_pct": 0.0,
        "track_forbidden_overlap_pct": 0.0,
        "machine_outside_field_pct": metric,
        "machine_forbidden_overlap_pct": 0.0,
    }
    monkeypatch.setattr(path_planner, "validate_footprints", lambda *_args, **_kwargs: footprint)

    result = path_planner.validate_path(
        [[(1.0, 1.0), (2.0, 1.0)]],
        np.ones((20, 20), dtype=np.uint8) * 255,
        0.0,
        geo=_Geo(),
        state=_State(),
        segment_types=["work"],
        config={
            "validation_profile": "machine_candidate",
            "max_track_core_overlap_pct": 100.0,
            "min_geometric_coverage_pct": 0.0,
        },
    )

    assert result["valid"] is False
    assert "整机平面包络田块越界指标无效" in result["issues"]


def test_validation_identifies_rigid_planar_footprint_model():
    crop = np.zeros((80, 120), dtype=np.uint8)
    crop[30:50, 10:110] = 255
    result = validate_footprints(
        [[(10.0, 40.0), (110.0, 40.0)]],
        crop,
        harvester=_params(),
        segment_types=["work"],
        **_metric_context(),
    )

    assert result["footprint_model"] == "planar_rigid_footprint_v2"
    assert result["footprint_reference_point"] == "track_contact_center"
    assert result["footprint_dimensions_m"]["track_length_m"] == pytest.approx(1.6)
class _Geo:
    @staticmethod
    def is_ready():
        return True

    @staticmethod
    def meters_per_pixel(_x, _y):
        return 0.01


class _State:
    mask_offset_x = 0
    mask_offset_y = 0
    field_boundary = []
    harvester_params = _params()


def _metric_context():
    return {"geo": _Geo(), "state": _State()}


def test_support_metric_is_report_only_by_default():
    """DECISION-087：语义支撑区默认只作参考值，超限也不影响合格判定。"""
    from footprint_planner import assess_footprint_hard_constraints

    result = assess_footprint_hard_constraints(
        {
            "valid": True,
            "track_core_overlap_pct": 0.0,
            "planned_target_geometric_coverage_pct": 100.0,
            "track_outside_field_pct": 0.0,
            "track_outside_support_pct": 50.0,
            "track_outside_support_work_pct": 53.4,
            "track_outside_support_turn_pct": 37.8,
        },
        {"validation_profile": "field_trial", "planning_support_mask": object()},
    )

    assert result["track_outside_support_policy"] == "report_only"
    assert result["valid"] is True
    assert not [i for i in result["issues"] if i["severity"] == "error"]
    assert any(
        "track_outside_support_work_pct" in issue["raw"] and issue["severity"] == "warning"
        for issue in result["issues"]
    )


def test_support_gate_only_counts_work_segments_when_hard_gate_enabled():
    """DECISION-084 + 087：显式 hard_gate 时门禁只看作业段，田头转弯段只作提示。"""
    from footprint_planner import assess_footprint_hard_constraints

    config = {
        "validation_profile": "field_trial",
        "planning_support_mask": object(),
        "track_outside_support_policy": "hard_gate",
    }
    base = {
        "valid": True,
        "track_core_overlap_pct": 0.0,
        "planned_target_geometric_coverage_pct": 100.0,
        "track_outside_field_pct": 0.0,
        "track_outside_support_pct": 50.0,
        "track_outside_support_work_pct": 1.0,
        "track_outside_support_turn_pct": 50.0,
    }

    turn_only = assess_footprint_hard_constraints(base, config)
    assert turn_only["valid"] is True
    assert not [i for i in turn_only["issues"] if i["severity"] == "error"]
    assert any(
        "track_outside_support_turn_pct" in issue["raw"] and issue["severity"] == "warning"
        for issue in turn_only["issues"]
    )

    work_bad = assess_footprint_hard_constraints(
        dict(base, track_outside_support_work_pct=20.0), config
    )
    assert work_bad["valid"] is False
    assert "validation_gate_exceeded:track_outside_support_pct" in work_bad["hard_reasons"]
    assert any(
        "track_outside_support_work_pct" in issue["raw"] and issue["severity"] == "error"
        for issue in work_bad["issues"]
    )


def test_support_gate_falls_back_when_no_work_segment_metric():
    """没有作业段分列指标时退回全段口径（hard_gate 下保持失败关闭）。"""
    from footprint_planner import assess_footprint_hard_constraints

    result = assess_footprint_hard_constraints(
        {
            "valid": True,
            "track_core_overlap_pct": 0.0,
            "planned_target_geometric_coverage_pct": 100.0,
            "track_outside_field_pct": 0.0,
            "track_outside_support_pct": 51.4,
        },
        {
            "validation_profile": "field_trial",
            "planning_support_mask": object(),
            "track_outside_support_policy": "hard_gate",
        },
    )

    assert result["valid"] is False
    assert any("track_outside_support_pct" in issue["raw"] for issue in result["issues"])


def test_explicit_config_limit_overrides_research_profile_defaults():
    """DECISION-085：研究/田间试验档位下显式配置优先；机器档位仍由档位固定。"""
    from footprint_planner import assess_footprint_hard_constraints

    metrics = {
        "valid": True,
        "track_core_overlap_pct": 0.0,
        "planned_target_geometric_coverage_pct": 100.0,
        "track_outside_field_pct": 1.3,
    }

    strict = assess_footprint_hard_constraints(metrics, {"validation_profile": "field_trial"})
    assert strict["validation_limits_pct"]["track_outside_field_pct"] == 1.0
    assert strict["valid"] is False

    relaxed = assess_footprint_hard_constraints(
        metrics, {"validation_profile": "field_trial", "max_track_outside_field_pct": 2.0}
    )
    assert relaxed["validation_limits_pct"]["track_outside_field_pct"] == 2.0
    assert relaxed["valid"] is True

    machine = assess_footprint_hard_constraints(
        metrics, {"validation_profile": "machine_candidate", "max_track_outside_field_pct": 2.0}
    )
    assert machine["validation_limits_pct"]["track_outside_field_pct"] == 0.5
