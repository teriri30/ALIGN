from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


DECISION_ANCHORS = {
    "DECISION-092": (
        "docs/DECISIONS.md", "src/paper_experiments.py", "src/row_review.py",
        "src/pyside6_app/workers.py", "src/pyside6_app/main_window.py",
        "tests/test_row_review.py",
    ),
    "DECISION-091": (
        "docs/DECISIONS.md",
        "src/line_refinement.py",
        "src/path_planner.py",
        "tests/test_line_refinement.py",
    ),
    "DECISION-001": (
        "docs/DECISIONS.md",
        "src/pyside6_app/main_window.py",
        "src/integrity_check.py",
        "tests/test_geo_export_safety.py",
    ),
    "DECISION-002": (
        "docs/DECISIONS.md",
        "src/cache.py",
        "src/provenance.py",
        "tests/test_research_integrity.py",
    ),
    "DECISION-003": (
        "docs/DECISIONS.md",
        "src/pyside6_app/workers.py",
        "tests/test_scientific_safety.py",
    ),
    "DECISION-004": (
        "docs/DECISIONS.md",
        "src/inference.py",
        "src/pyside6_app/image_view.py",
        "tests/test_align_logic.py",
        "tests/test_geospatial_integrity.py",
    ),
    "DECISION-005": (
        "docs/DECISIONS.md",
        "src/raster_preprocessing.py",
        "src/inference.py",
        "tests/test_research_integrity.py",
        "tests/test_inference_color_contract.py",
    ),
    "DECISION-006": (
        "docs/DECISIONS.md",
        "src/pyside6_app/main_window.py",
        "tests/test_research_integrity.py",
    ),
    "DECISION-007": (
        "docs/DECISIONS.md",
        "src/pyside6_app/main_window.py",
        "tests/test_scientific_safety.py",
    ),
    "DECISION-008": (
        "docs/DECISIONS.md",
        "README.md",
        "tests/test_scientific_safety.py",
    ),
    "DECISION-009": (
        "docs/DECISIONS.md",
        "src/row_geometry.py",
        "src/footprint_planner.py",
        "tests/test_mask_strategy.py",
    ),
    "DECISION-010": (
        "docs/DECISIONS.md",
        "src/path_planner.py",
        "tests/test_turn_endpoint.py",
    ),
    "DECISION-011": (
        "docs/DECISIONS.md",
        "src/path_planner.py",
        "src/footprint_planner.py",
        "src/machine_route_validator.py",
        "tests/test_planar_footprint.py",
        "tests/test_cross_module_math.py",
        "tests/test_machine_readiness.py",
        "tests/test_parameter_provenance.py",
    ),
    "DECISION-012": (
        "docs/DECISIONS.md",
        "src/path_pose.py",
        "src/path_planner.py",
        "src/workflow.py",
        "tests/test_cross_module_math.py",
    ),
    "DECISION-013": (
        "docs/DECISIONS.md",
        "src/footprint_planner.py",
        "src/path_planner.py",
        "src/pyside6_app/workers.py",
        "tests/test_cross_module_math.py",
    ),
    "DECISION-014": (
        "docs/DECISIONS.md",
        "src/paper_experiments.py",
        "tests/test_paper_experiments.py",
    ),
    "DECISION-015": (
        "docs/DECISIONS.md",
        "docs/DATA_CONTRACTS.md",
        "src/footprint_planner.py",
        "src/path_planner.py",
        "src/headland_turn_validation.py",
        "tests/test_track_pass_count.py",
        "tests/test_headland_turn.py",
        "tests/test_headland_turn_contract.py",
        "tests/test_headland_turn_integration.py",
    ),
    "DECISION-016": (
        "docs/DECISIONS.md",
        "docs/DATA_CONTRACTS.md",
        "src/path_planner.py",
        "src/pyside6_app/panels.py",
        "tests/test_contour_strategy.py",
    ),
    "DECISION-017": (
        "docs/DECISIONS.md",
        "docs/DATA_CONTRACTS.md",
        "src/path_planner.py",
        "tests/test_mixed_region_strategy.py",
    ),
    "DECISION-018": (
        "docs/DECISIONS.md",
        "docs/DATA_CONTRACTS.md",
        "src/runtime_paths.py",
        "src/app_entry.py",
        "tests/test_runtime_packaging.py",
    ),
    "DECISION-019": (
        "docs/DECISIONS.md",
        "docs/DATA_CONTRACTS.md",
        "src/pyside6_app/main_window.py",
        "src/pyside6_app/panels.py",
        "tests/test_route_edit_pyside.py",
    ),
    "DECISION-075": (
        "docs/DECISIONS.md",
        "src/xingguang_export.py",
        "tests/test_xingguang_export.py",
    ),
    "DECISION-081": (
        "docs/DECISIONS.md",
        "src/paper_experiments.py",
        "src/path_planner.py",
        "src/footprint_planner.py",
        "src/cache.py",
        "src/pyside6_app/main_window.py",
        "tests/test_paper_experiments.py",
        "tests/test_machine_compat_export.py",
        "tests/test_align_logic.py",
        "tests/test_system_history.py",
    ),
    "DECISION-082": (
        "docs/DECISIONS.md",
        "src/row_geometry.py",
        "src/pyside6_app/workers.py",
        "src/pyside6_app/main_window.py",
        "src/align_cli.py",
        "tests/test_worker_path_contract.py",
        "tests/test_align_cli_contract.py",
    ),
}


def test_decision_triplets_remain_linked():
    """Every decision must remain visible in its document, code, and invariant test."""
    for decision_id, relative_paths in DECISION_ANCHORS.items():
        for relative_path in relative_paths:
            content = (ROOT / relative_path).read_text(encoding="utf-8")
            assert decision_id in content, f"{decision_id} anchor missing from {relative_path}"


def test_readme_preserves_research_use_and_model_conditions():
    """DECISION-008: public wording states the research use and model conditions."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "科研软件" in readme
    assert "模型结果用于记录当前路径的几何指标" in readme
