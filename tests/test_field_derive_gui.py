"""DECISION-086：「自动推导边界」必须真的接在界面上，而不只是命令行里有。"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_draw_field_row_offers_derive_button():
    panels = (ROOT / "src" / "pyside6_app" / "panels.py").read_text(encoding="utf-8")
    assert '"id": "draw_field"' in panels
    assert '"secondary_action": "自动推导"' in panels
    assert "secondary_action_clicked = Signal(str)" in panels
    assert "field_derive_requested = Signal()" in panels
    assert "row.secondary_action_clicked.connect(self._on_task_secondary_action)" in panels


def test_main_window_wires_derive_entry_points():
    window = (ROOT / "src" / "pyside6_app" / "main_window.py").read_text(encoding="utf-8")
    assert "tp.field_derive_requested.connect(self._on_derive_field_boundary)" in window
    assert '"自动推导田块边界"' in window
    assert "def _on_derive_field_boundary(self)" in window


def test_derive_handler_uses_recognized_field_surface_and_keeps_masks():
    window = (ROOT / "src" / "pyside6_app" / "main_window.py").read_text(encoding="utf-8")
    start = window.index("def _on_derive_field_boundary(self)")
    body = window[start:start + 6000]
    # 田头也是作物：基底必须并上 headland_mask。
    assert 'mask_result.get("headland_mask")' in body
    assert "field_mask=field_mask" in body
    assert "auto_recognized_field_surface" in body
    # 只失效路径阶段，识别与掩膜是推导的输入。
    assert '"path"' in body
    assert '"inference"' not in body


def test_boundary_source_survives_project_save_and_restore():
    state = (ROOT / "src" / "state.py").read_text(encoding="utf-8")
    cache = (ROOT / "src" / "cache.py").read_text(encoding="utf-8")
    window = (ROOT / "src" / "pyside6_app" / "main_window.py").read_text(encoding="utf-8")
    for text in (state, cache, window):
        assert "field_polygon_source" in text
    assert 'self.field_polygon_source: str = ""' in state
    assert '"field_polygon_source": str(getattr(state, "field_polygon_source", "") or "")' in cache


@pytest.mark.parametrize("phrase", ["请点击："])
def test_derive_blockers_point_at_next_click(phrase):
    window = (ROOT / "src" / "pyside6_app" / "main_window.py").read_text(encoding="utf-8")
    start = window.index("def _on_derive_field_boundary(self)")
    body = window[start:start + 6000]
    assert body.count(phrase) >= 2
