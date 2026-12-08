"""DECISION-086：「自动推导边界」必须真的接在界面上，而不只是命令行里有。"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_draw_field_row_offers_derive_button():
    panels = (ROOT / "src" / "pyside6_app" / "panels.py").read_text(encoding="utf-8")
    assert '"id": "draw_field"' in panels
    assert '"secondary_action": "自动推导边界"' in panels
    assert "secondary_action_clicked = Signal(str)" in panels
    assert "field_derive_requested = Signal()" in panels


def test_field_derive_action_buttons_fit_at_compact_width_and_ui_scales():
    from PySide6.QtGui import QFontMetrics
    from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionButton
    from pyside6_app.panels import TASK_PANEL_COMPACT_MIN_WIDTH, TaskPanel
    from pyside6_app.styles import scaled_px, set_ui_scale, ui_scale

    app = QApplication.instance() or QApplication([])
    original_scale = ui_scale()
    panel = TaskPanel()
    panel.resize(TASK_PANEL_COMPACT_MIN_WIDTH, 720)
    panel.show()
    app.processEvents()
    card = panel._step_cards[1]
    card.set_expanded(True, animate=False)
    row = panel._task_widgets["draw_field"]
    buttons = (row._action_btn, row._secondary_btn, row._delete_btn)
    try:
        for scale in (1.0, 1.25, 1.5, 1.0):
            set_ui_scale(scale)
            panel.refresh_theme()
            app.processEvents()

            assert row.isVisible()
            assert row.width() >= 260
            assert row._secondary_btn.text() == "自动推导边界"
            assert all(button.isVisible() for button in buttons)
            assert row._status.isVisible()
            assert row.layout().count() == 4  # title, actions, derive action, progress
            action_layout = row.layout().itemAt(1).layout()
            derive_layout = row.layout().itemAt(2).layout()
            assert action_layout.itemAt(1).widget() is row._action_btn
            assert action_layout.itemAt(2).widget() is row._delete_btn
            assert derive_layout.itemAt(0).widget() is row._secondary_btn
            assert row._status.geometry().top() == row._action_btn.geometry().top()
            assert row._status.geometry().top() < row._secondary_btn.geometry().top()
            assert row.height() == row.minimumHeight()
            for button in buttons:
                assert button.font().pixelSize() == scaled_px(13)
                metrics = QFontMetrics(button.font())
                option = QStyleOptionButton()
                button.initStyleOption(option)
                text_rect = button.style().subElementRect(
                    QStyle.SE_PushButtonContents, option, button
                )
                assert text_rect.width() >= metrics.horizontalAdvance(button.text())
                assert text_rect.height() >= metrics.height()
                assert row.contentsRect().contains(button.geometry())
                assert button.visibleRegion().boundingRect() == button.rect()
            assert all(
                not first.geometry().intersects(second.geometry())
                for index, first in enumerate(buttons)
                for second in buttons[index + 1:]
            )
            assert card._content.rect().contains(row.geometry())
            assert row.rect().contains(row._progress.geometry())
    finally:
        panel.close()
        panel.deleteLater()
        set_ui_scale(original_scale)
        app.processEvents()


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
