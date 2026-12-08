"""
top_bar.py — Fluent CommandBar 顶部工具栏（无 emoji）
"""
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QPalette, QColor
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLabel,
    QToolButton, QComboBox, QProgressBar, QFrame, QSizePolicy,
)
from pyside6_app.styles import COLORS, ThemeManager, scaled_px
from pyside6_app.ui_icons import (
    undo_icon, redo_icon, theme_icon, settings_icon,
)

# 字体统一由 build_app_font() 提供，这里不要写 font-family（DECISION-046）。

class FluentToolButton(QToolButton):
    def __init__(self, text, action_id, accent=False, parent=None):
        super().__init__(parent)
        self._action_id = action_id
        self._accent = accent
        self.setText(text)
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.setMinimumHeight(32)
        self.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self._update_style()
    def _update_style(self):
        if self._accent:
            self.setStyleSheet(f"QToolButton{{background:{COLORS['accent']};color:{COLORS['on_accent']};border:none;border-radius:4px;padding:5px 16px;font-size:13px;font-weight:bold;}}QToolButton:hover{{background:{COLORS['accent_hover']};}}QToolButton:disabled{{background:{COLORS['btn_disabled']};color:{COLORS['btn_disabled_text']};}}")
            pal = self.palette(); pal.setColor(QPalette.ButtonText, QColor(COLORS['on_accent'])); self.setPalette(pal)
        else:
            self.setStyleSheet(f"QToolButton{{background:{COLORS['bg_light']};color:{COLORS['text']};border:1px solid {COLORS['border']};border-radius:6px;padding:5px 14px;font-size:13px;}}QToolButton:hover{{background:{COLORS['bg_hover']};border-color:{COLORS['border_light']};}}QToolButton:disabled{{background:{COLORS['btn_disabled']};color:{COLORS['btn_disabled_text']};border-color:transparent;}}")
            pal = self.palette(); pal.setColor(QPalette.ButtonText, QColor(COLORS['text'])); self.setPalette(pal)
    def action_id(self):
        return self._action_id

class TopToolbar(QWidget):
    action_clicked = Signal(str)
    tool_changed = Signal(str)
    model_dropdown_opened = Signal()
    model_changed = Signal(str)
    turn_strategy_changed = Signal(str)
    theme_toggle = Signal()

    TURN_STRATEGY_MAP = {
        "自动": "auto", "弓形": "bow", "半圆": "semicircle",
        "梨形": "pear", "鱼尾": "fishtail", "α形": "alpha",
    }
    TURN_STRATEGY_REVERSE = {v: k for k, v in TURN_STRATEGY_MAP.items()}

    ACTION_SPECS = [
        ("打开影像","OPEN",False), ("加载模型","MODEL",False),
        ("AI识别","AI_INFER",True), ("掩膜处理","MASK_PROCESS",False),
        ("农机参数","PARAMS",False), ("起点与可选服务点","ENTRY_EXIT",False),
        ("转弯策略","TURN_STRATEGY",False), ("生成路径","PLAN",True),
        ("演示","PLAY",False), ("导出 TXT","EXPORT",False),
        ("取消任务","CANCEL_TASK",False),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(46)
        self.setObjectName("topToolbar")
        self._action_buttons = {}
        self._history_buttons = {}
        self._filename = ""
        self._build_ui()
        self.refresh_theme()

    def _build_ui(self):
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 6, 12, 6)
        row.setSpacing(4)
        for aid, tip in (("UNDO", "撤销上一步操作"), ("REDO", "重做上一步撤销")):
            btn = self._icon_button(tip, 34, 22)
            btn.clicked.connect(lambda checked, a=aid: self.action_clicked.emit(a))
            self._history_buttons[aid] = btn
            row.addWidget(btn)
        self.set_history_available(False, False)
        # 用间距分组；保留两端按钮的位置习惯，不加竖分隔线。
        row.addSpacing(10)
        self._title_lbl = QLabel("ALIGN 农机作业规划系统")
        row.addWidget(self._title_lbl)
        row.addSpacing(12)
        self.lbl_filename = QLabel()
        self.lbl_filename.setTextFormat(Qt.PlainText)
        self.lbl_filename.setFixedWidth(300)
        self.lbl_filename.hide()
        row.addWidget(self.lbl_filename)
        row.addStretch()

        self._settings_btn = self._icon_button("设置", 38, 24)
        self._settings_btn.clicked.connect(lambda: self.action_clicked.emit("SETTINGS"))
        self._theme_btn = self._icon_button("切换深色/浅色主题", 38, 24)
        self._theme_btn.clicked.connect(self.theme_toggle.emit)
        row.addWidget(self._settings_btn)
        row.addWidget(self._theme_btn)

    @staticmethod
    def _icon_button(tip, width, icon_size):
        btn = QToolButton()
        btn.setToolTip(tip)
        btn.setAccessibleName(tip)
        btn.setFixedSize(width, 34)
        btn.setIconSize(QSize(icon_size, icon_size))
        btn.setCursor(Qt.PointingHandCursor)
        btn.setFocusPolicy(Qt.StrongFocus)
        return btn

    def set_filename(self, path):
        self._filename = path.replace("\\", "/").rsplit("/", 1)[-1]
        self.lbl_filename.setToolTip(self._filename)
        self.lbl_filename.setAccessibleName(self._filename)
        self.lbl_filename.setVisible(bool(self._filename))
        self._update_filename_text()

    def _update_filename_text(self):
        label = self.lbl_filename
        label.setText(label.fontMetrics().elidedText(
            self._filename, Qt.ElideMiddle, label.contentsRect().width(),
        ))

    def update_theme_icon(self, theme_name):
        tips = {
            "dark": "当前: 深色 → 点击切换浅色",
            "light": "当前: 浅色 → 点击切换深色",
        }
        if self._theme_btn:
            self._theme_btn.setIcon(theme_icon(theme_name, COLORS['text_bright']))
            self._theme_btn.setToolTip(tips.get(theme_name, "切换主题"))

    def refresh_theme(self):
        """主题切换后重新应用内联样式"""
        self.setStyleSheet(
            f"QWidget#topToolbar{{background:{COLORS['bg_dark']};border-bottom:1px solid {COLORS['border']};}}")
        for aid, btn in self._history_buttons.items():
            icon_fn = undo_icon if aid == "UNDO" else redo_icon
            btn.setIcon(icon_fn(COLORS['text'], COLORS['text_dim']))
            btn.setStyleSheet(self._icon_button_style())
        # DECISION-047: the utility buttons must keep their surface in both themes.
        utility_style = self._icon_button_style(utility=True)
        self._settings_btn.setStyleSheet(utility_style)
        self._theme_btn.setStyleSheet(utility_style)
        self._settings_btn.setIcon(settings_icon(COLORS['text_bright']))
        self.update_theme_icon(ThemeManager.instance().current_theme())
        self._title_lbl.setStyleSheet(
            f"font-size:{scaled_px(16)}px;font-weight:600;color:{COLORS['text_bright']};")
        self.lbl_filename.setStyleSheet(f"color:{COLORS['text_dim']};font-size:{scaled_px(13)}px;")
        self.lbl_filename.ensurePolished()
        self._update_filename_text()

    def set_worker_cancel_visible(self, visible):
        btn = self._action_buttons.get("CANCEL_TASK")
        if btn:
            btn.setVisible(bool(visible))
            btn.setEnabled(bool(visible))
    def set_action_enabled(self, aid, enabled):
        if aid in self._action_buttons: self._action_buttons[aid].setEnabled(enabled)
    def set_model_loading(self, loading):
        """Disable any toolbar model controls while weights are loading."""
        loading = bool(loading)
        button = self._action_buttons.get("MODEL")
        if button is not None:
            button.setEnabled(not loading)
        combo = getattr(self, "_model_combo", None)
        if combo is not None:
            combo.setEnabled(not loading)
    def set_action_active(self, aid, active):
        if aid in self._action_buttons:
            btn = self._action_buttons[aid]
            if active:
                btn.setStyleSheet(f"QToolButton{{background:{COLORS['accent_bg']};color:{COLORS['text_accent']};border:1px solid {COLORS['accent']};border-radius:4px;padding:5px 12px;font-size:13px;}}")
            else: btn._update_style()
    def set_progress(self, pct, msg=""):
        if not hasattr(self, 'progress_bar'):
            return
        if pct<=0: self.progress_bar.hide(); self.lbl_progress.setText("")
        else: self.progress_bar.show(); self.progress_bar.setValue(pct); self.lbl_progress.setText(msg)
    def set_history_available(self, can_undo, can_redo):
        mapping = {"UNDO": bool(can_undo), "REDO": bool(can_redo)}
        for aid, enabled in mapping.items():
            btn = self._history_buttons.get(aid)
            if btn:
                btn.setEnabled(enabled)

    @staticmethod
    def _icon_button_style(utility=False):
        background = COLORS['bg_light'] if utility else 'transparent'
        edge = COLORS['border'] if utility else 'transparent'
        text = COLORS['text_bright'] if utility else COLORS['text']
        return (
            f"QToolButton{{background:{background};color:{text};"
            f"border:1px solid {edge};border-radius:8px;padding:0;margin:0;}}"
            f"QToolButton:hover{{background:{COLORS['bg_hover']};border-color:{COLORS['border_light']};}}"
            f"QToolButton:pressed{{background:{COLORS['border']};}}"
            f"QToolButton:focus{{border-color:{COLORS['accent']};}}"
            f"QToolButton:disabled{{background:transparent;color:{COLORS['btn_disabled_text']};}}"
        )

    def set_model_name(self, name):
        if "MODEL" not in self._action_buttons:
            return
        if name: d = name[:10]+"…" if len(name)>10 else name
        else: d = "加载模型"
        self._action_buttons["MODEL"].setText(d)
        if hasattr(self, '_model_combo') and name:
            self._model_combo.blockSignals(True)
            idx = self._model_combo.findText(name)
            if idx >= 0:
                self._model_combo.setCurrentIndex(idx)
            self._model_combo.blockSignals(False)
    def set_turn_strategy(self, strategy):
        if "TURN_STRATEGY" not in self._action_buttons:
            return
        labels = {"bow":"弓形转弯","semicircle":"半圆转弯","pear":"梨形转弯","fishtail":"鱼尾折返","auto":"自适应"}
        self._action_buttons["TURN_STRATEGY"].setText(labels.get(strategy,strategy))
        if hasattr(self, '_turn_combo') and strategy in self.TURN_STRATEGY_REVERSE:
            display_label = self.TURN_STRATEGY_REVERSE[strategy]
            self._turn_combo.blockSignals(True)
            idx = self._turn_combo.findText(display_label)
            if idx >= 0:
                self._turn_combo.setCurrentIndex(idx)
            self._turn_combo.blockSignals(False)
    def refresh_actions(self, state):
        """渐进式工具栏 — 操作按钮已移除，保留为空操作"""
        self.set_history_available(
            bool(getattr(state, 'undo_stack', [])),
            bool(getattr(state, 'redo_stack', [])),
        )
        if not self._action_buttons:
            return
        tif = bool(getattr(state, 'tif_path', None))
        hf = bool(getattr(state, 'field_boundary', None) and len(getattr(state, 'field_boundary', [])) >= 3)
        hi = bool(getattr(state, 'inference_done', False))
        hm = bool(getattr(state, 'mask_processed', False))
        hp = bool(getattr(state, 'harvester_params', False))
        he = bool(getattr(state, 'entry_point', None))
        hpl = bool(getattr(state, 'auto_path_planned', False))
        hpt = len(getattr(state, 'path_points', [])) >= 2
        ia = bool(getattr(state, 'anim_active', False))
        rn = bool(getattr(state, 'inference_running', False) or getattr(state, 'mask_processing_running', False) or getattr(state, 'plan_running', False))
        self.set_worker_cancel_visible(rn)

        # ── 可见性（渐进式披露：只显示当前步骤及下一步需要的操作） ──
        self._action_buttons["OPEN"].setVisible(True)
        # 模型：影像加载后才出现
        self._action_buttons["MODEL"].setVisible(tif and not hf and not rn)
        self._set_widget_visible(self._model_combo, tif and not hf and not rn)

        self.set_action_enabled("AI_INFER", hf and not rn)
        self._action_buttons["AI_INFER"].setVisible(tif and hf)

        self.set_action_enabled("MASK_PROCESS", hi and not rn)
        self._action_buttons["MASK_PROCESS"].setVisible(hi)

        self.set_action_enabled("PARAMS", not rn)
        self._action_buttons["PARAMS"].setVisible(hm)

        self.set_action_enabled("ENTRY_EXIT", hm and hp)
        self._action_buttons["ENTRY_EXIT"].setVisible(hm and hp)

        self.set_action_enabled("TURN_STRATEGY", hm)
        self._action_buttons["TURN_STRATEGY"].setVisible(hm)
        self._set_widget_visible(self._turn_combo, hm)

        self.set_action_enabled("PLAN", hm and hp and he and not rn)
        self._action_buttons["PLAN"].setVisible(hm and hp and he)

        self.set_action_enabled("PLAY", hpl or hpt)
        self._action_buttons["PLAY"].setVisible(hpl or hpt)

        self.set_action_enabled("EXPORT", hpl or hpt)
        self._action_buttons["EXPORT"].setVisible(hpl or hpt)

        # 播放按钮文本切换
        if ia:
            self._action_buttons["PLAY"].setText("退出演示")
        else:
            self._action_buttons["PLAY"].setText("演示")

    @staticmethod
    def _set_widget_visible(w, visible):
        """安全设置控件可见性"""
        if w is not None:
            w.setVisible(visible)

    # ── combo helpers ──────────────────────────────────────────────
    @staticmethod
    def _combo_style():
        return (
            f"QComboBox{{background:{COLORS['bg_dark']};color:{COLORS['text']};"
            f"border:1px solid {COLORS['border_light']};border-radius:3px;"
            f"padding:2px 6px;font-size:12px;min-height:20px;}}"
            f"QComboBox::drop-down{{border:none;}}"
            f"QComboBox QAbstractItemView{{background:{COLORS['bg_dark']};"
            f"color:{COLORS['text']};selection-background-color:{COLORS['accent_bg']};}}"
        )

    def _on_model_changed(self, index):
        """Emit model_changed with the selected model name (skip placeholder)."""
        if not hasattr(self, '_model_combo') or index <= 0:
            return
        name = self._model_combo.itemText(index)
        self.model_changed.emit(name)
        self.model_dropdown_opened.emit()

    def _on_turn_changed(self, index):
        """Emit turn_strategy_changed with the internal key."""
        if not hasattr(self, '_turn_combo'):
            return
        label = self._turn_combo.itemText(index)
        key = self.TURN_STRATEGY_MAP.get(label, "auto")
        self.turn_strategy_changed.emit(key)

    def populate_models(self, model_list):
        """Fill the model combo box with *model_list* (list of display names)."""
        if not hasattr(self, '_model_combo'):
            return
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        self._model_combo.addItem("— 选择模型 —")
        for name in model_list:
            self._model_combo.addItem(name)
        self._model_combo.blockSignals(False)

    def set_current_model(self, name):
        """Select the model combo item matching *name*."""
        if not hasattr(self, '_model_combo'):
            return
        self._model_combo.blockSignals(True)
        idx = self._model_combo.findText(name)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        self._model_combo.blockSignals(False)

    def set_current_strategy(self, key):
        """Select the turn-strategy combo item matching internal *key*."""
        if not hasattr(self, '_turn_combo'):
            return
        if key not in self.TURN_STRATEGY_REVERSE:
            return
        label = self.TURN_STRATEGY_REVERSE[key]
        self._turn_combo.blockSignals(True)
        idx = self._turn_combo.findText(label)
        if idx >= 0:
            self._turn_combo.setCurrentIndex(idx)
        self._turn_combo.blockSignals(False)
