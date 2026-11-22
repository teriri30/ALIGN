"""ALIGN 界面截图工具：进程内 QWidget.grab() 渲染，不依赖屏幕截图。

用途：论文配图 / 文档配图的可复现产出。所有截图在 SHOTS 清单登记，
一条命令批量重出；界面改动后重跑一次即可全部更新，不需要手点重截。

用法（任意工作目录，脚本自己定位仓库）：

    python tools/capture_ui.py --list
    python tools/capture_ui.py --all
    python tools/capture_ui.py --shot main_empty --shot dialog_settings
    python tools/capture_ui.py --all --out outputs/ui_screenshots --scale 1.25

实现要点（2026-11 调研结论）：

- 进程内 grab：绕过屏幕，不受遮挡与其他窗口影响。QScreen.grabWindow
  抓的是屏幕像素，遮挡窗口会一起进图，不可用。
- DPI 钉死：QT_ENABLE_HIGHDPI_SCALING=0 + QT_SCALE_FACTOR=--scale，
  任何机器出图尺寸一致（125% 缩放的笔记本和 100% 的台式机同图同尺寸）。
- WA_DontShowOnScreen：窗口不弹屏、不抢焦点；仍走 Windows 平台插件，
  字体渲染正常。注意 QT_QPA_PLATFORM=offscreen 在 Windows 缺字体数据库，
  中文会渲染成方框，不能用。
- settle：多轮 processEvents + 短睡眠，等定时器、延迟布局和后台 worker
  的 queued 信号全部落地再抓，避免半成品帧。
- 交互一律直接调用控件方法（click()/setter），不模拟鼠标事件
  （QGraphicsView 体系下合成鼠标事件不可靠）。

纪律：本脚本只读项目数据（config/缓存恢复），不触发任何写盘动作
（不接受对话框、不保存参数）。截图产物默认写到 outputs/（已 gitignore）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# 必须在任何 PySide6 import 之前钉死环境。
_SCALE = "1.0"
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
os.environ["QT_SCALE_FACTOR"] = _SCALE
# 阻止 MainWindow 启动 300ms 后弹 LauncherDialog 项目选择器。
os.environ["ALIGN_DISABLE_AUTO_START"] = "1"

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyleFactory  # noqa: E402


# ---------------------------------------------------------------- 基础件


def create_app(scale: str) -> QApplication:
    """复刻 app_entry.run_app 的应用级设置，但不进入 exec()。"""
    os.environ["QT_SCALE_FACTOR"] = scale
    from PySide6 import QtCore
    from PySide6.QtGui import QFont

    QtCore.QCoreApplication.setAttribute(
        Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True
    )
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0]])
    app.setApplicationName("ALIGN 农机作业规划系统")
    app.setOrganizationName("ZHL")
    try:
        from pyside6_app.ui_tooltips import install_fast_tooltips

        install_fast_tooltips(app, "Fusion")
    except Exception:
        app.setStyle(QStyleFactory.create("Fusion"))
    try:
        from pyside6_app.styles import build_stylesheet

        app.setStyleSheet(build_stylesheet())
    except Exception:
        pass
    from app_entry import build_app_font

    font = build_app_font()
    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    app.setFont(font)
    return app


def settle(app: QApplication, rounds: int = 12, sleep_s: float = 0.05) -> None:
    """让定时器/延迟布局/queued 信号落地。单次 processEvents 不够。"""
    for _ in range(rounds):
        app.processEvents()
        time.sleep(sleep_s)


def wait_until(app: QApplication, predicate, timeout_s: float, label: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.1)
    raise TimeoutError(f"等待超时（{timeout_s:.0f}s）：{label}")


def show_hidden(widget) -> None:
    """show 但不弹屏不抢焦点（Windows 平台插件仍在，字体正常）。"""
    widget.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    widget.show()


def grab(widget, path: Path) -> dict:
    """widget.grab() 存 PNG，返回报告条目。失败抛异常而不是留黑图。"""
    pixmap = widget.grab()
    if pixmap.isNull():
        raise RuntimeError("grab() 返回空像素图")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not pixmap.save(str(path), "PNG"):
        raise RuntimeError(f"PNG 写入失败：{path}")
    dpr = pixmap.devicePixelRatio()
    return {
        "file": str(path),
        "width_px": int(pixmap.width() * dpr),
        "height_px": int(pixmap.height() * dpr),
        "device_pixel_ratio": dpr,
    }


# ---------------------------------------------------------------- 截图清单


@dataclass
class Ctx:
    app: QApplication
    window: object  # MainWindow，懒创建
    out_dir: Path
    report: list = field(default_factory=list)


@dataclass
class Shot:
    name: str
    title: str
    prepare: object  # callable(ctx) -> (widget, cleanup_callable|None)
    needs_image: bool = False


def _ensure_window(ctx: Ctx) -> None:
    if ctx.window is None:
        from pyside6_app.main_window import MainWindow

        ctx.window = MainWindow()
        show_hidden(ctx.window)
        settle(ctx.app)


def _ui_busy(window) -> bool:
    """影像加载后是否仍有后台活动（含缓存恢复与历史读取）。"""
    try:
        if window._has_background_worker() or window._project_processing_busy():
            return True
        cancel = getattr(window, "btn_cancel_task", None)
        if cancel is not None and cancel.isVisible():
            return True
        status = window.lbl_status.text()
        return "正在" in str(status)
    except Exception:
        return True  # 探测失败按忙处理，fail closed


def _wait_for_quiet(app: QApplication, window, quiet_s: float, timeout_s: float) -> None:
    """等一个连续 quiet_s 秒的无活动窗口期。

    缓存恢复由 QTimer.singleShot(0) 在影像加载完成后才启动；只在某一瞬间
    判定"没有 worker"会撞上启动前的缝隙，抓到恢复中途的半成品状态。
    """
    deadline = time.monotonic() + timeout_s
    quiet_since = None
    while time.monotonic() < deadline:
        app.processEvents()
        if _ui_busy(window):
            quiet_since = None
        else:
            if quiet_since is None:
                quiet_since = time.monotonic()
            elif time.monotonic() - quiet_since >= quiet_s:
                return
        time.sleep(0.15)
    raise TimeoutError(f"等待界面静止超时（{timeout_s:.0f}s）")


def _ensure_image(ctx: Ctx) -> None:
    """加载内置测试影像并等缓存恢复全部落地（可复现的初始状态）。"""
    window = ctx.window
    if getattr(window.state, "tif_path", ""):
        return
    from builtin_test_assets import builtin_test_image

    path = builtin_test_image()
    if not path:
        raise RuntimeError("内置测试影像缺失（data/ 不完整）")
    window._load_tif_path(path)
    wait_until(
        ctx.app,
        lambda: bool(getattr(window.state, "tif_path", "")),
        timeout_s=240.0,
        label="影像加载",
    )
    _wait_for_quiet(ctx.app, window, quiet_s=3.0, timeout_s=240.0)
    # 影像入画后再给视图几轮重排与重绘机会。
    try:
        window.image_view.viewer.fit_to_view()
    except Exception:
        pass
    _wait_for_quiet(ctx.app, window, quiet_s=1.5, timeout_s=60.0)
    settle(ctx.app, rounds=12)


# ---- 各镜头：prepare 返回要抓的控件与清理函数 ----


def _prep_main_window(ctx: Ctx):
    return ctx.window, None


def _prep_dialog_settings(ctx: Ctx):
    from pyside6_app.dialogs import SettingsDialog

    dlg = SettingsDialog(ctx.window.cfg.snapshot(), ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_harvester_params(ctx: Ctx):
    from pyside6_app.dialogs import MachinePresetEditDialog

    window = ctx.window
    presets = window._machine_presets()
    key = getattr(window.state, "machine_preset", None) or next(iter(presets))
    info = presets[key]
    params = window._effective_harvester_params(
        getattr(window.state, "harvester_params", {}) or {}
    )
    dlg = MachinePresetEditDialog(
        params, window, label=info["label"], protocol=info["protocol"]
    )
    # 与真实菜单路径一致的标题（设置 → 农机参数 → 自定义输入）。
    dlg.setWindowTitle(f"{info['label']} · 编辑预设")
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _builtin_models(ctx: Ctx):
    window = ctx.window
    models = window._refresh_builtin_models()
    if not models:
        raise RuntimeError("内置模型列表为空（data/models 不完整）")
    return models


def _prep_dialog_model_manager(ctx: Ctx):
    from pyside6_app.dialogs import ModelManagerDialog

    models = _builtin_models(ctx)
    cur = str(getattr(ctx.window.state, "current_model_path", "") or "")
    dlg = ModelManagerDialog(models, cur, ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_model_import(ctx: Ctx):
    from pyside6_app.dialogs import ModelImportDialog

    dlg = ModelImportDialog(_builtin_models(ctx), ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_preset_manager(ctx: Ctx):
    from pyside6_app.dialogs import MachinePresetManagerDialog

    dlg = MachinePresetManagerDialog(ctx.window._machine_presets(), ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_machine_recommendation(ctx: Ctx):
    from pyside6_app.dialogs import MachineRecommendationDialog

    recommendation = ctx.window._build_machine_recommendation(None)
    dlg = MachineRecommendationDialog(recommendation, ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_route_export(ctx: Ctx):
    from pyside6_app.dialogs import RouteExportDialog

    dlg = RouteExportDialog(ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_loading(ctx: Ctx):
    from pyside6_app.dialogs import LoadingProgress

    dlg = LoadingProgress("影像加载中", "正在读取 GeoTIFF 金字塔…", ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_project_log(ctx: Ctx):
    from pyside6_app.dialogs import ProjectLogDialog

    dlg = ProjectLogDialog(ctx.window._journal.recent(100), ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_action_log(ctx: Ctx):
    import interaction_log
    from pyside6_app.dialogs import ActionLogDialog

    log = interaction_log.action_log()
    text = interaction_log.format_records(log.recent(500)) or "本次会话还没有操作记录。"
    dlg = ActionLogDialog(text, str(log.log_path()), parent=ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_diagnosis(ctx: Ctx):
    from pyside6_app.dialogs import DiagnosisDialog

    window = ctx.window
    dlg = DiagnosisDialog(
        {
            "Python": sys.version,
            "影像": os.path.basename(window._tif_path or "?"),
            "模型": "已加载" if window.model_engine.is_loaded() else "未加载",
            "田块边界": f"{len(getattr(window.state, 'field_boundary', []))} 点",
            "路径点": f"{len(getattr(window.state, 'path_points', []))} 点",
            "地理坐标": "可用" if window.geo.is_ready() else "不可用",
            "转弯策略": getattr(window.state, "turn_strategy", "auto"),
        },
        window,
    )
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_paper_experiment(ctx: Ctx):
    from pyside6_app.dialogs import PaperExperimentDialog

    dlg = PaperExperimentDialog(ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


def _prep_dialog_launcher(ctx: Ctx):
    from pyside6_app.launcher import LauncherDialog

    dlg = LauncherDialog(ctx.window)
    show_hidden(dlg)
    settle(ctx.app)
    return dlg, dlg.close


SHOTS = [
    Shot("main_empty", "主界面（未导入影像）", _prep_main_window),
    Shot("main_with_image", "主界面（内置测试影像）", _prep_main_window, needs_image=True),
    Shot("dialog_settings", "系统设置对话框", _prep_dialog_settings),
    Shot("dialog_harvester_params", "农机参数对话框", _prep_dialog_harvester_params),
    Shot("dialog_preset_manager", "管理机具预设对话框", _prep_dialog_preset_manager),
    Shot("dialog_machine_recommendation", "农机参数智能推荐对话框", _prep_dialog_machine_recommendation),
    Shot("dialog_model_manager", "模型管理对话框", _prep_dialog_model_manager),
    Shot("dialog_model_import", "导入模型对话框", _prep_dialog_model_import),
    Shot("dialog_route_export", "作业路线导出对话框", _prep_dialog_route_export),
    Shot("dialog_loading", "进度对话框", _prep_dialog_loading),
    Shot("dialog_project_log", "项目日志对话框", _prep_dialog_project_log),
    Shot("dialog_action_log", "操作记录对话框", _prep_dialog_action_log),
    Shot("dialog_diagnosis", "诊断信息对话框", _prep_dialog_diagnosis),
    Shot("dialog_paper_experiment", "论文消融实验中心", _prep_dialog_paper_experiment),
    Shot("dialog_launcher", "项目选择器（启动器）", _prep_dialog_launcher),
]
SHOT_BY_NAME = {shot.name: shot for shot in SHOTS}


# ---------------------------------------------------------------- 主流程


def run_shots(names, out_dir: Path, scale: str) -> int:
    app = create_app(scale)
    ctx = Ctx(app=app, window=None, out_dir=out_dir)
    selected = [SHOT_BY_NAME[name] for name in names]
    # 清单顺序即状态推进顺序（main_empty 必须在影像加载之前）。
    ordered = [shot for shot in SHOTS if shot in selected]

    failures = 0
    for shot in ordered:
        started = time.monotonic()
        entry = {"shot": shot.name, "title": shot.title}
        try:
            if shot.needs_image:
                _ensure_window(ctx)
                _ensure_image(ctx)
            else:
                _ensure_window(ctx)
            widget, cleanup = shot.prepare(ctx)
            settle(ctx.app)
            entry.update(grab(widget, out_dir / f"{shot.name}.png"))
            if cleanup is not None:
                cleanup()
                settle(ctx.app, rounds=4)
            entry["ok"] = True
            print(
                f"[OK] {shot.name}: {entry['width_px']}x{entry['height_px']} "
                f"-> {entry['file']}"
            )
        except Exception as exc:  # 一个镜头失败不拖死整批
            entry["ok"] = False
            entry["error"] = str(exc)
            failures += 1
            print(f"[FAIL] {shot.name}: {exc}")
        entry["seconds"] = round(time.monotonic() - started, 2)
        ctx.report.append(entry)

    report_path = out_dir / "_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "tool": "tools/capture_ui.py",
                "scale": scale,
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "shots": ctx.report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"报告：{report_path}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ALIGN 界面截图（进程内渲染，可复现）")
    parser.add_argument("--shot", action="append", default=[], help="镜头名，可重复")
    parser.add_argument("--all", action="store_true", help="跑清单全部镜头")
    parser.add_argument("--list", action="store_true", help="列出清单后退出")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "outputs" / "ui_screenshots"),
        help="输出目录（默认 outputs/ui_screenshots）",
    )
    parser.add_argument(
        "--scale", default=_SCALE, help="QT_SCALE_FACTOR，默认 1.0（论文建议 1.25 起）"
    )
    args = parser.parse_args()

    if args.list:
        for shot in SHOTS:
            marker = "（需加载测试影像）" if shot.needs_image else ""
            print(f"{shot.name}\t{shot.title}{marker}")
        return 0

    names = list(args.shot)
    if args.all:
        names = [shot.name for shot in SHOTS]
    if not names:
        parser.error("请用 --shot 指定镜头或 --all 跑全部（--list 看清单）")
    unknown = [name for name in names if name not in SHOT_BY_NAME]
    if unknown:
        parser.error(f"未知镜头：{', '.join(unknown)}（--list 看清单）")

    out_dir = Path(args.out)
    return run_shots(names, out_dir, str(args.scale))


if __name__ == "__main__":
    sys.exit(main())
