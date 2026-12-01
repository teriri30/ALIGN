"""内置案例图全流程核查：华南农大 TXT + 星光逐点直行（DECISION-076 回归冒烟）。

用法：
    python scripts/smoke_xingguang_pipeline.py
    # GPU 推理有非确定性，可先用一次不带缓存的运行落地掩膜后复用：
    set MASK_CACHE=outputs/smoke_xg/mask_cache.npz

核查项：
1. 星光模式 plan_path 在真实作业线上能产出路径
2. 导出后的相邻航点间距 > 1 m
3. 转弯段为「延长→横移→进入」，两侧只延长配置值（默认 1.1 m）
4. 协议错误仍报告，田界越界可单独提示
5. JSON V1.0 导出 + 回读一致
6. 华南农大 TXT 坐标 10 位小数、回读通过
7. 套圈模式（对照）正常
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("ALIGN_DISABLE_AUTO_START", "1")

import numpy as np
import rasterio
from pyproj import Transformer

from config import Config
from geo import GeoUtils
from inference import InferenceRunner, ModelEngine
from pyside6_app.workers import display_affine
from raster_preprocessing import read_rgb_raster
from state import AppState

TIF = ROOT / "data" / "builtin" / "field_sample.tif"
OUT = Path(os.environ.get("SMOKE_OUT", ROOT / "outputs" / "smoke_xg"))
OUT.mkdir(parents=True, exist_ok=True)

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# ---- 读图 + 配准（与 smoke_full_pipeline 相同） ----
cfg = Config()
with rasterio.open(TIF) as src:
    full_h, full_w = int(src.height), int(src.width)
    rgb, _ = read_rgb_raster(src, out_shape=(full_h, full_w),
                             config=cfg.section("raster_preprocessing"))
    transform = src.transform
    crs_value = src.crs.to_string()
geo = GeoUtils()
geo.clear()
geo.set_affine(transform, Transformer.from_crs(crs_value, "EPSG:4326", always_xy=True),
               source_crs=crs_value)
disp_h, disp_w = full_h, full_w
boundary = [[0.0, 0.0], [disp_w - 1.0, 0.0], [disp_w - 1.0, disp_h - 1.0], [0.0, disp_h - 1.0]]

# ---- 识别 ----
model = ROOT / "data" / "models" / "yolo11m_seg_best.pt"  # registry 首选，与冒烟脚本一致
engine = ModelEngine()
assert engine.load(str(model)), "模型加载失败"
state = AppState()
state.safe_update(tif_path=str(TIF), field_boundary=boundary,
                  current_model_path=str(model), display_w=disp_w, display_h=disp_h,
                  full_width=full_w, full_height=full_h, mask_offset_x=0, mask_offset_y=0)
MASK_CACHE = Path(os.environ.get("MASK_CACHE") or str(OUT / "mask_cache.npz"))
if MASK_CACHE.is_file():
    # 复用既有识别结果（GPU 推理有非确定性，避免每次冒烟抽中不同掩膜）
    print(f"[INFO] 加载缓存掩膜 {MASK_CACHE}")
    blob = np.load(MASK_CACHE)
    key = "mask" if "mask" in blob else list(blob.keys())[0]
    state.safe_update(mask_raw=np.asarray(blob[key], dtype=np.uint8))
else:
    print(f"[INFO] 模型 {model.name}，识别中…", flush=True)
    runner = InferenceRunner(state, engine, geo)
    runner.start_from_tif(str(TIF), (disp_h, disp_w), boundary, 1)
    deadline = time.time() + 900
    while getattr(state, "inference_running", False):
        assert time.time() < deadline, "识别超时"
        time.sleep(0.5)
    np.savez_compressed(MASK_CACHE, mask=np.asarray(state.mask_raw, dtype=np.uint8))
    print(f"[INFO] 掩膜已缓存到 {MASK_CACHE}（删除可强制重新识别）")
mask_raw = np.asarray(state.mask_raw)
print(f"[INFO] 掩膜前景占比 {(mask_raw > 0).mean():.4f}")

# ---- 掩膜优化 ----
from mask_processor import process_mask
processed = process_mask(mask_raw, geo=geo, state=state, config=cfg.section("mask_processing"))
state.safe_update(mask_processed=True, mask_result=processed)
wide = processed.get("wide_bands") or []
print(f"[INFO] 主体区 {len(wide)} 条")
assert wide, "无主体区"

# ---- 作业线 ----
from path_planner import prepare_operator_centerline_plan, prepare_band_centerlines, plan_path
catalog = prepare_operator_centerline_plan(
    wide, np.asarray(processed["processed_mask"]), processed.get("main_angle", 0.0),
    geo=geo, state=state, config=cfg.section("path_planning"),
    detected_mask=getattr(state, "inference_original_mask", None))
centerline_catalog = dict((catalog or {}).get("catalog")
                          or ((catalog or {}).get("layout") or {}).get("centerline_catalog") or {})
items = centerline_catalog.get("items") or []
assert items, "无中心线"
state.safe_update(centerline_catalog=centerline_catalog,
                  selected_centerline_ids=[str(i["id"]) for i in items if i.get("id")])
print(f"[INFO] 中心线 {len(items)} 条，全选")

# ---- 起点（与 _suggest_service_points 一致：反方向外延 1.5 m） ----
lines, _ = prepare_band_centerlines(wide, float(processed.get("main_angle", 0.0) or 0.0),
                                    geo=geo, state=state, config=cfg.section("path_planning"))
first = lines[0]
entry = np.asarray(first[0], dtype=np.float64)
nxt = np.asarray(first[1], dtype=np.float64)
ppm = geo.pixels_per_meter(float(entry[0]), float(entry[1]))
d = entry - nxt
n = float(np.linalg.norm(d))
if n > 1e-9:
    entry = entry + d / n * max(1.0, 1.5 * ppm)
state.safe_update(entry_point=(float(entry[0]), float(entry[1])),
                  entry_point_locked=True, harvester_params_confirmed=True)

mpp = geo.meters_per_pixel(disp_w / 2, disp_h / 2)
extension_default = cfg.HEADLAND_TURN_EXTENSION_M
print(f"[INFO] mpp={mpp:.5f} m/px，延长 {extension_default:g}m = {extension_default/mpp:.1f} px")


def run_plan(turn_strategy, extension_m=extension_default):
    state.turn_strategy = turn_strategy
    pcfg = cfg.section("path_planning").copy()
    pcfg["selected_centerline_ids"] = list(state.selected_centerline_ids)
    pcfg["turn_strategy"] = turn_strategy
    pcfg["headland_turn_extension_m"] = extension_m
    return plan_path(wide, np.asarray(processed["processed_mask"]),
                     float(processed.get("main_angle", 0.0) or 0.0),
                     geo=geo, state=state, config=pcfg,
                     detected_mask=getattr(state, "inference_original_mask", None),
                     all_bands=processed.get("all_bands") or [])


# ================= 套圈（对照） ----
res_c = run_plan("contour")
check("套圈模式产出路径", bool(res_c.get("full_path")), str(res_c.get("description"))[:80])

# ---- 华南农大 TXT 导出 + 10 位精度 ----
from path_planner import export_machine_compatibility_path
from machine_path_format import read_machine_path_count
gp_c = res_c.get("geo_points") or []
txt_dir = OUT / "txt"
txt_dir.mkdir(exist_ok=True)
try:
    compat_points, diag = export_machine_compatibility_path(gp_c, str(txt_dir / "route"))
    files = diag.get("output_files") or []
    check("华南农大 TXT 导出", bool(files), f"{len(files)} 文件 {len(compat_points)} 点")
    sample_line = None
    for fp in files:
        for ln in Path(fp).read_text(encoding="utf-8").splitlines():
            if ln.startswith("$PATH"):
                sample_line = ln
                break
        if sample_line:
            break
    lat_f = sample_line.split(",")[4]
    check("TXT 坐标 10 位小数", "." in lat_f and len(lat_f.split(".")[1]) == 10, sample_line[:60])
    cnt = read_machine_path_count(Path(files[0]))
    check("TXT 回读", cnt > 0, f"首文件 {cnt} 点")
except Exception as exc:
    check("华南农大 TXT 导出", False, repr(exc))

# ================= 星光逐点直行 ----
res_x = run_plan("xingguang_waypoints")
val = res_x.get("validation") or {}
issue = val.get("xingguang_protocol_issue")
check("星光模式产出路径", bool(res_x.get("full_path")), str(res_x.get("description"))[:100])
boundary_only = bool(issue) and "越出田块边界" in str(issue)
check("星光校验无协议问题（全图边界越界属预期 fail-closed）",
      (not issue) or boundary_only, f"issue={issue}")

# 段结构：转弯段应为四点「延长→横移→进入」
segs = res_x.get("full_path") or []
kinds = res_x.get("segment_types") or []
turns = [s for s, k in zip(segs, kinds) if k == "turn_approach"]
works = [s for s, k in zip(segs, kinds) if k == "work"]
check("星光转弯段均为四点段", bool(turns) and all(len(s) == 4 for s in turns),
      f"{len(turns)} 个转弯段，{[len(s) for s in turns][:6]}…")

ext_lens = []
for s in turns:
    if len(s) == 4:
        ext_lens.append(geo.pixel_distance_m(s[0], s[1]))
        ext_lens.append(geo.pixel_distance_m(s[2], s[3]))
check("两侧均只短延伸配置值", bool(ext_lens) and all(
    abs(length - extension_default) <= 0.05 for length in ext_lens
), f"{len(ext_lens)} 段，范围 {min(ext_lens, default=0):.2f}–{max(ext_lens, default=0):.2f} m")

# 航点间距 > 1m（用户口径验证，用导出点列）
from xingguang_export import prepare_xingguang_route
geo_segments = res_x.get("geo_points") or []
# geo_points 是扁平列表；按段长切片
path_segments_px = segs
geo_flat = geo_segments
gx = []
start = 0
for seg in path_segments_px:
    stop = start + len(seg)
    gx.append(geo_flat[start:stop])
    start = stop
try:
    points = prepare_xingguang_route(gx, kinds, waypoint_mode=True)
    check("星光航点生成", len(points) >= 2, f"{len(points)} 点")
    dists = []
    for i in range(1, len(points)):
        a, b = points[i - 1], points[i]
        ddx = (a["lon"] - b["lon"]) * 111320 * math.cos(math.radians(a["lat"]))
        ddy = (a["lat"] - b["lat"]) * 110540
        dists.append(math.hypot(ddx, ddy))
    below = [dd for dd in dists if dd <= 1.0]
    check("全部相邻航点 >1m（宽行口径）", not below,
          f"{len(dists)} 段，min={min(dists):.3f}m" + (f"，违规 {len(below)} 段" if below else ""))
except Exception as exc:
    check("星光航点生成", False, repr(exc))

# JSON 导出 + 回读（write_xingguang_route 内部已做回读一致性校验）
try:
    from xingguang_export import write_xingguang_route, read_xingguang_route
    json_dir = OUT / "json"
    json_dir.mkdir(exist_ok=True)
    target = json_dir / "route.json"
    target.unlink(missing_ok=True)
    lonlat = [(p["lon"], p["lat"]) for p in points]
    expected = write_xingguang_route(target, lonlat)
    reread = read_xingguang_route(target)
    check("JSON V1.0 导出+回读", reread == expected and len(reread) == len(lonlat),
          f"{len(reread)} 点")
except Exception as exc:
    check("JSON V1.0 导出", False, repr(exc))

# 延长为 0 退化对照
res_x0 = run_plan("xingguang_waypoints", extension_m=0.0)
t0 = [s for s, k in zip(res_x0.get("full_path") or [], res_x0.get("segment_types") or [])
      if k == "turn_approach"]
check("延长=0 退化为端点直连", bool(t0) and all(len(s) == 2 for s in t0),
      f"{len(t0)} 个转弯段，点数={[len(s) for s in t0][:6]}")

print()
if failures:
    print("失败项:", failures)
    sys.exit(1)
print("全部核查通过")
