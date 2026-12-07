"""田块边界自动推导（DECISION-083）。

圈选田块不再是必做项：边界由已确认的作业线外包络加缓冲推导，并限制在影像
有效区域内。缓冲按「设定宽度与当地可用空间取小」计算——影像在田头缺数据
（nodata）时，边界不会为了凑够固定缓冲而伸进无数据区。

本模块只做几何，不读写项目状态；调用方负责提供作业线、主方向、米/像素和
可选的有效区域掩膜。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_BUFFER_M = 0.0
_MIN_LINES = 1
_SIDE_SAMPLES = 96
_LATERAL_PERCENTILE = 10.0
_MASK_CHUNK = 2_000_000
_DIAGNOSTIC_PROBE_M = 6.0


def _finite(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _envelope(points: np.ndarray, direction: np.ndarray, normal: np.ndarray):
    axial = points @ direction
    lateral = points @ normal
    return float(axial.min()), float(axial.max()), float(lateral.min()), float(lateral.max())


def _rect_polygon(a0: float, a1: float, l0: float, l1: float,
                  direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    corners = [(a0, l0), (a1, l0), (a1, l1), (a0, l1)]
    return np.array(
        [[a * direction[0] + l * normal[0], a * direction[1] + l * normal[1]] for a, l in corners],
        dtype=np.float64,
    )


def _mask_envelope(mask: np.ndarray, direction: np.ndarray, normal: np.ndarray):
    """识别掩膜在轴向/法向坐标系下的极值包络。

    分块计算，避免整块田（千万级像素）一次性展开成坐标数组。
    """
    points = cv2.findNonZero((np.asarray(mask) > 0).astype(np.uint8))
    if points is None or len(points) == 0:
        return None
    points = points.reshape(-1, 2)
    a_min = l_min = float("inf")
    a_max = l_max = float("-inf")
    for start in range(0, len(points), _MASK_CHUNK):
        block = points[start:start + _MASK_CHUNK].astype(np.float64)
        axial = block @ direction
        lateral = block @ normal
        a_min = min(a_min, float(axial.min()))
        a_max = max(a_max, float(axial.max()))
        l_min = min(l_min, float(lateral.min()))
        l_max = max(l_max, float(lateral.max()))
    return a_min, a_max, l_min, l_max


def _side_reach(valid: np.ndarray, origin: np.ndarray, step: np.ndarray, max_px: float) -> float:
    """从 origin 沿 step 方向走，返回遇到第一个无效像素前能走的像素距离。"""
    height, width = valid.shape
    distance = 0.0
    stride = 1.0
    while distance < max_px:
        probe = origin + step * (distance + stride)
        x = int(round(probe[0]))
        y = int(round(probe[1]))
        if x < 0 or y < 0 or x >= width or y >= height or not valid[y, x]:
            break
        distance += stride
    return distance


def _available_space(
    valid: Optional[np.ndarray],
    envelope: Tuple[float, float, float, float],
    direction: np.ndarray,
    normal: np.ndarray,
    max_px: float,
) -> Dict[str, Optional[float]]:
    """各侧从作业线包络到有效区域边界的可用距离（像素）。

    轴向两侧（田头）取**最小值**：共享田头墙对同侧全部作业线是同一条线，
    墙必须对最紧的那个位置安全。法向两侧（田边）取 **p10**：单个缺口不应
    把整条田边压到贴着最外侧作业线，缺口由末尾的「裁剪到有效区域」兜底。
    """
    if valid is None:
        return {"low": None, "high": None, "lateral_low": None, "lateral_high": None}
    a0, a1, l0, l1 = envelope
    reaches: Dict[str, List[float]] = {
        "low": [], "high": [], "lateral_low": [], "lateral_high": [],
    }
    for lateral in np.linspace(l0, l1, _SIDE_SAMPLES):
        for side, sign in (("low", -1.0), ("high", 1.0)):
            origin = (a1 if sign > 0 else a0) * direction + lateral * normal
            reaches[side].append(_side_reach(valid, origin, direction * sign, max_px))
    for axial in np.linspace(a0, a1, _SIDE_SAMPLES):
        for side, sign in (("lateral_low", -1.0), ("lateral_high", 1.0)):
            origin = axial * direction + (l1 if sign > 0 else l0) * normal
            reaches[side].append(_side_reach(valid, origin, normal * sign, max_px))
    result: Dict[str, Optional[float]] = {}
    for side, values in reaches.items():
        if not values:
            result[side] = None
        elif side in ("low", "high"):
            result[side] = float(min(values))
        else:
            result[side] = float(np.percentile(values, _LATERAL_PERCENTILE))
    return result


def _clip_to_valid(polygon: np.ndarray, valid: np.ndarray) -> Optional[np.ndarray]:
    height, width = valid.shape
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(canvas, [polygon.astype(np.int32)], 255)
    canvas[~valid] = 0
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) <= 0:
        return None
    simplified = cv2.approxPolyDP(largest, 1.5, True).reshape(-1, 2).astype(np.float64)
    return simplified if len(simplified) >= 3 else None


def _polygon_area(polygon: np.ndarray) -> float:
    x = polygon[:, 0]
    y = polygon[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def derive_field_boundary(
    work_lines: Sequence[Sequence[Sequence[float]]],
    main_angle: float,
    mpp: float,
    valid_mask: Optional[np.ndarray] = None,
    buffer_m: float = DEFAULT_BUFFER_M,
    field_mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[List[Tuple[float, float]]], Dict]:
    """从作业线与识别田面推导田块边界。

    参数
    ----
    work_lines
        已确认作业线，点为显示栅格像素坐标。
    main_angle
        主方向（弧度），用于建立轴向/法向坐标系。
    mpp
        每像素米数。
    valid_mask
        可选布尔掩膜，True 表示影像有效；缺数据区为 False。
    buffer_m
        在识别田面之外再外扩的缓冲宽度（米）。
    field_mask
        可选的识别田面掩膜（作物 ∪ 田头）。**田头也是作物**：边界基底必须
        包含它，否则田头作物会被切在边界外。缺省时退回作业线包络。

    返回
    ----
    (边界点列表或 None, 诊断字典)
    """
    diagnostics: Dict = {
        "basis": "work_line_envelope",
        "buffer_m_requested": buffer_m,
        "fallback_reason": None,
    }
    lines = [
        np.asarray(line, dtype=np.float64)
        for line in (work_lines or [])
        if line is not None and len(line) >= 2
    ]
    if len(lines) < _MIN_LINES:
        diagnostics["fallback_reason"] = "no_work_lines"
        return None, diagnostics

    mpp_value = _finite(mpp)
    if mpp_value is None or mpp_value <= 0:
        diagnostics["fallback_reason"] = "invalid_mpp"
        return None, diagnostics

    buffer_value = _finite(buffer_m)
    if buffer_value is None or buffer_value < 0:
        diagnostics["fallback_reason"] = "invalid_buffer"
        return None, diagnostics

    angle = _finite(main_angle)
    if angle is None:
        diagnostics["fallback_reason"] = "invalid_main_angle"
        return None, diagnostics

    direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    points = np.vstack(lines)
    envelope = _envelope(points, direction, normal)
    diagnostics["work_line_envelope_axial_px"] = [envelope[0], envelope[1]]
    diagnostics["work_line_envelope_lateral_px"] = [envelope[2], envelope[3]]
    diagnostics["work_line_count"] = len(lines)

    # 田头也是作物：基底必须覆盖识别到的田面（作物 ∪ 田头），否则田头作物会
    # 被切在边界外。实测整田 4.12 田4：只按作业线推导会把 22.9 m² 田头切在外面。
    if field_mask is not None:
        field_envelope = _mask_envelope(field_mask, direction, normal)
        if field_envelope is not None:
            envelope = (
                min(envelope[0], field_envelope[0]),
                max(envelope[1], field_envelope[1]),
                min(envelope[2], field_envelope[2]),
                max(envelope[3], field_envelope[3]),
            )
            diagnostics["basis"] = "recognized_field_surface"
            diagnostics["field_mask_pixels"] = int(np.count_nonzero(np.asarray(field_mask) > 0))
    diagnostics["envelope_axial_px"] = [envelope[0], envelope[1]]
    diagnostics["envelope_lateral_px"] = [envelope[2], envelope[3]]

    buffer_px = buffer_value / mpp_value
    # 可用空间只是诊断量：缓冲为 0 时也要探出真实余量，否则四侧永远报 0，
    # 界面和论文里就看不出「田头还剩多少可摆弧」。
    probe_px = max(buffer_px * 2.0, _DIAGNOSTIC_PROBE_M / mpp_value)
    available = _available_space(valid_mask, envelope, direction, normal, probe_px)
    diagnostics["available_space_m"] = {
        side: (None if value is None else float(value * mpp_value))
        for side, value in available.items()
    }

    # 缓冲按设定宽度统一外扩；「无数据处自适应剪短」由下面的有效区域裁剪完成，
    # 只剪掉当地没有影像的那一段，不把整条边收缩到最紧处——否则真实田块会被
    # 误判成贴着作物，履带在田边的正常作业会被算成越界。
    diagnostics["buffer_m_effective"] = {
        "low": buffer_value,
        "high": buffer_value,
        "lateral_low": buffer_value,
        "lateral_high": buffer_value,
    }

    buffered = _rect_polygon(
        envelope[0] - buffer_px,
        envelope[1] + buffer_px,
        envelope[2] - buffer_px,
        envelope[3] + buffer_px,
        direction,
        normal,
    )
    buffered_area = _polygon_area(buffered)
    diagnostics["buffered_area_m2"] = buffered_area * mpp_value * mpp_value

    final = buffered
    if valid_mask is not None:
        clipped = _clip_to_valid(buffered, valid_mask.astype(bool))
        if clipped is None:
            diagnostics["fallback_reason"] = "no_valid_area"
            return None, diagnostics
        final = clipped
        clipped_area = _polygon_area(final)
        diagnostics["clipped_area_m2"] = (buffered_area - clipped_area) * mpp_value * mpp_value
        diagnostics["clipped_fraction"] = (
            0.0 if buffered_area <= 0 else float(1.0 - clipped_area / buffered_area)
        )
    diagnostics["area_m2"] = _polygon_area(final) * mpp_value * mpp_value
    diagnostics["point_count"] = int(len(final))
    return [(float(x), float(y)) for x, y in final], diagnostics
