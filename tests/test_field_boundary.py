"""DECISION-083：田块边界自动推导。"""
import math

import numpy as np
import pytest

from field_boundary import DEFAULT_BUFFER_M, derive_field_boundary


def _lines():
    return [
        [(10.0, 10.0), (90.0, 10.0)],
        [(10.0, 20.0), (90.0, 20.0)],
        [(10.0, 30.0), (90.0, 30.0)],
    ]


def test_requires_work_lines():
    points, diagnostics = derive_field_boundary([], main_angle=0.0, mpp=0.1)
    assert points is None
    assert diagnostics["fallback_reason"] == "no_work_lines"


def test_rejects_invalid_mpp():
    points, diagnostics = derive_field_boundary(_lines(), main_angle=0.0, mpp=0.0)
    assert points is None
    assert diagnostics["fallback_reason"] == "invalid_mpp"


def test_envelope_plus_buffer_without_valid_mask():
    points, diagnostics = derive_field_boundary(_lines(), main_angle=0.0, mpp=0.1, buffer_m=3.0)
    assert points is not None
    assert diagnostics["fallback_reason"] is None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    # 包络 x∈[10,90] y∈[10,30]，各向外扩 3 m = 30 px
    assert min(xs) == pytest.approx(-20.0)
    assert max(xs) == pytest.approx(120.0)
    assert min(ys) == pytest.approx(-20.0)
    assert max(ys) == pytest.approx(60.0)
    assert diagnostics["area_m2"] == pytest.approx(140 * 80 * 0.01)
    assert diagnostics["buffer_m_requested"] == pytest.approx(3.0)


def test_local_shortening_keeps_other_sides_at_full_buffer():
    """无数据处只剪掉当地那一段，其余边保持设定缓冲。"""
    valid = np.zeros((120, 200), dtype=bool)
    valid[5:35, 0:101] = True  # 高侧只到 x=100，比包络 90 多 10 px = 1 m
    points, diagnostics = derive_field_boundary(
        _lines(), main_angle=0.0, mpp=0.1, valid_mask=valid, buffer_m=3.0
    )
    assert points is not None
    # 缓冲按设定值统一外扩，不因某一处缺数据而整边收缩
    assert diagnostics["buffer_m_effective"]["high"] == pytest.approx(3.0)
    assert diagnostics["buffer_m_effective"]["low"] == pytest.approx(3.0)
    # 但当地可用空间如实记录，供界面提示
    assert diagnostics["available_space_m"]["high"] == pytest.approx(1.0, abs=0.05)
    assert diagnostics["available_space_m"]["low"] == pytest.approx(1.0, abs=0.05)
    # 边界被裁到有效区域内
    assert max(p[0] for p in points) <= 100.0
    assert min(p[1] for p in points) >= 5.0
    assert max(p[1] for p in points) <= 34.0
    assert diagnostics["clipped_fraction"] > 0.0


def test_boundary_never_enters_nodata():
    valid = np.zeros((120, 200), dtype=bool)
    valid[0:60, 0:200] = True
    valid[0:60, 150:200] = False  # 右上角缺数据
    points, diagnostics = derive_field_boundary(
        _lines(), main_angle=0.0, mpp=0.1, valid_mask=valid, buffer_m=3.0
    )
    assert points is not None
    for x, y in points:
        assert valid[int(round(y)), int(round(x))], "边界点落在 nodata 内"
    assert diagnostics["clipped_fraction"] >= 0.0


def test_no_valid_area_fails_closed():
    valid = np.zeros((120, 200), dtype=bool)
    points, diagnostics = derive_field_boundary(
        _lines(), main_angle=0.0, mpp=0.1, valid_mask=valid, buffer_m=3.0
    )
    assert points is None
    assert diagnostics["fallback_reason"] == "no_valid_area"


def test_rotated_field_uses_main_angle_frame():
    angle = math.radians(30.0)
    direction = np.array([math.cos(angle), math.sin(angle)])
    normal = np.array([-direction[1], direction[0]])
    lines = []
    for lateral in (-5.0, 0.0, 5.0):
        start = 20.0 * direction + lateral * normal
        end = 80.0 * direction + lateral * normal
        lines.append([tuple(start), tuple(end)])
    points, diagnostics = derive_field_boundary(
        lines, main_angle=angle, mpp=0.1, buffer_m=2.0
    )
    assert points is not None
    axial = [float(np.asarray(p) @ direction) for p in points]
    lateral = [float(np.asarray(p) @ normal) for p in points]
    assert min(axial) == pytest.approx(0.0, abs=1e-6)
    assert max(axial) == pytest.approx(100.0, abs=1e-6)
    assert min(lateral) == pytest.approx(-25.0, abs=1e-6)
    assert max(lateral) == pytest.approx(25.0, abs=1e-6)


def test_default_buffer_is_zero_because_headland_is_crop():
    """默认缓冲为 0：边界基底已经是识别到的田面（作物 ∪ 田头），再加缓冲会把
    田埂和土路算进田块（实测整田 4.12 田4：+1.1 m 就压上田埂草带）。"""
    _, diagnostics = derive_field_boundary(_lines(), main_angle=0.0, mpp=0.1)
    assert DEFAULT_BUFFER_M == pytest.approx(0.0)
    assert diagnostics["buffer_m_requested"] == pytest.approx(0.0)


def test_field_mask_widens_basis_beyond_work_lines():
    """田头也是作物：给出识别田面掩膜时，边界必须包住掩膜而不是只包作业线。"""
    field_mask = np.zeros((200, 200), dtype=bool)
    field_mask[10:190, 10:190] = True
    points, diagnostics = derive_field_boundary(
        _lines(), main_angle=0.0, mpp=0.1, field_mask=field_mask
    )
    assert points is not None
    assert diagnostics["basis"] == "recognized_field_surface"
    assert diagnostics["field_mask_pixels"] == 180 * 180
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    assert min(xs) <= 10.0 + 1e-6
    assert max(xs) >= 189.0 - 1e-6
    assert min(ys) <= 10.0 + 1e-6
    assert max(ys) >= 189.0 - 1e-6


def test_field_mask_absent_keeps_work_line_basis():
    _, diagnostics = derive_field_boundary(_lines(), main_angle=0.0, mpp=0.1)
    assert diagnostics["basis"] == "work_line_envelope"
