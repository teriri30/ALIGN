"""DECISION-092 independent evidence, never feed back into navigation."""
import numpy as np
from paper_experiments import _raw_mask_result, _intermediate_mask_result


def test_no_geometry_leak():
    raw = np.ones((4, 4), np.uint8)
    full = dict(wide_bands=[1], all_bands=[2], diagnostics={"area_ratio": 7, "bands": 18},
                regularized_body_mask=raw)
    a = _raw_mask_result(raw, full)
    b = _intermediate_mask_result("band_geometry_reconstruction", full, raw_mask=raw)
    for case in (a, b):
        assert "wide_bands" not in case and "all_bands" not in case
        assert case["diagnostics"]["area_ratio"] == 1
        assert "bands" not in case["diagnostics"]


def test_missing_short_and_empty():
    from row_review import traces, review
    mask = np.zeros((400, 1000), np.uint8)
    mask[50:150, 20:980] = mask[250:350, 20:980] = 255
    assert len(traces(mask, .01, 0)) == 2
    assert not traces(mask * 0, .01, 0)
    item = dict(kind="wide_narrow_rows", work_line=[[20, 100], [400, 100]])
    assert len(review(mask, .01, 0, [])["gaps"]) == 2
    assert len(review(mask, .01, 0, [item])["gaps"]) == 2
    item["work_line"][1][0] = 980
    assert len(review(mask, .01, 0, [item])["gaps"]) == 1
