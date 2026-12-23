import numpy as np
from line_refinement import refine_lines


def scene():
    x = np.arange(10, 1211, 20)
    y = np.full(x.shape, 100.0)
    lines = [list(zip(x, y + 80 * i)) for i in range(3)]
    mask = np.zeros((370, 1250), np.uint8)
    for h in [100, 180, 260]:
        mask[h - 18 : h + 23, :] = 255
    return lines, mask


def test_independent_repair():
    """DECISION-091: isolated false bends require independent nearby rows."""
    lines, mask = scene()
    x, y = np.array(lines[-1]).T
    lines[-1] = list(zip(x, y + 55 * np.exp(-(((x - 610) / 80) ** 2))))
    fixed, report = refine_lines(lines, [], mask, 0.025, 0.0, lambda points: True)
    assert report["repaired"] == [2] and max(np.array(fixed[2])[:, 1]) < 265
    assert fixed[2][0] == lines[2][0] and fixed[2][-1] == lines[2][-1]
    for valid in [None, lambda points: False]:
        assert refine_lines(lines, [], mask, 0.025, 0.0, valid)[0] == lines
    assert not refine_lines(lines[1:], [], mask, 0.025, 0.0, lambda p: True)[1][
        "repaired"
    ]


def test_shared_curve_and_uniform():
    lines, mask = scene()
    x, y = np.array(lines[0]).T
    bent = [
        list(zip(x, y + 80 * i + 55 * np.exp(-(((x - 610) / 80) ** 2))))
        for i in range(3)
    ]
    assert not refine_lines(bent, [], mask, 0.025, 0.0, lambda p: True)[1]["repaired"]
    uniform = [[(0, 340), (1200, 340)]]
    result, report = refine_lines(lines, uniform, mask, 0.025, 0.0, lambda p: True)
    assert (
        report["adjusted"] and len(result) == 3 and uniform == [[(0, 340), (1200, 340)]]
    )
    for a, b in zip(lines, result):
        assert a[0] == b[0] and a[-1] == b[-1]
        assert 0 < max(np.array(b)[:, 1] - a[0][1]) <= 2.001
    assert refine_lines(lines, [], mask * 0, 0.025, 0.0, lambda p: True)[0] == lines


def test_current_raster_and_offsets(tmp_path):
    import rasterio
    from types import SimpleNamespace
    from line_refinement import refine_from_image

    lines, mask = scene()
    state = SimpleNamespace(
        tif_path=str(tmp_path / "scene.tif"),
        display_w=1300,
        display_h=500,
        mask_offset_x=25,
        mask_offset_y=100,
    )
    a = np.ones((500, 1300), np.uint8)
    a[195:210, 600:640] = 0
    with rasterio.open(
        state.tif_path,
        "w",
        driver="GTiff",
        width=1300,
        height=500,
        count=1,
        dtype="uint8",
        nodata=0,
        transform=rasterio.Affine(0.025, 0, 10, 0, -0.025, 20),
    ) as ds:
        ds.write(a, 1)
    result, r = refine_from_image(lines, [], mask, 0.025, 0.0, state, 96)
    assert result[0] == lines[0] and r["adjusted"] == [1, 2] and r["rejected"] == [0]
    state.tif_path = ""
    assert refine_from_image(lines, [], mask, 0.025, 0.0, state, 96)[0] == lines


def test_transparent_gap_with_nonzero_rgb(tmp_path):
    import rasterio
    from types import SimpleNamespace
    from line_refinement import refine_from_image

    lines, mask = scene()
    state = SimpleNamespace(
        tif_path=str(tmp_path / "rgba.tif"), display_w=1250, display_h=370
    )
    a = np.full((4, 370, 1250), 255, np.uint8)
    a[3, 95:108, 600:640] = 0
    with rasterio.open(
        state.tif_path,
        "w",
        driver="GTiff",
        width=1250,
        height=370,
        count=4,
        dtype="uint8",
        nodata=0,
        transform=rasterio.Affine(0.025, 0, 10, 0, -0.025, 20),
    ) as ds:
        ds.write(a)
    _, r = refine_from_image(lines, [], mask, 0.025, 0.0, state, 96)
    assert r["rejected"] == [0] and r["adjusted"] == [1, 2]
