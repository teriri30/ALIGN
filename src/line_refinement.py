"""Single-image row alignment, in mask-local pixels. DECISION-091."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString


def _bend(s, t, neighbors):
    # Detect an isolated excursion relative to an eight-metre chord.
    q = np.arange(s[0], s[-1], 0.25)
    if len(q) < 49:
        return None
    z = np.interp(q, s, t)
    error = abs(z[16:-16] - (z[:-32] + z[32:]) / 2)
    mid = q[16 + error.argmax()]
    if error.max() < 0.5 or mid - 6 < s[0] or mid + 6 > s[-1]:
        return None
    left, right = mid - 4.5, mid + 4.5
    u = mid + np.arange(-24, 25) * 0.25
    outer = abs(u - mid) >= 4.5
    z = np.interp(u, s, t)
    ends = np.interp([left, right], s, t)
    if abs(ends[1] - ends[0]) > 0.2 or np.ptp(z[outer]) > 0.25:
        return None
    support = []
    for x, y in neighbors:
        if x[0] > u[0] or x[-1] < u[-1]:
            continue
        w = np.interp(u, x, y)
        gap = (w - z)[outer]
        distance = np.median(gap)
        if 1.6 < abs(distance) < 4.5 and np.ptp(w) < 0.25 and np.ptp(gap) < 0.2:
            support.append(distance)
    if len(support) < 2 or np.ptp(support) < 1.5:
        return None
    return (
        np.r_[s[s < left], left, right, s[s > right]],
        np.r_[t[s < left], ends, t[s > right]],
    ), mid


def _offset(raw, basis, scale, s, t, gain, limit):
    # Require both observed edges of a single four-row strip at each station.
    q = np.arange(s[0], s[-1], 0.5)
    if len(q) < 20:
        return None
    lateral = np.arange(-70, 71) * 0.015
    center = np.interp(q, s, t)
    xy = np.rint(
        (
            q[:, None, None] * basis[0]
            + (center[:, None] + lateral)[..., None] * basis[1]
        )
        / scale
    ).astype(int)
    inside = ((xy >= 0) & (xy < raw.shape[::-1])).all(axis=(1, 2))
    obs = np.zeros(len(q))
    ok = np.zeros(len(q), bool)
    for j in np.flatnonzero(inside):
        profile = raw[xy[j, :, 1], xy[j, :, 0]] > 0
        edges = np.flatnonzero(np.diff(np.r_[False, profile, False])).reshape(-1, 2)
        for lo, hi in edges:
            if 0 < lo <= 70 < hi < len(profile) and 0.82 <= (hi - lo) * 0.015 <= 1.32:
                obs[j] = (lateral[lo] + lateral[hi - 1]) / 2
                ok[j] = abs(obs[j]) <= 0.25
    if ok.mean() < 0.6:
        return None
    support = gaussian_filter1d(ok.astype(float), 3)
    shift = gaussian_filter1d(np.where(ok, obs, 0.0), 3) / np.maximum(support, 0.01)
    taper = np.clip(np.minimum(q - s[0], s[-1] - q) / 3, 0, 1)
    shift = (
        np.clip(gain * shift, -limit, limit)
        * np.clip((support - 0.5) * 4, 0, 1)
        * taper
    )
    if abs(shift).max() < 0.005:
        return None
    # Retain every source vertex. Simplify the metric correction to 3 mm.
    trace = LineString(np.column_stack([q, shift])).simplify(0.003)
    extra = np.asarray(trace.coords)[:, 0]
    knots = np.sort(np.r_[s, extra[np.min(abs(extra[:, None] - s), axis=1) > 0.15]])
    return knots, np.interp(knots, s, t) + np.interp(knots, q, shift, right=0.0)


def _heading(points):
    x, y = np.diff(np.asarray(points), axis=0).T
    return np.max(abs(np.diff(np.unwrap(np.arctan2(y, x)))), initial=0.0)


def refine_lines(
    lines, uniform, raw, scale, angle, valid, gain=0.5, limit=0.05, max_points=96
):
    """Leave lines untouched without a valid raster, scale or coherent support."""
    result = list(lines)
    report = dict(version="single-image-v1", repaired=[], adjusted=[], rejected=[])
    if (
        len(lines) < 3
        or valid is None
        or raw is None
        or raw.ndim != 2
        or not 0.001 <= scale <= 0.05
        or not np.isfinite(angle)
    ):
        return result, report
    basis = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    curves = {}
    for i, points in enumerate(lines):
        s, t = (np.asarray(points) * scale @ basis.T).T
        if s[0] > s[-1]:
            s, t = s[::-1], t[::-1]
        if np.all(np.diff(s) > 1e-6) and 10 <= s[-1] - s[0] <= 1000:
            curves[i] = s, t
    for i, (s, t) in curves.items():
        nearby = [p for j, p in curves.items() if i != j]
        change = _bend(s, t, nearby)
        action = "repaired"
        if change is not None:
            change, mid = change
            sample = mid + np.arange(-4, 4.01, 0.10)
            support = []
            for x, y in [(s, t), change]:
                pts = np.rint(
                    np.column_stack([sample, np.interp(sample, x, y)]) @ basis / scale
                ).astype(int)
                if (pts < 0).any() or (pts >= raw.shape[::-1]).any():
                    break
                support.append(np.mean(raw[pts[:, 1], pts[:, 0]] > 0))
            if len(support) != 2 or support[1] < 0.6 or support[1] < support[0] + 0.1:
                report["rejected"].append(i)
                continue
        else:
            if not any(
                1.75 <= abs(np.median(t) - np.median(w)) <= 2.25 for _, w in nearby
            ):
                continue
            change = _offset(raw, basis, scale, s, t, gain, limit)
            action = "adjusted"
        if change is None:
            continue
        points = np.column_stack(change) @ basis / scale
        if np.dot(np.subtract(lines[i][-1], lines[i][0]), basis[0]) < 0:
            points = points[::-1]
        points[[0, -1]] = np.asarray(lines[i])[[0, -1]]
        line = LineString(points)
        original = LineString(lines[i])
        others = [LineString(p) for j, p in enumerate(result) if i != j] + [
            LineString(p) for p in uniform
        ]
        if (
            len(points) > max_points
            or _heading(points) > max(np.deg2rad(5), _heading(lines[i])) + 1e-6
            or not line.is_simple
            or any(
                line.intersects(g)
                or line.distance(g) + 1e-5 < min(1 / scale, original.distance(g))
                for g in others
            )
            or not valid(points)
        ):
            report["rejected"].append(i)
            continue
        result[i] = list(map(tuple, points))
        report[action].append(i)
    return result, report


def refine_from_image(lines, uniform, raw, scale, angle, state, max_points):
    """DECISION-091: validate proposed geometry against the current raster only."""
    import rasterio
    from raster_preprocessing import read_raster_output_validity
    from rasterio.windows import Window
    from functools import lru_cache

    path = getattr(state, "tif_path", "")
    width = int(getattr(state, "display_w", 0) or 0)
    height = int(getattr(state, "display_h", 0) or 0)
    offset = np.array(
        [getattr(state, "mask_offset_x", 0), getattr(state, "mask_offset_y", 0)]
    )

    def skipped(reason):
        return lines, dict(
            version="single-image-v1", skipped=reason, adjusted=[], repaired=[]
        )

    if (
        not path
        or min(width, height) <= 0
        or (offset < 0).any()
        or (offset + raw.shape[::-1] > [width, height]).any()
    ):
        return skipped("missing_raster_geometry")
    try:
        with rasterio.open(path) as src:
            factors = np.array([src.width / width, src.height / height])

            @lru_cache(maxsize=32)
            def block(col, row):
                window = Window(
                    col, row, min(512, src.width - col), min(512, src.height - row)
                )
                return read_raster_output_validity(
                    src, window=window, out_shape=(window.height, window.width)
                )[0]

            def valid(points):
                if (points < 0).any() or (points > np.array(raw.shape[::-1]) - 1).any():
                    return False
                pixels = (points + offset + 0.5) * factors - 0.5
                if np.linalg.norm(np.diff(pixels, axis=0), axis=1).sum() > 2000000:
                    return False
                for a, b in zip(pixels, pixels[1:]):
                    xy = np.rint(
                        np.linspace(a, b, 2 + int(np.linalg.norm(a - b) * 2))
                    ).astype(int)
                    if (xy < 0).any() or (xy >= [src.width, src.height]).any():
                        return False
                    tiles = xy // 512
                    splits = np.flatnonzero(np.any(np.diff(tiles, axis=0), axis=1)) + 1
                    for part in np.split(xy, splits):
                        col, row = map(int, part[0] // 512 * 512)
                        if not block(col, row)[
                            part[:, 1] - row, part[:, 0] - col
                        ].all():
                            return False
                return True

            return refine_lines(
                lines, uniform, raw, scale, angle, valid, max_points=max_points
            )
    except (OSError, rasterio.errors.RasterioError):
        return skipped("raster_validity_unavailable")
