"""DECISION-092. Independent wide-strip evidence in mask-local coordinates.

Never creates navigation geometry. Fixed physical windows apply only to
roughly one metre strips. Uniform blocks require separate evaluation.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def traces(mask, mpp, angle):
    """Extract contiguous observed midpoints from this mask alone."""
    if mask.ndim != 2 or not .001 <= mpp <= .05 or not np.isfinite(angle):
        raise ValueError("无有效影像比例或方向")
    center = np.array(mask.shape[::-1]) / 2
    axis = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-axis[1], axis[0]])
    radius = np.linalg.norm(center) * mpp
    if radius > 300 or max(mask.shape) >= 32767:
        raise ValueError("检查范围过大，请分区复核")
    x = np.arange(-radius, radius, .02)
    across = x[:, None] * normal / mpp
    tracks, active = [], []
    for s in np.arange(-radius, radius, .5):
        xy = center + axis * s / mpp + across
        row = cv2.remap(mask, xy.astype(np.float32)[None], None, cv2.INTER_NEAREST)[0]
        edges = np.flatnonzero(np.diff(np.r_[False, row > 0, False])).reshape(-1, 2)
        mids = [float((x[l] + x[r-1]) / 2) for l, r in edges
                if 0 < l and r < len(x) and .82 <= (r-l)*.02 <= 1.32]
        current = []
        for mid in mids:
            # Distinct runs have centres at least .82 m apart.
            match = next((track for track in active if abs(track[-1][1]-mid) <= .18), None)
            if match is None:
                match = []
                tracks.append(match)
            match.append((s, mid))
            current.append(match)
        active = current
    return [center + np.asarray(t) @ np.stack([axis, normal]) / mpp
            for t in tracks if len(t) >= 9]


def review(mask, mpp, angle, items):
    """Flag at least four continuous metres without a nearby work line."""
    samples = []
    for item in items:
        xy = np.asarray(item["work_line"], dtype=float)
        for a, b in zip(xy, xy[1:]):
            samples.append(np.linspace(a, b, 2 + int(np.linalg.norm(b-a)*mpp/.1)))
    tree = cKDTree(np.vstack(samples)) if samples else None
    count = hits = 0
    gaps = []
    for track in traces(mask, mpp, angle):
        missing = (tree.query(track)[0]*mpp > .4 if tree is not None
                   else np.ones(len(track), dtype=bool))
        count += len(track)
        hits += int((~missing).sum())
        for start, stop in np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(-1, 2):
            if stop-start >= 9:
                gaps.append(dict(length_m=(stop-start-1)*.5,
                                 xy=track[(start+stop-1)//2].tolist()))
    return dict(observed=count, matched=hits, gaps=sorted(gaps, key=lambda g: -g["length_m"]))
