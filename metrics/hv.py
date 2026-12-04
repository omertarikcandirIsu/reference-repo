"""Exact hypervolume for a two-objective minimization front."""

from __future__ import annotations

import numpy as np


def hypervolume_2d(points, reference):
    """Area dominated by non-dominated ``points`` and bounded by reference."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    ref = np.asarray(reference, dtype=float).reshape(2)
    points = points[np.all(np.isfinite(points), axis=1)]
    points = points[np.all(points < ref, axis=1)]
    if not len(points): return 0.0
    # Remove dominated points (minimization).
    keep = np.ones(len(points), dtype=bool)
    for i, p in enumerate(points):
        if np.any(np.all(points <= p, axis=1) & np.any(points < p, axis=1)):
            keep[i] = False
    points = points[keep]
    points = points[np.argsort(points[:, 0])]
    area, best_y = 0.0, ref[1]
    for x, y in points:
        if y < best_y:
            area += max(0.0, ref[0] - x) * (best_y - y)
            best_y = y
    return float(area)


def normalized_hypervolume_2d(points, upper=None):
    """Article metric: normalize objectives to [0, 1] and use ref=(1, 1).

    ``upper`` is the observed objective-wise upper bound. If omitted, it is
    estimated from the supplied nondominated set. Lower bounds are zero, as
    specified in Article 2 Section 5.2.1.
    """
    values = np.asarray(points, dtype=float).reshape(-1, 2)
    values = values[np.all(np.isfinite(values), axis=1)]
    if not len(values):
        return 0.0
    scale = np.asarray(upper if upper is not None else np.max(values, axis=0), dtype=float).reshape(2)
    scale = np.where(scale > 0.0, scale, 1.0)
    normalized = np.maximum(values, 0.0) / scale
    return hypervolume_2d(normalized, (1.0, 1.0))
