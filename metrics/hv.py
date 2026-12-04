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
