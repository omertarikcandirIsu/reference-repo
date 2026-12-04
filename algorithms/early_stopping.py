"""Pareto-based stopping rule for the EGECS local neighborhood search."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def feasible_nondominated_points(alternatives, decimals=8):
    """Return unique objective coordinates of feasible local alternatives.

    Values may be full evaluation dictionaries or ``(f1, f2, CV)`` tuples.
    Rounded objective tuples define uniqueness, so distinct genotypes with the
    same objective point count once.
    """
    points = []
    for item in alternatives:
        if isinstance(item, dict):
            result = item.get("result", item)
            cv = float(result.get("CV", item.get("CV", np.inf)))
            objective = (float(result.get("f1", item.get("f1", np.inf))),
                         float(result.get("f2", item.get("f2", np.inf))))
        else:
            objective = (float(item[0]), float(item[1]))
            cv = float(item[2])
        if cv == 0.0 and np.all(np.isfinite(objective)):
            points.append(objective)
    if not points:
        return np.empty((0, 2), dtype=float)
    points = np.unique(np.round(np.asarray(points, dtype=float), decimals=decimals), axis=0)
    keep = np.ones(len(points), dtype=bool)
    for i, point in enumerate(points):
        if np.any(np.all(points <= point, axis=1) & np.any(points < point, axis=1)):
            keep[i] = False
    return points[keep]


@dataclass
class ParetoEarlyStopping:
    """Stop one EGECS local search after enough distinct feasible tradeoffs."""

    min_alternatives: int = 3
    objective_decimals: int = 8

    def nondominated_points(self, alternatives):
        return feasible_nondominated_points(alternatives, self.objective_decimals)

    def should_stop(self, alternatives):
        return len(self.nondominated_points(alternatives)) >= self.min_alternatives
