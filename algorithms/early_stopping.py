"""HV-window Pareto early stopping for budgeted multiobjective runs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ParetoEarlyStopping:
    window: int = 8
    relative_threshold: float = 0.00005  # 0.005 percent as a fraction
    maturity_fraction: float = 0.60

    def should_stop(self, hv_history, has_feasible, generations, generation):
        if not has_feasible:
            return False
        maturity = max(1, int(generations * self.maturity_fraction + 0.999999))
        if generation < maturity or len(hv_history) < self.window + 1:
            return False
        old, new = hv_history[-self.window-1], hv_history[-1]
        relative_gain = (new - old) / max(abs(old), 1e-12)
        return relative_gain < self.relative_threshold
