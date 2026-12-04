from pathlib import Path

import numpy as np

from algorithms.dsde import run_dsde
from problem import load_instance


def test_small_dsde_run_returns_feasible_solutions_and_hv():
    path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
            / "Ca1-2,3,15.csv")
    instance = load_instance(path)
    result = run_dsde(instance, population_size=8, generations=3, seed=7)
    assert result["feasible"]
    assert all(p["CV"] == 0.0 for p in result["feasible"])
    assert np.isfinite(result["hv"]) and result["hv"] > 0
    assert len(result["hv_history"]) == 4  # initial archive plus three generations
