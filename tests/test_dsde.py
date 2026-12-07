from pathlib import Path

import numpy as np

from algorithms.dsde import run_dsde
from problem import load_instance


import pytest


@pytest.mark.parametrize("filename,n_customers", [
    ("Ca1-2,3,15.csv", 15),
    ("Ca1-2,3,30.csv", 30),
])
def test_pure_dsde_run_returns_feasible_multi_stop_solutions_and_hv(filename, n_customers):
    path = Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance" / filename
    instance = load_instance(path)
    result = run_dsde(instance, population_size=8, generations=3, seed=7,
                      use_egecs=False, use_es=False)
    assert result["feasible"]
    assert all(p["CV"] == 0.0 for p in result["feasible"])
    assert np.isfinite(result["hv"]) and result["hv"] > 0
    assert len(result["hv_history"]) == 4  # initial archive plus three generations
    assert all(np.isfinite([p["f1"], p["f2"], p["CV"]]).all()
               for p in result["feasible"])
    assert any(any(len(route) > 2 for route in p["routes"]["drone_routes"])
               for p in result["feasible"])
    assert result["decision_dimension"] == 10
    assert all(solution["x"].shape == (10,) for solution in result["archive_solutions"])
