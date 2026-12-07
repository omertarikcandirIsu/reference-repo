from pathlib import Path

import numpy as np

from algorithms.dsde import run_dsde
from metrics.hv import normalized_hypervolume_2d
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
    assert len(result["hv_history"]) == result["generations"] + 1
    assert all(np.isfinite([p["f1"], p["f2"], p["CV"]]).all()
               for p in result["feasible"])
    assert any(any(len(route) > 2 for route in p["routes"]["drone_routes"])
               for p in result["feasible"])
    assert result["decision_dimension"] == 10
    assert all(solution["x"].shape == (10,) for solution in result["archive_solutions"])
    assert result["strict_phase_started"]
    assert result["strict_phase_fe"] > 0
    assert all(solution["CV"] == 0.0 for solution in result["strict_archive"])


def test_strict_archive_uses_original_windows_and_strict_stage_evaluates_new_candidates():
    path = Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance" / "Ca1-2,3,15.csv"
    instance = load_instance(path)
    events = []
    result = run_dsde(instance, population_size=4, generations=1, max_fe=8,
                      seed=6, on_event=events.append)

    assert result["strict_phase_start_fe"] == 7
    assert result["strict_phase_started"]
    assert result["strict_phase_fe"] == result["FE"]-7 == 1
    assert result["FE"] == result["max_FE"] == 8
    assert result["archive"] is result["strict_archive"]
    assert result["strict_archive"]
    assert all(solution["CV"] == 0.0
               and solution["constraints"]["time_window"] == 0.0
               and solution["constraints"]["battery"] == 0.0
               and solution["constraints"]["truck_capacity"] == 0.0
               and solution["constraints"]["drone_capacity"] == 0.0
               for solution in result["strict_archive"])
    strict_points = [[r["f1"], r["f2"]] for r in result["strict_archive"]]
    assert np.isclose(result["hv"], normalized_hypervolume_2d(
        strict_points, result["objective_normalization_upper"]))
    final_event = events[-1]
    assert final_event["strict_phase_started"]
    assert final_event["strict_phase_fe"] == 1
    assert final_event["cv_zero_count"] == len(result["strict_archive"])
