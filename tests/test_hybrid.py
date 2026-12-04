from pathlib import Path

import numpy as np
import pytest

from algorithms.dsde import run_dsde
from algorithms.early_stopping import ParetoEarlyStopping, feasible_nondominated_points
from algorithms.egecs import _ejection_orders, _granular_neighbors, generate_neighbors
import algorithms.egecs as egecs_module
from problem import load_instance


INSTANCE = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
            / "Ca1-2,3,15.csv")


@pytest.mark.parametrize("use_egecs,use_es", [(False, False), (True, False), (True, True)])
def test_dsde_hybrid_modes_report_feasibility_and_run_metrics(use_egecs, use_es):
    instance = load_instance(INSTANCE)
    result = run_dsde(instance, population_size=8, generations=12, seed=19,
                      use_egecs=use_egecs, use_es=use_es)

    assert result["feasible"]
    assert all(solution["CV"] == 0.0 for solution in result["feasible"])
    assert np.isfinite(result["hv"]) and result["hv"] >= 0.0
    assert result["FE"] <= result["max_FE"]
    assert result["FE"] >= 8
    assert result["runtime_seconds"] > 0.0
    assert result["generations"] >= 1
    # Pareto ES ends a neighborhood pass only; it never stops the DSDE loop.
    assert not result["stopped_early"]
    assert result["generations"] == 12
    if use_egecs:
        assert result["egecs_evaluations"] > 0
        assert result["FE"] == 8 + 12*8


def test_pareto_es_counts_three_unique_feasible_nondominated_objectives():
    es = ParetoEarlyStopping(min_alternatives=3)
    alternatives = [
        {"f1": 1.0, "f2": 3.0, "CV": 0.0},
        {"f1": 2.0, "f2": 2.0, "CV": 0.0},
        {"f1": 3.0, "f2": 1.0, "CV": 0.0},
        {"f1": 2.0, "f2": 2.0, "CV": 0.0},  # same objective is one point
        {"f1": 0.1, "f2": 0.1, "CV": 1.0},  # infeasible is excluded
        {"f1": 4.0, "f2": 4.0, "CV": 0.0},  # dominated is excluded
    ]
    assert len(feasible_nondominated_points(alternatives)) == 3
    assert es.should_stop(alternatives)
    assert not es.should_stop(alternatives[:2])


def test_egecs_uses_granular_ejection_chain_and_canonical_evaluations(monkeypatch):
    instance = load_instance(INSTANCE)
    routes = [[0, 1, 2], [3, 4, 5], [6, 7]]
    granular = _granular_neighbors(instance, list(range(8)), k=3)
    orders = list(_ejection_orders(routes, granular, max_depth=3))
    assert orders
    assert all(sorted(order) == list(range(8)) for order in orders)

    baseline = run_dsde(instance, population_size=8, generations=1, seed=29,
                        use_egecs=False, use_es=False)
    archive = baseline["archive_solutions"]
    generated = generate_neighbors(archive, instance, np.random.default_rng(41),
                                   max_evaluations=8, use_es=True)
    assert generated["evaluations"] == len(generated["candidates"]) <= 8
    base_routes = tuple(tuple(r) for r in archive[0]["result"]["routes"]["drone_routes"])
    for candidate in generated["candidates"]:
        assert candidate["result"]["CV"] >= 0.0
        assert np.allclose(candidate["obj"], [candidate["result"]["f1"], candidate["result"]["f2"]])
        assert "truck_tours" in candidate["result"]["routes"]
        assert "satellite_arrival" in candidate["result"]["routes"]
    assert any(tuple(tuple(r) for r in c["result"]["routes"]["drone_routes"]) != base_routes
               for c in generated["candidates"])

    # EGECS-local ES stops after three unique feasible nondominated points.
    fake_points = iter([(1., 3.), (2., 2.), (3., 1.)])
    def fake_evaluate(x, instance):
        f1, f2 = next(fake_points)
        return {"f1": f1, "f2": f2, "CV": 0.0}
    monkeypatch.setattr(egecs_module, "evaluate", fake_evaluate)
    stopped = generate_neighbors(archive, instance, np.random.default_rng(41),
                                max_evaluations=8, use_es=True)
    assert stopped["stopped_early"]
    assert stopped["evaluations"] <= 3
    assert len(stopped["local_front"]) >= 3
