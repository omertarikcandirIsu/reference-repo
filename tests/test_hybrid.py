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
    assert result["generations"] >= 12
    assert result["strict_phase_started"]
    assert result["strict_phase_fe"] > 0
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


def test_pareto_es_does_not_count_existing_elite_alternatives():
    es = ParetoEarlyStopping(min_alternatives=3)
    existing_elites = [
        {"f1": 1.0, "f2": 3.0, "CV": 0.0},
        {"f1": 2.0, "f2": 2.0, "CV": 0.0},
        {"f1": 3.0, "f2": 1.0, "CV": 0.0},
    ]
    new_candidates = [
        {"f1": 4.0, "f2": 2.0, "CV": 0.0},
        {"f1": 5.0, "f2": 1.0, "CV": 0.0},
    ]
    # EGECS passes generated candidates only, so the seed elites are excluded.
    assert len(feasible_nondominated_points(existing_elites)) == 3
    assert len(feasible_nondominated_points(new_candidates)) == 2
    assert not es.should_stop(new_candidates)


def test_egecs_uses_granular_ejection_chain_and_canonical_evaluations(monkeypatch):
    instance = load_instance(INSTANCE)
    routes = [[0, 1, 2], [3, 4, 5], [6, 7]]
    granular = _granular_neighbors(instance, list(range(8)), k=3)
    orders = list(_ejection_orders(routes, granular, max_depth=3))
    assert orders
    assert all(sorted(order) == list(range(8)) for order in orders)
    # The first ejection must also be granular: no neighborhood links means
    # no chain, even when three separate routes could physically exchange.
    assert list(_ejection_orders([[0], [1], [2]], {0: [], 1: [], 2: []})) == []
    assert _ejection_orders([[0], [1], [2]], {0: [1], 1: [2], 2: [0]})

    baseline = run_dsde(instance, population_size=8, generations=1, seed=29,
                        use_egecs=False, use_es=False)
    archive = baseline["archive_solutions"]
    generated = generate_neighbors(archive, instance, np.random.default_rng(41),
                                   max_evaluations=8, use_es=True)
    assert generated["evaluations"] == len(generated["candidates"]) <= 8
    assert all(candidate["x"].shape == (10,) for candidate in generated["candidates"])
    assert all(candidate["candidate_routes"] != candidate["parent_routes"]
               for candidate in generated["candidates"])
    chain_candidates = [c for c in generated["candidates"]
                        if c["kind"] == "ejection_chain"]
    assert chain_candidates
    assert all(c["candidate_routes"] != c["parent_routes"] for c in chain_candidates)
    for candidate in generated["candidates"]:
        assert candidate["result"]["CV"] >= 0.0
        assert np.allclose(candidate["obj"], [candidate["result"]["f1"], candidate["result"]["f2"]])
        assert "truck_tours" in candidate["result"]["routes"]
        assert "satellite_arrival" in candidate["result"]["routes"]
        parent_routes = tuple(tuple(r) for r in candidate["parent_routes"])
        assert tuple(tuple(r) for r in candidate["result"]["routes"]["drone_routes"]) != parent_routes

    # EGECS-local ES stops after three unique feasible nondominated points.
    fake_points = iter([(1., 3.), (2., 2.), (3., 1.)])
    def fake_evaluate(x, instance):
        f1, f2 = next(fake_points)
        return {"f1": f1, "f2": f2, "CV": 0.0}
    monkeypatch.setattr(egecs_module, "evaluate", fake_evaluate)
    seeded_elite = dict(archive[0], obj=np.array([0.5, 10.0]),
                        result={"f1": 0.5, "f2": 10.0, "CV": 0.0})
    stopped = generate_neighbors([seeded_elite], instance, np.random.default_rng(41),
                                max_evaluations=8, use_es=True)
    assert stopped["stopped_early"]
    # The elite plus the first two generated points already form a three
    # point front, but ES waits for the third newly evaluated point.
    assert stopped["evaluations"] == 3
    assert len(stopped["local_front"]) >= 3
