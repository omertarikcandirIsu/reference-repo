from pathlib import Path

import numpy as np

from problem import evaluate, load_instance


def test_fifteen_customer_benchmark_evaluates():
    path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
            / "Ca1-2,3,15.csv")
    instance = load_instance(path)
    assert instance.n_customers == 15
    result = evaluate(np.linspace(0.0, 1.0, 10), instance)
    assert result["decision_dimension"] == 10
    assert result["decoder"] == "aimFcn6"
    assert np.isfinite([result["f1"], result["f2"], result["CV"]]).all()
    assert len(result["routes"]["drone_routes"]) > 0
    served = [n-instance.n_satellites for r in result["routes"]["drone_routes"] for n in r[1:]]
    assert sorted(served) == list(range(15))
    assert any(len(r) > 2 for r in result["routes"]["drone_routes"])
    assert result["constraints"]["truck_capacity"] == 0.0
    assert result["constraints"]["drone_capacity"] == 0.0
    assert result["constraints"]["battery"] == 0.0
    assert result["constraints"]["time_window"] == 0.0
    assert result["f1"] > 0 and result["f2"] > 0


def test_thirty_customer_decoder_makes_synchronized_multi_stop_tours():
    path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
            / "Ca1-2,3,30.csv")
    instance = load_instance(path)
    result = evaluate(np.linspace(0.0, 1.0, 10), instance)
    assert result["decision_dimension"] == 10
    routes = result["routes"]
    served = [n-instance.n_satellites for r in routes["drone_routes"] for n in r[1:]]
    assert sorted(served) == list(range(30))
    assert any(len(r) > 2 for r in routes["drone_routes"])
    assert result["CV"] == 0.0
    assert np.isfinite([result["f1"], result["f2"], result["CV"]]).all()
    assert len(routes["satellite_ready"]) == instance.n_satellites
    assert all(t["max_load"] <= instance.truck_capacity for t in routes["truck_tours"])
