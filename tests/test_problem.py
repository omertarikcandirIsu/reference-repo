from pathlib import Path

import numpy as np

from problem import evaluate, load_instance


def test_fifteen_customer_benchmark_evaluates():
    path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
            / "Ca1-2,3,15.csv")
    instance = load_instance(path)
    assert instance.n_customers == 15
    result = evaluate(np.linspace(0.0, 1.0, 15), instance)
    assert np.isfinite([result["f1"], result["f2"], result["CV"]]).all()
    assert len(result["routes"]["drone_routes"]) > 0
    served = [n-instance.n_satellites for r in result["routes"]["drone_routes"] for n in r[1:]]
    assert sorted(served) == list(range(15))
