from pathlib import Path

import numpy as np
import pytest

from algorithms.dsde import run_dsde
from algorithms.early_stopping import ParetoEarlyStopping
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


def test_early_stopping_requires_feasibility_maturity_and_hv_window():
    stop = ParetoEarlyStopping(window=8, relative_threshold=0.00005,
                               maturity_fraction=0.60)
    flat_hv = [1.0] * 9
    assert not stop.should_stop(flat_hv, has_feasible=False,
                                generations=12, generation=12)
    assert not stop.should_stop(flat_hv, has_feasible=True,
                                generations=12, generation=7)
    assert stop.should_stop(flat_hv, has_feasible=True,
                            generations=12, generation=8)
