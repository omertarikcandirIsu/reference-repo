import numpy as np

from algorithms.dsde import (_dcr, _dominates, _fronts, _niche_radius,
                             _sigmoid_hde_parameters, _update_archive, run_dsde)
from metrics.hv import normalized_hypervolume_2d
from problem import (dynamic_window_relaxation, instance_at_fe, load_instance,
                     objective_normalization_upper)


def test_dcr_relaxes_only_flexible_constraint_and_zeroes_after_80_percent():
    epsilon0 = 12.0  # initialized from time-window violations only
    assert _dcr([], 0, 100, epsilon0) == 12.0
    assert np.isclose(_dcr([], 40, 100, epsilon0), 4.32)
    assert _dcr([], 80, 100, epsilon0) == 0.0
    # Hard-constraint CV is a separate dominance dimension, never epsilon-feasible.
    obj = np.array([[0.0, 0.0], [1.0, 1.0]])
    mandatory = np.array([0.1, 0.0])
    flexible = np.array([0.0, 8.0])
    assert _dominates(1, 0, obj, mandatory, flexible, 100.0)
    assert not _dominates(0, 1, obj, mandatory, flexible, 100.0)


def test_dsdn_cdP_only_applies_pareto_dominance_inside_niche_radius():
    obj = np.array([[1.0, 1.0], [2.0, 2.0]])
    mandatory = np.zeros(2)
    flexible = np.zeros(2)
    X = np.array([[0.0], [0.1]])
    assert _fronts(obj, mandatory, flexible, 0.0, X, 0.2) == [[0], [1]]
    assert _fronts(obj, mandatory, flexible, 0.0, X, 0.05) == [[0, 1]]


def test_dynamic_niche_radius_is_u_shaped_and_normalized_hv_uses_one_one():
    early = _niche_radius(0.0, 15, 0.2)
    middle = _niche_radius(0.5, 15, 0.2)
    late = _niche_radius(1.0, 15, 0.2)
    assert np.isclose(early, late)
    assert middle < early
    assert np.isclose(normalized_hypervolume_2d([[5.0, 5.0]], upper=[10.0, 10.0]), 0.25)


def test_aimfcn6_dynamic_windows_expand_then_restore_at_final_twenty_percent():
    from pathlib import Path

    instance = load_instance(Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW"
                             / "Instance" / "Ca1-2,3,15.csv")
    original = instance.windows.copy()
    assert dynamic_window_relaxation(0, 100) > 0.49
    assert dynamic_window_relaxation(79, 100) > 0.0
    assert dynamic_window_relaxation(80, 100) == 0.0
    assert dynamic_window_relaxation(81, 100) == 0.0
    expanded = instance_at_fe(instance, 0, 100)
    assert np.all(expanded.windows[:, 0] <= original[:, 0])
    assert np.all(expanded.windows[:, 1] >= original[:, 1])
    assert np.array_equal(instance_at_fe(instance, 80, 100).windows, original)
    eta, beta, _ = _sigmoid_hde_parameters(0, 100)
    late_eta, late_beta, _ = _sigmoid_hde_parameters(81, 100)
    assert eta > late_eta
    assert beta < late_beta


def test_archive_is_nondominated_and_limited_to_population_capacity():
    entries = [
        {"x": np.array([i]), "obj": np.array([i, 10-i]), "result": {}}
        for i in range(8)
    ]
    entries.append({"x": np.array([8]), "obj": np.array([9, 12]), "result": {}})
    archive = _update_archive(entries, capacity=4)
    assert len(archive) == 4
    points = np.asarray([e["obj"] for e in archive])
    for i, point in enumerate(points):
        assert not np.any(np.all(points <= point, axis=1)
                          & np.any(points < point, axis=1))


def test_fixed_instance_hv_bounds_match_across_seeds_and_variants():
    from pathlib import Path

    path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
            / "Ca1-2,3,15.csv")
    instance = load_instance(path)
    bound = objective_normalization_upper(instance)
    results = [
        run_dsde(instance, population_size=4, generations=1, seed=seed, max_fe=8,
                 use_egecs=egecs, use_es=es)
        for seed, egecs, es in [(1, False, False), (2, True, False), (3, True, True)]
    ]
    for result in results:
        assert np.array_equal(result["objective_normalization_upper"], bound)
        assert np.array_equal(result["reference"], [1.0, 1.0])
        assert result["decision_dimension"] == 10
        assert len(result["archive_solutions"]) <= 4
