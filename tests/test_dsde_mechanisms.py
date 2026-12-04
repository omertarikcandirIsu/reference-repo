import numpy as np

from algorithms.dsde import _dcr, _dominates, _fronts, _niche_radius
from metrics.hv import normalized_hypervolume_2d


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
