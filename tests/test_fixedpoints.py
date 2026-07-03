"""Fold detection against the analytic cusp discriminant; irreversibility."""

import numpy as np

from reploop.fixedpoints import (
    analytic_fold_a,
    discriminant,
    equilibria,
    find_folds,
    hollow_root,
    is_stable,
    living_root,
)


def test_three_real_roots_when_discriminant_negative():
    a, b = -2.0, 0.1
    assert discriminant(a, b) < 0
    assert equilibria(a, b).size == 3


def test_analytic_fold_zeroes_discriminant():
    b0 = 0.2
    a_c = analytic_fold_a(b0)
    assert np.isclose(discriminant(a_c, b0), 0.0, atol=1e-9)


def test_living_and_hollow_roots_are_stable_and_ordered():
    a, b = -2.0, 0.2
    yl, yh = living_root(a, b), hollow_root(a, b)
    assert yl > 0 > yh
    assert is_stable(yl, a) and is_stable(yh, a)


def test_find_folds_matches_analytic_R_minus_and_is_irreversible():
    params = {"alpha": 2.0, "R_c": 1.0, "b0": 0.2}
    R_grid = np.linspace(0.5, 3.0, 600)
    res = find_folds(params, R_grid)
    # numeric R_minus close to analytic R_c - a_c/alpha
    assert res["R_minus"] is not None
    assert np.isclose(res["R_minus"], res["R_minus_analytic"], atol=0.02)
    # hollow branch persists for all R => no restart fold => irreversible
    assert res["R_plus"] is None
    assert res["irreversible"] is True
    assert res["hysteresis_width"] is None


def test_living_branch_absent_below_fold():
    params = {"alpha": 2.0, "R_c": 1.0, "b0": 0.2}
    a_c = analytic_fold_a(params["b0"])
    R_minus = params["R_c"] - a_c / params["alpha"]
    a_below = -params["alpha"] * ((R_minus - 0.2) - params["R_c"])
    assert living_root(a_below, params["b0"]) is None
