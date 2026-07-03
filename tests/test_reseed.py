"""Reseeding, barrier crossing, and the restart-cost log scaling."""

import numpy as np

from reploop.ensemble import simulate
from reploop.fixedpoints import barrier_root, hollow_root, living_root
from reploop.reseed import discrete_restart, fit_restart_cost


def _single(y0, R=2.0):
    a = -2.0 * (R - 1.0)
    cfg = {
        "model": {"n_loops": 1, "tau": 1.0, "eps": 0.02, "alpha": 2.0, "R_c": 1.0,
                  "b0": 0.2, "sigma_y": 0.03, "y_star": None},
        "coupling": {"topology": "single"},
        "substitution": {"enabled": True, "M_max": 1e6, "tau_M": 0.0},
        "solver": {"method": "euler_maruyama", "dt": 0.005, "imex": True},
        "control": {"schedule": "constant", "R": R},
        "run": {"t_end": 60.0, "stochastic": False},
        "ensemble": {"n_seeds": 1},
        "init": {"y0": float(y0)},
    }
    return simulate(cfg, seed=0)


def test_barrier_between_wells():
    a, b = -2.0, 0.2
    yl, yh, yb = living_root(a, b), hollow_root(a, b), barrier_root(a, b)
    assert yh < yb < yl


def test_R_restoration_fails_reseeding_succeeds():
    a = -2.0
    living, barrier = living_root(a, 0.2), barrier_root(a, 0.2)
    # A: below the barrier (started hollow) -> stays hollow
    res_A = _single(hollow_root(a, 0.2))
    assert res_A.y[-1, 0] < 0.0
    # B: seeded across the barrier -> recovers to the living branch
    res_B = _single(barrier + 0.3 * (living - barrier))
    assert res_B.y[-1, 0] > 0.5 * living


def test_discrete_restart_matches_log_formula():
    R, y0, yt = 2.0, 1e-3, 1.0
    assert discrete_restart(R, y0, yt) == np.ceil(np.log(yt / y0) / np.log(R))
    assert np.isinf(discrete_restart(1.0, y0, yt))  # no gain => never restarts


def test_restart_cost_slope_is_one_over_lnR():
    R, yt = 2.0, 1.0
    y0s = np.geomspace(1e-4, 0.5, 25)
    tstars = np.array([discrete_restart(R, y0, yt) for y0 in y0s])
    fit = fit_restart_cost(y0s, tstars, yt)
    assert abs(fit["slope"] - 1.0 / np.log(R)) < 0.15
    assert fit["r2"] > 0.98
