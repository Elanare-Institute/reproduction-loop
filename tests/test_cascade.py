"""Cascade utilities + the one-way ratchet invariant."""

import numpy as np

from reploop.cascade import aggregate_threshold, cascade_size, detect_tips, final_hollow
from reploop.ensemble import simulate
from reploop.fixedpoints import find_folds, hollow_root


def _cfg(**over):
    cfg = {
        "model": {"n_loops": 4, "tau": 1.0, "eps": 0.02, "alpha": 2.0, "R_c": 1.0,
                  "b0": 0.2, "sigma_y": 0.03, "y_star": None},
        "coupling": {"topology": "default4", "c_seed": 0.30, "c_peer": 0.10},
        "substitution": {"enabled": True, "M_max": 1e6, "tau_M": 0.0},
        "solver": {"method": "euler_maruyama", "dt": 0.01, "imex": True},
        "control": {"schedule": "constant", "R": 1.8},
        "run": {"t_end": 60.0, "stochastic": False},
        "ensemble": {"n_seeds": 1},
    }
    for k, v in over.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg


def test_detect_tips_finds_first_crossing():
    t = np.linspace(0, 10, 11)
    y = np.zeros((11, 2))
    y[:, 0] = np.linspace(1.0, -1.0, 11)  # 0.0 at index 5, first strictly <0 at index 6
    y[:, 1] = 1.0  # never tips
    tips = detect_tips(y, t)
    assert np.isclose(tips[0], 6.0)
    assert np.isnan(tips[1])


def test_final_hollow_and_size():
    y = np.zeros((5, 3))
    y[-1] = [-1.0, 0.5, -0.2]
    fh = final_hollow(y, tail=1)
    assert list(fh) == [True, False, True]
    assert cascade_size(y) == 2


def test_ratchet_hollow_stays_hollow_under_R_restoration():
    # A single loop started on the hollow branch must NOT recover at R>R_c.
    cfg = _cfg(model={"n_loops": 1, "tau": 1.0, "eps": 0.02, "alpha": 2.0, "R_c": 1.0,
                      "b0": 0.2, "sigma_y": 0.03, "y_star": None},
              coupling={"topology": "single"},
              control={"schedule": "constant", "R": 2.0})
    a = -2.0 * (2.0 - 1.0)
    cfg["init"] = {"y0": hollow_root(a, 0.2)}
    res = simulate(cfg, seed=0)
    assert res.y[-1, 0] < 0.0  # stayed hollow


def test_aggregate_threshold_milder_than_single_loop():
    # Coupled network under a common R-ramp collapses at a higher R (milder) than
    # the isolated single-loop fold.
    cfg = _cfg(control={"schedule": "ramp", "R_start": 1.8, "rate": 0.02, "R_min": 0.5},
               run={"t_end": 80.0, "stochastic": True}, ensemble={"n_seeds": 12})
    from reploop.ensemble import ensemble

    ens = ensemble(cfg, range(12))
    agg = aggregate_threshold(ens.y, ens.t, ens.R_t[:, 0], frac=0.75)
    r_minus = find_folds({"alpha": 2.0, "R_c": 1.0, "b0": 0.2},
                         np.linspace(0.5, 3.0, 300))["R_minus"]
    assert agg["median"] is not None
    assert agg["median"] > r_minus  # milder driver collapses the coupled system
