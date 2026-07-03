"""Solver behaviour: deterministic relaxation and the OU stationary-variance gate (M4)."""

import numpy as np

from reploop.ensemble import ensemble, simulate
from reploop.fixedpoints import living_root


def _base_config(**over):
    cfg = {
        "model": {"n_loops": 1, "tau": 1.0, "eps": 0.02, "alpha": 2.0, "R_c": 1.0,
                  "b0": 0.2, "sigma_y": 0.03, "y_star": None},
        "coupling": {"topology": "single"},
        "substitution": {"enabled": True, "M_max": 1e6, "tau_M": 0.0},
        "solver": {"method": "euler_maruyama", "dt": 0.005, "imex": True},
        "control": {"schedule": "constant", "R": 2.0},
        "run": {"t_end": 40.0, "stochastic": False},
        "ensemble": {"n_seeds": 1},
    }
    for k, v in over.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg


def test_deterministic_relaxes_to_living_fixed_point():
    cfg = _base_config()
    res = simulate(cfg, seed=0)
    a = -cfg["model"]["alpha"] * (cfg["control"]["R"] - cfg["model"]["R_c"])
    y_fp = living_root(a, cfg["model"]["b0"])
    assert np.isclose(res.y[-1, 0], y_fp, atol=1e-3)
    # fast variable tracks the carrier
    assert np.isclose(res.x[-1, 0], res.y[-1, 0], atol=1e-3)


def test_stationary_variance_matches_ornstein_uhlenbeck():
    # Linearised about the living fixed point: dv = -k v dt + (sigma/tau) dW,
    # so Var = (sigma/tau)^2 / (2k) with k = V''(y*) = 3 y*^2 + a.
    cfg = _base_config(
        model={"n_loops": 1, "tau": 1.0, "eps": 0.02, "alpha": 2.0, "R_c": 1.0,
               "b0": 0.2, "sigma_y": 0.03, "y_star": None},
        run={"t_end": 200.0, "stochastic": True},
        ensemble={"n_seeds": 64},
    )
    ens = ensemble(cfg, seeds=range(64))
    a = -cfg["model"]["alpha"] * (cfg["control"]["R"] - cfg["model"]["R_c"])
    y_fp = living_root(a, cfg["model"]["b0"])
    k = 3 * y_fp**2 + a
    predicted = (cfg["model"]["sigma_y"] / cfg["model"]["tau"]) ** 2 / (2 * k)

    burn = ens.y.shape[1] // 2
    measured = np.var(ens.y[:, burn:, 0])  # pool ensemble + time on living branch
    assert 0.6 < measured / predicted < 1.6


def test_heun_and_em_agree_on_deterministic_fixed_point():
    r_em = simulate(_base_config(solver={"method": "euler_maruyama", "dt": 0.005, "imex": True}), 0)
    r_h = simulate(_base_config(solver={"method": "heun", "dt": 0.005, "imex": False}), 0)
    assert np.isclose(r_em.y[-1, 0], r_h.y[-1, 0], atol=1e-3)
