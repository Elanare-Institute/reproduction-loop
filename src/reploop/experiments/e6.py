"""E6 — reseeding & restart (-> paper §5/§8).

Validates the irreversibility decision by contrasting two interventions on a
hollow loop, and quantifies the restart cost:

- A (R-restoration): raise R above R_c and hold -> stays hollow (no recovery).
- B (reseeding): inject carriers y0 across the barrier with R>R_c -> recovers.
- Restart cost: the seed-recursion map y_{n+1}=R y_n (and its continuous analogue)
  gives transit time t* proportional to ln(y*/y0) — gain R and seed y0 are
  independent axes, so a tiny seed makes restart long even at high gain.
"""

from __future__ import annotations

import logging

import numpy as np

from ..ensemble import simulate
from ..fixedpoints import barrier_root, hollow_root, living_root
from ..io import results_dir, save_arrays, save_meta, save_stats
from ..model import build_params
from ..plotting import plot_reseeding, plot_restart_cost
from ..reseed import discrete_restart, fit_restart_cost

log = logging.getLogger("reploop.e6")


def _run_const(config, y0, R_op):
    cfg = dict(config)
    cfg["control"] = {"schedule": "constant", "R": R_op}
    cfg["init"] = {"y0": float(y0)}
    cfg["run"] = dict(config["run"], stochastic=False)
    return simulate(cfg, seed=0)


def run(config: dict) -> dict:
    exp = config["experiment"]
    m = config["model"]
    R_op = float(exp.get("R_op", 2.0))  # restoration level, > R_c
    a = -m["alpha"] * (R_op - m["R_c"])
    y_living = living_root(a, m["b0"])
    y_hollow = hollow_root(a, m["b0"])
    y_barrier = barrier_root(a, m["b0"])
    if y_living is None or y_barrier is None:
        raise ValueError(f"R_op={R_op} is not in the bistable regime")

    # --- A vs B ---
    res_A = _run_const(config, y_hollow, R_op)  # start hollow, restore R
    margin = float(exp.get("seed_margin", 0.3))
    y_seed = y_barrier + margin * (y_living - y_barrier)  # push across the barrier
    res_B = _run_const(config, y_seed, R_op)

    yA_final = float(res_A.y[-1, 0])
    yB_final = float(res_B.y[-1, 0])
    A_stays_hollow = yA_final < 0.0
    B_recovers = yB_final > 0.5 * y_living

    # --- restart-cost scaling from the seed-recursion map ---
    y0s = np.geomspace(float(exp.get("y0_min", 1e-4)), 0.5 * y_living,
                       int(exp.get("n_seed_points", 15)))
    tstars = np.array([discrete_restart(R_op, y0, y_living) for y0 in y0s])
    fit = fit_restart_cost(y0s, tstars, y_living)
    slope_theory = 1.0 / np.log(R_op)  # discrete map: n* = ln(y*/y0)/ln R

    out_dir = results_dir(exp["name"], config)
    fig1 = plot_reseeding(res_A.t, res_A.y[:, 0], res_B.y[:, 0],
                          y_living, y_hollow, y_barrier,
                          out_path=out_dir / "e6_reseeding.png")
    fig2 = plot_restart_cost(fit, R_op, out_path=out_dir / "e6_restart_cost.png")

    stats = {
        "R_op": R_op,
        "y_living": y_living, "y_hollow": y_hollow, "y_barrier": y_barrier,
        "intervention_A_final_y": yA_final,
        "intervention_B_final_y": yB_final,
        "A_stays_hollow": bool(A_stays_hollow),
        "B_recovers": bool(B_recovers),
        "restart_cost_fit": {k: fit[k] for k in ("slope", "intercept", "r2")},
        "restart_slope_theory_1_over_lnR": float(slope_theory),
        "accept_R5": bool(A_stays_hollow and B_recovers and fit["r2"] > 0.99),
    }
    save_stats(out_dir, stats)
    save_arrays(out_dir, t=res_A.t, y_A=res_A.y[:, 0], y_B=res_B.y[:, 0],
                y0s=y0s, tstars=tstars)
    save_meta(out_dir, config, seed=0)
    log.info("E6 A_hollow=%s B_recovers=%s slope=%.3f (theory %.3f) r2=%.4f; wrote %s",
             A_stays_hollow, B_recovers, fit["slope"], slope_theory, fit["r2"], out_dir)
    return {"out_dir": str(out_dir), "figures": [str(fig1), str(fig2)], **stats}
