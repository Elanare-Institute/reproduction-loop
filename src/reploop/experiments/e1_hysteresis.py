"""E1 — single-loop calibration & the collapse fold (-> R1).

Deterministic branch tracing over an R-sweep to locate the maintain fold R_minus
(living branch annihilation). Per the project's R1 decision the model is literal
(R sets the splitting a, bias b=b0), so the hollow branch persists for all R:
R_plus is absent and the collapse is irreversible. A dynamic down-then-up ramp is
integrated to overlay the open (non-closing) sweep. Publishes the calibrated
fold to the stats file for later experiments.
"""

from __future__ import annotations

import logging

import numpy as np

from ..ensemble import simulate
from ..fixedpoints import find_folds
from ..io import results_dir, save_arrays, save_meta, save_stats
from ..model import make_R_schedule
from ..plotting import plot_hysteresis

log = logging.getLogger("reploop.e1")


def run(config: dict) -> dict:
    exp = config["experiment"]
    m = config["model"]
    sweep = config.get("sweep", {})
    R_lo = float(sweep.get("R_min", 0.5))
    R_hi = float(sweep.get("R_max", 3.0))
    n_R = int(sweep.get("n_points", 400))
    R_grid = np.linspace(R_lo, R_hi, n_R)

    folds = find_folds(
        {"alpha": m["alpha"], "R_c": m["R_c"], "b0": m["b0"]}, R_grid
    )
    log.info(
        "R_minus=%.4f (analytic %.4f), R_plus=%s, irreversible=%s",
        folds["R_minus"], folds["R_minus_analytic"], folds["R_plus"], folds["irreversible"],
    )

    # Optional dynamic down-then-up ramp overlay (deterministic).
    ramp = None
    if exp.get("dynamic_ramp", True):
        rc = dict(config.get("control", {}))
        rc.update(
            schedule="ramp_updown",
            R_start=R_hi,
            R_low=R_lo,
            rate=float(exp.get("ramp_rate", (R_hi - R_lo) / (0.5 * config["run"]["t_end"]))),
        )
        cfg = dict(config)
        cfg["control"] = rc
        cfg["run"] = dict(config["run"], stochastic=False)
        res = simulate(cfg, seed=0)
        ramp = (res.R_t[:, 0], res.y[:, 0])

    out_dir = results_dir(exp["name"], config)
    fig_path = plot_hysteresis(folds, ramp=ramp, out_path=out_dir / "e1_hysteresis.png")

    stats = {
        "R_minus": folds["R_minus"],
        "R_minus_analytic": folds["R_minus_analytic"],
        "R_plus": folds["R_plus"],
        "hysteresis_width": folds["hysteresis_width"],
        "irreversible": folds["irreversible"],
        "R_grid": [R_lo, R_hi, n_R],
        "accept_R1": folds["R_minus"] is not None and folds["irreversible"],
    }
    save_stats(out_dir, stats)
    save_arrays(
        out_dir,
        R=folds["branches"]["R"],
        living_y=folds["branches"]["living_y"],
        hollow_y=folds["branches"]["hollow_y"],
    )
    save_meta(out_dir, config, seed=0)
    log.info("E1 wrote %s", out_dir)
    return {"out_dir": str(out_dir), "figure": str(fig_path), **stats}
