"""E4 — education seed asymmetry (-> paper §6).

Hold a subcritical-safe common driver (nothing tips on its own), then step-sever
one loop at a time and let the bias coupling propagate. Education has the highest
out-degree (it seeds every other loop's carriers), so severing it should trigger
the widest and/or fastest cascade — a network-position effect, since every loop
has identical per-loop dynamics and only its position in C differs.
"""

from __future__ import annotations

import logging

import numpy as np

from .. import cascade as C
from ..coupling import DEFAULT_LOOP_NAMES
from ..ensemble import simulate
from ..io import results_dir, save_arrays, save_meta, save_stats, save_table
from ..model import build_params
from ..plotting import plot_trigger_asymmetry

log = logging.getLogger("reploop.e4")


def _sever_one(config, trigger, R_safe, R_sever, t0):
    cfg = dict(config)
    cfg["control"] = {"schedule": "step", "R_baseline": R_safe, "R_high": R_safe,
                      "R_low": R_sever, "t0": t0, "target_loops": [int(trigger)]}
    cfg["run"] = dict(config["run"], stochastic=False)
    return simulate(cfg, seed=0)


def run(config: dict) -> dict:
    exp = config["experiment"]
    R_safe = float(exp.get("R_safe", 1.6))
    R_sever = float(exp.get("R_sever", 0.6))
    t0 = float(exp.get("t0", 5.0))

    params, n_loops = build_params(config)
    names = DEFAULT_LOOP_NAMES[:n_loops]

    sizes, speeds, final_time = {}, {}, {}
    for i in range(n_loops):
        res = _sever_one(config, i, R_safe, R_sever, t0)
        size = int(C.final_hollow(res.y).sum())
        tips = C.detect_tips(res.y, res.t)
        last_tip = np.nanmax(tips) if np.isfinite(tips).any() else t0
        ttf = max(1e-6, float(last_tip) - t0)  # time to reach final configuration
        sizes[names[i]] = size
        final_time[names[i]] = ttf
        # propagation rate: loops tipped per unit time (comparable across sizes).
        speeds[names[i]] = size / ttf

    winner = max(sizes, key=lambda k: (sizes[k], speeds[k]))
    education_widest = winner == "education"

    out_dir = results_dir(exp["name"], config)
    fig = plot_trigger_asymmetry(
        names, [sizes[n] for n in names], [speeds[n] for n in names],
        out_path=out_dir / "e4_trigger_asymmetry.png",
    )

    stats = {
        "R_safe": R_safe,
        "R_sever": R_sever,
        "cascade_size": sizes,
        "cascade_speed": speeds,
        "time_to_final": final_time,
        "widest_trigger": winner,
        "accept_R4": bool(education_widest),
    }
    save_stats(out_dir, stats)
    save_table(out_dir, [{"trigger": n, "cascade_size": sizes[n],
                          "cascade_speed": speeds[n], "time_to_final": final_time[n]}
                         for n in names], name="e4_table")
    save_meta(out_dir, config, seed=0)
    log.info("E4 widest=%s accept_R4=%s sizes=%s; wrote %s",
             winner, education_widest, sizes, out_dir)
    return {"out_dir": str(out_dir), "figure": str(fig), **stats}
