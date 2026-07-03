"""E3 — coupled cascade (-> paper §6).

N-loop network under a common driver (R-ramp or b0-ramp). Measures: the aggregate
collapse threshold vs the single-loop fold; cascade order/timing; the one-way
ratchet (relax the driver post-cascade -> no recovery); and the point of no return
(how many force-severed loops make the rest collapse regardless).
"""

from __future__ import annotations

import logging

import numpy as np

from .. import cascade as C
from ..coupling import DEFAULT_LOOP_NAMES
from ..ensemble import ensemble, simulate
from ..fixedpoints import bias_fold_b0, find_folds
from ..io import results_dir, save_arrays, save_meta, save_stats
from ..model import build_params, make_b0_schedule
from ..plotting import plot_cascade, plot_point_of_no_return

log = logging.getLogger("reploop.e3")


def _single_loop_threshold(config, driver):
    m = config["model"]
    if driver == "R":
        return find_folds({"alpha": m["alpha"], "R_c": m["R_c"], "b0": m["b0"]},
                          np.linspace(0.5, 3.0, 400))["R_minus"]
    # b0 driver: bias fold at the constant operating R
    R_op = float(config["control"].get("R", 1.8))
    a = -m["alpha"] * (R_op - m["R_c"])
    return bias_fold_b0(a)


def _out_degree_order(Cmat):
    """Loop indices by out-degree (column sums) descending — most influential first."""
    return list(np.argsort(-Cmat.sum(axis=0)))


def _point_of_no_return(config, order, names):
    """Force-sever loops one at a time (by out-degree) and count final cascade size."""
    exp = config["experiment"]
    R_safe = float(exp.get("R_safe", 2.0))
    R_sever = float(exp.get("R_sever", 0.6))
    n = len(order)
    ks, sizes = [], []
    for k in range(1, n + 1):
        severed = order[:k]
        cfg = dict(config)
        cfg["control"] = {"schedule": "step", "R_baseline": R_safe, "R_high": R_safe,
                          "R_low": R_sever, "t0": 5.0, "target_loops": list(map(int, severed))}
        cfg["run"] = dict(config["run"], stochastic=False)
        res = simulate(cfg, seed=0)
        size = int(C.final_hollow(res.y).sum())
        ks.append(k)
        sizes.append(size)
    crit = next((ks[i] for i, s in enumerate(sizes) if s == n), None)
    return ks, sizes, crit


def _ratchet_check(config):
    """Drive all loops down then restore the driver; confirm no recovery."""
    exp = config["experiment"]
    R_safe = float(exp.get("R_safe", 2.0))
    R_sever = float(exp.get("R_sever", 0.6))
    t_end = float(config["run"]["t_end"])
    cfg = dict(config)
    cfg["control"] = {"schedule": "step_release", "R_baseline": R_safe, "R_high": R_safe,
                      "R_low": R_sever, "R_restore": R_safe,
                      "t0": 0.1 * t_end, "t1": 0.5 * t_end}
    cfg["run"] = dict(config["run"], stochastic=False)
    res = simulate(cfg, seed=0)
    final = C.final_hollow(res.y)
    return {"all_hollow_after_restore": bool(final.all()),
            "n_hollow": int(final.sum()), "n_loops": int(final.size)}


def run(config: dict) -> dict:
    exp = config["experiment"]
    driver = exp.get("driver", "R")
    params, n_loops = build_params(config)
    names = DEFAULT_LOOP_NAMES[:n_loops]
    Cmat = np.asarray(params.C)

    single = _single_loop_threshold(config, driver)

    # --- main cascade run (ensemble under the ramp driver) ---
    seeds = list(range(int(config["ensemble"]["n_seeds"])))
    ens = ensemble(config, seeds)
    t = ens.t
    if driver == "R":
        driver_t = ens.R_t[:, 0]
    else:
        driver_t = make_b0_schedule(config["control"], t, params.b0)

    y_med = np.median(ens.y, axis=0)  # (T, N)
    tip_times = C.detect_tips(y_med, t)  # median-trajectory tip times for the figure
    order_idx, delays = C.cascade_order(tip_times)
    agg = C.aggregate_threshold(ens.y, t, driver_t, frac=float(exp.get("collapse_frac", 0.75)))

    # --- ratchet + point of no return ---
    ratchet = _ratchet_check(config)
    ks, sizes, crit_k = _point_of_no_return(config, _out_degree_order(Cmat), names)

    out_dir = results_dir(exp["name"], config)
    fig1 = plot_cascade(t, y_med, driver_t, driver, tip_times, names,
                        agg["median"], single, out_path=out_dir / "e3_cascade.png")
    fig2 = plot_point_of_no_return(ks, sizes, crit_k, n_loops,
                                   out_path=out_dir / "e3_point_of_no_return.png")

    milder = (agg["median"] is not None and single is not None
              and agg["median"] > single)  # collapses at a milder (higher R / lower b0? ) driver
    if driver == "b0":
        milder = agg["median"] is not None and single is not None and agg["median"] < single

    stats = {
        "driver": driver,
        "single_loop_threshold": single,
        "aggregate_threshold": agg,
        "aggregate_milder_than_single": bool(milder),
        "cascade_order": [names[i] for i in order_idx],
        "cascade_order_idx": [int(i) for i in order_idx],
        "inter_tip_delays": [float(d) for d in delays],
        "ratchet": ratchet,
        "point_of_no_return": {"k": ks, "cascade_size": sizes, "critical_k": crit_k,
                               "order": [names[i] for i in _out_degree_order(Cmat)]},
        "accept_R3": bool(milder and ratchet["all_hollow_after_restore"] and crit_k is not None),
    }
    save_stats(out_dir, stats)
    save_arrays(out_dir, t=t, y_med=y_med, driver_t=driver_t, tip_times=tip_times)
    save_meta(out_dir, config, seed=0, n_seeds=int(config["ensemble"]["n_seeds"]))
    log.info("E3 accept_R3=%s agg=%s single=%.3f crit_k=%s; wrote %s",
             stats["accept_R3"], agg["median"], single, crit_k, out_dir)
    return {"out_dir": str(out_dir), "figures": [str(fig1), str(fig2)], **stats}
