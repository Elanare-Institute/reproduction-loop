"""E5 — robustness sweeps (-> paper §7).

Grid over (c_seed, sigma_y, ...) plus topology controls, confirming that R1
(single irreversible fold), R2 (detection contrast), R3 (aggregate<single) and R4
(education widest) hold across a documented region. The ``edu_not_central``
topology is a control that *should* weaken R4 — confirming the effect is network
position, not the education loop's intrinsic dynamics. Points run in parallel
(joblib); the seed ensemble within a point is vmapped.
"""

from __future__ import annotations

import copy
import logging
from functools import partial

import numpy as np
from scipy.stats import kendalltau

from .. import cascade as C
from ..coupling import DEFAULT_LOOP_NAMES, build_coupling
from ..ensemble import ensemble, simulate
from ..ews import compute_ews
from ..fixedpoints import find_folds
from ..io import results_dir, save_meta, save_stats, save_table
from ..plotting import plot_robustness_region
from ..sweeps import grid, run_grid

log = logging.getLogger("reploop.e5")


# --------------------------------------------------------------------------- #
# Per-claim sub-evaluations (small, fast configs)
# --------------------------------------------------------------------------- #
def _r1(cfg):
    m = cfg["model"]
    f = find_folds({"alpha": m["alpha"], "R_c": m["R_c"], "b0": m["b0"]},
                   np.linspace(0.5, 3.0, 200))
    return f["R_minus"] is not None and f["R_plus"] is None, f["R_minus"]


def _r2(cfg, ev):
    c = copy.deepcopy(cfg)
    c["model"] = dict(c["model"], n_loops=1)
    c["coupling"] = {"topology": "single"}
    c["control"] = {"schedule": "ramp", "R_start": 2.0, "rate": 0.01, "R_min": 0.6}
    c["run"] = dict(c["run"], t_end=ev["t_end"], stochastic=True)
    c["ensemble"] = {"n_seeds": ev["seeds"]}
    ens = ensemble(c, range(ev["seeds"]))
    end = ens.y.shape[1] // 2  # pre-transition half
    kw = dict(window=ev["window"], step=8, detrend_method="gaussian",
              indicators=("variance",), n_surrogates=0)
    tau_y = compute_ews(np.asarray(ens.y[0, :end, 0]), **kw)["variance"]["kendall_tau"]
    tau_O = compute_ews(np.asarray(ens.O_agg[0, :end]), **kw)["variance"]["kendall_tau"]
    return (tau_y > 0.1 and tau_y > tau_O + 0.1), tau_y, tau_O


def _r3(cfg, ev):
    c = copy.deepcopy(cfg)
    c["control"] = {"schedule": "ramp", "R_start": 1.8, "rate": 0.012, "R_min": 0.5}
    c["run"] = dict(c["run"], t_end=ev["t_end"], stochastic=True)
    c["ensemble"] = {"n_seeds": ev["seeds"]}
    ens = ensemble(c, range(ev["seeds"]))
    agg = C.aggregate_threshold(ens.y, ens.t, ens.R_t[:, 0], frac=0.75)
    _, r_minus = _r1(c)
    ok = agg["median"] is not None and agg["median"] > r_minus
    return ok, agg["median"], r_minus


def _cascade_size_for_trigger(cfg, trigger, R_safe, R_sever):
    c = copy.deepcopy(cfg)
    c["control"] = {"schedule": "step", "R_baseline": R_safe, "R_high": R_safe,
                    "R_low": R_sever, "t0": 5.0, "target_loops": [int(trigger)]}
    c["run"] = dict(c["run"], t_end=ev_default_t_end(cfg), stochastic=False)
    res = simulate(c, seed=0)
    return int(C.final_hollow(res.y).sum())


def ev_default_t_end(cfg):
    return float(cfg.get("run", {}).get("t_end", 120.0))


def _r4(cfg, R_safe=1.6, R_sever=0.6):
    n = build_coupling(cfg.get("coupling", {})).shape[0]
    names = DEFAULT_LOOP_NAMES[:n]
    edu = names.index("education")
    sizes = {i: _cascade_size_for_trigger(cfg, i, R_safe, R_sever) for i in range(n)}
    edu_size = sizes[edu]
    peer_max = max(sizes[i] for i in range(n) if i != edu)
    margin = edu_size - peer_max
    return margin > 0, margin, sizes[edu], peer_max


# --------------------------------------------------------------------------- #
# Point evaluation (module-level so joblib can pickle it)
# --------------------------------------------------------------------------- #
def eval_point(point: dict, base_config: dict) -> dict:
    cfg = copy.deepcopy(base_config)
    if "sigma_y" in point:
        cfg["model"]["sigma_y"] = float(point["sigma_y"])
    if "c_seed" in point:
        cfg["coupling"]["c_seed"] = float(point["c_seed"])
    if "c_peer" in point:
        cfg["coupling"]["c_peer"] = float(point["c_peer"])
    if "topology" in point:
        cfg["coupling"]["topology"] = point["topology"]
    ev = cfg["experiment"]["eval"]

    r1_ok, r_minus = _r1(cfg)
    r2_ok, tau_y, tau_O = _r2(cfg, ev)
    r3_ok, agg, single = _r3(cfg, ev)
    r4_ok, margin, edu_size, peer_max = _r4(cfg)
    return {
        "R1": bool(r1_ok), "R2": bool(r2_ok), "R3": bool(r3_ok), "R4": bool(r4_ok),
        "r_minus": r_minus, "tau_y": tau_y, "tau_O": tau_O,
        "aggregate": agg, "single": single, "r4_margin": int(margin),
        "edu_size": edu_size, "peer_max": peer_max,
    }


def run(config: dict) -> dict:
    exp = config["experiment"]
    axes = exp["sweep"]["axes"]            # e.g. {c_seed: [...], sigma_y: [...]}
    n_jobs = int(exp.get("n_jobs", -1))

    # --- region grid over two axes (topology fixed = default4) ---
    base = copy.deepcopy(config)
    base["coupling"] = dict(base.get("coupling", {}), topology="default4")
    points = grid(axes)
    results = run_grid(points, partial(eval_point, base_config=base), n_jobs=n_jobs)

    ax_names = list(axes)
    xs = np.array([r["point"][ax_names[0]] for r in results])
    ys = np.array([r["point"][ax_names[1]] for r in results])
    r3_gap = np.array([(r["aggregate"] - r["single"]) if r["aggregate"] else 0.0
                       for r in results])

    # --- topology control panel: R4 education margin per topology ---
    control_topos = exp.get("control_topologies",
                            ["default4", "all_to_all", "chain", "edu_not_central"])
    controls = {}
    for topo in control_topos:
        r = eval_point({"topology": topo}, base)
        controls[topo] = r["r4_margin"]

    all_hold = all(r["R1"] and r["R2"] and r["R3"] for r in results)
    edu_control_weakens = controls.get("edu_not_central", 1) <= controls.get("default4", 0)

    out_dir = results_dir(exp["name"], config)
    fig = plot_robustness_region(xs, ys, r3_gap, ax_names[0], ax_names[1],
                                 controls=controls, out_path=out_dir / "e5_region.png")

    stats = {
        "axes": ax_names,
        "n_points": len(results),
        "fraction_R1": float(np.mean([r["R1"] for r in results])),
        "fraction_R2": float(np.mean([r["R2"] for r in results])),
        "fraction_R3": float(np.mean([r["R3"] for r in results])),
        "fraction_R4": float(np.mean([r["R4"] for r in results])),
        "region_all_hold": bool(all_hold),
        "topology_controls_r4_margin": controls,
        "edu_control_weakens_R4": bool(edu_control_weakens),
        "accept_E5": bool(all_hold and edu_control_weakens),
    }
    save_stats(out_dir, stats)
    save_table(out_dir, [dict(r["point"], R1=r["R1"], R2=r["R2"], R3=r["R3"], R4=r["R4"],
                              aggregate=r["aggregate"], single=r["single"],
                              r4_margin=r["r4_margin"]) for r in results], name="e5_grid")
    save_meta(out_dir, config, seed=0)
    log.info("E5 all_hold=%s edu_control_weakens=%s controls=%s; wrote %s",
             all_hold, edu_control_weakens, controls, out_dir)
    return {"out_dir": str(out_dir), "figure": str(fig), **stats}
