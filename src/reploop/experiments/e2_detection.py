"""E2 — detection contrast (-> R2, HEADLINE).

Single loop, R ramped slowly toward the fold under noise, over an ensemble.
Compute EWS (rolling variance, lag-1 AC, Kendall tau + surrogate p) separately on
y, x and the monitored aggregate O = x + M. Expected: CSD present and significant
on y and x, absent/non-significant on O because substitution props O. Also runs
the ``substitution: off`` control (O == x) to confirm substitution is the cause of
the signal loss.
"""

from __future__ import annotations

import logging

import numpy as np

from ..ensemble import ensemble
from ..ews import compute_ews, detrend, lag1_autocorr
from ..fixedpoints import find_folds
from ..io import results_dir, save_arrays, save_meta, save_stats, save_table
from ..plotting import plot_detection

log = logging.getLogger("reploop.e2")


def _analysis_end(config, R_t, R_minus, dt):
    """Index at which to stop EWS (stay pre-transition, before the fold crossing)."""
    frac = float(config.get("ews", {}).get("cutoff_fraction", 0.9))
    if R_minus is None:
        return R_t.shape[0]
    below = np.where(R_t[:, 0] <= R_minus)[0]
    if below.size == 0:
        return R_t.shape[0]
    return max(10, int(frac * below[0]))


def _series_ews(series, ews_cfg, seed):
    return compute_ews(
        series,
        window=int(ews_cfg["window"]),
        step=int(ews_cfg.get("step", 1)),
        detrend_method=ews_cfg.get("detrend", "gaussian"),
        bandwidth=ews_cfg.get("bandwidth"),
        indicators=tuple(ews_cfg.get("indicators", ("variance", "ac1"))),
        n_surrogates=int(ews_cfg.get("n_surrogates", 500)),
        surrogate=ews_cfg.get("surrogate", "ar1"),
        seed=seed,
    )


def _per_seed_tau(arr2d, end, ews_cfg):
    """Median Kendall tau of rolling variance across seeds (no surrogates)."""
    from scipy.stats import kendalltau

    win = int(ews_cfg["window"])
    step = int(ews_cfg.get("step", 1))
    dm = ews_cfg.get("detrend", "gaussian")
    bw = ews_cfg.get("bandwidth")
    taus = []
    for s in range(arr2d.shape[0]):
        resid = detrend(arr2d[s, :end], dm, bw)
        n = len(resid)
        if win > n:
            continue
        centers, vals = [], []
        for st in range(0, n - win + 1, step):
            w = resid[st : st + win]
            centers.append(st)
            vals.append(np.var(w))
        tau, _ = kendalltau(centers, vals)
        if not np.isnan(tau):
            taus.append(tau)
    taus = np.asarray(taus)
    return {
        "median_tau": float(np.median(taus)) if taus.size else 0.0,
        "frac_positive": float(np.mean(taus > 0)) if taus.size else 0.0,
        "n": int(taus.size),
    }


def _run_once(config, substitution_on):
    cfg = dict(config)
    cfg["substitution"] = dict(config.get("substitution", {}), enabled=substitution_on)
    seeds = list(range(int(cfg["ensemble"]["n_seeds"])))
    ens = ensemble(cfg, seeds)
    return ens


def run(config: dict) -> dict:
    exp = config["experiment"]
    m = config["model"]
    ews_cfg = config["ews"]
    dt = float(config["solver"]["dt"])

    R_minus = find_folds(
        {"alpha": m["alpha"], "R_c": m["R_c"], "b0": m["b0"]},
        np.linspace(0.5, 3.0, 400),
    )["R_minus"]

    ens = _run_once(config, substitution_on=True)
    end = _analysis_end(config, ens.R_t, R_minus, dt)
    log.info("analysis window: 0..%d of %d steps (R_minus=%.3f)", end, ens.R_t.shape[0], R_minus)

    # Representative realisation (seed 0) for the figure + surrogate p-values.
    rep = {
        "y": np.asarray(ens.y[0, :end, 0]),
        "x": np.asarray(ens.x[0, :end, 0]),
        "O": np.asarray(ens.O_agg[0, :end]),
    }
    ews = {name: _series_ews(series, ews_cfg, seed=0) for name, series in rep.items()}

    t = ens.t[:end]
    panels = {}
    for name in ("y", "x", "O"):
        med = np.median(
            ens.y[:, :end, 0] if name == "y"
            else ens.x[:, :end, 0] if name == "x"
            else ens.O_agg[:, :end],
            axis=0,
        )
        lo = np.quantile(
            ens.y[:, :end, 0] if name == "y"
            else ens.x[:, :end, 0] if name == "x"
            else ens.O_agg[:, :end],
            0.1, axis=0,
        )
        hi = np.quantile(
            ens.y[:, :end, 0] if name == "y"
            else ens.x[:, :end, 0] if name == "x"
            else ens.O_agg[:, :end],
            0.9, axis=0,
        )
        panels[name] = {"t": t, "median": med, "lo": lo, "hi": hi, "ews": ews[name]}

    out_dir = results_dir(exp["name"], config)
    fig_path = plot_detection(panels, out_path=out_dir / "e2_detection.png")

    # Robustness across seeds (variance-trend tau distribution).
    robust = {
        "y": _per_seed_tau(ens.y[:, :, 0], end, ews_cfg),
        "x": _per_seed_tau(ens.x[:, :, 0], end, ews_cfg),
        "O": _per_seed_tau(ens.O_agg, end, ews_cfg),
    }

    # substitution: off control — O collapses to x, so the signal must reappear.
    ens_ctrl = _run_once(config, substitution_on=False)
    O_ctrl = np.asarray(ens_ctrl.O_agg[0, :end])
    ews_ctrl_O = _series_ews(O_ctrl, ews_cfg, seed=0)

    def sig_pos(ind):
        return ind["kendall_tau"] > 0 and ind["p_value"] < 0.05

    accept_R2 = (
        sig_pos(ews["y"]["variance"])
        and sig_pos(ews["x"]["variance"])
        and not sig_pos(ews["O"]["variance"])
        and sig_pos(ews_ctrl_O["variance"])  # control: signal returns when propping is off
    )

    stats = {
        "R_minus": R_minus,
        "analysis_end_index": int(end),
        "kendall_tau": {
            name: {ind: {"tau": ews[name][ind]["kendall_tau"], "p": ews[name][ind]["p_value"]}
                   for ind in ("variance", "ac1")}
            for name in ("y", "x", "O")
        },
        "control_substitution_off": {
            "O_variance_tau": ews_ctrl_O["variance"]["kendall_tau"],
            "O_variance_p": ews_ctrl_O["variance"]["p_value"],
        },
        "robustness_variance_tau": robust,
        "accept_R2": bool(accept_R2),
    }
    save_stats(out_dir, stats)
    save_table(
        out_dir,
        [
            {"series": name, "indicator": ind,
             "kendall_tau": ews[name][ind]["kendall_tau"],
             "p_value": ews[name][ind]["p_value"]}
            for name in ("y", "x", "O") for ind in ("variance", "ac1")
        ],
        name="ews_table",
    )
    save_arrays(
        out_dir,
        t=t,
        R_t=ens.R_t[:end],
        y_rep=rep["y"], x_rep=rep["x"], O_rep=rep["O"], O_ctrl=O_ctrl,
    )
    save_meta(out_dir, config, seed=0, n_seeds=int(config["ensemble"]["n_seeds"]))
    log.info("E2 accept_R2=%s; wrote %s", accept_R2, out_dir)
    return {"out_dir": str(out_dir), "figure": str(fig_path), **stats}
