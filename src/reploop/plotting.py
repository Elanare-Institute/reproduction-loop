"""Publication figure builders (spec §4). Non-interactive Agg backend."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_hysteresis(folds: dict, ramp=None, out_path: str | Path = "hysteresis.png"):
    """E1: equilibrium branches y*(R) with the maintain fold R_minus marked.

    ``folds`` is the dict from ``fixedpoints.find_folds``. ``ramp`` optionally
    provides (R_series, y_series) from a dynamic down-then-up sweep to overlay the
    (open, non-closing => irreversible) trajectory.
    """
    br = folds["branches"]
    R, living, hollow = br["R"], br["living_y"], br["hollow_y"]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(R, living, color="C0", lw=2, label="living branch (stable)")
    ax.plot(R, hollow, color="C3", lw=2, label="hollow branch (stable)")

    if folds.get("R_minus") is not None:
        ax.axvline(folds["R_minus"], color="C0", ls="--", lw=1,
                   label=f"$R_- = {folds['R_minus']:.3f}$ (maintain fold)")
    if folds.get("R_plus") is None:
        ax.text(0.02, 0.06,
                "$R_+$ absent: hollow branch persists for all $R$\n"
                "→ collapse is irreversible (no restart)",
                transform=ax.transAxes, fontsize=9, color="C3",
                bbox=dict(boxstyle="round", fc="white", ec="C3", alpha=0.85))

    if ramp is not None:
        Rr, yr = ramp
        ax.plot(Rr, yr, color="0.4", lw=1, alpha=0.8, label="dynamic down-then-up sweep")

    ax.set_xlabel("reproduction ratio $R$")
    ax.set_ylabel("carrier fixed point $y^*$")
    ax.set_title("E1 — single-loop bistability and irreversible collapse")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_detection(panels: dict, out_path: str | Path = "detection.png"):
    """E2 three-series contrast. ``panels`` maps series name in {'y','x','O'} to a
    dict with keys: ``t``, ``median``, ``lo``, ``hi`` (series band) and ``ews``
    (the dict returned by ``compute_ews``). A shared ``R_t`` may be attached under
    panels['_R'] = (t, R)."""
    names = [n for n in ("y", "x", "O") if n in panels]
    fig, axes = plt.subplots(3, len(names), figsize=(4.2 * len(names), 8.5), sharex="col")
    if len(names) == 1:
        axes = axes.reshape(3, 1)

    titles = {"y": "carrier $y$ (correct observable)",
              "x": "domestic output $x$",
              "O": "monitored aggregate $O=x+M$ (propped)"}

    for j, name in enumerate(names):
        p = panels[name]
        ews = p["ews"]
        t = p["t"]
        # Row 0: series + band
        ax = axes[0, j]
        ax.plot(t, p["median"], color="C0", lw=1.2)
        if "lo" in p and "hi" in p:
            ax.fill_between(t, p["lo"], p["hi"], color="C0", alpha=0.2)
        ax.set_title(titles.get(name, name))
        if j == 0:
            ax.set_ylabel("state (median ± band)")

        # Row 1: rolling variance
        cax = ews["centers"] * (t[1] - t[0]) if len(t) > 1 else ews["centers"]
        ax = axes[1, j]
        v = ews["variance"]
        ax.plot(cax, v["values"], color="C1")
        ax.set_ylabel("rolling variance" if j == 0 else "")
        ax.text(0.03, 0.9, _tau_label(v), transform=ax.transAxes, fontsize=8,
                va="top", color=_sig_color(v))

        # Row 2: rolling lag-1 AC
        ax = axes[2, j]
        a = ews["ac1"]
        ax.plot(cax, a["values"], color="C2")
        ax.set_ylabel("rolling lag-1 AC" if j == 0 else "")
        ax.set_xlabel("time")
        ax.text(0.03, 0.9, _tau_label(a), transform=ax.transAxes, fontsize=8,
                va="top", color=_sig_color(a))

    fig.suptitle("E2 — critical slowing down present in y, x but masked in O", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _tau_label(ind: dict) -> str:
    return f"Kendall $\\tau$={ind['kendall_tau']:.2f}\np={ind['p_value']:.3f}"


def _sig_color(ind: dict) -> str:
    return "C3" if (ind["kendall_tau"] > 0 and ind["p_value"] < 0.05) else "0.4"


def plot_cascade(t, y_med, driver_t, driver_name, tip_times, names, agg, single,
                 threshold=0.0, out_path="cascade.png"):
    """E3: median carrier trajectories per loop + common driver, tip markers, and
    the aggregate-vs-single-loop collapse threshold bar."""
    y_med = np.asarray(y_med)
    N = y_med.shape[1]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.6),
                                   gridspec_kw={"width_ratios": [2.4, 1]})

    for i in range(N):
        ax0.plot(t, y_med[:, i], lw=1.6, label=names[i])
        if np.isfinite(tip_times[i]):
            ax0.axvline(tip_times[i], color=f"C{i}", ls=":", lw=1, alpha=0.6)
    ax0.axhline(threshold, color="0.6", ls="--", lw=0.8)
    ax0.set_xlabel("time")
    ax0.set_ylabel("carrier $y$ (ensemble median)")
    ax0.set_title("E3 — coupled cascade (one-way ratchet)")
    ax0.legend(fontsize=8, loc="upper right")
    axd = ax0.twinx()
    axd.plot(t, driver_t, color="0.4", lw=1.2, ls="-.")
    axd.set_ylabel(f"driver {driver_name}", color="0.4")
    axd.grid(False)

    labels = [f"single loop\n({driver_name}={single:.3f})",
              f"aggregate\n({driver_name}={agg:.3f})" if agg is not None else "aggregate\n(n/a)"]
    vals = [single, agg if agg is not None else 0]
    ax1.bar(labels, vals, color=["0.6", "C3"])
    ax1.set_ylabel(f"collapse threshold ({driver_name})")
    ax1.set_title("milder driver collapses\nthe coupled system")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_point_of_no_return(ks, cascade_sizes, critical_k, n_loops, out_path="ponr.png"):
    """E3: final cascade size as a function of how many loops are force-severed."""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(ks, cascade_sizes, "o-", color="C3")
    ax.axhline(n_loops, color="0.6", ls="--", lw=0.8, label="all loops hollow")
    if critical_k is not None:
        ax.axvline(critical_k, color="C0", ls=":",
                   label=f"point of no return: k*={critical_k}")
    ax.set_xlabel("# loops force-severed (by out-degree)")
    ax.set_ylabel("final cascade size (loops hollow)")
    ax.set_title("E3 — point of no return")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_trigger_asymmetry(names, sizes, speeds, out_path="trigger.png"):
    """E4: cascade size and speed as a function of which loop is severed."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.4))
    order = np.argsort(sizes)[::-1]
    nm = [names[i] for i in order]
    ax0.bar(nm, [sizes[i] for i in order], color="C3")
    ax0.set_ylabel("cascade size (loops hollow)")
    ax0.set_title("E4 — cascade size by trigger loop")
    speeds_o = [speeds[i] for i in order]
    ax1.bar(nm, speeds_o, color="C0")
    ax1.set_ylabel("cascade speed (loops tipped / time)")
    ax1.set_title("cascade speed by trigger loop")
    for ax in (ax0, ax1):
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_robustness_region(xs, ys, occur, xlabel, ylabel, controls=None, out_path="region.png"):
    """E5: region map of cascade occurrence over two swept axes, + control panel."""
    ncols = 2 if controls else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.8), squeeze=False)
    ax = axes[0, 0]
    sc = ax.tricontourf(xs, ys, occur, levels=12, cmap="RdBu_r")
    fig.colorbar(sc, ax=ax, label=r"R3 gap: aggregate $-$ single-loop $R_-$  (>0 $\Rightarrow$ milder)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title("E5 — robustness region")
    if controls:
        axc = axes[0, 1]
        names = list(controls)
        axc.bar(names, [controls[k] for k in names], color=["C0", "C1", "C2", "C3"][: len(names)])
        axc.set_ylabel("R4 education-widest margin")
        axc.set_title("topology control:\nedu_not_central should weaken R4")
        axc.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_reseeding(t, y_A, y_B, y_living, y_hollow, barrier, out_path="reseeding.png"):
    """E6: R-restoration (A, stays hollow) vs reseeding (B, recovers)."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(t, y_A, color="C3", lw=1.8, label="A: R-restoration (R>R_c)")
    ax.plot(t, y_B, color="C0", lw=1.8, label="B: reseeding (y0 across barrier)")
    ax.axhline(y_living, color="0.6", ls="--", lw=0.8, label="living branch")
    ax.axhline(y_hollow, color="0.6", ls=":", lw=0.8, label="hollow branch")
    ax.axhline(barrier, color="0.4", ls="-.", lw=0.8, label="barrier")
    ax.set_xlabel("time")
    ax.set_ylabel("carrier $y$")
    ax.set_title("E6 — restoring R fails; reseeding recovers")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_restart_cost(fit, R, out_path="restart_cost.png"):
    """E6: restart transit time t* vs ln(y*/y0) — the log-scaling law."""
    x = np.asarray(fit["x_log_ratio"])
    y = np.asarray(fit["tstar"])
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.plot(x, y, "o", color="C0", label="measured $t^*$")
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, fit["slope"] * xs + fit["intercept"], "-", color="C3",
            label=f"fit: slope={fit['slope']:.2f}, $R^2$={fit['r2']:.3f}")
    ax.set_xlabel(r"$\ln(y^*/y_0)$")
    ax.set_ylabel("restart transit time $t^*$")
    ax.set_title(f"E6 — restart cost $\\propto \\ln(y^*/y_0)$  (R={R})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
