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
