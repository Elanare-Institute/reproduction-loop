"""Tipping analysis for the coupled network (spec Pass-2 E3/E4).

Under the irreversible model a loop that crosses the separatrix stays hollow, so
"has loop i tipped?" and "final configuration" are well defined. Utilities here
detect tip times, reconstruct cascade order, and locate the aggregate collapse
threshold (the common-driver value at which the *system* goes), to be compared
with the single-loop fold from ``fixedpoints``.
"""

from __future__ import annotations

import numpy as np

# Separatrix proxy: the living well sits at y>0, the hollow well at y<0, so y=0 is
# a robust crossing threshold between them.
DEFAULT_TIP_THRESHOLD = 0.0


def detect_tips(y: np.ndarray, t: np.ndarray, threshold: float = DEFAULT_TIP_THRESHOLD):
    """First time each loop crosses below ``threshold``. NaN if it never tips.

    ``y`` has shape (..., T, N) (time axis second-to-last, loop axis last).
    Returns tip times of shape (..., N).
    """
    y = np.asarray(y)
    t = np.asarray(t)
    below = y < threshold
    first_idx = np.argmax(below, axis=-2)  # 0 when never below
    ever = below.any(axis=-2)
    tip_time = np.where(ever, t[first_idx], np.nan)
    return tip_time


def cascade_order(tip_times: np.ndarray):
    """Loop indices in tip order (never-tipped last) + inter-tip delays."""
    tt = np.asarray(tip_times, dtype=float)
    keyed = np.where(np.isnan(tt), np.inf, tt)
    order = np.argsort(keyed)
    delays = np.diff(np.sort(keyed))
    delays = delays[np.isfinite(delays)]
    return order, delays


def final_hollow(y: np.ndarray, threshold: float = DEFAULT_TIP_THRESHOLD, tail: int = 50):
    """Boolean per loop: is it hollow at the end (mean of the last ``tail`` steps)?"""
    y = np.asarray(y)
    tail = min(tail, y.shape[-2])
    end = y[..., -tail:, :].mean(axis=-2)
    return end < threshold


def cascade_size(y: np.ndarray, threshold: float = DEFAULT_TIP_THRESHOLD) -> np.ndarray:
    """Number of loops ending hollow, shape (...) — the cascade size."""
    return final_hollow(y, threshold).sum(axis=-1)


def aggregate_threshold(
    y: np.ndarray,
    t: np.ndarray,
    driver_t: np.ndarray,
    frac: float = 0.5,
    threshold: float = DEFAULT_TIP_THRESHOLD,
) -> dict:
    """Common-driver value at which >= ``frac`` of loops have tipped.

    ``driver_t`` (T,) is the common driver over time (e.g. R or b0). For each
    realisation take the k-th tip time (k=ceil(frac*N)), read the driver there, and
    summarise across the ensemble. Returns median/IQR of the driver-at-collapse.
    """
    tip_times = detect_tips(y, t, threshold)
    if tip_times.ndim == 1:
        tip_times = tip_times[None, :]
    N = tip_times.shape[-1]
    k = max(1, int(np.ceil(frac * N)))
    sorted_tt = np.sort(np.where(np.isnan(tip_times), np.inf, tip_times), axis=-1)
    kth_time = sorted_tt[:, k - 1]  # time at which k loops have tipped
    collapsed = np.isfinite(kth_time)
    if not collapsed.any():
        return {"median": None, "lo": None, "hi": None, "frac_collapsed": 0.0}
    driver_vals = np.interp(kth_time[collapsed], t, driver_t)
    return {
        "median": float(np.median(driver_vals)),
        "lo": float(np.quantile(driver_vals, 0.1)),
        "hi": float(np.quantile(driver_vals, 0.9)),
        "frac_collapsed": float(collapsed.mean()),
        "k": k,
    }
