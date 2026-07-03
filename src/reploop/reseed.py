"""Reseeding and restart-cost mechanics (spec Pass-2 E6).

Under the irreversible model, restoring R does not recover a hollow loop; recovery
requires injecting carriers across the barrier (reseeding). The restart *cost*
follows the seed-recursion map y_{n+1}=R y_n from a small seed y0: the transit
time to a target scales as t* ∝ ln(y*/y0), so gain R and seed y0 are independent
axes — a tiny seed makes restart long even at high gain.
"""

from __future__ import annotations

import numpy as np


def discrete_restart(R: float, y0: float, y_target: float, max_steps: int = 1_000_000) -> float:
    """Steps for y_{n+1}=R y_n to grow from y0 to y_target. inf if it cannot."""
    if R <= 1.0 or y0 <= 0.0 or y_target <= y0:
        return np.inf if y_target > y0 else 0.0
    n = int(np.ceil(np.log(y_target / y0) / np.log(R)))
    return float(min(n, max_steps))


def transit_time(y: np.ndarray, t: np.ndarray, y_target: float) -> float:
    """First time a trajectory reaches y_target (NaN if never)."""
    y = np.asarray(y).ravel()
    hit = np.where(y >= y_target)[0]
    return float(t[hit[0]]) if hit.size else np.nan


def fit_restart_cost(y0s: np.ndarray, tstars: np.ndarray, y_target: float) -> dict:
    """Fit t* against x = ln(y_target / y0). Confirms the log-transit scaling.

    Returns the fitted slope/intercept, R^2, and the abscissa/ordinate used, so a
    caller can compare the slope to the theoretical 1/ln(R) (discrete) or
    1/(R-1) (continuous).
    """
    y0s = np.asarray(y0s, dtype=float)
    tstars = np.asarray(tstars, dtype=float)
    good = np.isfinite(tstars) & (y0s > 0)
    x = np.log(y_target / y0s[good])
    y = tstars[good]
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "x_log_ratio": x.tolist(),
        "tstar": y.tolist(),
    }
