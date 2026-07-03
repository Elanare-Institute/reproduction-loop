"""Substitution and the monitored aggregate O = x + M (spec §1.4).

Substitution (imports / immigration / outsourcing) fills the output gap up to a
target, propping the observable so that O stays near O_target even as the carrier
y and domestic output x collapse. This decoupling is the object of R2: O is a
guaranteed false-negative early-warning instrument.

    M_i(t) = clip(O_target_i - x_i(t), 0, M_max)        # optionally low-passed
    O_i(t) = x_i(t) + M_i(t)
    O_agg(t) = sum_i w_i O_i(t)

With ``substitution.enabled = false`` the gap-filler is switched off (M ≡ 0, so
O ≡ x) — the control run that confirms substitution is the cause of the signal
loss.
"""

from __future__ import annotations

import numpy as np


def substitution_flow(
    x: np.ndarray,
    O_target: np.ndarray,
    M_max: float,
    enabled: bool = True,
) -> np.ndarray:
    """Instantaneous gap-filling M = clip(O_target - x, 0, M_max) (or 0 if off).

    Works elementwise; ``x`` may be any shape broadcastable with ``O_target``.
    """
    if not enabled:
        return np.zeros_like(x)
    return np.clip(O_target - x, 0.0, M_max)


def lowpass(series: np.ndarray, dt: float, tau_M: float, axis: int = 0) -> np.ndarray:
    """First-order low-pass of a time series along ``axis`` with time constant tau_M.

    tau_M dM_f/dt = M - M_f, discretised as an exponential moving average. With
    tau_M <= 0 the input is returned unchanged (instant substitution).
    """
    if tau_M <= 0.0:
        return series
    alpha = dt / (tau_M + dt)  # EMA smoothing factor
    series = np.moveaxis(series, axis, 0)
    out = np.empty_like(series)
    out[0] = series[0]
    for k in range(1, series.shape[0]):
        out[k] = out[k - 1] + alpha * (series[k] - out[k - 1])
    return np.moveaxis(out, 0, axis)


def monitored_aggregate(
    x_traj: np.ndarray,
    config: dict,
    O_target: np.ndarray,
    dt: float,
) -> dict:
    """Compute M, per-loop O, and economy-wide O_agg from an x trajectory.

    Parameters
    ----------
    x_traj : (T, N) or (S, T, N) array of domestic output.
    O_target : (N,) per-loop substitution targets (living-branch x).
    Returns dict with keys ``M``, ``O`` (same shape as x_traj) and ``O_agg``
    (x_traj without its last axis).
    """
    sub = config.get("substitution", {})
    enabled = bool(sub.get("enabled", True))
    M_max = float(sub.get("M_max", 1e6))
    tau_M = float(sub.get("tau_M", 0.0))

    M = substitution_flow(x_traj, O_target, M_max, enabled=enabled)
    if enabled and tau_M > 0.0:
        # time axis is the second-to-last axis (…, T, N)
        M = lowpass(M, dt, tau_M, axis=-2)
    O = x_traj + M

    n_loops = x_traj.shape[-1]
    weights = sub.get("weights")
    if weights is None:
        w = np.full((n_loops,), 1.0 / n_loops)
    else:
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
    O_agg = O @ w  # contracts the loop axis
    return {"M": M, "O": O, "O_agg": O_agg}
