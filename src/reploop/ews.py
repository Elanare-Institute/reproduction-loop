"""Early-warning statistics for critical slowing down (spec §2).

Matches the EWS literature (Dakos et al.): on a time series, detrend, then over a
rolling window compute **variance** and **lag-1 autocorrelation**; summarise the
pre-transition trend of each indicator by **Kendall's tau**, with a
surrogate-based p-value (AR(1) or phase-randomised surrogates). Applied
separately to y, x, O — expected: significant positive tau for y and x,
non-significant (or negative) for O.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau


# --------------------------------------------------------------------------- #
# Detrending
# --------------------------------------------------------------------------- #
def detrend(series: np.ndarray, method: str = "gaussian", bandwidth: float | None = None):
    """Return the residual after removing a slow trend.

    ``gaussian``: subtract a Gaussian-kernel smooth (sigma=bandwidth samples).
    ``first_diff``: first difference (length shrinks by 1). ``none``: identity.
    """
    series = np.asarray(series, dtype=float)
    if method == "none":
        return series
    if method == "first_diff":
        return np.diff(series)
    if method == "gaussian":
        if bandwidth is None:
            bandwidth = max(1.0, len(series) / 20.0)
        trend = gaussian_filter1d(series, sigma=float(bandwidth), mode="nearest")
        return series - trend
    raise ValueError(f"unknown detrend method: {method!r}")


# --------------------------------------------------------------------------- #
# Indicators
# --------------------------------------------------------------------------- #
def lag1_autocorr(w: np.ndarray) -> float:
    """Lag-1 autocorrelation (AR(1) coefficient) of a window via the standard estimator."""
    w = np.asarray(w, dtype=float)
    w = w - w.mean()
    den = np.sum(w * w)
    if den <= 0:
        return 0.0
    return float(np.sum(w[:-1] * w[1:]) / den)


def _rolling(x: np.ndarray, window: int, step: int, indicators):
    n = len(x)
    if window > n:
        raise ValueError(f"window {window} exceeds series length {n}")
    starts = range(0, n - window + 1, step)
    centers, out = [], {k: [] for k in indicators}
    for s in starts:
        w = x[s : s + window]
        centers.append(s + window / 2.0)
        if "variance" in indicators:
            out["variance"].append(float(np.var(w)))
        if "ac1" in indicators:
            out["ac1"].append(lag1_autocorr(w))
    centers = np.asarray(centers)
    for k in indicators:
        out[k] = np.asarray(out[k])
    return centers, out


# --------------------------------------------------------------------------- #
# Surrogates
# --------------------------------------------------------------------------- #
def ar1_surrogate(resid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """AR(1) surrogate preserving the lag-1 autocorrelation and variance."""
    resid = np.asarray(resid, dtype=float)
    r = lag1_autocorr(resid)
    sd = np.std(resid)
    innov_sd = sd * np.sqrt(max(1e-12, 1.0 - r * r))
    n = len(resid)
    s = np.empty(n)
    s[0] = rng.normal(0.0, sd)
    for t in range(1, n):
        s[t] = r * s[t - 1] + rng.normal(0.0, innov_sd)
    return s


def phase_surrogate(resid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Phase-randomised (FT) surrogate preserving the power spectrum."""
    resid = np.asarray(resid, dtype=float)
    F = np.fft.rfft(resid)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=F.shape)
    phases[0] = 0.0
    if len(resid) % 2 == 0:
        phases[-1] = 0.0
    surr = np.fft.irfft(np.abs(F) * np.exp(1j * phases), n=len(resid))
    return surr


_SURROGATES = {"ar1": ar1_surrogate, "phase": phase_surrogate}


def _surrogate_p(resid, window, step, indicator, tau_obs, n_surrogates, kind, rng):
    """One-sided p-value: fraction of surrogate Kendall taus >= observed (positive trend)."""
    gen = _SURROGATES[kind]
    count = 0
    for _ in range(n_surrogates):
        surr = gen(resid, rng)
        centers, ind = _rolling(surr, window, step, (indicator,))
        tau_s, _ = kendalltau(centers, ind[indicator])
        if np.isnan(tau_s):
            continue
        if tau_s >= tau_obs:
            count += 1
    return (count + 1) / (n_surrogates + 1)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def compute_ews(
    series: np.ndarray,
    window: int,
    step: int = 1,
    detrend_method: str = "gaussian",
    bandwidth: float | None = None,
    indicators=("variance", "ac1"),
    n_surrogates: int = 500,
    surrogate: str = "ar1",
    seed: int = 0,
) -> dict:
    """Compute rolling EWS indicators and their Kendall-tau trend + surrogate p.

    Returns ``{"centers": ndarray, "<indicator>": {"values": ndarray,
    "kendall_tau": float, "p_value": float}}`` for each indicator.
    """
    resid = detrend(series, detrend_method, bandwidth)
    centers, ind = _rolling(resid, window, step, tuple(indicators))
    rng = np.random.default_rng(seed)
    result = {"centers": centers}
    for name in indicators:
        tau, _ = kendalltau(centers, ind[name])
        tau = 0.0 if np.isnan(tau) else float(tau)
        p = _surrogate_p(resid, window, step, name, tau, n_surrogates, surrogate, rng)
        result[name] = {"values": ind[name], "kendall_tau": tau, "p_value": float(p)}
    return result
