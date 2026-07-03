"""EWS on synthetic series with known trend; indicator correctness."""

import numpy as np

from reploop.ews import compute_ews, detrend, lag1_autocorr


def test_lag1_autocorr_of_white_noise_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    assert abs(lag1_autocorr(x)) < 0.05


def test_lag1_autocorr_of_ar1_recovers_coefficient():
    rng = np.random.default_rng(1)
    n, r = 50000, 0.7
    x = np.empty(n)
    x[0] = 0.0
    for t in range(1, n):
        x[t] = r * x[t - 1] + rng.normal()
    assert abs(lag1_autocorr(x) - r) < 0.03


def test_rising_variance_gives_positive_significant_tau():
    # variance grows linearly in time => strong positive Kendall tau, small p.
    rng = np.random.default_rng(2)
    n = 4000
    ramp = np.linspace(0.2, 2.0, n)
    x = rng.normal(size=n) * ramp
    out = compute_ews(x, window=300, step=20, detrend_method="none",
                      indicators=("variance",), n_surrogates=200, surrogate="ar1")
    assert out["variance"]["kendall_tau"] > 0.5
    assert out["variance"]["p_value"] < 0.05


def test_stationary_series_gives_nonsignificant_tau():
    rng = np.random.default_rng(3)
    x = rng.normal(size=4000)
    out = compute_ews(x, window=300, step=20, detrend_method="none",
                      indicators=("variance",), n_surrogates=200, surrogate="ar1")
    assert out["variance"]["p_value"] > 0.05


def test_detrend_removes_slow_trend():
    n = 2000
    trend = np.linspace(0, 5, n)
    x = trend + np.sin(np.linspace(0, 50, n))
    resid = detrend(x, "gaussian", bandwidth=50)
    assert abs(np.polyfit(np.arange(n), resid, 1)[0]) < 1e-3
