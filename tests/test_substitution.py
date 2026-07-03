"""Substitution property: O stays near target while the carrier collapses; off => O==x."""

import numpy as np

from reploop.substitution import monitored_aggregate, substitution_flow


def test_gap_filling_props_O_to_target():
    x = np.array([[0.2], [0.5], [1.0]])  # (T=3, N=1) domestic output well below target
    O_target = np.array([1.0])
    cfg = {"substitution": {"enabled": True, "M_max": 1e6, "tau_M": 0.0}}
    out = monitored_aggregate(x, cfg, O_target, dt=0.01)
    # O clamped up to target where x < target
    assert np.allclose(out["O"][:, 0], np.maximum(x[:, 0], O_target[0]))


def test_substitution_off_makes_O_equal_x():
    x = np.array([[0.2], [0.5], [1.0]])
    O_target = np.array([1.0])
    cfg = {"substitution": {"enabled": False}}
    out = monitored_aggregate(x, cfg, O_target, dt=0.01)
    assert np.allclose(out["O"], x)
    assert np.allclose(out["M"], 0.0)


def test_M_respects_cap():
    x = np.zeros((1, 1))
    m = substitution_flow(x, np.array([5.0]), M_max=2.0, enabled=True)
    assert np.isclose(m[0, 0], 2.0)


def test_lowpass_smooths_but_preserves_level():
    from reploop.substitution import lowpass

    step = np.ones((100, 1))
    step[:10] = 0.0
    out = lowpass(step, dt=0.1, tau_M=1.0, axis=0)
    assert out[-1, 0] > 0.9  # settles to the input level
    assert out[15, 0] < step[15, 0]  # lags the jump
