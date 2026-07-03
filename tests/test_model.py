"""Unit tests for the model: drift/diffusion shapes and potential-gradient correctness."""

import jax.numpy as jnp
import numpy as np

from reploop.model import (
    ModelParams,
    State,
    bias_b,
    diffusion,
    drift,
    potential,
    potential_grad,
    splitting_a,
)


def _params(n=3, sigma=0.05):
    return ModelParams(
        tau=1.0, eps=0.02, alpha=2.0, R_c=1.0, b0=0.2, sigma_y=sigma,
        C=jnp.zeros((n, n)), y_star=jnp.ones((n,)),
    )


def test_drift_shapes():
    p = _params(3)
    s = State(y=jnp.array([1.0, 0.5, -0.3]), x=jnp.array([0.9, 0.4, -0.2]))
    d = drift(s, jnp.array([1.5, 1.5, 1.5]), p)
    assert d.y.shape == (3,)
    assert d.x.shape == (3,)


def test_potential_gradient_matches_finite_difference():
    a, b = -1.3, 0.2
    ys = np.linspace(-2, 2, 25)
    h = 1e-6
    for y in ys:
        num = (potential(y + h, a, b) - potential(y - h, a, b)) / (2 * h)
        assert np.isclose(num, potential_grad(y, a, b), atol=1e-5)


def test_drift_is_negative_gradient_over_tau():
    p = _params(1)
    y = jnp.array([0.7])
    a = splitting_a(jnp.array([1.6]), p)
    b = bias_b(y, p)
    d = drift(State(y=y, x=y), jnp.array([1.6]), p)
    expected = -(potential_grad(y, a, b)) / p.tau
    assert np.isclose(float(d.y[0]), float(expected[0]), atol=1e-10)


def test_splitting_sign():
    p = _params(1)
    # R > R_c => a < 0 (bistable); R < R_c => a > 0
    assert float(splitting_a(jnp.array([2.0]), p)[0]) < 0
    assert float(splitting_a(jnp.array([0.5]), p)[0]) > 0


def test_diffusion_is_sigma_over_tau():
    p = _params(1, sigma=0.09)
    assert np.isclose(diffusion(p), 0.09 / 1.0)


def test_coupling_raises_bias_when_neighbour_below_target():
    n = 2
    C = jnp.array([[0.0, 0.5], [0.5, 0.0]])
    p = ModelParams(1.0, 0.02, 2.0, 1.0, 0.2, 0.03, C, jnp.array([1.0, 1.0]))
    # loop 1 healthy at target, loop 2 collapsed below target
    b = bias_b(jnp.array([1.0, 0.0]), p)
    # b_0 (loop0) sees loop1 deficit (1-0)=1 => 0.2 + 0.5*1 = 0.7
    assert np.isclose(float(b[0]), 0.7)
    # b_1 sees loop0 deficit 0 => 0.2
    assert np.isclose(float(b[1]), 0.2)
