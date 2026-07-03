"""SDE / ODE integrators (spec §2).

Baseline **Euler–Maruyama**; **stochastic Heun** for accuracy checks; an **IMEX**
split that solves the fast activity ``x`` semi-implicitly to absorb the
epsilon-stiffness (``eps << 1``); and a **deterministic** mode (sigma=0) for
relaxation / diagnostics. All steppers are pure functions of the packed
``State`` and are composed under ``jax.lax.scan`` so a whole trajectory jits, and
the integrator ``vmap``s cleanly over noise realisations (see ``ensemble.py``).

The fast update, for both explicit and IMEX variants, uses the *updated* y so the
activity tracks the freshly advanced carrier. IMEX form (unconditionally stable
in x):

    x_{n+1} = (x_n + (dt/eps) y_{n+1}) / (1 + dt/eps).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .model import ModelParams, State, diffusion, drift


def em_step_imex(state: State, R, b0, z, dt: float, g: float, params: ModelParams) -> State:
    """Euler–Maruyama on y (additive noise) + semi-implicit IMEX update of x."""
    d = drift(state, R, params, b0=b0)
    y_new = state.y + d.y * dt + g * jnp.sqrt(dt) * z
    ratio = dt / params.eps
    x_new = (state.x + ratio * y_new) / (1.0 + ratio)
    return State(y=y_new, x=x_new)


def em_step_explicit(state: State, R, b0, z, dt: float, g: float, params: ModelParams) -> State:
    """Fully explicit Euler–Maruyama (needs dt < 2*eps for x-stability)."""
    d = drift(state, R, params, b0=b0)
    y_new = state.y + d.y * dt + g * jnp.sqrt(dt) * z
    x_new = state.x + d.x * dt
    return State(y=y_new, x=x_new)


def heun_step(state: State, R, b0, z, dt: float, g: float, params: ModelParams) -> State:
    """Stochastic Heun (predictor–corrector). Additive noise => Ito=Stratonovich,
    so the same Wiener increment is reused in predictor and corrector."""
    dW = jnp.sqrt(dt) * z
    d1 = drift(state, R, params, b0=b0)
    pred = State(y=state.y + d1.y * dt + g * dW, x=state.x + d1.x * dt)
    d2 = drift(pred, R, params, b0=b0)
    y_new = state.y + 0.5 * (d1.y + d2.y) * dt + g * dW
    x_new = state.x + 0.5 * (d1.x + d2.x) * dt
    return State(y=y_new, x=x_new)


_STEPPERS = {
    "euler_maruyama": em_step_imex,
    "euler_maruyama_explicit": em_step_explicit,
    "heun": heun_step,
}


def integrate(
    state0: State,
    R_t: jnp.ndarray,
    b0_t: jnp.ndarray,
    Z: jnp.ndarray,
    dt: float,
    params: ModelParams,
    method: str = "euler_maruyama",
    imex: bool = True,
) -> State:
    """Integrate one realisation. Returns the trajectory ``State`` with y, x of
    shape (n_steps, N).

    ``R_t`` is (n_steps, N); ``b0_t`` is (n_steps,) baseline-bias per step;
    ``Z`` is (n_steps, N) standard-normal draws (pass zeros for the deterministic
    mode). ``method`` selects the stepper; ``imex`` only affects the
    euler_maruyama family.
    """
    if method == "euler_maruyama" and not imex:
        step = em_step_explicit
    else:
        step = _STEPPERS[method]
    g = diffusion(params)

    def scan_fn(state, inp):
        R, b0, z = inp
        new = step(state, R, b0, z, dt, g, params)
        return new, new

    _, traj = lax.scan(scan_fn, state0, (R_t, b0_t, Z))
    return traj


# Jitted variant with method/imex as static args (used by ensemble.py).
integrate_jit = jax.jit(integrate, static_argnames=("dt", "method", "imex"))
