"""Coupled fast-slow cusp model — drift, diffusion, potential (spec §1).

Per loop i:

    slow carrier   tau_i dy_i/dt = -(y_i^3 + a_i y_i + b_i) + sigma_y xi_i(t)
    fast activity  eps   dx_i/dt =  y_i - x_i

with the cusp potential V(y) = 1/4 y^4 + 1/2 a y^2 + b y (so V'(y)=y^3+a y+b and
the drift on y is -V'(y)/tau). The control enters through the splitting

    a_i = -alpha (R_i - R_c)          (a<0 => bistable living well for R>R_c)

and the coupling/decay bias

    b_i = b0 + sum_j C_ij max(0, y*_j - y_j).

State is packed as a NamedTuple ``State(y, x)`` with y, x of shape (N,) so it is a
JAX pytree usable under ``lax.scan`` / ``vmap``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class ModelParams(NamedTuple):
    tau: float
    eps: float
    alpha: float
    R_c: float
    b0: float
    sigma_y: float
    C: jnp.ndarray  # (N, N) coupling matrix
    y_star: jnp.ndarray  # (N,) living-branch targets for the coupling deficit


class State(NamedTuple):
    y: jnp.ndarray  # (N,) slow carrier stock
    x: jnp.ndarray  # (N,) fast activity / domestic output


# --------------------------------------------------------------------------- #
# Cusp potential (used by fixed-point tests and diagnostics)
# --------------------------------------------------------------------------- #
def potential(y, a, b):
    """Cusp potential V(y) = 1/4 y^4 + 1/2 a y^2 + b y."""
    return 0.25 * y**4 + 0.5 * a * y**2 + b * y


def potential_grad(y, a, b):
    """V'(y) = y^3 + a y + b. The slow drift is -V'(y)/tau."""
    return y**3 + a * y + b


def potential_curvature(y, a):
    """V''(y) = 3 y^2 + a. Stable equilibrium iff V''>0."""
    return 3.0 * y**2 + a


# --------------------------------------------------------------------------- #
# Control -> splitting; carriers -> bias
# --------------------------------------------------------------------------- #
def splitting_a(R, params: ModelParams):
    """a_i = -alpha (R_i - R_c)."""
    return -params.alpha * (R - params.R_c)


def bias_b(y, params: ModelParams):
    """b_i = b0 + sum_j C_ij max(0, y*_j - y_j)."""
    deficit = jnp.maximum(0.0, params.y_star - y)  # (N,)
    return params.b0 + params.C @ deficit


# --------------------------------------------------------------------------- #
# Drift / diffusion
# --------------------------------------------------------------------------- #
def drift(state: State, R, params: ModelParams) -> State:
    """Deterministic RHS of the coupled system. Returns dState(dy, dx)."""
    a = splitting_a(R, params)
    b = bias_b(state.y, params)
    dy = -(state.y**3 + a * state.y + b) / params.tau
    dx = (state.y - state.x) / params.eps
    return State(y=dy, x=dx)


def diffusion(params: ModelParams):
    """Additive noise coefficient on y (SDE form dy = drift dt + g dW).

    From tau dy/dt = -V'(y) + sigma_y xi we get g_y = sigma_y / tau. Noise acts
    on the slow carrier only; the fast activity x is noise-free.
    """
    return params.sigma_y / params.tau


# --------------------------------------------------------------------------- #
# Building params from a config
# --------------------------------------------------------------------------- #
def _reference_R(control_cfg: dict) -> float:
    """Operating R used to compute the living-branch target y*."""
    sched = control_cfg.get("schedule", "constant")
    if sched == "constant":
        return float(control_cfg.get("R", 1.5))
    if sched in ("ramp", "ramp_updown"):
        return float(control_cfg.get("R_start", 1.5))
    if sched == "step":
        return float(control_cfg.get("R_high", 1.5))
    return float(control_cfg.get("R", 1.5))


def compute_y_star(config: dict, n_loops: int) -> np.ndarray:
    """Living-branch fixed point y* per loop at the operating R (b=b0, uncoupled).

    y* is the most-positive real root of y^3 + a y + b0 with a=-alpha(R-R_c).
    Computed, never hardcoded (spec §1.6).
    """
    m = config["model"]
    R_ref = _reference_R(config.get("control", {}))
    a = -m["alpha"] * (R_ref - m["R_c"])
    roots = np.roots([1.0, 0.0, a, m["b0"]])
    real = roots[np.abs(roots.imag) < 1e-9].real
    if real.size == 0:
        raise ValueError(f"no real fixed point at R_ref={R_ref} (a={a}, b0={m['b0']})")
    y_living = float(np.max(real))  # living branch = most positive root
    return np.full((n_loops,), y_living)


def build_params(config: dict) -> tuple[ModelParams, int]:
    """Construct ModelParams (+ n_loops) from a resolved config dict."""
    from .coupling import build_coupling

    m = config["model"]
    C = build_coupling(config.get("coupling", {"topology": "single"}))
    n_loops = C.shape[0]
    if "n_loops" in m and m["n_loops"] != n_loops:
        raise ValueError(
            f"model.n_loops={m['n_loops']} disagrees with coupling matrix N={n_loops}"
        )

    y_star_cfg = m.get("y_star")
    if y_star_cfg is None:
        y_star = compute_y_star(config, n_loops)
    else:
        y_star = np.broadcast_to(np.asarray(y_star_cfg, dtype=float), (n_loops,)).copy()

    params = ModelParams(
        tau=float(m["tau"]),
        eps=float(m["eps"]),
        alpha=float(m["alpha"]),
        R_c=float(m["R_c"]),
        b0=float(m["b0"]),
        sigma_y=float(m["sigma_y"]),
        C=jnp.asarray(C),
        y_star=jnp.asarray(y_star),
    )
    return params, n_loops


# --------------------------------------------------------------------------- #
# Reproduction-ratio schedules (spec §1.5)
# --------------------------------------------------------------------------- #
def make_R_schedule(control_cfg: dict, t: np.ndarray, n_loops: int) -> np.ndarray:
    """Build R(t) of shape (n_steps, n_loops) from a control config.

    Schedules: ``constant``; ``ramp`` (R_start - rate*t); ``ramp_updown``
    (down to R_low then back up — traces the hysteresis loop); ``step``
    (severance: R_high for t<t0 then R_low). ``target_loops`` (list of indices)
    limits a non-constant schedule to specific loops; the rest are held at the
    baseline value.
    """
    sched = control_cfg.get("schedule", "constant")
    n = t.shape[0]

    if sched == "constant":
        R0 = float(control_cfg.get("R", 1.5))
        base = np.full((n, n_loops), R0)
        return base

    if sched == "ramp":
        R_start = float(control_cfg["R_start"])
        rate = float(control_cfg["rate"])
        R_min = float(control_cfg.get("R_min", -np.inf))
        series = np.maximum(R_start - rate * t, R_min)

    elif sched == "ramp_updown":
        R_start = float(control_cfg["R_start"])
        R_low = float(control_cfg["R_low"])
        rate = float(control_cfg["rate"])
        t_turn = (R_start - R_low) / rate
        down = R_start - rate * t
        up = R_low + rate * (t - t_turn)
        series = np.where(t <= t_turn, down, up)
        series = np.clip(series, R_low, R_start)

    elif sched == "step":
        R_high = float(control_cfg["R_high"])
        R_low = float(control_cfg["R_low"])
        t0 = float(control_cfg["t0"])
        series = np.where(t < t0, R_high, R_low)

    else:
        raise ValueError(f"unknown control.schedule: {sched!r}")

    baseline = float(control_cfg.get("R_baseline", control_cfg.get("R_start", 1.5)))
    R = np.full((n, n_loops), baseline)
    target = control_cfg.get("target_loops")
    if target is None:
        target = list(range(n_loops))
    for i in target:
        R[:, i] = series
    return R
