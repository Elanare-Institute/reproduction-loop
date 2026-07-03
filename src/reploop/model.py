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


def bias_b(y, params: ModelParams, b0=None):
    """b_i = b0 + sum_j C_ij max(0, y*_j - y_j).

    ``b0`` overrides the constant ``params.b0`` when given (a scalar or per-loop
    array) — this is how the E3 b0-ramp driver enters.
    """
    base = params.b0 if b0 is None else b0
    deficit = jnp.maximum(0.0, params.y_star - y)  # (N,)
    return base + params.C @ deficit


# --------------------------------------------------------------------------- #
# Drift / diffusion
# --------------------------------------------------------------------------- #
def drift(state: State, R, params: ModelParams, b0=None) -> State:
    """Deterministic RHS of the coupled system. Returns dState(dy, dx).

    ``b0`` optionally overrides the baseline bias (per time step) for the
    E3 baseline-bias driver.
    """
    a = splitting_a(R, params)
    b = bias_b(state.y, params, b0=b0)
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

    elif sched == "step_release":
        # sever at t0 (R_high -> R_low), then relax at t1 (-> R_restore). Used for
        # the ratchet / point-of-no-return / E6-A tests: does restoring R recover?
        R_high = float(control_cfg["R_high"])
        R_low = float(control_cfg["R_low"])
        R_restore = float(control_cfg.get("R_restore", R_high))
        t0 = float(control_cfg["t0"])
        t1 = float(control_cfg["t1"])
        series = np.where(t < t0, R_high, np.where(t < t1, R_low, R_restore))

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


def make_b0_schedule(control_cfg: dict, t: np.ndarray, b0_default: float) -> np.ndarray:
    """Build b0(t) of shape (n_steps,) — the E3 baseline-bias driver (spec E3).

    ``control.b0`` block: ``schedule`` in {constant, ramp, step}. A rising b0
    tilts every loop toward the hollow branch uniformly. Absent block => constant
    ``b0_default``.
    """
    b0_cfg = control_cfg.get("b0")
    n = t.shape[0]
    if b0_cfg is None:
        return np.full((n,), b0_default)

    sched = b0_cfg.get("schedule", "constant")
    if sched == "constant":
        return np.full((n,), float(b0_cfg.get("value", b0_default)))
    if sched == "ramp":
        start = float(b0_cfg.get("start", b0_default))
        rate = float(b0_cfg["rate"])
        b0_max = float(b0_cfg.get("b0_max", np.inf))
        return np.minimum(start + rate * t, b0_max)
    if sched == "step":
        low = float(b0_cfg.get("low", b0_default))
        high = float(b0_cfg["high"])
        t0 = float(b0_cfg["t0"])
        return np.where(t < t0, low, high)
    raise ValueError(f"unknown control.b0.schedule: {sched!r}")
