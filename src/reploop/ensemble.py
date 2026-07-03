"""Single-realisation ``simulate`` and vectorised Monte-Carlo ``ensemble`` (spec §2/§4).

Ensembles are batched over noise seeds with ``jax.vmap`` (no Python loop over
seeds). A run is deterministic given ``(config, seed)``: the seed maps to a JAX
PRNG key, so re-running reproduces the trajectory bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .model import State, build_params, make_b0_schedule, make_R_schedule
from .solvers import integrate
from .substitution import monitored_aggregate


@dataclass
class Result:
    t: np.ndarray  # (T,)
    R_t: np.ndarray  # (T, N)
    y: np.ndarray  # (T, N) carrier
    x: np.ndarray  # (T, N) domestic output
    M: np.ndarray  # (T, N) substitution flow
    O: np.ndarray  # (T, N) monitored aggregate per loop
    O_agg: np.ndarray  # (T,) economy-wide monitored aggregate
    y_star: np.ndarray  # (N,)
    seed: int
    config: dict


@dataclass
class EnsembleResult:
    t: np.ndarray  # (T,)
    R_t: np.ndarray  # (T, N)
    y: np.ndarray  # (S, T, N)
    x: np.ndarray  # (S, T, N)
    O: np.ndarray  # (S, T, N)
    O_agg: np.ndarray  # (S, T)
    y_star: np.ndarray  # (N,)
    seeds: np.ndarray  # (S,)
    config: dict

    def median_quantiles(self, q=(0.1, 0.9)):
        """Return (median, lo, hi) of O_agg across the ensemble axis."""
        med = np.median(self.O_agg, axis=0)
        lo = np.quantile(self.O_agg, q[0], axis=0)
        hi = np.quantile(self.O_agg, q[1], axis=0)
        return med, lo, hi


def _time_grid(config: dict):
    dt = float(config["solver"]["dt"])
    t_end = float(config["run"]["t_end"])
    n_steps = int(round(t_end / dt))
    t = np.arange(n_steps) * dt
    return t, dt, n_steps


def _init_state(config: dict, params, n_loops: int) -> State:
    init = config.get("init", {}) or {}
    y0 = init.get("y0")
    x0 = init.get("x0")
    y_star = np.asarray(params.y_star)
    y0 = y_star.copy() if y0 is None else np.broadcast_to(float(y0), (n_loops,)).copy()
    x0 = y0.copy() if x0 is None else np.broadcast_to(float(x0), (n_loops,)).copy()
    return State(y=jnp.asarray(y0), x=jnp.asarray(x0))


def _o_target(config: dict, params, n_loops: int) -> np.ndarray:
    """Substitution target = living-branch value of x (= living y*) unless overridden."""
    ot = config.get("substitution", {}).get("O_target")
    if ot is None:
        return np.asarray(params.y_star)
    return np.broadcast_to(np.asarray(ot, dtype=float), (n_loops,)).copy()


def _noise_on(config: dict, params) -> bool:
    return bool(config.get("run", {}).get("stochastic", True)) and params.sigma_y > 0.0


def simulate(config: dict, seed: int = 0) -> Result:
    """Integrate one realisation; deterministic given (config, seed)."""
    params, n_loops = build_params(config)
    t, dt, n_steps = _time_grid(config)
    control = config.get("control", {})
    R_t = make_R_schedule(control, t, n_loops)
    b0_t = make_b0_schedule(control, t, params.b0)
    state0 = _init_state(config, params, n_loops)
    method = config["solver"].get("method", "euler_maruyama")
    imex = bool(config["solver"].get("imex", True))

    if _noise_on(config, params):
        Z = jax.random.normal(jax.random.PRNGKey(int(seed)), (n_steps, n_loops))
    else:
        Z = jnp.zeros((n_steps, n_loops))

    traj = integrate(state0, jnp.asarray(R_t), jnp.asarray(b0_t), Z, dt, params,
                     method=method, imex=imex)
    x = np.asarray(traj.x)
    O_target = _o_target(config, params, n_loops)
    sub = monitored_aggregate(x, config, O_target, dt)
    return Result(
        t=t,
        R_t=R_t,
        y=np.asarray(traj.y),
        x=x,
        M=sub["M"],
        O=sub["O"],
        O_agg=sub["O_agg"],
        y_star=np.asarray(params.y_star),
        seed=int(seed),
        config=config,
    )


def ensemble(config: dict, seeds) -> EnsembleResult:
    """Vectorised Monte Carlo over ``seeds`` (int iterable). Batched with vmap."""
    seeds = np.asarray(list(seeds), dtype=np.int64)
    params, n_loops = build_params(config)
    t, dt, n_steps = _time_grid(config)
    control = config.get("control", {})
    R_t = jnp.asarray(make_R_schedule(control, t, n_loops))
    b0_t = jnp.asarray(make_b0_schedule(control, t, params.b0))
    state0 = _init_state(config, params, n_loops)
    method = config["solver"].get("method", "euler_maruyama")
    imex = bool(config["solver"].get("imex", True))
    noisy = _noise_on(config, params)

    keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])

    @jax.jit
    def run_all(keys):
        def one(key):
            if noisy:
                Z = jax.random.normal(key, (n_steps, n_loops))
            else:
                Z = jnp.zeros((n_steps, n_loops))
            return integrate(state0, R_t, b0_t, Z, dt, params, method=method, imex=imex)

        return jax.vmap(one)(keys)

    trajs = run_all(keys)
    x = np.asarray(trajs.x)  # (S, T, N)
    O_target = _o_target(config, params, n_loops)
    sub = monitored_aggregate(x, config, O_target, dt)
    return EnsembleResult(
        t=t,
        R_t=np.asarray(R_t),
        y=np.asarray(trajs.y),
        x=x,
        O=sub["O"],
        O_agg=sub["O_agg"],
        y_star=np.asarray(params.y_star),
        seeds=seeds,
        config=config,
    )
