"""Equilibria, stability, and fold detection for the cusp carrier (spec §2).

For an isolated loop the slow nullcline is the cubic

    y^3 + a y + b = 0,   a = -alpha (R - R_c),   b = b0

solved via companion-matrix roots (``numpy.roots``). Stability is set by the
curvature V''(y) = 3 y^2 + a > 0. Folds are saddle-node points where a stable and
the unstable branch merge; equivalently the cubic discriminant

    Delta(a, b) = 4 a^3 + 27 b^2 = 0.

Branch tracing follows the living branch on a **descending** R-sweep (giving the
maintain fold R_minus) and the hollow branch on an **ascending** sweep (giving
the restart fold R_plus). Per the project's R1 decision, the literal model has a
single fold: the hollow branch persists for all R, so R_plus is absent and the
collapse is irreversible (see MODEL.md / the r1-irreversible-collapse note).
"""

from __future__ import annotations

import numpy as np


def equilibria(a: float, b: float, tol: float = 1e-9) -> np.ndarray:
    """Real roots of y^3 + a y + b = 0, ascending."""
    roots = np.roots([1.0, 0.0, a, b])
    real = roots[np.abs(roots.imag) < tol].real
    return np.sort(real)


def is_stable(y: np.ndarray | float, a: float) -> np.ndarray | bool:
    """Stable iff V''(y) = 3 y^2 + a > 0."""
    return (3.0 * np.asarray(y) ** 2 + a) > 0.0


def discriminant(a: float, b: float) -> float:
    """Cubic discriminant 4 a^3 + 27 b^2. Zero at a fold; <0 => three real roots."""
    return 4.0 * a**3 + 27.0 * b**2


def living_root(a: float, b: float) -> float | None:
    """Upper stable well (living branch), or None when the loop is monostable.

    The living branch is only defined in the bistable regime (two stable
    equilibria). Past the fold a single well remains — that is the hollow branch,
    not a living one — so this returns None there.
    """
    eq = equilibria(a, b)
    stable = eq[is_stable(eq, a)]
    if stable.size < 2:
        return None
    return float(stable.max())


def hollow_root(a: float, b: float) -> float | None:
    """Most-negative stable equilibrium (hollow branch), or None."""
    eq = equilibria(a, b)
    stable = eq[is_stable(eq, a)]
    return float(stable.min()) if stable.size else None


def barrier_root(a: float, b: float) -> float | None:
    """Unstable middle equilibrium (the potential barrier between the wells).

    Present only in the bistable regime (three real roots). Returns the unstable
    root (V''<0), or None when monostable. E6 reseeding must push y across this.
    """
    eq = equilibria(a, b)
    if eq.size < 3:
        return None
    unstable = eq[~is_stable(eq, a)]
    return float(unstable[0]) if unstable.size else None


def analytic_fold_a(b0: float) -> float:
    """Splitting value a_c at the single saddle-node for fixed bias b0>0."""
    return -((27.0 * b0**2 / 4.0) ** (1.0 / 3.0))


def bias_fold_b0(a: float) -> float:
    """Baseline-bias fold b_c at fixed splitting a<0 (E3 b0-driver reference).

    The living well is annihilated as b0 rises through b_c = sqrt(-4 a^3 / 27).
    Requires a<0 (bistable regime); returns 0 otherwise.
    """
    if a >= 0:
        return 0.0
    return float(np.sqrt(-4.0 * a**3 / 27.0))


def _a_of_R(R, alpha, R_c):
    return -alpha * (R - R_c)


def _trace_branch(R_seq, seed_y, alpha, R_c, b0, jump_tol=0.5):
    """Follow a stable equilibrium along R_seq by nearest-root continuation.

    Returns (R_values, y_values, fold_R): the tracked branch until it vanishes,
    and the R at which it folded (midpoint of the bracketing step), or None if it
    survived the whole sweep.
    """
    Rs, ys = [], []
    prev_y = seed_y
    prev_R = None
    for R in R_seq:
        a = _a_of_R(R, alpha, R_c)
        eq = equilibria(a, b0)
        stable = eq[is_stable(eq, a)]
        if stable.size == 0:
            return np.array(Rs), np.array(ys), (0.5 * (prev_R + R) if prev_R is not None else R)
        nearest = stable[np.argmin(np.abs(stable - prev_y))]
        if abs(nearest - prev_y) > jump_tol and prev_R is not None:
            # tracked well disappeared; the nearest stable root is the other branch
            return np.array(Rs), np.array(ys), 0.5 * (prev_R + R)
        Rs.append(R)
        ys.append(nearest)
        prev_y, prev_R = nearest, R
    return np.array(Rs), np.array(ys), None


def find_folds(params: dict, R_grid: np.ndarray) -> dict:
    """Locate folds by tracing branches along an R-sweep.

    ``params`` needs ``alpha``, ``R_c``, ``b0``. ``R_grid`` is ascending. Returns
    ``R_minus`` (living->hollow, descending sweep), ``R_plus`` (hollow->living,
    ascending sweep; None if the hollow branch never folds => irreversible),
    ``hysteresis_width`` (None if R_plus is None), the analytic single-loop fold
    ``R_minus_analytic``, and per-R ``branches`` for plotting.
    """
    alpha, R_c, b0 = params["alpha"], params["R_c"], params["b0"]
    R_grid = np.asarray(R_grid, dtype=float)
    R_asc = np.sort(R_grid)
    R_desc = R_asc[::-1]

    # Seeds: living root at the top R, hollow root at the bottom R.
    a_top = _a_of_R(R_asc[-1], alpha, R_c)
    a_bot = _a_of_R(R_asc[0], alpha, R_c)
    seed_living = living_root(a_top, b0)
    seed_hollow = hollow_root(a_bot, b0)
    if seed_living is None:
        raise ValueError("no living branch at the top of R_grid; raise R range")

    _, _, R_minus = _trace_branch(R_desc, seed_living, alpha, R_c, b0)
    _, _, R_plus = _trace_branch(R_asc, seed_hollow, alpha, R_c, b0)

    # Full branches for plotting (NaN where a branch is absent).
    living_y = np.full_like(R_asc, np.nan)
    hollow_y = np.full_like(R_asc, np.nan)
    for k, R in enumerate(R_asc):
        a = _a_of_R(R, alpha, R_c)
        living_y[k] = living_root(a, b0) if living_root(a, b0) is not None else np.nan
        hollow_y[k] = hollow_root(a, b0) if hollow_root(a, b0) is not None else np.nan

    a_c = analytic_fold_a(b0)
    R_minus_analytic = R_c - a_c / alpha

    width = None if (R_plus is None or R_minus is None) else (R_plus - R_minus)
    return {
        "R_minus": R_minus,
        "R_plus": R_plus,
        "hysteresis_width": width,
        "R_minus_analytic": float(R_minus_analytic),
        "irreversible": R_plus is None,
        "branches": {"R": R_asc, "living_y": living_y, "hollow_y": hollow_y},
    }
