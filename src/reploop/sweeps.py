"""Parameter sweeps for robustness (spec Pass-2 E5).

Grid / Latin-hypercube over the parameters that matter, parallelised across points
with joblib (vmap handles the seed ensemble *within* a point). ``eval_fn`` is
supplied by the experiment and returns per-point pass flags + metrics.
"""

from __future__ import annotations

import itertools

import numpy as np
from joblib import Parallel, delayed


def grid(space: dict) -> list[dict]:
    """Full factorial grid. ``space`` maps a name to a list of values."""
    keys = list(space)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(space[k] for k in keys))]


def latin_hypercube(space: dict, n: int, seed: int = 0) -> list[dict]:
    """Latin-hypercube sample of ``n`` points. ``space`` maps name -> (lo, hi)."""
    rng = np.random.default_rng(seed)
    keys = list(space)
    d = len(keys)
    cuts = np.linspace(0.0, 1.0, n + 1)
    pts = np.empty((n, d))
    for j in range(d):
        u = rng.uniform(size=n)
        samples = cuts[:-1] + u * (cuts[1:] - cuts[:-1])
        pts[:, j] = rng.permutation(samples)
    out = []
    for i in range(n):
        row = {}
        for j, k in enumerate(keys):
            lo, hi = space[k]
            row[k] = float(lo + pts[i, j] * (hi - lo))
        out.append(row)
    return out


def run_grid(points: list[dict], eval_fn, n_jobs: int = -1) -> list[dict]:
    """Evaluate ``eval_fn(point)`` over all points in parallel (loky backend).

    Each result dict is augmented with its originating ``point``.
    """
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(eval_fn)(p) for p in points
    )
    return [{"point": p, **(r or {})} for p, r in zip(points, results)]
