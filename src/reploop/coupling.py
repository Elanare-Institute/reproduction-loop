"""Coupling matrix builders and topologies (spec §1.3).

C[i, j] = pressure that loop j's carrier deficit exerts on loop i's collapse
bias. A neighbour j falling below its target y*_j raises b_i, pushing loop i
toward its fold. Diagonal is zero. The full matrix is a config input so
alternative topologies can be swept (E5).

Default 4-loop order: [people, food, work, education]; education (index 3) has
the highest out-degree — it seeds the carriers of every other loop.
"""

from __future__ import annotations

import numpy as np

DEFAULT_LOOP_NAMES = ["people", "food", "work", "education"]


def single_loop() -> np.ndarray:
    """1x1 zero coupling — an isolated loop (used by E1/E2)."""
    return np.zeros((1, 1))


def default_four(c_seed: float = 0.30, c_peer: float = 0.10) -> np.ndarray:
    """Default 4-loop topology with education as the highest-out-degree seed node.

    - education -> every other loop:  C[i, education] = c_seed
    - among {people, food, work}:     C[i, j] = c_peer (symmetric, weak)
    - diagonal:                        0
    """
    names = DEFAULT_LOOP_NAMES
    n = len(names)
    edu = names.index("education")
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if j == edu:
                C[i, j] = c_seed
            elif i != edu and j != edu:
                C[i, j] = c_peer
    return C


def all_to_all(c: float = 0.15, n: int = 4) -> np.ndarray:
    """Uniform symmetric coupling among all loops (zero diagonal). E5 control."""
    C = np.full((n, n), c)
    np.fill_diagonal(C, 0.0)
    return C


def chain(c: float = 0.20, n: int = 4) -> np.ndarray:
    """Nearest-neighbour chain (loop j pushes j-1 and j+1), zero diagonal. E5 control."""
    C = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            C[i, i - 1] = c
        if i < n - 1:
            C[i, i + 1] = c
    return C


def edu_not_central(c_seed: float = 0.30, c_peer: float = 0.10) -> np.ndarray:
    """default4 with the seed role moved OFF education onto 'people' (index 0).

    A control topology (spec E5): education is now a peer, so its severance should
    NOT trigger the widest cascade — the E4 asymmetry must weaken.
    """
    names = DEFAULT_LOOP_NAMES
    n = len(names)
    seed_node = names.index("people")
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if j == seed_node:
                C[i, j] = c_seed
            elif i != seed_node and j != seed_node:
                C[i, j] = c_peer
    return C


def build_coupling(cfg: dict) -> np.ndarray:
    """Build the coupling matrix from a config's ``coupling`` block.

    Keys: ``topology`` in {single, default4, all_to_all, chain, edu_not_central,
    custom}; ``c_seed``, ``c_peer`` for default4/edu_not_central; ``c`` for
    all_to_all/chain; ``matrix`` (explicit NxN nested list) for custom.
    """
    topo = cfg.get("topology", "single")
    if topo == "single":
        return single_loop()
    if topo == "default4":
        return default_four(cfg.get("c_seed", 0.30), cfg.get("c_peer", 0.10))
    if topo == "all_to_all":
        return all_to_all(cfg.get("c", 0.15), cfg.get("n", 4))
    if topo == "chain":
        return chain(cfg.get("c", 0.20), cfg.get("n", 4))
    if topo == "edu_not_central":
        return edu_not_central(cfg.get("c_seed", 0.30), cfg.get("c_peer", 0.10))
    if topo == "custom":
        mat = cfg.get("matrix")
        if mat is None:
            raise ValueError("coupling.topology=custom requires coupling.matrix")
        C = np.asarray(mat, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            raise ValueError(f"coupling.matrix must be square, got {C.shape}")
        np.fill_diagonal(C, 0.0)
        return C
    raise ValueError(f"unknown coupling.topology: {topo!r}")
