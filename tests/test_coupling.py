"""Coupling-matrix builders and topologies."""

import numpy as np

from reploop.coupling import (
    DEFAULT_LOOP_NAMES,
    all_to_all,
    build_coupling,
    chain,
    default_four,
    edu_not_central,
)

EDU = DEFAULT_LOOP_NAMES.index("education")


def test_default_four_education_highest_out_degree():
    C = default_four(0.3, 0.1)
    out_degree = C.sum(axis=0)  # column j = how much loop j pushes others
    assert np.argmax(out_degree) == EDU
    assert np.allclose(np.diag(C), 0.0)
    for i in range(4):
        if i != EDU:
            assert C[i, EDU] == 0.3  # education seeds every other loop


def test_default_four_peer_symmetry():
    C = default_four(0.3, 0.1)
    peers = [i for i in range(4) if i != EDU]
    for i in peers:
        for j in peers:
            if i != j:
                assert C[i, j] == 0.1


def test_all_to_all_symmetric_zero_diagonal():
    C = all_to_all(0.2, 4)
    assert np.allclose(C, C.T)
    assert np.allclose(np.diag(C), 0.0)
    assert C[0, 1] == 0.2


def test_chain_is_nearest_neighbour():
    C = chain(0.2, 4)
    assert C[0, 1] == 0.2 and C[1, 0] == 0.2
    assert C[0, 2] == 0.0
    assert np.allclose(np.diag(C), 0.0)


def test_edu_not_central_moves_seed_off_education():
    C = edu_not_central(0.3, 0.1)
    out_degree = C.sum(axis=0)
    people = DEFAULT_LOOP_NAMES.index("people")
    assert np.argmax(out_degree) == people  # people is now the seed node
    assert out_degree[EDU] < out_degree[people]  # education demoted


def test_build_coupling_dispatch():
    assert build_coupling({"topology": "single"}).shape == (1, 1)
    assert build_coupling({"topology": "default4"}).shape == (4, 4)
    assert build_coupling({"topology": "all_to_all", "n": 4}).shape == (4, 4)
    assert build_coupling({"topology": "chain", "n": 4}).shape == (4, 4)
    assert build_coupling({"topology": "edu_not_central"}).shape == (4, 4)
