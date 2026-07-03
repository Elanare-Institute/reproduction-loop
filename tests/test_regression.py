"""Regression tests: golden E1 fold value and the E2 detection contrast (R2).

These freeze headline numbers so results do not silently drift. E2 assertions are
qualitative (sign/ordering) to stay robust to the small fast-mode surrogate count.
"""

import numpy as np
import pytest

from reploop.io import load_config

CONFIGS = "configs"


def test_e1_fold_golden():
    from reploop.fixedpoints import find_folds

    cfg = load_config(f"{CONFIGS}/e1.yaml")
    m = cfg["model"]
    res = find_folds({"alpha": m["alpha"], "R_c": m["R_c"], "b0": m["b0"]},
                     np.linspace(0.5, 3.0, 600))
    # Golden: analytic maintain fold at default params (b0=0.2, alpha=2, R_c=1).
    assert res["R_minus_analytic"] == pytest.approx(1.3232, abs=1e-3)
    assert res["R_minus"] == pytest.approx(1.3232, abs=0.02)
    assert res["irreversible"] is True


@pytest.mark.slow
def test_e2_detection_contrast_headline():
    from reploop.experiments.e2_detection import run

    cfg = load_config(f"{CONFIGS}/e2.yaml", fast=True)
    summary = run(cfg)
    tau = summary["kendall_tau"]
    # CSD present on the carrier and domestic output ...
    assert tau["y"]["variance"]["tau"] > 0.2
    assert tau["x"]["variance"]["tau"] > 0.2
    # ... but the propped monitored aggregate does not rise like y/x.
    assert tau["O"]["variance"]["tau"] < tau["y"]["variance"]["tau"]
    # switching substitution off restores the signal on O.
    assert summary["control_substitution_off"]["O_variance_tau"] > 0.2


@pytest.mark.slow
def test_e3_cascade_golden():
    from reploop.experiments.e3 import run

    cfg = load_config(f"{CONFIGS}/e3.yaml", fast=True)
    s = run(cfg)
    # coupled system collapses at a milder driver than the single loop ...
    assert s["aggregate_milder_than_single"] is True
    assert s["aggregate_threshold"]["median"] > s["single_loop_threshold"]
    # ... the ratchet holds (no recovery after the driver is restored) ...
    assert s["ratchet"]["all_hollow_after_restore"] is True
    # ... and there is a finite point of no return.
    assert s["point_of_no_return"]["critical_k"] is not None


@pytest.mark.slow
def test_e4_education_widest_golden():
    from reploop.experiments.e4 import run

    cfg = load_config(f"{CONFIGS}/e4.yaml", fast=True)
    s = run(cfg)
    sizes = s["cascade_size"]
    assert s["widest_trigger"] == "education"
    assert sizes["education"] == 4  # collapses the whole network
    assert all(sizes[p] == 1 for p in ("people", "food", "work"))  # peers isolated
