"""Experiment entry points. ``run_experiment(config)`` dispatches on
``config['experiment']['name']`` and writes results under
``results/<experiment>/<hash>/``.
"""

from __future__ import annotations

from ..io import load_config, setup_logging


def run_experiment(config: dict) -> dict:
    """Dispatch to the experiment named in ``config['experiment']['name']``."""
    name = config["experiment"]["name"]
    if name == "e1_hysteresis":
        from .e1_hysteresis import run
    elif name == "e2_detection":
        from .e2_detection import run
    elif name == "e3_cascade":
        from .e3 import run
    elif name == "e4_asymmetry":
        from .e4 import run
    elif name == "e5_robustness":
        from .e5 import run
    elif name == "e6_reseeding":
        from .e6 import run
    else:
        raise ValueError(f"unknown experiment: {name!r}")
    return run(config)


def run_from_path(config_path: str, fast: bool = False) -> dict:
    """Load a config file (with optional --fast overrides) and run it."""
    setup_logging()
    config = load_config(config_path, fast=fast)
    return run_experiment(config)
