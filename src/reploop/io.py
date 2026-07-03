"""Config loading, results persistence, run hashing, and logging (spec §4/§5).

Every run is reproducible from ``(config, seed, commit)``. This module owns the
config-merge logic (base.yaml + per-experiment overrides + optional ``--fast``
overrides), stamps outputs with the resolved config / git commit / seed, and
writes raw arrays (.npz), processed stats (.json/.csv), and figures under
``results/<experiment>/<hash>/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
CONFIGS_ROOT = REPO_ROOT / "configs"

_LOG_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a single stream logger for the package (idempotent)."""
    global _LOG_CONFIGURED
    logger = logging.getLogger("reploop")
    if not _LOG_CONFIGURED:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
        _LOG_CONFIGURED = True
    return logger


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = dict(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        # try as-given, then relative to configs/
        cand = REPO_ROOT / p
        if cand.exists():
            return cand
        cand = CONFIGS_ROOT / p
        if cand.exists():
            return cand
    return p


def load_config(path: str | Path, fast: bool = False) -> dict:
    """Load a config, following an optional ``extends:`` chain and applying the
    ``fast_overrides:`` block when ``fast=True``.

    Resolution order (later wins): the ``extends`` parent, this file's body, then
    (if ``fast``) this file's ``fast_overrides``. Returns the fully resolved dict
    with the ``extends``/``fast_overrides`` keys stripped.
    """
    p = _resolve_path(path)
    with open(p, "r") as fh:
        raw = yaml.safe_load(fh) or {}

    parent = raw.pop("extends", None)
    fast_overrides = raw.pop("fast_overrides", {}) or {}

    if parent is not None:
        parent_path = _resolve_path(parent)
        if not parent_path.is_absolute() and not parent_path.exists():
            parent_path = p.parent / parent
        config = load_config(parent_path, fast=fast)
    else:
        config = {}

    config = deep_merge(config, raw)
    if fast and fast_overrides:
        config = deep_merge(config, fast_overrides)
    return config


def git_commit() -> str:
    """Return the current git commit hash, or 'nogit' if unavailable/dirty-unknown."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        commit = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 - git may be absent in some envs
        return "nogit"


def _canonical(obj: Any) -> Any:
    """JSON-canonicalise a config for stable hashing (sorted, no numpy types)."""
    if isinstance(obj, dict):
        return {k: _canonical(obj[k]) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def run_hash(config: dict, extra: Any = None, length: int = 12) -> str:
    """Short deterministic hash of the resolved config (+ optional extra, e.g. seed)."""
    payload = {"config": _canonical(config), "extra": _canonical(extra)}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


def results_dir(experiment: str, config: dict, extra: Any = None) -> Path:
    """Create and return ``results/<experiment>/<hash>/``."""
    d = RESULTS_ROOT / experiment / run_hash(config, extra)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_meta(out_dir: Path, config: dict, seed: Any = None, **extra: Any) -> Path:
    """Write the reproducibility stamp: resolved config + git commit + seed."""
    meta = {
        "resolved_config": _canonical(config),
        "git_commit": git_commit(),
        "seed": _canonical(seed),
        "reploop_version": __import__("reploop").__version__,
        **{k: _canonical(v) for k, v in extra.items()},
    }
    path = out_dir / "meta.json"
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2)
    return path


def save_arrays(out_dir: Path, name: str = "arrays", **arrays: np.ndarray) -> Path:
    """Save raw arrays to a compressed .npz."""
    path = out_dir / f"{name}.npz"
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return path


def save_stats(out_dir: Path, stats: dict, name: str = "stats") -> Path:
    """Save processed statistics as JSON."""
    path = out_dir / f"{name}.json"
    with open(path, "w") as fh:
        json.dump(_canonical(stats), fh, indent=2)
    return path


def save_table(out_dir: Path, rows: list[dict], name: str = "table") -> Path:
    """Save a list-of-dicts table as CSV via pandas."""
    import pandas as pd

    path = out_dir / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
