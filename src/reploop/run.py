"""CLI entry point: ``python -m reploop.run --config configs/e2.yaml [--fast]``."""

from __future__ import annotations

import argparse
import json
import sys

from .experiments import run_from_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reploop", description="Run a reproduction-loop experiment.")
    ap.add_argument("--config", required=True, help="path to an experiment YAML (configs/*.yaml)")
    ap.add_argument("--fast", action="store_true", help="apply the config's fast_overrides (smoke mode)")
    args = ap.parse_args(argv)

    summary = run_from_path(args.config, fast=args.fast)
    printable = {k: v for k, v in summary.items() if k not in ("branches",)}
    print(json.dumps(printable, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
