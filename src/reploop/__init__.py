"""reploop — Reproduction-Loop simulation suite.

Coupled fast-slow cusp model of reproduction loops. See MODEL.md for the
equations and the paper for the scientific targets (R1 hysteresis, R2 detection
contrast). Public API is re-exported here for convenience.
"""

from __future__ import annotations

# Enable 64-bit precision globally — fold detection and EWS need it.
import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"

__all__ = ["__version__"]
