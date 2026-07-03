# reploop — Reproduction-Loop Simulation Suite

Companion software for *The Reproduction Loop: Social and Economic Stocks as
Dissipative Steady States* (target: Journal of Economic Dynamics and Control).
A coupled fast–slow **cusp** model of reproduction loops that demonstrates:

- **R1 — irreversible collapse.** A single loop is bistable; lowering the
  reproduction ratio `R` annihilates the living branch at a fold `R_−`. With the
  spec's literal `R→a` control the hollow branch persists for all `R`, so there
  is no finite restart fold — collapse is irreversible (see [MODEL.md](MODEL.md)).
- **R2 — detection contrast (headline).** As a loop is driven toward its fold
  under noise, critical slowing down (rising variance and lag-1 autocorrelation)
  appears in the carrier `y` and domestic output `x`, but **not** in the
  monitored aggregate `O = x + M` (substitution props it). `O` is a guaranteed
  false-negative early-warning instrument; the reproduction ratio `R` (≡ `y`) is
  the correct observable.

Coupled-network results (R3 cascade, R4 education-seed asymmetry), robustness
sweeps (R5), and seed recursion (R6) are scaffolded for the next build pass.

## Install (uv)

```bash
make install          # uv venv --python 3.11 + uv pip install -e ".[dev]"
```

## Reproduce the figures

| Result | Command | Output |
| --- | --- | --- |
| R1 (E1) | `make fig1` | `results/e1_hysteresis/<hash>/e1_hysteresis.png` + `stats.json` |
| R2 (E2) | `make fig2` | `results/e2_detection/<hash>/e2_detection.png` + `stats.json`, `ews_table.csv` |
| smoke   | `make fig2 FAST=1` | fast end-to-end (seconds), CI-equivalent |
| tests   | `make test` | unit + property + regression |

Each run writes the resolved config, the git commit hash, the seed(s), raw
arrays (`.npz`), processed stats (`.json`/`.csv`), and the figure under
`results/<experiment>/<hash>/`. A run is reproducible from `(config, seed, commit)`.

## Layout

```
src/reploop/         model, coupling, substitution, solvers, fixedpoints,
                     ews, ensemble, plotting, io, experiments/, run.py
configs/             base.yaml + e1.yaml, e2.yaml (extends + fast_overrides)
tests/               unit / property / regression
results/             git-ignored artifacts
```

## Numerics

- SDE: Euler–Maruyama (baseline) and stochastic Heun (accuracy check); the fast
  variable `x` uses a semi-implicit IMEX update to absorb the `ε`-stiffness; a
  deterministic mode (`σ=0`) supports fixed-point / fold computation.
- Ensembles are batched over noise seeds with `jax.vmap` + `jit` (64-bit).
- Convergence: halve `dt` and confirm the stability of `R_−` and the E2 Kendall
  `τ` (see tests and the M4 gate).

## Choices flagged for the author

- **Language/backend:** Python + JAX.
- **R1 mechanism:** irreversible single-fold collapse (spec kept literal); the
  two-fold hysteresis alternative would move `R` onto the bias `b`.
- **Topology / substitution rule:** config inputs; defaults per spec §1.3/§1.4.

## Citation

See [CITATION.cff](CITATION.cff). Archive the released version to Zenodo and cite
the minted DOI as companion software in the paper.
