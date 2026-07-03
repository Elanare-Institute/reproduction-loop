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
- **R3 — coupled cascade.** In a network sharing the carrier bias, tipping one
  loop pushes neighbours past their folds; the aggregate collapses at a **milder**
  driver than any isolated loop. The collapse is a **one-way ratchet** (restoring
  the driver does not recover it) with a measurable **point of no return**.
- **R4 — education seed asymmetry.** Education has the highest out-degree (it
  seeds every other loop); severing it triggers the **widest and fastest**
  cascade — a network-position effect, confirmed by topology controls in E5.
- **R5 — reseeding & restart cost.** Restoring `R` never recovers a hollow loop;
  recovery needs **reseeding** (injecting carriers across the barrier). The
  restart transit time scales as `t* ∝ ln(y*/y0)` — gain `R` and seed `y0` are
  independent axes.

## Install (uv)

```bash
make install          # uv venv --python 3.11 + uv pip install -e ".[dev]"
```

## Reproduce the figures

| Result | Command | Output |
| --- | --- | --- |
| R1 (E1) | `make fig1` | `results/e1_hysteresis/<hash>/e1_hysteresis.png` + `stats.json` |
| R2 (E2) | `make fig2` | `results/e2_detection/<hash>/e2_detection.png` + `stats.json`, `ews_table.csv` |
| R3 (E3) | `make fig3` | `results/e3_cascade/<hash>/` cascade + point-of-no-return figures + `stats.json` |
| R4 (E4) | `make fig4` | `results/e4_asymmetry/<hash>/e4_trigger_asymmetry.png` + `e4_table.csv` |
| E5      | `make fig5` | `results/e5_robustness/<hash>/e5_region.png` + `e5_grid.csv` |
| R5 (E6) | `make fig6` | `results/e6_reseeding/<hash>/` reseeding + restart-cost figures + `stats.json` |
| smoke   | `make smoke` (or `FAST=1` on any fig) | fast end-to-end (seconds), CI-equivalent |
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
