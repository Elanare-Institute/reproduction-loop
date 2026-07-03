# Claude Code Build Spec — Reproduction-Loop Simulation

**For:** an implementation agent (Claude Code) building a reproducible simulation suite on a high-performance local machine, managed via GitHub.
**Paper it supports:** *The Reproduction Loop: Social and Economic Stocks as Dissipative Steady States* (target: Journal of Economic Dynamics and Control). This suite produces the paper's computational section (Section 7 / numerical instantiation) and doubles as the in-silico version of the deferred empirical prediction ("CSD reappears on the reproduction state; aggregates are false-negative").
**Author:** Franny Philos Sophia. Archive the released version to Zenodo and cite it as companion software in the paper.

---

## 0. What this must demonstrate (the scientific targets)

Four results, each a figure/table in the paper. The model structure below *follows from the paper*; concrete parameter values are *starting points to be calibrated* in Experiment E1 (do not treat them as final).

- **R1 — Hysteresis.** A single loop is bistable (living branch / hollow branch) with hysteresis: the reproduction ratio needed to *restart* a collapsed loop (R₊) strictly exceeds the ratio needed to *maintain* a living one (R₋). Report the fold locations and the hysteresis width R₊−R₋.
- **R2 — Detection contrast (HEADLINE).** As a loop is driven toward its fold under noise, critical slowing down (rising variance and lag-1 autocorrelation) appears in the carrier state y and in domestic output x, but **not** in the monitored aggregate O = x + M (imports/substitution prop it). The monitored aggregate is a guaranteed false-negative early-warning instrument; the reproduction ratio R (equivalently y) is the correct observable.
- **R3 — Cascade.** In a coupled network of loops sharing a carrier pool, tipping one loop shifts neighbours past their folds; the aggregate collapse threshold falls below that of any single loop.
- **R4 — Education seed asymmetry.** Education has the highest out-degree (it seeds every other loop's carriers); severing it triggers the widest/fastest cascade compared with severing any other single loop.
- **R5 (optional) — Seed recursion.** The discrete-generation map yₙ₊₁ = R·yₙ from a small seed y₀ gives time-to-target t* ∝ ln(y*/y₀); gain R and seed y₀ are independent axes.

---

## 1. The mathematical model (implement exactly)

State per loop i ∈ {1..N}. Default N = 4 loops: **people, food, work, education**.

Two variables per loop:
- **yᵢ(t)** — carrier stock (slow state variable; the "correct observable").
- **xᵢ(t)** — activity / domestic output (fast readout of carriers).

### 1.1 Slow carrier dynamics (cusp lives here)

    τᵢ · dyᵢ/dt = −( yᵢ³ + aᵢ·yᵢ + bᵢ ) + σ_y · ξᵢ(t)

This is the gradient flow of the cusp potential V(y) = ¼y⁴ + ½aᵢy² + bᵢy. ξᵢ is standard Gaussian white noise (independent per loop unless a shared-shock experiment says otherwise).

- **Splitting aᵢ (set by the reproduction ratio):**  aᵢ = −α · (Rᵢ − R_c).  With α > 0: aᵢ < 0 (bistable, deep living well) when Rᵢ > R_c; aᵢ rises toward 0 as Rᵢ falls, and the living well is annihilated at a fold. R_c is a reference (start R_c = 1).
- **Bias bᵢ (baseline decay + coupling):**  bᵢ = b₀ + Σ_j C_ij · max(0, y*_j − y_j).  b₀ > 0 is a baseline decay bias toward the hollow branch (this asymmetry is what makes the maintain- and restart-folds differ, i.e. produces hysteresis). The coupling term is defined in 1.3.

### 1.2 Fast activity (relaxes to the carrier-supported level)

    ε · dxᵢ/dt = yᵢ − xᵢ ,   with ε ≪ 1 (fast).

So xᵢ tracks yᵢ on the fast timescale. xᵢ is "what domestic output would show." (ε sets timescale separation; start ε = 0.02.)

### 1.3 Coupling / cascade

Coupling matrix **C = [C_ij] ≥ 0**, C_ij = pressure that loop j's carrier deficit exerts on loop i's collapse bias. A neighbour falling below its target y*_j raises bᵢ, pushing loop i toward its fold.

Default topology (education = highest out-degree; it seeds carriers of all others):
- From education (col = education) to every other loop: C_{i,edu} = c_seed (large; start 0.30).
- Among the non-education loops (people, food, work): symmetric weak coupling C_ij = c_peer (start 0.10).
- Diagonal C_ii = 0.
Make the full matrix a config input so topology can be swept.

### 1.4 Substitution and the monitored aggregate (the wrong variable)

Substitution (imports/immigration/outsourcing) fills the output gap to a target, propping the observable:

    Mᵢ(t) = clip( O_target,i − xᵢ(t), 0, M_max ) ,   optionally low-pass filtered with time constant τ_M.
    Oᵢ(t) = xᵢ(t) + Mᵢ(t)   — the monitored aggregate for loop i.
    O_agg(t) = Σ_i wᵢ · Oᵢ(t)   — economy-wide monitored aggregate (wᵢ weights, default equal).

O_target,i defaults to the living-branch value of x. Substitution keeps Oᵢ near O_target even as yᵢ (and xᵢ) collapse — this decoupling is the object of R2. Provide a switch `substitution: on/off` so runs can compare propped vs unpropped observables.

### 1.5 Reproduction ratio as the primary control

Rᵢ(t) is the control/scenario input. Support:
- constant Rᵢ;
- linear ramp Rᵢ(t) = R_start − rate·t (drive toward the fold — used in R2);
- ramp-down-then-up (trace the hysteresis loop — used in R1);
- step severance (drop Rᵢ below R₋ at t₀ — used in R3/R4).

The demographic net reproduction rate is the R-template; document the per-loop reading in the README (people = NRR; food = new-entrant/exit ratio; work = apprentice-to-master succession; education = teacher-reproduction rate). These readings are interpretive labels on the same R; the simulation treats R uniformly.

### 1.6 Default parameters (STARTING values — calibrate in E1)

τ=1.0, ε=0.02, α=2.0, R_c=1.0, b₀=0.20, σ_y=0.03, dt=1e-3, M_max=large, τ_M=0 (instant) with an option for τ_M>0, c_seed=0.30, c_peer=0.10, y* = living-branch fixed point (compute, don't hardcode). Noise σ_y must be small enough that CSD is measurable without causing premature tipping — E1/E2 calibrate this. **Fold locations (R₋, R₊) are OUTPUTS of E1, not inputs.**

---

## 2. Numerical methods (implement as library functions)

- **SDE integrator:** Euler–Maruyama as baseline; also implement stochastic Heun (for accuracy checks). Fixed dt; expose dt. Handle the ε-stiffness either by small dt or an IMEX split (fast x solved semi-implicitly). Provide a deterministic ODE mode (σ=0) for fixed-point/fold computation.
- **Fixed points & folds (for R1):** solve y³ + a y + b = 0 for equilibria along an R-sweep (real roots via companion-matrix / numpy.roots); classify stability by V″(y)=3y²+a; detect folds as saddle-node points (where a stable and the unstable branch merge, i.e. discriminant 4a³+27b²→0 along the path). Trace ascending and descending R-sweeps to get R₋ (living→hollow, descending) and R₊ (hollow→living, ascending).
- **Early-warning statistics (for R2 — must match the EWS literature):** on a time series, over a rolling window (expose window length and step):
  - detrend (Gaussian-kernel or first-difference; expose choice),
  - compute rolling **variance** and rolling **lag-1 autocorrelation** (AR(1) coefficient via Yule–Walker or OLS on lag-1),
  - summarise the pre-transition trend by **Kendall's τ** of each indicator over the window sequence (this is the standard EWS trend statistic; report τ and a surrogate-based p-value using phase-randomised or AR(1) surrogates).
  Compute these separately for the three series **y, x, O** and report them side by side. Expected: significant positive Kendall τ for y and x, non-significant (or negative) for O.
- **Ensembles / Monte Carlo:** every stochastic result is an ensemble over ≥ n_seeds noise realisations (start 200; scale up on the local machine). Vectorise the ensemble (batch the state over seeds) — do not loop in Python. Report medians and inter-quantile bands.
- **Parameter sweeps:** grid/latin-hypercube over the parameters that matter for each claim (σ_y, c_seed, c_peer, ramp rate, network topology). Parallelise across grid points.

---

## 3. Experiments & acceptance criteria

Each experiment is config-driven (a YAML file under `configs/`), writes raw arrays + processed statistics + a figure to `results/<experiment>/<timestamp-or-hash>/`, and is reproducible from its config + seed.

- **E1 — Single-loop calibration & hysteresis (→ R1).** Deterministic sweep of R down then up; locate R₋, R₊; verify R₊ > R₋; plot y*(R) hysteresis loop; report width. *Accept:* a clean bistable hysteresis loop with two distinct folds; publish the calibrated parameter set used by later experiments.
- **E2 — Detection contrast (→ R2, HEADLINE).** Single loop, R ramped slowly to the fold under noise, ensemble. Compute EWS (variance, lag-1 AC, Kendall τ + surrogate p) on y, x, O. *Accept:* CSD present and significant on y and x; absent/non-significant on O; result robust across seeds and across a σ_y range. Produce the three-panel figure (y, x, O) with indicator trends. Also run the `substitution: off` control (O ≡ x) to confirm substitution is the cause of the signal loss.
- **E3 — Coupled cascade (→ R3).** N-loop network, default topology; drive a common pressure (or step-sever one loop); record the order and timing of tippings; measure the aggregate collapse threshold vs the isolated single-loop threshold from E1. *Accept:* aggregate tips at a milder driver value than an isolated loop (aggregate threshold < single-loop threshold); cascade order recorded.
- **E4 — Education seed asymmetry (→ R4).** For each loop, sever it and measure the resulting cascade size (number of loops tipped) and speed. *Accept:* severing education yields the largest/fastest cascade, consistent with its out-degree; produce a bar/heatmap comparison across trigger loops.
- **E5 — Robustness sweeps.** Sweep σ_y, c_seed, c_peer, ramp rate, and ≥2 alternative topologies; confirm R1–R4 qualitatively hold; map the region of parameter space where the cascade occurs. *Accept:* documented robustness region; failures (if any) characterised, not hidden.
- **E6 (optional) — Seed recursion (→ R5).** Iterate yₙ₊₁ = R·yₙ from small y₀; fit t*(y₀) and confirm the ln(y*/y₀) scaling; show R and y₀ as independent axes. *Accept:* log scaling confirmed.

---

## 4. Software architecture

Python (rationale and the Julia alternative are in §7, a flagged choice). Suggested layout:

```
reproduction-loop-sim/
├── README.md
├── pyproject.toml            # or environment.yml; pin versions
├── LICENSE
├── CITATION.cff              # ties repo to the paper; Zenodo metadata
├── .gitignore                # exclude results/ large artifacts (or use git-lfs)
├── .github/workflows/ci.yml  # tests + a fast smoke experiment
├── Makefile                  # or a CLI; one target per figure
├── src/reploop/
│   ├── model.py              # drift/diffusion of the coupled fast-slow system (§1)
│   ├── coupling.py           # coupling matrix builders + topologies
│   ├── substitution.py       # Mᵢ, Oᵢ, O_agg (§1.4)
│   ├── solvers.py            # Euler–Maruyama, stochastic Heun, IMEX, deterministic mode
│   ├── fixedpoints.py        # roots, stability, fold detection (§2)
│   ├── ews.py                # rolling variance, lag-1 AC, Kendall τ, surrogates (§2)
│   ├── ensemble.py           # vectorised Monte Carlo over seeds
│   ├── sweeps.py             # parameter-grid / LHS, parallel execution
│   ├── experiments/          # e1_hysteresis.py … e6_seed_recursion.py
│   ├── plotting.py           # figure builders (publication style)
│   └── io.py                 # config load, results save, run hashing, logging
├── configs/                  # e1.yaml … e6.yaml + base.yaml
├── scripts/                  # thin CLI entry points calling experiments
├── tests/                    # unit + property + regression tests (§5-testing)
├── notebooks/                # exploration only, not the source of truth
└── results/                  # data/, figures/ (git-ignored or LFS)
```

Key function contracts (name them clearly; keep pure where possible):
- `drift(state, t, params) -> dstate` and `diffusion(state, t, params) -> noise_coeff` for the coupled system; `state` packs (x, y) for all loops.
- `simulate(config, seed) -> Result` (deterministic given config+seed).
- `ensemble(config, seeds) -> EnsembleResult` (vectorised).
- `compute_ews(series, window, detrend, ...) -> {variance, ac1, kendall_tau, p_value}`.
- `find_folds(params, R_grid) -> {R_minus, R_plus, branches}`.
- `run_experiment(config_path) -> writes results/, returns summary`.

CLI: `python -m reploop.run --config configs/e2.yaml` (and a Makefile target `make fig2`). Every run writes: the resolved config, the git commit hash, the seed(s), raw arrays (`.npz`/`.parquet`), processed stats (`.csv`/`.json`), and the figure. A run is reproducible from `(config, seed, commit)`.

---

## 5. Engineering requirements

- **Reproducibility:** seed everything (numpy `default_rng(seed)`); config-driven (no magic numbers in code — all in YAML with a `base.yaml` + per-experiment overrides); stamp every output with resolved config + git commit + seed; a single command reproduces each figure. Determinism must hold given (config, seed).
- **Performance:** vectorise ensembles (batch state over seeds; prefer `numpy` batched ops or **JAX** with `vmap`+`jit`; **numba** `@njit` for the inner Euler–Maruyama loop if staying in numpy). Parallelise parameter sweeps with `joblib`/`multiprocessing`. Target: E2 with n_seeds=200 in seconds–minutes; E5 sweeps in the minutes–hours range on the local machine. Provide a `--fast` smoke mode (tiny seeds/steps) for CI and development.
- **Testing:** unit tests (drift/diffusion shapes, potential gradient correctness against finite differences, EWS on synthetic series with known trend, fold detection on the analytic cusp discriminant); property tests (living branch stable for R>R_c with small noise; O stays near target under substitution while y collapses); regression tests (golden hashes/values for E1 folds and E2 Kendall τ so results don't silently drift). CI runs tests + a `--fast` E2 smoke.
- **Numerical hygiene:** convergence check (Euler–Maruyama vs Heun; halve dt and confirm stability of R₋,R₊ and of the E2 τ); report the chosen dt and the convergence evidence in the README.
- **GitHub workflow:** clear README with the model, the five results, and exact reproduction commands; feature branches + PRs; conventional commits; tag releases; connect the repo to **Zenodo** so a release mints a DOI; fill `CITATION.cff` linking to the paper. Keep large `results/` out of git (LFS or ignore + a `make reproduce` path).
- **Documentation:** README maps each figure/table in the paper to the command that produces it; a `MODEL.md` restating §1 equations; docstrings on all public functions.

---

## 6. Build milestones (implement in this order, gate each)

1. **Scaffold** — repo layout, packaging, config loader, logging, CI skeleton, `--fast` mode. Gate: `make fig2 --fast` runs end-to-end on a stub.
2. **Core model + deterministic solver** — §1 drift, deterministic mode, potential-gradient tests. Gate: living/hollow fixed points reproduce the analytic cusp roots.
3. **E1 hysteresis** — fold detection, sweep, figure. Gate: R1 met; calibrated parameter set published to `base.yaml`.
4. **SDE solver + ensembles** — Euler–Maruyama, Heun, vectorised ensemble, convergence check. Gate: variance of the stationary living branch matches the linearised Ornstein–Uhlenbeck prediction.
5. **EWS module + E2** — rolling stats, Kendall τ, surrogates; the three-series contrast; substitution on/off control. Gate: R2 met (CSD on y,x; absent on O); regression values frozen.
6. **Coupling + E3/E4** — coupling matrix, cascade recording, aggregate-vs-single threshold, education-severance comparison. Gate: R3 and R4 met.
7. **Sweeps + E5** — parallel grids/LHS, robustness region. Gate: R1–R4 robust region documented.
8. **E6 (optional), polish, Zenodo release** — seed-recursion, README/MODEL docs, CITATION.cff, tagged release + DOI.

---

## 7. Choices flagged for the author (decide; not assumptions to bury)

- **Language.** Default recommendation: **Python** (JAX for vectorised jitted ensembles, or numba for the inner loop; matplotlib; pandas/parquet) — most portable for a Claude Code workflow and your Zenodo/GitHub practice. **Alternative: Julia** (`DifferentialEquations.jl`), which is genuinely superior for stiff fast–slow SDEs and `EnsembleProblem` Monte Carlo; choose it if you prefer top-tier SDE tooling over ecosystem familiarity. Pick one before milestone 1.
- **Where the cusp lives.** Fixed here in the slow carrier variable y (so the monitored aggregate O = x + M can be decoupled from the state — required for R2). This *follows from the paper's forcing argument*; flagged only so it is a conscious decision, not silently altered.
- **Default topology.** The 4-loop matrix with education as highest out-degree is a starting default; the matrix is a config input so alternative structures are swept in E5. Confirm the default before E3/E4, or supply your own C.
- **Substitution rule.** Gap-filling to a target with an optional low-pass τ_M. If you have a specific empirical substitution mechanism in mind (e.g. capped imports, lagged immigration), specify it and it replaces §1.4.

## 8. Follows-from-the-paper vs needs-calibration

- *Follows from the paper (implement as given):* two variables per loop (forcing argument); cusp in the slow variable; R as a net per-generation reproduction ratio with a maintain/restart hysteresis; carrier-pool bias coupling with education as seed node; O = x + M as the propped observable; the three-series EWS contrast as the headline test.
- *Needs calibration/verification (outputs, not inputs):* all numeric parameter values (§1.6) — calibrated in E1; fold locations R₋,R₊ and hysteresis width; the noise level that makes CSD measurable without premature tipping; the robustness region (E5); surrogate-based significance of the E2 Kendall τ. Report these as results with their calibration procedure, never as hand-set constants.
