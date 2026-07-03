# MODEL.md — equations as implemented

State per loop `i ∈ {1..N}`: slow carrier `y_i` (the correct observable) and fast
activity / domestic output `x_i`.

## Slow carrier (cusp lives here)

    τ_i dy_i/dt = −( y_i³ + a_i y_i + b_i ) + σ_y ξ_i(t)

Gradient flow of the cusp potential `V(y) = ¼y⁴ + ½a y² + b y` (so
`V'(y)=y³+a y+b` and the drift on `y` is `−V'(y)/τ`). `ξ_i` is standard Gaussian
white noise; in SDE form the additive coefficient on `y` is `g_y = σ_y/τ`.

- **Splitting** `a_i = −α (R_i − R_c)`. With `α>0`, `a_i<0` (bistable living well)
  when `R_i > R_c`.
- **Bias** `b_i = b₀ + Σ_j C_ij max(0, y*_j − y_j)`. `b₀>0` biases toward the
  hollow branch. For an isolated loop (`C=0`) `b_i = b₀`.

## Fast activity

    ε dx_i/dt = y_i − x_i ,  ε ≪ 1

Integrated with a semi-implicit (IMEX) update, unconditionally stable in `x`:

    x_{n+1} = ( x_n + (dt/ε) y_{n+1} ) / ( 1 + dt/ε ).

## Coupling

`C = [C_ij] ≥ 0`, `C_ii = 0`. Default 4-loop topology
`[people, food, work, education]` with education the highest-out-degree seed node
(`C[i,edu]=c_seed`), weak symmetric peer coupling `c_peer` among the rest. The
matrix is a config input (`coupling.topology ∈ {single, default4, custom}`).

## Substitution and the monitored aggregate (the wrong variable)

    M_i(t) = clip( O_target_i − x_i(t), 0, M_max )   [optional low-pass τ_M]
    O_i(t) = x_i(t) + M_i(t)
    O_agg(t) = Σ_i w_i O_i(t)

`O_target` defaults to the living-branch value of `x` (= `y*`). Substitution keeps
`O` near target even as `y`, `x` collapse — the decoupling behind R2. Switch off
with `substitution.enabled=false` (then `O ≡ x`).

## Reproduction ratio as control (`R`)

`control.schedule ∈ {constant, ramp, ramp_updown, step}` (spec §1.5). Per-loop
interpretive labels (people=NRR, food=entry/exit, work=apprentice succession,
education=teacher reproduction) are labels on the same uniform `R`.

## R1 as implemented — irreversible collapse (not two-fold hysteresis)

With `R` setting the splitting `a` (as specified) and `b=b₀` fixed, the cubic is
swept in `a` at fixed `b`, which crosses **one** saddle-node: the living well is
annihilated at

    a_c = −(27 b₀² / 4)^{1/3},   R_− = R_c − a_c/α

(≈ 1.32 at the default parameters). The hollow branch exists for **all** `R`, so
there is **no finite restart fold `R_+`**: the collapse is irreversible. This is a
deliberate modelling choice (keep the spec's `R→a` literal) rather than the
classic two-fold cusp hysteresis, which would require `R` to sweep the bias `b`.
E1 therefore reports `R_−` and the open (non-closing) sweep. R2/E2 needs only a
single fold and is unaffected.

## Coupled network — one-way ratchet (E3/E4/E5)

The bias coupling `b_i = b0 + Σ_j C_ij max(0, y*_j − y_j)` makes a collapsed
neighbour (`y_j < y*_j`) raise loop i's decay bias, pushing it toward its fold.
Because collapse is irreversible, a fallen loop's deficit **persists**, so the
cascade is a **one-way ratchet**: restoring the common driver does not recover the
network. Consequences and observables (all computed, never hand-set):

- **Aggregate collapse threshold** — the common-driver value (R or b0) at which
  the *system* collapses. It is **milder** than the single-loop fold `R_-`
  (or bias fold `b_c = √(−4a³/27)`): coupling lets one tip drag the rest over
  before each individually reaches its own fold.
- **Point of no return** — the critical number of force-severed loops beyond
  which the remainder collapse regardless of the driver.
- **Education seed asymmetry** — education has the highest out-degree
  (`C[i,edu]=c_seed` for all i), so severing it produces the widest/fastest
  cascade. This is a **network-position** effect: every loop has identical
  per-loop dynamics; only its position in `C` differs (E5 topology controls
  `all_to_all` / `chain` / `edu_not_central` neutralise or reverse the asymmetry).

## Baseline-bias driver `b0(t)` (E3 driver-b)

Besides ramping R, E3 supports ramping the baseline bias `b0` uniformly (a
`control.b0` schedule threaded through the integrator as `b0_t`). A rising `b0`
tilts every loop toward the hollow branch; the single-loop reference is the bias
fold `b_c` above.

## Reseeding & restart cost (E6)

Restoring `R > R_c` on a hollow loop does **not** recover it (irreversibility).
Recovery requires **reseeding**: injecting carriers `y0` across the unstable
barrier `y_barrier` (the middle root). The restart transit time follows the
seed-recursion map `y_{n+1} = R y_n`, giving `t* = ln(y*/y0)/ln R ∝ ln(y*/y0)` —
so gain `R` and seed `y0` are independent axes and a tiny seed makes restart long
even at high gain.

## Default parameters (STARTING values — calibrate in E1)

`τ=1.0, ε=0.02, α=2.0, R_c=1.0, b₀=0.20, σ_y=0.03, dt=1e-3`, `M_max` large,
`τ_M=0`, `c_seed=0.30`, `c_peer=0.10`, `y*` computed (never hardcoded). Fold
location `R_−` is an **output** of E1.
