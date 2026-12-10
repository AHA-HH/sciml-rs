# CP0.2 The Burgers driver

Started 2026-12-03 on `replication/cp0-2`. Roadmap: "CP0.2 The Burgers driver" (P0).
Proposal: §10; §2.1, §2.3, §4, §8, §9 (R2, R3), §13.

## Goal
`tools/petscml/burgers_fno.py`: PETScML's Burgers FNO case (§4.1.1) run through their
library for REF, TR-GN, LS-GN and L-BFGS, f64, from one shared initialisation, writing the
shared run layout every step.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"on the VM, 10 steps (REF: 2 epochs) of each solver write complete run directories;
seconds per step and peak memory per solver are recorded (P0's timing probe, proposal R3)."

The roadmap's line also fixes the content: Li et al.'s `burgers_data_R10.mat` at s = 128,
1,000 train and 100 test pairs; dense 64, 4 Fourier layers, 16 modes, width 64, dense 128,
GELU, parameter count asserted at 549,569; eq. 6's loss, eq. 7's metric; REF (Optax AdamW,
weight decay 1e-4, batch 20, lr 1e-3 halved every 100 epochs) and TR-GN, LS-GN and L-BFGS at
§2.1's settings, f64, full batch, one shared initialisation from a seed; a monitor writing
the shared layout every step, with ‖ŷ‖ / ‖y‖ on the test set.

**Decision (the author, 2026-12-03), D9:** the FNO is a Flax (`flax.linen`) model, run
through PETScML's `FlaxModel`, with DM-Haiku's default initialisation reproduced per layer;
it replaces the roadmap's "in DM-Haiku" and reverses design §13's drafting call (§13 amended
in this PR). The parameter count stays asserted at 549,569.

## Read first
- PETScML `a253a8bf`: `jax/flax.py` (`FlaxModel`: `model.apply(..., train=)`, loss
  `loss(pred, target)` per batch, Gauss–Newton product J ᵀ ∇²ℓ J v), `model.py` (`Model`:
  `stochastic`, `batches_per_step`, `epochsize`, average scaling), `petsc/solver.py`
  (`create_solver`; `TAOSolver`, `SNESSolver`; `set_monitor(..., with_loss=)`; the oracle
  log: `o`, `g` at the solver's iteration, `h` logged one monitor late), `petsc/tao/optax.py`
  (`OPTAX`: monitor every `epochsize` steps and after the last), `utils/loader.py`
  (`DataLoader` seeded reshuffles, `PreloadLoader`), `demo/deeponet_ic.py` and
  **`demo/options/pasc.py`: the paper's option sets.**
- Li et al.'s `fourier_1d.py` (`FNO1d`, `SpectralConv1d`): fc0 Linear(2, 64), 4 × (spectral
  + 1×1 conv), activation after the first three, fc1 Linear(64, 128), activation, fc2
  Linear(128, 1); input (a(x), x) with x = linspace(0, 1, s); first n_train / last n_test.
- DM-Haiku 0.0.17: `basic.py` `Linear` (w `TruncatedNormal(1/sqrt(fan_in))`, b zeros),
  `conv.py` `ConvND` (the same with fan_in = kernel × in channels, b zeros),
  `initializers.py` (`TruncatedNormal`: σ · `jax.random.truncated_normal(key, -2, 2)`, no
  variance correction; `RandomUniform`: `jax.random.uniform(key, shape, dtype, min, max)`).
- petsc4py 3.25.6: no getter for SNES TR's radius or the SNES line search's λ;
  `KSP.getTolerances`, `getIterationNumber`, `getConvergedReason`, `getResidualNorm`,
  `getSolution`; `TAO.getSolutionStatus` (blmvm's line-search step as `step`).
- `src/neural_operators/runs/curve.rs` (`RunCurve`'s docs: the exact columns) and
  `tests/fixtures/replication/shared/`.

Findings that shape the task:
1. **Their TR and LS are SNES, not TAO.** `demo/options/pasc.py` (the paper's settings):
   LS is `newtonls` (Eisenstat–Walker version 4, ν₀ = 0.9; backtracking, order 1), TR is
   `newtontr` (δ₀ = 0.2, δ_max = 10), both on CG ≤ 100 with an LMVM(5) preconditioner,
   rtol 1e-2, stopping on negative curvature; L-BFGS is TAO `blmvm`, history 30, Armijo.
   These match §2.1. The driver loads `pasc.py` from the pinned clone (the authors' values,
   not a copy), sets them in PETSc's options database as `deeponet_ic.py` does, and writes
   the options it applied, with SNES TR's update parameters (η's and factors) read back,
   into `train_cfg.json`.
2. **Haiku has no default for the spectral weights** (a Haiku port must name an
   initialiser in `hk.get_parameter`). We use Li's: each of the real and imaginary parts
   U[0, 1/(c_in c_out)), Haiku's `RandomUniform(0, scale)`. Question 1 for the author.
3. **The pointwise 1×1 layer** inits the same whether it is Haiku's `Linear` or
   `Conv1D(kernel 1)`: `TruncatedNormal(1/sqrt(64))`, zero bias. It is a Dense on
   channels-last here.
4. FlaxModel draws its own initialisation from `rc.seed`; the driver instead draws the
   parameters from `jax.random.PRNGKey(seed)` itself and passes them as `x0`, so the
   initialisation is the same for every solver and testable without PETSc. Its SHA-256 (of
   the f64 bytes in a fixed leaf order) goes in `train_cfg.json`.

## Changes
`tools/petscml/` only (Python, GPL-3.0, outside the crate and CI):
- `burgers_fno.py`: the model (`FNO1d`, Flax linen, complex weights as two real
  parameters), Haiku's initialisers (`haiku_truncated_normal`, `haiku_uniform`), `init_params`,
  `param_count`, `load_burgers` (`scipy.io.loadmat`, stride 64, first 1,000 / last 100, grid
  channel), `loss_eq6`, `metric_eq7`, `output_norm_ratio`, `RunWriter` (the shared layout),
  `oracle_calls` (PETScML's rule), and `main()` (`--solver ref|tr-gn|ls-gn|l-bfgs`,
  `--steps`, `--epochs` for REF, `--seed`, `--data`, `--runs`), which imports PETScML only
  inside `main()`, so the rest runs without PETSc. One solver per process (PETSc's options
  database is global).
- `test_burgers_fno.py`: the Mac tests below (pytest, not in CI).
- `README.md`: how to run the driver and the tests.
- Docs: roadmap (D9 row; CP0.2's line "in DM-Haiku" → Flax with Haiku's initialisation;
  the layout's additions below, recorded), proposal §13 amended and Appendix A, this plan.
- **Layout additions** (the reader ignores them; recorded in the roadmap's layout
  paragraph): `steps.csv` also has `objective_evals`, `gradient_evals`, `gn_products` (that
  step's raw counts, before PETScML's weights and the batch fraction); `train_cfg.json`
  carries the initial state (`initial`: train loss, train and test metric, output norm
  ratio), since the first row is after the first step.
- Conventions: none. Crate: untouched.

How the monitor maps their solvers onto the layout:
- One row of `steps.csv` per monitor call after the first (the monitor at iteration m ≥ 1
  closes step m − 1). Oracle calls of a row: every call logged since the previous row
  (their log puts a step's Gauss–Newton products one monitor late, so this is exactly the
  step's work for TAO and SNES), weighted 1 / 2 / 2 and scaled by the batch fraction (1 full
  batch; 20/1,000 for REF). The total is exact.
- Full-batch solvers: a step is an epoch (`epoch` = step index); test metric and output
  ratio every step. REF: `epochsize` 50, the Optax wrapper's monitor every step, a
  `metrics.csv` row and the test metric at each epoch's last step; lr schedule
  `optax.exponential_decay(1e-3, 100 × 50, 0.5, staircase=True)` inside `optax.adamw(...,
  weight_decay=1e-4)`; batches from PETScML's seeded `DataLoader` (shuffled per epoch).
- `grad_norm` and `phi_after` from the solver's own monitor values (the full objective;
  REF's is the minibatch's); `step_norm` ‖θ_m − θ_{m−1}‖ from a copy of the solution;
  `cg_iterations`, `cg_stop`, `cg_rel_residual` (the last over the first residual of the
  KSP's convergence history, one norm, the KSP's, recorded in `train_cfg.json`) and `nu` (the
  KSP rtol Eisenstat–Walker set for the step) from the SNES's KSP; `alpha`: LS-GN
  ‖Δθ‖ / ‖d‖, d the search direction seen by a line-search pre-check before the line
  search scales it, L-BFGS TAO's step; `delta` empty (petsc4py exposes no getter;
  CG's stop at the radius, `cg_stop`, and ‖s‖ show it; CP2.2's follow-up), `backtracks`
  empty (the raw objective count is there instead).
- `metrics.csv`: `train_loss` (eq. 6) and `train_metric` (eq. 7) on the whole train set,
  `test_metric` on the test set, `epoch_time_s` the wall clock between rows (training and
  evaluation, the first including JIT compilation).
- `costs.json`: `training_time_s`, `peak_gpu_memory` (JAX's `peak_bytes_in_use` on the
  device, in MiB; PETSc's CUDA vectors, a few × 4.4 MB, are not in it), `oracle_calls`,
  `forward_passes` = o + g + 2h and `backward_passes` = g + h (minibatch evaluations),
  `optimisation_steps`, and `seconds_per_step` (the probe: mean over steps after the first).

## Tests that prove it
On the Mac (`tools/petscml/test_burgers_fno.py`, the pixi pins in a scratch venv; no PETSc):
- `param_count(init_params(42)) == 549_569`, per layer as Li's FNO1d (192, 4 × 131,072,
  4 × 4,160, 8,320, 129).
- Haiku's initialisers bit for bit: our `haiku_truncated_normal(σ)` and `haiku_uniform` on
  a key equal Haiku 0.0.17's `TruncatedNormal(σ)` and `RandomUniform(0, scale)` drawn inside
  `hk.transform` on the same key; and our Dense layers equal `hk.Linear(n)`'s init in
  distribution parameters (fan-in, σ) for every layer of the model: each kernel's draws
  within ±2σ, its sample σ within 5 % of Haiku's truncated σ (30 % for fc0 and fc2, 128
  draws each, where 5 % is under one standard error), biases zero; spectral parts in
  [0, 1/4096) with mean 1/8192 to 2 %.
- Same seed, same parameters (bit for bit); different seed, different.
- The forward pass against a direct NumPy evaluation of Li's FNO1d with the same weights
  (rfft, 16 modes, GELU after the first three layers and fc1), to 1e-12 in f64.
- `loss_eq6` and `metric_eq7` against closed forms (ŷ = 0 gives 1 and 1; ŷ = 2y gives 1, 1;
  ŷ = y gives 0), and `output_norm_ratio` (ŷ = 0.5 y gives 0.5).
- `load_burgers` on a synthetic v5 `.mat` (2,048 × 8,192 would be large: a small file with
  the same layout and stride): shapes, first/last split, grid channel linspace(0, 1, s).
- `oracle_calls`: PETScML's weights and the batch fraction on a hand-made oracle log.
- `RunWriter` with a fake solver sequence: the files' headers are exactly the roadmap's
  columns, and `cargo run --release --example replication_plots` reads a directory it
  wrote (the plot and plateau table) with no error: the CP0.3 cross-check.

On the VM: the acceptance run below.

## Checks
- `ruff check` and `ruff format --check` on `tools/petscml/` (its `ruff.toml`: single quotes,
  line length 100, CP0.1's style); `python -m pytest
  tools/petscml/test_burgers_fno.py` in the scratch venv; `replication_plots` on the
  synthetic directory.
- `/verify`: no Rust changed; CI's `changes` filter skips the Rust jobs.

## VM runs
At the author's go, in a fresh worktree `~/sciml-rs-wt/cp0-2` on `origin/replication/cp0-2`,
from an `env -i` login shell (not `~/sciml-gpu.sh`), with `~/petscml`'s interpreter, in tmux
with a `tee` log under `~/sciml-rs/logs/`: the four solvers, 10 steps each (REF 2 epochs),
seed 42, one GPU. A few minutes in all (JIT compilation dominates). Decides the acceptance
and gives seconds per step and peak memory per solver (R3: whether CP1.1's run lengths fit
D5's 24 h cap). The exact commands are in the PR and the message to the orchestrator.
Returns: the log and the four run directories.

## Constraints and risks
- Constraint 1: no Rust, no existing output touched.
- Python stays in `tools/petscml/` (GPL-3.0), outside CI; PETScML from the pinned clone.
- R2: our driver against their unpublished one: initialisation (finding 2), the grid channel
  and the split follow Li's `fourier_1d.py`; REF's best test metric (CP1.1) is the check.
- The REF schedule in steps assumes 50 steps per epoch (1,000 / 20; asserted).
- `ksp_converged_maxits` and `ksp_converged_neg_curve` must exist in PETSc 3.25.6 (they
  are KSP options since 3.19 and 3.21); an unknown option would only be warned about,
  so the driver lists unused options (`-options_left`) in the log.

## Pending runs
- The acceptance run, done 2026-12-03 on the VM (`47c10d7`, `vm_burgers_probe.sh`, seed 42,
  GPU 0, A100 80GB PCIe; run by the orchestrator at the author's go, with `env -i`, an
  explicit `PATH` and `bash -c` as CP0.1): **EXIT 0**, four complete run directories, now in
  the main checkout's `runs/1d_burgers_petscml_driver_smoke/` with `cp0-2.log`. Every solver stopped at its cap
  (SNES reason −5, TAO −2); PETSc reported no unused options.

  | Solver | Steps | s / step (first, with JIT) | Oracle calls | Peak memory (JAX) | Test metric after the run |
  | --- | --- | --- | --- | --- | --- |
  | TR-GN | 10 | 0.73 (1.80) | 494 | 1,299 MiB | 1.45e-2 |
  | LS-GN | 10 | 0.56 (1.90) | 368 | 1,295 MiB | 3.93e-2 |
  | L-BFGS | 10 | 0.051 (0.96) | 46 | 1,122 MiB | 2.11e-1 |
  | REF | 100 (2 epochs) | 0.029 (0.41) | 6.06 | 698 MiB | 2.99e-2 |

  All four start from the same initialisation (test metric 1.026, ‖ŷ‖ / ‖y‖ 0.030, in each
  `train_cfg.json`'s `initial`).
- Checked from the run: δ_max = 10 is honoured (`-snes_tr_deltaM`, deprecated since PETSc
  3.22, still maps to `-snes_tr_deltamax` in 3.25.6: `tr_tolerances` read back δ₀ 0.2,
  δ_max 10, δ_min 1e-12; η 0.001 / 0.25 / 0.75, factors 0.25 and 2); the KSP norm is
  preconditioned (`ksp_norm_type` 1), so `cg_rel_residual` is in the LMVM-preconditioned
  norm; TR-GN's ν is pasc.py's fixed rtol 0.01, LS-GN's Eisenstat–Walker ν 0.9 → 0.45 →
  0.225; TR-GN's first step took no CG iterations (`cg_stop` ITERATING): the Cauchy-point
  case the code flags.
- REF's oracle calls: PETScML's rule on their log. Each minibatch step books one objective
  and one gradient at B / N = 20 / 1,000, so (1 + 2) × 0.02 = 0.06 a step, 3 an epoch: 6.00
  for 100 steps and 0.06 for the evaluation at the initial parameters.
- **No plateau in 10 steps** (R4): the test metric falls below 0.5 at TR-GN's and LS-GN's
  second step and L-BFGS's fourth, against Fig. 1's plateaus of about 10 (TR-GN), 5 (LS-GN)
  and 20 (L-BFGS) epochs. Our initialisation starts at the zero predictor's level (1.026),
  theirs at about 2.5 after the first epoch. CP1.1's first finding to explain (R4: settings,
  then H6, initialisation).
- R3: at these rates CP1.1's run lengths fit D5's 24 h cap easily (TR-GN 500 steps ≈ 6 min;
  L-BFGS 10⁴ ≈ 9 min; REF 500 epochs ≈ 12 min), compilation aside.

## Open questions
1. The spectral weights' initialisation: **signed off 2026-12-03 (the author):** Li's
   U[0, 1/(c_in c_out)) per part (matches our crate, CONVENTIONS).
2. GELU's form: **signed off 2026-12-03 (the author):** JAX's default (tanh approximation),
   recorded as an assumption about their code, to be asked in the D6 email to the authors.
3. The initial (pre-step) point for the plateau statistic: every run writes it
   (`train_cfg.json`'s `initial`), but `RunCurve` has no point before the first step, so
   `replication_plots` starts the plateau one step late for a run that starts at or below
   1.1. A layout written from Python alone cannot carry it (every `metrics.csv` epoch needs
   steps, and the plots draw epoch + 1). Proposed: CP0.4 (roadmap), a small change of the
   reader, not of this PR.
