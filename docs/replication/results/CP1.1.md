# CP1.1 The four solvers at the published setting: results

Runs of 2026-12-04 on the VM (A100 80GB PCIe, GPU 0, f64), `tools/petscml/burgers_fno.py`
through PETScML `a253a8bf` and PETSc 3.25.6 (CP0.1), seed 42, one shared initialisation
(SHA-256 `ee364c50…`), commit `17ca9ba`; the L-BFGS rerun 2026-12-07 from `main` `44f8bb5`
(the evaluation cap removed, below). Run directories and logs in the
main checkout's `runs/1d_burgers_petscml_four_solvers/`. Plan: `docs/replication/tasks/CP1.1.md`.

## The table

Made by `cargo run --release --example replication_plots -- <table.md> TR-GN=<dir> …`
(CP0.3; plots `<stem>_test.png`, `<stem>_loss.png` beside the table, not committed). Since
CP0.4a the reader starts the plateau at the initial point, `train_cfg.json`'s `initial`
(test metric 1.026, ‖ŷ‖ / ‖y‖ 0.030 for every run), as step 0; its seconds include the first
step's JIT compilation.

| Solver | Stop | Plateau (D5), steps (s) | Best test | Final test | Min train loss | Epochs | Steps | Oracle calls | Time (s) | s / step | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN | cap (SNES −5, max its) | 3 (2.4) | 3.58e-5 | 3.59e-5 | 1.03e-11 | 500 | 500 | 88,636 | 1,411 | 2.82 | 1,299 MiB |
| LS-GN | cap (SNES −5, max its) | 2 (2.3) | 5.03e-5 | 5.04e-5 | 1.82e-11 | 500 | 500 | 79,877 | 1,347 | 2.69 | 1,300 MiB |
| L-BFGS (rerun, 2026-12-07) | cap (TAO −2, max its) | 4 (1.3) | 7.11e-5 | 7.12e-5 | 1.14e-10 | 10,000 | 10,000 | 40,394 | 623 | 0.054 | 1,127 MiB |
| L-BFGS, first run (capped, below) | TAO −5, 4,000 evaluations | 4 (1.3) | 4.91e-4 | 4.91e-4 | 1.75e-7 | 1,918 | 1,918 | 7,840 | 160 | 0.074 | 1,127 MiB |
| REF | cap (500 epochs) | 50 = 1 epoch (2.4) | 8.32e-4 | 8.99e-4 | 2.98e-7 | 500 | 25,000 | 1,500 | 782 | 0.027 | 698 MiB |

Time is training and the per-step evaluation (the monitor's test metric). Seconds per step
grow from CP0.2's probe (0.73 and 0.56 s over the first 10 steps) because CG runs to its cap
of 100 for most of the run (mean 97 and 96 iterations over the last 100 steps, about 200
oracle calls a step).

**Runtime figure** (CP5.10, 2026-12-27): `cp1-1_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_four_solvers/plots/`. Wall clock across the two code bases is each
code's time to a result, not a controlled comparison of the methods: libraries, precision and
solver internals differ (proposal §4).

**The first L-BFGS run stopped at step 1,918 of 10⁴** (TAO −5, `TAO_DIVERGED_MAXFCN`; best
4.91e-4, 160 s, 7,840 oracle calls). PETScML's `TAOSolver` calls
`setMaximumFunctionEvaluations(-1)`, which in PETSc 3.21 (their version) meant no limit
(`taosolver.c` v3.21.6: a negative count is stored as −1 and checked as `max_funcs >= 0`).
In 3.25.6 (the change came after 3.21; the release is not checked here), −1 is
`PETSC_DETERMINE`, which restores the type's default, and `blmvm`'s is
4,000 (`blmvm.c` v3.25.6, line 240): the run stopped after 4,002 objective evaluations.
`pasc.py` sets no `tao_max_funcs`, so the paper's runs had no such limit. The driver now sets
`PETSC_UNLIMITED` (−3) for L-BFGS, asserted and recorded in `train_cfg.json`; TR-GN and
LS-GN (SNES) are unaffected. **The L-BFGS rerun** (2026-12-07, at the author's go, from
`main` `44f8bb5`; `train_cfg.json`'s `tao_max_funcs` −3) ran its 10⁴ steps to the cap (TAO
−2), EXIT 0, no unused options: best 7.11e-5 at step 9,585, 623 s. GPU 1 ran other jobs on
the same host meanwhile, so its seconds may be slightly perturbed. Its curve matches the
first run's to three digits through epoch 100 and then drifts slightly (1.15e-3 against
1.17e-3 at epoch 1,000), presumably because the GPU's reductions are not reproducible run to
run (not checked).

**D3, signed off 2026-12-04 (the author):** accuracy reproduced; plateau not reproduced from
our initialisation, for REF, TR-GN and LS-GN. L-BFGS after its rerun, signed off
2026-12-07 (the author): the same, accuracy reproduced (7.11e-5 against 9.0e-5), plateau not reproduced. A start like Fig. 1's is CP1.3, before CP1.2.

## D3's verdicts

Their numbers (proposal §2.2): best test metric REF 1.4e-3, L-BFGS 9.0e-5, LS-GN 4.8e-5,
TR-GN 3.2e-5; loss REF 7.2e-7, L-BFGS 1.2e-10, LS-GN 1.9e-11, TR-GN 3.0e-11.

| Solver | Best test, ours / theirs | Within a factor 2 | Loss, ours / theirs | Plateau visible | D3 |
| --- | --- | --- | --- | --- | --- |
| TR-GN | 3.58e-5 / 3.2e-5 = 1.12 | yes | 1.0e-11 / 3.0e-11 | **no** | best metric met; plateau missed |
| LS-GN | 5.03e-5 / 4.8e-5 = 1.05 | yes | 1.8e-11 / 1.9e-11 | **no** | best metric met; plateau missed |
| L-BFGS (rerun) | 7.11e-5 / 9.0e-5 = 0.79 | yes | 1.1e-10 / 1.2e-10 | **no** | best metric met; plateau missed |
| REF | 8.32e-4 / 1.4e-3 = 0.59 | yes | 3.0e-7 / 7.2e-7 | (none expected) | met |

The final accuracy is reproduced: TR-GN and LS-GN reach their legend values to 12 % and 5 %,
with their train loss floors (1e-11), L-BFGS is 21 % below its legend value with its loss
(1.1e-10 against 1.2e-10), and REF is 1.7× better than theirs (CO1.3's Rust A1
was 1.05e-3). The plateau is not.

## The curves

Test metric after each epoch (an epoch of TR-GN, LS-GN or L-BFGS is one solver iteration,
below; REF's is 50 steps):

| Epoch | 0 (initial) | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN | 1.026 | 0.922 | 0.527 | 0.442 | 0.194 | 0.167 | 0.015 | 3.3e-3 | 5.4e-4 |
| LS-GN | 1.026 | 0.654 | 0.479 | 0.419 | 0.241 | 0.129 | 0.039 | 0.010 | 1.0e-3 |
| L-BFGS | 1.026 | 0.771 | 0.653 | 0.588 | 0.471 | 0.356 | 0.211 | 0.103 | 0.037 |
| REF | 1.026 | 0.060 | 0.030 | 0.024 | 0.019 | 0.016 | 0.013 | 8.7e-3 | 5.2e-3 |

‖ŷ‖ / ‖y‖ on the test set after steps 1–5: TR-GN 0.11, 0.64, 0.92, 0.91, 0.88; LS-GN 0.56,
1.06, 0.92, 0.95, 1.00; L-BFGS 0.47, 1.43, 0.49, 0.65, 0.91. Every solver leaves the zero
output within two or three steps. TR-GN's first steps sit on the trust region's boundary
(‖s‖ = 0.2, 0.4, 0.11, 0.8, 1.6 over the first five steps: δ doubling from δ₀ = 0.2,
H1's ramp, with one interior step), but
the ramp does not hold the metric up: it falls below 0.5 at the third step. LS-GN's forcing
term halves from 0.9 (0.9, 0.45, 0.45, 0.225, 0.11, 0.056: H2's loose early solves), and its
metric falls below 0.5 at the second step.

On the four axes (`replication_plots`' `_test.png`), where each solver's best test metric
first falls below 1e-2, 1e-3 and 1e-4 (epoch, oracle calls, seconds; against steps the
second-order solvers read as against epochs, and REF's steps are 50 × its epochs):

| Solver | < 1e-2 | < 1e-3 | < 1e-4 |
| --- | --- | --- | --- |
| TR-GN | 13, 553, 9.5 s | 37, 2,942, 41 s | 137, 18,912, 252 s |
| LS-GN | 21, 734, 14 s | 51, 2,923, 52 s | 142, 15,967, 276 s |
| L-BFGS | 145, 589, 9.8 s | 1,129, 4,594, 71 s | 5,756, 23,373, 357 s |
| REF | 14, 42, 23 s | 314, 942, 489 s | – |

REF is ahead in oracle calls (13× to 1e-2, 3× to 1e-3) and behind in wall clock from 1e-2
on: TR-GN reaches 1e-3 in 41 s, REF in 489 s. Their paper's axes (epochs and oracle calls)
show REF's side of this and not the other.

## How PETScML counts an epoch, and H4

From their source at `a253a8bf`: `Model.epochsize` is `floor(len(loader) / batches_per_step)`
for a stochastic gradient and **1 for a full batch**; their demos run `max_steps = epochs *
epochsize` and log one row per call of the solver's own monitor (SNES's or TAO's), called at
iteration 0, the initial parameters, and after every iteration; the saved logs carry
`esize`, 1 in the full-batch demos. So **an epoch of TR-GN, LS-GN or L-BFGS is one solver
iteration**, with all its CG products, rejected trials and line-search evaluations inside it,
and REF's epoch is 50 minibatch steps. Fig. 1's oracle-call axis, not its epoch axis, carries
the work.

Our driver uses the same monitors, so our steps are their epochs by construction: the
plateau in steps is the plateau in epochs for every second-order solver, and in seconds it is
a fraction of a second here. **H4 does not explain the missing plateau**: there is no
accounting under which our curves stall. H4 stays what the proposal says it is, a statement
about comparing a full-batch "epoch" (one step) with REF's (50 steps); its re-plot with our
CO1.3 runs is CP2.4's.

Two caveats. Their code does not settle whether Fig. 1 draws the initial row at epoch 1
(row i at x = i + 1) or drops it (row i at x = i on a log axis). And their PETSc 3.21's SNES
`newtontr` may have changed by 3.25.6 (not checked against their sources), so a TR-GN iteration of theirs may hold different work
(for example rejected steps counted as iterations); the plateau in their figure is 5–20
epochs, far more than either reading or version could add here.

## H6: the initialisation is the lead

Data, model and settings were checked first, as D3's miss asks:
- **Data:** `burgers_data_R10.mat`, stride 64 to s = 128, the first 1,000 samples train and
  the last 100 test, the grid channel linspace(0, 1, s), no normalisation, as Li's
  `fourier_1d.py` (`train_cfg.json`'s `data`).
- **Model:** 549,569 parameters asserted, the layer shapes of Li's FNO1d, GELU (tanh form,
  signed off on CP0.2 as an assumption about their code).
- **Settings:** the applied options in every `train_cfg.json` are `pasc.py`'s (TR: δ₀ 0.2,
  δ_max 10, η 0.001 / 0.25 / 0.75, factors 0.25 and 2; LS: Eisenstat–Walker version 4, ν₀
  0.9, backtracking order 1; CG ≤ 100 with an LMVM(5) preconditioner, rtol 1e-2; L-BFGS
  `blmvm` history 30, Armijo); PETSc reported no unused options. The one setting that
  differed, L-BFGS's function-evaluation cap, is above; it ends a run, it does not delay one.

What differs is the start. Ours is at the zero predictor's level (test metric 1.026, ‖ŷ‖ /
‖y‖ 0.03): Haiku's `TruncatedNormal(1/√fan_in)` dense layers and Li's U[0, 1/(c_in c_out))
spectral weights give a small output. Fig. 1 starts at about **2.5**, which needs ‖ŷ‖ / ‖y‖
of at least 1.5 on average (per sample, ‖ŷ − y‖ / ‖y‖ ≤ ‖ŷ‖ / ‖y‖ + 1, and both the metric
and our ratio are per-sample means), so their initial output
is large, and their second-order solvers first shrink it to about the zero level (1.0) and
then stall there. Our runs start at that level and do not stall. Two consequences:
1. **H6 (initialisation) is the lead** for the missing plateau: a solver starting from a
   large output reaches the zero level by a different path (the projection shrunk, or the
   inner layers saturated), and that path may be what stalls. It is untested until a run
   starts where Fig. 1 does.
2. **H7 in its strong form is weakened**: "near ŷ ≈ 0 (small projection weights) … every
   solver that first drives the output to zero stalls"; ours sit at ŷ ≈ 0 at step 0 and
   leave it in two or three steps (the projection layer's weight norm at initialisation is
   not logged here; CP2.1 adds it). What H7 can still mean is a zero output
   reached by shrinking a large one (small projection weights against large hidden
   features), which only a run from a large start can test.

Their initialisation is unpublished (R2). Which draw gives a start near
2.5 is unknown: for example the spectral weights without Li's 1/(c_in c_out) scale, or a
Haiku `VarianceScaling` default on a layer we draw from `TruncatedNormal`. Testing it is CP1.3
(signed off 2026-12-04: the survey, then the three second-order solvers from the draw chosen).

## Reproduce

```sh
cargo run --release --example replication_plots -- target/cp1-1.md \
  TR-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_tr-gn_seed42_1796378185 \
  LS-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ls-gn_seed42_1796379624 \
  L-BFGS=runs/1d_burgers_petscml_four_solvers/burgers_petscml_l-bfgs_seed42_1796638685 \
  L-BFGS-capped=runs/1d_burgers_petscml_four_solvers/burgers_petscml_l-bfgs_seed42_1796380993 \
  REF=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ref_seed42_1796381174
```
(the main checkout's `runs/`; the logs `cp1-1.log` and `cp1-1-lbfgs.log` beside them).
