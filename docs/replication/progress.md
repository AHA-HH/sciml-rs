# PETScML replication progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- Existing outputs: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-12-03: Proposal and roadmap
- Done: `docs/design/petscml-replication.md` draft 0.1 (#209) and this roadmap; D0–D8
  signed off by the author 2026-12-03, as recommended.
- Decisions: D0–D8 signed off.

## 2026-12-03: CP0.3 Plots and the plateau statistic
- Done: `RunDir::curve` (`runs/curve.rs`: `RunCurve`, `CurvePoint`), one reader for our run
  directories and the shared layout, whose exact columns are now recorded in the roadmap
  for CP0.2; the example `replication_plots` (D5's plateau statistic, the per-run table,
  best-so-far test metric and eq. 6 loss on PETScML's four axes); the table and plots for
  CO1.3's A1 and G0, seed 42, at T and 6T in `docs/replication/results/CP0.3.md`: G0's
  plateau 3 steps (3.6 s), A1 none; oracle calls A1 1,000, G0 20,322.
- Tests: the plateau statistic (never ≤ 1.1, never < 0.5, starting < 0.5, a stall of
  three steps); the reader on fixture directories `tests/fixtures/replication/` (shared,
  ours Gauss–Newton, ours Adam), a missing column, and epochs that differ between
  `steps.csv` and `metrics.csv` or are not whole numbers.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test`; no
  datagen, metal or VM check needed (no tensor code).
- Decisions: signed off 2026-12-03 on the PR: commit only the table, no PNGs (the plots
  are made beside it by the command); our oracle calls counted by PETScML's rule,
  objective evaluations included, folded into CP2.4 (its roadmap line).
- Review: plan review PASS (four advisories: the oracle rule, a question; the roadmap
  columns, done here; the rest below); code quality APPROVE, no blockers (findings 1 and 3,
  silent epoch mismatches and fractional epochs, fixed; the rest follow-ups in the PR).
- Existing outputs: not touched (new module, method and constant only; no existing code
  path changed; `training/` untouched).
- Follow-ups: our L-BFGS runs are refused by the reader until their oracle count is
  defined, and our oracle calls leave out objective evaluations until CP2.4 adds them
  (both CP2.4 sentences in the roadmap).

## 2026-12-03: CP0.1 Their environment
- Done: `tools/petscml/`: `pixi.toml` and `pixi.lock` (conda-forge, linux-aarch64, CUDA 12
  on the A100: PETSc and petsc4py 3.25.6 `cuda12_real`, JAX and jaxlib 0.12.1, PyTorch
  2.14.1, CuPy, Flax, Optax, DM-Haiku; nothing from PyPI), `vm_install_smoke.sh` (pixi
  0.85.0 and the environment under `~/petscml`, never the Spack environment; PETScML
  cloned at `a253a8bf` and put on the path), `smoke.py`, `README.md`, `LICENSE` (GPL-3.0).
  Plan and run record `docs/replication/tasks/CP0.1.md`.
- Tests: `smoke.py` on the VM's GPU (attempt 4, `1fd5e91`): y = 2.1 e^{−1.5x} through
  `FlaxModel` with `bntr` (|θ − θ*|∞ 4.7e-14), `bnls` (8.0e-15), both on Gauss–Newton
  products, and `lmvm` (1.4e-11); PyTorch `lmvm` on a quadratic (0); devices and f64
  asserted. Passed; no fallback.
- Checks: ran `bash -n`, `py_compile`, ruff on the Mac; the VM run above. No Rust changed,
  so CI's Rust jobs are skipped by its `changes` filter.
- Decisions: within D2, PETSc 3.25.6 rather than 3.26.2: 3.26 removed `TAO.setInitial`
  and `TAO.Reason`, which PETScML calls (every petsc4py name in their source checked
  against both). The roadmap's `createSolver` is `create_solver` in the code.
- Review: plan review FAIL → fixed (the torch dtype check that could never pass, TAO's
  reason and the loss bound unchecked); code quality APPROVE with findings (PyPI shadow
  guard, `x0=None`, non-fatal nvidia-smi, torch device fixed; three left, in the PR).
- Existing outputs: not touched (no Rust, no existing file changed outside the docs).
- Follow-ups: VM attempts 1–3 found the platform's CUDA arch, PETScML's packaging (its
  subpackages without `__init__.py`), non-GPU-aware MPICH and the petsc4py 3.26 removals;
  all fixed here, recorded in the plan. Their packaging bug could be reported upstream
  (the author's call).

## 2026-12-03: CP0.2 The Burgers driver
- Done: `tools/petscml/burgers_fno.py`: PETScML's Burgers case (§4.1.1) through their
  library: the FNO in Flax with DM-Haiku 0.0.17's default initialisation per layer (D9;
  549,569 parameters asserted), eq. 6 and 7, REF (OPTAX, AdamW) and TR-GN, LS-GN (SNES
  `newtontr`, `newtonls`) and L-BFGS (TAO `blmvm`) with the paper's options from the pinned
  clone's `demo/options/pasc.py`, one initialisation from the seed, a monitor writing the
  shared layout every step; `vm_burgers_probe.sh` (the timing probe), `test_burgers_fno.py`,
  `ruff.toml`, README. Plan `docs/replication/tasks/CP0.2.md`. At seed 42 the initial test
  metric is 1.026 with ‖ŷ‖ / ‖y‖ = 0.03: Haiku's initialisation starts at the zero
  predictor's level (H7).
- Tests: on the Mac without PETSc (15, pytest): parameter count; Haiku's `TruncatedNormal`,
  `Linear` and `RandomUniform` bit for bit; every layer's distribution; the seed; the forward
  pass against a NumPy FNO1d (1e-12); eq. 6, eq. 7 and the output ratio in closed form; the
  loader on a synthetic `.mat`; the oracle rule; the layout's columns (the `gn_steps.csv`
  ones parsed from the Rust source) and rows; `replication_plots` on a directory the monitor
  wrote.
- Checks: ran ruff check and format, pytest, `replication_plots`; no Rust changed (the plan
  review also ran fmt, clippy, doc and `cargo test`: 712 passed). The VM probe (the
  acceptance, `47c10d7`): EXIT 0, four complete run directories (main checkout
  `runs/1d_burgers_petscml_driver_smoke/`): TR-GN 0.73 s a step, 494 oracle calls, 1,299 MiB; LS-GN 0.56, 368,
  1,295 MiB; L-BFGS 0.051, 46, 1,122 MiB; REF 0.029, 6.06 (2 epochs), 698 MiB. δ_max = 10
  honoured despite pasc.py's deprecated `-snes_tr_deltaM`; no unused options. No plateau
  in 10 steps (TR-GN, LS-GN below 0.5 at step 2, L-BFGS at step 4; Fig. 1 about 10, 5, 20):
  R4, CP1.1's first question.
- Decisions: D9 signed off by the author 2026-12-03 (Flax with Haiku's initialisation; §13
  amended). Signed off 2026-12-03 on the PR: the spectral weights Li's U[0, 1/(c_in c_out))
  per part; GELU JAX's tanh default, an assumption about their code.
  Question: CP0.4, the initial point in the reader (proposed).
- Review: plan review FAIL → fixed (the layout additions recorded in the roadmap; the plan's
  σ bound for 128-draw kernels); code quality APPROVE with findings (builders without
  solver conditionals, a one-norm CG residual, the LS direction before its line search, the
  header test against the Rust source, versions; the rest in the PR).
- Existing outputs: not touched (no Rust, no existing file changed outside the docs).
- Follow-ups: TR-GN's radius δ and CG values on Cauchy-point steps, first in CP2.2's line;
  CP0.4, the initial point (proposed).

## 2026-12-04: CP0.4a The reader (the initial point)
- Done: `RunCurve` starts at the run's state before its first step where the run records
  it: the shared layout's `train_cfg.json` `initial`, our new optional `initial.json`
  (`InitialPoint`, `RunDir::save_initial`, the writer CP0.4b calls). `CurvePoint::epoch`
  became `epochs` (completed, 0 at the initial point). `replication_plots`: the plateau,
  the table's best count the point, the table's epochs do not, the plots (log–log, as
  CP0.3) leave it out; legends keep their underscores. Plan `docs/replication/tasks/CP0.4.md`.
  CP0.2's VM runs now plateau from step 0 (initial test metric 1.026): TR-GN 3 steps,
  LS-GN 2, L-BFGS 4, REF 50 (one epoch).
- Tests: the reader on the fixtures with (`shared_initial`, `ours_gn_initial`) and without
  the point, the writer's round trip; the plateau of a run starting at 1.03 (3 steps from
  step 0); the table row of a run with and without the point.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test
  --no-fail-fast` (718 passed, 0 failed); `fno_bit_identity` (release) dumps `cmp`-equal to
  `main`'s (4 of 4). CP0.3's table regenerated from CO1.3's four runs: byte for byte
  `docs/replication/results/CP0.3.md`'s. No datagen, metal or VM check needed (no tensor
  or gated code). One run of the full suite under a parallel release build failed
  `training::lbfgs::tests::strong_wolfe_converges_on_a_small_problem` (untouched here); it
  passed alone three times and in the rerun.
- Decisions: CP0.4 signed off 2026-12-04 (the author; roadmap); split into CP0.4a and
  CP0.4b by the author's sequencing. Signed off 2026-12-04 on the PR (the author): "keep log-log x
  axes (as Fig. 1) …; the initial point goes into the plateau statistic and the table
  only, not as a forced linear axis" (a first version had linear x; reverted).
- Review: plan review PASS (advisories: docs wording, the new error path documented, the
  test-only method removed; all fixed); code quality APPROVE with findings (`epochs`
  completed instead of an `Option`, `optional_config` beside `load_config`, stale docs,
  test helper; all fixed; its point on linear x settled by the sign-off).
- Existing outputs: not touched (no writer changed; `artifacts()` unchanged; runs without
  the file read as before; the plots as CP0.3's but for the legends' underscores).
- Follow-ups: CP0.4b (its roadmap line). A flaky test outside this objective:
  `training::lbfgs::tests::strong_wolfe_converges_on_a_small_problem` (optimisers CO2.1)
  failed once in `cargo test` while a release build ran in parallel; it passed alone three
  times and in the full rerun. For the optimisers objective to look at (the cause is not
  checked).

## 2026-12-04: CP0.4b The trainer (the initial point)
- Done: `train_components` evaluates the initial model on the test loader before the first
  step of a fresh run (no `resume`) and writes `initial.json` (`RunDir::save_initial`; a
  failed write warns); `RunDir::initial()` reads it. The training loader is not touched
  (each `iter()` draws an epoch's shuffle), and the evaluation runs before the loop's clock
  (not in epoch 0's `epoch_time_s` or the budget). Plan `docs/replication/tasks/CP0.4.md`.
  A 2-epoch Burgers run's initial test metric: 1.007 (the zero predictor's level, as
  PETScML's runs at 1.026).
- Tests: `initial_point_is_written_and_changes_nothing_else` (the file equals `evaluate` at
  f32 precision; metrics, returned and in `metrics.csv`, and weights equal a
  `training_loop` run's bit for bit; `eval_time_s` recorded); `resumed_run_matches_uninterrupted_run` asserts the
  fresh run has the point and the resume writes none.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test
  --no-fail-fast` (735 passed, 0 failed, 36 binaries), after the timing change and the
  merge of `origin/main`. Constraint 1 against `main` `fe90a72` (CP0.4a merged), each
  side with its own `CARGO_TARGET_DIR` (with a shared one `main`'s checkout ran the
  branch's test binary, whose dumps go to its own `CARGO_MANIFEST_DIR`): `fno_bit_identity`
  (release) dumps `cmp`-equal (4 of 4); `EPOCHS=2 train_burgers` on both: `metrics.csv`
  identical without the `epoch_time_s` column (wall time differs between any two runs),
  the three configs byte-identical, `costs.json` equal but for `git_commit`,
  `load_time_s`, `training_time_s`; `model_weights.bpk` differs in 176 header bytes, as two
  runs of `main` do (Burnpack's random parameter ids); `initial.json` only on the branch
  (test metric 1.007, `eval_time_s` 0.053 s). No datagen or metal run (flex is the proof; a GPU's extra forward pass may
  change autotune state, which is not reproducible run to run anyway). No VM.
- Decisions: the author, 2026-12-04: "costs.json's training_time_s must keep its meaning,
  so time the pre-training evaluation outside it (record its own duration separately if
  useful, e.g. in initial.json)." Done: `initial.json`'s `eval_time_s`, subtracted by the
  examples' `run_costs` on a fresh run; the printed total starts after the evaluation.
- Review: plan review PASS (advisories: the test now also checks the written
  `metrics.csv`; the plan's "Darcy-sized" corrected; the timing note below). Code quality
  round 1 BLOCKED: F1 the test compared an f64 read back from JSON exactly (serde_json
  without `float_roundtrip` can be an ulp off; failed in one full run) → compared at f32;
  F2 the evaluation as a `StepSinks` sink → moved into `train_components`, `run_loop_with`
  untouched. Round 2 APPROVE (two nits fixed).
- Existing outputs: unchanged (above). `training_time_s` and the printed total leave the
  test pass before training out (the decision above).
- Follow-ups: none.

## 2026-12-04: CP1.1 The four solvers at the published setting
- Done: REF (500 epochs), TR-GN and LS-GN (500 steps) at PETScML's Burgers setting through
  `burgers_fno.py`, seed 42, f64, on the VM's GPU 0; results
  `docs/replication/results/CP1.1.md`, plan `docs/replication/tasks/CP1.1.md`. Best test
  metric TR-GN 3.58e-5, LS-GN 5.03e-5, REF 8.32e-4 (Fig. 1's legend 3.2e-5, 4.8e-5,
  1.4e-3); no plateau (below 0.5 within 1–3 steps of the initial point at 1.026). An epoch of
  a full-batch solver is one SNES or TAO iteration in PETScML's logs, as in ours, so H4 does
  not explain the missing plateau; H6 is the lead (Fig. 1's start of about 2.5 needs
  ‖ŷ‖ / ‖y‖ ≥ 1.5; ours is 0.03). L-BFGS stopped at step 1,918 of 10⁴: PETScML's
  `setMaximumFunctionEvaluations(-1)` is `PETSC_DETERMINE` in PETSc 3.25.6, `blmvm`'s
  default 4,000; the driver now sets `PETSC_UNLIMITED` (−3), asserted and recorded.
- Tests: no new code beyond the cap (asserted in the driver at run time); the evidence is
  the run directories and `replication_plots`' table.
- Checks: ran `ruff check`, `ruff format --check`, `bash -n`; the plan review ran fmt,
  clippy and `cargo test` (712 passed) and regenerated the table, identical. Not run:
  pytest (no JAX on the Mac; the change needs PETSc). Pending: the L-BFGS rerun to 10⁴.
- Decisions: the author, 2026-12-04: D3 "accuracy reproduced; plateau not reproduced from
  our initialisation" (REF, TR-GN, LS-GN); new task CP1.3 (a start like Fig. 1's) before
  CP1.2 and P2; new task CP1.4 (LS with the exact Hessian), D3 amended to cover it; CP1.1
  merges with L-BFGS capped, its rerun a follow-up.
- Review: plan review FAIL → fixed (D3's scope, a table cell, the ratio bound; advisories
  fixed); code quality APPROVE (record the held cap: fixed; the bare −3 kept with a comment;
  the duplicated run commands left).
- Existing outputs: not touched (no Rust).
- Follow-ups: the L-BFGS rerun (CP1.1's roadmap line, the plan's "Pending runs"); CP1.3;
  CP1.4.

## 2026-12-04: CP1.4 LS with the exact Hessian (Mac part)
- Done: `tools/petscml/burgers_fno.py --solver ls-h`: `pasc.py`'s `ls` options (as `ls-gn`)
  with `FlaxModel.gauss_newton = False`, PETScML's exact Hessian–vector product (`jax.jvp`
  of `jax.grad`), as their demos run `ls` (read at `a253a8bf`). Oracle calls weight an exact
  product 4 (the paper's §4; GN 2), passes 2 + 2; one `Product` record and one
  `SECOND_ORDER` table carry it. Read from Fig. 1 (p. 12): LS's legend test 1.2e-4, loss
  2.8e-10; plateau at about 1.0 from epoch ~3 to ~40–50; the curve ends at about 600–630
  epochs, so D5's cap is 650 steps. Plan `docs/replication/tasks/CP1.4.md`.
- Tests: `test_exact_hessian_products_cost_four_oracle_calls`, `test_oracle_rule_text` (the
  existing solvers' `train_cfg.json` text pinned), `test_ls_h_is_a_solver`,
  `test_monitor_books_exact_hessian_products_at_four`; the existing tests unchanged.
- Checks: ran `ruff check`, `ruff format --check`, `bash -n`, `py_compile`; pytest
  `test_burgers_fno.py` on the Mac in a throwaway `uv` environment (PyPI JAX, Flax,
  DM-Haiku, SciPy; not the pixi lock, which is linux-aarch64 + CUDA): 19 passed, the Haiku
  bit-identity tests included; the default path's `oracle_calls` and `passes` against
  `main`'s on 20,000 random counts: identical. No Rust changed. Pending: the VM smoke (5
  steps) and the 650-step seed-42 run (the plan's "Pending runs"), then
  `docs/replication/results/CP1.4.md` with D3's verdict.
- Decisions: none.
- Review: plan review PASS (advisories: the cap 600 → 650, copying the run directories out
  before the worktree is removed, a README line; all fixed); code quality APPROVE with
  findings (F1–F6: the `exact_hessian` boolean replaced by the `Product` record, one solver
  table, `oracle_rule` testable and pinned, the README paragraph; all fixed).
- Existing outputs: unchanged (the existing solvers' options, `gauss_newton` and
  `oracle_rule` text the same; the cost arithmetic identical, shown above). No Rust.
- Follow-ups: CP1.4's run and results (its roadmap line).

## 2026-12-07: P0 gate
- Done: gate report `docs/replication/gates/P0.md`: the gate met (PETScML on the VM's GPU in
  f64, no fallback; 549,569 parameters asserted; the shared layout for all four solvers;
  seconds per step TR-GN 0.73, LS-GN 0.56, L-BFGS 0.051, REF 0.029; `replication_plots`
  over both code bases rechecked on `main` `44f8bb5`, CO1.3's rows equal CP0.3's table).
  Closed 2026-12-07 on the author's sign-off (D10). The proposal at draft 0.2 (C3) with the
  risks' status after P0 (C1); CP4.1's probe records CG iterations (C2); CP1.5 added (Q4,
  Q5).
- Tests: none (no code).
- Checks: `replication_plots` (release) over CP0.2's probe runs and CO1.3's A1 and G0;
  `main`'s CI for each P0 PR (green; the failures after #211, an apt timeout, and after
  #220, operators CM1.7f's flaky test, outside the code P0 changed).
- Decisions: D10 signed off 2026-12-07 (C1–C3, Q3–Q5 as recommended; Q2 no report made).
- Review: thermo-nuclear review of the milestone BLOCKED on B1 (three CSV-by-column readers
  in `runs/`), taken into CP1.5 with findings 1, 2 (minimum) and 5 and the Metal check of
  CP0.4b; findings 3 and 4 and the `runs/mod.rs` split as notes. Report
  `docs/code-quality/thermo-nuclear-review-2026-12-07-replication-P0-gate.md` (git-ignored).
- Existing outputs: not touched (docs only).
- Follow-ups: CP1.5; the L-BFGS rerun (CP1.1's); two flaky tests passed to their lanes
  (optimisers' and operators' progress logs, 2026-12-07).

## 2026-12-07: CP1.1 follow-up: the L-BFGS rerun
- Done: L-BFGS to 10⁴ steps without `blmvm`'s 4,000-evaluation default (`main` `44f8bb5`,
  `tao_max_funcs` −3), on the VM's GPU 0 at the author's go: TAO −2 (the cap), best test
  metric 7.11e-5 at step 9,585 (legend 9.0e-5), final 7.12e-5, train loss 1.14e-10 (theirs
  1.2e-10), 623 s, 40,394 oracle calls, 1,127 MiB; plateau 4 steps from the initial point
  (below 0.5 at step 4), as the capped run. `docs/replication/results/CP1.1.md` updated
  (table regenerated by `replication_plots` with all five runs, the reader now from the
  initial point since CP0.4a; D3, curves, thresholds, reproduce command).
- Tests: none (no code); the evidence is the run directory and `replication_plots`' table.
- Checks: ran `replication_plots` on the five runs. No Rust or Python changed.
- Decisions: L-BFGS's D3 verdict signed off 2026-12-07 (the author): "accuracy reproduced;
  plateau not reproduced from our initialisation", as REF, TR-GN and LS-GN.
- Review: docs-only follow-up; numbers recomputed from the run files.
- Existing outputs: not touched.
- Follow-ups: none.

## 2026-12-07: CP1.3 A start like Fig. 1's (H6)
- Done: `tools/petscml/init_survey.py`, the forward-pass survey (no PETSc) of 11 candidate
  initialisations at seeds 42–51, in a throwaway CPU environment with the lock's versions
  (`uv run --no-project`, Python 3.12, jax/jaxlib 0.12.1, flax 0.12.12, numpy 2.5.5, scipy
  1.17.1); `burgers_fno.py --init he` (dense kernels from Haiku's `VarianceScaling(2.0)`,
  spectral weights unchanged): test metric 2.973, ‖ŷ‖ / ‖y‖ 2.51 at seed 42, nearest Fig. 1's
  2.5 (1.35–4.48 over the ten seeds); `INIT` in `vm_burgers_probe.sh`. Results
  `docs/replication/results/CP1.3.md`, plan `docs/replication/tasks/CP1.3.md`. The model
  already imported without PETSc; nothing factored out. Mac part 2026-12-04; the VM runs
  2026-12-07 (GPU 1, at the author's go): from 2.973, TR-GN-he best 9.84e-5 (SNES 3 at step
  498, the relative gradient stop, looser from the larger first gradient), LS-GN-he 1.82e-4
  (SNES 3 at step 349), L-BFGS-he 2.47e-4 (cap, still falling); plateau 1, 1, 3 steps. H6
  not supported by this draw; H7 not tested (smallest ‖ŷ‖ / ‖y‖ along the runs 0.87–0.92).
- Tests: `test_the_default_initialisation_is_unchanged` (the default's seed-42 hash per JAX
  backend, the description literal, the flag's default), `test_he_is_haikus_variance_scaling_bit_for_bit`,
  `test_he_changes_only_the_dense_kernels`.
- Checks: ran pytest (18 passed, lock's versions, CPU), the survey (reproduced by both
  reviewers), `ruff format --check` (clean), `ruff check` (18 findings, all pre-existing and
  the same at `1fced52`; new code clean), `bash -n`. No Rust. `replication_plots`
  (release) over the three runs and CP1.1's.
- Decisions: the author, 2026-12-07: `--init he` signed off as CP1.3's start.
- Review: plan review PASS (advisories: the ruff wording, fixed; the rest noted); code
  quality APPROVE with findings: F1 the field `init` shadowed `nn.Module.init` → renamed
  `weight_init`; F4, F5, F7, F8 fixed; F2, F3 (one record per option), F6 (a shared test
  helper) left, noted in the PR.
- Existing outputs: unchanged bit for bit: `main`'s module and the branch's give equal
  hashes at seeds 0, 42, 43 on the Mac; the default's description, run name and command
  line unchanged. Found: the same seed draws differently on the VM's GPU and the Mac's CPU
  in the last bits (`init_sha256` `ee364c50…` against `582cad03…`).
- Follow-ups: none new; CP1.2 and CP2.1 as planned (another kind of large start would
  be a new task for the author to add).

## 2026-12-07: CP1.5 Tidy `runs/` and the shared layout
- Done: P0 gate's B1: one CSV-by-column reader, `runs/csv.rs::read_columns<T>`, under
  `curve.rs` (a wrapper adding the file's path) and `gn_steps::sum_passes`; `costs()` and
  `normalizers()` on `optional_config`. Finding 5: a shared-layout run stopped mid-epoch
  reads to its last complete epoch (the epoch after the last `metrics.csv` row dropped;
  other gaps still errors). Finding 2: `run_costs` warns on an unreadable `initial.json`.
  `initial.json` in `artifacts()`. Finding 1: `tests/fixtures/replication/writer/`, made by
  `burgers_fno.py`'s `RunWriter` and `Monitor` (`initial`, a stopped REF-like run), checked
  byte for byte by pytest and read by `cargo test`. The roadmap's layout paragraph
  corrected (our runs write no `steps.csv`; stopped runs; the fixture). Plan
  `docs/replication/tasks/CP1.5.md`.
- Tests: new `read_columns_by_name_with_empty_and_missing_fields_none`,
  `artifacts_include_initial_json`, `a_trailing_incomplete_epoch_is_dropped`,
  `reads_the_writers_fixture`, pytest `test_writer_fixture_is_current`. Existing `runs/`
  tests unedited but one input: `epochs_must_match_between_metrics_and_steps`'s "extra"
  case gains a row `3,1` (finding 5 makes the old input valid), its assertion unchanged
  (agreed with the orchestrator).
- Checks: ran fmt, the four clippy runs (with datagen), `cargo doc`, `cargo test` (566 +
  integration), `cargo test --features datagen` (670 + integration), pytest (16 passed; a
  uv environment with the docstring's pins; ruff format clean, ruff check's 18 findings the
  same on `main` with ruff 0.17.6). Metal (Q5): `cargo test --features metal --test
  gpu_parity` 9 of 9; a 2-epoch `train_burgers --features metal` on this branch and on
  `fe90a72` (each with its own target directory): `metrics.csv` equal without
  `epoch_time_s`, `model_cfg.json` and `data_cfg.json` identical, `train_cfg.json` differing
  only by `"incremental": null` (operators CM1.7f, #223, after `fe90a72`), `costs.json`
  equal but for commit and times. CP0.4b's pre-training evaluation changes nothing on Metal.
- Decisions: none.
- Review: plan review PASS (advisories: the wrapper now prefixes the path on every I/O
  error, `normalizers()` reads y before x; the flaky L-BFGS test seen again, already with
  the optimisers lane). Code quality APPROVE (nits fixed: the gap test's helper, doc
  wrapping).
- Existing outputs: unchanged: `fno_bit_identity` dumps `cmp`-equal to `main`'s (4 of 4,
  separate target directories); CP0.3's table regenerated line for line; CP0.2's probe runs
  read as in the gate report.
- Follow-ups: notes for the next task that touches `runs/` (the code-quality review's F1–F3:
  rows as `[Option<T>; N]`, one line-numbered error helper, one `InvalidData` helper;
  `runs/mod.rs` at 937 lines), with the P0 review's findings 3 and 4 already in CP1.5's
  roadmap line.

## 2026-12-07: CP1.4 LS-H on the VM, results
- Done: the smoke (5 steps, EXIT 0, 2,178 MiB) and the 650-step seed-42 run from CP1.1's
  initialisation, at the author's go (the orchestrator, GPU 0, `f55f134`): SNES −5 (the
  cap), 1,812 s, 2.78 s a step, 166,171 oracle calls, 2,183 MiB. Best test 1.319e-4 at
  step 620 (legend 1.2e-4: ×1.10), train loss 4.1e-11 (theirs 2.8e-10). Epochs 1–4 stall
  at 0.819: CG stops after one iteration under Eisenstat–Walker's loose ν and the
  backtracking line search shrinks the step to α ≈ 9e-13 three times; below 0.5 at epoch 6
  (D5: 6 steps, LS-GN's 2, Fig. 1's ~40–50). `docs/replication/results/CP1.4.md` with
  `replication_plots`' table beside CP1.1's four (L-BFGS: the rerun). `origin/main`
  (`50c0ee0`) merged in (roadmap and progress conflicts, both sides kept).
- Tests: none new (no code since the Mac part); the evidence is the run directories.
- Checks: `replication_plots` (release) over the five runs; the numbers in the results
  file recomputed from `steps.csv` and `metrics.csv`.
- Decisions: D3's verdict for LS-H signed off 2026-12-07 (the author): "accuracy
  reproduced; plateau not reproduced from our initialisation", as CP1.1's four.
- Review: docs-only update to the task's PR.
- Existing outputs: not touched.
- Follow-ups: why the one-iteration CG direction does not descend (the LMVM preconditioner
  after an indefinite first step a candidate): CP2.2's line (H2); our
  oracle calls per epoch about 2× Fig. 1's (LS-H and LS-GN), recorded in the results.

## 2026-12-08: CP2.4a Our oracle calls by PETScML's whole rule
- Done: `RunDir::curve` counts each Gauss–Newton step's objective evaluations s (its ρ check
  and backtracking trials, 1 × B/N) in our runs' oracle calls, as signed off 2026-12-03 on
  CP0.3's PR. `gn_steps.csv` has no column for s, and adding one would change a training
  output, so s is recovered from the row's passes: s = forward − backward − 2 (k + adjoint
  check), k = `cg_iterations` + the warm start's r₀ product + a negative-curvature stop's
  last product (`RunCurve`'s docs). An unexplained row (s < 0) or an unknown `cg_stop` is
  an error. CP2.4 split into CP2.4a and CP2.4b. Plan `docs/replication/tasks/CP2.4a.md`.
- The derivation checked against CG's iterate selection (iterates kept at ⌈1.3ʲ⌉ and the
  last, evaluated from the last back to the accepted one) on every `gn_steps.csv` under the
  main checkout's `runs/`: 57 files, 13,270 rows, all equal (a scratch script, not
  committed); every one of those runs (but one voided run) read by `replication_plots`
  without error.
- New oracle calls (CO1.3's runs, `replication_plots` on `main` against this branch):
  G0 20,322 → 20,436; G0-6T 130,100 → 131,039; G0-6T seed 43 130,432 → 131,399; seed 44
  128,338 → 129,264; G0-200-6T 24,845 → 24,968; G5 21,364 → 21,494. At μ = 0 every step
  takes one objective evaluation (+1 × B/N a step, no backtracking); G5 backtracks on a few
  steps (+130 over 122 steps). Under 1 % of the count; A1, A1-6T and PETScML's TR-GN rows
  byte for byte equal.
- Tests: `reads_our_gauss_newton_run` and `reads_our_initial_point` on the updated fixtures
  (`ours_gn*`: forward passes consistent with the rule, one step backtracking; costs.json
  forward 51); new `objective_evaluations_are_recovered_from_the_passes` (step 0, warm
  starts, a negative-curvature stop, a rejected step, Hutchinson probes, the adjoint check,
  a ZeroRhs step keeping the warm start, a repeated step 0, the error cases), its runs
  written by `append_gn_step` and `append_metrics`.
- Checks: ran fmt, the four clippy runs (with datagen), `cargo doc`, `cargo test`,
  `cargo test --features datagen`; `fno_bit_identity` dumps on `main` and the branch
  (separate target directories): 4 of 4 `cmp`-equal; `replication_plots` before and after.
  No Metal (no backend code touched).
- Decisions: the author, 2026-12-08: CP2.4b uses CO1.3's existing G0 runs (seeds 42–44,
  939/967/926 steps), no new VM runs.
- Review: plan review FAIL → fixed: the warm start survives a ZeroRhs step (`step.rs` never
  clears it; no recorded run has one), the new counts recorded here; advisories taken (the
  roadmap's "our Gauss–Newton rows", a ZeroRhs test). Code quality APPROVE with findings:
  F2 (`cg_stop` checked), F4 (step 0 resets the warm start), F5 (tests through the writers)
  fixed; F1 and F3 left as follow-ups.
- Existing outputs: unchanged bit for bit (the dumps above); the intended change is the
  oracle-calls axis of our Gauss–Newton runs in `replication_plots`.
- Follow-ups: CP2.4b (roadmap); the pass rule next to the step that makes it (F1) and a
  typed `gn_steps.csv` row reader (F3), in CP2.4a's roadmap line.

## 2026-12-08: CP2.4b The comparison and H4's verdict
- Done: `docs/replication/results/CP2.4.md` from runs already on the Mac (the author,
  2026-12-08: no VM runs): CO1.3's 6T G0 at seeds 42–44 (939/967/926 steps) and A1 6T beside
  CP1.1's four solvers, CP1.3's three `he` runs and CP1.4's LS-H, by `replication_plots`
  with CP2.4a's counting; threshold crossings on the four axes; our λ ramp against TR-GN's
  δ ramp. Plan `docs/replication/tasks/CP2.4b.md`.
- Findings: H4 ruled out as the cause of Fig. 1's plateau (a full-batch epoch is one step in
  both code bases; every full-batch run leaves the zero level in 0–6 steps, ≤ 8.3 s). G0
  tracks TR-GN and LS-GN step for step to 1e-3 (21 steps to 1e-2, 41–42 to 1e-3), then
  falls behind (best 1.17–1.56e-4 against 3.58e-5; f32 against f64 not tested); about 2×
  their oracle calls a step and 2.7× their seconds a step (7.6 s against 2.8 s). λ from 1 by 2/3 a step (floor
  1e-8 at steps 54–72) and δ doubling from 0.2 hold the first 2–4 steps short in the same
  way: H1's mechanism in both forms, a few steps long.
- CP2.1's 18 runs (theirs at seeds 42–44, default and `he` starts; `runs/1d_burgers_petscml_seeds/runs/`)
  added after the first review, at the orchestrator's request: plateaus 0–5 steps (≤ 2.5 s)
  at every seed; G0 to 1e-3 in 41–42 steps against their 36–53; G0's best 3.9× TR-GN's
  seed mean; the verdict unchanged. Our runs have
  no initial point (pre-CP0.4b), so our plateau is a lower bound by one step; our memory
  column is whole-device sampling (CO1.3's caveat).
- Tests: none (docs only).
- Checks: `replication_plots` (release) over the 14 runs; the crossing points from
  `RunDir::curve` by a scratch program, their final oracle counts equal to the table's.
- Decisions: none new.
- Review: plan review FAIL → fixed: the seconds claim (the second-order solvers lead from
  1e-3, not 1e-2); advisories taken (the 1e-3 oracle range with LS-H, TR-GN's step 0 not a
  boundary stop, 7.6 s a step, the release-step details, G0 seed 42's memory exception, our
  plateau seconds without the first step). Docs only, so no code-quality review.
- Existing outputs: not touched (no code).
- Follow-ups: none.

## 2026-12-08: CP2.1 Seeds and the zero-output level
- Done: `burgers_fno.py` logs the projection's kernel norms (`fc1_weight_norm`,
  `fc2_weight_norm`) per step and in `initial` (a layout addition, recorded in the
  roadmap; the writer fixture regenerated); `vm_burgers_probe.sh` takes `SEEDS`. The VM
  runs (2026-12-08, the orchestrator, GPUs 0 and 1): TR-GN, LS-GN and L-BFGS at the
  published setting at seeds 42–44 from `haiku` and from `he`, 18 runs. Results
  `docs/replication/results/CP2.1.md`. Plateau (D5) from `haiku` 3, 3, 3 (TR-GN), 2, 2, 2
  (LS-GN), 4, 5, 4 (L-BFGS) steps; from `he` 0–4. From `haiku` Fig. 1's order, LS-GN < TR-GN < L-BFGS,
  at a fifth to two fifths of its length; from `he` shorter, the order lost. Best test metric from `haiku` within a factor
  1.25 of the legend at every seed; from `he` 2.9–4.8 times worse (four of six GN runs stop
  at SNES's relative gradient stop). H6's seed part: not supported. H7: the `haiku` start is
  at ‖ŷ‖ / ‖y‖ 0.03–0.09 with ‖fc2‖ 0.81–0.94, its drawn size, so the near-zero output is
  not H7's small projection; the solvers leave in 2–5 steps; not tested, not refuted, and
  CP2.5's scaled `fc2` is the test. Found: A100 reruns of seed 42 (same draw) differ from
  steps 1–8 on, while the plateau statistic repeats; one rerun's spread is as large as the
  seeds'.
- Tests: `test_projection_norms` (against NumPy), `test_run_writer_columns_and_rows`
  extended (the norms on every full-batch step), `test_writer_fixture_is_current` on the
  regenerated fixture, Rust `reads_the_writers_fixture` unchanged.
- Checks: ran pytest (24 passed, the lock's versions, CPU; after both merges of
  `origin/main`), `cargo test --lib neural_operators::runs` (34 passed), ruff format (clean),
  ruff check (18 findings, the same as `main`'s), `bash -n`; `replication_plots` (release) over
  the 18 runs; an independent check of the results' numbers against the run files.
- Decisions: the author, 2026-12-08: we have the model (Li et al.'s FNO; counts 549,569 and
  6,558,537 match), Haiku's initialisation and pasc.py's settings unchanged. Found 2026-12-08:
  no FNO driver in any commit of gitlab.com/stefanozampini/petscml (main or develop); develop
  fixes the packaging and petsc4py 3.26 issues; the paper predates the first public commit
  (80717a49, 2024-05-30).
  CP2.1's start (both `haiku` and `he`) chosen in the plan, accepted by the orchestrator.
- Review: plan review PASS (advisories fixed or noted: long lines, CP1.4's citation, the
  `initial` norms confirmed by the runs, the weak evidence of three seeds stated); code
  quality APPROVE with findings, all four fixed (one source for the column names,
  `STEP_EVAL_COLUMNS`, two rewrapped lines).
- Existing outputs: unchanged: the default draw's hash test passes; existing columns and
  run names unchanged; seed 42's `init_sha256` and `initial` equal CP1.1's and CP1.3's.
- Follow-ups: none new; CP2.5 reads its result against CP2.1's `haiku` baseline (in its
  results' H7 section). The rerun nondeterminism bears on CP2.2's one-seed ablations: a
  difference smaller than a rerun's is not an effect (a sentence in CP2.2's roadmap line).

## 2026-12-08: CP2.2 The globalisation ablations (H1–H3), Mac part
- Done: TR-GN's radius per step without a getter: `tr-gn` runs with PETSc's `-info
  <run dir>/petsc_info.log:snes` (`TrialLog`); every trial of 3.25.6's `SNESSolve_NEWTONTR`,
  rejected ones included, prints `rho=…, delta=…` and PetscInfo flushes each line, so the
  monitor reads the step's trials: `delta` (the accepted trial's radius, `%g`), `rho`,
  `backtracks` (rejected trials). CG values made reliable: a KSP monitor counts the solves
  (not `setPostSolve`: SNES's Eisenstat–Walker owns that slot), checked against the log; at
  the Cauchy point `cg_stop` is `cauchy`, the CG columns empty. `--set KEY=VALUE` over
  `pasc.py`'s options (recorded, named in the run); `SET` in `vm_burgers_probe.sh`;
  `vm_cp2_2.sh` (smoke, queues a and b: TR-GN δ₀ 0.2/2/10 and the cap 10³; LS-GN ν₀ 0.1,
  0.01; LS-H ν₀ 0.1 and from `he`; L-BFGS history 5, scaling scalar and none). Plan
  `docs/replication/tasks/CP2.2.md`.
- Tests: `test_tr_trials_reads_petscs_messages`, `test_tr_step_takes_the_accepted_trial`,
  `test_tr_step_at_the_cauchy_point_has_no_cg_values`, `test_tr_step_refuses_a_mismatch`,
  `test_trial_log_reads_each_steps_trials_as_petsc_appends_them`,
  `test_set_overrides_pascs_options`; the existing tests unchanged.
- Checks: ran pytest (29 passed; uv environment at the lock's pins, CPU;
  `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-2` for the `replication_plots` test), `ruff format
  --check` (clean), `ruff check` (the same 18 findings as `main`), `bash -n`, a dry run of the
  queue on a fake interpreter. Pending: the VM smoke and queues (the PETSc path runs only
  there).
- Decisions: none.
- Review: plan review PASS (advisories fixed or noted in the plan); code quality APPROVE with
  findings (1–3, 5–8 fixed; 4, the parser's own module, left).
  Report `docs/code-quality/thermo-nuclear-review-2026-12-08-replication-cp2-2.md` (git-ignored).
- Existing outputs: not touched; runs without `--set` keep their command line, options and
  values (TR-GN's rows gain `delta`, `rho`, `backtracks` and lose stale CG values on Cauchy
  steps); the writer fixture unchanged (its test passes byte for byte).
- Follow-ups: the VM runs and `docs/replication/results/CP2.2.md` (this task); L-BFGS's
  curvature pairs per step need `MatLMVMGetUpdateCount` through ctypes if H3's verdict needs
  them (in the plan).

## 2026-12-08: CP2.2 on the VM, results
- Done: the smoke and the two queues at the author's go (the orchestrator; `e325e16`; queue a
  GPU 0, queue b GPU 1, each after CP2.1's): 11 runs, all EXIT 0 at their caps.
  `docs/replication/results/CP2.2.md`: `replication_plots`' table with the seed-42 baselines
  (CP1.1, the L-BFGS rerun, CP1.4, CP2.1's reruns), the per-step evidence of proposal §5, and
  the verdicts. Plateau (D5) 2–6 steps in every ablation. H1 ruled out (at most a step: δ₀ 2
  or 10 leaves a step sooner; δ ≤ 2.5 everywhere, so the cap 10 never binds). H2 ruled out
  (LS-GN leaves at step 1 at ν₀ 0.9, 0.1, 0.01; LS-H's stall at steps 1–3 is identical at ν₀
  0.1, ν there being Eisenstat–Walker's 0.8, and absent from `he`). H3 ruled out (3–4 steps
  at history 5 and diagonal, scalar or no scaling; best test ×2.1–4.6 worse).
- Tests: none new (no code); the evidence is the run directories.
- Checks: `replication_plots` (release, `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-2`) over
  18 runs; the per-step numbers recomputed from `steps.csv`; rerun noise measured: reruns at
  identical settings agree to relative 1e-12 up to step 3 (TR-GN), 5 (LS-GN), 44 (L-BFGS),
  so every plateau comparison is deterministic and best metrics carry about ±10% noise.
- Decisions: none.
- Review: docs-only update to the task's PR; numbers recomputed from the files.
- Existing outputs: not touched.
- Follow-ups: why LS-H's one-iteration directions do not reduce φ (left as a note in the
  results: the stall does not occur from Fig. 1-like starts); L-BFGS's curvature pairs (a
  ctypes call to `MatLMVMGetUpdateCount`, only if a later verdict needs them).

## 2026-12-08: CP2.6 Tidy `runs/` (the recorded follow-ups)
- Done: added to P2 by the author 2026-12-08 and done the same day (plan
  `docs/replication/tasks/CP2.6.md`). CP1.5's F1–F3: `csv::read_columns<T, N>` returns
  `[Option<T>; N]` rows that callers destructure, `read_required_columns`, `bad_row` the one
  line-numbered error and `invalid_data` the one `InvalidData`; `runs/mod.rs` split by
  concern (937 → 645 lines: `model.rs` new, the rest into `csv`, `gn_steps`, `lbfgs_steps`,
  `costs`, `checkpoint`). CP2.4a's F1: the pass costs named once in
  `optim/gauss_newton/step.rs`, and `ObjectiveEvaluations` / `StepPasses` there, which own
  CG's product count and the warm start, so `curve.rs` holds neither; `step.rs`' tests in
  `step/tests.rs`. CP2.4a's F3: `gn_steps::read_rows`, typed rows read once.
- Tests: `objective_evaluations_counts_the_steps_phi_evaluations` (real steps: Hutchinson,
  the adjoint check on and off, warm starts, rejected steps; an `ObjectiveEvaluations` fed
  the reports alone equals the Φ evaluations counted in `select`, and its warm start the
  optimiser's), `objective_evaluations_keeps_the_warm_start_through_zero_rhs`,
  `read_required_columns_refuses_empty_fields`, `read_rows` in the writer's round trip. The
  existing `runs/` tests unchanged (bodies byte for byte; `mod.rs`' test imports and the
  `read_columns` test's call shape only).
- Checks: ran `cargo fmt -- --check`, `cargo clippy --no-deps -- -D warnings`, `--examples`,
  `--all-targets`, `--features datagen --all-targets`, `cargo doc --no-deps`, `cargo test`,
  `cargo test --features datagen` (results in the PR); `replication_plots` on each of the
  105 run directories of the main checkout with `gn_steps.csv` or `steps.csv`, `main`
  (`1e9afd4`) against the branch in separate target directories: tables and logs
  identical; `fno_bit_identity` dumps `cmp` equal (4 of 4). Not run: Metal (not
  backend-sensitive). No recorded run has a `ZeroRhs` row, so that branch is covered by
  the unit tests only.
- Decisions: none.
- Review: plan review PASS (advisories: the error-text list completed in the plan, a warm
  assertion added); code quality round 1 BLOCKED (`step.rs` past 1,000 lines → tests to
  `step/tests.rs`; F1, F2, F3, F5, F6 fixed), round 2 APPROVE (nits N1, N3 fixed). Reports
  `docs/code-quality/thermo-nuclear-review-2026-12-08-replication-cp2-6{,-r2}.md`
  (git-ignored).
- Existing outputs: unchanged bit for bit (the dumps, the 105 tables). Error texts kept but
  for `gn_steps.csv` rows our writer never writes (listed in the plan).
- Follow-ups: `CgStop: FromStr` in `cg.rs` with a round-trip test (F4; CP2.6's roadmap
  line); `runs/mod.rs`' tests to `runs/tests.rs` beside the methods they test (left so the
  unedited tests show no behaviour change; a note, not a task).

## 2026-12-08: CP2.5 The zero-output start (H7), Mac part
- Done: `burgers_fno.py --fc2-scale c` (any solver; finite c > 0, 0 refused): `fc2`'s initial
  kernel and bias times c after the draw, every other leaf as drawn; at c = 1 nothing is
  multiplied, so the draw, `init_sha256`, `model.init` and the run name are the old ones;
  otherwise `model.init` ends `; fc2 kernel and bias x <c> (CP2.5)` and the run name carries
  `fc2-<c>`. `FC2_SCALE` in `vm_burgers_probe.sh`; `vm_cp2_5.sh` (smoke; queue a c = 1e-1,
  1e-2; b 1e-3, 1e-4; TR-GN, LS-GN, L-BFGS and REF at seed 42, CP1.1's caps; `seeds <c>`,
  43–44 at one c). Plan `docs/replication/tasks/CP2.5.md`.
- Tests: `test_fc2_scale_scales_only_fc2` (`haiku`, `he`), `test_fc2_scale_shrinks_the_output`,
  `test_fc2_scale_name_and_refusals`; `test_the_default_initialisation_is_unchanged` extended
  to the flag's default.
- Checks: pytest 34 passed (uv environment at the lock's pins, CPU;
  `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-5` for the `replication_plots` test); `main`'s
  module and the branch's give equal hashes at seeds 0, 42, 43 for `haiku` and `he`, and the
  same default text; `ruff format --check` clean, `ruff check` the same 18 findings as
  `main`; `bash -n` on both scripts; a dry run of every queue on a fake interpreter. Pending:
  the VM smoke, queues a and b, then possibly `seeds` (the PETSc path runs only there).
- Decisions: none.
- Existing outputs: none changed (the default path is the old one, by the hash test).
- Follow-ups: the VM runs and `docs/replication/results/CP2.5.md` (this task).

## 2026-12-08: CP2.5 on the VM, results
- Done: the smoke and queues a (c = 1e-1, 1e-2, GPU 0) and b (1e-3, 1e-4, GPU 1) at the
  author's go (the orchestrator): 16 runs, all EXIT 0 at their caps, no unused PETSc option.
  `docs/replication/results/CP2.5.md`: `replication_plots`' table beside the c = 1 baselines
  (CP2.1 seed 42, CP1.1's REF), the per-step test metric, ratio, ‖fc1‖, ‖fc2‖, δ or α through
  each window, and H7's verdict. Starts as constructed (test 1.000–1.003, ratio c × 0.0303,
  ‖fc2‖ c × 0.875). Plateau (D5) TR-GN 3, 4, 4, 4; LS-GN 3, 2, 1, 1; L-BFGS 4, 3, 3, 3; REF 1
  epoch, at c = 1e-1 … 1e-4. The first step goes almost wholly into `fc2` (TR-GN: the δ₀ 0.2
  Cauchy step, ‖fc2‖ 0.2; LS-GN: a full GN step, ‖fc2‖ 3.04); ‖fc1‖ 9.93 throughout. H7
  weakened: the Gauss–Newton matrix is singular only in the inner layers' directions, not
  in `fc2`'s. Best test metrics within the reruns' noise of c = 1.
- Tests: none new (no code).
- Checks: `replication_plots` (release, `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-5`) over 20
  runs; the per-step numbers from `steps.csv`, `metrics.csv` and `train_cfg.json`.
- Decisions: the seeds step (43–44) not taken, a judgement against the plan's literal
  condition (TR-GN 4 > 3): the extra step is TR-GN's radius-limited first step,
  deterministic and seed-independent, not a stall. In the results and the PR; the queue
  stays ready (`vm_cp2_5.sh seeds … 1e-3`) if the author wants it. Signed off 2026-12-09
  by the author (sign-off question 1): the seeds step is not run.
- Existing outputs: not touched.
- Follow-ups: CP2.3 takes H7's verdict with CP2.1's and this evidence.

## 2026-12-08: CP4.3 Navier–Stokes in Rust: data and model
- Done: `NavierStokesConfig` and `load_navier_stokes` (`data/loaders/navier_stokes.rs`),
  Li et al.'s `fourier_3d.py` split of `u` `[N, 64, 64, 50]` (train from the start, test
  from the end, the inputs encoded and repeated over the 40 output times, targets physical);
  `NavierStokesFiles` (N1200, N5000) in the catalogue; `fourier_3d.py` (commit
  `fd7b0ded5370`, 2021-08-16, found through forks of zongyi-li/fourier_neural_operator, sha256
  `d780ef1a…aa27`) as an `FNO<5>` config in `examples/train/fourier_3d.rs`, shared by
  `train_navier_stokes` (AdamW at PETScML's reference) and `tests/navier_stokes_fno.rs`. Its
  time-only end padding of 6 is `domain_padding` [0, 0, 0.075], 3 at each end. CP4.1's
  *Needs* waived by the author for the Rust code only.
- Tests: the loader's four unit tests on a synthetic index-encoded field, its `#[ignore]`d
  `reads_the_n1200_file` against scipy's values (run, release, passed); the parameter count
  6,558,377 = 6,558,537 − 4 · 2 · 20 and the space-time shape.
- Checks: `/verify` (`CARGO_TARGET_DIR=~/sciml-rs-target/cp4-3`): fmt, clippy (lib,
  examples, all targets, datagen all targets), `cargo test`, `cargo test --features datagen`,
  `cargo doc`. Smoke on the Mac (M2 Pro): Metal failed in the first epoch (macOS's GPU
  watchdog, "Impacting Interactivity"); Flex passed, 5 epochs on 100 / 20 in 4,737 s, peak
  12.5 GB, test relative L² 0.5654 → 0.5454.
- Decisions: the parameter count, signed off 2026-12-08 (the author, through the
  orchestrator): "Q1 accepted as recommended: the test asserts 6,558,377, written as
  6,558,537 - 4*2*20" (the four `BatchNorm3d(20)` built but never called). Pending: question
  2, the N5000 file's MAT version (in the plan).
- Review: plan review FAIL on one blocker (a clippy `excessive_precision` literal, fixed);
  N5000 format and test-grid advisories fixed in the docs. Code quality APPROVE with findings
  (F1, the config written twice, fixed by `examples/train/fourier_3d.rs`; F2 a follow-up;
  F3 left). Report `docs/code-quality/thermo-nuclear-review-2026-12-08-replication-cp4-3.md`
  (git-ignored).
- Existing outputs: bit for bit (`fno_bit_identity`'s four dumps `cmp` equal, `main`
  1e9afd4 and this branch in separate target dirs); the change is additive.
- Follow-ups: the N5000 download, hash and MAT version (CP4.1's line); the 6.6 GB of repeated
  inputs at 1,000 samples (CP4.4's line); CP4.2's 160 null directions (CP4.2's line); F2,
  `common::create_run` / `finish_run` for the five training examples' shared tail (a
  library-side follow-up, not replication's).

## 2026-12-09: CP1.2 The hybrid, Mac part
- Done: Fig. 2 read from the paper (k ∈ {0, 1, 10, 20, 80}; five panels, best test metric per
  curve to about ±15 %, in the plan). `burgers_fno.py`: `--save-epochs K ...` (REF writes its
  parameters after epoch K to `ref-epoch<K>.npz`, every leaf by name, f64), `--start <file>`
  (a full-batch solver starts from them; names and shapes checked; `model.start` and the
  start's hash as `init_sha256`; run name tag `from-ref-epoch<K>`); `START` and `SAVE_EPOCHS`
  in `vm_burgers_probe.sh`; the queue `vm_cp1_2.sh` (smoke, ref, a: TR-GN and L-BFGS, b:
  LS-GN, c: LS-H). Plan `docs/replication/tasks/CP1.2.md`. CP1.2's role recorded: no start of
  ours plateaus (CP1.1, CP1.3, CP2.1, CP2.2, CP2.5), so it is Fig. 2's replication and
  CP2.3's input, not H7's test.
- Tests: `test_saved_params_load_bit_for_bit`, `test_load_params_refuses_another_model`,
  `test_start_and_save_epochs_names_and_refusals`, `test_ref_saves_the_epochs_asked`; the
  existing tests unchanged. After merging CP2.5 (#239): `--fc2-scale` other than 1 refused
  with `--start` (the start file is the parameters), a case in the refusals test.
- Checks: ran pytest (34 passed; uv environment at the lock's pins, CPU;
  `CARGO_TARGET_DIR=~/sciml-rs-target/cp1-2` for the `replication_plots` test), `ruff format
  --check` (clean), `ruff check` (the same 18 findings as `main`), `bash -n`, a dry run of
  every queue and of the probe's default command line on a fake interpreter. Mac smoke (no
  PETSc on the Mac): one AdamW epoch at REF's settings in plain Optax on the Burgers data
  (test metric 1.026 → 0.0617, CP1.1's REF 0.060), saved and loaded into a fresh draw: same
  hash and test metric. Pending: the VM smoke and queues (the PETSc path runs only there).
- Decisions: the author, 2026-12-09: the *Needs* clause "the hybrid needs a plateau to
  avoid" dropped (CP1.2 runs as Fig. 2's replication and CP2.3's input, not H7's test); LS-H
  added as queue c. Both as recommended.
- Review: plan review PASS (advisories fixed: a missing `--start` file refused in
  `parse_args`, the plan's `model.start` wording, the epoch numbering of `ref-epoch<K>` against
  `metrics.csv` stated; the GPU per queue is in the PR's commands); code quality APPROVE with
  findings (F1 `save_files` built once, F2 `--init` refused with `--start` and `model.init`
  "from <file>", F3, F4 the smoke stops if REF fails: fixed; F5, F6 notes). Report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-replication-cp1-2.md` (git-ignored).
- Existing outputs: unchanged; without the new options the draw, run name, config and probe
  command line are today's (the default draw's hash test, the fixture byte for byte, the
  probe's dry run).
- Follow-ups: the VM runs and `docs/replication/results/CP1.2.md` (this task).

## 2026-12-09: CP1.2 on the VM, results
- Done: the smoke, `ref` and queues a, b, c at the author's go (the orchestrator): REF 80
  epochs saving `ref-epoch{1,10,20,80}.npz`, then TR-GN, LS-GN, L-BFGS and LS-H from each, 16
  runs, all EXIT 0 at their caps, no unused PETSc option. Each hybrid's initial test metric
  equals REF's row for its epoch exactly; REF's rerun repeats CP1.1's to 4.2e-9 over 80
  epochs. `docs/replication/results/CP1.2.md`: `replication_plots`' table with the k = 0 runs
  (CP1.1, the L-BFGS rerun, CP1.4); best test metric against Fig. 2: within a factor 2 at 15
  of 20 (solver, k), the other 5 (TR-GN k = 80, LS-GN k = 10 and 80, LS-H k = 10 and 80)
  better by more than 2, none worse; no plateau at k ≥ 1 (Fig. 2 neither); relative to k = 0,
  k = 1 gives LS-GN 0.81 and LS-H 0.54 (Fig. 2: 0.90, 0.62), k = 80 gives TR-GN 0.85, LS-GN
  1.20, L-BFGS 1.20, LS-H 0.57 (Fig. 2: 2.09, 3.75, 1.22, 1.75); epochs to 1e-3 and 1e-4 on
  Fig. 2's axis.
- Tests: none new (no code).
- Checks: `replication_plots` (release, `CARGO_TARGET_DIR=~/sciml-rs-target/cp1-2`) over 21
  runs; the ratios and epoch counts from `train_cfg.json` and `metrics.csv`; the report's
  numbers checked against the run files by an independent agent.
- Decisions: the author, 2026-12-09, as recommended: D3's verdict for the hybrid,
  "accuracy reproduced at every (solver, k); plateau not applicable at k ≥ 1; the short warm start's gain reproduced (LS-GN, LS-H), the long one's loss not (k = 80 hurts only LS-GN, by 20 %)".
- Existing outputs: not touched.
- Follow-ups: CP2.3 takes this with CP2.1's and CP2.5's evidence (its line).

## 2026-12-09: CP2.3 The saddle and precision (H5–H7), Mac part
- Done: `tools/petscml/curvature.py`: k Lanczos steps with full reorthogonalisation (f64,
  host) on the Gauss–Newton matrix G and the exact Hessian H of eq. 6's loss on the full
  batch, from the gradient (CG's space) and a seeded random vector; every Ritz value, the
  smallest, largest, smallest positive, the negative count and the start's Rayleigh
  quotient, as JSON lines. File mode (no PETSc; `jax_products`, PETScML's `flax.py`
  products in JAX) at `init:<seed>[:<init>[:<c>]]` or a `.npz` of #245's format; solver mode
  (VM) runs the driver's TR-GN or LS-GN and measures at iterations 0..n through PETScML's own
  Hessian `Mat` (`petscml_products`, any PETScML model, so Navier–Stokes' too), exiting 1 if
  iteration 0's Ritz values differ from `jax_products`' by more than 1e-8. `vm_cp2_3.sh`
  (smoke, a, b, ref). Plan `docs/replication/tasks/CP2.3.md`.
- Tests: `test_curvature.py`, 11: Lanczos against `eigvalsh` (full space, interlacing, an
  invariant subspace), both products against explicit `jacfwd`/`jax.hessian` matrices
  (1e-12), G PSD and H's λ_min found (1e-8), the summary, the records, the ordering-free
  check, points, the `.npz` round trip, the CLI.
- Checks: pytest 45 passed (`test_burgers_fno.py`'s 34 unchanged, and the 11; uv
  environment at the lock's pins, CPU; `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-3`);
  `ruff format --check` and `ruff check` clean on the new files (the folder's same 18
  findings as `main`); `bash -n` and a dry run of every queue on a fake interpreter. **The
  Mac check** (M2 Pro CPU, JAX f64, k = 100, seed 42; `runs/1d_burgers_petscml_saddle_precision_mac/` in the main
  checkout; about 1 s a G product, 2.5 s an H product):

  | Start | loss | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | H max | H min | H negative / 100 | gᵀHg/gᵀg |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `haiku` | 1.053 | 1.026 | 1.22 | 31.1 | 6.1e-7 | 1.12 | 31.1 | −5.03 | 49 | 2.44 |
  | `he` | 9.226 | 2.974 | 169 | 3,541 | 2.5e-3 | 2,398 | 3,660 | −809 | 48 | 2,798 |

  G: no negative Ritz value; its smallest positive from a random start 1e-6 at both (G is
  singular). H: the same λ_min from both starts; about half the Ritz values negative, the
  most negative 16 % (`haiku`) and 22 % (`he`) of the largest. Along the gradient G and H
  agree to a factor 2 (`haiku`) and 1.2 (`he`). **CP1.2's REF checkpoints** (plan VM run 3,
  run on the Mac at the orchestrator's word, 2026-12-09; `runs/1d_burgers_petscml_hybrid/runs/
  burgers_petscml_ref_seed42_1796817518/ref-epoch{1,10,20,80}.npz`, `runs/1d_burgers_petscml_saddle_precision_mac/
  mac-ref-k100.jsonl`):

  | Point | loss | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | H max | H min | H negative / 100 | gᵀHg/gᵀg |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `haiku` start | 1.053 | 1.026 | 1.22 | 31.1 | 6.1e-7 | 1.12 | 31.1 | −5.03 | 49 | 2.44 |
  | REF epoch 1 | 4.63e-3 | 0.0597 | 0.162 | 36.1 | 7.5e-6 | 30.3 | 36.2 | −0.218 | 42 | 30.4 |
  | REF epoch 10 | 1.85e-4 | 0.0126 | 0.0278 | 34.1 | 1.2e-5 | 25.4 | 34.1 | −0.041 | 34 | 25.4 |
  | REF epoch 20 | 8.49e-5 | 0.0087 | 0.0160 | 33.4 | 1.2e-5 | 21.7 | 33.4 | −0.025 | 30 | 21.7 |
  | REF epoch 80 | 4.90e-5 | 0.0070 | 0.0258 | 29.4 | 6.0e-6 | 17.7 | 29.4 | −0.035 | 34 | 17.8 |

  One REF epoch changes the local picture: H's most negative Ritz value falls from 16 % of
  the largest to 0.6 % (then 0.07–0.12 %), and along the gradient G and H agree to 0.2 %
  (a factor 2 at the start), the gradient now in the stiff directions (Rayleigh 30 of 36)
  rather than the flat ones (1.1 of 31). The spectra's extremes barely move. Pending: the VM
  queues a and b (the solvers' own first steps; the PR).
- Decisions: question 1 signed off 2026-12-09 by the author: "TR-GN in f32 is dropped from
  CP2.3 (f64 is the paper's setting; no stall for precision to explain)"; in the roadmap line. The larger-projection runs (H7's other test) skipped, signed off 2026-12-09 by the author: the larger-projection runs skipped, CP2.5 already weakened H7 (roadmap line, plan). The author's go for the smoke and queues a and b, 2026-12-09.
- Review: plan review PASS (the Mac check recorded here; advisories fixed: PETSc objects
  freed, PETSc's dtype asserted, the PyTorch path called unverified, CUDA's padded vector
  noted for the random start). Code quality APPROVE with findings, no blockers: F3
  (`--max-diff`), F4 (`Point(label, load)`), F5 (small items) fixed; F1 (the PETScML start-up
  copied from `main`) and F2 (`dm._petscml_f`, `args.set = []`) are the plan's follow-up after
  #245. Report `docs/code-quality/thermo-nuclear-review-2026-12-09-replication-cp2-3.md`
  (git-ignored).
- Existing outputs: not touched (new files; `burgers_fno.py` unchanged, its tests pass).
- Follow-ups: the VM queues and `docs/replication/results/CP2.3.md` (this task); the
  post-#245 refactor (the plan's "Follow-ups"); the Navier–Stokes hook after #247 merges.

## 2026-12-09: CP2.3 on the VM, results
- Done: the smoke and queues a (TR-GN) and b (LS-GN) at the author's go, by the orchestrator
  (A100, GPU 0, `0f3ba6d`, done 16:11): iterations 0–8 from `init:42` and `init:42:he`,
  k = 100; all `ALL DONE (status 0)`, no unused PETSc option; data in the main checkout's
  `runs/1d_burgers_petscml_saddle_precision/`. `docs/replication/results/CP2.3.md`: the per-step tables, the REF
  checkpoints, and the verdicts. PETScML's products equal ours (`ritz_diff_rel` 2.6e-16 to
  5.9e-16 at iteration 0; the GPU's iteration-0 values equal the Mac's). The measurement does
  not perturb the solvers (losses equal CP2.1's to 1e-9 or better through the plateau, then
  the reruns' known drift). H5 supported as the mechanism of our 1–3-step plateau: near the
  `haiku` start the gradient lies in G's flat directions ((gᵀGg/gᵀg) / λ_max 3.6 %, 15 % after
  TR-GN's first step) and G misjudges the curvature along it (H/G 2.18, then 0.25); both end
  within the plateau (TR-GN step 2: 79 %, H/G 0.88; LS-GN step 1: 39 %, 0.90); `he` starts at
  68 % with H/G 1.17 and a 1-step plateau; one REF epoch gives 84 % and 1.00 (CP1.2's hybrid
  has no plateau). Negative curvature (16 % `haiku`, 22 % `he`) and small Ritz values (6e-7 in
  g's space at `haiku`, 5e-6 to 3e-5 after) are everywhere and do not mark the plateau. H6:
  the start sets the short plateau through H5; seeds do not (CP2.1); f32 dropped. H7 not
  supported on Burgers (with CP2.1 and CP2.5; G at the start no nearer singular than at REF's
  checkpoints). The `.npz` points now read through `bf.load_params` (#245 merged).
- Tests: `test_curvature.py` 10 (the `.npz` round trip is `bf.load_params`' own test now).
- Checks: pytest 48 passed (`test_burgers_fno.py` 38 at `main`, `test_curvature.py` 10); ruff: the folder's 18 findings, none new; the per-step numbers from the JSON lines; the trajectories
  against `runs/1d_burgers_petscml_seeds/`'s `steps.csv`.
- Decisions: the larger-projection runs skipped, signed off 2026-12-09 by the author (CP2.5
  already weakened H7). Navier–Stokes' curvature moved to CP4.2's line (with F1–F2), signed off 2026-12-09 by the author: CP2.3's Done-when is met on Burgers; Navier–Stokes' curvature (and F1–F2, the shared PETScML start-up) moved to CP4.2's roadmap line.
- Existing outputs: not touched.
- Follow-ups: CP4.2's line (Navier–Stokes' curvature, F1–F2).

## 2026-12-09: CP2.7 TR with the exact Hessian (TR-H), Mac part
- Done: the task added to P2 at the author's request (the only solver in Fig. 1 not yet
  run; the paper says the exact-Hessian variants of TR and LS stall longest).
  `burgers_fno.py --solver tr-h`: `SECOND_ORDER['tr-h'] = ('tr', EXACT_PRODUCT)`, pasc.py's
  `tr` with FlaxModel's exact product as PETScML's demos run `tr`; `uses_trial_log` opens
  CP2.2's trial log for both trust regions, so TR-H's `steps.csv` has δ and ρ. Fig. 1 read
  from the PDF's vector paths: TR's legend 5.3e-5 (curve minimum 5.2e-5), the curve ends at
  599 epochs (about 1.9e5 oracle calls), D5's plateau about 6 epochs (4 → 10); cap 650
  steps. Plan `docs/replication/tasks/CP2.7.md`.
- Tests: `test_tr_h_is_tr_gn_with_the_exact_product` (the CLI value, the whole
  `SECOND_ORDER` table, the trial log for `tr-gn` and `tr-h` only).
- Checks: pytest 35 passed (uv environment at the lock's pins, CPU); `ruff format --check`
  clean, `ruff check` the same 18 findings as `main`; `bash -n`. The first PETSc run on the
  Mac: PETSc 3.25.6 and petsc4py built from PyPI's sources (host, MPICH), a 3-step CPU smoke
  of `tr-h` and `tr-gn` at seed 42, both EXIT 0, TR-H with `gauss_newton: false`, the trial
  log read on every step (one rejected trial), loss 1.053 → 0.310. Pending: the VM smoke
  and the two 650-step runs (`haiku`, `he`), after CP4.1's probe at the author's go.
- Decisions: D3 for TR-H, signed off 2026-12-09 (the author, through the orchestrator):
  "D3's measures apply to TR-H as to LS-H (factor-2 band around 5.3e-5, the plateau reported
  separately); D3's 2026-12-04 line 'TR with the exact Hessian is not added' recorded as
  superseded."
- Review: plan review PASS; code quality APPROVE with findings (F1, F3, F4 fixed: the
  sentinel lookup, the trust-region wording; F2, an assert tying `uses_trial_log` to
  `build_second_order`'s `key == 'tr'`, left: the test pins the pair). Report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-replication-cp2-7.md` (git-ignored).
- Existing outputs: none changed (the old table entries byte for byte, by the test; TR-GN's
  smoke beside TR-H's).
- Follow-ups: the VM runs and `docs/replication/results/CP2.7.md` (this task).

## 2026-12-09: CP2.7 on the VM, results
- Done: the smoke and two 650-step TR-H runs at seed 42 on the VM (A100, f64; by the
  orchestrator at the author's go, from `ea5cd5b`), both EXIT 0, no unused options, about
  1,940 s and 2.2 GB each. `docs/replication/results/CP2.7.md` and `CP2.7-table.md`
  (`replication_plots` beside CP1.1's and CP1.3's TR-GN and CP1.4's LS-H). Haiku start: best
  test 4.09e-5 against Fig. 1's 5.3e-5 (0.77, inside D3's band from epoch 181), loss 5.1e-12,
  plateau 4 steps (Fig. 1 about 6). He start: best 2.60e-4 (4.9×, outside the band), loss
  3.3e-11: it fits the training set as TR-GN-he does but generalises 2.6× worse; plateau 1.
  No exact-Hessian stall from either start; negative curvature ends CG once in 1,300 steps.
  Oracle calls at epoch 599 within 10% of Fig. 1's 1.9e5; 2× TR-GN's per epoch late on.
- Checks: `replication_plots` (`CARGO_TARGET_DIR=~/sciml-rs-target/cp2-7`); the report's
  numbers checked against the run files by an independent agent. After merging `origin/main`
  (CP1.2's `tools/petscml/` changes): pytest and ruff on `tools/petscml/` (the PR lists them).
- Decisions: D3's verdict for TR-H, signed off 2026-12-09 (the author, through the
  orchestrator): "Haiku start, accuracy reproduced (4.09e-5, 0.77x of 5.3e-5), plateau not reproduced from our initialisation (4 steps against about 6, no long stall); He start, accuracy not reproduced (2.60e-4, 4.9x; a generalisation miss, the training loss as TR-GN-he's), plateau 1 step".
- Existing outputs: not touched.
- Follow-ups: none. The He start's generalisation gap is recorded, not pursued (as CP1.3's
  for TR-GN-he).

## 2026-12-09: CP4.1 Navier–Stokes data and their driver, Mac part
- Done: started on the author's decisions of 2026-12-09 (recorded in the roadmap and the plan):
  *Needs: P2's gate* waived (Navier–Stokes now the main test of the stall; CP2.3 and P2's gate
  in parallel). `tools/petscml/navier_stokes_fno.py`:
  `fourier_3d.py` (fd7b0ded5370) through PETScML's `TorchModel`, PyTorch's default
  initialisation, 1,000 / 200, 64 × 64, 10 → 40, REF at batch 10, TR-GN, LS-GN, L-BFGS full
  batch in chunks of 50, the shared layout through `burgers_fno.py`'s writer and monitor
  (`Monitor`'s `flatten`, `ref_run`, `second_order_run` split out, Burgers unchanged);
  `vm_navier_stokes_probe.sh`. Three adaptations, none to the function: complex weights as real
  views, the four unused batch norms removed (6,558,537 as built, 6,558,377 trained), REF's
  DLPack calls in the protocol form (jax 0.12.1). Fig. 3 read from the PDF's vector paths
  (calibrated by the legends): at the top edge (0.56) TR-GN 5 epochs, L-BFGS 6, LS-GN and REF
  1; below 0.5 at 15, 30, 6, 2. Data: Drive refused the download (quota); the author's
  `ns_V1e-3_N5000_T50.mat` (sha256 `78b8d9e8…ee78`) is MAT v7.3, and the N1200 file equals
  its first 1,000 and last 200 samples bit for bit, `fourier_3d.py`'s split, so the N1200 file
  is the data and no conversion is needed. Plan `docs/replication/tasks/CP4.1.md`.
- Tests: `test_navier_stokes_fno.py` (16): the model against a verbatim copy of Li's classes
  (parameters bit for bit, forward 1e-12), the counts, every parameter's gradient, the unused
  batch norms breaking TorchModel's product, the GN product's steps, the wrapper, loss and
  metric, the split and normalisers, `evaluate`, the run name and arguments, REF's rows, the
  DLPack shim.
- Checks: ran pytest (50 passed, CPU, the lock's versions), ruff, `bash -n` and a dry run of
  the probe, the CPU smoke on 20 / 10 samples (test metric 0.5824 → 0.5810 in 5 AdamW steps).
  Pending: the VM probe (5 steps of each solver, s/step, memory, CG per step, the projection),
  at the author's go after CP1.2's queues.
- Decisions: the waiver (the author, 2026-12-09). Signed off 2026-12-09 (the
  author, through the orchestrator), all as recommended: "Q1 remove the four unused BatchNorm3d
  before PETScML sees the model (6,558,377 trained, as CP4.3); Q2 no conversion, the N1200 file
  with its hash and the equality to N5000's split recorded; Q3 the driver's protocol_dlpack
  shim, PETScML's code not edited." CP4.2's roadmap note on 160 null directions superseded.
- Review: plan review FAIL on one blocker (REF's legacy DLPack calls under jax 0.12.1), fixed
  by `protocol_dlpack` and its test; advisories fixed (the probe's `--set` to REF, device
  memory by `nvidia-smi`, the VM file, `--n-test 0`). Code quality APPROVE with findings: F1
  (the conversion code, moot) removed, F3 (`functional_call`), F4, F5 fixed; F2 a follow-up;
  F6, F7 and the grid's host-to-device copy left (in the PR). Report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-replication-cp4-1.md` (git-ignored).
- Existing outputs: not touched (no crate file; Burgers' tests and default-draw hash pass).
- Follow-ups: the VM probe (this task); F2, the shared PETScML run harness without JAX
  imports (CP4.2's roadmap line, before its runs); the catalogue's N5000 file name (a note).

## 2026-12-09: CP4.1 on the VM, results
- Done: the probe (ca6bd40/b781dc6, GPU 1): REF one epoch, 0.36 s a step, test 0.2296; L-BFGS
  5 steps at chunk 50, 37.7 s a step, 7.2 s an oracle call, 0.5661 → 0.5620; TR-GN and LS-GN
  out of memory at chunk 50 (one chunk's double backward, 1.6 GiB a sample), rerun at chunk 20:
  TR-GN 0.5657, 0.5652, 0.5627, 0.5362, 0.5181 (δ 0.2, 0.4, 0.8, 1.6, 0.8; ρ 0.96, 1.01, 1.87,
  1.71, 1.33), LS-GN 0.5661, 0.5628, 0.5615, 0.5602, 0.5334 (α 1, 0.5, 1, 0.25, 1), CG 1–4
  iterations a step, 31.4 GiB torch and about 69 GiB by `nvidia-smi`, 815–5,696 s a step. TR-GN's
  step 5 (5,696 s): a trial at δ 3.2 rejected (ρ −35.5) and solved again at 0.8 (`petsc_info`),
  so twice the calls (27), and from step 4 on its calls took 192–211 s against about 80 s
  (cause not settled from the files; CP4.2's overnight TR-GN shows whether it was contention).
  REF's 50 epochs (CP4.2's run): 44 s an epoch, best 0.0284 at epoch 50.
- Full-run cost (C2): REF 500 epochs 6.1 h; TR-GN 150 steps 52 h without CG's growth, 210–260 h
  with Burgers' 4–5×; LS-GN 200 steps 57 h, 230–280 h; L-BFGS 5,000 steps 42–53 h. D5's 24 h
  cap binds for all but REF; at the probe's rate 24 h reaches Fig. 3's stall and its fall below
  0.02, not the best values (table in the plan).
- Checks: see the PR (pytest, ruff, the merge of `origin/main`).
- Follow-ups: CP4.2's plan decides the caps against D5's 24 h (its roadmap line); the oracle
  call's 2.4× slowdown checked on CP4.2's overnight TR-GN.

## 2026-12-10: P1 gate
- Done: gate report `docs/replication/gates/P1.md`: the gate met (D3's verdicts for REF,
  TR-GN, LS-GN, L-BFGS and LS-H, best test metric 0.59–1.12× Fig. 1's legends, and TR-H's;
  the plateau measured by D5 from every start, 2–6 steps from Haiku's, 1–3 from He's, none
  from REF's weights, against Fig. 1's about 5–50; the hybrid of Fig. 2 rerun, 15 of 20
  cells within a factor 2 and 5 better; wall clock and memory for every solver, 10–30 minutes
  and at most 2.2 GB a run). Closed 2026-12-10 on the author's sign-off (D12). The proposal
  at draft 0.3 (C1); CP4.5, the driver's harness, added after CP4.2 (Q4).
- Tests: none (no code).
- Checks: `main`'s CI for each P1 PR (green after each merge except #220's, operators'
  flaky incremental test; the run after #253 failed operators CM1.7h's
  `mixed_losses_track_f32`, outside the code P1 changed); the report's numbers checked
  against their sources by an independent agent (about 15 mismatches, all fixed).
- Decisions: D12 signed off 2026-12-10 (C1, Q1, Q3 as recommended; Q4 scheduled after
  CP4.2).
- Review: thermo-nuclear review of the milestone BLOCKED on B1 (the start set three ways in
  `burgers_fno.py`), taken into CP4.5 with F2–F4, F6 and F7; P0's findings 3 and 4 closed as
  won't-do. Report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-replication-P1-gate.md` (git-ignored).
- Existing outputs: not touched (docs only).
- Follow-ups: P2's gate lists the oracle-call excess among P3's candidate questions; CP4.5
  after CP4.2.

## 2026-12-10: P2 gate
- Done: gate report `docs/replication/gates/P2.md`: the gate met. A verdict per hypothesis:
  H5 the cause of TR-GN's and LS-GN's 1–3-step plateau (CP2.3), H1 and H6 contribute (H1 at
  most one step; H6 through the start, not the seed), H2, H3 and H4 ruled out, H7 ruled out on
  Burgers with Navier–Stokes pending (CP2.1, CP2.5). Fig. 1's long plateau not reproduced on
  Burgers and not explained; CP4.2 carries it. Our G0 beside theirs on the four axes (CP2.4b):
  both ramps a few steps, G0's best 3.3–4.4× TR-GN's in 5× the time. P3's candidate questions
  listed (P3-a, the oracle-call difference of P1's gate, among them). Closed 2026-12-10 on the
  author's sign-off (D13). The proposal at draft 0.4 (C1); CP3.1 after CP4.2 and CP4.4 (Q2);
  CP4.6 added before CP4.4 and CP4.5 widened (Q5).
- Tests: none (no code).
- Checks: `main`'s CI for each P2 PR (as `gates/P2.md` §2.4 records); the report's numbers
  checked against their sources by an independent agent (13 mismatches, all fixed); `ruff
  check` in `tools/petscml/` clean.
- Decisions: D13 signed off 2026-12-10, all as recommended (C1, Q1–Q6).
- Review: thermo-nuclear review of the milestone APPROVE with findings, no new blocker; F1–F3
  into CP4.6, F4, F5 and P1's F5 into CP4.5; P1's B1 still open with CP4.5. Report
  `docs/code-quality/thermo-nuclear-review-2026-12-10-replication-P2-gate.md` (git-ignored).
- Existing outputs: not touched (docs only).
- Follow-ups: CP4.2 (the long plateau, P3-a's oracle axis); CP4.6 before CP4.4.

## 2026-12-10: CP4.2a The first Navier–Stokes runs
- Done: plan `docs/replication/tasks/CP4.2.md`; CP4.2 split by the author into CP4.2a (these
  runs, docs only) and CP4.2b (the runs to D5's 24 h cap, D3's verdicts, P2's ablations and H5
  on Navier–Stokes); the shared harness (CP4.1's F2, CP2.3's F1–F2) folded into CP4.5.
  `results/CP4.2a.md` from the runs on the Mac: REF 50 epochs (best 0.0284, still falling),
  L-BFGS 60 steps (0.1973; below 0.5 at step 16 against Fig. 3's 30; 8 steps at the top
  against 6), TR-GN δ₀ 10 (14 steps, stopped; below 0.5 at step 5 against δ₀ 0.2's 6; 0.1264).
  H4: with a step as an epoch L-BFGS's time at the top agrees (8 against 6) and both fall below
  0.5 2–3× sooner; TR-GN's time at the top is CP4.2b's (δ₀ 0.2's files). H1: δ₀ 10 shortens the
  plateau by one step; long steps at the start are bad (ρ −4.72 at δ 10, 0.16 at δ 2.5), then
  H1's ramp; H5 untested (CP4.2b). Cost: 612 s + 282 s a CG iteration; CG 34 at step 14, 3.0 h
  a step. CP4.1's initial metric corrected to 0.5666.
- Tests: none (docs).
- Checks: link check; the numbers checked against the run files by an independent agent.
- Decisions: signed off 2026-12-10 (the author, through the orchestrator): Q1 the split into
  CP4.2a and CP4.2b, the harness to CP4.5; Q2 D5's 24 h cap kept, TR-GN's and LS-GN's D3
  accuracy reading "not reached within the cap", the plateau judged in full.
- Review: plan review FAIL (the initial metric, the 24 h step, §5/§7 citations, H1 and H4
  overstated, the script missing), all fixed; advisories fixed (the fit, the cost per call,
  question 2's basis, the status line). Code-quality review skipped (docs task).
- Existing outputs: not touched.
- Follow-ups: CP4.2b (TR-GN δ₀ 0.2 and LS-GN, running on the VM, are its first runs); CP4.5
  takes CP4.1's F2 and CP2.3's F1–F2.

## 2026-12-10: CP4.6 Our oracle rule and `CgStop` in one place
- Done: plan and record `docs/replication/tasks/CP4.6.md`. P2's gate F1: `ObjectiveEvaluations::next`
  returns `StepOracleCalls` (objective evaluations and gradient-like calls), a const-assert
  in `optim/gauss_newton/step.rs` pins every pass kind's backward cost, and
  `runs/curve.rs` keeps only `ORACLE_WEIGHTS` (objective 1, gradient 2, as Python's). F3:
  `CgStop: FromStr`; `gn_steps.csv`'s reader parses `cg_stop` like any column, its error
  now `line N: could not parse cg_stop`. F2: `RunCurve`'s docs name the two `cg_stop`
  vocabularies (the roadmap's sentence was added at P2's close).
- Tests: `cg_stop_parses_its_debug_names`; the step tests check both counts, real steps and
  hand cases (negative curvature with the adjoint check added).
- Checks: fmt, clippy (lib, examples, all targets, datagen all targets), `cargo test`,
  `cargo test --features datagen`, `cargo doc`: all pass. `replication_plots` on all 383
  run directories and CP0.3's command, `main` against the branch: identical (thread ids
  aside). `fno_bit_identity` dumps `cmp` equal. Metal not run (host-side counting only).
- Decisions: none (D13's Q5 created the task).
- Review: plan review PASS; code quality APPROVE with findings, fixed but two kept
  (`OracleWeights` a struct; the real-step gradient count not independent of the rule).
  Report `docs/code-quality/thermo-nuclear-review-2026-12-10-replication-cp4-6.md`
  (git-ignored).
- Existing outputs: unchanged; two error texts changed (the plan's record).
- Follow-ups: none new; CP4.4 compares these counts with theirs.

## 2026-12-10: CP4.2b Navier–Stokes to the caps (started, draft)
- Done: plan `docs/replication/tasks/CP4.2b.md`. Fig. 3 re-read from the PDF's vector paths
  after the orchestrator's pixel measurement found CP4.1's "epochs at the top" too short: x is
  epoch + 1 and the curves start inside the panel at 0.568 (our runs 0.5666). At the top
  (≥ 0.56): REF 0, LS-GN 4, TR-GN 7, L-BFGS 15 epochs (CP4.1: 1, 1, 5, 6); first below 0.5 at
  1, 6, 14, 30. So Fig. 3's L-BFGS and TR-GN stay at the top about twice as long as ours (8
  and 3 steps) and fall below 0.5 about twice as late; LS-GN's time at the top agrees so far.
  CP4.2a's results and CP4.1's plan corrected with dated notes (CP4.2a's "L-BFGS's time at the
  top agrees" was wrong).
- Tests: none (docs).
- Checks: link check; the script quoted in the plan rerun and its output compared.
- Decisions: signed off 2026-12-10 (the author, through the orchestrator): the proposal's
  §2.1 Navier–Stokes column corrected in its next draft (the plateau at 0.56–0.568, not at
  1.0); a dated erratum in `gates/P2.md` (done). TR-GN δ₀ 0.2 runs all 25 steps, past 24 h.
- Review: pending (with the runs).
- Existing outputs: not touched.
- Follow-ups: the runs to the caps (pending on the VM), P2's ablations, H5's curvature.
- 2026-12-11: LS-GN stopped at D5's 24 h in step 12 (11 steps, 0.2466; Fig. 3 0.2711 at epoch
  11): its plateau is Fig. 3's exactly (4 steps at the top, below 0.5 at step 6); step 11 hit
  CG's cap of 100 and took 9.0 h. `results/CP4.2.md` drafted with REF and L-BFGS from CP4.2a's
  runs (REF behind Fig. 3 from epoch 4, 1.24× at epoch 50; L-BFGS ahead from its plateau's end, which is
  half of Fig. 3's); TR-GN δ₀ 0.2 pending; REF to 500 epochs and L-BFGS to 24 h asked for.
- 2026-12-11, the author: LS-GN's D3 verdict signed off ("accuracy not reached within the cap;
  plateau reproduced", worded in the D3 row); REF to 500 epochs and L-BFGS to 24 h approved,
  then cancelled the same day (only TR-GN runs on): their D3 accuracy left open, not judged
  on CP4.2a's short runs.
- 2026-12-14: TR-GN δ₀ 0.2 done (25 steps, 52.2 h, 0.0567; 0.1309 at step 19, the last within
  24 h). Its plateau is half of Fig. 3's (3 steps at the top, below 0.5 at step 6, against 7
  and 14), as L-BFGS's; its first four steps ride the trust region's ramp from δ₀ 0.2 (H1); it
  then pulls ahead of Fig. 3 (0.23× at step 25). Its oracle call costs about 155 s alone, not
  CP4.1's 80. `results/CP4.2.md` complete with the `replication_plots` table; verdicts for
  TR-GN, REF and L-BFGS and the fate of P2's ablations asked for (the plan's Q5–Q7).
- 2026-12-14, the author: Q5–Q6 signed off as worded (TR-GN "accuracy not reached within the
  cap; plateau not reproduced", REF and L-BFGS "accuracy not judged", REF's plateau "none, as
  Fig. 3", L-BFGS's "not reproduced"; the D3 row). Q7: P2's ablations (H1, H6) and H5's
  curvature on Navier–Stokes moved to CP4.2c, parked until the author decides the stall belongs
  in the paper. CP4.2b done.
- Follow-ups: CP4.2c (parked); the proposal's §2.1 correction in its next draft.

## 2026-12-14: CP4.5 The driver's harness
- Done: plan and record `docs/replication/tasks/CP4.5.md`. `tools/petscml/petscml_run.py`, the
  drivers' harness (P1's F2, CP4.1's F2, CP2.3's F1–F2): the layout writer and monitor, the
  oracle rule, TR's trial log, the solver table `SECOND_ORDER` with a configure hook per solver
  (F4), the builders with explicit parameters, `start_petscml` and `train`; `burgers_fno.py`
  down from 1,007 to 527 lines, `curvature.py` and `navier_stokes_fno.py` on the harness, the
  latter importing no JAX module. B1: one `--start <spec>` (`Start`: `init:<seed>[:<init>[:<c>]]`
  or `<file>.npz`) in place of `--init`, `--fc2-scale` and the file `--start`, run names
  unchanged; `parse_args`' checks seven to six (P1's F5). F3: `vm_env.sh`, sourced by every
  queue (`drive`, `DRY_RUN=1`); the five flag variables gone. F6 (`Init`), F7 (`Run.saves`),
  P2's F4 (`curvature.py`'s `--solver` from the table, TR-H and LS-H too) and F5
  (`Trial.no_solve`).
- Tests: 66 pass (the run-name forms of every old flag set, `Start`'s refusals, the table,
  the default draw's hash literal unchanged, the writer fixture, no JAX in the Navier–Stokes
  driver).
- Checks: ruff format clean, ruff check as `main`; `bash -n`; the fixture's Rust reader. On
  the Mac (CPU, PETSc 3.25.6), `main` against the branch: every queue's 119 driver calls
  resolved identically (fake interpreter); every Burgers solver path, `curvature.py` both
  modes, `init_survey.py` and Navier–Stokes REF identical but for wall times. On
  the VM (2026-12-16, GPU 0, 3 steps, 20 / 10 samples; `runs/2d_ns_petscml_harness_check/`),
  Navier–Stokes TR-GN, LS-GN and L-BFGS: `main` against the branch 2 of 537 values differ
  (TR-GN's `step_norm` at steps 0 and 1, 1 ulp each); `main` against itself 7 (LS-GN's
  `step_norm` and the `alpha` computed from it, L-BFGS's `step_norm`, 1–2 ulp); every other
  value, TR-GN's PETSc log (but for the run directory's path) and `peak_gpu_memory` identical. Caveat: `main`'s two TR-GN runs agreed, so that TR-GN's
  difference is the GPU's round-off is inferred from the other two solvers. Pending: none.
- Decisions: the seed stays inside `init:<seed>` specs (the author, 2026-12-15). The roadmap
  box stays unticked until the Navier–Stokes TR-GN, LS-GN and L-BFGS comparison has run (the
  author, 2026-12-15). That comparison accepted as passed (the author, 2026-12-16, option A).
- Review: plan review FAIL (the Navier–Stokes comparison pending), then PASS once it had run
  (2026-12-16, wording fixed); code quality APPROVE with findings: F3, F4, F11, F12 fixed; F1 (the trial log
  through five signatures), F2 (`Start`'s two kinds in one type, the seed twice), F6–F10 left
  (PR text). Report `docs/code-quality/thermo-nuclear-review-2026-12-14-replication-cp4-5.md`
  (git-ignored).
- Existing outputs: unchanged bit for bit on the Mac; on the VM but for TR-GN's `step_norm`
  (above, accepted); no crate file.
- Follow-ups: the next Burgers run on the VM compares `peak_gpu_memory` with an earlier one's
  (its import order changed too; only Navier–Stokes' was checked); `runs/curve.rs:640`'s comment
  calls the writer `burgers_fno.py`'s, now `petscml_run.py`'s (a crate task's).

## 2026-12-18: CP4.4 Our Navier–Stokes runs (started, draft)
- Done: plan `docs/replication/tasks/CP4.4.md`; the memory probe of our Gauss–Newton step
  (`docs/replication/cp4_4_probe.sh`; the author's go of 2026-12-16 covers the probe only),
  `results/CP4.4.md`. On one A100, f32: batch 10 and 20 peak at 32,500 MiB, 40 and 50 at 50,450 and
  51,494 MiB; 100 reached 80,450 of 81,920 MiB without a step in 600 s (slow: step 0 at 100
  between about 630 and 890 s; not shown out of memory, but no margin). A pass costs 0.26–0.33 s per
  sample at any batch, so about 280 s at the full batch. The Mac smoke of the Gauss–Newton arm
  on `FNO<5>` (its first run) passed.
- Tests: none (no crate change).
- Checks: the probe script against stand-ins on the Mac; `bash -n`.
- Decisions: D7 proposed (the plan's Q1: the full batch accumulated over chunks of 50, a code
  sub-task first; or mini-batch 50 now); AdamW's length asked ahead of the runs (Q2).
- Review: plan review PASS (2026-12-18; its advisories fixed); code-quality review skipped (docs
  and a script). The numbers checked against the run files by an independent agent.
- Existing outputs: not touched.
- Follow-ups: CP4.4's split into CP4.4a and CP4.4b if D7 is A.
- 2026-12-18, the author: D7 signed off, "A, the full batch accumulated over chunks of 50";
  CP4.4 split into CP4.4a (the chunked residual, the Mac) and CP4.4b (the runs, at a new go
  after CP4.4a). AdamW: "the 500-epoch schedule, stopped at D5's 24 h". Follow-ups: CP4.4a,
  CP4.4b (roadmap).

## 2026-12-18: CP4.4a The chunked Gauss–Newton residual
- Done: plan `docs/replication/tasks/CP4.4a.md`. `optim/gauss_newton/`: the products over
  chunks (`vjp_chunks`, `jvp_chunks`, `residual_and_gradient_chunks`, `adjoint_error_chunks`;
  one chunk is the old function), `GaussNewton::step_chunked` (`step` is it with one chunk),
  `GaussNewtonConfig::chunk_size` (`None` by default; old configs load). `training/gn.rs`:
  `GridResidual::with_samples` (the weights' B of the whole batch), `train_epoch_gn` splits a
  batch larger than `chunk_size` and weights the chunks' metrics. `GN_CHUNK` in the training
  examples (D7: `GN_CHUNK=50` for CP4.4b).
- Tests: the chunked step against the whole one (f32: counts and λ equal, values 1e-4, ρ 1e-3;
  `tests/gauss_newton_chunked_f64.rs`, f64: 1e-9), the chunked residual and epoch in
  `training/gn.rs`, the config without `chunk_size`, `chunk_size` 0 rejected. The existing
  Gauss–Newton tests unedited.
- Checks: fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test` pass; the 8
  `fno_bit_identity` dumps identical to `main`'s; the Navier–Stokes smoke at `GN_CHUNK=2`
  equals the unchunked step (`runs/2d_ns_gauss_newton_chunk_smoke/`). No `datagen` build (no
  `datagen` code touched). A shared `CARGO_TARGET_DIR` across worktrees ran another
  worktree's build; every check here was rerun in this worktree's own target directory.
- Decisions: none new (D7 of 2026-12-18).
- Review: plan review FAIL (8 new rustdoc warnings), fixed; second review FAIL (the epoch
  test did not compare λ), fixed; third review PASS
  (2026-12-18); code
  quality APPROVE with findings: F2 (one shift per chunked J v), F8, F9, the doc links fixed;
  F1, F3–F7, F10, F11 left (PR text). Report
  `docs/code-quality/thermo-nuclear-review-2026-12-18-replication-cp4-4a.md` (git-ignored).
- Existing outputs: unchanged bit for bit (the dumps; the unchunked path calls the old
  functions). New Gauss–Newton runs' `train_cfg.json` gain `"chunk_size": null`.
- Follow-ups: CP4.4b (roadmap), at the author's go.

## 2026-12-21: P5 planned (proposal draft 0.5)
- Done: the author's requests of 2026-12-21, experiments on why the Navier–Stokes stall
  happens, added as milestone P5 (D14): proposal draft 0.5 (§5.1 H8–H12 and the f16 cost arm,
  each one factor from CP4.4b's six runs, the baseline; §7.1 the tasks, their GPU-hours, about
  210 at seed 42, and their order; §2.2's Navier–Stokes column corrected to CP4.2b's re-read of
  Fig. 3); roadmap P5, CP5.1–CP5.9; CP4.2c folded into CP5.9 (D19). Recommended first: GN-200
  and Adam, no code, on the day CP4.4b frees the GPUs; CP5.1 and CP5.3 on the Mac meanwhile.
- Tests: none (docs only).
- Checks: none run (docs only; CI's changes job skips the Rust checks).
- Decisions: the author, 2026-12-21: the six requests as P5's subject, CP4.4b's seeds 42–44
  as the baseline, the four axes with wall clock, GPU-hours and an order per task. Open:
  D14–D22.
- Review: an independent check of the numbers and file references (8 findings, fixed: the
  Ritz values' matrix, λ_min's assert, the baseline's chunk, citations); reviewer FAIL (GN-fixed
  measured on the wrong matrix and about 32 h a step at the full batch), fixed: GN-fixed at batch
  200 beside LM-200, CG ≤ 20, κ by unpreconditioned `lanczos`; advisories applied (R7, D14
  extends D1, the H11/H12 confound, the hybrid's prefix on the axes); re-review PASS (2026-12-21), its
  advisories applied (the CG cap as implicit damping, LM-200 reused from GN-200 when CG ≤ 20).
- Existing outputs: not touched.
- Follow-ups: D14–D22's sign-off; CP4.4b's results (D22).
- 2026-12-21, the author (on #322): CP5.10 added, the runtime figure in `replication_plots`
  (`<stem>_time.png`: best-so-far test metric and training loss against wall clock in hours,
  linear, the plateau marked), the existing table and figures unchanged, regenerated for the
  run sets already reported (eleven results files, CP4.4's after #319); proposal §4: wall clock
  across the two code bases is time to a result per code, not a controlled comparison.
- 2026-12-21, the author: D14–D19, D21, D22 and CP5.10 signed off, as recommended; D20 (AdamW
  in f16 only) open, its row giving why Gauss–Newton is left out (the finite-difference J v's
  error about ε^(2/3), about 1e-2 at f16's ε; mixed precision on the plain path only). CP4.2c
  ticked as folded into CP5.9 (D19); CP5.2 closed unneeded (D15 (a)).
- 2026-12-21, the author: D20 decided, "f16 and TF32 move to the library's M5 (#320) as cost
  comparisons; P5 stays on the stall". CP5.8 removed; P5's GPU-hours about 185 at seed 42
  (about 340 more for seeds 43–44); the order without AdamW-f16. Gauss–Newton in f16 recorded
  as a known limit (exact forward-mode J v or a double backward needed, which Burn
  0.23.0-pre.2 lacks; central differences err by about ε^(2/3), about 1e-2 in f16). Every
  draft 0.5 decision now signed off or decided.

## 2026-12-22: CP4.4b Our Navier–Stokes runs
- Done: AdamW and Gauss–Newton at seeds 42–44 on the VM, 2026-12-19 to 2026-12-22, all six `ok` at
  `3828594`, the Gauss–Newton runs at chunk 50; `results/CP4.4.md`, the CP4.4b section, beside CP4.2
  on the four axes. Gauss–Newton stalls at every seed: 13 steps within 24 h, all at or above 0.56
  (0.5615–0.5625 at the cap), never below 0.5. AdamW does not: 0.0171–0.0188 at 24 h (264–273
  epochs), 0.90–1.20× REF over epochs 1–50. Code: `TIME_BUDGET_S` for AdamW, `CHECKPOINT_EVERY`,
  `cp4_4b_runs.sh`; and a fix found while reporting: `costs.json` counted AdamW's planned steps
  (50,000), not those taken under a budget. The runs' files are left as written; the table is from
  corrected copies.
- Tests: none new; a budget-stopped AdamW run on Burgers (1 of 5 epochs) records 52 steps, not 260.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test`, all pass; not run
  locally: `datagen` (no such code touched by this task; CI runs it).
- Decisions: none new. D22's condition for re-scoping P5 (no stall) is not met.
- Review: the script and options 2026-12-19: plan review FAIL → PASS, code quality BLOCKED → APPROVE.
  The finish 2026-12-22: plan review FAIL (four wording or last-digit errors in the results, every
  other number confirmed from the raw files), fixed, then PASS; code quality APPROVE, its doc findings fixed,
  the rest in the PR text (`thermo-nuclear-review-2026-12-22-replication-cp4-4b-r3.md`, git-ignored).
- Existing outputs: unchanged: a run that finishes its epochs counts the same steps; the options'
  defaults are as before.
- Follow-ups: CP5.6 (H10) tests the damping reading; CP5.10 adds the runtime figure to `CP4.4.md`
  and, in its roadmap line, a colour family per solver in `replication_plots`;
  P4's gate.

## 2026-12-22: CP4.4c done, the profile (#313)
- Done: the profiling spike's memory fixed (one autodiff graph at a time), the script's AdamW
  cases at five epochs with every training case's settings checked before the first case runs,
  the seven VM cases run, and the results written (`results/CP4.4.md`, "CP4.4c: the profile"): about
  90 % of a Gauss–Newton step is forward passes, over half of it the finite-difference J v; the
  parts add up to CP4.4b's 42 steps to −1.0 % overall; TF32 and f16 save no time; a CG iteration
  costs 2.2–2.4 times PETScML's.
- Tests: `profile_peaks_at_one_graph` in the spike (live heap bytes on Flex; 1.04 times one Jᵀu,
  bound 1.25).
- Checks: the spike's fmt, clippy and test, again after merging `main`; crate-wide clippy, doc
  and `cargo test` before that merge (2026-12-22; no crate file changed); the script end to end
  on stand-ins; the VM's seven cases, exit code 0.
- Decisions: none new. The recommendation (keep CP4.4b's runs, TF32 and f16 off, the forward
  pass's cost as the lever) is for the author.
- Review: the memory fix PASS against the plan and APPROVE on code quality (F5–F8, on the script,
  left; PR text); the script's fix PASS; the results' numbers checked against the raw files by an
  independent agent (FAIL on small errors: two numbers, three claims, the cost per pass
  missing; all fixed and not reviewed a second time).
- Existing outputs: unchanged; no crate code or default changes.
- Deviation: the plan's correction for AdamW's evaluation time (half a J v) not used, as the
  measured evaluation is shorter; the time per batch is a range.
- Follow-ups, none started: a forward's split by layer; what the GPU waits for inside a pass.

## 2026-12-21: CP5.3 The fixed damping and the warm start (code)
- Done: plan `docs/replication/tasks/CP5.3.md`. In `examples/train/common/`: `GN_LAMBDA_FIXED`
  (λ₀ = λ_min = λ_max, D17's GN-fixed; ρ still logged, a rejected step still keeps θ, no crate
  change); `SAVE_EPOCHS` (the weights after the named epochs, `model_weights_epoch<k>.bpk`) and
  `INIT_WEIGHTS` (a new run from saved weights, run name `_init`, the source in
  `init_weights.json`), D18's prefix and hybrid; both read before the run directory is made.
  In `runs/`, additive: `RunDir::save_epoch_weights` (an epoch's file replaced on resume),
  `save_init_weights` / `init_weights`, `runs::load_weights` (refusing a missing, extra or
  reshaped tensor). The example `navier_stokes_conditioning`: κ of G + μI at saved weights,
  30 steps of unpreconditioned `lanczos` on the first 200 training samples, G chunk by chunk
  (50), μ 1e-4. `train_navier_stokes` gains `test = true`, so `common/`'s tests run.
- Tests: `GN_LAMBDA_FIXED`'s config (pinned, else unchanged; bad values refused);
  `SAVE_EPOCHS`' parser and observer; `INIT_WEIGHTS`' file check; the epoch file's round trip,
  refusal of another architecture and replacement; `init_weights.json`'s round trip; the
  chunked G + μI against the whole batch's.
- Checks: `/verify` (fmt, clippy lib, examples, all targets, `cargo doc`, `cargo test`) pass;
  no `datagen` or `metal` build (neither touched). Mac smokes on Flex, 4 samples
  (`runs/2d_ns_fixed_damping_warm_start_smoke/`): GN-fixed λ 1e-8 at every step, a ρ of 0.80
  held; `SAVE_EPOCHS` training unchanged, epoch 5's file the final weights; the warm start's
  initial test metric its source epoch's exactly; κ chunked equal to whole. Taken before #319
  (CP4.4b) merged, at the orchestrator's request: the PR is a draft until #319 merges and
  `origin/main` is merged into it, `/verify` then rerun.
  2026-12-25, the author: merge now (#319 merged); `origin/main` (`cf8a99f`) merged as
  `5f4b32e`, every conflict (`common/`, `CLAUDE.md`, roadmap, progress) both sides kept, CP4.4b's
  `costs.json` step count kept; `/verify` rerun on the merge.
- Decisions: none new (D17, D18 of 2026-12-21). Read as implementation calls, for the
  author's notice: the crate's `runs/` gains the run-file names (root `CLAUDE.md`'s rule)
  where the proposal's §7.1 says "examples only"; a warm-started run is tagged `_init` and
  records its source; κ's example takes its weights files explicitly.
- Review: plan review PASS (2026-12-21; advisories: a run stopped before a named epoch never
  prints its line, now in CP5.7's; the κ example refits the normaliser from the data file;
  no smoke step was rejected); code quality APPROVE with findings: F1 (`SAVE_EPOCHS` read after
  the run directory), F3 (the warm start's source unrecorded), F4 (a resumed run could not
  replace an epoch's file) and nits fixed; F2, F5, F6 left as follow-ups, F7 (the plan's
  default weights and Ritz ≥ μ test) settled in the plan. Report
  `docs/code-quality/thermo-nuclear-review-2026-12-21-replication-cp5-3.md` (git-ignored).
- Existing outputs: unchanged bit for bit: the 8 `fno_bit_identity` dumps identical to
  `main`'s; AdamW and Gauss–Newton runs with the variables unset equal to `main`'s but for wall
  times. A run that sets none of the variables gains no file.
- Follow-ups: CP5.3's line (F2, F5, F6); CP5.7's line (the prefix's stop and the hybrids'
  `INIT_WEIGHTS`).

## 2026-12-27: CP5.10 The runtime figure
- Done: plan `docs/replication/tasks/CP5.10.md`. `replication_plots` draws `<stem>_time.png`: the
  best test metric and, below it, the training loss (for the runs that record it) against wall
  clock in hours, linear, from the initial point; each run's plateau (D5) marked by its start and
  end, from the span the table uses (`plateau_span`); a hue per solver, our runs solid, PETScML's
  dashed. Drawn for the twelve results files' run sets, each file naming it with proposal §4's
  note; the PNGs are in the main checkout's `runs/<set>/plots/`.
- Tests: the marks in hours (closed, open, from hour 0, none, a 0-step plateau), the solver's name
  from a PETScML directory, the shades; the existing tests unedited.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test` (995 passed), all
  on Flex. Not run locally: `datagen` and metal (no such code touched; CI runs `datagen`).
  2026-12-28: `origin/main` (`fb8496e`, with CP5.3 and CO6.5) merged, the conflicts (this file, the
  roadmap's status line) both sides kept; the same checks rerun on the merge (1,003 passed), and
  the twelve run sets' tables and figures byte for byte the same.
- Decisions: none new.
- Review: plan review FAIL (a clippy type; `@` in CP2.5's labels read as gnuplot markup), code
  quality BLOCKED (the panels copied `figure`'s series code); all fixed. Round 2: PASS and
  APPROVE, its three small findings fixed (a match arm, two comments).
- Existing outputs: unchanged: the table, `_test.png` and `_loss.png` byte for byte `main`'s on all
  twelve run sets, and on CP5.4's and CP5.5's two.
- Follow-ups: CP5.4's and CP5.5's reports add the figure (#337). Left as they are: the two older
  figures garble labels with `@` (CP2.5's), since their files must not change.
