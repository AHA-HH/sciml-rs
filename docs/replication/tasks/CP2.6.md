# CP2.6 Tidy `runs/` (the recorded follow-ups)

Started 2026-12-08 on `replication/cp2-6`. Roadmap: P2, CP2.6 (added 2026-12-08, the
author). Proposal: §8 (the shared run layout); the follow-ups in CP1.5's and CP2.4a's
roadmap lines and their code-quality reports
(`docs/code-quality/thermo-nuclear-review-2026-12-07-replication-cp1-5.md` F1–F3,
`…-2026-12-08-replication-cp2-4a.md` F1, F3; git-ignored, in the main checkout).

## Goal
The follow-ups recorded against `runs/` done with no behaviour change: typed rows, one
place for line-numbered and `InvalidData` errors, `runs/mod.rs` split by concern, and the
Gauss–Newton pass rule next to the step that makes it.

## Acceptance (roadmap *Done when*)
"every reader returns the same values: the existing `runs/` tests unchanged and passing, the
fixtures unchanged, `replication_plots`' tables on every run directory of the main checkout
with `gn_steps.csv` or `steps.csv` byte for byte against `main`; a test that
`objective_evaluations` equals the Φ evaluations counted in real `GaussNewton::step`s;
constraint 1 by the `fno_bit_identity` dumps; `runs/mod.rs` under 700 lines."

## Read first
`src/neural_operators/runs/{mod,csv,curve,gn_steps,lbfgs_steps,costs,checkpoint}.rs`;
`src/neural_operators/optim/gauss_newton/step.rs` (`Passes`, `step`, `preconditioner`,
`select`), `cg.rs` (`CgStop`, the warm start's r₀, the negative-curvature stop).

## Changes
- **CP1.5 F1, F2, F3 (`runs/csv.rs`).** `read_columns<T, const N>(path, [&str; N]) ->
  Vec<[Option<T>; N]>`, callers destructure (`for [epoch, calls] in …`);
  `read_required_columns` (an empty field is the parse error, as `sum_passes` had it);
  `bad_row(row, what)` the one line-numbered error (`line N: …`, the header's offset in one place) and `invalid_data(msg)`
  the one `InvalidData` constructor, used by every reader in `runs/` (`read_metrics_csv`,
  `truncate_metrics_csv`, `read_columns`, `sum_passes`, `curve.rs`'s `invalid`).
- **CP2.4a F1 (`optim/gauss_newton/step.rs`).** The pass costs named once
  (`GRADIENT`, `PROBE`, `CG_PRODUCT`, `OBJECTIVE`, `ADJOINT_CHECK`), used by `step` and
  `preconditioner` (same numbers: constraint 1), and a public `ObjectiveEvaluations`, fed a
  run's steps in order as `StepPasses` (from a `GnStep` or a row), which owns CG's product
  count (iterations, + the warm start's r₀ unless `ZeroRhs`, + a negative-curvature stop's
  last product) and the warm start itself (none at step 0, then held from the first step
  not stopping on `ZeroRhs`). A `const` assertion that the costs it relies on (gradient
  and probe balanced, objective (1, 0)) hold. `step.rs`' tests moved to `step/tests.rs`
  (code-quality round 1's blocker: the file past 1,000 lines).
- **CP2.4a F3 (`runs/gn_steps.rs`).** `read_rows(path) -> Vec<GnStepRow>` (epoch, step,
  `StepPasses` with `cg_stop: CgStop`, `phi_after`), one read of the file, the typed
  inverse of the writer for what the curve reads; `our_curve` groups those rows by epoch
  through `ObjectiveEvaluations` (no CG or warm-start knowledge left in `curve.rs`).
- **`runs/mod.rs` split by concern** (inherent `impl RunDir` blocks in the module of each
  file family): configs, model and normalizers to a new `runs/model.rs` (the config
  loaders `curve.rs` and `costs.rs` share stay in `mod.rs`, as do the step-file helpers
  both step files share); `metrics.csv` to
  `csv.rs`; the step files to `gn_steps.rs` / `lbfgs_steps.rs`; costs to `costs.rs`; the
  checkpoint to `checkpoint.rs`. `mod.rs` keeps the names, `EpochMetrics`, `RunDir`,
  `create`, `open`, `path`, `save_plot`, `artifacts`, and its tests (unedited). Public API
  unchanged.
- Error texts: kept, except for `gn_steps.csv` rows our writer never writes (an empty
  required field, or a fractional or negative `epoch`, `step`, `forward_passes`,
  `backward_passes` or `cg_iterations`, now reads `line N: could not parse <column>`, as
  every other `runs/` reader, in place of `empty <column>`, `epoch x is not a whole
  number` or a value; the rows are now checked one by one, so the first bad row's error
  wins). `cg_stop` and "forward passes below the rule's" keep their text.
- No convention, no dependency.

## Tests that prove it
- Every existing `runs/` test unedited and passing (the fixtures' values, the frozen error
  texts), but `read_columns_by_name_with_empty_and_missing_fields_none`, whose call
  changes shape (arrays for `Vec`s), same values and texts.
- New in `step/tests.rs`: `objective_evaluations_counts_the_steps_phi_evaluations`: real
  steps (Hutchinson preconditioner, adjoint check every other step, a warm start, a
  rejected step on the wrong-J v problem) with the Φ evaluations counted by a test-only
  counter in `select`'s closure; an `ObjectiveEvaluations` fed the reports alone equals
  the count on every step, and the warm start it follows equals the optimiser's own;
  `objective_evaluations_keeps_the_warm_start_through_zero_rhs` for the cases real steps
  here do not reach.
- New in `gn_steps.rs`: `read_rows` round-trips the writer's rows.
- `replication_plots` over every run directory of the main checkout with `gn_steps.csv`
  or `steps.csv`, `main` against the branch (separate target directories), `cmp` of the
  tables.
- `fno_bit_identity` dumps, `main` against the branch, `cmp`.

## Checks
`/verify`; the two comparisons above. `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-6` (and
`~/sciml-rs-target/cp2-6-main` for `main`'s side, from a detached worktree of `1e9afd4`).

## VM runs
None.

## Constraints and risks
- Constraint 1: `step.rs`' pass counts change spelling only (named constants of the same
  values); the counter is `#[cfg(test)]`. Shown by the dumps.
- Other lanes: CM1.7h in `training/`, CP2.5 in `tools/petscml/`: not touched.

## Pending runs
None.

## Open questions
None.
