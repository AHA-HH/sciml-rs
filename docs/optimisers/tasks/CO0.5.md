# CO0.5 Provenance leftovers of CO0.4

Started 2026-12-02 on `optimisers/co0-5`. Roadmap: "CO0.5 Provenance leftovers of CO0.4"
(follow-ups of CO0.4). Proposal: §1.4, §2 (constraint 1), §10.

## Scope
Part (1) only. Part (2), `train_poisson3d` reading the commit at the start, moved to
laplace3d's CL4.3 (the author, 2026-12-02, at the L4 gate: `train_poisson3d` onto
`examples/train/common.rs`, which reads the commit at the start); this task does not edit
`examples/train/poisson3d.rs`, nor `training/` (CO3.3 holds it).

## Goal
A collided run directory exports to MLflow with the second it started.

## Acceptance (roadmap *Done when*, part (1), verbatim)
"a test exports a collided directory with its true start time".

## Read first
`src/neural_operators/runs/mod.rs` (`RunDir::create`, `create_at`, its test);
`src/neural_operators/tracking/builder.rs` (`start_ms`, `export_requests`, its tests).

## Changes
- **`runs/mod.rs`**: `create_at` names a collided directory `<name>_<k>_<stamp>` (the
  author's choice, 2026-11-27, CO0.4's PR, question 1), so the last `_` segment is always
  the start second; it becomes `pub(crate)` so the tracking test can collide two runs at a
  fixed second. Doc comment and the module docs updated. Public API unchanged.
- **`tracking/builder.rs`**: no code change (`start_ms` already reads the last segment);
  one test.
- Conventions: none.

## Tests that prove it
- `runs::tests::create_twice_in_one_second_gives_two_directories`: names now `run_100`,
  `run_1_100`, `run_2_100` (updated expectation).
- `tracking::builder::tests::collided_run_exports_its_true_start_time` (behind `mlflow`):
  two `create_at` of one name at second 1,793,188,648; the second directory's export has
  `run_name` `<name>_1_1793188648`, `start_time` 1,793,188,648,000 and, with `costs.json`'s
  100 s, `end_time` 1,793,188,748,000. Fails on `main`'s naming (start 1,000 ms).

## Checks
`/verify` (fmt, the clippy runs, `cargo test`, `cargo doc`, datagen), and
`cargo test --features mlflow tracking::` for the new test.
Constraint 1: no model output moves; names change only on a collision, which no recorded
run has (CO0.4 added the suffix 2026-11-27).

## VM runs
None.

## Constraints and risks
- Existing directories named `<name>_<secs>_<k>` (from CO0.4 to this task) keep their
  names; `start_ms` still misreads those. None is known; none is renamed.

## Pending runs
None.

## Open questions
None.
