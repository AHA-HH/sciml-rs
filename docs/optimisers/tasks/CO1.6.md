# CO1.6 Tidy `trainer/tests.rs`

Started 2026-12-04 on `optimisers/co1-6`. Roadmap: "CO1.6 Tidy `trainer/tests.rs`. CO1.5's
code-quality review: (F1) its 11 sections, named by the phase that added them, become
submodules named by what they test, with the shared helpers in `trainer/tests/mod.rs`; (F2)
`train_built` moves from `trainer.rs` into the tests …; (F3) the repeated
`load_poisson_uniform` closures and temporary-directory setup become fixtures. Also from
library CM0.6: the training config passed as the data config to `save_configs` (CM0.3's F6,
four sites), and `train_fno_none_matches_identity_path` named for `train`; and … the
`M = FNO<R>` default dropped from `TrainingComponents` once `train_built` is in the tests
… Also from CO3.3's code-quality review (F8): `trainer/tests.rs`, 1,502 lines, split by
subject. *Done when:* the same tests, by name but for their new module path, and count,
pass; no code outside `#[cfg(test)]` changed. *Needs:* CO1.5; no other `training/` task open
beside it." Proposal: none (a test refactor; constraint 1 of `docs/design/optimisers.md` §2).

## Goal
Split `training/trainer/tests.rs` (1,613 lines on `3485606`, after library CM1.7f) by
subject, with shared helpers and fixtures in `trainer/tests/mod.rs`, without changing any
test's assertions.

## Acceptance (roadmap *Done when*, verbatim)
"the same tests, by name but for their new module path, and count, pass; no code outside
`#[cfg(test)]` changed."

Two exceptions the roadmap line itself asks for: `train_fno_none_matches_identity_path`
becomes `train_none_matches_identity_path` (named for `train`), and the `M = FNO<R>`
default leaves `TrainingComponents` (a signature outside `#[cfg(test)]`; no non-test user
relies on it: `build_components` and every loop already name `M`).

## Read first
- `src/neural_operators/training/trainer.rs` (`train_built`, `TrainingComponents`).
- `src/neural_operators/training/trainer/tests.rs`, `trainer/tests/incremental.rs`.
- `src/neural_operators/training/fixtures.rs` (`tiny_dataset`, `tiny_model_cfg`, shared
  with other modules' tests; unchanged).

## Changes
- `trainer/tests.rs` becomes `trainer/tests/mod.rs`: the imports, the shared helpers
  (`metric_bits`, `interrupt_at`, `weights`, `exact_backend`, `assert_same_metrics`,
  `assert_same_weights`, `deterministic_weights`, `parallel_components`, `train_built`) and
  the fixtures (F3):
  - `temp_root(tag)`: `sciml_rs_<tag>_<pid>` under the temporary directory, emptied and
    created (each test's directory name kept);
  - `tiny_components(cfg, n_train, device)`: the Burgers-shaped `build_components` call
    repeated in most tests (`tiny_dataset(3)` as the test split, as everywhere today);
  - `PoissonFixture` (was `gn_smoke_fixture` and `train_poisson_smoke`'s copy of it):
    `new(dir)`, `load()` (the `load_poisson_uniform` call) and `components(cfg, device)`
    (the repeated load-and-build closure);
  - `save_tiny_configs(run, model_cfg, train_cfg)`: `save_configs` with a real data config
    (`DatasetConfig`), not the training config (CM0.3's F6; six sites today, incremental's
    included).
- Submodules by subject (test names unchanged):
  - `components`: what `build_components` builds and refuses, the old config's Adam;
  - `train_paths`: `train` and `train_components` against the loop and older paths, the observer,
    the budget, the initial point, device against host loaders;
  - `poisson`: `train_poisson_smoke`;
  - `resume`: checkpoint and resume on Adam;
  - `replicas`: replicas, and every optimiser's refusal of them;
  - `gauss_newton`, `lbfgs`: their smoke and resume tests;
  - `optimizers`: AdamW, 2.0.0's AdamW and SOAP;
  - `schedule_and_loss`: the step schedule and the squared loss;
  - `incremental`: unchanged but for the fixtures.
- `train_built` moves into `tests/mod.rs`; `TrainingComponents<R, RM1, M>` without default;
  its doc line loses "the FNO by default".
- Conventions: none.

## Tests that prove it
- `cargo test --lib -- --list` restricted to `training::trainer::tests`: 36 tests before and
  after, the names equal after stripping the module path, but for the one rename.
- Every one of them passes; no assertion edited (the reviewer diffs the test bodies).
- Constraint 1: `tests/fno_bit_identity.rs`'s release dumps on `main` (`3485606`) and the
  branch, `cmp`ed.

## Checks
`/verify` (fmt, clippy all targets and examples, `cargo test`, `cargo doc`, datagen clippy
and tests). Every cargo command with `CARGO_TARGET_DIR=~/sciml-rs-target/co1-6`.

## VM runs
None.

## Constraints and risks
Constraint 1 (every output bit for bit): only test code moves, and `train_built` is
test-only; the default type parameter's removal cannot change code generation. Risk: a test
lost or renamed in the move, caught by the list comparison.

## Pending runs
None.

## Open questions
None.

Named in the code `train_paths` and `replicas`, not `train` and `data_parallel`, which
would clash with `trainer::train` and the `training::data_parallel` import (both reviews).
