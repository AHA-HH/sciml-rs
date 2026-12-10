# CO0.6 The O0 tidy

Started 2026-12-10 on `optimisers/co0-6`. Roadmap: CO0.6 (O0's gate, Q4 (b), the author,
2026-12-09). Proposal: §1.4, §2 (constraint 1), §10. Review:
`docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O0-gate.md` (git-ignored),
B1, F1, F2, F3.

## Goal
Four behaviour-preserving tidies from the O0 gate's code-quality review, no model output
moved.

## Acceptance (roadmap *Done when*, verbatim)
"The four items, and constraint 1 shown as CO0.4 did (`tests/fno_bit_identity.rs`'s dumps
equal, configs byte for byte with no variable set)." The items:
1. B1: `gn_profile`'s `counts` takes `ObjectiveEvaluations`'s warm-start rule (no
   warm-start product on a `CgStop::ZeroRhs` step) instead of its own.
2. F1: `RunDir::start_secs`, so `runs` both writes and reads the `<name>[_<k>]_<secs>` rule
   and `tracking::builder::start_ms` calls it (`create_at` back to private if the test
   allows).
3. F2: `EPOCHS` read once in `common::training_config`, not in each example;
   `train_poisson`'s Gauss–Newton check in its per-optimiser `match`; `poisson.rs`'s doc on
   `EPOCHS` made consistent.
4. F3: the commit read once in `common::session`, not in each example (no `build.rs`
   stamp, Q4 (c)).

Otherwise the profilers stay frozen (Q4 (a)).

## Read first
`examples/profile/gn_profile.rs` (`counts`, its tests); `optim/gauss_newton/step.rs`
(`ObjectiveEvaluations::next`); `runs/mod.rs` (`create`, `create_at`, its tests);
`tracking/builder.rs` (`start_ms`, `dir_name`, `collided_run_exports_its_true_start_time`);
`examples/train/common.rs` (`training_config`, `session`, `Measured`); the five training
examples (`burgers`, `darcy`, `poisson`, `poisson3d`, `navier_stokes`).

## Changes
1. `gn_profile::counts`: the warm-start product only when `cg_stop != ZeroRhs`, as the
   library; its doc and `Counts::products`' doc say so. Nothing else in the profiler.
2. `runs/mod.rs`: `pub fn RunDir::start_secs(&self) -> Option<u64>`, the last `_` segment
   of the directory's name; `create_at` private. `tracking/builder.rs`: `start_ms` no longer
   parses the name: it is `run.start_secs().map_or(now_ms, |s| s as i64 * 1000)` (kept as
   a helper for its two callers, as the roadmap's "`start_ms` calls it"). The collided
   test in `tracking` opens a directory of the collided name (its `fresh_run` helper)
   instead of calling `create_at`; `runs`' collision test also checks `start_secs`.
3. `common::training_config` reads `EPOCHS` over `lit.epochs`; the five examples pass their
   literal. `train_poisson`'s guard moves into `training_config`'s `match`: see Open
   questions, Q1 (implemented as recommended there). `poisson.rs`'s `EPOCHS` paragraph says
   which arms read it, and `common.rs`'s module docs list `EPOCHS` with the other variables.
4. `common::session` reads `git_commit()` first and returns it as the `Session`'s sixth
   element; the five examples drop their own read and take it from there (`Measured`'s
   field stays, filled from the session).

Public API: `RunDir::start_secs` added; `RunDir::create_at` was `pub(crate)`, now private.
Conventions: none.

## Tests that prove it
- `gn_profile`: a new case, a warm step stopping on `ZeroRhs` (0 iterations) counts no
  product, where the old rule panicked ("unexplained"); the four existing cases unchanged.
- `runs`: `create_twice_in_one_second_gives_two_directories` also asserts `start_secs` is
  `Some(100)` for all three; a directory without a numeric suffix gives `None`.
- `tracking` (behind `mlflow`): `collided_run_exports_its_true_start_time` unchanged in its
  assertions.
- Constraint 1, against `origin/main` (`5323068`) in a worktree: `fno_bit_identity`
  (release, `--ignored`) dumps `cmp`-equal; for each of the five training examples,
  `model_cfg.json`, `train_cfg.json` and `data_cfg.json` byte for byte equal with no
  variable set (the run stopped once its configs are written), and the run names equal
  but for the stamp; also with `EPOCHS=2`.

## Checks
`/verify` (fmt, clippy all targets, clippy examples, `cargo test`, `cargo doc`,
`--features mlflow` for `tracking`, datagen clippy and tests), and the constraint 1 runs
above. Metal: not backend-sensitive (no tensor code changed).

## VM runs
None.

## Constraints and risks
- Constraint 1: no training path changes; the config an example builds must be the same
  bytes. A wrong `EPOCHS` default (a literal not passed through) would show in
  `train_cfg.json`.
- `poisson3d.rs` (laplace3d) and `navier_stokes.rs` (replication): no open PR of theirs
  touches either file (checked 2026-12-10: #261, #262).
- The profilers are otherwise frozen (Q4 (a)).

## Pending runs
None.

## Open questions
- Q1 (item 3, the guard's home). `train_poisson` refuses `EPOCHS` with Gauss–Newton and
  hybrid. Moving that guard as is into `training_config`'s shared `gauss-newton` arm would
  also refuse it in `train_burgers`, `train_darcy` and `train_navier_stokes`, where
  `EPOCHS` is Gauss–Newton's documented cap and O1's own runs set it
  (`docs/optimisers/co1_3_runs.sh:73`, `EPOCHS=100000`). Recommended: the guard in the
  `hybrid` arm only (a hybrid run's Adam half is half the `EPOCHS` literal, so `EPOCHS`
  stays unset there), and `train_poisson`'s Gauss–Newton then takes `EPOCHS` as its cap,
  as every other example. Alternatives: (b) drop the guard entirely (the review's other
  option); (c) refuse `EPOCHS` with Gauss–Newton in every example, which breaks
  `co1_3_runs.sh`.
  Answer, signed off 2026-12-10: (a), as recommended: the EPOCHS guard stays in the hybrid arm only; plain Gauss-Newton in train_poisson takes EPOCHS as its cap like every other example.
