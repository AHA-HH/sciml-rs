# CL4.3 3D example cleanup

Started 2026-12-02 on `laplace3d/cl4-3`. Roadmap: "CL4.3 3D example cleanup. L4 gate review,
steps 1–3". Proposal: §1.4, §2 (constraint 1), §6 (a separate 3D example). Source: the L4
gate's thermo-nuclear review (git-ignored,
`docs/code-quality/thermo-nuclear-review-2026-12-02-laplace3d-L4-gate.md`), steps 1–3
(F1, F4, F7, F5).

## Goal
Remove `train_poisson3d`'s drifted copy of the training session code, build the 3D/2D
evaluation record once, and make the 2D-only Poisson examples refuse a 3D run.

## Acceptance (roadmap *Done when*, verbatim)
"a two-epoch n = 33 run on the Mac, a resume and `predict_poisson3d` pass, `costs.json`
matching a run before the change but for the commit; the 2D suite unedited (constraint 1)."

Also from the roadmap line: the commit read at the start of a run (CO0.4; closes optimisers
CO0.5 part (2)); `training_config` with `&["adam"]`; `common.rs`'s Gauss–Newton literals as
placeholder values in the 3D example, no 2D example's literals edited (the author,
2026-12-02).

## Read first
`examples/train/poisson3d.rs`, `examples/train/common.rs`, `examples/train/poisson.rs`
(`main`, its use of `common`), `src/neural_operators/metrics/poisson/{mod,tests}.rs`
(`evaluate`, `evaluate_3d`, `evaluate_core`, `nd_boundary_at_rank_two_matches_2d`),
`examples/predict/{poisson_matrix,poisson_plot,poisson_resolution}.rs`.

## Changes
1. `examples/train/poisson3d.rs` (F1): `mod common;`; `common::session::<5, PoissonConfig>`,
   `common::env_var("EPOCHS")`, `common::CHECKPOINT_EVERY`,
   `common::training_config(&["adam"], seed, &lit)` with `Literals { gn: <placeholders>,
   hybrid_adam_epochs: None, lbfgs: None }`, and `RunCosts { dataset_*: Some(..),
   ..common::run_costs(..) }`; `git_commit()` read first in `main`. Deleted: `reopen`, the
   resume match, the `EPOCHS` parse, `CHECKPOINT_EVERY`, the `RunCosts` literal.
   `train_cfg.json` stays as before: `training_config`'s extra fields are their defaults
   under `adam`. New behaviour: `OPTIMIZER` other than `adam` and `TIME_BUDGET_S` are
   refused, `WEIGHT_DECAY` overrides (validated), as in the 2D examples. `common.rs`'s module
   doc and root `CLAUDE.md` name the fourth includer (docs only).
2. `metrics/poisson/mod.rs` (F4): `evaluate_core` takes `error1` and `plot_run_dir:
   Option<&Path>` and builds the value once; `evaluate` and `evaluate_3d` call it. Public
   API unchanged.
3. `metrics/poisson/tests.rs` (F7): `nd_boundary_at_rank_two_matches_2d` asserts bit
   identity (`to_bits`); deleted instead if it is not bitwise (the whole-errors
   `nd_rank_two_is_bit_identical_to_2d` covers it). Only this 3D-vs-frozen test changes; the
   D2 oracle and the 2D tests are unedited.
4. `poisson_matrix` (F5): refuses a run whose `model_config().modes.len() != 2`, before
   loading anything else. 2D runs pass the check unchanged. `poisson_plot` and
   `poisson_resolution` already refuse a 3D run first thing: `load_model::<FNO<4>>` is their
   first load, and `FNOConfig::init` asserts the modes' length ("FNO<4> needs 2 modes, config
   has 3"); a guard there was added, then removed on the code-quality review's G1.

Conventions: none.

## Tests that prove it
- Short runs (Mac, metal): `EPOCHS=2 train_poisson3d -- 4 33` on `origin/main` (7a737b2)
  before the change and on the branch after; `costs.json` equal key for key except
  `git_commit`, times and nothing else (`training_time_s`, `load_time_s`); `train_cfg.json`,
  `model_cfg.json`, `data_cfg.json` byte-identical. Then `--resume` the branch run (after
  raising nothing: resume from the last checkpoint re-runs zero epochs or the last, as the
  2D resume does) and `predict_poisson3d` on it, both exit 0.
- `cargo test neural_operators::metrics::poisson` (the "running N tests" line), D2 oracle
  unedited and passing; the changed test bitwise.
- F5: `poisson_matrix`, `poisson_plot` and `poisson_resolution` on the 3D run directory
  each fail with the new message.

## Checks
`/verify` (fmt, the CI clippy jobs, `cargo clippy --all-targets -- -D warnings`, `cargo
test`, `cargo doc`, datagen); the runs above.

## VM runs
None.

## Constraints and risks
Constraint 1: no 2D output changes. `evaluate` builds the same record (same fields, same
values); the 2D examples gain only a guard that 2D runs pass; no 2D test edited; no 2D
example's literals or `common.rs` code edited (its module doc only). `training/` not edited (optimisers CO3.3 holds it).

## Pending runs
None.

## Open questions
None.
