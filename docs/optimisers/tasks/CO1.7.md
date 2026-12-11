# CO1.7 The examples' run lifecycle

Started 2026-12-10 on `optimisers/co1-7`. Roadmap: CO1.7 (the O1 gate's Q5 (a) and (b), the
author, 2026-12-09). Proposal: §1.4, §2 (constraint 1), §10. Reviews (git-ignored):
`docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O1-gate.md` (B1, B2, F1, F8,
F9) and `docs/code-quality/thermo-nuclear-review-2026-12-10-optimisers-co0-6.md` (F-1).

## Goal
The five training examples share one run lifecycle and one parse of the optimiser in
`examples/train/common.rs`, with no change to any model output or saved config.

## Acceptance (roadmap *Done when*, verbatim)
"The six items; constraint 1 shown (configs byte for byte with no variable set,
`tests/fno_bit_identity.rs`'s dumps equal); run names unchanged but for the new tag." The
items:
1. B1: the run lifecycle (seed tag, `RunDir::create`, `save_configs`; the prior time,
   resumes, timed `build_components` + `train_components`, `Measured`; the save tail) in
   `common` (`create_run`, `train_and_save`).
2. B2: the optimiser parsed once in `common`; `run_costs`, `reopen` and the run-name tag
   derived from it; the counts from the library's `gn_passes`, `lbfgs_passes`,
   `training_passes`; every new run name tagged by its optimiser, the same set in every
   example (`poisson3d` included); existing directories keep their names.
3. F1: `Literals::gn` an `Option`, the allowed optimisers derived from `Literals`.
4. F8: `gn.rs`'s rank-3 test and `assert_same_weights`'s copy shared.
5. F9: the run scripts clear every training variable, not a hand-kept list.
6. F-1: `common::Session` a struct with named fields.

## Read first
`examples/train/{common,burgers,darcy,navier_stokes,poisson,poisson3d}.rs`;
`training/trainer.rs` (`build_components`, `train_components`, `EpochObserver`);
`training/data_parallel.rs` (`replicas`); `training/config.rs` (`OptimizerConfig`);
`runs/` (`save_configs`, `truncate_*`, `gn_passes`, `lbfgs_passes`);
`docs/optimisers/co0_1_runs.sh`, `co1_3_runs.sh`.

## Changes
- `common`:
  - `Arm`, the optimiser: `Adam`, `AdamW`, `GaussNewton`, `Hybrid`, `Lbfgs`, `Soap`,
    `NeuralopAdamW`. Parsed once from `OPTIMIZER` (`FromStr`), recovered from a saved
    `TrainingConfig` (`Arm::of`, one exhaustive match), with `tag()` and `takes_budget()`.
    `training_config` matches on it (no booleans, no `unreachable!`); `run_costs` and
    `reopen` dispatch on `Arm::of(train_cfg)`.
  - Tags: Adam `""` (default runs keep their names), AdamW `_adamw` (new), Gauss–Newton
    `_gn`, hybrid `_hybrid`, L-BFGS `_lbfgs`, SOAP `_soap`, 2.0.0's AdamW `_nadamw` (as
    `train_poisson` has them today), one rule for every example.
  - `Literals::gn: Option<GnLiterals>`; `Literals::plain_arms: &'static [Arm]`, the arms without
    literals that the example takes (Adam, AdamW, 2.0.0's AdamW). The allowed set is
    `plain_arms` plus each arm whose literals are `Some` (Gauss–Newton: `gn`; hybrid: `gn` and
    `hybrid_adam_epochs`; L-BFGS: `lbfgs`; SOAP: `soap`). The `allowed` string list
    is gone. Each example keeps exactly the arms it takes today.
  - `create_run(stem, tags, model_cfg, train_cfg, data_cfg)`: the name
    `{stem}{seed tag}{tags}{arm tag}{option tags}`, the directory, `save_configs`.
  - `Session` a struct (`run`, `model_cfg`, `train_cfg`, `data_cfg`, `resume`,
    `git_commit`).
  - `Data` (`train`, `test`, `load_time_s`, `normalizers: Option<Normalizers>`,
    `dataset_wall_time_s`) and `Data::load` (times the loader).
  - `train_and_save(session, data, device, parallel, also)`: prior time and resumes, the
    timed replicas + `build_components` + `train_components`, the upload bytes (inputs and
    targets as stored, once per device), `Measured`, `run_costs`, the save tail (plot,
    normalisers, weights, costs) and "run written to". Returns the run.
- The five examples: `new_run` builds stem and tags and calls `create_run`; `main` loads
  `Data` and calls `train_and_save`. `train_poisson` passes its extra devices and the
  MLflow observer, and finishes MLflow after it.
- `docs/optimisers/train_vars.sh` (new): `train_vars <repo>` prints every upper-case
  string literal in `examples/train/` and `src/`, a superset of the variables they read;
  `co0_1_runs.sh` and `co1_3_runs.sh` unset those (and Burn's `BURN_DEVICE`) in place of
  their hand-kept `env -u` lists.
- Item 4 (in `src/neural_operators/training/`, CM1.9b's area): moved to CO2.5 (Q1 (a));
  the roadmap's CO1.7 and CO2.5 lines amended.
- Conventions: none.

## Tests that prove it
- Constraint 1, against `origin/main` in a second worktree, debug builds, `datasets/`
  linked from the main checkout:
  - for each example and each `OPTIMIZER` it takes (and unset), `model_cfg.json`,
    `train_cfg.json` and `data_cfg.json` byte for byte equal (the run stopped once its
    configs are written; examples whose new run needs no data stop at the missing
    dataset), and the run name equal but for the stamp and, for AdamW, the new `_adamw`;
  - an unlisted `OPTIMIZER` refused by both with the same set (message order aside);
  - `fno_bit_identity` (`--release -- --ignored`) dumps `cmp`-equal.
- `costs.json` and the lifecycle: one short real run where a dataset is on the Mac
  (`EPOCHS=1`; Burgers or Poisson n = 33/65 if present) on both checkouts, `costs.json`
  equal in every key but times and commit, then a `--resume` of it.
- `train_vars.sh`: its list holds every name of both old `env -u` lists (checked when
  written: it does), and `bash -n` on both scripts.

## Checks
`/verify` (fmt, clippy all targets, clippy examples, `cargo test`, `cargo doc`, datagen
clippy/tests), and the constraint 1 runs above. Metal: not backend-sensitive (no tensor
code changes).

## VM runs
None.

## Constraints and risks
- Constraint 1: no library code changes; the config each example builds must be the same
  bytes, and the upload bytes the same numbers (`train_burgers`'s `n·s·2·4` equals inputs
  plus targets as stored).
- Running beside CM1.9b (`training/`, `models/fno/`, `poisson_parity`): this task stays in
  `examples/train/` and `docs/optimisers/` unless Q1 says otherwise.
- `poisson3d.rs` (laplace3d) and `navier_stokes.rs` (replication): no open PR of theirs
  touches either (checked 2026-12-10: #261, #270).
- New `OPTIMIZER=adamw` runs of `train_burgers`, `train_darcy` and `train_navier_stokes`
  gain `_adamw`; scripts that find a run by name read "run written to", not the name.
  CO1.4's `co1_4_runs.sh` (#195's branch) keeps its own `env -u` list: a follow-up there.

## Pending runs
None.

## Open questions
- Q1 (item 4, F8, in `training/`): sent to the orchestrator 2026-12-10. Recommended (a):
  leave it to CM1.9b or a follow-up after it; (b) do it here now; (c) do it here after
  CM1.9b merges.
  Answer, signed off 2026-12-10: (a). Item 4 moves to CO2.5 (the second-order arms tidy, in
  `training/` after CM1.9b), which gains the two test dedupes; CO1.7 touches only
  `examples/train/` and `docs/optimisers/`.
