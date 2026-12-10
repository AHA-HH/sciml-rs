# CO1.8 The training config tidy

Started 2026-12-10 on `optimisers/co1-8`. Roadmap: "CO1.8 The training config tidy. From the
same review (Q5 (c)). (1) F2: `TrainLoss::objective`, retiring `TrainingConfig::squared_loss()`'s
`bool` into `BatchObjective`. (2) F3: the squared-loss path's per-sample relative L² computed
once, kept only if `tests/fno_bit_identity.rs`'s dumps stay equal, else dropped. (3) F4: one
owner for the weight decay across `OptimizerConfig`'s variants. (4) F5: `loss` and
`lr_schedule` documented as the Adam path's, and cleared (not asserted) on the other paths, so
`train_navier_stokes`'s Gauss–Newton runs keep working. `OPTIMIZER=adamw`'s step schedule stays
(the PETScML preset, Q5 (d)). … Also, from CO2.5 (Q2 (a), the author, 2026-12-10): every caller
of `training::fixtures::deterministic_weights` … on `optim::gauss_newton::deterministic_weights`
with its phase, and the wrapper deleted; needs CM1.9b2 merged and `models/fno/`, `layers/` free."
Proposal: §2 (constraint 1). Review:
`docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O1-gate.md` (git-ignored),
findings 2.2, 3.1, 4.1, 4.2.

## Goal
The training config says once what each run optimises, with which decay, and a saved config
records no setting its run ignored.

## Acceptance
The four items and the wrapper removal; constraint 1 shown (`tests/fno_bit_identity.rs`'s
dumps `cmp`-equal to `main`'s).

## Read first
`training/{config,step,trainer,mixed_precision,fixtures}.rs`, `trainer/tests/schedule_and_loss.rs`,
`examples/train/common/{config,run}.rs`, `examples/train/navier_stokes.rs`.

## Changes
1. `step::StepLoss` gains `rel: Tensor<1>`, the per-sample relative L² (`Reduction::None`);
   `l2_sum` is `rel.clone().sum()`, the same operation `Reduction::Sum` applies, so the
   default path's graph is unchanged.
2. `TrainLoss::objective(&self, &StepLoss) -> Tensor<1>`, an exhaustive match: `RelL2` the
   summed L², `SquaredRelL2` `rel²`'s mean (from the shared `rel`, F3). `BatchObjective` takes
   `loss: Option<&TrainLoss>` (`None` the default) in place of `squared_loss: bool`;
   `TrainingConfig::squared_loss()` deleted; `one_device_only` matches the variant.
   `step::squared_rel_l2` stays only as the test's independent oracle (`#[cfg(test)]`).
3. `TrainingConfig::effective_weight_decay()`, an exhaustive match over `OptimizerConfig`: the
   one place that says which field supplies a run's decay (the field for Adam and AdamW, the
   variant's own for Gauss–Newton's μ, L-BFGS's μ, SOAP and 2.0.0's AdamW); the variants' docs
   point to it. `gauss_newton()`, `lbfgs()` and `soap()` all exhaustive (the review's
   consistency point). Saved configs unchanged (no serde change).
4. `loss` and `lr_schedule` documented as the Adam path's;
   `TrainingConfig::without_unused_adam_settings()` clears both when no epoch of the run takes
   the Adam path (Gauss–Newton without `adam_epochs`, L-BFGS); a hybrid run keeps them (its
   Adam epochs use both). `examples/train/common/run.rs`'s `create_run` applies it before
   `save_configs`, the one place every example saves a new run's config.
5. Every caller of `training::fixtures::deterministic_weights` calls
   `optim::gauss_newton::deterministic_weights(…, 0.2, …)`; the wrapper deleted. Callers in
   `models/fno/tests/grid.rs` and `layers/spectral_convolution/tests.rs` are CM1.9b3's
   modules: checked against `operators/cm1-9b3` (committed and its worktree) before editing.

No convention changes, no dependency changes.

## Tests that prove it
- `TrainLoss::objective`: a unit test against `squared_rel_l2` and `l2_sum` (bit for bit).
- `squared_loss_steps_on_the_squared_objective` (existing; bit for bit against the
  independent `squared_rel_l2(out, target)` gradient): the squared path unchanged by F3.
- `effective_weight_decay`: one test over every variant.
- `without_unused_adam_settings`: cleared for Gauss–Newton and L-BFGS, kept for Adam, AdamW,
  SOAP, 2.0.0's AdamW and a hybrid run.
- Constraint 1: `tests/fno_bit_identity.rs`'s dumps on this branch and on `main`, `cmp`-equal.
- Configs: `train_cfg.json` with no variable set unchanged (default Adam: nothing cleared).

## Checks
`/verify` (fmt, clippy all targets and examples, `cargo test`, `cargo doc`, datagen, the
bit-identity dumps against `main`).

## VM runs
None.

## Constraints and risks
Constraint 1: the default path's graph is unchanged by construction (item 1); shown by the
dumps. Behaviour change by design (item 4): a new Gauss–Newton or L-BFGS run of
`train_navier_stokes` or `RECIPE=petscml train_burgers` saves `loss: null` instead of the
squared loss it never used; resumed and existing runs read as before.

## Pending runs
None.

## Open questions
