# CO2.5 The second-order arms tidy

Started 2026-12-10 on `optimisers/co2-5`. Roadmap: "CO2.5 The second-order arms tidy. From
the same review (Q4 (a)). (1) B1: one enum for the second-order arm in `TrainingComponents`
and the checkpoint (e.g. `SecondOrder::{GaussNewton, Lbfgs}`), in place of two `Option`s in
three places; the checkpoint bytes unchanged, shown. (2) B2: one `run_loop` over one step
sink, retiring the pass-through. (3) B3: the per-epoch metrics forward of `gn.rs` and
`lbfgs.rs` as one helper in `training/step.rs`. (4) F2: the pass counting named for both
arms, its rule documented once. (5) F3: the two resume tests sharing one driver. (6) F5: D4's
full-batch assert in `build_components`, before any run file; `train_components`' and
`training_loop`'s docs name L-BFGS rows; `Literals::lbfgs` a named struct. (7) From CO2.4's
review (2.1): the deterministic-weights helper's two `optim/` copies … and `training/fixtures`'
`deterministic_weights` as one `#[cfg(test)]` helper beside `params` / `with_params`, its 0.3
named. (8) From CO1.7 (…): `gn.rs`'s rank-3 and rank-4 half-residual tests through one generic
helper, and `trainer/tests/optimizers.rs`'s weight comparison through `assert_same_weights`
with a `tol` argument. *Done when:* the eight items; constraint 1 shown
(`tests/fno_bit_identity.rs`'s four dumps equal, `lbfgs_epoch` included). *Needs:* CO2.4; no
other `training/` task open beside it." Proposal: §2 (constraint 1), §4 (L-BFGS, D3, D4, D7,
D13). Review: `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O2-gate.md`
(git-ignored), blockers 1–3, §4, §6, §7.

## Scope change (the author, 2026-12-10, through the orchestrator)
Item (6)'s "`Literals::lbfgs` a named struct" moves to CO1.9: this task stays out of
`examples/train/`. Both roadmap lines are amended in this PR. Lanes running beside it: CO1.9
(`examples/train/common.rs`) and CM1.9b2 (`models/fno/`, `layers/`); this task touches neither.

## Item 2 against `main` (CM1.9b1, #277)
CM1.9b1 removed `run_loop_with`: on `main` `training_loop` → `run_loop` with
`StepSinks::{none, gn}`, a struct of two boxed sinks. What remains, done here: `StepSinks`
replaced by one sink over a row enum, `StepRow::{GaussNewton, Lbfgs}`; `run_loop` the one
loop; `training_loop` stays the public wrapper that drops the rows (the review's own sketch),
so its 20 callers keep their signature.

## Goal
The O2 gate review's structure fixes for the Gauss–Newton and L-BFGS arms, with every output
and the checkpoint bytes unchanged.

## Acceptance (roadmap *Done when*, verbatim)
"the eight items; constraint 1 shown (`tests/fno_bit_identity.rs`'s four dumps equal,
`lbfgs_epoch` included)." Item 6 without `Literals::lbfgs` (scope change above).

## Read first
- The review's blockers 1–3 and §4, §6, §7 (sketches of each move).
- `training/{trainer.rs,gn.rs,lbfgs.rs,step.rs,fixtures.rs}`, `trainer/tests/{mod,gauss_newton,lbfgs,optimizers}.rs`.
- `runs/{checkpoint.rs,gn_steps.rs,lbfgs_steps.rs,csv.rs,mod.rs}`.
- `optim/gauss_newton/{param_vec.rs,products.rs,step/tests.rs}`.

## Changes
1. **B1.** `training::trainer::SecondOrder { GaussNewton(GaussNewton), Lbfgs(LBFGS, LbfgsArm) }`,
   `TrainingComponents::second_order: Option<SecondOrder>` (in place of `gn`, `lbfgs`), built
   by one exhaustive match on `train_cfg.optimizer`. `runs::SecondOrderState {
   GaussNewton(GaussNewtonState), Lbfgs(OptimizerRecord) }`, `OperatorCheckpoint::second_order`
   and `CheckpointExtras::second_order` (owned; `LBFGS::into_bytes` is
   `to_record().into_bytes()`, so the bytes are the same). The tail keeps its positions
   (Gauss–Newton blob 0, L-BFGS blob 1, incremental blob 2). Resume: one match, one mismatch
   panic; `paired` retired if nothing else uses it. The epoch dispatch: one
   `match (second_order, peers)`, the `expect` and the `if let` gone. Callers of `ck.gn`
   outside `training/`: `tests/fno_bit_identity.rs`, `examples/profile/gn_profile.rs`.
2. **B2.** `StepRow<'a> { GaussNewton(&GnStepRecord), Lbfgs(&LbfgsStepRecord) }`; `run_loop`
   takes `on_step: &mut dyn FnMut(StepRow<'_>)`; `StepSinks` deleted; `RunDir::append_step`
   (in `runs/`, which owns the file names) writes either row; `train_components` passes one
   closure.
3. **B3.** `step::batch_metrics(model, batch, decoder) -> (l2_sum, mse)`, without autodiff, the
   same operations in the same order; both epochs call it.
4. **F2.** `runs::StepFilePasses` (was `GnPasses`) and `sum_passes` moved to `runs/csv.rs`;
   `StepFilePasses::with_metrics_forwards`, the rule (the optimiser's passes plus one metrics
   forward per step, `batch_metrics`) documented once for both epochs. `GnPasses` and
   `gn::training_passes` kept as alias and wrapper until CO1.9 switches
   `examples/train/common.rs` (Q1 (a)).
5. **F3.** `interrupt_at` takes the step sink; one driver for the straight, killed and resumed
   runs and the step-file comparison, used by both resume tests.
6. **F5.** `build_components` asserts D4 (an L-BFGS batch covers the training set) before the
   loaders, so before `train_components` writes `initial.json`; the docs of
   `train_components` and `training_loop` name both step files.
7. **2.1.** `#[cfg(test)] pub(crate) fn deterministic_weights(model, scale, phase, device)` in
   `optim/gauss_newton/param_vec.rs`, and `TINY_WEIGHT_SCALE = 0.3`; the step tests' and
   `products.rs`' weights through it; `fixtures::deterministic_weights` a one-line wrapper at
   phase 0.2, so `models/fno/tests/grid.rs` is untouched (Q2 (a)).
8. **F8.** `gn.rs`'s two half-residual tests through one generic helper; the AdamW test's weight
   loop through the comparison `assert_same_weights` uses, with its tolerance as an argument.

No public behaviour changes; no convention, dependency or `examples/train/` change.

## Tests that prove it
- Checkpoint bytes: a unit test in `runs/checkpoint.rs` fixing the layout: a Gauss–Newton
  checkpoint's tail is one blob, `GaussNewtonState::to_bytes`; an L-BFGS one is an empty blob
  then `LBFGS::into_bytes`'s bytes (the encoding `main` writes); with incremental, the three.
  The existing round-trip tests stay.
- Both resume tests (Gauss–Newton, hybrid, L-BFGS) pass, bit for bit on flex, through the
  shared driver; the mismatch panics name both sides (`resume_second_order_needs_one_kind`;
  one text changes: a run without second-order state resumed from an L-BFGS checkpoint
  said "the checkpoint has L-BFGS state the run does not", now "the run has no
  second-order state but its checkpoint has L-BFGS").
- `tests/fno_bit_identity.rs` (release): the dumps of `main` (`32cc477`, its own file) and of
  this branch (its file, `ck.second_order` in place of `ck.gn`) `cmp`-equal, every case
  (`gauss_newton_epoch`, `lbfgs_epoch`, `phase5_epoch`, `soap_epoch`, `neuralop_epoch`, the
  forwards).
- No assertion weakened; item 7's step tests keep their phases and scales; `products.rs`'
  weights move from f32 to f64-then-cast sines, so their last bits may change: its tests
  check identities to a tolerance, not values.

## Checks
`/verify` (fmt, clippy lib/examples/all targets, `datagen` all targets, `cargo test`,
`cargo test --features datagen`, `cargo doc`, the bit-identity comparison). Metal: no tensor
operation changes, so not run.

## VM runs
None.

## Constraints and risks
Constraint 1 of the optimisers objective (every output, Adam and Gauss–Newton included, bit
for bit): the epochs' operations and their order stay; the checkpoint bytes stay. Risk: the
checkpoint is a public format; old files must still decode (the layout test and the resume
tests). Lanes beside: CO1.9, CM1.9b2 (above).

## Pending runs
None.

## Open questions
None. Answered by the author 2026-12-10, through the orchestrator:
- Q1 (item 4): (a). `StepFilePasses` and `with_metrics_forwards` added; `runs::GnPasses` a
  type alias and `gn::training_passes` a one-line wrapper, each documented as retired by
  CO1.9; CO1.9's roadmap line gains "switch common.rs to the new names and delete the two
  old ones". No change in `examples/train/` (CO1.9 is splitting `common.rs`).
- Q2 (item 7): (a). `training::fixtures::deterministic_weights` a one-line wrapper over the one
  helper; `models/fno/tests/grid.rs` and the training callers untouched.
- Item 2's remainder as recorded above.
