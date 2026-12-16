# CM1.9b1 The trainer tidy

Started 2026-12-10 on `operators/cm1-9b1`. Roadmap: "CM1.9b1 The trainer tidy", the first
part of CM1.9b (split 2026-12-10, the author's answer Q1: b1–b4, b1 first). Proposal: §10;
§1.4, §2. Sources: the M1 gate's code-quality review
(`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M1-gate.md`, main checkout,
local), F2 and F10, and its "Answers on the carried items", M0's F10 and F3/F11.

## Goal

One forward-and-flatten for the Adam and Gauss–Newton paths, one loop entry, one generic
order, one place for the training config's rules, and the incremental schedules
checkpointed through serde, with every output unchanged.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the dumps (CM1.9a's included) equal `main`'s and the parity tests pass unedited":
  `tests/fno_bit_identity.rs`, every case, on the branch and on a `main` worktree,
  compared byte for byte by `/verify`; the parity binaries unchanged and passing.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- The review's F2, F10 and its "Answers on the carried items" (M0 F10, F3/F11).
- `training/step.rs` (`forward_loss`), `training/gn.rs` (`GridResidual::residual`),
  `training/trainer.rs` (`build_components`, `training_loop`, `run_loop`,
  `run_loop_with`, `train_components`), `training/data_parallel.rs` (`replicas`),
  `training/config.rs`, `training/incremental.rs` (`IncrementalState`, its codec),
  `runs/checkpoint.rs` (the tail).

## Changes

- **M0 F10.** `step::forward_flat(model, inputs, targets, decoder) -> (out, target)`: the
  forward, the cast to the targets' dtype, [`flatten_pair`] and the decode. `forward_loss`
  is `forward_flat` plus `LpLoss`; `GridResidual::residual` is `forward_flat` plus the
  weights, so the GN path gains the cast that CM1.7h added to one copy only (on f32 a
  cast to its own dtype; the dump shows it changes no bit). The test oracles
  (`step.rs` tests, `gn.rs` tests) stay independent.
- **M0 F3.** `run_loop` (a wrapper filling the L-BFGS sink) removed; `StepSinks::none()`
  and `StepSinks::gn(f)`; `run_loop_with` renamed `run_loop`, called by `training_loop`,
  `train_components` and `trainer/tests/gauss_newton.rs`.
- **M0 F11.** `train_epoch`, `train_epoch_with_loss`, `training_loop`, `train_components`,
  `train_epoch_gn`, `train_epoch_lbfgs`, `train_epoch_parallel` take `<M, R, RM1>` like
  `build_components` and `train`. No call site names their generics (the review counted;
  the compiler checks it).
- **F2, library side only** (the author's answer Q3: `examples/train/common.rs`'s asserts
  move to `validate` in CM1.9b4, after CO1.7). `TrainingConfig::validate(&self) ->
  Result<(), String>` with the config-only rules the library enforces today, moved with
  their messages: `adam_epochs` (needs Gauss–Newton, `0 < a < epochs`), incremental not
  with Gauss–Newton or L-BFGS, mixed precision not with Gauss–Newton or L-BFGS, the step
  schedule's `every_epochs ≥ 1`; and one new rule, a mixed-precision `loss_scale` positive
  and finite (the examples already require it, so no saved run breaks). Called first in
  `build_components`, which panics with the message. `TrainingConfig::one_device_only(&self)
  -> Option<&'static str>`: the six one-device asserts of `run_loop` and the one of
  `data_parallel::replicas` become one rule each, same messages. `replicas` now refuses all
  six options (it refused only incremental training), so those runs fail when the replicas
  are built rather than in the loop, with the same message; and an `IncrementalConfig` with
  neither schedule counts as incremental there (as `replicas` already did). The mixed-precision buffer
  probe stays in the loop (it needs the model). The decay and budget rules stay out
  (the author's answers Q5, Q6 below).
- **F10.** `IncrementalModes`, its criterion and `IncrementalResolution` derive serde
  (`burn::serde`, no new dependency); the gradient accumulator is written as its shape and
  the f32 bit patterns, so it round-trips exactly, NaN included. `IncrementalState::to_bytes`
  / `from_bytes` keep their signatures and write a private Burn `Config` of the two
  schedules as JSON, every float as its bit pattern (Burn's serde_json is built without
  `float_roundtrip`, which moves some f64s by an ulp: the plan review's finding 1); `SCIMLIN1`
  and the hand codec go (the author's answer Q4: no decoder
  for old incremental checkpoints; none of the Mac's 371 runs has an incremental config,
  and the VM's runs are not incremental). One `paired(run, saved, what)` for the three
  resume mismatch panics (Gauss–Newton, L-BFGS, incremental), reworded once for all three
  ("the run has L-BFGS state but its checkpoint has none", "the checkpoint has L-BFGS state
  the run does not"); no test or doc matched the old texts.
- **Roadmap.** CM1.9b split into CM1.9b1–b4 (the author's answers Q1–Q4, 2026-12-10).
- Conventions: none.

## Tests that prove it

- `fno_bit_identity`, every case, byte-identical to `main` (the GN epoch shows
  `forward_flat`'s cast; the Adam and `NeuralopAdamW` epochs the loop changes).
- The `#[should_panic]` tests of the moved rules, unedited: `components.rs`
  (`0 < adam_epochs < epochs`), `incremental.rs` (`not Gauss-Newton or L-BFGS`,
  `incremental training runs on one device`), `replicas.rs` (`the squared loss trains on
  one device`), `mixed_precision.rs` (`mixed precision trains on the plain optimiser path`).
- New: `config::tests::validate_*`: each rule's `Err`, and `Ok` for the default config and
  for each optimiser arm; `loss_scale` 0, negative and NaN rejected.
- `incremental::tests::state_bytes_round_trip` and `checkpoint::tests::incremental_state_round_trips`,
  unedited (the round trip, the decisions after it, broken bytes as errors); one new case:
  a NaN in the accumulator and a NaN previous loss survive the round trip
  (`state_bytes_keep_nans`), and f64s that serde_json's default parse moves by an ulp
  round-trip bit for bit (`state_bytes_keep_f64s_exact`, failing before the fix).
- `trainer/tests/incremental.rs` resume equals uninterrupted; `trainer/tests/resume.rs`;
  `trainer/tests/gauss_newton.rs`.

## Checks

`/verify` (fmt, clippy default / `--examples` / `--all-targets` / `datagen`, `cargo test`,
`cargo test --features datagen`, `cargo doc`, `fno_bit_identity` against `main`); `cargo
test --features metal` on `neural_operators::training` (the trainer runs on any backend).

## VM runs

None.

## Constraints and risks

- Constraint 1: the only arithmetic touched is the GN residual's added cast (f32 to f32);
  the dump decides it. Every other change moves code or messages.
- Old checkpoints: Adam, Gauss–Newton and L-BFGS tails unchanged; incremental tails from
  before this task no longer load (Q4, accepted).
- Saved `training_cfg.json` files: `validate` adds only the `loss_scale` rule, which no
  saved run violates.
- Scope: `examples/train/` untouched (CO1.7 holds it).

## Pending runs

None.

## Open questions

None. Answered 2026-12-10 by the author, as recommended:
- Q5: no `weight_decay` rejection in b1. `common.rs:237` writes `WEIGHT_DECAY` (default
  1e-4) into `TrainingConfig::weight_decay` for every arm, so every saved SOAP and
  `neuralop-adamw` run has 1e-4 there; in CM1.9b4 `common.rs` writes 0 there under SOAP
  and `NeuralopAdamW`, so new saved configs are honest and old runs still resume.
- Q6: the time budget's arm rule stays in `common.rs`, not in `validate`: the library
  supports a budget under Adam by design (`time_budget_s`'s doc; the trainer test
  `time_budget_stops_after_the_epoch_that_reaches_it`, unchanged).
