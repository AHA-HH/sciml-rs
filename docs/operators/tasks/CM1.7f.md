# CM1.7f Incremental training

Started 2026-12-04 on `operators/cm1-7f`. Roadmap: "**CM1.7f Incremental training.** CM1.7c's
schedules in `training_loop`: a `TrainingConfig` option (`None` today's training), the mode
schedule after each epoch on an FNO, the resolution schedule on each training batch, both
schedules' state in checkpoints and `--resume`, and the option in the training examples.
*Done when:* an incremental run trains, its modes and resolutions per epoch those of
CM1.7c's schedules on the run's losses and weights, a resumed run continues them; default
training unchanged bit for bit. *Needs:* CM1.7c. 2.0.0's schedules only (the author,
2026-12-03, CM1.7c question 1)". Proposal: §10 (CM1.7); §3, §1.4, §2.

## Goal
`TrainingConfig::incremental` runs 2.0.0's `IncrementalFNOTrainer` mode schedule and
`IncrementalDataProcessor` resolution schedule inside `training_loop`, checkpointed and
resumable, selectable from the four training examples.

## Acceptance
The roadmap's *Done when*, as above. Concretely:
1. An incremental run trains (tiny dataset, both criteria, with the resolution schedule).
2. Its layer-0 modes after each epoch are those of an `IncrementalModes` driven by hand on
   the run's own per-epoch training losses (loss gap) and layer-0 weights (gradient
   criterion); its training batches are those of `IncrementalResolution` on each epoch.
3. A run checkpointed mid-schedule (inside a gradient round) and resumed equals the
   uninterrupted run bit for bit on flex (metrics and weights).
4. Default training unchanged: the existing trainer and checkpoint tests unedited, and
   `tests/fno_bit_identity.rs`'s dumps `cmp` equal to `main`'s (95cb6cb).

## What 2.0.0 does (read from its source, 2026-12-04)
`IncrementalFNOTrainer.train_one_epoch`: sets `data_processor.epoch = epoch`, runs the base
epoch, then `incremental_update(avg_loss)`; the base `train` evaluates after it, so the
evaluation sees the new modes. `avg_loss` is the summed training loss over the epoch
divided by the sample count: the per-sample mean of the relative L² by default, our
`EpochMeans::train_l2`. `IncrementalDataProcessor.preprocess` subsamples only when
`self.training` (training batches; evaluation at full resolution).

## Read first
`training/incremental.rs` (CM1.7c), `training/trainer.rs` (`build_components`,
`run_loop_with`, `train_epoch_with_loss`), `training/config.rs`, `runs/checkpoint.rs`,
`utils/bytes.rs` (`LeReader`), `data/transforms/normalizers.rs` (`FlatDecoder`),
`examples/train/common.rs` and the four training examples, `tests/fno_bit_identity.rs`.

## Changes
- `training/config.rs`: `TrainingConfig::incremental: Option<IncrementalConfig>` (`None`, and
  every saved config before it, is today's training). `IncrementalConfig { modes:
  Option<IncrementalModesConfig>, resolution: Option<IncrementalResolutionConfig> }`;
  `IncrementalModesConfig { algorithm, n_modes, max_n_modes }` (2.0.0's arguments;
  `schedule()` builds the `IncrementalModes`); `IncrementalResolutionConfig {
  subsampling_rates, epoch_gap }` (default 10, 2.0.0's). The resolution schedule
  subsamples every spatial axis (2.0.0's default `dataset_indices`), its
  `dataset_resolution` the training data's first spatial extent.
- `training/incremental.rs`: `IncrementalAlgorithm` derives `Config`; `IncrementalState`
  (both schedules, either optional) with `to_bytes` / `from_bytes` (`LeReader`), the
  gradient criterion's accumulator included, and its lifecycle (`start`, `resume`,
  `begin_epoch`, `prepare`, `end_epoch`; code-quality review F1); `kept_points(spatial, rate)`, the flat indices
  `regularize` keeps, for the decoder.
- `training/trainer.rs`:
  - `TrainingComponents::incremental: IncrementalState`, built by `build_components`
    from the config and the training data's shape, before training: it panics for a mode
    schedule on a model whose hook is `None`, the gradient criterion on a separable layer 0,
    and with Gauss–Newton or L-BFGS (2.0.0's trainer has them on the plain optimiser path);
    `data_parallel::replicas` panics for any replica (one device), and the loop checks it
    again before epoch 0.
  - `run_loop_with`: after a resume, the checkpoint's schedules replace the built ones;
    before the first epoch layer 0 takes the schedule's modes (they are not in the weights);
    each epoch steps the resolution schedule, trains with it, then steps the mode schedule
    on `train_l2` and layer 0's weights, then evaluates, observes and checkpoints.
  - `train_epoch_with_loss`: each training batch through `regularize` when the rate is
    above 1, the decoder's points subsampled to match (once per epoch).
  - The FNO is reached from the generic loop through two provided methods on `Operator`
    (question 1, the orchestrator's choice 2026-12-04).
- `models/operator.rs`: `Operator::try_with_layer_modes(self, layer, modes) -> Option<Self>`
  and `Operator::layer_spectral_weights(&self, layer) -> Option<Vec<ArrayD<f32>>>` (plain
  data, `None` by default; the FNO's are `with_layer_modes` and layer 0's corners, `None`
  for a separable layer). `models/` imports nothing from `training/`.
- `training/incremental.rs` also: `IncrementalModes::update_host` (the update on those host
  arrays; `update` converts tensors and calls it), and `IncrementalModes::step` on any
  `Operator` in place of `step_fno` (review F5); `reads_weights` (private), so the loop copies
  the weight to the host only for the gradient criterion, once per epoch.
- `runs/checkpoint.rs` (and `RunDir::save_checkpoint*`): a sixth blob, the incremental
  state, after a (possibly empty) Gauss–Newton blob and a (possibly empty) L-BFGS blob.
  Checkpoints without it are written and read as today, so every existing file decodes
  unchanged. `OperatorCheckpoint::incremental: Option<IncrementalState>`.
  After the code-quality review (F3, F4): one tail rule (`CheckpointExtras { gn, lbfgs,
  incremental }`, trailing absent sections dropped, an earlier absent one written empty)
  and one `RunDir::save_checkpoint_with` in place of `save_checkpoint_gn` and
  `save_checkpoint_lbfgs`; the same bytes for every existing layout.
- `data/transforms/normalizers.rs`: `FlatDecoder::select_points(points)`, the decoder on a
  subset of its points (question 2).
- `examples/train/common.rs`: `incremental(train_cfg, model_cfg)` reads `INCREMENTAL`
  (`loss-gap` or `grad`, 2.0.0's defaults), `INCREMENTAL_N_MODES`, `INCREMENTAL_MAX_N_MODES`
  (2.0.0's counts, every axis), `INCREMENTAL_RATES` (e.g. `4,2,1`), `INCREMENTAL_EPOCH_GAP`,
  sets the config and the FNO's modes and `max_modes` from the schedule;
  `incremental_tag` (`_incr`) for the run name. Called by `train_burgers`, `train_darcy`,
  `train_poisson`, `train_poisson3d`.
- `CLAUDE.md` layout lines; the module docs of `incremental.rs` ("the trainer does not call
  them yet").
- Conventions: none.

## Tests that prove it
In `training/trainer/tests.rs` unless noted, on flex:
- `incremental_modes_follow_the_schedule` (loss gap and gradient, 2D tiny FNO, `max_iter`
  2): layer 0's modes after each epoch (checked by forward equality with
  `with_layer_modes(0, expected)`, layers 1.. unchanged) equal a hand-driven
  `IncrementalModes` on the run's `train_l2` and the observed model's layer-0 weights.
- `incremental_resolution_is_training_on_subsampled_data`: a run at a constant rate 2 equals,
  bit for bit (metrics and weights), a plain run on the data subsampled by hand with the
  normaliser's points subsampled; rates `[2, 1]` with gap 1: epoch 0 as the subsampled run's,
  epoch 1 not.
- `incremental_run_resumes_bit_for_bit`: both schedules, gradient criterion with a resume
  inside a round, checkpoints every 2 of 5 epochs; resumed = uninterrupted.
- Panics: a mode schedule on the test-only `Pointwise` operator (the hooks' `None`
  defaults); incremental with Gauss–Newton; with replicas.
- `models/operator.rs`: the hooks are `None` on `Pointwise`; on the FNO they equal
  `with_layer_modes` and the corners, `None` for a separable layer.
- `config.rs`: an old config loads with `incremental` `None`; the option round-trips.
- `runs/checkpoint.rs`: the incremental state round-trips, alone and after an L-BFGS or a
  Gauss–Newton blob; existing decode tests unedited.
- `incremental.rs`: `IncrementalState` bytes round-trip (accumulator included);
  `kept_points` against `regularize` on a tensor of indices.
- Constraint 1: the existing tests unedited; `fno_bit_identity` dumps against `main`.

## Checks
`/verify` (fmt, clippy default/`--examples`/`--all-targets`, `cargo test`, `cargo doc`, the
bit-identity dumps on a `main` worktree and the branch). Every cargo command with
`CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7f`.

## VM runs
None (Mac only, per the orchestrator).

## Constraints and risks
Constraint 1: the default path (`incremental` `None`) takes no new branch in the batch loop
but a `None` check; checkpoint bytes of every existing run kind unchanged. Five modules
(`training/`, `runs/`, `models/operator.rs`, `data/transforms`, the examples), about 1,150
changed lines with tests: the roadmap scoped this task after CM1.7c's split, and the
`models/` and `data/` changes are two provided methods and one method. No dependency
changes, no Python.

## Pending runs
None.

## Open questions
1. How the generic loop reaches the FNO. Proposed: an `Any` downcast. The orchestrator's
   answer (2026-12-04, relayed to the author): provided methods on `Operator` taking and
   giving plain data, `None` by default, validated before training. Adopted.
2. Our target normaliser is pointwise (2.0.0's per channel), so the decoder is subsampled
   with the batch: `FlatDecoder::select_points` in `data/transforms`, outside `training/`.
3. Incremental training is limited to the plain optimiser path (Adam, AdamW, SOAP, 2.0.0's
   AdamW) on one device, as 2.0.0's trainer; Gauss–Newton, L-BFGS and data-parallel panic.
4. The loss-gap criterion reads `train_l2` (the unsquared relative L² per sample, summed in
   f32), 2.0.0's `avg_loss` under the default loss; under `TrainLoss::SquaredRelL2` 2.0.0
   would read the squared one. Kept as `train_l2`.

## Review rounds
- Plan review: PASS on 1d2f94b (advisories: the progress entry's review line, filled; a
  Gauss–Newton plus incremental checkpoint not tested, impossible in the trainer;
  `update`'s host copy for the loss gap, fixed).
- Code quality round 1: BLOCKED (B1 `runs/mod.rs` over 1,000 lines, B2 incremental logic
  inlined in the trainer). Fixed with F1 (the lifecycle on `IncrementalState`), F2 (the
  epoch takes a batch transform and the epoch's decoder), F3–F4 (the checkpoint tail),
  F5 (`IncrementalModes::step`), F7 (the maximum modes checked at start), F9, F12 (the
  trainer's incremental tests in `trainer/tests/incremental.rs`; `incremental.rs`'s in
  `incremental/tests.rs`). Kept: F6 (the replica check in `replicas`, before training, as
  the orchestrator asked), F8 (the hooks' `Option`), F10, F11 (a `LeWriter`).
- Code quality round 2: APPROVE with findings. N1 (the start-time checks untested) and N2
  (a state not built by `start` would broadcast a one-point decoder; now an assert) fixed;
  N3 (the tensor `update`, used by the tests and the parity fixture, keeps its own
  host conversion) left. F6 accepted with a note: no other one-device mode is checked in
  `replicas`.
