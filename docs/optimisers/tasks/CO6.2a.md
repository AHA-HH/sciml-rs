# CO6.2a Gauss–Newton across devices in the trainer

Started 2026-12-27 on `optimisers/co6-2a` (the author's go, 2026-12-27, relayed by the
coordinator; branched from `cf8a99f` beside CO6.5's PR #342, which keeps `step_sharded`'s
signature). Roadmap: "CO6.2a Gauss–Newton across devices in the trainer. `training/gn.rs`
runs CO6.1's step over Phase 9 T2's `Replica`s (`training/data_parallel.rs`; not `Peers`),
splitting each batch by `shard` and each shard into chunks, each device slicing its shard
from its own copy of the batch; plain Gauss–Newton leaves `TrainingConfig::one_device_only`,
the Hybrid arm (`adam_epochs`), L-BFGS and SOAP stay; the trainer's second-order branch takes
replicas for Gauss–Newton; the metrics forward and evaluation on the first device;
checkpoints from the first device as Phase 9 T2's; one `GridResidual` per device, its
decoder on that device (CO6.1's `step_sharded(model, problems, shards, devices)` takes a
problem per replica and forks the replicas itself). *Done when:* a test that the Hybrid arm
with replicas is still refused; a flex run with two replicas on one device, resumed, bit for
bit against the uninterrupted two-replica run; constraint 1 shown (the dumps). *Needs:*
CO6.1; no other open PR on `training/`." Proposal: §14.2 (items 1, 4, 6), §14.5; D16, D17.

## Goal
`TRAIN_DEVICES`' replicas (Phase 9 T2) train plain Gauss–Newton with CO6.1's sharded step.

## Acceptance (roadmap *Done when*, verbatim)
"A test that the Hybrid arm with replicas is still refused; a flex run with two replicas on
one device, resumed, bit for bit against the uninterrupted two-replica run; constraint 1
shown (the dumps)."

## Read first
`training/config.rs` (`one_device_only`), `training/trainer.rs` (`run_loop`'s second-order
branch, `Peers`), `training/gn.rs` (`train_epoch_gn`, `chunks`, `GridResidual`),
`training/data_parallel.rs` (`Replica`, `replicas`, `shard`), `optim/gauss_newton/step/
sharded.rs` (`step_sharded`).

## Changes
- `config.rs`: `one_device_only` drops plain Gauss–Newton; it names the Hybrid arm
  (`adam_epochs`: its Adam epochs across devices are out of scope, §14.6) and the
  output-space solve (`Solve::Dual`: `step_sharded` refuses it, CO6.5).
- `gn.rs`: `train_epoch_gn` takes the replicas beyond the first (`&[Replica]`: device and
  loader; the decoder moved to each device once per epoch). With none, it is
  unchanged. With some: each device draws the batch from its own loader (the same shuffle),
  takes its rows by `data_parallel::shard`, splits them into chunks of `chunk_size`, and
  `step_sharded` runs the step with one `GridResidual` per device (`with_samples(n)`, the
  batch's B). A batch with fewer samples than devices runs on the devices whose shard is not
  empty (`step_sharded` refuses an empty shard). The metrics forward stays on the first
  device, as today.
- `trainer.rs`: `run_loop` builds the Gauss–Newton peers in place of Adam's `Peers` when the
  run is Gauss–Newton, and passes them to `train_epoch_gn`; the `(Some(_), Some(_))`
  unreachable arm goes for Gauss–Newton. Checkpoints, evaluation and the observer are the
  first device's, unchanged. `step_sharded` needs `M: Sync`: `GridOperator` gains a `Sync`
  supertrait in `models/operator.rs` (every model already is; the one line outside
  `training/`). Bounding the trainer's functions instead would have reached the examples'
  generic runner (`examples/train/common/run.rs`), CO6.2b's area and open PR #329's.
- Public API: `train_epoch_gn` gains its peers argument (callers: the trainer and the tests).
  Conventions: none.

## Tests that prove it
- `hybrid_with_replicas_panics` (replaces `gauss_newton_with_replicas_panics`, whose subject,
  plain Gauss–Newton on replicas, is now allowed): the Hybrid arm with replicas panics with
  its reason. `dual_with_replicas_panics`: the output-space solve with replicas panics.
- `one_device_only_names_the_option`: its plain Gauss–Newton case becomes the Hybrid arm's
  and the dual solve's (the rule changed by the task).
- `resumed_gauss_newton_parallel_run_matches_uninterrupted_run`: Gauss–Newton on
  `tiny_dataset(7)`, full batch, two replicas on the one flex device, killed and resumed from
  its checkpoint, against the uninterrupted two-replica run: metrics, weights and
  `gn_steps.csv` (but its wall times) bit for bit.
- `gauss_newton_on_two_replicas_trains_as_one_device`: one epoch (one step) of the
  two-replica run against the one-device run from the same weights: the epoch's metrics and
  the weights within 1e-4 relative (one step, so no drift through chained steps; the shards'
  sums run in another order).
- Constraint 1: `tests/fno_bit_identity.rs` in release on this branch and on `main`, all
  dumps `cmp`-equal; the existing suite otherwise unedited.

## Checks
`/verify` (fmt, clippy lib/examples/all targets, `cargo test`, `cargo doc`), flex. `datagen`:
not needed. Metal: not run (CK1.5b trains on Metal; no new tensor operation). cuda: a
two-device step on the VM is CO6.2b's (the VM unreachable now).

## VM runs
None here (CO6.2b's cuda check).

## Constraints and risks
- Constraint 1: with no replicas `train_epoch_gn` and `run_loop` take today's path; the dumps
  show it.
- Merge: once CO6.5 (#342) merges, `origin/main` is merged into this branch before its PR
  is marked ready.

## Pending runs
None.

## Open questions
None.
