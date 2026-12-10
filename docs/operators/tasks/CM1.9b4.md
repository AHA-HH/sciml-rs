# CM1.9b4 One Poisson stage config

Started 2026-12-10 on `operators/cm1-9b4`. Roadmap: "CM1.9b4 One Poisson stage config", the
last part of CM1.9b (split 2026-12-10). Proposal: §10; §1.4, §2. Sources: the M1 gate's
code-quality review (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M1-gate.md`,
main checkout, local), F2 and F3; CM1.9b1's review
(`thermo-nuclear-review-2026-12-10-operators-cm1-9b1.md`), F1 and F5.

## Goal

One Poisson stage config for the three examples that build one, the examples' training
config checked by the library's rules, the unused weight decay written 0 under SOAP and
`NeuralopAdamW`, and the trainer's components carrying the config they were built from.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- CM1.9b: "the dumps (CM1.9a's included) equal `main`'s and the parity tests pass unedited,
  besides its own": `tests/fno_bit_identity.rs` on the branch and on `main`, compared byte
  for byte; the parity binaries unedited and passing.
- The line's items: `PoissonConfig::for_stage` called by `poisson_parity`, `train_poisson`
  and `train_poisson3d`; `common::training_config` calling `TrainingConfig::validate` in
  place of its own asserts; `TrainingConfig::weight_decay` 0 under SOAP and
  `NeuralopAdamW` (Q5); `TrainingComponents` carrying its config, `training_loop` without
  `train_cfg`, the config checked once.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- `data/loaders/poisson/mod.rs` (`PoissonConfig`, `DatasetSource`, `SidecarRecord`).
- `examples/poisson_parity.rs` (`baseline_config`), `examples/train/poisson.rs` and
  `poisson3d.rs` (`new_run`), `examples/train/common.rs` (`training_config`,
  `mixed_precision`, `incremental`).
- `training/trainer.rs` (`TrainingComponents`, `build_components`, `training_loop`,
  `run_loop`, `train`, `train_components`), `training/config.rs` (`validate`).

## Changes

- **F3.** `PoissonConfig::for_stage(base, s, file, train, test)`, `file(split)` each
  split's `.npz` name and `train`, `test` the sidecars: n and K from the sidecars (which must agree), d =
  `TRANSFER_DEGREE`, each split's commit its sidecar's. The three hand copies call it;
  `train_poisson` adds its subset after. Pure (no IO): the examples read the sidecars, as
  they need them for the subset's count and the costs.
- **F2, examples side.** `TrainingConfig::validate` (a panic with its message) replaces
  the assert it duplicates (`LOSS_SCALE` positive and finite). It runs once, in
  `common::create_run`, on the final config before the run directory exists (the
  code-quality review's F2: `burgers` and `navier_stokes` set the loss and `incremental`
  adds its schedule after `training_config`; incremental with Gauss–Newton or L-BFGS was
  caught only in `build_components`, after the directory existed). The example-only rules
  stay in `training_config` (AdamW's multiple of 5, the time budget's arm (Q6), the hybrid
  batch size, `LOSS_SCALE` needing `MIXED_PRECISION=1`, the variables' ranges).
- **Q5.** Under SOAP and `NeuralopAdamW` `training_config` writes 0 to
  `TrainingConfig::weight_decay` (the decay is the optimiser config's), from its one arm
  match; no library rejection, so old runs resume.
- **F1, F5.** `TrainingComponents` gains a private `cfg: TrainingConfig`, set by
  `build_components` after `validate`. `training_loop`, `run_loop` and `train_components`
  drop `train_cfg` and read `components.cfg`; the loop's second `validate` goes. Its
  one-device check stays, now against `components.cfg` (the code-quality review's F1,
  blocker: `replicas` is a public field, so replicas made under another config would
  otherwise train silently on the wrong path).
- Conventions: none.

## Tests that prove it

- `for_stage`: a unit test in `data/loaders/poisson` against the fixture sidecar
  (`SIDECAR_FIXTURE`): n, K, d, s, files and commits; a `#[should_panic]` for sidecars of
  two sets.
- The examples' configs: `poisson_parity export` writes the same bytes before and after
  (datasets linked from the main checkout); `train_poisson` / `train_poisson3d`'s
  `data_cfg.json` the same as `main`'s for the same arguments (a one-epoch run each, or
  the config compared before training; Mac, Flex).
- `training_config`: the examples are not unit-tested; the change is checked by running
  `train_poisson` with `OPTIMIZER=soap` / `neuralop-adamw` and reading `train_cfg.json`
  (weight_decay 0), and `LOSS_SCALE=-1 MIXED_PRECISION=1` panicking with `validate`'s
  message.
- F1: every trainer test with its call site edited only; the `#[should_panic]` tests of
  the one-device rules (`replicas.rs`) and `mixed_precision_rejects_gauss_newton` unedited
  but for the call (they already panicked before the loop).
- `fno_bit_identity` byte-identical to `main` (`/verify`).

## Checks

`/verify` (fmt, clippy default/`--examples`/`--all-targets`/`datagen`, `cargo test`,
`--features datagen`, `cargo doc`, the bit-identity dumps); the example runs above.

## VM runs

None.

## Constraints and risks

Constraint 1: no arithmetic changes; the dumps show it. New runs' `train_cfg.json` under
SOAP and `NeuralopAdamW` record weight_decay 0 (it was the unused `WEIGHT_DECAY`); old runs
are read as saved. The trainer's public signatures change (`training_loop`,
`train_components`); every caller is in this crate. Stays out of `models/fno/` and
`layers/` (CM1.9b2).

## Pending runs

None.

## Open questions

None.
