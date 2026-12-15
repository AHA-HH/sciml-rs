# CO1.10 The Gauss–Newton literals

Started 2026-12-14 on `optimisers/co1-10`. Roadmap: "CO1.10 The Gauss–Newton literals. From
CO1.9's code-quality review F2 (CO1.7's F4): `Literals::hybrid_adam_epochs` inside the
Gauss–Newton literals. *Done when:* that; constraint 1 shown as CO1.9 did. *Needs:* CO1.9.
*Machines:* the Mac." Proposal: §2 (constraint 1).

## Goal
A hybrid run's Adam epochs live in `GnLiterals`, so an example cannot name them without
Gauss–Newton's literals.

## Acceptance (roadmap *Done when*, verbatim)
"`Literals::hybrid_adam_epochs` inside the Gauss–Newton literals; constraint 1 shown as
CO1.9 did."

## Read first
`examples/train/common/config.rs` (`GnLiterals`, `Literals`, `Arm::allowed`,
`training_config`); the five examples' `Literals` (`burgers`, `darcy`, `navier_stokes`,
`poisson`, `poisson3d`); `docs/optimisers/tasks/CO1.9.md` (its constraint 1 method).

## Changes
- `GnLiterals::hybrid_adam_epochs: Option<usize>` (`None`: the example takes no `hybrid`);
  `Literals::hybrid_adam_epochs` deleted. `Arm::Hybrid` allowed when the Gauss–Newton
  literals carry it; `training_config` reads it from them.
- The examples: the field moves into their `GnLiterals` (`poisson`: `Some(HYBRID_ADAM_EPOCHS)`;
  `burgers`, `darcy`, `navier_stokes`: `None`); `poisson3d` (`gn: None`) loses the line.
- No `src/` change. Conventions: none.

## Tests that prove it
Examples carry no tests. Constraint 1 as CO1.9: against `origin/main` (`2358909`) in a
second worktree, debug builds, `datasets/` linked, the run scripts' variables cleared
(`train_vars.sh`): every example and every `OPTIMIZER` it takes (and unset), the three
configs byte for byte and the run name equal but for the stamp (each run stopped once its
configs are written); `OPTIMIZER=hybrid` refused identically by the four examples without
it; `hybrid` with `EPOCHS` set refused identically. No short training run or resume: the
lifecycle (`run.rs`) and `src/` are untouched, and the configs fix the training.
`fno_bit_identity`: not run (no `src/` or `tests/` change; examples are not linked into it).

Done 2026-12-14: 49 cells against `2358909` (21 with the three configs byte for byte and run
names equal, 28 refusals equal), every example × every `OPTIMIZER` (unset, the seven arms,
`bogus`), hybrid with `EPOCHS=3` or `GN_BATCH_SIZE=7`, `OPTIMIZER=gauss-newton
GN_PRECONDITIONER=none GN_CG_MAX_ITERS=9 GN_WEIGHT_DECAY=0`, Burgers `RECIPE=petscml
OPTIMIZER=gauss-newton`.

## Checks
`/verify` (fmt, clippy lib/examples/all targets/`datagen`, `cargo test`, `cargo doc`).
Metal: not backend-sensitive.

## VM runs
None.

## Constraints and risks
Constraint 1: configs, names and refusals unchanged. Examples only; no file shared with
the other lanes' tasks.

## Pending runs
None.

## Open questions
None.
