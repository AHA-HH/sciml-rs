# CM1.9a The bit-identity guard for M1's FNO

Started 2026-12-09 on `operators/cm1-9a`. Roadmap: CM1.9a (added by the M1 gate, #248,
the author's answer to its Q4 of 2026-12-09). Proposal: §1.4 and §2 (constraint 1).
Source: the M1 gate report `docs/operators/gates/M1.md`, Section 4's F1 and Q4.

*Needs:* M1 (its gate, #248). Before CM2.1b (#249, paused), which changes `SpectralConv` and
`FNOConfig`: the author's order of 2026-12-09.

## Goal
`tests/fno_bit_identity.rs` dumps the FNO that M1 built, so that from M2 on a change to any
of M1's options' bits fails constraint 1's check, not only parity's 1e-5.

## Acceptance (the gate's F1 and Q4)
Dump cases for the `with_neuralop_defaults` FNO and a sweep config in
`tests/fno_bit_identity.rs`; small and test-only. The new dumps equal `main`'s (the file run
on a `main` worktree, `cmp`).

## Read first
- `tests/fno_bit_identity.rs` (CM0.3; `one_epoch`, `dump`), the M1 gate's F1.
- `tests/parity_fno.rs`'s sweep (which options M1 added and how they combine).

## Changes
Test only, `tests/fno_bit_identity.rs`, three cases beside the four:
- `neuralop_forward`: `with_neuralop_defaults` at modes 12, width 32, 2 layers on
  `[4, 64, 64, 1]` (GELU, the channel MLP, the linear skip, the lifting and projection
  ratios, the grid, the conv bias, `SpectralInit::NeuralopAuto`).
- `sweep_forward`: four forwards over 2.0.0's defaults: 1D (`FNO<3>`) with group norm,
  pre-activation, the soft-gating FNO skip, a linear channel-MLP skip of expansion 1, no
  lifting MLP, no grid, SiLU, the tanh stabiliser and domain padding; 2D separable under
  `max_modes` with instance norm and `BlockPrecision::Half`; 2D with the identity FNO skip,
  per-layer `resolution_scaling_factor` and `BlockPrecision::Mixed`; 3D (`FNO<5>`).
- `neuralop_epoch`: one epoch of the `neuralop_forward` model through `one_epoch` (train,
  save, reload, checkpoint, predict) with `NeuralopAdamW` (decay 1e-4) at Phase 5's batch,
  cosine and seed, 30 samples at s = 32: M1's gradients through the preset's blocks.

Not dumped: AdaIN and batch norm (both need state beyond a config: an embedding, running
statistics), incremental training and the trainer's mixed precision (training features,
not FNO options; parity covers them).

## Tests that prove it
The file itself: every case runs and is deterministic within the process. The `main`
side: the same file on a detached `main` worktree (separate target dir), its seven dumps
`cmp`-equal to the branch's.

## Checks
`cargo fmt -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (the
binary builds; its test is `#[ignore]`d), and the release bit-identity run on both sides.

## VM runs
None.

## Constraints and risks
Test only: no output can change. The file uses only names on `main`, so `/verify` keeps
running it on a `main` worktree. The release run takes 28 s alone, 122 s beside another build (was about 25 s).

## Results (2026-12-09, Flex on the M2 Pro)
`cargo test --release --test fno_bit_identity -- --ignored`: 1 passed (27.9 s). Dumps:
`neuralop_forward` 64 kB, `sweep_forward` 7.2 kB (1,808 values: 80 + 384 + 576 + 768),
`neuralop_epoch` 14.3 MB. On `main` (`daae7e2`, detached worktree,
`~/sciml-rs-target/cm2-1-main`) the same file: all seven dumps `cmp`-equal.

## Reviews
Code quality: APPROVE with findings, A−. Fixed: 1 (`fixed_forward` through `forward_bytes`),
2 (the module doc: names already on `main`), 3 (the stale debug timing dropped), 4 (the
sweep's options as one comment per config, not a list repeated in prose). Left: 5, the
`/verify` skill's description of the guard (a later docs change).

## Pending runs
None.

## Open questions
None.
