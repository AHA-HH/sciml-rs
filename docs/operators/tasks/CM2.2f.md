# CM2.2f A 2D resize with a GPU backward for the UNO's skips

Started 2026-12-18 on `operators/cm2-2f`. Roadmap: "CM2.2f A 2D resize with a GPU backward for
the UNO's skips". Proposal: §10; §1.4, §2, §6.4. Answer (b) to `tasks/CM2.2c.md`'s question 1,
the author 2026-12-18.

## Goal

A 2D UNO that changes the resolution trains on every backend: its resizes go through a 2D
resample that is two matrix products, while the FNO keeps Burn's bicubic resize and its bits.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the UNO's 2D fixtures within D3 of main with the new resize, the gradients of one on Flex and
  Metal; FNO outputs unchanged bit for bit."
- Proposal §1.4, constraint 1.

## Read first

- `layers/resample.rs`; `models/fno/block.rs` (`BlockRef`, `FNOBlock`); `models/uno/mod.rs`.
- torch `aten/src/ATen/native/UpSample.h` (`area_pixel_compute_scale`, `cubic_convolution1/2`,
  `get_cubic_upsample_coefficients`, clamped access); main's `layers/resample.py`.
- Burn 0.23.0-pre.2's bicubic `interpolate` (Flex) and `cubek-interpolate` 0.4.0-pre.2 (no
  bicubic backward).

## Changes

- `layers/resample.rs`: `resample_separable`, the same contract as `resample`; in 2D
  `x ↦ A_h · x · A_wᵀ`, each `A` the `[out, s]` matrix of torch's bicubic weights
  (`align_corners=True`, `a = −0.75`, out-of-range taps added to the clamped edge), built on the
  host in f64 and cast to `x`'s float type; in 1D and 3D it is `resample` (linear and Fourier
  already have a GPU backward). `x` itself when the extents do not change, as `resample`.
- `models/uno/mod.rs`: the horizontal skips' resize by `resample_separable`.
- `models/fno/block.rs`: `BlockRef` takes the skips' resize as a field (question 1, (a)):
  `resample` from the FNO's layers (`models/fno/mod.rs`), `resample_separable` from
  `FNOBlock::forward_to`.
- `tests/parity_uno.rs`: `uno2d_tucker`'s gradient test no longer ignored on GPU features.
- Docs: `resample`'s and `FNOBlock`'s rustdoc name the two paths; CLAUDE.md Layout; feature
  matrix's UNO row (GPU training); roadmap, progress.

Conventions: none.

## Differences from main

- 2D: torch interpolates each output point as a sum of 16 taps; here two products, so the
  rounding differs (within D3). The FNO and `FNOBlock`/UNO thus use two resize paths that agree
  to rounding: a recorded known difference.
- A 2D `FNO` that changes the resolution still trains on Flex only (recorded limit, CM2.2c).

## Tests that prove it

- `layers/resample.rs` unit tests: `resample_separable` against Burn's bicubic `resample` (Flex,
  the trusted path) within 1e-6 on random 2D inputs, up- and down-sampling, an extent of 1 in and
  out, and a factor that makes the cubic taps fall outside the grid (edge clamping); each row of
  `A` sums to 1; in 1D and 3D it equals `resample` bit for bit.
- `tests/parity_uno.rs`: every UNO fixture within D3 (1e-5), unchanged; `uno2d_tucker`'s output
  and gradients on Flex and Metal.
- `tests/parity_fno_blocks.rs`: the `fno_block_widths_*` fixtures within D3.
- Constraint 1: `fno_bit_identity` (release) on `main` and on this branch, each with its own
  `CARGO_TARGET_DIR`, the dumps checked to land in their own checkout and compared.

## Checks

`/verify`: fmt, Clippy (lib, `--examples`, `--all-targets`), `cargo test`, `cargo doc --no-deps`,
`fno_bit_identity`; with `--features metal`: `parity_uno`, `parity_fno_blocks`, the `resample`,
`fno` and `uno` lib tests. No `datagen` (not touched). `CARGO_BUILD_JOBS=4`,
`CARGO_TARGET_DIR=~/Code/sciml-rs-target/cm2-2f`.

## VM runs

None (CM2.2e is the VM benchmark).

## Constraints and risks

- Constraint 1: the FNO's layers keep `resample` (Burn's bicubic); nothing on the FNO's path
  changes. `fno_bit_identity`'s `sweep_forward` holds 2D scaled FNOs and checks it.
- Cost: the matrices are `out × s` dense; at the UNO's sizes (≤ a few hundred points per axis)
  the products are cheaper than the spectral convolution. Built per call on the host; cached only
  if CM2.2e shows it matters.
- CM2.3's shared-code step may move code near `block.rs`: merge `origin/main` when it lands.

## Pending runs

None.

## Open questions

Answered by the author 2026-12-18:

1. **How the blocks' skips get the new resize: (a).** `BlockRef` takes the resize as a field;
   the FNO's layers pass `resample` (bits unchanged, shown by `fno_bit_identity` with a target
   directory per side); `FNOBlock::forward_to` always passes `resample_separable`, so its 2D
   resized outputs move by rounding (within D3 on the `fno_block_widths_*` fixtures), a
   deliberate change, the author's, 2026-12-18. The question as asked: `FNOBlock` (the UNO's block) and the FNO's
   layers run one forward, `BlockRef::forward`, which resizes the FNO skip and the channel
   MLP's skip.
   - (a), recommended: `BlockRef` takes the resize as a field. The FNO's layers pass
     `resample` (bits unchanged); `FNOBlock::forward_to` always passes `resample_separable`.
     `FNOBlock`'s 2D output moves by rounding (the `fno_block_widths_*` fixtures stay within D3;
     the unit test `the_original_block_with_different_widths_is_conv_plus_skip` takes its expected
     skip from `resample_separable`).
   - (b): `FNOBlock` stores the choice (`#[module(skip)]`), Burn's bicubic by default, and the
     UNO's config sets the matrix one. `FNOBlock`'s own bits stay; one more option to carry.
   - (c): `FNOBlock::forward_to` takes the resize as an argument from its caller.
