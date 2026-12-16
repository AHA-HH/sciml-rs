# CM2.2b One block for both models

Started 2026-12-16 on `operators/cm2-2b`. Roadmap: "CM2.2b One block for both models", the second
part of CM2.2 (UNO). Proposal: §10; §1.4, §2, §6.4.

Signed off 2026-12-16 (the author), from `CM2.2a.md`'s questions: question 1, the split into
CM2.2a–e; question 2 (a), one block forward on a borrowed view of a block's parts, the FNO's
parameter paths unchanged; question 7 (a), `iterative_resample` and `resample` on some axes only
recorded as not planned.

## Goal

The FNO's block forward and the builders of its parts, usable by a model whose blocks change the
width and the resolution.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "a block with different widths in and out, at a changed resolution, within D3 of main's
  `FNOBlocks`; the FNO's parameter paths and outputs unchanged (bit for bit)."
- "a caller of the convolution's builder runs `validate` first".
- Proposal §1.4, constraint 1.

## Read first

- `models/fno/mod.rs` (`post_block` to `norm`), `models/fno/config.rs` (`init`).
- main (`a6648ee`) `layers/fno_block.py`, and `models/uno.py`'s use of it: one `FNOBlocks` of
  `n_layers=1` per layer, so no activation closes a block, and `output_shape` on the last.

## Changes

- `models/fno/block.rs`, new:
  - `BlockRef<'a, R>` (crate-private): one block's parts, borrowed, and its forward onto given
    extents, post- or pre-activation: the code of `FNO`'s `post_block`, `pre_block` and their
    helpers, moved.
  - `FNOBlock<R>` (public): one block that owns its parts, main's `FNOBlocks(n_layers=1)`;
    `forward_to(x, out)` through `BlockRef`.
- `models/fno/mod.rs`: `FNO::block(idx)` builds the `BlockRef` of a layer from the FNO's flat
  lists, which stay as they are.
- `models/fno/config.rs`: one private builder per part, each taking the widths; `init` calls them
  in today's order; `FNOConfig::init_block(in, out, device)` runs `validate`, then
  the same builders.
- A pre-activation block's first norm is built on the input width, since it runs on the input.
  Main builds it on the output width: there a group or batch norm fails when the widths differ, and
  only the instance norm, which has no width, runs (probed at `a6648ee`).
- `tools/parity/generate.py`: three f32 fixtures; README, feature matrix, CLAUDE.md's Layout.
- `layers/skip.rs`: the doc of `Skip::Linear`, which can now hold a bias.

Conventions: none.

## Tests that prove it

- `tests/parity_fno_blocks.rs`, main's `FNOBlocks` with its centred convolution, different widths
  and a scaled resolution, within D3 in f32:
  - `fno_block_widths_post1d`: 3 → 5 channels, 20 → 30 points, main's default block (the
    MLP skip linear, as soft gating keeps the width).
  - `fno_block_widths_pre2d`: 3 → 6, (12, 10) → (6, 15), pre-activation, instance norm.
  - `fno_block_widths_group3d`: 4 → 6, (6, 7, 6) → (12, 7, 9), group norm of 3 groups, a Tucker
    weight.
- `models/fno/tests/blocks.rs`: the crate's own block (no option set) with different widths is its
  convolution plus its biased pointwise skip, resampled; a separable block with different widths
  panics, and so does an AdaIN one (`forward_to` takes no embedding); a pre-activation block's first
  norm has the input's width; `init_block` runs `validate`.
- Constraint 1: `fno_bit_identity` (release) against `main` at 3e4d50c; every existing test
  unedited, the checkpoint tests among them for the parameter paths.

## Checks

`/verify`: fmt, Clippy (lib, `--examples`, `--all-targets`, `datagen`), `cargo test`, `cargo test
--features datagen`, `cargo doc --no-deps`, `fno_bit_identity`, `generate.py --check`; with
`--features metal`: `parity_fno_blocks`, `parity_fno`, the `fno` lib tests, `gpu_parity`.
`CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: the same operations in the same order, the modules built in the same order. Both
  fix a seeded model: the spectral weights are drawn in `init`, and Burn draws the other parameters
  at their first use, in the forward.
- Main's Hermitian default differs from the crate's inverse where a resized layer's kept modes fill
  the last axis (CM2.0c). These fixtures stay clear of it, at main's default.

## Pending runs

None.

## Open questions

None.
