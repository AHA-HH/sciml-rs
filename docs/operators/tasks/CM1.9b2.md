# CM1.9b2 The FNO's config and activation

Started 2026-12-10 on `operators/cm1-9b2`. Roadmap: "CM1.9b2 The FNO's config and
activation." Proposal: §10; §1.4, §2. Runs beside CM1.9b4 (`data/loaders/poisson`,
`examples/train/`, `training/`): this task stays in `models/fno/`, `layers/` and their tests.

## Goal

Split `models/fno/mod.rs` into its config and its model, give the FNO and `ChannelMlp` one
activation type in `layers/`, and close CM1.9d's three follow-ups.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- CM1.9b, every part: "the dumps (CM1.9a's included) equal `main`'s and the parity tests
  pass unedited, besides its own."
- (F12) `FNOConfig` into `models/fno/config.rs`; (F13) one activation type for the FNO and
  `ChannelMlp`, moved to `layers/`.
- CM1.9d's follow-ups: `precision_spectrum_is_normalised_on_large_grids`'s failure cause
  found, as CM1.9d did (before any threshold change); a `wave_input` helper beside
  `random_input`; the `device.seed` calls whose tests do not depend on the draw removed or
  noted.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- M1 gate review (local) F12, F13; `models/fno/mod.rs`; `layers/channel_mlp.rs`.
- burn-nn 0.23.0-pre.2 `activation/{gelu,tanh,relu}.rs`: each `forward` is
  `burn::tensor::activation::{gelu, tanh, relu}`, the functions `Activation::apply` calls,
  so the swap is the same computation.
- `runs/model.rs`, `runs/checkpoint.rs`: weights and checkpoints are Burnpack, keyed by
  tensor path; Burn's parameterless `Activation` has no tensor, so no saved file changes.

## Root cause of the flake (measured 2026-12-10, Flex, M2 Pro, release)

The test seeds nothing: weights (`SpectralInit::Normal`) and input (`N(1, 0.5)`) are fresh
draws from Flex's process-wide RNG in every run. Over 200 honoured seeds (serial, one
`device.seed(s)` each), the larger of the half and mixed errors: median ~8e-4, then
1.30e-3 (8th worst), 1.56e-3, 1.68e-3, and **2.45e-3 at seed 13**, over the 2e-3 bound: 1 in
200. The absolute f16 error is ~9e-4 in every draw; `rel_max_error` divides by the f32
output's peak, and the worst draws are those with a small peak (0.26–0.36 against a median
~0.6). So it is a genuine draw in the bound's tail (cause 3 of CM1.9d's list), not order;
a seed would not fix it either (the RNG is shared). Fix as CM1.9c/d: fixed weights
(`deterministic_weights`, 0.3) and a fixed mean-1 input `1 + 0.5 sin(1.3 i + 0.5)` (still
overflowing f16 without the ÷N: each channel sums to ~65536 > 65504); the 2e-3 bound
unchanged.

## Changes

- `models/fno/config.rs` (new, pure move): `BlockMlpConfig`, `FNOConfig`,
  `PositionalEmbedding`, `impl FNOConfig` (`with_neuralop_defaults`, `with_tfno_defaults`,
  `init`) and `coord_channels`; `mod.rs` re-exports them, so every path
  (`models::fno::FNOConfig`, …) is unchanged and no caller outside is edited.
- `layers/activation.rs` (new): `Activation`, moved unchanged from `fno/mod.rs`;
  `models::fno::Activation` stays as a re-export (examples and parity tests unedited).
- `layers/channel_mlp.rs`: `ChannelMlpConfig::activation: Activation` (default `Gelu`), the
  model's field `#[module(skip)]`, `forward` through `Activation::apply`. Public API change:
  the config takes the crate's `Activation` in place of Burn's `ActivationConfig`; its one
  caller outside `layers/` and `models/fno/` is `tests/parity_common/block_parts.rs`
  (`ActivationConfig::Tanh` → `Activation::Tanh`, a call site, no assertion).
- Tests: `wave_input` in `models/fno/tests/mod.rs`, used by `grid.rs`'s
  `check_grid_controls`; `device.seed` removed from `grid.rs` `check_batch_rows_identical`
  and `reference.rs` (`check_forward`, `gradients_match_reference`): their assertions hold
  for any draw (two identical rows bit for bit; the forward against its reference at 1e-5),
  and under parallel tests the seed fixed nothing; `spectral_convolution/tests.rs` the
  flake fix above.
- `CLAUDE.md` Layout: the two new files.

No convention changes.

## Tests that prove it

- `fno_bit_identity` against `origin/main` (the eight dumps, CM1.9a's included): identical.
- `parity_block_parts*` (`ChannelMlp` vs 2.0.0, Tanh and default GELU), `parity_fno*`,
  `channel_mlp` unit tests (`two_layers_by_hand` with ReLU).
- The flake: 50 consecutive runs of the lib test binary under parallel load, the test's
  printed errors identical in each.

## Checks

`/verify` (fmt, clippy ×4 with datagen's, `cargo test`, `cargo test --features datagen`,
`cargo doc`, `fno_bit_identity` against `origin/main`); `--features metal` clippy and the
fno/layers lib tests (the change touches the activation path).

## VM runs

None.

## Constraints and risks

Constraint 1: the move is textual and the activation is the same function, so outputs are
bit for bit; the dumps show it. Saved `model_cfg.json`s: `FNOConfig`'s JSON is unchanged
(`ChannelMlpConfig` is not saved: `BlockMlpConfig` is). CM1.9b4 runs beside: no file in
common.

## Pending runs

None.

## Open questions

None.
