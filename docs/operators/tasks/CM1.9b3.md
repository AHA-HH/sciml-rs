# CM1.9b3 The M1 gate's Q1 options

Started 2026-12-10 on `operators/cm1-9b3`. Roadmap: "CM1.9b3 The M1 gate's Q1 options."
Proposal: §10; §1.4, §2. M1 gate report §2 (Q1) and §10 (sign-off of 2026-12-09); CM2.1b's
plan review, point 7. Runs beside CO1.8 (optimisers), which follows in `models/fno/` tests:
this task stays in `models/fno/{mod,config}.rs`, `layers/channel_mlp.rs`, the parity tests
and `tools/parity/`.

## Goal

Add 2.0.0's per-layer `output_shape` list and `channel_mlp_dropout` to the FNO, each against
a 2.0.0 fixture, and a second `TFNO` fixture with odd mode counts under `max_n_modes`.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "`forward`'s per-layer `output_shape` list and `channel_mlp_dropout`, each against a
  2.0.0 fixture (dropout: `p = 0` bit for bit, and a training step's mask statistics)."
- "a second `TFNO` fixture with odd mode counts under `max_n_modes` (`tfno2d`'s counts are
  even, so odd counts and `with_modes` are shown only by CM2.1a's layer fixtures). Python in
  `tools/parity/` only."
- CM1.9b, every part: the dumps equal `main`'s and the parity tests pass unedited, besides
  its own. Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- 2.0.0 `models/fno.py` `FNO.forward`: `None` → `[None] * n_layers`; a tuple → the last
  layer's; a list → one shape (or `None`) per layer, passed to `fno_blocks(x, i,
  output_shape=…)`. A `None` entry is the layer's own extents (its scaling, else its input's).
- 2.0.0 `layers/channel_mlp.py` `ChannelMLP`: `nn.Dropout(dropout)` per layer only when
  `dropout > 0`, applied after **every** layer, the last included (the docstring says "except
  the last"; the code does not). `FNOBlocks` passes `channel_mlp_dropout` to its per-layer
  channel MLPs only; the lifting and projection MLPs keep 0.
- burn-nn 0.23.0-pre.2 `modules/dropout.rs`: `Dropout::forward` is the identity unless the
  input is on an autodiff device and `prob > 0`; otherwise a Bernoulli(1 − p) mask, scaled by
  1 / (1 − p) (torch's convention). `Dropout` holds a `Param<Flag>`, so it is not stored as a
  field (it would add a record entry to every channel MLP); the MLP keeps `p` and builds the
  parameterless op per call.
- `tests/parity_common/fno.rs` (`Case`, `load`), `tests/parity_common/block_parts.rs` (`run`),
  `tools/parity/generate.py` (`FNOOutputShape`, `SWEEPS`), `generate_factorized.py` (`tfno2d`).

## Changes

1. `FNO::forward_with_layer_output_shapes(x, &[Option<&[usize]>])`: one entry per layer
   (panics otherwise), `None` the layer's own extents; the padding asserts of
   `forward_with_output_shape`, which becomes the list `[None, …, Some(shape)]`.
   `layers_to` takes the per-layer list (empty: none).
2. `ChannelMlpConfig::dropout` (`f64`, default 0, panics outside [0, 1) at `init`, Burn's
   check) and `ChannelMlp::forward` applying it after every layer as 2.0.0;
   `BlockMlpConfig::dropout: Option<f64>` (2.0.0's `channel_mlp_dropout`; `None` is 0, an
   `Option` so saved configs load), passed by `FNOConfig::init`.
3. Fixtures (`tools/parity/generate.py`, f32 only as the other sweeps):
   `fno2d_layer_shapes` (`forward(x, output_shape=[(16, 13), None, (20, 15)])`, three
   layers, input (2, 1, 12, 10)); `fno2d_dropout` (`channel_mlp_dropout=0.5`, eval);
   `channel_mlp_dropout1d` (`ChannelMLP(4, hidden=4, n_layers=1, dropout=0.5)` in train
   mode, a seeded step, input (2, 4, 512)). `generate_factorized.py`: `tfno2d_odd`
   (`TFNO(n_modes=(7, 9), max_n_modes=(9, 12), hidden 8, n_layers 2)`, f32 and f64, output
   and gradients).
4. `feature-matrix.md`: the `FNO` row's per-layer `output_shape` and `channel_mlp_dropout`.

Conventions: none.

## Tests that prove it

- `fno2d_layer_shapes_matches_2_0_0` (`tests/parity_fno.rs`): the list through
  `forward_with_layer_output_shapes`, D3 (f32 ≤ 1e-5).
- `fno2d_dropout_matches_2_0_0`: eval output within D3 (dropout off in evaluation).
- `channel_mlp_dropout1d_*` (`tests/parity_block_parts.rs`): against 2.0.0's train-mode
  output: (a) its nonzero entries are the crate's evaluation output × 1 / (1 − p) within D3
  (torch's scale); (b) the crate's train-mode output on the autodiff device has the same
  property, and its zero fraction is within 5σ of 2.0.0's (σ the binomial difference of two
  draws of N = 4,096 at p); (c) on the plain device the crate's output is the evaluation
  output, bit for bit.
- `p = 0` bit for bit: an FNO with `dropout: Some(0.0)` against one with `None`, the same
  weights, on the autodiff device: identical bytes (in `tests/parity_fno.rs` on the `fno2d`
  fixture, not in `models/fno/tests/`, where CO1.8 works); the MLP's in
  `layers/channel_mlp.rs`.
- Per-layer edge cases (unit, `tests/parity_fno.rs`): a list of the wrong length panics; a
  list of `None`s equals `forward` bit for bit; `[None, None, Some(s)]` equals
  `forward_with_output_shape(s)` bit for bit.
- `tfno2d_odd_{f32,f64}_matches_2_0_0` (`tests/parity_tfno*.rs`): output and every
  gradient within D3.
- `fno_bit_identity` (release) against `origin/main`'s dumps: identical.

## Checks

`/verify` (fmt, clippy lib/examples/all-targets/datagen, `cargo test`, `cargo test
--features datagen`, `cargo doc`, `fno_bit_identity`); `uv run python generate.py --check`
and `generate_factorized.py --check`. Metal: not needed unless a tensor op on the default path
changes (none does).

## VM runs

None.

## Constraints and risks

- Constraint 1: the default paths keep their computation (`dropout` 0 returns the input
  before any op; the shape list built from the tuple is the old branch). Shown by
  `fno_bit_identity` and the unedited parity tests.
- The odd `max_n_modes` on the centred axis (9) rests on CM1.2's zero row; if the fixture
  shows a mismatch, that is a finding for the author, not a test to weaken.

## Pending runs

None.

## Open questions

None yet.
