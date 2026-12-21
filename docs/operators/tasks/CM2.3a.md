# CM2.3a The two convolutions (CM2.3 LocalNO, split)

Started 2026-12-18 on `operators/cm2-3a`. Roadmap: "CM2.3 LocalNO. Differential and DISCO
convolutions, `local_no_block`. *Needs:* M1. At main (CM2.0a) `norm_groups` and
`enforce_hermitian_symmetry` are new." Proposal: §10; §1.4, §2; §3 (the layer and model table).
The author's go, 2026-12-18.

## Goal

Main's `LocalNO` (`a6648ee`): the finite-difference convolution, the equidistant DISCO
convolution, the LocalNO block and the model, each within D3 of main.

## Acceptance (roadmap *Done when* and the proposal's matching text)

The roadmap gives no *Done when*; proposed, by CM2.2's pattern:
- CM2.3a: `FiniteDifferenceConvolution` in 1D, 2D and 3D (each padding mode, grouped and mixed)
  and `EquidistantDiscreteContinuousConv2d` (isotropic and anisotropic kernels, odd and even
  radial counts, groups, a stride) within D3 of main in f32 and f64.
- CM2.3b: main's `LocalNO` in 2D (DISCO and differential layers, a layer of each off, a group norm,
  a channel MLP, a factorised weight) and in 1D and 3D (differential layers only) within D3 in f32,
  and the gradients of one; the feature-matrix rows set; FNO outputs unchanged bit for bit.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Size and split (question 1)

About 2,000 lines over three new modules (two layers, one model) plus fixtures: over the rule.
Proposed split:
- **CM2.3a The two convolutions.** `layers/differential_conv.rs` (`FiniteDiffConv`) and
  `layers/disco.rs` (`EquidistantDiscoConv2d`, the piecewise-linear basis and its normalisation on
  the host). New code only. *Needs:* M1.
- **CM2.3b The LocalNO.** `models/local_no/` (config, block forward, model), and the one hook in
  `models/fno/block.rs` (question 2). *Needs:* CM2.3a.
- **CM2.3c The LocalNO in the stack** (kind `"localno"`, `train_poisson`, `predict_poisson`), as
  CM2.2d for the UNO: a roadmap line, not taken now.

## Read first

- Main (`a6648ee`): `layers/differential_conv.py`, `layers/discrete_continuous_convolution.py`
  (the base, `_precompute_convolution_filter_matrix`, `_normalize_convolution_filter_matrix`,
  `EquidistantDiscreteContinuousConv2d`), `layers/local_no_block.py`, `models/local_no.py`;
  torch_harmonics 0.7.4 `filter_basis.py` (`PiecewiseLinearFilterBasis`).
- Here: `models/fno/{block,config}.rs` (CM2.2b), `layers/skip.rs` (`conv_same`, `at_rank`),
  `layers/{channel_mlp,norm,embedding,resample}.rs`, `tools/parity/{generate,fixtures}.py`,
  `tests/parity_fno_blocks.rs`.

## Changes

CM2.3a:
- `layers/differential_conv.rs`: `FiniteDiffConvConfig` (main's defaults) and `FiniteDiffConv<R>`
  (weight `[out, in/groups, k, …, k]`, no bias), `forward(x, grid_width)` = `(conv(x, w) − conv(x, Σw)) / h`, 1D–3D, torch's `"same"`
  with `PadMode` periodic (by slicing), replicate (`Edge`), reflect, zeros; `groups`.
- `layers/disco.rs`: `EquidistantDiscoConv2dConfig` and `EquidistantDiscoConv2d` (weight
  `[out, in/groups, kernel_size]`, bias `[out]`), the local filter `[kernel_size, psi_w, psi_h]`
  precomputed on the host in the layer's precision, torch's arithmetic operation by operation (in
  f32 as main's default dtype; at main's default cutoff the support's edge lies on grid points and
  f32 rounding decides the values), and kept as a non-parameter; forward = `conv2d(q · x, einsum(ψ, W))` with main's stride and zero padding.
  Only the piecewise-linear basis (question 5).
- `layers/pointwise.rs`: the rank-dispatched convolution `conv_nd` (padding pairs, groups) and
  torch's `Conv` initialisation `torch_conv_weight`, moved from `layers/skip.rs` (its `conv_same`
  now one call; the same Burn call and options, so the local skip is unchanged bit for bit) and
  shared with the differential layer (code-quality review F1, F3).
- Fixtures: `tools/parity/generate_local_no.py` (or entries in `generate.py`), `.npz` + sidecar
  per case, f32 and f64; tests `tests/parity_local_conv{,_f64}.rs`.

CM2.3b:
- `models/local_no/`: `LocalNOConfig` (flat, main's names and defaults; derives the `FNOConfig`
  its shared parts are built from), `LocalNO<R>` (lifting, the layers' parts in flat lists,
  projection), `Operator` and `GridOperator` impls.
- `models/fno/block.rs`: `BlockRef` gains an optional local term (question 2); the FNO and
  `FNOBlock` pass `None`.

Public API: new types only. Conventions: none.

## Main's quirks, kept or not (question 4)

1. The differential layer's grid width is `default_in_shape[0] / x.shape[-1]` (first default
   extent over the input's last): kept, documented.
2. The DISCO weight has `(k0 − 1)·k1 + 1` kernel slots, the basis fills `(k0 / 2)·k1 + k0 % 2`:
   kept (the parameter shapes are main's; the extra slots meet zero filter rows).
3. The DISCO forward always pads with zeros; `periodic` only sets an unused padding mode: kept.
4. Pre-activation with a differential layer raises in main (`self.default_grid_res` is never
   set): question 4.
5. `local_no_block_precision` is stored and never used by main: not implemented.

## Tests that prove it

- Each fixture case against main within D3 (f32 1e-5; f64 1e-12, the convolutions have no FFT so
  the f64 tests run). The DISCO filter: main builds it in f32 (the crate too, on an f32 device);
  the f64 fixture's filter is rebuilt by the generator in f64, and a fixture key holds the filter
  itself, checked separately.
- `FiniteDiffConv` against a closed form: a linear field's derivative along each axis (exact up to
  rounding away from the boundary).
- CM2.3b: the model fixtures; the gradients of one (input and every parameter) within D3; FNO bit
  identity by `fno_bit_identity` against `main`.

## Checks

`/verify`: fmt, clippy (lib, examples, all targets, datagen), `cargo doc`, `cargo test`, `cargo
test --features datagen`, `generate.py --check` and the new generator's `--check`; `--features
metal` on the new parity tests (backend-sensitive: convolutions and FFTs). Build with
`CARGO_TARGET_DIR=/Users/aneeshussain/Code/sciml-rs-target-shared CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: CM2.3a moves `conv_same`'s Burn call (the local skip's path) into `conv_nd`
  unchanged; the skip's parity tests and `fno_bit_identity` against `main` cover it. CM2.3b adds a
  `None` branch to `BlockRef`.
- Lane CM2.2c works in `models/uno/` and the matrix: conflicts only in docs.

## Pending runs

None.

## Open questions

Answered 2026-12-18 (the author): "(a) for all five", as recommended. 1: the split CM2.3a–c, CM2.3c
a roadmap line only. 2: `BlockRef` gains an optional local term (CM2.3b, from `origin/main` after
CM2.2c merges). 3: `LocalNO<R>` of its own with a flat `LocalNOConfig`. 4: pre-activation with a
differential layer rejected with a panic, documented as a known difference. 5: only the equidistant
2D DISCO convolution with the piecewise-linear basis; the rest a follow-up line.

The questions as asked:

1. The split into CM2.3a–c above. (a) as proposed, CM2.3c a roadmap line only; (b) no CM2.3c;
   (c) a and b in one PR.
2. The LocalNO block's forward: (a) `BlockRef` gains an optional local term (the differential and
   DISCO outputs of the stabilised input, resampled, added after the convolution and before the
   first norm; in a pre-activation block added to the skip), the FNO and `FNOBlock` passing `None`,
   so one block forward for three models; (b) a forward of its own in `models/local_no/`, reusing
   the layers but repeating the block's ~80 lines.
3. The model: (a) `LocalNO<R>` of its own in `models/local_no/`, a flat `LocalNOConfig` with main's
   names and defaults (GELU, ratios 2, no channel MLP, linear skip) deriving an `FNOConfig` for the
   shared parts, as the UNO (CM2.2 question 3); (b) the FNO gains optional local parts (changes
   the FNO's `Module` and its records).
4. Pre-activation with a differential layer, which fails in main: (a) rejected with a panic, as
   main cannot run it (pre-activation without differential layers is supported and fixtured);
   (b) implemented with the post-activation grid width, tested without a fixture.
5. DISCO scope: (a) the equidistant 2D convolution with the piecewise-linear basis, what LocalNO
   uses; the unstructured `DiscreteContinuousConv2d`, the two transposes and the Morlet and
   Zernike bases stay missing in the matrix, a follow-up line; (b) all of them in CM2.3a.
