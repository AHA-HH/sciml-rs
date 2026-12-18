# CM2.2c The `UNO` model

Started 2026-12-16 on `operators/cm2-2c`. Roadmap: "CM2.2c The `UNO` model", the third part of
CM2.2 (UNO). Proposal: §10; §1.4, §2, §6.4.

Signed off 2026-12-16 (the author), from `CM2.2a.md`'s questions: question 3 (a), a flat
`UNOConfig` with the FNO's field names, each layer deriving a one-layer `FNOConfig`; question 6
(a), a linear channel-MLP skip by default, the difference documented.

## Goal

Main's `UNO` in 1D, 2D and 3D, built of `FNOBlock`s.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "`models/uno/`: the config, the horizontal skips, the domain padding cropped by the end-to-end
  scaling. *Done when:* 1D, 2D and 3D fixtures at main within D3 in f32, with a custom skip map,
  domain padding, a group norm and a factorised weight among them, and the gradients of one; its
  feature-matrix row set."
- Proposal §1.4, constraint 1.

## Read first

- main (`a6648ee`) `models/uno.py`, `layers/padding.py`, `layers/resample.py`.
- `models/fno/{mod,config,block}.rs`, `layers/{channel_mlp,resample,skip}.rs`.

## Changes

- `models/uno/config.rs`: `UNOConfig`, flat. The number of layers is the length of its per-layer
  lists. Main's defaults except as listed under "Differences". `init::<R>` checks the UNO's own
  rules, then builds each layer with `FNOConfig::init_block`, which runs `FNOConfig::validate`.
- `models/uno/mod.rs`: `UNO<R>`, channels-last in and out as the `FNO`: coordinates, lifting
  `ChannelMlp`, domain padding, the blocks with the horizontal skips, the crop, projection
  `ChannelMlp`.
- `models/fno/mod.rs`: the coordinate channels' `match` as a function both models call
  (`append_coordinates`); `layers/resample.rs`: `scaled`, Python's `round(n · r)`, and
  `scaled_extents`, each extent scaled, both written out in the FNO before. The same operations in
  the same order.
- `tools/parity/{generate,generate_factorized}.py`: the UNO's fixtures; README, feature matrix,
  CLAUDE.md's Layout.

Not here: the `Operator` implementation, with its registry kind, is CM2.2d's.

Conventions: none. §2's grid is the UNO's default too.

## Differences from main

- The channel MLP's skip defaults to linear (question 6).
- `positional_embedding` absent is CONVENTIONS §2's grid, as in `FNOConfig`; main's default, `j / s`
  on `[0, 1)`, is `GridNd(GridEmbeddingNd::unit(D))`, which the fixtures use.
- A horizontal skip from a layer that is not an earlier one is rejected by `init`; main builds it
  and fails at its forward. A disabled horizontal skip with a source is rejected too; main fails
  in its constructor there.
- AdaIN is rejected: main's `UNO` builds it and gives it no embedding (CM2.2b).
- A pre-activation block's first norm has its input's width (CM2.2b).
- Main's Hermitian default on a resized layer whose kept modes fill the output's last axis (CM2.0c).
- `integral_operator`, `operator_block`, `fixed_rank_modes`, `implementation` and
  `decomposition_kwargs` have no counterpart, as in the `FNO`.

## Tests that prove it

`tests/parity_uno.rs`, against main, f32, within D3 (1e-5):
- `uno1d`: four layers, the default skips, lifting and projection 256 wide.
- `uno2d_skips`: five layers, a custom skip map with one source used twice, group norm of 2
  groups, domain padding, factors that differ by axis.
- `uno2d_pre`: pre-activation, instance norm, soft-gating horizontal skips, tanh.
- `uno3d`: three layers, group norm, domain padding, no grid, the skip resized by Fourier.
- `uno2d_tucker`: Tucker weights, the default skips; the output and every parameter's gradient.

No layer's kept modes fill its output's last axis. `models/uno/tests.rs`: the default skips, the
rejected configs, the default grid, a config's JSON round trip, another resolution.

Constraint 1: `fno_bit_identity` (release) against `main`; every existing test's assertions unedited.

## Checks

`/verify`: fmt, Clippy (lib, `--examples`, `--all-targets`, `datagen`), `cargo test`, `cargo test
--features datagen`, `cargo doc --no-deps`, `fno_bit_identity`, both generators' `--check`; with
`--features metal`: `parity_uno`, `parity_fno`, `parity_fno_blocks`, the `fno` and `uno` lib tests,
`gpu_parity`. `CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: the FNO's forward calls three extracted functions; nothing else of it changes.
- D8: at most 10,000 real parameters per fixture, so narrow lifting and projection but in `uno1d`.

## Finding: no 2D resample backward on the GPU

Burn's GPU backends (cubecl: Metal, cuda, wgpu) have no backward for bicubic interpolation
(`cubek-interpolate` 0.4.0-pre.2: nearest and bilinear only). A 2D UNO's horizontal skip and a
resized layer's skips pass through it, so a 2D UNO with scaled layers trains on Flex only; so does
a 2D `FNO` whose layers change the resolution, by `resolution_scaling_factor` (since CM1.5b)
or an output shape (`forward_with_output_shape`, `forward_with_layer_output_shapes`). The forward runs on every backend.
`uno2d_tucker`'s gradient test is ignored under a GPU feature. CM2.2e trains a 2D UNO on the
A100, so it needs a 2D resample with a GPU backward first: CM2.2f, for the UNO's skips (question 1).

## Pending runs

None.

## Open questions

Answered by the author 2026-12-18:

1. **A 2D resample that trains on the GPU, before CM2.2e: (b).** A new task, CM2.2f: a separable
   interpolation-matrix resize, which every backend differentiates, for the UNO's horizontal skips
   only; the FNO keeps Burn's bicubic resize and its exact bits, so constraint 1 stays whole with no
   waiver. Not (a): `tests/fno_bit_identity.rs`'s `sweep_forward` dump does hold 2D FNOs that change
   the resolution (the "scaled" config, 1.5 × 1.5 then 1.0 × 0.5, the one-layer 2 × 1 with domain
   padding, and `forward_to_bytes` to 20 × 18), so (a) would change it; this question's earlier text
   said otherwise and was wrong. The two resize paths become a known difference with CM2.2f; a 2D
   `FNO` whose layers change the resolution trains on Flex only, a recorded limit. CM2.2e needs
   CM2.2f.
2. **CM2.3's first step: (a), yes.** The domain padding's pad and crop shared in `layers/`, and the
   coordinate channels and the layout permutes moved out of `models/fno/`, FNO outputs unchanged bit
   for bit, before CM2.3b; the CM2.3 lane takes it.
