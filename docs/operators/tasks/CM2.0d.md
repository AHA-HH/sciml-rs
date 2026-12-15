# CM2.0d The FNO block options of main

Started 2026-12-15 on `operators/cm2-0d`. Roadmap: "CM2.0d The FNO block options of main."
Proposal: §10; §1.4, §2. Spec: `CM2.0a.md` (the `layers/fno_block.py` and `models/fno.py`
tables). Runs beside CM2.0c (the spectral layer) and CM2.0e (GaLore): this task stays in
`layers/{skip,norm}.rs`, `models/fno/`, the FNO parity tests, `tools/parity/generate.py` and
its README, and leaves the spectral layer's FFT path and `fixtures.FROZEN` alone.

## Goal

Add main's `conv_bias_kernel` and `norm_groups` to `FNOConfig`, `None` being today's model.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "`conv_bias_kernel` (with the linear skip, a bias-free `"same"` convolution of kernel k,
  1D–3D; an even kernel's extra cell on the high side, as torch) and `norm_groups` (group norm
  with G groups), on `FNOConfig`, `None` today's."
- "each within D3 of main in f32 (an even and an odd kernel, 1D and 3D; G > 1); FNO outputs
  unchanged bit for bit."

## Read first

- main (`a6648ee`) `layers/fno_block.py`: `_make_conv_bias` (k < 1 a `ValueError`; k = 1
  `skip_connection("linear")`; above 3D `NotImplementedError`; else
  `nn.Conv{D}d(k, padding="same", bias=False)`), a `ValueError` for k ≠ 1 with any other
  `fno_skip`, `None` included; `nn.GroupNorm(num_groups=norm_groups, …)`, `norm_groups` ignored
  with another norm. The channel MLP's skip takes no kernel.
- burn-nn 0.23.0-pre.2: `Conv1d` and `Conv2d` pad `Same` as torch (`total / 2` cells before, the
  rest after), but `Conv3d` rejects `Same` with an even kernel (`conv/checks.rs`, Burn #2676;
  found by the k = 2 fixture), so the skip calls the functions, which take asymmetric padding; `Conv{1,2,3}dConfig`'s default initialiser is torch's default
  (U(±1/√fan_in)); `GroupNormConfig` panics unless the groups divide the channels.
- `models/fno/config.rs`, `layers/skip.rs`, `layers/norm.rs`, `tests/parity_common/{fno,fno_map}.rs`.

## Changes

1. `layers/skip.rs`: a variant `Skip::Local`, its weight one rank-`R` parameter, and
   `Skip::local(in, out, kernel, device)`, which panics on kernel 0 and above 3D; the forward by
   Burn's `conv1d`, `conv2d`, `conv3d` functions (one variant, not one per rank: the code-quality
   review's F1, before a checkpoint path holds the name). `SkipKind` unchanged (saved configs; the channel MLP's skip has no kernel).
2. `FNOConfig::conv_bias_kernel: Option<usize>`: `None` and `Some(1)` the pointwise skip;
   k > 1 `Skip::local`; `init` panics on 0, and on k > 1 without `fno_skip: Some(Linear)`
   (as main; `fno_skip: None`, the crate's own biased convolution, included).
3. `NormKind::init_grouped`, and `FNOConfig::norm_groups: Option<usize>`: `None` one group; `init` panics when it is set
   without `NormKind::Group` (main ignores it; the crate's rule for `rank`). `NormKind::Group`
   stays a unit variant, so saved configs load.
4. `with_neuralop_defaults` and `with_tfno_defaults` unchanged: both options are off in main's
   defaults.
5. `tools/parity/generate.py`: six f32 fixtures at main. `README.md`, `feature-matrix.md`, root
   `CLAUDE.md`'s Layout.

Conventions: none.

## Tests that prove it

- `tests/parity_fno.rs`, the whole `FNO` within D3 (f32 ≤ 1e-5) of main:
  `fno1d_conv_bias_k3`, `fno1d_conv_bias_k4`, `fno2d_conv_bias_k4`, `fno3d_conv_bias_k2`,
  `fno3d_conv_bias_k3`, `fno2d_norm_groups` (group norm, 3 groups of 2 channels).
- Control: `fno2d_norm_groups` with the groups left off breaks D3.
- `layers/skip.rs`: an even kernel's closed form (k = 2, unit weights: y_n = x_n + x_{n+1}, the
  extra zero on the high side); its gradients in weight and input in closed form, 1D to 3D;
  the initial draw's bound; panics above 3D.
- `models/fno/tests/blocks.rs`: `Some(1)` builds the pointwise skip; the rejected combinations
  panic. `models/fno/tests/config.rs`: an old `model_cfg.json` loads both as `None`.
- Constraint 1: `fno_bit_identity` (release) against `origin/main`'s dumps; every existing
  parity test unedited.

## Checks

`/verify` (fmt, clippy lib/examples/all-targets/datagen, `cargo test`, `cargo test --features
datagen`, `cargo doc`, `fno_bit_identity`); `--features metal`: `parity_fno`, the `fno` and
`layers` lib tests, `gpu_parity` (convolutions are new to the FNO there); `uv run python
generate.py --check`. `CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: with both options `None` the same modules are built in the same order (the RNG
  stream unchanged) and the same operations run.
- Convolutions larger than 1×1 are new to the FNO: their fixtures run on Metal too.

## Pending runs

None.

## Open questions

None.
