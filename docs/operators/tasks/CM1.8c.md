# CM1.8c 2.0.0's spectral initialisation

Started 2026-12-03 on `operators/cm1-8c`. Roadmap: CM1.8c (under CM1.8). Proposal: §10
(CM1.8); §1.4 and §2 (constraint 1); §5 (training parity). The author's option (B) for CM1.8
arm B, 2026-12-03.

## Goal
The crate's arm B (`FNO_PRESET=neuralop`) starts from 2.0.0's initial distributions, so that
training parity compares the libraries and not their initialisers.

## Acceptance (roadmap *Done when*, verbatim)
The variant's moments match 2.0.0's (a statistical test, as the existing `SpectralInit`
tests), the preset sets it, any other parameter whose initial distribution differs from
2.0.0's under the preset is listed (and matched, or recorded in the plan), and the FNO's
dumps equal `main`'s.

## 2.0.0's initialisation under its `FNO` defaults (from its source)

Read from `neuraloperator` 2.0.0 as installed (`uv` cache, `neuraloperator-2.0.0.dist-info`;
`tensorly_torch` 0.5.0) and checked by running it in `tools/parity`'s environment.

| Parameter | 2.0.0 | The crate under the preset | |
|---|---|---|---|
| Spectral weight | `SpectralConv`, `init_std="auto"` = √(2/(I+O)); `factorization=None` becomes `"Dense"`, a `tltorch` `DenseTensor`, whose `normal_` is torch's complex `normal_`: each part N(0, std²/2) = N(0, 1/(I+O)). Measured: (8, 8) gives part variances 0.0635, 0.0634 against 1/16 = 0.0625 | `SpectralInit::LiUniform`, U(0, 1/(I·O)) | **differs: this task** (`SpectralInit::NeuralopAuto`) |
| Spectral bias | `init_std · randn(O, 1, …)`: N(0, 2/(I+O)) | `conv_bias`: `Initializer::Normal` with std √(2/(2W)) (CM1.5a) | matches |
| Lifting (`ChannelMLP`, two `Conv1d` of kernel 1) | torch's default: weight and bias U(±1/√fan_in) | `fc0`, `lifting_out`: Burn's `Linear`, `KaimingUniform` gain 1/√3: weight and bias U(±1/√d_input) | matches |
| Projection (`ChannelMLP`, two `Conv1d`) | as the lifting | `fc1`, `fc2`: Burn's `Linear` | matches |
| FNO skip `"linear"` (`Flattened1dConv`, `Conv1d`, `bias=False`) | U(±1/√W) | `SkipKind::Linear`: Burn's `Conv1d`, `bias(false)`, fan_in W | matches |
| Channel MLP (two `Conv1d`) | weight and bias U(±1/√fan_in) | `ChannelMlpConfig`: Burn's `Conv1d`, bias fan_in the same | matches |
| Channel-MLP skip `"soft-gating"` (`SoftGating`, `bias=False`) | ones | `SkipKind::SoftGating`: ones | matches |
| Grid embedding | no parameters | no parameters | – |
| Norm | `None` by default | `None` | – |

So the spectral weight is the only parameter whose distribution differs; this task covers it.
Same distributions, not the same draws: each library draws from its own RNG (the CM1.8 plan,
"Initialisation"). The weight layouts differ (2.0.0 centred, `(I, O, m₀, m₁//2 + 1)`; the crate
corners, CONVENTIONS §5), which does not matter for i.i.d. entries.

## Read first
`src/neural_operators/layers/spectral_convolution/mod.rs` (`SpectralInit`),
`tests/spectral_init.rs`, `FNOConfig::with_neuralop_defaults`, `tests/parity_fno.rs`
(`neuralop_preset_is_the_helpers_defaults`).

## Changes
- `SpectralInit::NeuralopAuto`: each part N(0, 1/(I+O)) (`Distribution::Normal`, std
  √(1/(I+O))); separable layers as `I = O = channels`, as 2.0.0 computes `init_std` from
  `in_channels` and `out_channels`.
- `FNOConfig::with_neuralop_defaults` adds `.with_spectral_init(Some(SpectralInit::NeuralopAuto))`;
  its doc lists it. The default (`None`, Li's) is unchanged.
- No convention changes; no dependency changes; nothing in `training/`.

## Tests that prove it
- `tests/spectral_init.rs`: `NeuralopAuto` joins `ALL_INITS` (mean, variance within 6
  standard errors, both parts, the three `(I, O)` pairs, including the asymmetric ones, which
  tell 1/(I+O) from 1/(I·O) and from 2/(I+O)), the Gaussian-shape check, and independence of
  parts and corners. Expected values written from 2.0.0's formula, not the code.
- `tests/parity_fno.rs::neuralop_preset_is_the_helpers_defaults`: the preset now includes the
  initialisation.
- The preset setting `NeuralopAuto` is shown by `neuralop_preset_is_the_helpers_defaults`
  (above); `models/fno/tests/checkpoint.rs`: the variant reaches every layer and survives the
  `model_cfg.json` round trip (review F1).
- Constraint 1: `fno_bit_identity` dumps equal `main`'s (the default path is untouched); the
  existing `default_spectral_init_is_bit_identical`.

## Checks
`/verify` (fmt, clippy all targets and examples, `cargo test`, `cargo doc`, datagen, the dump
comparison against `main`), with `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-8c`.

## VM runs
None. CM1.8b's runs use it.

## Constraints and risks
Constraint 1: the default FNO draws exactly as before; only the preset's runs change. The
CM1.8a smoke of arm B (crate) used Li's initialisation; CM1.8b's runs come after this task.
Fixture-based parity tests load their weights, so the preset's new initialiser does not
change them.

## Pending runs
None.

## Open questions
None.
