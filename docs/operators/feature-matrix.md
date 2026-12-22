# Feature matrix: sciml-rs against neuraloperator main

The reference is `neuraloperator` main at `a6648ee`
(`a6648eeeb60fe0837f2d7d021517a945a159a0c8`, 2026-10-17; D1, amended by the author
2026-12-11). Main has had no release since 2.0.0, and its `__version__` still reads 2.0.0. The
matrix was first read from tag `2.0.0` (`b307030d9b7ee530823d6a05bddb8238ba22a743`, CM0.1,
2026-11-24) and read against main in CM2.0g (2026-12-16); what changed between the two is in
`docs/operators/tasks/CM2.0a.md`. A row is each public item: a top-level class or function,
without a leading underscore, in a non-test module of `neuralop/`. Options and defaults are in
the appendix, extracted from main's signatures with Python's `ast`.

**Main and 2.0.0 in the rows.** A row describes main. Where 2.0.0 behaved otherwise, or the
evidence is a run of 2.0.0, the row says 2.0.0 by name. Parity measured before CM2.0 was against
2.0.0's fixtures; it holds for main because CM2.0b reran the CPU generators at main and found
those files the same, or within D3, or changed and then taken up by CM2.0c
(`docs/operators/results/cm2-0b.md`). CM2.0b2 did the same for the cuda fixtures of the half
precision: the same, or within D3.

**Evidence still from 2.0.0**, not checked at main:

- **The linear lifting.** `fno_lift_project2d_linear_{f32,f64}` and `fno1d_group_skips_f32` use
  `lifting_channel_ratio=0`, which main removed; kept as 2.0.0's (the author, 2026-12-14).
- **GaLore without a refresh.** `galore_{f32,f64}` and `galore_complex_{f32,f64}` are 2.0.0's
  projector, the crate's default; main's schedule has its own fixtures, `galore_main*` (CM2.0e).
- **Training parity** (CM1.8) is a result against 2.0.0, not rerun (the author, 2026-12-14).

*Source* is the path under `neuralop/` at `a6648ee`. *Status*: **have** (output parity shown),
**partial** (exists, parity not shown or options missing), **missing**, **not planned**
(outside proposal §1.2); a parenthetical after a status qualifies it (internal: a helper,
ported with the task that needs it). *Task* is the roadmap task that sets the row; "–" means none yet. The M0 gate (signed off by the author 2026-12-09, `docs/operators/gates/M0.md`): a dataset comes with the first operator that needs it; the base transforms, `spectrum_2d` and the rank utilities are not planned; the "not planned" rows outside proposal §1.2 stay so.
"Exported" means importable from `neuralop` itself or from its subpackage's `__init__.py`
(`neuralop.models`, `neuralop.losses`, `neuralop.training`, `neuralop.data.datasets`); other
items are imported by module path. From `neuralop` itself: `FNO`, `TFNO`, `RNO`, `get_model`,
`Trainer`, `LpLoss`, `H1Loss`, `BurgersEqnLoss`, `ICLoss`, `WeightedSumLoss`, `Aggregator`,
`Relobralo`, `SoftAdapt`, `FourierDiff`, `non_uniform_fd`, `FiniteDiff`. Rows reach **have** as parity is shown (first: CM1.6a, 2026-11-25).

## Models

The registry (`get_model`) holds every subclass of `BaseModel`, by its `name=` or class
name lower-cased: `fno`, `tfno`, `sfno`, `localno`, `uqno`, `fnogno`, `gino`,
`conditionalfno`, `rno`, `otno`. `UNO` and `CODANO` subclass `nn.Module` and are not in it.

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `FNO` (exported) | `models/fno.py` | `FNO<R>`, Li et al.'s architecture: linear lifting, ReLU, 1×1 convolution skip, projection through 128 channels, corner weights without bias, `backward` FFT, one-sided padding. Main's defaults differ: GELU, channel-MLP lifting and projection (ratio 2), a channel MLP per block (expansion 0.5, soft-gating skip), centred `SpectralConv` with bias and `forward` FFT, complex-normal init (since CM1.8c `SpectralInit::NeuralopAuto`, which the `with_neuralop_defaults` preset sets), symmetric padding. Since CM1.3b the block options, since CM1.4 `lifting_channel_ratio`, `projection_channel_ratio` and `positional_embedding`, since CM1.5a `conv_bias`, `separable`, `max_modes`, `tanh_stabilizer`: main's whole `FNO` (centred weights converted at load, D5) within D3 in f32 at its defaults (1D Burgers-shaped, 2D Darcy-shaped) and over a sweep (3D; instance and group norm; pre-activation; every skip; ratios; no grid; separable with `max_n_modes`; an odd centred count; the stabiliser; since CM1.5c batch norm (eval, the running statistics) and `fno_skip=None`), ≤ 1.8e-6 (`tests/parity_fno.rs`); f64 `#[ignore]`d, f32-accurate (≤ 1.2e-8). Since CM1.5b `domain_padding`, `resolution_scaling_factor` (per layer, per axis) and `forward`'s `output_shape` (`FNO::forward_with_output_shape`, the tuple form), 1D–3D within D3 in f32, ≤ 1.1e-6; domain padding with scaling only in a one-layer FNO, as main (more panics at `init`, the author's answer of 2026-11-27); CONVENTIONS §3's `padding` is rejected with an output shape; since CM1.5d it combines with `domain_padding` and with scaling (one `(lo, hi)` pad, its cells cropped so it changes no extent). Since CM1.7g `fno_block_precision` (`half`, `mixed`; `FNOConfig::fno_block_precision`) against main's cuda output within 2e-4 in f16 (2D defaults, ≤ 5.4e-5; `tests/parity_precision.rs`; fixtures at main since CM2.0b2). Since CM2.1b `factorization` and `rank` (`FNOConfig::factorization`, `rank`: Tucker, CP or TT spectral weights, CM2.1a's layer; checked through the `TFNO` row). Since CM1.9b3 `output_shape` as a per-layer list (`FNO::forward_with_layer_output_shapes`) and `channel_mlp_dropout` (`BlockMlpConfig::dropout`, Burn's dropout after every layer of the block MLPs, the last included, on only on an autodiff device), within D3 in f32 (`fno2d_layer_shapes`, `fno2d_dropout` in eval), and one training step's masks against main's (kept entries × 1 / (1 − p) within D3, the dropped fraction within 5σ; `tests/parity_block_parts.rs`). Since CM2.0d main's `conv_bias_kernel` (`FNOConfig::conv_bias_kernel`: the linear skip as a bias-free `"same"` convolution, 1D–3D, even and odd kernels) and `norm_groups` (`FNOConfig::norm_groups`), which 2.0.0 lacks, within D3 in f32 (≤ 4.6e-7; 3.3e-6 on `fno3d_conv_bias_k3`, whose torch f32 output is itself 2.6e-6 from its f64 one). Missing: `complex_data` (CM2.8, optional); not blocking M1's gate (the author, 2026-12-09); of the factorisation options `fixed_rank_modes`, `decomposition_kwargs`, an integer or tuple `rank`, and separable factorised weights. Since CM2.0c an odd grid extent on a non-last axis, against main (`fno2d_odd_extent`, 3.2e-7; 2.0.0's output is shifted by one bin there), and main's `enforce_hermitian_symmetry=False` on a resized output (`fno3d_scaling`, 6.1e-7, 2.0.0's inverse). Main's default `True` (#702; no such option here) is a known difference on a resized output whose kept modes fill the last axis (the `SpectralConv` row): 5.6e-3 from the crate, a test that it exceeds D3 (`fno3d_scaling_hermitian`). The linear lifting (`lifting_channel_ratio` 0) is 2.0.0's only: main removed it (the ratio builds a 0-channel layer and fails in torch); the crate keeps it, within D3 of frozen 2.0.0 fixtures (`fno_lift_project2d_linear`, `fno1d_group_skips`). The `with_neuralop_defaults` preset follows main's default FNO (the author, 2026-12-14), from which it differs only in that resized case. Not representable: an odd centred count under a larger `max_n_modes` (CM1.9b3: main keeps `m − 1` negative frequencies, the corners `m`; `tfno2d_odd`, shown failing). Training parity with 2.0.0, not rerun at main (CM1.8, 2D Poisson stage 3, s = 64, 500 epochs, 3 seeds, A100): met for the crate's architecture (seed-mean error 4 +1.9 % against 2.0.0's) and for 2.0.0's defaults with 2.0.0's AdamW (−3.4 %); the crate 7–8× slower per epoch on cuda (`docs/operators/results/cm1-8.md`) Limit (CM2.2c): in 2D, layers that change the resolution have no backward on Burn's GPU backends (the `resample` row); CM2.2f's matrix resize serves the UNO and `FNOBlock` only, so the FNO's bits stay. | partial | CM1.5a–c, CM1.7g, CM1.8, CM1.9b3, CM2.0b2, CM2.0c, CM2.0d, CM2.1b |
| `TFNO` (exported; `FNO` with `factorization="Tucker"`, `rank=0.1`) | `models/fno.py` | `FNOConfig::with_tfno_defaults` (main's `FNO` defaults, Tucker, rank 0.1), an `FNO` saved under kind `"fno"` (no registry kind of its own, the author's decision of 2026-12-08); `train_poisson`'s `FNO_PRESET=tfno`. Main's 2D `TFNO` (Tucker factors converted to corner order at load, D5) within D3 in f32: output 2.9e-7, every parameter's gradient ≤ 1.1e-6 (`tests/parity_tfno.rs`); f64 `#[ignore]`d, f32-accurate (4.3e-9). Since CM1.9b3 under `max_n_modes` (`n_modes=(8, 9)`, `max_n_modes=(9, 12)`: output 6.3e-7, gradients ≤ 1.2e-6; an odd centred count there not representable, the `FNO` row). The `FNO` row's missing options and known difference apply | partial | CM2.1b |
| `partialclass` (helper: a subclass with new defaults) | `models/fno.py` | – | not planned (Python idiom) | – |
| `ConditionalFNO` (exported; not in 2.0.0), `ConditionalFNOBlocks`, `ConditionalSpectralConv` (FiLM after each norm, per-mode spectral modulation; #739) | `models/fno.py`, `layers/fno_block.py`, `layers/spectral_convolution.py` | – | missing | CM2.9 |
| `SFNO` (exported, only with torch_harmonics; `FNO` with `factorization="dense"`, `conv_module=SphericalConv`) | `models/sfno.py` | – | missing | CM3.2 |
| `UNO` (exported; its `integral_operator` reaches the blocks, which 2.0.0 ignored; `norm_groups` and `enforce_hermitian_symmetry` not in 2.0.0) | `models/uno.py` | `uno::UNO` (`UNOConfig::init`), of `FNOBlock`s: every option but the operator's and block's classes (`integral_operator`, `operator_block`) and those the `FNO` row leaves out, within D3 of main in f32 (`tests/parity_uno.rs`): 1D, 2D and 3D (≤ 1.3e-6), with a custom skip map, domain padding under scaling, group and instance norm, pre-activation; Tucker weights with every gradient (≤ 5.7e-6). Differences: the channel MLP's skip is linear by default (the author, 2026-12-16), since main's default, soft gating, raises `ValueError` with the default horizontal skips; the grid is CONVENTIONS §2's by default, main's `"grid"` is `GridNd(GridEmbeddingNd::unit(D))`; `init` rejects AdaIN, which main builds and gives no embedding, a horizontal skip from a layer that is not earlier, which main builds and cannot run, and a disabled horizontal skip with a source, which main refuses with an `AttributeError`; `enforce_hermitian_symmetry` as the `SpectralConv` row, on layers that change the resolution. Since CM2.2f its 2D resizes (the horizontal skips and the blocks' skips) are matrix products (`resample_separable`), so it trains on every backend: `uno2d_tucker`'s gradients within D3 on Flex and Metal; they differ from the FNO's resize, Burn's bicubic, by rounding (≤ 1e-6). In the stack (CM2.2d): kind `"uno"` in the registry, the trainer, `train_poisson`'s `MODEL=uno` (main's Darcy example) and `predict_poisson`. Benchmark run (CM2.2e, 2D Poisson at the Phase 5 baseline, one seed, A100): mean error 4 4.66e-3 against the FNO's 9.76e-3, 1,405,761 parameters, 10.09 s/epoch against the FNO's 5.34 (`docs/operators/results/cm2-2e.md`) | partial | CM2.2b, CM2.2c, CM2.2d, CM2.2e, CM2.2f |
| `LocalNO` (exported, only with torch_harmonics, which it needs through `EquidistantDiscreteContinuousConv2d`; `norm_groups` and `enforce_hermitian_symmetry` not in 2.0.0) | `models/local_no.py` | `local_no::LocalNO` (`LocalNOConfig::init`): within D3 of main in f32 (`tests/parity_local_no.rs`): 2D at main's defaults (1.1e-6), with a block of each without DISCO and without a differential layer, unmixed derivatives, zero padding, group norm, a channel MLP, domain padding, off `default_in_shape` (6.0e-7), with scaled blocks (5.1e-7; the block's skips and local terms resized by `resample_separable`, as the `UNO`'s since CM2.2f); 1D and 3D with differential layers only (5.6e-7, 1.2e-6); Tucker weights with pre-activation, instance norm and `tanh`, and every gradient (`localno2d_tucker`). Differences: the grid is CONVENTIONS §2's by default, main's `"grid"` is `GridNd(GridEmbeddingNd::unit(D))`; `init` rejects AdaIN, which main builds and gives no embedding, and pre-activation with a differential layer, where main's block fails (`default_grid_res`); domain padding with scaled blocks runs, cropped as the `UNO`'s, where main fails (`round` of a list in `DomainPadding`). Missing: `complex_data`, `forward`'s `output_shape`, the registry's kind `"localno"` (CM2.3c); `local_no_block_precision` is unused by main | partial | CM2.3b2, CM2.3c (open) |
| `UQNO` (exported; wraps a base and a residual model; returns solution and quantile) | `models/uqno.py` | – | missing | CM2.6 |
| `GINO` (exported; `fno_norm_groups` and `fno_enforce_hermitian_symmetry` not in 2.0.0) | `models/gino.py` | – | missing | CM3.4 |
| `FNOGNO` (exported; `fno_norm_groups` and `fno_enforce_hermitian_symmetry` not in 2.0.0) | `models/fnogno.py` | – | missing | CM3.4 |
| `CODANO` (exported; `enforce_hermitian_symmetry` not in 2.0.0) | `models/codano.py` | – | missing | CM3.5 |
| `RNO` (exported; not in 2.0.0), `RNOBlock`, `RNOCell` (a GRU whose products are FNO blocks) | `models/rno.py`, `layers/rno_block.py` | – | missing | CM2.10 |
| `OTNO` (exported; not in 2.0.0; an `FNO` on an optimal-transport latent grid) | `models/otno.py` | – | missing | CM3.7 |
| `BaseModel` (registry, saves init arguments) | `models/base_model.py` | `Operator` (`models/operator.rs`): config saved as `model_cfg.json` with its `kind` (`OperatorConfig::KIND`, `models/operator.rs` since CM0.8), `init`, `forward`; the name is `<M::Config as OperatorConfig>::KIND` (`Operator::NAME` retired, CM0.7) | have (infrastructure, no output to compare) | CM0.3, CM0.4, CM0.7 |
| `get_model` (exported), `available_models` | `models/base_model.py` | `ModelConfig::from_json` (by `kind`, absent meaning the FNO; `models/registry.rs`) and `RunDir::model_config::<C>()`; `KINDS` (`"fno"`, `"uno"` since CM2.2d); no model built by name (`Model<R>` removed in CM0.8): each example dispatches on the kind to a generic function | have (infrastructure, no output to compare) | CM0.4, CM0.8, CM2.2d |

## Layers: spectral convolutions

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `SpectralConv` (legacy: corner weights, `fft_norm="backward"`, `incremental_n_modes`, `joint_factorization`), `SpectralConv1d`, `SpectralConv2d`, `SpectralConv3d`, `SubConv`, `get_contract_fun` | `layers/legacy_spectral_convolution.py` | `SpectralConv<R>`: corner weights, `backward`, dense only, no bias, Li et al.'s uniform init (`SpectralInit` also offers normal and symmetric uniform). The dense layer (plus a test-only bias) matches main's generic legacy `SpectralConv` in 1D–3D within D3 in f32 (CM1.1, `tests/parity_legacy_spectral_conv.rs`); missing: bias, `incremental_n_modes`, `joint_factorization`, factorised and separable weights, `resolution_scaling_factor`; the `SpectralConv1d/2d/3d` subclasses not fixtured | partial | CM1.1 |
| `SpectralConv` (centred weights after `fftshift`, `fft_norm="forward"`, `max_n_modes`, separable, dense / Tucker / CP / TT, bias, `init_std="auto"` = √(2 / (in + out)), complex normal; `rank` 1.0 by default, 0.5 at 2.0.0; `enforce_hermitian_symmetry`, not in 2.0.0), `get_contract_fun` | `layers/spectral_convolution.py` | `SpectralConv<R>` with the centred weights converted to corners at load (D5; `fft_norm` needs no conversion): dense and separable (`new_separable`), `n_modes` below `max_n_modes` (`with_modes`), even and odd counts, 2D and 3D, plus a test-only bias, within D3 in f32 (CM1.2, `tests/parity_spectral_conv.rs`). Since CM2.0c odd grid extents on a non-last axis within D3 of main in f32, 2D, 3D and Tucker with its gradients (≤ 3.7e-7, gradients ≤ 6.6e-7; 2.0.0's output is shifted by one bin there, fixed at main by #688). Known difference: main's `enforce_hermitian_symmetry=True` (#702) inverts by `ifftn` over the leading axes, zeroes the imaginary parts of the 0th and last stored bins (the last when the output's last extent is even), then `irfft`; the crate keeps the plain inverse, main's `False` and 2.0.0's (the author, 2026-12-14). The two agree bit for bit on the CPU when the output keeps the input's extents under `fft_norm="forward"` (torch 2.9.0), differ by f32 rounding under `"backward"` (`spectral_conv2d_backward`, 1.4e-7), and differ on a resized output whose kept modes fill the last axis, where main zeroes an ordinary bin (0.437 on `fno3d_scaling_hermitian`'s layer 0). Not representable: an odd centred count under a larger `max_n_modes` (CM1.9b3, through the `FNO` row), `complex_data`. Missing: bias in the layer (the FNO has it since CM1.5a, `FNOConfig::conv_bias`). Since CM2.1a factorised weights, Tucker, CP and TT (`SpectralConv::new_factorized`, `from_factorized`; `FactorizedWeight`, its factors' mode rows in corner order, converted from main's centred ones at load, D5; tensorly's rank rule for a float `rank`, exact on a table of 36; tltorch's draw): output and every factor's gradient within D3 in f32 (≤ 6.6e-7 and ≤ 1.1e-6, `tests/parity_factorized.rs`), 2D and 3D, odd counts, `n_modes` below `max_n_modes`; both `implementation`s by one path (reconstruct, then the dense contraction; signed off 2026-12-08). Missing: separable factorised weights, `fixed_rank_modes`, `decomposition_kwargs`, an integer or tuple `rank`. Since CM1.7g half and mixed precision (`BlockPrecision`, `with_precision`; f16, the FFTs in f32 around f16 rounding), 1D against main's cuda output within 2e-3 (≤ 9.6e-4, `tests/parity_precision.rs`; fixtures at main since CM2.0b2, bit for bit 2.0.0's). Since CM1.5b the output size (`resolution_scaling_factor`, `output_shape`) as `SpectralConv::forward_to`, shown through the `FNO`. Since CM1.8c `init_std="auto"` as `SpectralInit::NeuralopAuto` (each part N(0, 1/(I+O)), moments tested in `tests/spectral_init.rs`; a float `init_std` missing), set by `FNOConfig::with_neuralop_defaults` | partial | CM1.2, CM1.7g, CM1.8c, CM2.0b2, CM2.0c, CM2.1a |
| `BaseSpectralConv` (base class) | `layers/base_spectral_conv.py` | – | missing (internal) | CM1.2 |
| `einsum_complexhalf`, `einsum_complexhalf_two_input` (half-precision complex einsum) | `layers/einsum_utils.py` | `SpectralConv`'s contraction in f16 by the same four real products (CM1.7g; not exposed), shown through the half-precision layer against main's cuda output (CM2.0b2) | have (internal) | CM1.7g, CM2.0b2 |
| `SphericalConv`, `SHT`, `get_contract_fun` | `layers/spherical_convolution.py` | – (the transforms as a spike, `spikes/sht/`, within D3 of torch_harmonics in f32; CM3.1) | missing | CM3.1, CM3.2 |

## Layers: FNO block parts

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `FNOBlocks` (norm `None`, `instance_norm`, `group_norm`, `batch_norm`, `ada_in`; `fno_block_precision` `full`, `half`, `mixed`; `stabilizer` `None` or `tanh`; preactivation; `complex_data`; `conv_bias_kernel`, `norm_groups`, `enforce_hermitian_symmetry`, not in 2.0.0), `SubModule` | `layers/fno_block.py` | `FNO`'s Fourier layers (`FNO::fourier_layers`) with `FNOConfig`'s block options: activation (optimisers CO1.1's `Activation`, widened in CM1.3b: ReLU, GELU, tanh, sigmoid, SiLU, leaky ReLU, SELU, Mish, hard swish, softsign; each against torch), FNO skip, channel MLP (expansion, skip), norm (`layers::norm::NormKind`: instance, group, AdaIN; batch since CM1.5c), pre-activation; every option absent is the original block (ReLU, 1×1 convolution with bias). Matches `FNOBlocks` with the legacy convolution (bias off) within D3 in f32, post- and pre-activation, for each norm, 1D–3D (CM1.3b, `tests/parity_fno_blocks.rs`). Since CM1.5a the convolution's bias and the `tanh` stabiliser, with the centred convolution, within D3 in the whole `FNO` (`tests/parity_fno.rs`); since CM1.5c `batch_norm` (eval) and `fno_skip=None` (`SkipKind::Disabled`) there too. Since CM1.7g `fno_block_precision` (`half`, `mixed`) in the whole `FNO` (`tests/parity_precision.rs`), against main's cuda output (CM2.0b2). Since CM2.0d main's `conv_bias_kernel` and `norm_groups` there too. Since CM2.2b one block of its own, `fno::FNOBlock` (`FNOConfig::init_block`), with different widths in and out onto given extents, within D3 of main in f32 (`fno_block_widths_*`, ≤ 5.6e-7); no AdaIN there. Difference: a pre-activation block's first norm has the input's width (main's has the output's, so its group and batch norms fail when the two differ). `enforce_hermitian_symmetry`: the `SpectralConv` row. Missing: `complex_data`, `SubModule` | partial | CM1.3b, CM1.5a, CM1.5c, CM1.7g, CM2.0b2, CM2.0d, CM2.2b |
| `ChannelMLP`, `LinearChannelMLP` | `layers/channel_mlp.py` | `layers::channel_mlp::ChannelMlp` (any rank, the crate's `Activation` since CM1.9b2 (ten functions; Burn's PReLU and other slopes are out), default GELU) matches `ChannelMLP` within D3 in f32 and f64, 1D and 3D (`tests/parity_block_parts{,_f64}.rs`); since CM1.9b3 `dropout` (`ChannelMlpConfig::dropout`, the `FNO` row); missing: `LinearChannelMLP` | partial | CM1.3a, CM1.9b3 |
| `skip_connection` (`identity`, `linear`, `soft-gating`, `None`), `SoftGating`, `Flattened1dConv` | `layers/skip_connections.py` | `layers::skip::{SkipKind, Skip<R>}`: identity, linear (bias-free 1×1) and soft gating match main within D3 in f32 and f64 (linear 3D, soft gating 2D); `None` is `SkipKind::Disabled`, which builds no skip (CM1.5c); the block's `conv_bias_kernel` is `Skip::local` (CM2.0d); soft gating's bias (set by no caller at main) left out | have | CM1.3a, CM1.5c, CM2.0d |
| `InstanceNorm`, `BatchNorm`, `AdaIN` (group norm is torch's `nn.GroupNorm`) | `layers/normalization_layers.py` | `InstanceNorm`: Burn's, `affine = false` (1D); group norm: Burn's `GroupNorm` with one group (3D), or more by `NormKind::init_grouped` (2D, through the `FNO`; CM2.0d); `AdaIN`: `layers::norm::AdaIn`, the embedding a `forward` argument (2D); each within D3 in f32 and f64. `BatchNorm`: Burn's `BatchNorm` (`NormKind::Batch`, any rank; main flattens four or more spatial axes, the same map), within D3 in f32 in eval inside the `FNO` (CM1.5c); in training Burn updates the running variance with the biased batch variance, torch with the unbiased. Missing: AdaIN's custom `mlp` | partial | CM1.3a, CM1.5c, CM2.0d |
| `GridEmbeddingND` (FNO's default `positional_embedding="grid"`), `GridEmbedding2D`, `regular_grid_nd`, `regular_grid_2d`, `Embedding` (abstract base) | `layers/embeddings.py` | `layers::embedding::GridEmbeddingNd` (any rank, any boundaries; `grid` builds the channels for any channel axis), and in the FNO `FNOConfig::positional_embedding` (`GridNd`, or `Disabled` for `None`; absent, CONVENTIONS §2's grid stays): within D3 in f32, alone and in an `FNO` (`tests/parity_embeddings.rs`); f64 `#[ignore]`d, main's grid is f32 (≤ 2.4e-8). `GridEmbedding2D` is the ND layer at D = 2; `Embedding` has no counterpart (no trait needed yet) | have | CM1.4 |
| `SinusoidalEmbedding` (`transformer` or `nerf`), `RotaryEmbedding2D`, `rotate_half`, `apply_rotary_pos_emb` | `layers/embeddings.py` | `layers::embedding::{SinusoidalEmbedding, SinusoidalKind, RotaryEmbedding2d, rotate_half, apply_rotary_pos_emb, apply_2d_rotary_pos_emb}`, standalone (main uses the sinusoidal one in GNO, GINO and FNOGNO, the rotary one through `AttentionKernelIntegral`'s optional argument, neither in the FNO): within D3 in f32 (≤ 7.8e-7); f64 `#[ignore]`d, main's frequencies are f32 (≤ 1.6e-6). Missing: the unbatched `[N, C]` input | have | CM1.4 |
| `DomainPadding` (symmetric, fraction of the resolution) | `layers/padding.py` | `FNOConfig::domain_padding` (CM1.5b): a fraction per axis, `round(f · s)` zeros on both ends, cropped at the scaled size; within D3 through the `FNO`, 1D–3D, with one scaled layer (`tests/parity_fno.rs`). Beside it CONVENTIONS §3's one-sided `FNOConfig::padding`, since CM1.5d also together (`round(f · s)` before, `round(f · s) + p` after). In the `UNO` with any layer scaled, cropped by the product of the factors (CM2.2c); the pad and crop shared in `layers/domain_padding.rs` since CM2.3b1 | have | CM1.5b, CM1.5d, CM2.2c, CM2.3b1 |
| `resample`, `iterative_resample` (`resample`: linear in 1D, bicubic in 2D, Fourier for 3 or more axes; `iterative_resample` Fourier) | `layers/resample.py` | `layers::resample::resample` (CM1.5b): the three methods, to an output shape, within D3 through the `FNO`'s skips (1D–3D scaling fixtures). Limit: the 2D (bicubic) method has no backward on Burn's GPU backends, so a 2D `FNO` whose layers change the resolution trains on Flex only (CM2.2c). Since CM2.2f `resample_separable`: the 2D method as two products with torch's bicubic weight matrices (`align_corners=True`, clamped edges), within 1e-6 of Burn's bicubic, with a backward on every backend; the `UNO` and `FNOBlock` resize by it, the FNO keeps `resample`. Not planned (the author, 2026-12-16): a `res_scale` on a subset of axes, which no model at main uses, and `iterative_resample`, which nothing at main calls | partial | CM1.5b, CM2.2b, CM2.2f |
| `ComplexValued`, `apply_complex`, `CGELU`, `ctanh`, `cselu` (`complex_data`; `cselu` not in 2.0.0) | `layers/complex.py` | – | missing | CM2.8 (optional; M1 gate) |

## Layers: other operators' parts

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `FourierContinuation` (base), `FCLegendre`, `FCGram` (precomputed matrices in `layers/fcgram_matrices/`) | `layers/fourier_continuation.py` | `layers::fourier_continuation::FourierContinuation` (CM2.4a): `legendre(d, n)`, `gram(d, n)` (main's matrices for d = 2–8, 50 points, vendored), `gram_from_matrices` (main's `matrices_path`), `extension_matrix`, `extend` along listed axes, `restrict`; parity f32 ≤ 3.3e-7, f64 Gram ≤ 1.5e-16, Legendre f64 3.2e-12 against main (its `pinv`; ours within 5.9e-16 of exact arithmetic). Missing: `rcond` (no effect while cond(X) < 1e15; 8.2e6 at d = 8), main's integer `dim` (list the axes) | have | CM2.4a |
| `FiniteDifferenceConvolution` | `layers/differential_conv.py` | `layers::differential_conv::FiniteDiffConv` (CM2.3a), 1D–3D, `ConvPadding` (periodic, replicate, reflect, zeros), groups; parity f32 ≤ 2.3e-7, f64 ≤ 2.8e-16 | have | CM2.3a |
| `EquidistantDiscreteContinuousConv2d` (`basis_type="piecewise_linear"`, torch_harmonics 0.7.4's basis) | `layers/discrete_continuous_convolution.py` | `layers::disco::EquidistantDiscoConv2d` (CM2.3a): isotropic and anisotropic kernels, groups, bias, stride, `filter` (main's `get_local_filter_matrix`, computed in the layer's precision as torch's); parity f32 ≤ 1.9e-7 (filters ≤ 3.1e-8), f64 ≤ 3.5e-16. As main: `periodic` unused by the forward, the weight's extra kernel slots, `conv2d`'s output extents. Missing: the Morlet and Zernike bases | partial | CM2.3a; CM2.3d |
| `DiscreteContinuousConv` (base), `DiscreteContinuousConv2d`, `DiscreteContinuousConvTranspose2d`, `EquidistantDiscreteContinuousConvTranspose2d` | `layers/discrete_continuous_convolution.py` | – | missing | CM2.3d |
| `LocalNOBlocks` (`norm_groups` and `enforce_hermitian_symmetry` not in 2.0.0) | `layers/local_no_block.py` | `local_no::LocalNOBlock`, through `FNOBlock`'s forward with a local term (`BlockRef`'s `LocalTerms`): one norm per block without a channel MLP, two with, as main's; tested through the `LocalNO` row. Missing: AdaIN, `get_block`, `fft_norm` other than `"forward"` | partial | CM2.3b2 |
| `spectral_projection_divergence_free` | `layers/spectral_projection.py` | – | missing | CM2.7 |
| `GNOBlock` | `layers/gno_block.py` | – | missing | CM3.3 |
| `bump_cutoff`, `half_cos_cutoff`, `quadr_cutoff`, `quartic_cutoff`, `octic_cutoff`, `dispatch_weighting_fn` | `layers/gno_weighting_functions.py` | – | missing | CM3.3 |
| `IntegralTransform` | `layers/integral_transform.py` | – | missing | CM3.3 |
| `NeighborSearch`, `native_neighbor_search` (open3d optional) | `layers/neighbor_search.py` | – | missing | CM3.3 |
| `segment_csr` (torch_scatter optional) | `layers/segment_csr.py` | – | missing | CM3.3 |
| `AttentionKernelIntegral` | `layers/attention_kernel_integral.py` | – | missing | CM3.5 |
| `CODALayer` (`enforce_hermitian_symmetry` not in 2.0.0) | `layers/coda_layer.py` | – | missing | CM3.5 |

## Losses

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `LpLoss` (exported; `d`, `p`, `measure`, quadrature weights, `reduction` `sum` or `mean`, `abs`, `rel`) | `losses/data_losses.py` | `LpLoss`: `abs` (fixed uniform-mesh weight Π h_a^(1/p), h_a = 1/(s_a − 1)) and `rel`, integer p, `Reduction` `Mean`, `Sum`, `None`; no `measure` option or `quadrature` argument (CONVENTIONS §11). `rel` matches main's `LpLoss.rel` up to main's eps of 1e-8 in the denominator (6e-10 to 1.9e-9 in f64, CM1.6a); `abs` keeps §11's weight | partial | CM1.6a |
| `H1Loss` (exported), `HdivLoss`, `PointwiseQuantileLoss`, `MSELoss` | `losses/data_losses.py` | `SobolevLoss<D>` (`h1`, `hdiv`; `measure`, periodicity, `reduction` `Sum`/`Mean`/`None`, `eps`, `rel`, `abs`), `PointwiseQuantileLoss`, `mse_loss`; parity ≤ 1.7e-7 (f32), ≤ 6e-16 (f64). Not ported: the per-call `quadrature` (equal to `measure = quadrature · s`), `take_root=False`, `MSELoss`'s `dim` | have | CM1.6a |
| `WeightedSumLoss` (exported), `FieldwiseAggregatorLoss` (exported), `Aggregator` (exported), `SoftAdapt` (exported), `Relobralo` (exported) | `losses/meta_losses.py` | `meta_losses::{WeightedSumLoss, FieldwiseAggregatorLoss, SoftAdapt, Relobralo}` over `LossFn<R>` closures; `Aggregator` is their shared per-loss weighting (`weights` by position); Relobralo's ρ from a seeded `ChaCha8Rng`, or replayed (`forward_with_rho`); parity per step (aggregate, weights, gradient) ≤ 2.0e-7 (f32), ≤ 2.0e-16 (f64). Fieldwise: a field is a channel range on one axis, prediction and target sliced alike (main reshapes the prediction only; they agree on its one-channel `(N, C)` use); `field_losses` for main's `logging` | have | CM1.6b |
| `FiniteDiff` (exported), `central_diff_1d`, `central_diff_2d`, `central_diff_3d` | `losses/differentiation.py` | `FiniteDiff<D>`: `partial` (orders 1, 2; periodic or one-sided), `dx`/`dy`/`dz`, `partial_sum`, `laplacian`, `gradient`, `divergence`, `curl_2d`, `curl_3d`, any D; the deprecated `central_diff_*` are `partial` per axis; the 1D gradient keeps its component axis; parity as `H1Loss` | have | CM1.6a |
| `FourierDiff` (exported; optional Fourier continuation) | `losses/differentiation.py` | `FourierDiff<D>` (`l`, main's `L`): `partial` any order, `dx`/`dy`/`dz`, `laplacian`, `gradient`, `divergence`, `curl_2d`, `curl_3d` (via `GridDiff`), any D (CM1.6c); since CM2.4b `fc` (an enum; main's `use_fc`, whose strings 2.0.0 matched by case, `fc_degree`, `fc_n_additional_pts`: a `FourierContinuation`), `low_pass_filter_ratio` (main's filter as written, x and y cutoffs exchanged), `derivative` (mixed orders), `derivatives` (`compute_multiple_derivatives`), 1D–3D as main. Parity f32 ≤ 1.0e-6 without continuation, ≤ 9.5e-4 with it (bound 2e-3, signed off); f64 `#[ignore]`d (1.5e-7, Flex's f32 twiddles). Departure: with `FCGram` and an odd count the domain is scaled by the points added (main: the requested count) | have | CM1.6c, CM2.4b |
| `non_uniform_fd` (exported), `get_non_uniform_fd_weights` | `losses/differentiation.py` | `non_uniform_fd::NonUniformFd`: `derivatives` (main's `non_uniform_fd`), `stencils` (its `get_non_uniform_fd_weights`, host f64), `Stencils::apply`; parity f32 ≤ 6.3e-7, f64 ≤ 1.2e-15 (the ridge case 6.4e-11, within its signed-off 1e-9); missing: gelsy's pseudo-inverse solution for a rank-deficient stencil (panics) | have | CM1.6c |
| `BurgersEqnLoss` (exported), `ICLoss` (exported), `PoissonInteriorLoss`, `PoissonBoundaryLoss`, `PoissonEqnLoss` | `losses/equation_losses.py` | `equation_losses::{BurgersEqnLoss, ic_loss, nonlinear_poisson_lhs, poisson_interior_loss, poisson_boundary_loss, PoissonEqnLoss}` with `pointwise::mean_squared_error` (`F.mse_loss`); derivatives from a `GridDiff` (`FiniteDiff`, or `MatrixDiff`: Chebyshev on the CGL grid, a second path main lacks); `PoissonEqnLoss::grid` on a grid (main's `finite_difference` method is `NotImplementedError`). The point-list Poisson losses take the interior derivatives as arguments: main's `autograd` method is not ported (CM3.4). `out_sub_level` fixed at 1. `ic_loss` is main's `ICLoss` (#683, CM2.0f): every channel at the first time, against the label, any number of spatial axes (2.0.0's took the first channel, against the input). Parity ≤ 6.9e-8 (f32), ≤ 5.3e-16 (f64) | partial | CM2.5, CM2.0f, CM3.4 |

## Training

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `Trainer` (exported; `train` with optimizer, scheduler, regularizer, training and eval losses, `save_every`, `save_best`, `resume_from_dir`, `max_autoregressive_steps`; `mixed_precision`, `eval_interval`, `use_distributed`, `wandb_log`) | `training/trainer.py` | `train`, `training_loop`, `EpochObserver`: Adam with a cosine schedule, or Gauss–Newton / Hybrid (`OptimizerConfig`), per-epoch evaluation, checkpoints every 25 epochs and resume, MLflow logging, data-parallel multi-GPU; generic over any `GridOperator` since CM0.3 (`train`, `build_components`, `train_components`; the FNO wrappers retired in CM0.6); since CM1.7h `mixed_precision` (`TrainingConfig::mixed_precision`: the training forward in f16 on f32 master weights, an optional static loss scale, evaluation in f32 as main's) | partial | CM0.3, CM0.6, CM1.7h |
| `save_training_state`, `load_training_state` (exported) | `training/training_state.py` | `RunDir::save_checkpoint`, `checkpoint`; any operator's since CM0.3 (`checkpoint_of`, `OperatorCheckpoint`) | partial | CM0.3 |
| `IncrementalFNOTrainer` (exported; incremental modes by gradient or loss gap) | `training/incremental.py` | `training::incremental::IncrementalModes` (`loss_gap`, `grad_explained`, `step` (since CM1.7f; CM1.7c's `step_fno`) through `Operator`'s hooks), `IncrementalAlgorithm`: main's schedule exactly on fixed losses and weights, the ratios within D3 (`tests/parity_incremental.rs`), its quirks kept (layer 0 only, the weight not the gradient, the 1D halving). A separable layer panics in the gradient criterion. Since CM1.7f in `training_loop` (`TrainingConfig::incremental`, `IncrementalModesConfig`): after each epoch on `train_l2` (main's `avg_loss`) and layer 0's weight, before the evaluation; checkpointed and resumed bit for bit; on the plain optimiser path, one device; the examples' `INCREMENTAL*` variables. Since CM1.9b3 `TrainingConfig::validate` rejects a schedule that can set an odd count below `max_n_modes` on a non-last axis (`IncrementalModes::check_representable`; the `FNO` row's limit), so in 2D and above a run grows at most one step, to an odd maximum | have | CM1.7c, CM1.7f, CM1.9b3 |
| `MultigridPatching2D`, `make_patches` | `training/patching.py` | `data::transforms::patching::{MultigridPatching2D, make_patches}`, channels-last (CONVENTIONS §1): `patch`, `unpatch`, `stitch`; bit for bit as main in f32 and f64 (`tests/parity_patching*.rs`). Departures: one device (no `use_distributed`); `levels = 0` the identity (main's `unpatch` raises); each axis unpadded by its own margin (main returns an empty tensor when one margin is 0 and the other not); a level whose windows do not number 2^levels panics (torch raises, or folds the extra windows into the channels when the sizes divide); a margin wider than the extent wraps (torch raises); `make_patches` 2D only | have | CM1.7d |
| `AdamW` (exported; `correct_bias`, GaLore options) | `training/adamw.py` | `optim::adamw::NeuralopAdamW` (`NeuralopAdamWConfig`: β, ε 1e-6, `weight_decay`, `correct_bias`, main's defaults), the trainer's `OptimizerConfig::NeuralopAdamW`: real parameters within D3 of main over 5 steps (f32 ≤ 5.1e-8, f64 ≤ 8.8e-17; `tests/parity_adamw*.rs`). Departure: a complex weight is two real parameters here, each with its own second moment (main on `view_as_real`); main shares \|g\|² between the parts (rel. max 0.4 % after 1 step, 1.3 % after 5, 5.7 % without `correct_bias`; per part signed off 2026-12-02, flagged for CM1.8). GaLore (CM1.7b): `NeuralopAdamWConfig::galore`, an `AdamWGaLoreConfig` with main's `galore_params` (Burn path substrings, a second parameter group), `galore_rank`, `galore_update_proj_gap` (50), `galore_scale`, and the schedule. The crate's default schedule is 2.0.0's, the factors computed once; main recomputes them every `galore_update_proj_gap` steps, warm-started (`warm_restart=True`), in at most 10 sweeps (#730), here `refresh`, `warm_restart: Some(true)` and `tucker_n_iter_max: Some(10)` (the defaults kept by the author, 2026-12-14; CM2.0e). Within D3 of main under one gap, where the two schedules agree (5 steps, gap 50; `tests/parity_adamw_galore*.rs`: f32 ≤ 1.2e-7, f64 ≤ 2.5e-14), and over three gaps with main's schedule on (`tests/parity_galore_main*.rs`: f32 ≤ 1.2e-7, f64 ≤ 1.5e-13). The matrix case in f32 is held to main's f64 run, bounded by main's own f32 run's 1.4e-5 (D3 unreachable there in f32; signed off 2026-12-03): 8.3e-6 on Flex; on a GPU backend bounded by twice that, 2.79e-5 (signed off 2026-12-16): on Metal 1.316e-5 or 1.604e-5, by the kernels CubeCL's autotuner picks (CM2.0g). Departure: a complex weight's parts each get a real projector; main projects the complex weight as one complex tensor (rel. max 0.8 % after 1 step, 1.6 % after 5, about the whole move; per part signed off 2026-12-03, the complex projector its own task, CM3.6b). Not offered: `activation_checkpoint` (no effect on the output) | have | CM1.7a, CM1.7b, CM2.0e |
| `TensorGRaDProjector` (2.0.0's `TensorGaLoreProjector`, `training/tensor_galore_projector.py`, removed at main) | `training/tensorgrad.py` | `optim::galore::TensorGaLoreProjector`, real tensors and `ComplexTensor`s. Main's schedule as options of `TensorGaLoreConfig` (`refresh`, `warm_restart: Some(true)`, `tucker_n_iter_max: Some(10)`; the `AdamW` row), within D3 of main over two refreshes, warm and fresh (`tests/parity_galore_main*.rs`: f32 ≤ 4.5e-6, f64 ≤ 1.2e-14; complex f32 ≤ 6.9e-6, f64 ≤ 7.4e-14 against main with its `cfloat` cast lifted, main failing on `cdouble`). The default, 2.0.0's (factors computed once, tensorly's 100 sweeps), which main lacks, against frozen 2.0.0 fixtures (`tests/parity_galore*.rs`: ≤ 5.1e-6 f32, ≤ 3.3e-15 f64; complex ≤ 7.1e-6 f32, ≤ 1.5e-14 f64 against tensorly; up to phase where an unfolding is tall, 2.0.0's phases being ill-conditioned there); used by `NeuralopAdamW` for real parameters (the `AdamW` row, CM1.7b) | have | CM3.6a, CM3.6b, CM3.6c, CM1.7b, CM2.0e |
| `TensorGRaD` (exported), `fno_tensorgrad_param_groups` (exported), `UnstructuredSparseProjector` (not in 2.0.0) | `training/tensorgrad.py` | – | missing | CM3.8 |
| `setup` (exported; distributed and seeds from a config), `increase_l2_fetch_granularity` | `training/torch_setup.py` | multi-GPU data parallel (2D Phase 9 T2) | partial | – |
| Mixed precision (`Trainer(mixed_precision=True)`, `fno_block_precision`) | `training/trainer.py`, `layers/fno_block.py` | `fno_block_precision` since CM1.7g: `FNOConfig::fno_block_precision` (`BlockPrecision::{Half, Mixed}`, f16), main's cuda output within 2e-3 for the layer (≤ 9.6e-4) and 2e-4 for the FNO (≤ 5.4e-5), the fixtures at main since CM2.0b2. `Trainer(mixed_precision=True)` since CM1.7h: `TrainingConfig::mixed_precision` (`MixedPrecisionConfig`), torch's autocast replaced by an f16 copy of the model per batch (`half_forward_model`; Burn has no autocast), the loss and the optimiser in f32, an optional static loss scale (`None` by default; main has no `GradScaler`); per-epoch losses within 6e-3 of f32's (`trainer/tests/mixed_precision.rs`, measured 5.6e-3 on Flex at CM1.9c's fixed init; random inits reached 8.0e-3). Plain optimiser path, one device; batch norm rejected (its buffers); no dynamic scaler, no bf16. Poisson on cuda (A100, 5 epochs): within 4.4e-3 of f32 per epoch, and no faster at s = 64 (41.2 and 38.8 s/epoch against 38.96; the step is not arithmetic-bound there). (CM1.7e's spike, `spikes/half/REPORT.md`: Burn's f16 and bf16 work on Flex, Metal and cuda with the FFTs in f32.) | have | CM1.7e, CM1.7g, CM1.7h, CM1.9c, CM2.0b2 |

## Data: datasets

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `DarcyDataset` (exported; `dtype`, not in 2.0.0, f32 by default as 2.0.0's cast), `load_darcy_flow_small` (exported), `load_darcy_pt` (`.pt` files from Zenodo record 12784353) | `data/datasets/darcy.py` | Darcy loader for Li et al.'s `.mat` files: same problem, different files | partial | – (with the first operator that needs it; M0 gate) |
| `Burgers1dTimeDataset` (exported; space-time), `Burgers1dTimeDataProcessor`, `load_mini_burgers_1dtime` (exported) | `data/datasets/burgers.py` | Burgers loader for Li et al.'s `.mat` files: u(·, 0) → u(·, 1), a different task | missing | – (with the first operator that needs it; M0 gate) |
| `NavierStokesDataset` (exported), `load_navier_stokes_pt` (exported) | `data/datasets/navier_stokes.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `NonlinearPoissonDataset`, `load_nonlinear_poisson_pt`, `PoissonGINODataProcessor`, `generate_latent_queries`, `generate_output_queries`, `source` | `data/datasets/nonlinear_poisson.py` | – (the crate's Poisson is linear, on a Chebyshev grid) | missing | – (with the first operator that needs it; M0 gate) |
| `SphericalSWEDataset`, `load_spherical_swe` (exported with torch_harmonics) | `data/datasets/spherical_swe.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `CarCFDDataset` (exported), `load_mini_car` (exported), `MeshDataModule` (exported) | `data/datasets/car_cfd_dataset.py`, `data/datasets/mesh_datamodule.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `TheWellDataset`, `ActiveMatterDataset`, `MHD64Dataset` (exported with the_well) | `data/datasets/the_well_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `OTDataModule` (exported), `CarOTDataset` (exported), `load_saved_ot` (exported), `CFDDataProcessor` (exported) (not in 2.0.0; `OTNO`'s data) | `data/datasets/ot_datamodule.py`, `data/datasets/car_ot_dataset.py` | – | missing | CM3.7 |
| `PTDataset` (exported; `dtype=None` keeps the saved dtype, where 2.0.0 cast `x` to f32) | `data/datasets/pt_dataset.py` | – (`.mat` and `.npz` readers) | missing | – (with the first operator that needs it; M0 gate) |
| `H5pyDataset` | `data/datasets/hdf5_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `ZarrDataset` | `data/datasets/zarr_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `TensorDataset`, `GeneralTensorDataset` | `data/datasets/tensor_dataset.py` | `OperatorDataset` | partial | – (with the first operator that needs it; M0 gate) |
| `DictDataset` (exported) | `data/datasets/dict_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `download_from_url`, `download_from_zenodo_record`, `calculate_md5`, `check_md5`, `check_integrity` | `data/datasets/web_utils.py` | – | not planned | – |

## Data: transforms

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `UnitGaussianNormalizer` (`eps=1e-07`, `dim`, `mask`), `Normalizer`, `DictUnitGaussianNormalizer` | `data/transforms/normalizers.py` | `UnitGaussianNormalizer` (CONVENTIONS §10), default eps 1e-5 against main's 1e-7 | partial | – |
| `DataProcessor` (base), `DefaultDataProcessor` (normalise in, decode out) | `data/transforms/data_processors.py` | `Normalizers`, `FlatDecoder` (loader-internal `normalize_split_pair`) | partial | – |
| `IncrementalDataProcessor` (incremental resolution) | `data/transforms/data_processors.py` | `training::incremental::IncrementalResolution` (`step`, `rate`, `resolution`, `regularize`, `preprocess`): main's schedule exactly, the subsampled tensors bit for bit (`tests/parity_incremental.rs`). No normalisers (the crate normalises at load, CONVENTIONS §10; the pointwise target decoder is subsampled with the batch). Since CM1.7f in `training_loop` (`IncrementalResolutionConfig`: every spatial axis, training batches only), training at a rate equal to training on the data subsampled by hand, bit for bit; checkpointed and resumed | partial | CM1.7c, CM1.7f |
| `MGPatchingDataProcessor` | `data/transforms/data_processors.py` | `data::transforms::patching::MGPatchingDataProcessor`: `preprocess`, `postprocess` (main's `training` flag as `evaluation`), `forward` with the model as a closure; bit for bit as main (`tests/parity_patching*.rs`). Not offered: the normalisers (the crate normalises at load, CONVENTIONS §10) and `device`; not wired into the trainer | partial | CM1.7d |
| `Transform`, `CompositeTransform`, `DictTransform` | `data/transforms/base_transforms.py` | – | not planned (M0 gate) | – |
| `MGPatchingTransform`, `RandomMGPatch`, `MGPTensorDataset` | `data/transforms/patching_transforms.py` | – | missing | – (left out by CM1.7d) |
| `TheWellDataProcessor` | `data/transforms/the_well_data_processors.py` | – | missing | – (with The Well dataset; M0 gate) |

## Model parallelism and utilities

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `mpu.comm` (`init`, world, rank and group queries, `disable_logging`) | `mpu/comm.py` | – (data parallel only) | not planned | – |
| `mpu.helpers` (`pad_helper`, `truncate_helper`, `split_tensor_along_dim`, `get_memory_format`) | `mpu/helpers.py` | – | not planned | – |
| `mpu.mappings` (copy, reduce, scatter, gather across the model-parallel group) | `mpu/mappings.py` | – | not planned | – |
| `count_model_params`, `count_tensor_params` | `utils.py` | Burn's `Module::num_params`, recorded in `costs.json` | partial | – |
| `spectrum_2d` | `utils.py` | – | not planned (M0 gate) | – |
| `validate_scaling_factor` (internal) | `utils.py` | – (`FNOConfig::resolution_scaling_factor` takes its normalised form, per layer and axis) | not planned (internal) | CM1.5b |
| `compute_rank`, `compute_stable_rank`, `compute_explained_variance` | `utils.py` | POD energy (`metrics::pod`, behind `datagen`: `cumulative_energy`, `energy_rank_of`), a different method | partial (the rest not planned; M0 gate) | – |
| `wandb_login`, `set_wandb_api_key`, `get_wandb_api_key`, `get_project_root` | `utils.py` | MLflow export and live logging instead | not planned | – |

## Beyond `neuraloperator` (this crate only)

Chebyshev transfers and quadrature, reference Poisson solvers, POD, Gauss–Newton,
per-run directories, MLflow export and live logging, bit-identity and GPU parity tests.

## Other stacks

The FNOs milestone M5 compares with the crate's, option by option, at D10's 2D configuration
(width 32, modes 12 × 12, 4 layers, projection 128, ReLU). Read from source (CM5.1, 2026-12-22):
`neuraloperator` at `a6648ee`, MLX 0.33.0, NeuralOperators.jl 0.7.5 (`src/models/fno.jl`,
`src/layers.jl`, `src/transform.jl` at
[`071ee91`](https://github.com/SciML/NeuralOperators.jl/tree/v0.7.5)). None of it has been run
for M5; versions, machines and evidence are in `docs/operators/results/cm5-1.md`. CM5.7 sets the
parity results.

- **torch.** Main's stock `FNO` cannot be configured as the crate's (its column), so the
  comparison's torch model is `CrateFNO` (`tools/parity/generate.py`; CM5.1's question 3): main's legacy corner
  `SpectralConv` with torch's own layers. It is built as the crate's default FNO
  and matches it on the crate's weights within D3 in f32 (the `fno2d_crate` fixture, a small
  configuration; CM5.3 checks D10's), so it has no column.
- **MLX** has no FNO: CM5.4 writes the crate's from `mlx.core.fft` and `matmul`, with each
  spectral weight as two real arrays. By construction it has no row that differs.
- **NeuralOperators.jl** has two constructors: from widths, `FourierNeuralOperator(σ; chs, modes)`,
  the nearest to the crate's and the one CM5.5 trains; and from options,
  `FourierNeuralOperator(modes, in, out, hidden; …)`.

| Option | The crate (`FNOConfig`, defaults) | Main's stock `FNO` | NeuralOperators.jl, from widths | NeuralOperators.jl, from options |
| --- | --- | --- | --- | --- |
| Constructor used | `modes: [12, 12]`, 1 data channel, 1 output | `n_modes=(24, 24)` | `relu; chs=(3, 32, 32, 32, 32, 32, 128, 1), modes=(12, 12)` | – |
| Coordinates | appended after the data, last axis first, 0 to 1 with both ends | appended after the data, first axis first, the end point left out | none: the caller appends them (3 = 1 + 2 channels) | `GridEmbedding`, put before the data, both ends; `in_channels` counts them |
| Lifting | one linear layer | two layers (ratio 2) | one 1×1 convolution with bias: the same | two layers (ratio 2) |
| Transform | `rfft`, last spatial axis halved, 1/N on the inverse | the same axis; `"forward"` norm | `rfft`, the first (Julia's fastest) axis halved, 1/N on the inverse: the same on the reversed array | as from widths |
| Modes kept | both corners: 24 × 12 = 288 | centred: 24 × 13 = 312 | the first 12 of each axis: 12 × 12 = 144, no negative frequency (`shift=true` takes the most negative on the axis not halved) | as from widths |
| Spectral weight | dense, two real parts, no bias | dense, complex, with bias | dense, complex, no bias | as from widths |
| Spectral initialisation | U(0, 1/(I·O)) for each part | normal, `init_std="auto"` | `glorot_uniform` / (I·O) | as from widths |
| Skip | 1×1 with bias | 1×1, no bias | 1×1, no bias (`fno_skip`) | the same |
| Activation | ReLU (`activation`), not after the last layer | GELU, not after the last layer | `σ`, after every layer, the last too | GELU, after every layer |
| Channel MLP in the block | none (`channel_mlp`) | on, expansion 0.5, soft gating | none | on, 0.5, soft gating, no activation between its two layers |
| Stabiliser | none (`tanh_stabilizer`) | none | none | `tanh` |
| Projection | 32 → 128 → 1 | 32 → 64 → 1 (ratio 2 of the width) | 32 → 128 → 1: the same | 32 → 2 → 1 (ratio 2 of `out_channels`) |
| Parameters (real numbers) | 2,368,001 | – | 1,188,225 | – |

Of `FNOConfig`'s other options NeuralOperators.jl offers none: norms, pre-activation, domain
padding, resolution scaling, separable or factorised weights, `max_modes`, half precision,
`conv_bias_kernel`, dropout in the channel MLP.

So NeuralOperators.jl's FNO cannot hold the crate's weights and is judged on trained accuracy
only (D13). With half of the crate's modes it does about half of the contraction's work, which
its timings must say.

## Appendix: options and defaults at `a6648ee`

Each public class's `__init__` or function's signature, `self` dropped, defaults as
written in the source (quotes normalised by `ast.unparse`). Generated with `ast` from main at
`a6648ee` (CM2.0g); the same script on tag `2.0.0` reproduces the appendix this one replaces.
`F` is `torch.nn.functional`.

### `data/datasets/burgers.py`

- `Burgers1dTimeDataProcessor(*args, **kwargs)`
- `Burgers1dTimeDataset(root_dir, n_train, n_tests, train_resolution=16, test_resolutions=[16], batch_size=32, test_batch_sizes=32, temporal_subsample=None, spatial_subsample=None, pad=0)`
- `load_mini_burgers_1dtime(data_path, n_train, n_test, batch_size, test_batch_size, temporal_subsample=1, spatial_subsample=1)`

### `data/datasets/car_cfd_dataset.py`

- `CarCFDDataset(root_dir, n_train=1, n_test=1, query_res=[32, 32, 32], download=True)`
- `load_mini_car()`

### `data/datasets/car_ot_dataset.py`

- `CarOTDataset(root_dir, n_train=1, n_test=1, expand_factor=3.0, reg=1e-06, device='cuda')`
- `load_saved_ot(n_train=2, n_test=1, expand_factor=3.0, reg=1e-06)`
- `CFDDataProcessor(normalizer, device='cuda')`

### `data/datasets/darcy.py`

- `DarcyDataset(root_dir, n_train, n_tests, batch_size, test_batch_sizes, train_resolution, test_resolutions=[16, 32], encode_input=False, encode_output=True, encoding='channel-wise', channel_dim=1, subsampling_rate=None, dtype=torch.float32, download=True)`
- `load_darcy_flow_small(n_train, n_tests, batch_size, test_batch_sizes, data_root=example_data_root, test_resolutions=[16, 32], encode_input=False, encode_output=True, encoding='channel-wise', channel_dim=1)`
- `load_darcy_pt(n_train, n_tests, batch_size, test_batch_sizes, data_root='./neuralop/data/datasets/data', train_resolution=16, test_resolutions=[16, 32], encode_input=False, encode_output=True, encoding='channel-wise', channel_dim=1, num_workers=1)`

### `data/datasets/dict_dataset.py`

- `DictDataset(data_list, constant=None)`

### `data/datasets/hdf5_dataset.py`

- `H5pyDataset(data_path, resolution=128, transform_x=None, transform_y=None, n_samples=None)`

### `data/datasets/mesh_datamodule.py`

- `MeshDataModule(root_dir, item_dir_name, n_train=None, n_test=None, query_res=None, attributes=None)`

### `data/datasets/navier_stokes.py`

- `NavierStokesDataset(root_dir, n_train, n_tests, batch_size, test_batch_sizes, train_resolution, test_resolutions=[16, 32], encode_input=False, encode_output=True, encoding='channel-wise', channel_dim=1, subsampling_rate=None, download=True)`
- `load_navier_stokes_pt(n_train, n_tests, batch_size, test_batch_sizes, data_root=example_data_root, train_resolution=128, test_resolutions=[128], encode_input=False, encode_output=True, encoding='channel-wise', channel_dim=1, subsampling_rate=None, num_workers=1)`

### `data/datasets/nonlinear_poisson.py`

- `generate_latent_queries(query_res, pad=0.0, domain_lims=[[-1.4, 1.4], [-1.4, 1.4]])`
- `generate_output_queries(grid_res, coefs, domain_lims=[[-1.4, 1.4], [-1.4, 1.4]], tol=1e-07)`
- `source(x, beta, mu_1, mu_2)`
- `NonlinearPoissonDataset(data_path, n_train=1, n_test=1, n_in=6000, n_out=6000, n_bound=1024, n_eval=6000, latent_query_res=48, domain_padding=0, input_min_sample_points=None, input_max_sample_points=None, input_subsample_level=None, output_subsample_level=None, train_out_res=None, provide_output_queries_as_dict=True, download=True)`
- `load_nonlinear_poisson_pt(data_path, query_res=48, domain_padding=0, val_on_same_instance=False, n_train=1, n_test=1, n_in=6000, n_out=6000, n_eval=6000, n_bound=1024, input_min_sample_points=None, input_max_sample_points=None, input_subsample_level=None, output_subsample_level=None, train_out_res=None, return_dict=True)`
- `PoissonGINODataProcessor(device='cpu', in_normalizer=None, out_normalizer=None, positional_encoding=None, input_min=100, input_max=1000, input_sub_level=None, output_sub_level=None, return_dict=True)`

### `data/datasets/ot_datamodule.py`

- `OTDataModule(root_dir, item_dir_name, n_train=None, n_test=None, attributes=None, expand_factor=3.0, reg=1e-06, device='cuda')`

### `data/datasets/pt_dataset.py`

- `PTDataset(root_dir, dataset_name, n_train, n_tests, batch_size, test_batch_sizes, train_resolution, test_resolutions, encode_input=False, encode_output=True, encoding='channel-wise', input_subsampling_rate=None, output_subsampling_rate=None, channel_dim=1, dtype=None, channels_squeezed=True)`

### `data/datasets/spherical_swe.py`

- `load_spherical_swe(n_train, n_tests, batch_size, test_batch_sizes, train_resolution=(256, 512), test_resolutions=[(256, 512)], device=torch.device('cpu'))`
- `SphericalSWEDataset(dt=3600, dims=(256, 512), initial_condition='random', num_examples=32, device=torch.device('cpu'), normalize=True, stream=None)`

### `data/datasets/tensor_dataset.py`

- `TensorDataset(x, y, transform_x=None, transform_y=None)`
- `GeneralTensorDataset(sets, transforms)`

### `data/datasets/the_well_dataset.py`

- `TheWellDataset(root_dir, well_dataset_name, train_task='next_step', eval_tasks=['next_step'], n_steps_input=1, n_steps_output=1, download=True, first_only=True)`
- `ActiveMatterDataset(root_dir, train_task='next_step', eval_tasks=['next_step'], n_steps_input=1, n_steps_output=1, download=True, first_only=True)`
- `MHD64Dataset(root_dir, train_task='next_step', eval_tasks=['next_step'], download=True, first_only=True)`

### `data/datasets/web_utils.py`

- `calculate_md5(fpath, chunk_size=1024 * 1024)`
- `check_md5(fpath, md5, **kwargs)`
- `check_integrity(fpath, md5=None)`
- `download_from_url(url, root, filename=None, md5=None, size=None, chunk_size=256 * 64, extract_tars=True)`
- `download_from_zenodo_record(record_id, root, files_to_download=None)`

### `data/datasets/zarr_dataset.py`

- `ZarrDataset(filename, resolution=128, transform_x=None, transform_y=None, n_samples=None)`

### `data/transforms/base_transforms.py`

- `Transform()`
- `CompositeTransform(transforms)`
- `DictTransform(transform_dict, input_mappings, return_mappings=None)`

### `data/transforms/data_processors.py`

- `DataProcessor()`
- `DefaultDataProcessor(in_normalizer=None, out_normalizer=None)`
- `IncrementalDataProcessor(in_normalizer=None, out_normalizer=None, device='cpu', subsampling_rates=[2, 1], dataset_resolution=16, dataset_indices=[2, 3], epoch_gap=10, verbose=False)`
- `MGPatchingDataProcessor(model, levels, padding_fraction, stitching, device='cpu', use_distributed=False, in_normalizer=None, out_normalizer=None)`

### `data/transforms/normalizers.py`

- `Normalizer(mean, std, eps=1e-06)`
- `UnitGaussianNormalizer(mean=None, std=None, eps=1e-07, dim=None, mask=None)`
- `DictUnitGaussianNormalizer(normalizer_dict, input_mappings, return_mappings)`

### `data/transforms/patching_transforms.py`

- `MGPatchingTransform(model, levels, padding_fraction, stitching)`
- `RandomMGPatch(levels=2)`
- `MGPTensorDataset(x, y, levels=2)`

### `data/transforms/the_well_data_processors.py`

- `TheWellDataProcessor(data_normalizer, const_normalizer=None, n_steps_input=1, n_steps_output=1, time_as_channels=True)`

### `layers/attention_kernel_integral.py`

- `AttentionKernelIntegral(in_channels, out_channels, n_heads, head_n_channels, project_query=True)`

### `layers/base_spectral_conv.py`

- `BaseSpectralConv(device=None, dtype=None)`

### `layers/channel_mlp.py`

- `ChannelMLP(in_channels, out_channels=None, hidden_channels=None, n_layers=2, n_dim=2, non_linearity=F.gelu, dropout=0.0)`
- `LinearChannelMLP(layers, non_linearity=F.gelu, dropout=0.0)`

### `layers/coda_layer.py`

- `CODALayer(n_modes, n_heads=1, token_codimension=1, head_codimension=None, codimension_size=None, per_channel_attention=True, permutation_eq=True, norm='instance_norm', temperature=1.0, nonlinear_attention=False, scale=None, resolution_scaling_factor=None, incremental_n_modes=None, non_linearity=F.gelu, use_channel_mlp=True, channel_mlp_expansion=1.0, fno_skip='linear', channel_mlp_skip='linear', preactivation=False, separable=False, factorization='tucker', rank=1.0, joint_factorization=False, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=None, enforce_hermitian_symmetry=True)`

### `layers/complex.py`

- `CGELU(x)`
- `cselu(x)`
- `ctanh(x)`
- `apply_complex(real_func, imag_func, x, dtype=torch.cfloat)`
- `ComplexValued(module)`

### `layers/differential_conv.py`

- `FiniteDifferenceConvolution(in_channels, out_channels, n_dim, kernel_size=3, groups=1, padding='periodic')`

### `layers/discrete_continuous_convolution.py`

- `DiscreteContinuousConv(in_channels, out_channels, kernel_shape, basis_type='piecewise_linear', groups=1, bias=True)`
- `DiscreteContinuousConv2d(in_channels, out_channels, grid_in, grid_out, kernel_shape, basis_type='piecewise_linear', n_in=None, n_out=None, quadrature_weights=None, periodic=False, groups=1, bias=True, radius_cutoff=None)`
- `DiscreteContinuousConvTranspose2d(in_channels, out_channels, grid_in, grid_out, kernel_shape, basis_type='piecewise_linear', n_in=None, n_out=None, quadrature_weights=None, periodic=False, groups=1, bias=True, radius_cutoff=None)`
- `EquidistantDiscreteContinuousConv2d(in_channels, out_channels, in_shape, out_shape, kernel_shape, basis_type='piecewise_linear', domain_length=None, periodic=False, groups=1, bias=True, radius_cutoff=None)`
- `EquidistantDiscreteContinuousConvTranspose2d(in_channels, out_channels, in_shape, out_shape, kernel_shape, basis_type='piecewise_linear', domain_length=None, periodic=False, groups=1, bias=True, radius_cutoff=None)`

### `layers/einsum_utils.py`

- `einsum_complexhalf_two_input(eq, a, b)`
- `einsum_complexhalf(eq, *args)`

### `layers/embeddings.py`

- `Embedding()`
- `GridEmbedding2D(in_channels, grid_boundaries=[[0, 1], [0, 1]])`
- `GridEmbeddingND(in_channels, dim=2, grid_boundaries=[[0, 1], [0, 1]])`
- `SinusoidalEmbedding(in_channels, num_frequencies=None, embedding_type='transformer', max_positions=10000)`
- `RotaryEmbedding2D(dim, min_freq=1 / 64, scale=1.0)`
- `regular_grid_2d(spatial_dims, grid_boundaries=[[0, 1], [0, 1]])`
- `regular_grid_nd(resolutions, grid_boundaries=[[0, 1]] * 2)`
- `rotate_half(x)`
- `apply_rotary_pos_emb(t, freqs)`

### `layers/fno_block.py`

- `FNOBlocks(in_channels, out_channels, n_modes, resolution_scaling_factor=None, n_layers=1, max_n_modes=None, fno_block_precision='full', use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, stabilizer=None, norm=None, norm_groups=1, ada_in_features=None, preactivation=False, fno_skip='linear', conv_bias_kernel=1, channel_mlp_skip='soft-gating', complex_data=False, separable=False, factorization=None, rank=1.0, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), enforce_hermitian_symmetry=True)`
- `ConditionalFNOBlocks(*args, condition_embedding_channels, mode_modulation=True, film=True, conv_module=None, modulation_type='polar', k_embed_dim=32, type_k='power', modulator_hidden_channels=64, **kwargs)`
- `SubModule(main_module, indices)`

### `layers/fourier_continuation.py`

- `FourierContinuation(d=5, n_additional_pts=50)`
- `FCLegendre(d=5, n_additional_pts=50, rcond=1e-15)`
- `FCGram(d=5, n_additional_pts=50, matrices_path=None)`

### `layers/gno_block.py`

- `GNOBlock(in_channels, out_channels, coord_dim, radius, transform_type='linear', weighting_fn=None, reduction='sum', pos_embedding_type='transformer', pos_embedding_channels=32, pos_embedding_max_positions=10000, channel_mlp_layers=[128, 256, 128], channel_mlp_non_linearity=F.gelu, channel_mlp=None, use_torch_scatter_reduce=True, use_open3d_neighbor_search=True)`

### `layers/gno_weighting_functions.py`

- `bump_cutoff(x, radius=1.0, scale=1.0, eps=1e-07)`
- `half_cos_cutoff(x, radius=1.0, scale=1.0)`
- `quadr_cutoff(x, radius=1.0, scale=1.0)`
- `quartic_cutoff(x, radius=1.0, scale=1.0)`
- `octic_cutoff(x, radius=1.0, scale=1.0)`
- `dispatch_weighting_fn(weight_function_name, sq_radius, scale)`

### `layers/integral_transform.py`

- `IntegralTransform(channel_mlp=None, channel_mlp_layers=None, channel_mlp_non_linearity=F.gelu, transform_type='linear', weighting_fn=None, reduction='sum', use_torch_scatter=True)`

### `layers/legacy_spectral_convolution.py`

- `get_contract_fun(weight, implementation='reconstructed', separable=False)`
- `SpectralConv(in_channels, out_channels, n_modes, incremental_n_modes=None, bias=True, n_layers=1, separable=False, resolution_scaling_factor=None, fno_block_precision='full', rank=0.5, factorization=None, implementation='reconstructed', fixed_rank_modes=False, joint_factorization=False, decomposition_kwargs=None, init_std='auto', fft_norm='backward', device=None, dtype=None)`
- `SubConv(main_conv, indices)`
- `SpectralConv1d` (no `__init__` of its own)
- `SpectralConv2d` (no `__init__` of its own)
- `SpectralConv3d` (no `__init__` of its own)

### `layers/local_no_block.py`

- `LocalNOBlocks(in_channels, out_channels, n_modes, default_in_shape, resolution_scaling_factor=None, n_layers=1, disco_layers=True, disco_kernel_shape=[2, 4], radius_cutoff=None, domain_length=[2, 2], disco_groups=1, disco_bias=True, diff_layers=True, conv_padding_mode='periodic', fin_diff_kernel_size=3, mix_derivatives=True, max_n_modes=None, local_no_block_precision='full', use_channel_mlp=False, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, stabilizer=None, norm=None, norm_groups=1, ada_in_features=None, preactivation=False, local_no_skip='linear', channel_mlp_skip='soft-gating', separable=False, factorization=None, rank=1.0, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), fft_norm='forward', enforce_hermitian_symmetry=True)`

### `layers/neighbor_search.py`

- `NeighborSearch(use_open3d=True, return_norm=False)`
- `native_neighbor_search(data, queries, radius, return_norm=False)`

### `layers/normalization_layers.py`

- `AdaIN(embed_dim, in_channels, mlp=None, eps=1e-05)`
- `InstanceNorm(**kwargs)`
- `BatchNorm(n_dim, num_features, **kwargs)`

### `layers/padding.py`

- `DomainPadding(domain_padding, resolution_scaling_factor=1)`

### `layers/resample.py`

- `resample(x, res_scale, axis, output_shape=None)`
- `iterative_resample(x, res_scale, axis)`

### `layers/rno_block.py`

- `RNOCell(n_modes, hidden_channels, resolution_scaling_factor=None, max_n_modes=None, fno_block_precision='full', use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, stabilizer=None, norm=None, norm_groups=1, ada_in_features=None, preactivation=False, fno_skip='linear', channel_mlp_skip='soft-gating', complex_data=False, separable=False, factorization=None, rank=1.0, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), enforce_hermitian_symmetry=True)`
- `RNOBlock(n_modes, hidden_channels, return_sequences=False, resolution_scaling_factor=None, max_n_modes=None, fno_block_precision='full', use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, stabilizer=None, norm=None, norm_groups=1, ada_in_features=None, preactivation=False, fno_skip='linear', channel_mlp_skip='soft-gating', complex_data=False, separable=False, factorization=None, rank=1.0, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), enforce_hermitian_symmetry=True)`

### `layers/segment_csr.py`

- `segment_csr(src, indptr, reduction, use_scatter=True)`

### `layers/skip_connections.py`

- `skip_connection(in_features, out_features, n_dim=2, bias=False, skip_type='soft-gating')`
- `SoftGating(in_features, out_features=None, n_dim=2, bias=False)`
- `Flattened1dConv(in_channels, out_channels, kernel_size, bias=False)`

### `layers/spectral_convolution.py`

- `get_contract_fun(weight, implementation='reconstructed', separable=False)`
- `SpectralConv(in_channels, out_channels, n_modes, complex_data=False, max_n_modes=None, bias=True, separable=False, resolution_scaling_factor=None, fno_block_precision='full', rank=1.0, factorization=None, implementation='reconstructed', enforce_hermitian_symmetry=True, fixed_rank_modes=False, decomposition_kwargs=None, init_std='auto', fft_norm='forward', device=None)`
- `ConditionalSpectralConv(*args, condition_embedding_channels, modulation_type='polar', k_embed_dim=32, type_k='power', hidden_channels=64, **kwargs)`

### `layers/spectral_projection.py`

- `spectral_projection_divergence_free(u, domain_size, constraint_modes)`

### `layers/spherical_convolution.py`

- `get_contract_fun(weight, implementation='reconstructed', separable=False)`
- `SHT(dtype=torch.float32, device=None)`
- `SphericalConv(in_channels, out_channels, n_modes, max_n_modes=None, bias=True, separable=False, resolution_scaling_factor=None, fno_block_precision='full', rank=0.5, factorization='cp', implementation='reconstructed', fixed_rank_modes=False, joint_factorization=False, decomposition_kwargs=dict(), init_std='auto', sht_norm='ortho', sht_grids='equiangular', device=None, dtype=torch.float32, complex_data=False)`

### `losses/data_losses.py`

- `LpLoss(d=1, p=2, measure=1.0, reduction='sum', eps=1e-08)`
- `H1Loss(d=1, measure=1.0, reduction='sum', eps=1e-08, periodic_in_x=True, periodic_in_y=True, periodic_in_z=True)`
- `HdivLoss(d=1, measure=1.0, reduction='sum', eps=1e-08, periodic_in_x=True, periodic_in_y=True, periodic_in_z=True)`
- `PointwiseQuantileLoss(alpha, reduction='sum')`
- `MSELoss()`

### `losses/differentiation.py`

- `FiniteDiff(dim, h=1.0, periodic_in_x=True, periodic_in_y=True, periodic_in_z=True)`
- `central_diff_1d(x, h, periodic_in_x=True)`
- `central_diff_2d(x, h, periodic_in_x=True, periodic_in_y=True)`
- `central_diff_3d(x, h, periodic_in_x=True, periodic_in_y=True, periodic_in_z=True)`
- `get_non_uniform_fd_weights(points, num_neighbors=5, derivative_indices=[0], radius=None, regularize_lstsq=False)`
- `non_uniform_fd(points, values, num_neighbors=5, derivative_indices=[0], radius=None, regularize_lstsq=False)`
- `FourierDiff(dim, L=None, use_fc=False, fc_degree=4, fc_n_additional_pts=50, low_pass_filter_ratio=None)`

### `losses/equation_losses.py`

- `BurgersEqnLoss(visc=0.01, method='fdm', loss=F.mse_loss, domain_length=1.0)`
- `ICLoss(loss=F.mse_loss)`
- `PoissonInteriorLoss(method='autograd', loss=F.mse_loss)`
- `PoissonBoundaryLoss(loss=F.mse_loss)`
- `PoissonEqnLoss(boundary_weight, interior_weight, diff_method='autograd', base_loss=F.mse_loss)`

### `losses/meta_losses.py`

- `FieldwiseAggregatorLoss(losses, mappings, logging=False)`
- `WeightedSumLoss(losses, weights=None)`
- `Aggregator(params, num_losses, weights)`
- `SoftAdapt(params, num_losses, eps=1e-08, weights=None)`
- `Relobralo(params, num_losses, alpha=0.95, beta=0.99, tau=1.0, eps=1e-08, weights=None)`

### `models/base_model.py`

- `BaseModel` (no `__init__` of its own)
- `available_models()`
- `get_model(config)`

### `models/codano.py`

- `CODANO(output_variable_codimension=1, lifting_channels=64, hidden_variable_codimension=32, projection_channels=64, use_positional_encoding=False, positional_encoding_dim=8, positional_encoding_modes=None, static_channel_dim=0, variable_ids=None, use_horizontal_skip_connection=False, horizontal_skips_map=None, n_layers=4, n_modes=None, per_layer_scaling_factors=None, n_heads=None, attention_scaling_factors=None, conv_module=SpectralConv, nonlinear_attention=False, non_linearity=F.gelu, attention_token_dim=1, per_channel_attention=False, layer_kwargs={}, domain_padding=0.25, enable_cls_token=False, enforce_hermitian_symmetry=True)`

### `models/fno.py`

- `FNO(n_modes, in_channels, out_channels, hidden_channels, n_layers=4, lifting_channel_ratio=2, projection_channel_ratio=2, positional_embedding='grid', non_linearity=F.gelu, norm=None, norm_groups=1, complex_data=False, use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, channel_mlp_skip='soft-gating', fno_skip='linear', conv_bias_kernel=1, resolution_scaling_factor=None, domain_padding=None, fno_block_precision='full', stabilizer=None, max_n_modes=None, factorization=None, rank=1.0, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=None, separable=False, preactivation=False, conv_module=SpectralConv, enforce_hermitian_symmetry=True, block_factory=FNOBlocks)`
- `partialclass(new_name, cls, *args, **kwargs)`
- `ConditionalFNO(*args, condition_embedding_channels, mode_modulation=True, film=True, modulation_type='polar', k_embed_dim=32, type_k='power', modulator_hidden_channels=64, conv_module=None, **kwargs)`
- `TFNO(*args, **kwargs)`

### `models/fnogno.py`

- `FNOGNO(in_channels, out_channels, projection_channel_ratio=4, gno_coord_dim=3, gno_pos_embed_type='transformer', gno_transform_type='linear', fno_n_modes=(16, 16, 16), fno_hidden_channels=64, fno_lifting_channel_ratio=4, fno_n_layers=4, gno_embed_channels=32, gno_embed_max_positions=10000, gno_radius=0.033, gno_weighting_function=None, gno_weight_function_scale=1.0, gno_channel_mlp_hidden_layers=[512, 256], gno_channel_mlp_non_linearity=F.gelu, gno_use_open3d=True, gno_use_torch_scatter=True, gno_batched=False, fno_resolution_scaling_factor=None, fno_block_precision='full', fno_use_channel_mlp=True, fno_channel_mlp_dropout=0, fno_channel_mlp_expansion=0.5, fno_non_linearity=F.gelu, fno_stabilizer=None, fno_norm=None, fno_norm_groups=1, fno_ada_in_features=None, fno_ada_in_dim=1, fno_preactivation=False, fno_skip='linear', fno_channel_mlp_skip='soft-gating', fno_separable=False, fno_factorization=None, fno_rank=1.0, fno_fixed_rank_modes=False, fno_implementation='factorized', fno_decomposition_kwargs=dict(), fno_conv_module=SpectralConv, fno_enforce_hermitian_symmetry=True)`

### `models/gino.py`

- `GINO(in_channels, out_channels, latent_feature_channels=None, projection_channel_ratio=4, gno_coord_dim=3, in_gno_radius=0.033, out_gno_radius=0.033, in_gno_transform_type='linear', out_gno_transform_type='linear', gno_weighting_function=None, gno_weight_function_scale=1, in_gno_pos_embed_type='transformer', out_gno_pos_embed_type='transformer', fno_in_channels=3, fno_n_modes=(16, 16, 16), fno_hidden_channels=64, fno_lifting_channel_ratio=2, fno_n_layers=4, gno_embed_channels=32, gno_embed_max_positions=10000, in_gno_channel_mlp_hidden_layers=[80, 80, 80], out_gno_channel_mlp_hidden_layers=[512, 256], gno_channel_mlp_non_linearity=F.gelu, gno_use_open3d=True, gno_use_torch_scatter=True, out_gno_tanh=None, fno_resolution_scaling_factor=None, fno_block_precision='full', fno_use_channel_mlp=True, fno_channel_mlp_dropout=0, fno_channel_mlp_expansion=0.5, fno_non_linearity=F.gelu, fno_stabilizer=None, fno_norm=None, fno_norm_groups=1, fno_ada_in_features=4, fno_ada_in_dim=1, fno_preactivation=False, fno_skip='linear', fno_channel_mlp_skip='soft-gating', fno_separable=False, fno_factorization=None, fno_rank=1.0, fno_fixed_rank_modes=False, fno_implementation='factorized', fno_decomposition_kwargs=dict(), fno_conv_module=SpectralConv, fno_enforce_hermitian_symmetry=True)`

### `models/local_no.py`

- `LocalNO(n_modes, in_channels, out_channels, hidden_channels, default_in_shape, n_layers=4, disco_layers=True, disco_kernel_shape=[2, 4], radius_cutoff=None, domain_length=[2, 2], disco_groups=1, disco_bias=True, diff_layers=True, conv_padding_mode='periodic', fin_diff_kernel_size=3, mix_derivatives=True, lifting_channel_ratio=2, projection_channel_ratio=2, positional_embedding='grid', non_linearity=F.gelu, norm=None, norm_groups=1, complex_data=False, use_channel_mlp=False, channel_mlp_dropout=0, channel_mlp_expansion=0.5, channel_mlp_skip='soft-gating', local_no_skip='linear', resolution_scaling_factor=None, domain_padding=None, local_no_block_precision='full', stabilizer=None, max_n_modes=None, factorization=None, rank=1.0, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), separable=False, preactivation=False, conv_module=SpectralConv, enforce_hermitian_symmetry=True)`

### `models/otno.py`

- `OTNO(n_modes, hidden_channels, in_channels=4, out_channels=1, lifting_channel_ratio=2, projection_channel_ratio=2, n_layers=4, positional_embedding=None, use_channel_mlp=False, channel_mlp_expansion=None, channel_mlp_dropout=0, norm='group_norm', norm_groups=1, factorization=None, rank=1, domain_padding=None, **kwargs)`

### `models/rno.py`

- `RNO(n_modes, in_channels, out_channels, hidden_channels, n_layers=4, rno_skip=False, lifting_channel_ratio=2, projection_channel_ratio=2, positional_embedding='grid', non_linearity=F.gelu, norm=None, norm_groups=1, complex_data=False, use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, channel_mlp_skip='soft-gating', fno_skip='linear', return_sequences=False, resolution_scaling_factor=None, domain_padding=None, fno_block_precision='full', stabilizer=None, max_n_modes=None, factorization=None, rank=1.0, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=None, separable=False, preactivation=False, conv_module=SpectralConv, enforce_hermitian_symmetry=True)`

### `models/sfno.py`

- `SFNO = partialclass("SFNO", FNO, factorization="dense", conv_module=SphericalConv)` (FNO's signature with those defaults)

### `models/uno.py`

- `UNO(in_channels, out_channels, hidden_channels, lifting_channels=256, projection_channels=256, positional_embedding='grid', n_layers=4, uno_out_channels=None, uno_n_modes=None, uno_scalings=None, horizontal_skips_map=None, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, norm=None, norm_groups=1, preactivation=False, fno_skip='linear', horizontal_skip='linear', channel_mlp_skip='soft-gating', separable=False, factorization=None, rank=1.0, fixed_rank_modes=False, integral_operator=SpectralConv, operator_block=FNOBlocks, implementation='factorized', decomposition_kwargs=dict(), domain_padding=None, verbose=False, enforce_hermitian_symmetry=True)`

### `models/uqno.py`

- `UQNO(base_model, residual_model=None, **kwargs)`

### `mpu/comm.py`

- `disable_logging(level=logging.ERROR)`
- `get_world_size()`
- `get_local_rank()`
- `get_global_rank()`
- `get_data_parallel_size()`
- `get_data_parallel_rank()`
- `get_data_parallel_group()`
- `get_model_parallel_size()`
- `get_model_parallel_rank()`
- `get_model_parallel_group()`
- `init(model_parallel_size=1, verbose=False)`

### `mpu/helpers.py`

- `get_memory_format(tensor)`
- `pad_helper(tensor, dim, new_size, mode='zero')`
- `truncate_helper(tensor, dim, new_size)`
- `split_tensor_along_dim(tensor, dim, num_chunks)`

### `mpu/mappings.py`

- `copy_to_model_parallel_region(input_)`
- `reduce_from_model_parallel_region(input_)`
- `scatter_to_model_parallel_region(input_, dim)`
- `gather_from_model_parallel_region(input_, dim)`

### `training/adamw.py`

- `AdamW(params, lr=0.001, betas=(0.9, 0.999), eps=1e-06, weight_decay=0.0, correct_bias=True, galore_params=None, galore_rank=1.0, galore_update_proj_gap=50, galore_scale=1.0, activation_checkpoint=False, warm_restart=True)`

### `training/incremental.py`

- `IncrementalFNOTrainer(model, n_epochs, wandb_log=False, device='cpu', mixed_precision=False, data_processor=None, eval_interval=1, log_output=False, use_distributed=False, verbose=False, incremental_grad=False, incremental_loss_gap=False, incremental_grad_eps=0.001, incremental_buffer=5, incremental_max_iter=1, incremental_grad_max_iter=10, incremental_loss_eps=0.001)`

### `training/patching.py`

- `MultigridPatching2D(model, levels=0, padding_fraction=0, use_distributed=False, stitching=True)`
- `make_patches(x, n, p=0)`

### `training/tensorgrad.py`

- `TensorGRaDProjector(rank, update_proj_gap=200, scale=1.0, tucker_n_iter_max=10, warm_restart=False, activation_checkpoint=False)`
- `UnstructuredSparseProjector(sparse_ratio, update_proj_gap=50, sparse_type='randk', scale=1.0, scale_by_mask_ratio=False)`
- `TensorGRaD(params, lr=0.001, betas=(0.9, 0.999), eps=1e-06, weight_decay=0.0, correct_bias=True)`
- `fno_tensorgrad_param_groups(model, rank=0.25, sparse_ratio=None, min_params=1000, update_proj_gap=50, scale=1.0, sparse_scale=1.0, sparse_type='randk', lambda_sparse=1.0, warm_restart=True)`

### `training/torch_setup.py`

- `setup(config)`
- `increase_l2_fetch_granularity()`

### `training/trainer.py`

- `Trainer(*, model, n_epochs, wandb_log=False, device='cpu', mixed_precision=False, data_processor=None, eval_interval=1, log_output=False, use_distributed=False, verbose=False)`

### `training/training_state.py`

- `load_training_state(save_dir, save_name, model, optimizer=None, scheduler=None, regularizer=None, map_location=None)`
- `save_training_state(save_dir, save_name, model, optimizer=None, scheduler=None, regularizer=None, epoch=None)`

### `utils.py`

- `count_model_params(model)`
- `count_tensor_params(tensor, dims=None)`
- `wandb_login(api_key_file='../config/wandb_api_key.txt', key=None)`
- `set_wandb_api_key(api_key_file='../config/wandb_api_key.txt')`
- `get_wandb_api_key(api_key_file='../config/wandb_api_key.txt')`
- `spectrum_2d(signal, n_observations, normalize=True)`
- `validate_scaling_factor(scaling_factor, n_dim, n_layers=None)`
- `compute_rank(tensor)`
- `compute_stable_rank(tensor)`
- `compute_explained_variance(frequency_max, s)`
- `get_project_root()`
