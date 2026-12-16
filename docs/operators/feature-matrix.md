# Feature matrix: sciml-rs against neuraloperator 2.0.0

Read 2026-11-24 (CM0.1) from the source of tag `2.0.0`, commit
`b307030d9b7ee530823d6a05bddb8238ba22a743`, replacing the seed of 2026-11-11. A row is
each public item: a top-level class or function, without a leading underscore, in a
non-test module of `neuralop/`. Options and defaults are in the appendix, extracted from
the signatures with Python's `ast` and checked against the source.

*Source* is the path under `neuralop/` at 2.0.0. *Status*: **have** (output parity shown),
**partial** (exists, parity not shown or options missing), **missing**, **not planned**
(outside proposal §1.2); a parenthetical after a status qualifies it (internal: a helper,
ported with the task that needs it). *Task* is the roadmap task that sets the row; "–" means none yet. The M0 gate (signed off by the author 2026-12-09, `docs/operators/gates/M0.md`): a dataset comes with the first operator that needs it; the base transforms, `spectrum_2d` and the rank utilities are not planned; the "not planned" rows outside proposal §1.2 stay so.
"Exported" means importable from `neuralop` itself or from its subpackage's `__init__.py`
(`neuralop.models`, `neuralop.losses`, `neuralop.training`, `neuralop.data.datasets`); other
items are imported by module path. From `neuralop` itself: `FNO`, `TFNO`, `get_model`,
`Trainer`, `LpLoss`, `H1Loss`, `BurgersEqnLoss`, `ICLoss`, `WeightedSumLoss`, `Aggregator`,
`Relobralo`, `SoftAdapt`, `FourierDiff`, `non_uniform_fd`, `FiniteDiff`. Rows reach **have** as parity is shown (first: CM1.6a, 2026-11-25).

The reference moves to `neuraloperator` main at `a6648ee` (D1 amended by the author
2026-12-11; CM2.0). Until CM2.0g reads the rows against main, they describe 2.0.0, and
"Appendix: neuraloperator main at `a6648ee`" below says, row by row, what main changes
(CM2.0a, 2026-12-14; the full review in `docs/operators/tasks/CM2.0a.md`).

## Models

The registry (`get_model`) holds every subclass of `BaseModel`, by its `name=` or class
name lower-cased: `fno`, `tfno`, `sfno`, `localno`, `uqno`, `fnogno`, `gino`. `UNO` and
`CODANO` subclass `nn.Module` and are not in it.

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `FNO` (exported) | `models/fno.py` | `FNO<R>`, Li et al.'s architecture: linear lifting, ReLU, 1×1 convolution skip, projection through 128 channels, corner weights without bias, `backward` FFT, one-sided padding. 2.0.0's defaults differ: GELU, channel-MLP lifting and projection (ratio 2), a channel MLP per block (expansion 0.5, soft-gating skip), centred `SpectralConv` with bias and `forward` FFT, complex-normal init (since CM1.8c `SpectralInit::NeuralopAuto`, which the `with_neuralop_defaults` preset sets), symmetric padding. Since CM1.3b the block options, since CM1.4 `lifting_channel_ratio`, `projection_channel_ratio` and `positional_embedding`, since CM1.5a `conv_bias`, `separable`, `max_modes`, `tanh_stabilizer`: 2.0.0's whole `FNO` (centred weights converted at load, D5) within D3 in f32 at its defaults (1D Burgers-shaped, 2D Darcy-shaped) and over a sweep (3D; instance and group norm; pre-activation; every skip; ratios; no grid; separable with `max_n_modes`; an odd centred count; the stabiliser; since CM1.5c batch norm (eval, the running statistics) and `fno_skip=None`), ≤ 1.8e-6 (`tests/parity_fno.rs`); f64 `#[ignore]`d, f32-accurate (≤ 1.2e-8). Since CM1.5b `domain_padding`, `resolution_scaling_factor` (per layer, per axis) and `forward`'s `output_shape` (`FNO::forward_with_output_shape`, the tuple form), 1D–3D within D3 in f32, ≤ 1.1e-6; domain padding with scaling only in a one-layer FNO, as 2.0.0 (more panics at `init`, the author's answer of 2026-11-27); CONVENTIONS §3's `padding` is rejected with an output shape; since CM1.5d it combines with `domain_padding` and with scaling (one `(lo, hi)` pad, its cells cropped so it changes no extent). Since CM1.7g `fno_block_precision` (`half`, `mixed`; `FNOConfig::fno_block_precision`) against 2.0.0's cuda output within 2e-4 in f16 (2D defaults, ≤ 5.7e-5; `tests/parity_precision.rs`). Since CM2.1b `factorization` and `rank` (`FNOConfig::factorization`, `rank`: Tucker, CP or TT spectral weights, CM2.1a's layer; checked through the `TFNO` row). Since CM1.9b3 `output_shape` as a per-layer list (`FNO::forward_with_layer_output_shapes`) and `channel_mlp_dropout` (`BlockMlpConfig::dropout`, Burn's dropout after every layer of the block MLPs, the last included, on only on an autodiff device), within D3 in f32 (`fno2d_layer_shapes`, `fno2d_dropout` in eval), and one training step's masks against 2.0.0's (kept entries × 1 / (1 − p) within D3, the dropped fraction within 5σ; `tests/parity_block_parts.rs`). Since CM2.0d main's `conv_bias_kernel` (`FNOConfig::conv_bias_kernel`: the linear skip as a bias-free `"same"` convolution, 1D–3D, even and odd kernels) and `norm_groups` (`FNOConfig::norm_groups`), against main at `a6648ee` within D3 in f32 (≤ 4.6e-7; 3.3e-6 on `fno3d_conv_bias_k3`, whose torch f32 output is itself 2.6e-6 from its f64 one). Missing: `complex_data` (CM2.8, optional); not blocking M1's gate (the author, 2026-12-09); of the factorisation options `fixed_rank_modes`, `decomposition_kwargs`, an integer or tuple `rank`, and separable factorised weights. Since CM2.0c an odd grid extent on a non-last axis, against main (`fno2d_odd_extent`, 3.2e-7; 2.0.0's output is shifted by one bin there), and main's `enforce_hermitian_symmetry=False` on a resized output (`fno3d_scaling`, 6.1e-7); main's default there is a known difference (the appendix). Not representable: an odd centred count under a larger `max_n_modes` (CM1.9b3: 2.0.0 keeps `m − 1` negative frequencies, the corners `m`; `tfno2d_odd`, shown failing). Training parity (CM1.8, 2D Poisson stage 3, s = 64, 500 epochs, 3 seeds, A100): met for the crate's architecture (seed-mean error 4 +1.9 % against 2.0.0's) and for 2.0.0's defaults with 2.0.0's AdamW (−3.4 %); the crate 7–8× slower per epoch on cuda (`docs/operators/results/cm1-8.md`) | partial | CM1.5a–c, CM1.7g, CM1.8, CM2.0d, CM2.1b |
| `TFNO` (exported; `FNO` with `factorization="Tucker"`, `rank=0.1`) | `models/fno.py` | `FNOConfig::with_tfno_defaults` (2.0.0's `FNO` defaults, Tucker, rank 0.1), an `FNO` saved under kind `"fno"` (no registry kind of its own, the author's decision of 2026-12-08); `train_poisson`'s `FNO_PRESET=tfno`. 2.0.0's 2D `TFNO` (Tucker factors converted to corner order at load, D5) within D3 in f32: output 2.9e-7, every parameter's gradient ≤ 1.1e-6 (`tests/parity_tfno.rs`); f64 `#[ignore]`d, f32-accurate (4.3e-9). Since CM1.9b3 under `max_n_modes` (`n_modes=(8, 9)`, `max_n_modes=(9, 12)`: output 6.3e-7, gradients ≤ 1.2e-6; an odd centred count there not representable, the `FNO` row). The `FNO` row's missing options apply | done | CM2.1b |
| `partialclass` (helper: a subclass with new defaults) | `models/fno.py` | – | not planned (Python idiom) | – |
| `SFNO` (exported, only with torch_harmonics; `FNO` with `factorization="dense"`, `conv_module=SphericalConv`) | `models/sfno.py` | – | missing | CM3.2 |
| `UNO` (exported) | `models/uno.py` | – | missing | CM2.2 |
| `LocalNO` (exported, only with torch_harmonics, which it needs through `EquidistantDiscreteContinuousConv2d`) | `models/local_no.py` | – | missing | CM2.3 |
| `UQNO` (exported; wraps a base and a residual model; returns solution and quantile) | `models/uqno.py` | – | missing | CM2.6 |
| `GINO` (exported) | `models/gino.py` | – | missing | CM3.4 |
| `FNOGNO` (exported) | `models/fnogno.py` | – | missing | CM3.4 |
| `CODANO` (exported) | `models/codano.py` | – | missing | CM3.5 |
| `BaseModel` (registry, saves init arguments) | `models/base_model.py` | `Operator` (`models/operator.rs`): config saved as `model_cfg.json` with its `kind` (`OperatorConfig::KIND`, `models/operator.rs` since CM0.8), `init`, `forward`; the name is `<M::Config as OperatorConfig>::KIND` (`Operator::NAME` retired, CM0.7) | have (infrastructure, no output to compare) | CM0.3, CM0.4, CM0.7 |
| `get_model` (exported), `available_models` | `models/base_model.py` | `ModelConfig::from_json` (by `kind`, absent meaning the FNO; `models/registry.rs`) and `RunDir::model_config::<C>()`; `KINDS`; no model built by name (`Model<R>` removed in CM0.8 until a second kind needs it) | have (infrastructure, no output to compare) | CM0.4, CM0.8 |

## Layers: spectral convolutions

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `SpectralConv` (legacy: corner weights, `fft_norm="backward"`, `incremental_n_modes`, `joint_factorization`), `SpectralConv1d`, `SpectralConv2d`, `SpectralConv3d`, `SubConv`, `get_contract_fun` | `layers/legacy_spectral_convolution.py` | `SpectralConv<R>`: corner weights, `backward`, dense only, no bias, Li et al.'s uniform init (`SpectralInit` also offers normal and symmetric uniform). The dense layer (plus a test-only bias) matches 2.0.0's generic legacy `SpectralConv` in 1D–3D within D3 in f32 (CM1.1, `tests/parity_legacy_spectral_conv.rs`); missing: bias, `incremental_n_modes`, `joint_factorization`, factorised and separable weights, `resolution_scaling_factor`; the `SpectralConv1d/2d/3d` subclasses not fixtured | partial | CM1.1 |
| `SpectralConv` (centred weights after `fftshift`, `fft_norm="forward"`, `max_n_modes`, separable, dense / Tucker / CP / TT, bias, `init_std="auto"` = √(2 / (in + out)), complex normal), `get_contract_fun` | `layers/spectral_convolution.py` | `SpectralConv<R>` with the centred weights converted to corners at load (D5; `fft_norm` needs no conversion): dense and separable (`new_separable`), `n_modes` below `max_n_modes` (`with_modes`), even and odd counts, 2D and 3D, plus a test-only bias, within D3 in f32 (CM1.2, `tests/parity_spectral_conv.rs`). Since CM2.0c odd grid extents on a non-last axis within D3 of main in f32, 2D, 3D and Tucker with its gradients (≤ 3.7e-7, gradients ≤ 6.6e-7; 2.0.0's output is shifted by one bin there, fixed at main by #688). Not representable: an odd centred count under a larger `max_n_modes` (CM1.9b3, through the `FNO` row), `complex_data`. Missing: bias in the layer (the FNO has it since CM1.5a, `FNOConfig::conv_bias`). Since CM2.1a factorised weights, Tucker, CP and TT (`SpectralConv::new_factorized`, `from_factorized`; `FactorizedWeight`, its factors' mode rows in corner order, converted from 2.0.0's centred ones at load, D5; tensorly's rank rule for a float `rank`, exact on a table of 36; tltorch's draw): output and every factor's gradient within D3 in f32 (≤ 6.6e-7 and ≤ 1.1e-6, `tests/parity_factorized.rs`), 2D and 3D, odd counts, `n_modes` below `max_n_modes`; both `implementation`s by one path (reconstruct, then the dense contraction; signed off 2026-12-08). Missing: separable factorised weights, `fixed_rank_modes`, `decomposition_kwargs`, an integer or tuple `rank`. Since CM1.7g half and mixed precision (`BlockPrecision`, `with_precision`; f16, the FFTs in f32 around f16 rounding), 1D against 2.0.0's cuda output within 2e-3 (≤ 9.6e-4, `tests/parity_precision.rs`). Since CM1.5b the output size (`resolution_scaling_factor`, `output_shape`) as `SpectralConv::forward_to`, shown through the `FNO`. Since CM1.8c `init_std="auto"` as `SpectralInit::NeuralopAuto` (each part N(0, 1/(I+O)), moments tested in `tests/spectral_init.rs`; a float `init_std` missing), set by `FNOConfig::with_neuralop_defaults` | partial | CM1.2, CM2.1a, CM1.8c |
| `BaseSpectralConv` (base class) | `layers/base_spectral_conv.py` | – | missing (internal) | CM1.2 |
| `einsum_complexhalf`, `einsum_complexhalf_two_input` (half-precision complex einsum) | `layers/einsum_utils.py` | `SpectralConv`'s contraction in f16 by the same four real products (CM1.7g; not exposed) | have (internal) | CM1.7g |
| `SphericalConv`, `SHT`, `get_contract_fun` | `layers/spherical_convolution.py` | – | missing | CM3.1, CM3.2 |

## Layers: FNO block parts

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `FNOBlocks` (norm `None`, `instance_norm`, `group_norm`, `batch_norm`, `ada_in`; `fno_block_precision` `full`, `half`, `mixed`; `stabilizer` `None` or `tanh`; preactivation; `complex_data`), `SubModule` | `layers/fno_block.py` | `FNO`'s Fourier layers (`FNO::fourier_layers`) with `FNOConfig`'s block options: activation (optimisers CO1.1's `Activation`, widened in CM1.3b: ReLU, GELU, tanh, sigmoid, SiLU, leaky ReLU, SELU, Mish, hard swish, softsign; each against torch), FNO skip, channel MLP (expansion, skip), norm (`layers::norm::NormKind`: instance, group, AdaIN; batch since CM1.5c), pre-activation; every option absent is the original block (ReLU, 1×1 convolution with bias). Matches `FNOBlocks` with the legacy convolution (bias off) within D3 in f32, post- and pre-activation, for each norm, 1D–3D (CM1.3b, `tests/parity_fno_blocks.rs`). Since CM1.5a the convolution's bias and the `tanh` stabiliser, with the centred convolution, within D3 in the whole `FNO` (`tests/parity_fno.rs`); since CM1.5c `batch_norm` (eval) and `fno_skip=None` (`SkipKind::Disabled`) there too. Since CM1.7g `fno_block_precision` (`half`, `mixed`) in the whole `FNO` (`tests/parity_precision.rs`). Since CM2.0d main's `conv_bias_kernel` and `norm_groups` there too. Since CM2.2b one block of its own, `fno::FNOBlock` (`FNOConfig::init_block`), with different widths in and out onto given extents, within D3 of main (`fno_block_widths_*`, ≤ 5.6e-7). Difference: a pre-activation block's first norm has the input's width (main's has the output's, so its group and batch norms fail when the two differ). Missing: `complex_data`, `SubModule` | partial | CM1.3b, CM1.5a, CM1.5c, CM1.7g, CM2.0d, CM2.2b |
| `ChannelMLP`, `LinearChannelMLP` | `layers/channel_mlp.py` | `layers::channel_mlp::ChannelMlp` (any rank, the crate's `Activation` since CM1.9b2 (ten functions; Burn's PReLU and other slopes are out), default GELU) matches `ChannelMLP` within D3 in f32 and f64, 1D and 3D (`tests/parity_block_parts{,_f64}.rs`); missing: dropout (default 0; CM1.9b), `LinearChannelMLP` | partial | CM1.3a |
| `skip_connection` (`identity`, `linear`, `soft-gating`, `None`), `SoftGating`, `Flattened1dConv` | `layers/skip_connections.py` | `layers::skip::{SkipKind, Skip<R>}`: identity, linear (bias-free 1×1) and soft gating match 2.0.0 within D3 in f32 and f64 (linear 3D, soft gating 2D); `None` is `SkipKind::Disabled`, which builds no skip (CM1.5c); main's `conv_bias_kernel` in the block is `Skip::local` (CM2.0d); soft gating's bias (set by no 2.0.0 caller) left out | have | CM1.3a, CM1.5c, CM2.0d |
| `InstanceNorm`, `BatchNorm`, `AdaIN` (group norm is torch's `nn.GroupNorm`) | `layers/normalization_layers.py` | `InstanceNorm`: Burn's, `affine = false` (1D); group norm: Burn's `GroupNorm` with one group (3D), or more by `NormKind::init_grouped` (2D, through the `FNO`; CM2.0d); `AdaIN`: `layers::norm::AdaIn`, the embedding a `forward` argument (2D); each within D3 in f32 and f64. `BatchNorm`: Burn's `BatchNorm` (`NormKind::Batch`, any rank; 2.0.0 flattens four or more spatial axes, the same map), within D3 in f32 in eval inside the `FNO` (CM1.5c); in training Burn updates the running variance with the biased batch variance, torch with the unbiased. Missing: AdaIN's custom `mlp` | partial | CM1.3a, CM1.5c, CM2.0d |
| `GridEmbeddingND` (FNO's default `positional_embedding="grid"`), `GridEmbedding2D`, `regular_grid_nd`, `regular_grid_2d`, `Embedding` (abstract base) | `layers/embeddings.py` | `layers::embedding::GridEmbeddingNd` (any rank, any boundaries; `grid` builds the channels for any channel axis), and in the FNO `FNOConfig::positional_embedding` (`GridNd`, or `Disabled` for `None`; absent, CONVENTIONS §2's grid stays): within D3 in f32, alone and in an `FNO` (`tests/parity_embeddings.rs`); f64 `#[ignore]`d, 2.0.0's grid is f32 (≤ 2.4e-8). `GridEmbedding2D` is the ND layer at D = 2; `Embedding` has no counterpart (no trait needed yet) | have | CM1.4 |
| `SinusoidalEmbedding` (`transformer` or `nerf`), `RotaryEmbedding2D`, `rotate_half`, `apply_rotary_pos_emb` | `layers/embeddings.py` | `layers::embedding::{SinusoidalEmbedding, SinusoidalKind, RotaryEmbedding2d, rotate_half, apply_rotary_pos_emb, apply_2d_rotary_pos_emb}`, standalone (2.0.0 uses them in GNO, GINO, CODANO, not the FNO): within D3 in f32 (≤ 7.8e-7); f64 `#[ignore]`d, 2.0.0's frequencies are f32 (≤ 1.6e-6). Missing: the unbatched `[N, C]` input | have | CM1.4 |
| `DomainPadding` (symmetric, fraction of the resolution) | `layers/padding.py` | `FNOConfig::domain_padding` (CM1.5b): a fraction per axis, `round(f · s)` zeros on both ends, cropped at the scaled size; within D3 through the `FNO`, 1D–3D, with one scaled layer (`tests/parity_fno.rs`). Beside it CONVENTIONS §3's one-sided `FNOConfig::padding`, since CM1.5d also together (`round(f · s)` before, `round(f · s) + p` after) | have | CM1.5b, CM1.5d |
| `resample`, `iterative_resample` (`resample`: linear in 1D, bicubic in 2D, Fourier for 3 or more axes; `iterative_resample` Fourier) | `layers/resample.py` | `layers::resample::resample` (CM1.5b): the three methods, to an output shape, within D3 through the `FNO`'s skips (1D–3D scaling fixtures). Not planned (the author, 2026-12-16): a `res_scale` on a subset of axes, which no model at main uses, and `iterative_resample`, which nothing at main calls | partial | CM1.5b, CM2.2b |
| `ComplexValued`, `apply_complex`, `CGELU`, `ctanh` (`complex_data`) | `layers/complex.py` | – | missing | CM2.8 (optional; M1 gate) |

## Layers: other operators' parts

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `FourierContinuation` (base), `FCLegendre`, `FCGram` (precomputed matrices in `layers/fcgram_matrices/`) | `layers/fourier_continuation.py` | `layers::fourier_continuation::FourierContinuation` (CM2.4a): `legendre(d, n)`, `gram(d, n)` (2.0.0's matrices for d = 2–8, 50 points, vendored), `gram_from_matrices` (2.0.0's `matrices_path`), `extension_matrix`, `extend` along listed axes, `restrict`; parity f32 ≤ 3.3e-7, f64 Gram ≤ 1.5e-16, Legendre f64 3.2e-12 against 2.0.0 (its `pinv`; ours within 5.9e-16 of exact arithmetic). Missing: `rcond` (no effect while cond(X) < 1e15; 8.2e6 at d = 8), 2.0.0's integer `dim` (list the axes) | have | CM2.4a |
| `FiniteDifferenceConvolution` | `layers/differential_conv.py` | – | missing | CM2.3 |
| `DiscreteContinuousConv` (base), `DiscreteContinuousConv2d`, `DiscreteContinuousConvTranspose2d`, `EquidistantDiscreteContinuousConv2d`, `EquidistantDiscreteContinuousConvTranspose2d` | `layers/discrete_continuous_convolution.py` | – | missing | CM2.3 |
| `LocalNOBlocks` | `layers/local_no_block.py` | – | missing | CM2.3 |
| `spectral_projection_divergence_free` | `layers/spectral_projection.py` | – | missing | CM2.7 |
| `GNOBlock` | `layers/gno_block.py` | – | missing | CM3.3 |
| `bump_cutoff`, `half_cos_cutoff`, `quadr_cutoff`, `quartic_cutoff`, `octic_cutoff`, `dispatch_weighting_fn` | `layers/gno_weighting_functions.py` | – | missing | CM3.3 |
| `IntegralTransform` | `layers/integral_transform.py` | – | missing | CM3.3 |
| `NeighborSearch`, `native_neighbor_search` (open3d optional) | `layers/neighbor_search.py` | – | missing | CM3.3 |
| `segment_csr` (torch_scatter optional) | `layers/segment_csr.py` | – | missing | CM3.3 |
| `AttentionKernelIntegral` | `layers/attention_kernel_integral.py` | – | missing | CM3.5 |
| `CODALayer` | `layers/coda_layer.py` | – | missing | CM3.5 |

## Losses

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `LpLoss` (exported; `d`, `p`, `measure`, quadrature weights, `reduction` `sum` or `mean`, `abs`, `rel`) | `losses/data_losses.py` | `LpLoss`: `abs` (fixed uniform-mesh weight Π h_a^(1/p), h_a = 1/(s_a − 1)) and `rel`, integer p, `Reduction` `Mean`, `Sum`, `None`; no `measure` option or `quadrature` argument (CONVENTIONS §11). `rel` matches 2.0.0's `LpLoss.rel` up to 2.0.0's eps of 1e-8 in the denominator (6e-10 to 1.9e-9 in f64, CM1.6a); `abs` keeps §11's weight | partial | CM1.6a |
| `H1Loss` (exported), `HdivLoss`, `PointwiseQuantileLoss`, `MSELoss` | `losses/data_losses.py` | `SobolevLoss<D>` (`h1`, `hdiv`; `measure`, periodicity, `reduction` `Sum`/`Mean`/`None`, `eps`, `rel`, `abs`), `PointwiseQuantileLoss`, `mse_loss`; parity ≤ 1.7e-7 (f32), ≤ 6e-16 (f64). Not ported: the per-call `quadrature` (equal to `measure = quadrature · s`), `take_root=False`, `MSELoss`'s `dim` | have | CM1.6a |
| `WeightedSumLoss` (exported), `FieldwiseAggregatorLoss` (exported), `Aggregator` (exported), `SoftAdapt` (exported), `Relobralo` (exported) | `losses/meta_losses.py` | `meta_losses::{WeightedSumLoss, FieldwiseAggregatorLoss, SoftAdapt, Relobralo}` over `LossFn<R>` closures; `Aggregator` is their shared per-loss weighting (`weights` by position); Relobralo's ρ from a seeded `ChaCha8Rng`, or replayed (`forward_with_rho`); parity per step (aggregate, weights, gradient) ≤ 2.0e-7 (f32), ≤ 2.0e-16 (f64). Fieldwise: a field is a channel range on one axis, prediction and target sliced alike (2.0.0 reshapes the prediction only; they agree on its one-channel `(N, C)` use); `field_losses` for 2.0.0's `logging` | have | CM1.6b |
| `FiniteDiff` (exported), `central_diff_1d`, `central_diff_2d`, `central_diff_3d` | `losses/differentiation.py` | `FiniteDiff<D>`: `partial` (orders 1, 2; periodic or one-sided), `dx`/`dy`/`dz`, `partial_sum`, `laplacian`, `gradient`, `divergence`, `curl_2d`, `curl_3d`, any D; the deprecated `central_diff_*` are `partial` per axis; the 1D gradient keeps its component axis; parity as `H1Loss` | have | CM1.6a |
| `FourierDiff` (exported; optional Fourier continuation) | `losses/differentiation.py` | `FourierDiff<D>` (`l`, 2.0.0's `L`): `partial` any order, `dx`/`dy`/`dz`, `laplacian`, `gradient`, `divergence`, `curl_2d`, `curl_3d` (via `GridDiff`), any D (CM1.6c); since CM2.4b `fc` (2.0.0's `use_fc`, `fc_degree`, `fc_n_additional_pts`: a `FourierContinuation`), `low_pass_filter_ratio` (2.0.0's filter as written, x and y cutoffs exchanged), `derivative` (mixed orders), `derivatives` (`compute_multiple_derivatives`), 1D–3D as 2.0.0. Parity f32 ≤ 1.0e-6 without continuation, ≤ 9.5e-4 with it (bound 2e-3, signed off); f64 `#[ignore]`d (1.5e-7, Flex's f32 twiddles). Departure: with `FCGram` and an odd count the domain is scaled by the points added (2.0.0: the requested count) | have | CM1.6c, CM2.4b |
| `non_uniform_fd` (exported), `get_non_uniform_fd_weights` | `losses/differentiation.py` | `non_uniform_fd::NonUniformFd`: `derivatives` (2.0.0's `non_uniform_fd`), `stencils` (its `get_non_uniform_fd_weights`, host f64), `Stencils::apply`; parity f32 ≤ 6.3e-7, f64 ≤ 1.2e-15 (the ridge case 6.4e-11, within its signed-off 1e-9); missing: gelsy's pseudo-inverse solution for a rank-deficient stencil (panics) | have | CM1.6c |
| `BurgersEqnLoss` (exported), `ICLoss` (exported), `PoissonInteriorLoss`, `PoissonBoundaryLoss`, `PoissonEqnLoss` | `losses/equation_losses.py` | `equation_losses::{BurgersEqnLoss, ic_loss, nonlinear_poisson_lhs, poisson_interior_loss, poisson_boundary_loss, PoissonEqnLoss}` with `pointwise::mean_squared_error` (`F.mse_loss`); derivatives from a `GridDiff` (`FiniteDiff`, or `MatrixDiff`: Chebyshev on the CGL grid, a second path 2.0.0 lacks); `PoissonEqnLoss::grid` on a grid (2.0.0's `finite_difference` method is `NotImplementedError`). The point-list Poisson losses take the interior derivatives as arguments: 2.0.0's `autograd` method is not ported (CM3.4). `out_sub_level` fixed at 1. `ic_loss` is main's `ICLoss` (#683, CM2.0f): every channel at the first time, against the label, any number of spatial axes. Parity ≤ 6.9e-8 (f32), ≤ 5.3e-16 (f64) | partial | CM2.5, CM2.0f, CM3.4 |

## Training

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `Trainer` (exported; `train` with optimizer, scheduler, regularizer, training and eval losses, `save_every`, `save_best`, `resume_from_dir`, `max_autoregressive_steps`; `mixed_precision`, `eval_interval`, `use_distributed`, `wandb_log`) | `training/trainer.py` | `train`, `training_loop`, `EpochObserver`: Adam with a cosine schedule, or Gauss–Newton / Hybrid (`OptimizerConfig`), per-epoch evaluation, checkpoints every 25 epochs and resume, MLflow logging, data-parallel multi-GPU; generic over any `GridOperator` since CM0.3 (`train`, `build_components`, `train_components`; the FNO wrappers retired in CM0.6); since CM1.7h `mixed_precision` (`TrainingConfig::mixed_precision`: the training forward in f16 on f32 master weights, an optional static loss scale, evaluation in f32 as 2.0.0's) | partial | CM0.3, CM0.6, CM1.7h |
| `save_training_state`, `load_training_state` (exported) | `training/training_state.py` | `RunDir::save_checkpoint`, `checkpoint`; any operator's since CM0.3 (`checkpoint_of`, `OperatorCheckpoint`) | partial | CM0.3 |
| `IncrementalFNOTrainer` (exported; incremental modes by gradient or loss gap) | `training/incremental.py` | `training::incremental::IncrementalModes` (`loss_gap`, `grad_explained`, `step` (since CM1.7f; CM1.7c's `step_fno`) through `Operator`'s hooks), `IncrementalAlgorithm`: 2.0.0's schedule exactly on fixed losses and weights, the ratios within D3 (`tests/parity_incremental.rs`), its quirks kept (layer 0 only, the weight not the gradient, the 1D halving). A separable layer panics in the gradient criterion. Since CM1.7f in `training_loop` (`TrainingConfig::incremental`, `IncrementalModesConfig`): after each epoch on `train_l2` (2.0.0's `avg_loss`) and layer 0's weight, before the evaluation; checkpointed and resumed bit for bit; on the plain optimiser path, one device; the examples' `INCREMENTAL*` variables. Since CM1.9b3 `TrainingConfig::validate` rejects a schedule that can set an odd count below `max_n_modes` on a non-last axis (`IncrementalModes::check_representable`; the `FNO` row's limit), so in 2D and above a run grows at most one step, to an odd maximum | have | CM1.7c, CM1.7f, CM1.9b3 |
| `MultigridPatching2D`, `make_patches` | `training/patching.py` | `data::transforms::patching::{MultigridPatching2D, make_patches}`, channels-last (CONVENTIONS §1): `patch`, `unpatch`, `stitch`; bit for bit as 2.0.0 in f32 and f64 (`tests/parity_patching*.rs`). Departures: one device (no `use_distributed`); `levels = 0` the identity (2.0.0's `unpatch` raises); each axis unpadded by its own margin (2.0.0 returns an empty tensor when one margin is 0 and the other not); a level whose windows do not number 2^levels panics (torch raises, or folds the extra windows into the channels when the sizes divide); a margin wider than the extent wraps (torch raises); `make_patches` 2D only | have | CM1.7d |
| `AdamW` (exported; `correct_bias`, GaLore options) | `training/adamw.py` | `optim::adamw::NeuralopAdamW` (`NeuralopAdamWConfig`: β, ε 1e-6, `weight_decay`, `correct_bias`, 2.0.0's defaults), the trainer's `OptimizerConfig::NeuralopAdamW`: real parameters within D3 of 2.0.0 over 5 steps (f32 ≤ 5.1e-8, f64 ≤ 8.8e-17; `tests/parity_adamw*.rs`). Departure: a complex weight is two real parameters here, each with its own second moment (2.0.0 on `view_as_real`); 2.0.0 shares \|g\|² between the parts (rel. max 0.4 % after 1 step, 1.3 % after 5, 5.7 % without `correct_bias`; per part signed off 2026-12-02, flagged for CM1.8). GaLore (CM1.7b): `NeuralopAdamWConfig::galore`, an `AdamWGaLoreConfig` with 2.0.0's `galore_params` (Burn path substrings, a second parameter group), `galore_rank`, `galore_update_proj_gap` (50), `galore_scale`, and the opt-in `refresh`; within D3 of 2.0.0 over 5 steps (`tests/parity_adamw_galore*.rs`: f32 ≤ 1.2e-7, the matrix case 8.3e-6 (metal 1.3e-5) against 2.0.0's f64 run, bounded by 2.0.0's own f32 run's 1.4e-5 (D3 unreachable there in f32; this bound signed off 2026-12-03); f64 ≤ 2.5e-14). Departure: a complex weight's parts each get a real projector; 2.0.0 projects the complex weight as one complex tensor (rel. max 0.8 % after 1 step, 1.6 % after 5, about the whole move; per part signed off 2026-12-03, 2.0.0's complex projector its own task). Main's refresh, `warm_restart` and sweep cap as options (the main appendix's row, CM2.0e). Not offered: `activation_checkpoint` (no effect on the output) | have | CM1.7a, CM1.7b, CM2.0e |
| `TensorGaLoreProjector` | `training/tensor_galore_projector.py` | `optim::galore::TensorGaLoreProjector`, real tensors (parity ≤ 5.1e-6 f32, ≤ 3.3e-15 f64) and `ComplexTensor`s (≤ 7.1e-6 f32 against 2.0.0, ≤ 1.5e-14 f64 against tensorly; up to phase where an unfolding is tall, 2.0.0's phases being ill-conditioned there); f64 complex, which 2.0.0 rejects, works; an opt-in refresh of the factors every `update_proj_gap` steps (`TensorGaLoreConfig::refresh`, off by default as 2.0.0, which never refreshes; a config field since CM1.7b); main's `warm_restart` and `tucker_n_iter_max` as options (CM2.0e); used by `NeuralopAdamW` for real parameters (the `AdamW` row, CM1.7b) | have | CM3.6a, CM3.6b, CM3.6c, CM1.7b, CM2.0e |
| `setup` (exported; distributed and seeds from a config), `increase_l2_fetch_granularity` | `training/torch_setup.py` | multi-GPU data parallel (2D Phase 9 T2) | partial | – |
| Mixed precision (`Trainer(mixed_precision=True)`, `fno_block_precision`) | `training/trainer.py`, `layers/fno_block.py` | `fno_block_precision` since CM1.7g: `FNOConfig::fno_block_precision` (`BlockPrecision::{Half, Mixed}`, f16), 2.0.0's cuda output within 2e-3 for the layer (≤ 9.6e-4) and 2e-4 for the FNO (≤ 5.7e-5). `Trainer(mixed_precision=True)` since CM1.7h: `TrainingConfig::mixed_precision` (`MixedPrecisionConfig`), torch's autocast replaced by an f16 copy of the model per batch (`half_forward_model`; Burn has no autocast), the loss and the optimiser in f32, an optional static loss scale (`None` by default; 2.0.0 has no `GradScaler`); per-epoch losses within 6e-3 of f32's (`trainer/tests/mixed_precision.rs`, measured 5.6e-3 on Flex at CM1.9c's fixed init; random inits reached 8.0e-3). Plain optimiser path, one device; batch norm rejected (its buffers); no dynamic scaler, no bf16. Poisson on cuda (A100, 5 epochs): within 4.4e-3 of f32 per epoch, and no faster at s = 64 (41.2 and 38.8 s/epoch against 38.96; the step is not arithmetic-bound there). (CM1.7e's spike, `spikes/half/REPORT.md`: Burn's f16 and bf16 work on Flex, Metal and cuda with the FFTs in f32.) | have | CM1.7e, CM1.7g, CM1.7h, CM1.9c |

## Data: datasets

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `DarcyDataset` (exported), `load_darcy_flow_small` (exported), `load_darcy_pt` (`.pt` files from Zenodo record 12784353) | `data/datasets/darcy.py` | Darcy loader for Li et al.'s `.mat` files: same problem, different files | partial | – (with the first operator that needs it; M0 gate) |
| `Burgers1dTimeDataset` (exported; space-time), `Burgers1dTimeDataProcessor`, `load_mini_burgers_1dtime` (exported) | `data/datasets/burgers.py` | Burgers loader for Li et al.'s `.mat` files: u(·, 0) → u(·, 1), a different task | missing | – (with the first operator that needs it; M0 gate) |
| `NavierStokesDataset` (exported), `load_navier_stokes_pt` (exported) | `data/datasets/navier_stokes.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `NonlinearPoissonDataset`, `load_nonlinear_poisson_pt`, `PoissonGINODataProcessor`, `generate_latent_queries`, `generate_output_queries`, `source` | `data/datasets/nonlinear_poisson.py` | – (the crate's Poisson is linear, on a Chebyshev grid) | missing | – (with the first operator that needs it; M0 gate) |
| `SphericalSWEDataset`, `load_spherical_swe` (exported with torch_harmonics) | `data/datasets/spherical_swe.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `CarCFDDataset` (exported), `load_mini_car` (exported), `MeshDataModule` (exported) | `data/datasets/car_cfd_dataset.py`, `data/datasets/mesh_datamodule.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `TheWellDataset`, `ActiveMatterDataset`, `MHD64Dataset` (exported with the_well) | `data/datasets/the_well_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `PTDataset` (exported) | `data/datasets/pt_dataset.py` | – (`.mat` and `.npz` readers) | missing | – (with the first operator that needs it; M0 gate) |
| `H5pyDataset` | `data/datasets/hdf5_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `ZarrDataset` | `data/datasets/zarr_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `TensorDataset`, `GeneralTensorDataset` | `data/datasets/tensor_dataset.py` | `OperatorDataset` | partial | – (with the first operator that needs it; M0 gate) |
| `DictDataset` (exported) | `data/datasets/dict_dataset.py` | – | missing | – (with the first operator that needs it; M0 gate) |
| `download_from_url`, `download_from_zenodo_record`, `calculate_md5`, `check_md5`, `check_integrity` | `data/datasets/web_utils.py` | – | not planned | – |

## Data: transforms

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `UnitGaussianNormalizer` (`eps=1e-07`, `dim`, `mask`), `Normalizer`, `DictUnitGaussianNormalizer` | `data/transforms/normalizers.py` | `UnitGaussianNormalizer` (CONVENTIONS §10), default eps 1e-5 against 2.0.0's 1e-7 | partial | – |
| `DataProcessor` (base), `DefaultDataProcessor` (normalise in, decode out) | `data/transforms/data_processors.py` | `Normalizers`, `FlatDecoder` (loader-internal `normalize_split_pair`) | partial | – |
| `IncrementalDataProcessor` (incremental resolution) | `data/transforms/data_processors.py` | `training::incremental::IncrementalResolution` (`step`, `rate`, `resolution`, `regularize`, `preprocess`): 2.0.0's schedule exactly, the subsampled tensors bit for bit (`tests/parity_incremental.rs`). No normalisers (the crate normalises at load, CONVENTIONS §10; the pointwise target decoder is subsampled with the batch). Since CM1.7f in `training_loop` (`IncrementalResolutionConfig`: every spatial axis, training batches only), training at a rate equal to training on the data subsampled by hand, bit for bit; checkpointed and resumed | partial | CM1.7c, CM1.7f |
| `MGPatchingDataProcessor` | `data/transforms/data_processors.py` | `data::transforms::patching::MGPatchingDataProcessor`: `preprocess`, `postprocess` (2.0.0's `training` flag as `evaluation`), `forward` with the model as a closure; bit for bit as 2.0.0 (`tests/parity_patching*.rs`). Not offered: the normalisers (the crate normalises at load, CONVENTIONS §10) and `device`; not wired into the trainer | partial | CM1.7d |
| `Transform`, `CompositeTransform`, `DictTransform` | `data/transforms/base_transforms.py` | – | not planned (M0 gate) | – |
| `MGPatchingTransform`, `RandomMGPatch`, `MGPTensorDataset` | `data/transforms/patching_transforms.py` | – | missing | CM1.7 |
| `TheWellDataProcessor` | `data/transforms/the_well_data_processors.py` | – | missing | – (with The Well dataset; M0 gate) |

## Model parallelism and utilities

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `mpu.comm` (`init`, world, rank and group queries, `disable_logging`) | `mpu/comm.py` | – (data parallel only) | not planned | – |
| `mpu.helpers` (`pad_helper`, `truncate_helper`, `split_tensor_along_dim`, `get_memory_format`) | `mpu/helpers.py` | – | not planned | – |
| `mpu.mappings` (copy, reduce, scatter, gather across the model-parallel group) | `mpu/mappings.py` | – | not planned | – |
| `count_model_params`, `count_tensor_params` | `utils.py` | Burn's `Module::num_params`, recorded in `costs.json` | partial | – |
| `spectrum_2d` | `utils.py` | – | not planned (M0 gate) | – |
| `validate_scaling_factor` (internal) | `utils.py` | – (`FNOConfig::resolution_scaling_factor` takes its normalised form, per layer and axis) | not needed (internal) | CM1.5b |
| `compute_rank`, `compute_stable_rank`, `compute_explained_variance` | `utils.py` | POD energy (`metrics::pod`, behind `datagen`: `cumulative_energy`, `energy_rank_of`), a different method | partial (the rest not planned; M0 gate) | – |
| `wandb_login`, `set_wandb_api_key`, `get_wandb_api_key`, `get_project_root` | `utils.py` | MLflow export and live logging instead | not planned | – |

## Appendix: neuraloperator main at `a6648ee`

Read 2026-12-14 (CM2.0a) from `git diff 2.0.0 a6648ee -- neuralop/` (70 commits in the range, 38 touching `neuralop/`; the last
"Conditioning Refactored (#739)", 2026-10-17; no release since, and main's `__version__`
still reads 2.0.0). *Main* is the class of the change: **output** (an output we match
changes), **option** (new, its default 2.0.0's behaviour), **item** (new), **internal**
(none of our outputs changes). Rows not listed are unchanged at main, or changed only in
docstrings and dead code.

### Changes to existing rows

| Row | Main | Change | Task |
| --- | --- | --- | --- |
| `SpectralConv` (centred) | output | `ifftshift` after the contraction (#688): 2.0.0's one-bin shift on an odd grid extent on a non-last axis is fixed, so the crate's corners, which never had the shift, give main's output: within D3 in f32, 2D, 3D, Tucker and the preset FNO (`*_odd_extent`, ≤ 3.7e-7; CM2.0c). The "not representable" of CM1.2 is gone; the odd centred count under `max_n_modes` (CM1.9b3) stays | CM2.0c |
| `SpectralConv` (centred), `FNO` | output | `enforce_hermitian_symmetry=True` (#702): the inverse as `ifftn`, the imaginary parts of the 0th and last stored bins zeroed (the last when the output's last extent is even), `irfft`. Bit for bit 2.0.0's `irfftn` on the CPU when the output keeps the input's extents (torch 2.9.0, f32 and f64, 1D–3D) under `fft_norm="forward"`, the default; under `"backward"` the two-step scaling rounds differently, in f32 at both versions as `out_fft` is `cfloat` whatever the input (`spectral_conv2d_backward` 1.4e-7 in f32, 1.1e-7 in its f64 file; CM2.0b's finding 1); on a resized output whose kept modes fill the last axis it zeroes an ordinary bin (`fno3d_scaling_hermitian`, 0.437 on its layer 0; `resolution_scaling_factor`, `output_shape`); `False` is 2.0.0's. The crate keeps its inverse, the resized case a known difference against main's default (the author, 2026-12-14): `fno3d_scaling`'s output within D3 of main with the option off (6.1e-7), 5.6e-3 from its default (`fno3d_scaling_hermitian`, a test that it exceeds D3; CM2.0c) | CM2.0c |
| `SpectralConv` (centred) | internal | `rank` default 1.0 (was 0.5; the FNO and every fixture pass it); `_modulate_modes` hook (identity) | – |
| `FNOBlocks` | option | `conv_bias_kernel` (1: the linear skip; k > 1: a bias-free `"same"` convolution, 1D–3D, only with `fno_skip="linear"`), `norm_groups` (1). Done: `FNOConfig::{conv_bias_kernel, norm_groups}`, `None` 1 | CM2.0d |
| `FNO`, `TFNO` | option | `norm_groups`, `conv_bias_kernel` (done, as the row above), `enforce_hermitian_symmetry` (the Hermitian row; CM2.0c); `block_factory` (internal) | CM2.0c, CM2.0d |
| `FNO` | output | the linear lifting removed: `lifting_channel_ratio=0` builds a 0-channel layer and fails in torch; fixtures `fno_lift_project2d_linear`, `fno1d_group_skips` not producible at main, kept as frozen 2.0.0 fixtures (the author, 2026-12-14) | CM2.0b |
| `FNO` (`with_neuralop_defaults`) | – | the preset follows main (the author, 2026-12-14); main's default FNO gives 2.0.0's outputs except in two cases: an odd grid extent on a non-last axis (the first row; the crate never had 2.0.0's shift, so it already gives main's output, confirmed by `fno2d_odd_extent` in CM2.0c), and a resized output whose kept modes fill the last axis (the Hermitian row), where the crate keeps its inverse. The preset changes no output (the author, 2026-12-14) | CM2.0b, CM2.0c |
| `BurgersEqnLoss`, `ICLoss`, … | output | `ICLoss(y_pred, y)`: every channel at the first time, against the label (#683); 2.0.0's `ICLoss(y_pred, x)` took the first channel against the input. Through the `Trainer` (`training_loss(out, **sample)`) the target changes even with one channel; only a positional one-channel call, the fixture's `ICLoss()(u, x)`, is unchanged. Both any spatial rank. `ic_loss` follows main (the author, 2026-12-14): the second argument is the label, every channel, any spatial rank; `ic_loss2d_{f32,f64}` (3 channels, 2D) 0 and 4.3e-16 from main | CM2.0f (done) |
| `FourierDiff` | internal | `use_fc` case-insensitive, an unknown value an error (the crate's is an enum) | – |
| `AdamW`, `TensorGaLoreProjector` | output | `tensor_galore_projector.py` removed; `AdamW` uses `tensorgrad.TensorGRaDProjector` (#730): factors recomputed every `update_proj_gap` steps (2.0.0 once), `tucker_n_iter_max=10` passed (2.0.0 tensorly's 100), `warm_restart` effective and on by `AdamW`'s default; `generate_adamw.py`'s fixtures (5 steps, gap 50) unchanged bit for bit at main (CM2.0b, `structured` moved to `fixtures.py`); `generate_galore.py` imports the removed module and its `low2` (at `iter == gap`) is refreshed at main, so its fixtures would change; they stay frozen at 2.0.0, main's refresh has its own (`generate_galore_main.py`, CM2.0e). Main's behaviour as option values, the defaults 2.0.0's (the author, 2026-12-14): `refresh`, `warm_restart: Some(true)`, `tucker_n_iter_max: Some(10)` on `AdamWGaLoreConfig` and `TensorGaLoreConfig`; the projector within D3 of main over two refreshes, warm and fresh (f32 ≤ 4.5e-6, f64 ≤ 1.2e-14; complex f32 ≤ 6.9e-6, f64 ≤ 7.4e-14 against main with its `cfloat` cast lifted, main failing on `cdouble`), `NeuralopAdamW` over three gaps (f32 ≤ 1.2e-7, f64 ≤ 1.5e-13; a complex weight by parts, as CM1.7b) | CM2.0b, CM2.0e |
| `PTDataset` | option, its default changed | `dtype=None` keeps the saved dtype (2.0.0 cast `x` to f32); `DarcyDataset` keeps f32; not matched by the crate | – |
| `UNO` | option | `integral_operator` now reaches the blocks (2.0.0 ignored it); `norm_groups`, `enforce_hermitian_symmetry` | CM2.2 |
| `LocalNO`, `LocalNOBlocks` | option | `norm_groups`, `enforce_hermitian_symmetry` | CM2.3 |
| `CODANO`, `FNOGNO`, `GINO` | option | `enforce_hermitian_symmetry` (FNOGNO and GINO: `fno_norm_groups` too) | CM3.4, CM3.5 |

### New items at main

| Item | Source | sciml-rs | Status | Task |
| --- | --- | --- | --- | --- |
| `ConditionalFNO` (exported from `neuralop.models`), `ConditionalFNOBlocks`, `ConditionalSpectralConv` | `models/fno.py`, `layers/fno_block.py`, `layers/spectral_convolution.py` | – | missing | CM2.9 |
| `RNO` (exported), `RNOBlock`, `RNOCell` | `models/rno.py`, `layers/rno_block.py` | – | missing | CM2.10 |
| `OTNO` (exported from `neuralop.models`) | `models/otno.py` | – | missing | CM3.7 |
| `OTDataModule`, `CarOTDataset`, `load_saved_ot`, `CFDDataProcessor` (exported) | `data/datasets/ot_datamodule.py`, `car_ot_dataset.py` | – | missing | CM3.7 |
| `TensorGRaD`, `fno_tensorgrad_param_groups` (exported from `neuralop.training`), `TensorGRaDProjector`, `UnstructuredSparseProjector` | `training/tensorgrad.py` | `TensorGRaDProjector`: `optim::galore::TensorGaLoreProjector` with main's options (CM2.0e); the rest – | missing | CM2.0e, CM3.8 |
| `cselu` | `layers/complex.py` | – | missing | CM2.8 |

## Beyond 2.0.0 (this crate only)

Chebyshev transfers and quadrature, reference Poisson solvers, POD, Gauss–Newton,
per-run directories, MLflow export and live logging, bit-identity and GPU parity tests.

## Appendix: options and defaults at 2.0.0

Each public class's `__init__` or function's signature, `self` dropped, defaults as
written in the source (quotes normalised by `ast.unparse`). Generated with `ast` from the tag; `F` is
`torch.nn.functional`.

### `data/datasets/burgers.py`

- `Burgers1dTimeDataProcessor(*args, **kwargs)`
- `Burgers1dTimeDataset(root_dir, n_train, n_tests, train_resolution=16, test_resolutions=[16], batch_size=32, test_batch_sizes=32, temporal_subsample=None, spatial_subsample=None, pad=0)`
- `load_mini_burgers_1dtime(data_path, n_train, n_test, batch_size, test_batch_size, temporal_subsample=1, spatial_subsample=1)`

### `data/datasets/car_cfd_dataset.py`

- `CarCFDDataset(root_dir, n_train=1, n_test=1, query_res=[32, 32, 32], download=True)`
- `load_mini_car()`

### `data/datasets/darcy.py`

- `DarcyDataset(root_dir, n_train, n_tests, batch_size, test_batch_sizes, train_resolution, test_resolutions=[16, 32], encode_input=False, encode_output=True, encoding='channel-wise', channel_dim=1, subsampling_rate=None, download=True)`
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

### `data/datasets/pt_dataset.py`

- `PTDataset(root_dir, dataset_name, n_train, n_tests, batch_size, test_batch_sizes, train_resolution, test_resolutions, encode_input=False, encode_output=True, encoding='channel-wise', input_subsampling_rate=None, output_subsampling_rate=None, channel_dim=1, channels_squeezed=True)`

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

- `CODALayer(n_modes, n_heads=1, token_codimension=1, head_codimension=None, codimension_size=None, per_channel_attention=True, permutation_eq=True, norm='instance_norm', temperature=1.0, nonlinear_attention=False, scale=None, resolution_scaling_factor=None, incremental_n_modes=None, non_linearity=F.gelu, use_channel_mlp=True, channel_mlp_expansion=1.0, fno_skip='linear', channel_mlp_skip='linear', preactivation=False, separable=False, factorization='tucker', rank=1.0, joint_factorization=False, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=None)`

### `layers/complex.py`

- `CGELU(x)`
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

- `FNOBlocks(in_channels, out_channels, n_modes, resolution_scaling_factor=None, n_layers=1, max_n_modes=None, fno_block_precision='full', use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, stabilizer=None, norm=None, ada_in_features=None, preactivation=False, fno_skip='linear', channel_mlp_skip='soft-gating', complex_data=False, separable=False, factorization=None, rank=1.0, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict())`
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

- `LocalNOBlocks(in_channels, out_channels, n_modes, default_in_shape, resolution_scaling_factor=None, n_layers=1, disco_layers=True, disco_kernel_shape=[2, 4], radius_cutoff=None, domain_length=[2, 2], disco_groups=1, disco_bias=True, diff_layers=True, conv_padding_mode='periodic', fin_diff_kernel_size=3, mix_derivatives=True, max_n_modes=None, local_no_block_precision='full', use_channel_mlp=False, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, stabilizer=None, norm=None, ada_in_features=None, preactivation=False, local_no_skip='linear', channel_mlp_skip='soft-gating', separable=False, factorization=None, rank=1.0, conv_module=SpectralConv, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), fft_norm='forward')`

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

### `layers/segment_csr.py`

- `segment_csr(src, indptr, reduction, use_scatter=True)`

### `layers/skip_connections.py`

- `skip_connection(in_features, out_features, n_dim=2, bias=False, skip_type='soft-gating')`
- `SoftGating(in_features, out_features=None, n_dim=2, bias=False)`
- `Flattened1dConv(in_channels, out_channels, kernel_size, bias=False)`

### `layers/spectral_convolution.py`

- `get_contract_fun(weight, implementation='reconstructed', separable=False)`
- `SpectralConv(in_channels, out_channels, n_modes, complex_data=False, max_n_modes=None, bias=True, separable=False, resolution_scaling_factor=None, fno_block_precision='full', rank=0.5, factorization=None, implementation='reconstructed', fixed_rank_modes=False, decomposition_kwargs=None, init_std='auto', fft_norm='forward', device=None)`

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

- `CODANO(output_variable_codimension=1, lifting_channels=64, hidden_variable_codimension=32, projection_channels=64, use_positional_encoding=False, positional_encoding_dim=8, positional_encoding_modes=None, static_channel_dim=0, variable_ids=None, use_horizontal_skip_connection=False, horizontal_skips_map=None, n_layers=4, n_modes=None, per_layer_scaling_factors=None, n_heads=None, attention_scaling_factors=None, conv_module=SpectralConv, nonlinear_attention=False, non_linearity=F.gelu, attention_token_dim=1, per_channel_attention=False, layer_kwargs={}, domain_padding=0.25, enable_cls_token=False)`

### `models/fno.py`

- `FNO(n_modes, in_channels, out_channels, hidden_channels, n_layers=4, lifting_channel_ratio=2, projection_channel_ratio=2, positional_embedding='grid', non_linearity=F.gelu, norm=None, complex_data=False, use_channel_mlp=True, channel_mlp_dropout=0, channel_mlp_expansion=0.5, channel_mlp_skip='soft-gating', fno_skip='linear', resolution_scaling_factor=None, domain_padding=None, fno_block_precision='full', stabilizer=None, max_n_modes=None, factorization=None, rank=1.0, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=None, separable=False, preactivation=False, conv_module=SpectralConv)`
- `partialclass(new_name, cls, *args, **kwargs)`
- `TFNO(*args, **kwargs)`

### `models/fnogno.py`

- `FNOGNO(in_channels, out_channels, projection_channel_ratio=4, gno_coord_dim=3, gno_pos_embed_type='transformer', gno_transform_type='linear', fno_n_modes=(16, 16, 16), fno_hidden_channels=64, fno_lifting_channel_ratio=4, fno_n_layers=4, gno_embed_channels=32, gno_embed_max_positions=10000, gno_radius=0.033, gno_weighting_function=None, gno_weight_function_scale=1.0, gno_channel_mlp_hidden_layers=[512, 256], gno_channel_mlp_non_linearity=F.gelu, gno_use_open3d=True, gno_use_torch_scatter=True, gno_batched=False, fno_resolution_scaling_factor=None, fno_block_precision='full', fno_use_channel_mlp=True, fno_channel_mlp_dropout=0, fno_channel_mlp_expansion=0.5, fno_non_linearity=F.gelu, fno_stabilizer=None, fno_norm=None, fno_ada_in_features=None, fno_ada_in_dim=1, fno_preactivation=False, fno_skip='linear', fno_channel_mlp_skip='soft-gating', fno_separable=False, fno_factorization=None, fno_rank=1.0, fno_fixed_rank_modes=False, fno_implementation='factorized', fno_decomposition_kwargs=dict(), fno_conv_module=SpectralConv)`

### `models/gino.py`

- `GINO(in_channels, out_channels, latent_feature_channels=None, projection_channel_ratio=4, gno_coord_dim=3, in_gno_radius=0.033, out_gno_radius=0.033, in_gno_transform_type='linear', out_gno_transform_type='linear', gno_weighting_function=None, gno_weight_function_scale=1, in_gno_pos_embed_type='transformer', out_gno_pos_embed_type='transformer', fno_in_channels=3, fno_n_modes=(16, 16, 16), fno_hidden_channels=64, fno_lifting_channel_ratio=2, fno_n_layers=4, gno_embed_channels=32, gno_embed_max_positions=10000, in_gno_channel_mlp_hidden_layers=[80, 80, 80], out_gno_channel_mlp_hidden_layers=[512, 256], gno_channel_mlp_non_linearity=F.gelu, gno_use_open3d=True, gno_use_torch_scatter=True, out_gno_tanh=None, fno_resolution_scaling_factor=None, fno_block_precision='full', fno_use_channel_mlp=True, fno_channel_mlp_dropout=0, fno_channel_mlp_expansion=0.5, fno_non_linearity=F.gelu, fno_stabilizer=None, fno_norm=None, fno_ada_in_features=4, fno_ada_in_dim=1, fno_preactivation=False, fno_skip='linear', fno_channel_mlp_skip='soft-gating', fno_separable=False, fno_factorization=None, fno_rank=1.0, fno_fixed_rank_modes=False, fno_implementation='factorized', fno_decomposition_kwargs=dict(), fno_conv_module=SpectralConv)`

### `models/local_no.py`

- `LocalNO(n_modes, in_channels, out_channels, hidden_channels, default_in_shape, n_layers=4, disco_layers=True, disco_kernel_shape=[2, 4], radius_cutoff=None, domain_length=[2, 2], disco_groups=1, disco_bias=True, diff_layers=True, conv_padding_mode='periodic', fin_diff_kernel_size=3, mix_derivatives=True, lifting_channel_ratio=2, projection_channel_ratio=2, positional_embedding='grid', non_linearity=F.gelu, norm=None, complex_data=False, use_channel_mlp=False, channel_mlp_dropout=0, channel_mlp_expansion=0.5, channel_mlp_skip='soft-gating', local_no_skip='linear', resolution_scaling_factor=None, domain_padding=None, local_no_block_precision='full', stabilizer=None, max_n_modes=None, factorization=None, rank=1.0, fixed_rank_modes=False, implementation='factorized', decomposition_kwargs=dict(), separable=False, preactivation=False, conv_module=SpectralConv)`

### `models/sfno.py`

- `SFNO = partialclass("SFNO", FNO, factorization="dense", conv_module=SphericalConv)` (FNO's signature with those defaults)

### `models/uno.py`

- `UNO(in_channels, out_channels, hidden_channels, lifting_channels=256, projection_channels=256, positional_embedding='grid', n_layers=4, uno_out_channels=None, uno_n_modes=None, uno_scalings=None, horizontal_skips_map=None, channel_mlp_dropout=0, channel_mlp_expansion=0.5, non_linearity=F.gelu, norm=None, preactivation=False, fno_skip='linear', horizontal_skip='linear', channel_mlp_skip='soft-gating', separable=False, factorization=None, rank=1.0, fixed_rank_modes=False, integral_operator=SpectralConv, operator_block=FNOBlocks, implementation='factorized', decomposition_kwargs=dict(), domain_padding=None, verbose=False)`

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

### `training/tensor_galore_projector.py`

- `TensorGaLoreProjector(rank, update_proj_gap=200, scale=1.0, tucker_n_iter_max=10, warm_restart=False, activation_checkpoint=False)`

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
