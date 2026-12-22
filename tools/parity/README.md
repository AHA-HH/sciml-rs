# Parity fixtures from `neuraloperator`

The reference is `neuraloperator` main at `a6648ee` (D1, amended 2026-12-11; since library
CM2.0b, 2026-12-14). "Main" below is that commit; 2.0.0 is named where a fixture or a run is
2.0.0's, or where main differs from it.

The Python side of the library objective (`docs/design/neural-operator-library.md`,
decision D2): a locked environment with `neuraloperator` and the generators that write
output-parity fixtures to `tests/fixtures/parity/`. It stays outside CI; the Rust tests read
the committed fixtures and need no Python.

## Setup

[uv](https://docs.astral.sh/uv/) installs Python 3.12 and the locked packages into
`tools/parity/.venv/`:

```sh
cd tools/parity
uv sync --locked
uv run python generate.py            # write every fixture
uv run python generate.py --check    # regenerate in memory, compare bit for bit; exit 1 on a difference
```

## Pins

`pyproject.toml` pins `neuraloperator` to main at `a6648eeeb60fe0837f2d7d021517a945a159a0c8`
as a git dependency (no release since 2.0.0; main's `__version__` still reads 2.0.0, so a
sidecar's `versions.neuraloperator` names the commit, read from the install's
`direct_url.json`; `generate_factorized.py`'s sidecars record no versions) and `setuptools<80` (main's `doc` extra). Before CM2.0b it pinned
`neuraloperator==2.0.0`. It pins `torch==2.9.0`, `tensorly==0.9.0`,
`tensorly-torch==0.5.0`, `torch-harmonics==0.7.4` and `numpy==2.3.4`; `uv.lock` pins
everything else, with hashes. The rule: the reference's own pin where it gives one
(`torch_harmonics==0.7.4`, the `doc` extra; `neuraloperator` does not declare torch at all),
otherwise the last release before 2.0.0's commit date (`b307030d`, 2025-10-22), unchanged by
the move to main, so that a fixture can change only through `neuraloperator`.

## Frozen at 2.0.0

`fixtures.FROZEN` lists the files kept as 2.0.0 wrote them (CM2.0a question 3 and the author's
decision B, 2026-12-14): `fno_lift_project2d_linear_{f32,f64}` and `fno1d_group_skips_f32`
(main removed the linear lifting, `lifting_channel_ratio=0`) and `galore_{f32,f64}`,
`galore_complex_{f32,f64}` (`generate_galore.py` imports the projector module main deleted,
so it runs at 2.0.0 only: at main it fails on import). `generate.py` neither writes nor
compares its three, and names them. Since CM2.0c it runs at main only (`fno3d_scaling` passes
main's `enforce_hermitian_symmetry`): the last commit whose `generate.py` reproduces them with
2.0.0 installed is `4c27558`.

## Fixtures

`tests/fixtures/parity/<config>_<dtype>.npz`, one per entry of `CONFIGS` in
`generate.py` and dtype (`f32`, `f64`), with a `.json` sidecar.

- `.npz` keys: `input` and `output` (`(batch, channels, *grid)`), and every tensor of the
  model's `state_dict` as `param.<neuraloperator's name>`. Every array is `f32` or `f64`, as
  `NpzFileReader` reads. A complex tensor is stored as `torch.view_as_real`: a trailing
  axis of 2, (real, imaginary); the sidecar's `complex_params` lists them. The non-tensor
  `_metadata` entry is left out.
- The model is built and the input drawn in f32 (seeds in the sidecar); the f64 fixture
  casts both, because main creates spectral weights as `cfloat` whatever the default
  dtype. So the f32 and f64 fixtures of a configuration share weights and input.
- The output is the forward on the CPU in eval mode under `torch.no_grad`, with
  `torch.use_deterministic_algorithms(True)`.
- After writing, the generator reloads each file into a fresh model and checks the output
  is reproduced bit for bit, and it asserts the D8 bounds (P ≤ 10⁴ real parameters, file
  ≤ 1 MB).

| Fixture | Model | P (real) | Size |
| --- | --- | --- | --- |
| `fno1d_{f32,f64}` | `FNO(n_modes=(8,), in=1, out=1, hidden=8)`, main's defaults otherwise; input (2, 1, 64) | 3,529 | 28 kB, 43 kB |
| `fno2d_{f32,f64}` | `FNO(n_modes=(4, 4), in=1, out=1, hidden=8)`, main's defaults otherwise; input (2, 1, 32, 32) | 7,129 | 58 kB, 103 kB |
| `legacy_spectral_conv1d_{f32,f64}` | legacy `SpectralConv(3, 4, n_modes=(12,))` (`layers/legacy_spectral_convolution.py`), defaults otherwise (bias on); input (2, 3, 50) | 148 | 4 kB, 8 kB |
| `legacy_spectral_conv2d_{f32,f64}` | legacy `SpectralConv(3, 4, n_modes=(8, 6))`; input (2, 3, 24, 21) | 580 | 32 kB, 62 kB |
| `legacy_spectral_conv3d_{f32,f64}` | legacy `SpectralConv(2, 3, n_modes=(6, 4, 4))`; input (2, 2, 12, 10, 9) | 579 | 47 kB, 93 kB |
| `spectral_conv2d_{f32,f64}` | centred `SpectralConv(3, 4, n_modes=(8, 6))` (`layers/spectral_convolution.py`), defaults otherwise (bias, `fft_norm="forward"`); input (2, 3, 24, 21) | 772 | 32 kB, 64 kB |
| `spectral_conv2d_backward_{f32,f64}` | as `spectral_conv2d`, `fft_norm="backward"` | 772 | 32 kB, 64 kB |
| `spectral_conv2d_odd_{f32,f64}` | centred `SpectralConv(3, 4, n_modes=(7, 6))`; input (2, 3, 24, 21) | 676 | 32 kB, 63 kB |
| `spectral_conv3d_{f32,f64}` | centred `SpectralConv(2, 3, n_modes=(6, 5, 4))`; input (2, 2, 12, 10, 9) | 1,083 | 49 kB, 96 kB |
| `spectral_conv2d_separable_{f32,f64}` | centred `SpectralConv(4, 4, n_modes=(8, 6), separable=True)`; input (2, 4, 24, 21) | 260 | 34 kB, 68 kB |
| `spectral_conv2d_max_modes_{f32,f64}` | centred `SpectralConv(3, 4, n_modes=(6, 6), max_n_modes=(10, 8))`; input (2, 3, 24, 21) | 1,924 | 37 kB, 73 kB |
| `spectral_conv2d_odd_extent_{f32,f64}` | as `spectral_conv2d` on input (2, 3, 23, 21): an odd extent on the shifted axis (CM2.0c) | 772 | 31 kB, 61 kB |
| `spectral_conv3d_odd_extent_{f32,f64}` | as `spectral_conv3d` on input (2, 2, 13, 11, 9): both shifted axes odd (CM2.0c) | 1,083 | 57 kB, 113 kB |
| `channel_mlp1d_{f32,f64}` | `ChannelMLP(4, hidden_channels=2)`; input (2, 4, 7) | 22 | 2 kB, 3 kB |
| `channel_mlp3d_{f32,f64}` | `ChannelMLP(3, out_channels=5, hidden_channels=4, n_layers=3, non_linearity=torch.tanh)`; input (2, 3, 5, 4, 3) | 61 | 6 kB, 10 kB |
| `linear_skip3d_{f32,f64}` | `skip_connection(3, 5, n_dim=3, skip_type="linear")`; input (2, 3, 5, 4, 3) | 15 | 5 kB, 9 kB |
| `soft_gating2d_{f32,f64}` | `skip_connection(4, 4, n_dim=2, skip_type="soft-gating")`, weight redrawn; input (2, 4, 6, 5) | 4 | 3 kB, 5 kB |
| `instance_norm1d_{f32,f64}` | `InstanceNorm()`; input (2, 4, 9) | 0 | 1 kB, 2 kB |
| `group_norm3d_{f32,f64}` | `nn.GroupNorm(1, 4)`, affine redrawn; input (2, 4, 5, 4, 3) | 8 | 5 kB, 9 kB |
| `ada_in2d_{f32,f64}` | `AdaIN(embed_dim=3, in_channels=4)`, its embedding a seeded buffer (`embedding`); input (2, 4, 6, 5) | 6,152 | 28 kB, 55 kB |
| `fno_blocks_post1d_f32`, `fno_blocks_pre1d_f32` | `FNOBlocks(4, 4, n_modes=(8,), n_layers=2)`, post- and pre-activation; input (2, 4, 20) | 340 | 8 kB |
| `fno_blocks_instance_{post,pre}2d_f32` | the same, `n_modes=(6, 4)`, `norm="instance_norm"`; input (2, 4, 12, 10) | 852 | 17 kB |
| `fno_blocks_group_post3d_f32` | `n_modes=(4, 4, 4)`, `norm="group_norm"`, `fno_skip="soft-gating"`, `channel_mlp_skip="linear"`, `channel_mlp_expansion=1.0`; input (2, 4, 8, 7, 6) | 2,200 | 39 kB |
| `fno_blocks_group_pre3d_f32` | `norm="group_norm"`, both skips `"identity"`, pre-activation; input (2, 4, 8, 7, 6) | 2,124 | 38 kB |
| `fno_blocks_ada_in_{post,pre}2d_f32` | `FNOBlocks(2, 2, n_modes=(6, 4), n_layers=1, norm="ada_in", ada_in_features=2)`, one seeded embedding buffer; input (2, 2, 12, 10) | 7,285 | 39 kB |
| `fno_blocks_plain1d_f32` | `use_channel_mlp=False`, `fno_skip="soft-gating"`, `non_linearity=torch.tanh`; input (2, 4, 20) | 264 | 4 kB |
| `fno_block_widths_post1d_f32` | one `FNOBlocks(3, 5, n_modes=(8,), n_layers=1)` with the centred convolution and its bias, `resolution_scaling_factor=[[1.5]]`, `channel_mlp_skip="linear"` (CM2.2b, as the two below); input (2, 3, 20) | 212 | 6 kB |
| `fno_block_widths_pre2d_f32` | 3 → 6, `n_modes=(6, 4)`, scaling `[[0.5, 1.5]]`, `norm="instance_norm"`, `preactivation=True`; input (2, 3, 12, 10) | 735 | 13 kB |
| `fno_block_widths_group3d_f32` | 4 → 6, `n_modes=(4, 4, 4)`, scaling `[[2, 1, 1.5]]`, `norm="group_norm"`, `norm_groups=3`, `factorization="tucker"`, `rank=0.5`; input (2, 4, 6, 7, 6) | 1,083 | 54 kB |
| `activations1d_f32` | `Activations`: `ACTIVATIONS` (relu, gelu, tanh, sigmoid, silu, leaky_relu, selu, mish, hardswish, softsign) each on the input, stacked as channels; input (2, 1, 64) | 0 | 6 kB |
| `fno_lift_project1d_{f32,f64}` | `FNO(n_modes=(8,), in_channels=2, out_channels=1, hidden_channels=6, n_layers=0)`: the grid, lifting and projection alone (CM1.4); input (2, 2, 20) | 223 | 6 kB |
| `fno_lift_project2d_linear_{f32,f64}` | `n_modes=(4, 4)`, 2 → 3 channels, hidden 5, `lifting_channel_ratio=0`, `projection_channel_ratio=1.5`, tanh (2.0.0's, frozen); input (2, 2, 6, 5) | 91 | 5 kB |
| `fno_lift_project3d_no_grid_{f32,f64}` | `n_modes=(4, 4, 4)`, 3 → 2 channels, hidden 4, `positional_embedding=None`; input (2, 3, 5, 4, 3) | 126 | 9 kB |
| `fno_lift_project2d_boundaries_{f32,f64}` | `fno_boundaries`: a `GridEmbeddingND` on `BOUNDARIES` = [[0, 2], [−1, 1]], 2 → 1 channels, hidden 4; input (2, 2, 6, 5) | 125 | 5 kB |
| `fno3d_f32` | `FNO(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=2)`, defaults otherwise (CM1.5a, as every row below: the whole FNO, centred convolutions with bias; f32 only; constant inits redrawn); input (2, 2, 8, 6, 5) | 3,297 | 27 kB |
| `fno2d_instance_pre_f32` | `n_modes=(6, 4)`, hidden 6, `norm="instance_norm"`, `preactivation=True`, tanh; input (2, 1, 16, 12) | 5,779 | 39 kB |
| `fno1d_group_skips_f32` | `n_modes=(10,)`, 2 → 1, hidden 6, `norm="group_norm"`, `fno_skip="soft-gating"`, `channel_mlp_skip="linear"`, `channel_mlp_expansion=1.0`, `lifting_channel_ratio=0`, `projection_channel_ratio=1.5`, `positional_embedding=None`, SiLU (2.0.0's, frozen); input (2, 2, 40) | 2,443 | 28 kB |
| `fno2d_separable_f32` | `n_modes=(6, 6)`, `max_n_modes=(8, 8)`, `separable=True`, hidden 6; input (2, 1, 16, 16) | 3,667 | 32 kB |
| `fno2d_odd_stabilizer_f32` | `n_modes=(7, 6)` (odd centred count), hidden 6, `fno_skip="identity"`, `channel_mlp_skip=None`, `stabilizer="tanh"`; input (2, 1, 16, 14) | 8,491 | 48 kB |
| `fno1d_pre_no_mlp_f32` | `n_modes=(8,)`, hidden 6, `use_channel_mlp=False`, `preactivation=True`, `stabilizer="tanh"`, ReLU; input (2, 1, 32) | 1,819 | 14 kB |
| `fno1d_padding_f32` | `n_modes=(8,)`, hidden 6, `domain_padding=0.25`; input (2, 1, 40) | 2,023 | 21 kB |
| `fno2d_padding_f32` | `n_modes=(6, 4)`, hidden 6, `domain_padding=[0.2, 0.1]`; input (2, 1, 20, 18) | 5,779 | 42 kB |
| `fno3d_padding_f32` | `n_modes=(4, 4, 4)`, 2 → 1, hidden 4, `n_layers=2`, `domain_padding=0.25`; input (2, 2, 8, 6, 5) | 3,297 | 27 kB |
| `fno1d_scaling_f32` | `n_modes=(8,)`, hidden 6, `resolution_scaling_factor=[1.5, 1, 0.5, 1]`; input (2, 1, 32) | 2,023 | 21 kB |
| `fno2d_scaling_f32` | `n_modes=(6, 4)`, hidden 6, `n_layers=2`, `resolution_scaling_factor=[[2, 1.5], [0.5, 1]]`; input (2, 1, 12, 10) | 3,001 | 22 kB |
| `fno3d_scaling_f32` | `n_modes=(4, 4, 4)`, 2 → 1, hidden 4, `n_layers=2`, `resolution_scaling_factor=[[2, 1, 1.5], [1, 0.5, 1]]`, `enforce_hermitian_symmetry=False` (2.0.0's inverse, the crate's; CM2.0c); input (2, 2, 8, 6, 5) | 3,297 | 28 kB |
| `fno3d_scaling_hermitian_f32` | as `fno3d_scaling` at main's default, `enforce_hermitian_symmetry=True`: a known difference, not matched by the crate (CM2.0c) | 3,297 | 28 kB |
| `fno2d_odd_extent_f32` | as `fno2d` on input (2, 1, 23, 21), constant inits redrawn (CM2.0c) | 7,129 | 49 kB |
| `fno2d_padding_scaling_f32` | `n_modes=(6, 4)`, hidden 6, `n_layers=1`, `domain_padding=0.25`, `resolution_scaling_factor=2`; input (2, 1, 12, 10) | 1,612 | 17 kB |
| `fno2d_output_shape_f32` | `n_modes=(6, 4)`, hidden 6, `n_layers=2`, `forward(x, output_shape=(20, 15))` (`FNOOutputShape`); input (2, 1, 12, 10) | 3,001 | 23 kB |
| `fno1d_conv_bias_{k3,k4}_f32` | `n_modes=(8,)`, hidden 6, `n_layers=2`, `conv_bias_kernel` 3 and 4 (CM2.0d, as the next three rows: main's options, not in 2.0.0); input (2, 1, 32) | 1,261, 1,333 | 14 kB |
| `fno2d_conv_bias_k4_f32` | `n_modes=(6, 4)`, hidden 6, `n_layers=2`, `conv_bias_kernel=4`; input (2, 1, 16, 12) | 4,081 | 28 kB |
| `fno3d_conv_bias_{k2,k3}_f32` | `n_modes=(4, 4, 4)`, 2 → 1, hidden 4, `n_layers=2`, `conv_bias_kernel` 2 and 3; input (2, 2, 8, 6, 5) | 3,521, 4,129 | 29, 31 kB |
| `fno2d_norm_groups_f32` | `n_modes=(6, 4)`, hidden 6, `n_layers=2`, `norm="group_norm"`, `norm_groups=3`; input (2, 1, 16, 12) | 3,049 | 26 kB |
| `uno1d_f32` | main's `UNO(1, 1, 4, n_layers=4)` (CM2.2c, as the three below), `uno_out_channels=[4, 6, 6, 4]`, scalings 1, 0.5, 1, 2, `channel_mlp_skip="linear"`, otherwise main's defaults; input (2, 1, 32) | 5,171 | 35 kB |
| `uno2d_skips_f32` | five layers, `horizontal_skips_map={2: 0, 4: 0, 3: 1}`, group norm of 2 groups, `domain_padding=[0.2, 0.1]`, factors that differ by axis; input (2, 1, 15, 13) | 5,701 | 48 kB |
| `uno2d_pre_f32` | four layers, pre-activation, instance norm, `horizontal_skip="soft-gating"`, tanh; input (2, 2, 16, 14) | 4,904 | 42 kB |
| `uno3d_f32` | three layers, group norm of 2 groups, `domain_padding=[0.25, 0, 0.1]`, `positional_embedding=None`; input (2, 2, 8, 6, 9) | 6,523 | 51 kB |
| `grid_embedding2d_{f32,f64}` | `GridEmbeddingND(3, dim=2, grid_boundaries=BOUNDARIES)`; input (2, 3, 6, 5) | 0 | 4 kB |
| `sinusoidal_{transformer,nerf}_{f32,f64}` | `SinusoidalEmbedding(3, num_frequencies=4)`, `embedding_type` as named; input (2, 10, 3) | 0 | 5 kB |
| `rotary2d_{f32,f64}` | `Rotary2d(8)`: `RotaryEmbedding2D(8)` on channels 0 and 1 as x and y, `apply_2d_rotary_pos_emb` on the other 16; input (2, 10, 18) | 0 | 6 kB |

The legacy layer's `forward` builds its spectrum as `cfloat`, so its f64 fixtures are only
f32-accurate (library CM1.1). tltorch stores its weights as real tensors with the trailing
(re, im) axis, so their sidecars list no `complex_params`.

Main builds its grid (`regular_grid_nd`) and the embeddings' frequencies in f32, torch's
default dtype, whatever the input's, so those f64 fixtures are only f32-accurate too
(library CM1.4); `fno_lift_project3d_no_grid_f64` has no such constant.

Library CM1.3a: parts whose initialisation in main is a constant (soft gating's ones, group
norm's ones and zeros; `REDRAW`) have their parameters redrawn from the weight seed's normal,
so their fixtures test the map. A function argument (`non_linearity`) is named in the sidecar
by its `__name__`.

Library CM1.3b: `FNOBlocks` runs as `FNOBlocksRun`, every layer index in turn as main's
`FNO.forward` does, with the legacy convolution (`legacy_conv`: `bias=False`, as the crate's
`SpectralConv` has no bias; the new layer's keywords `FNOBlocks` passes are dropped at their
defaults) and, for AdaIN, one embedding set on every norm. Only parameters whose init in main
is a constant are redrawn (soft gating, group norm), and the block fixtures are f32 only
(`F32_ONLY`): the legacy layer computes in `cfloat` and returns f32, so an f64 reference
would be f32-accurate. AdaIN's 512-wide MLP keeps its fixtures to one layer and 2 channels
(D8).

Every generator builds its fixtures and hands them to `fixtures.py` (CM0.9), the one
writer: it holds the format's constants, the sidecar text and provenance, and either writes
every fixture (D8's size bound) or, with `--check`, compares every one with the committed
files (arrays, dtypes, keys and sidecar text) and exits 1 on a difference.

Torch's CPU kernels can differ in the last bits between machines, so `--check` is a
reproducibility check on one machine; the committed files are the reference, and the
sidecar names the platform that wrote them.

The centred layer's `forward` also builds its spectrum as `cfloat` (library CM1.2). On a
shifted axis of odd extent 2.0.0 applied `fftshift`, not `ifftshift`, before the inverse, moving
its output spectrum by one bin; main fixed it (#688), so the `*_odd_extent` fixtures are main's
(CM2.0c).

## Loss fixtures (CM1.6a)

`generate_losses.py` (same `--check`) writes `tests/fixtures/parity/losses{1,2,3}d_{f32,f64}`:
a seeded pair `x`, `y` (2, 2, *grid) and a vector field `v` (2, D, *grid) on the grids 32,
16 × 12 and 8 × 6 × 5, drawn in f32 and cast for f64, and main's outputs on them:
`FiniteDiff` (h = 0.1, 0.2, 0.3) as `fd.d<axis><order>.<bc>` and
`fd.{laplacian,gradient,divergence,curl}.<bc>`; `H1Loss` and `HdivLoss` (measure 1, 2, 0.5) as
`{h1,hdiv}.{rel,abs}.<bc>.sum` and `h1.rel.per.mean`; `PointwiseQuantileLoss(alpha=0.1)` as
`quantile.{sum,mean}`; `MSELoss` as `mse`; `LpLoss(d, p=2).rel` as `lp.rel`. `<bc>` is `per`
(all periodic), `non` (none) or `mix` (x one-sided; D ≥ 2). Scalars are stored with shape
(1,). The sidecar lists the settings; the Rust side is `tests/parity_losses*.rs`.

`meta_losses_{f32,f64}` (CM1.6b), from the same script: `WeightedSumLoss([H1Loss(d=1),
MSELoss()])` on a pair (2, 2, 32) with default and (0.3, 0.7) weights (`wsum.*`);
`FieldwiseAggregatorLoss` on (16, 3), `u` channel 0 with `MSELoss`, `p` channel 2 with
`PointwiseQuantileLoss(0.1)` (`fieldwise`); and `SoftAdapt` / `Relobralo` over 6 steps of 3
seeded losses (`table`), with and without weights and Relobralo also at α = 0.9, β = 0.5,
τ = 2: per step the aggregate, the weights and the gradient with respect to each loss
(`<name>.{loss,weights,grad}`), and Relobralo's recorded Bernoulli draws (`<name>.rho`). The
f64 fixture runs with torch's default dtype f64, so main's buffers are f64 too.

`equation_losses_{f32,f64}` (CM2.5), from the same script: `BurgersEqnLoss` at its defaults
and at `visc=0.05, domain_length=[2, 3]` on a seeded `u` (2, 1, 10, 12) (`burgers.*`);
`ICLoss()(u, x)` (`ic`); and on a point cloud `poisson.q` (1, 26, 2) of 6 boundary and 20
interior points with u = sin(πx) cos(2y) + x²y of the query points, `PoissonInteriorLoss`,
`PoissonBoundaryLoss` (seeded `poisson.y`) and `PoissonEqnLoss(boundary_weight=2,
interior_weight=0.5)` (`poisson.{interior,boundary,eqn}`), with the source `poisson.f`. Main
differentiates u by autograd; the fixture also stores u at every point and its autograd
derivatives at the interior points (`poisson.{u,u_x,u_y,lap}`), from which the Rust side
forms the left-hand side. Inputs drawn in f32 and cast for f64.

`ic_loss2d_{f32,f64}` (CM2.0f), from the same script: main's `ICLoss()(y_pred, y)` (`ic`; #683:
every channel at the first time, against the label) on a seeded pair (2, 3, 4, 6, 5), that is
3 channels, 4 times and a 6 × 5 grid. 2.0.0's took the first channel only.

`derivatives_{f32,f64}` (CM1.6c), from the same script: `FourierDiff(dim=d, L=(2, 3, 1.5)[:d])`
(no Fourier continuation, no low-pass filter) on seeded `u<d>` (2, 2, *grid) and `v<d>`
(2, d, *grid) over the grids 32, 16 × 15 (one even, one odd axis) and 8 × 6 × 5: orders 1, 2,
3 per axis (`fourier<d>.d<axis><order>`) and `fourier<d>.{laplacian,gradient,divergence,curl}`;
and `non_uniform_fd` on seeded points in [0, 1)ᵈ with seeded values: 2D, N = 40, x and y, at
the defaults (`nu2`), with `radius=0.2` (`nu2_radius`) and with `regularize_lstsq=True`
(`nu2_reg`); 3D, N = 30, x and z, `num_neighbors=7` (`nu3`); keys `<case>.{points,values,d}`.
Inputs drawn in f32 and cast for f64. Every array is written C-contiguous (einsum's outputs
are strided views, which `np.savez` would store in Fortran order).

## GaLore fixtures at 2.0.0 (CM3.6a, CM3.6b)

Frozen (above): the crate's default schedule is 2.0.0's. `generate_galore.py` (same `--check`,
with 2.0.0 installed) writes `tests/fixtures/parity/galore_{f32,f64}`: 2.0.0's
`TensorGaLoreProjector` on three structured gradients (a Tucker tensor with a decaying core
plus 0.05 noise, so the leading singular values are separated): `matrix` (12 × 7, rank 3,
`update_proj_gap=5`), `tensor4` (6 × 5 × 4 × 3, ranks [3, 2, 3, 2], `scale=0.25`) and
`fraction` (8 × 6 × 5, rank 0.5, validated to [5, 3, 3]). Keys `<case>.{grad, grad2, ranks,
factor<k>, low, back, low2}`: `low` is `project(grad, 0)`, `back` `project_back(low)`, `low2`
`project(grad2, gap)` with the first factors (2.0.0 computes them once). Inputs drawn in f32
and cast for f64. 17 kB and 26 kB.

`galore_complex_{f32,f64}` (CM3.6b): the same cases on complex gradients (drawn in `cfloat`),
complex arrays as `torch.view_as_real` (a trailing axis of 2), `ranks` real. 2.0.0 casts a
complex gradient to `cfloat` and then fails on a `cdouble` one (a dtype mismatch in
`multi_mode_dot`), so the f64 fixture is tensorly's `tucker` on the `cdouble` gradient with
2.0.0's `transform` / `inverse_transform` (`CdoubleProjector`). 26 kB and 46 kB.

## GaLore fixtures at main (CM2.0e)

`generate_galore_main.py` (same `--check`) runs main's `TensorGRaDProjector` and `AdamW`
(`neuralop/training/{tensorgrad,adamw}.py`): the factors recomputed every `update_proj_gap`
steps, at most 10 sweeps, with and without `warm_restart`. The cases have the shapes and ranks
of the 2.0.0 fixtures above, on noise: on their structured gradients the HOOI of the
higher-order cases stops after 3 sweeps from either start, so the cap and the warm start would
not show. How the seeds are
chosen is in the generator's docstring.

- `galore_main_{f32,f64}` (`matrix`, `tensor4`, `fraction`) and `galore_main_complex_{f32,f64}`
  (`tensor4`, `fraction`): the projector at `iter` 3 (a first call off the gap of 5), 4 (factors
  kept), 5 and 10 (refreshed). Keys `<case>.grad<i>`, `<case>.<warm|fresh>.<i>.{factor<k>, low,
  back}`. No complex `matrix` (factors defined only up to phase, as above). Main fails on
  `cdouble`, as 2.0.0, so the complex f64 file is main's projector with its `cfloat` cast lifted
  (`CdoubleProjector`). 77 kB, 119 kB, 97 kB and 167 kB.
- `adamw_galore_main_{f32,f64}`: `AdamW` with GaLore, 6 steps at a gap of 2, `warm_restart` on
  (its default). Keys `<case>.{param0, grads, params}`; `matrix` in f64 only (in f32 main's own
  run is 6e-5 from its f64 run, as for `adamw_galore` below), and `complex_parts` in f32 (a complex
  weight's parts as two real parameters). 71 kB and 73 kB.

## AdamW fixtures (CM1.7a)

`generate_adamw.py` (same `--check`) writes `tests/fixtures/parity/adamw_{f32,f64}`: main's
`AdamW` (`neuralop/training/adamw.py`, no GaLore; lr 1e-2, `weight_decay=0.1`, defaults
otherwise) for 5 steps on a fixed parameter and fixed gradients, with `correct_bias` on and
off. Cases: `matrix` (6 × 5), `bias` (5), `small` (7, gradients of scale 1e-6, near ε),
`weight4` (3 × 4 × 5 × 3), `complex` (a `cfloat` 3 × 4 × 5 × 3 weight: main shares |g|²
between its parts) and `complex_split` (the same values as `torch.view_as_real`, a real
parameter). Keys `<case>.{param0, grads, bias_on.params, bias_off.params}`, the last three
with the step first. Drawn in f32 and cast for f64. 67 kB and 127 kB.

`adamw_galore_{f32,f64}` (CM1.7b): the same optimiser with the parameter in `galore_params`
(`correct_bias` on, decay 0.1, lr 1e-2, `galore_update_proj_gap` 50, 5 steps; a dummy
parameter without a gradient stands in for torch's required first group). Cases: `matrix`
(12 × 7, rank 2, scale 0.25), `tensor4` (6 × 5 × 4 × 3, ranks [3, 2, 3, 2]), `fraction`
(8 × 6 × 5, 0.5); the first gradient structured as the GaLore fixtures' (a Tucker tensor
plus noise). The f32 file adds `complex` (a `cfloat` 4 × 4 × 6 × 4 weight, ranks 3, main's
complex projector) and `complex_parts.params` (its parts as two real GaLore parameters,
stacked on a trailing axis of 2); main's projector fails on `cdouble`, so f64 has the real
cases. Keys `<case>.{param0, grads, params}`. 83 kB and 63 kB. For a matrix the first step's
projected gradient is diagonal up to round-off, which Adam's normalisation amplifies near ε:
main's own f32 run is 1.4e-5 from its f64 run (the parity test compares that case with the
f64 run). Five steps under a gap of 50 reach no refresh, so these files are the same at 2.0.0.

`generate_patching.py` (same `--check`) writes `tests/fixtures/parity/patching_{f32,f64}`
(CM1.7d): main's `MGPatchingDataProcessor` (`neuralop/data/transforms/data_processors.py`,
wrapping `MultigridPatching2D` of `neuralop/training/patching.py`) with `nn.Identity()` as
the model and no normalisers, on x and y `(2, 1, 32, 40)`, channels-first. Cases: `l1_pad`
(levels 1, padding fraction 0.1, stitching), `l2` (levels 2, 0, no stitching), `l2_wrap`
(levels 2, 0.2, stitching: the level-2 pad exceeds the subsampled extent, main's two-step
circular pad). Keys `x`, `y`; `<case>.x` after `preprocess`; `<case>.eval.{out, y}`, the
`postprocess` of the patched x in evaluation mode; without stitching also `<case>.y` and
`<case>.train.{out, y}` (with stitching they equal `y` and `<case>.eval.*`, which the
generator asserts rather than stores, for D8's 1 MB); `make_patches.out`, `make_patches(x,
n=(2, 4), p=(1, 3))`. Drawn in f32 and cast for f64. 476 kB and 949 kB.

`generate_local_conv.py` (same `--check`) writes `tests/fixtures/parity/diff_conv*` and
`disco_conv*` (CM2.3a), each `{f32,f64}`: main's `FiniteDifferenceConvolution` (1D periodic,
2D periodic, reflect with `groups = in` and kernel 5, zeros, 3D replicate with groups; output at
grid width 0.1) and `EquidistantDiscreteContinuousConv2d` with the piecewise-linear basis
(kernel `[2, 4]` at the default cutoff, `[3, 4]` with groups, no bias, a stride and a 5 × 3 local
grid, `[3, 1]`, `[4, 1]`). Keys `input`, `output`, `param.<name>` by `named_parameters`, and for
DISCO `filter`, `get_local_filter_matrix()`. Drawn in f32 and cast for f64; DISCO's filter, a
buffer main builds in the default dtype, is rebuilt in f64 for the f64 files. At the default
cutoff the support's edge lies on grid points (`r = rc`), where the filter's values are f32
rounding residue that the normalisation scales up: the crate reproduces torch's f32 arithmetic
for it, and its vectorised `arctan2`, correctly rounded where libm's `atan2f` is one ulp low.
3–31 kB each.

## Arm A's model (CM1.8a)

`fno2d_crate_f32`: `CrateFNO` (in `generate.py`), this crate's default FNO built from main's
legacy (corner) `SpectralConv` and torch layers: the crate's grid (`linspace(0, 1)` per axis,
the last axis's channel first), a linear lift, `relu(conv(x) + w(x))` per layer with a biased
1×1 skip, a 128-wide projection. Modes (4, 4) per corner, hidden 8, 2 layers, input
(2, 1, 32, 32); P = 9,649, 59 kB, f32 only. `tests/parity_fno.rs` loads it into
`FNOConfig::new(vec![4, 4], 1, 1)` and checks D3, so CM1.8's arm A trains the crate's model in
both libraries.

## Half-precision blocks (CM1.7g, CM2.0b2)

`generate_precision.py` writes `{spectral_conv1d,fno2d}_{half,mixed}_f32`: main's
`fno_block_precision` `"half"` and `"mixed"`. Torch runs them only on cuda, so it runs on the
GPU VM, in this directory's locked environment with torch's cu128 build (the commands are in its
docstring; `train/`'s cuda environment is 2.0.0's). Since CM2.0b2 the files are main's. The 1D
ones equal 2.0.0's bit for bit; the 2D outputs differ by ≤ 2.8e-5, because of #702's inverse
(`docs/operators/results/cm2-0b.md`, "The cuda fixtures").
`spectral_conv1d` is the centred `SpectralConv(4, 4, n_modes=(16,))` on (2, 4, 64);
`fno2d` is `generate.py`'s (`FNO`'s defaults, (2, 1, 32, 32)). Built and drawn on the CPU
with `generate.py`'s seeds (f32 weights), run on cuda in eval under `no_grad`; `output` is
cast to f32, and `output_full` is the same model in `"full"` on the same device (main's own
half error, for the record). A rerun on cuda must reproduce the output bit for bit
(asserted). Its `--check` (CM0.9) runs on cuda only: cuda is not the machine the other
fixtures come from.
`tests/parity_precision.rs` holds the crate to D3's 2e-3 (the layer) and 2e-4 (the whole FNO) against them.

## Factorised spectral weights (CM2.1a)

`generate_factorized.py` (`uv run python generate_factorized.py`, on the Mac's CPU) writes
`factorized_*_{f32,f64}`: main's centred `SpectralConv` with `factorization` Tucker, CP or
TT (tltorch's factorised tensors), defaults otherwise (bias on), with `generate.py`'s seeds:
`SpectralConv(3, 4, n_modes=(8, 6))` at rank 0.5 on (2, 3, 24, 21) under
`implementation="factorized"` and `"reconstructed"` (the same weights), Tucker with
`n_modes=(7, 6)`, Tucker on (2, 3, 23, 21) (`factorized_tucker2d_odd_extent`, f32, CM2.0c),
Tucker in 3D (`SpectralConv(2, 3, n_modes=(6, 4, 4))` on (2, 2, 12, 10,
9)), and CP with `n_modes=(6, 6)` under `max_n_modes=(10, 8)`. Each holds `input`, `output`,
`probe` (seed 2), every parameter, and `grad.<name>`, the gradient of `Σ probe · output`
(complex as `view_as_real`, the derivatives along each part), the forward in train mode (the
layer has no dropout or norm). P ≤ 992, files ≤ 149 kB. `factorized_ranks_f64.npz` holds
tensorly's Tucker, CP and TT ranks for a table of 36 shapes and fractions (`<i>.shape`,
`<i>.rank`, `<i>.tucker`, `<i>.cp`, `<i>.tt`). `--check` as `generate.py` (CM0.9). `tests/parity_factorized.rs` holds the crate to D3 against them (f32; the f64
binary `#[ignore]`d as `parity_spectral_conv_f64`).

Since CM2.1b it also writes `tfno2d_{f32,f64}`: main's whole `TFNO` (its `FNO` with
`factorization="Tucker"`, `rank=0.1`) at its defaults, `TFNO(n_modes=(8, 8), in=1, out=1,
hidden=8, n_layers=2)` on (2, 1, 32, 32), with the same arrays (every parameter's gradient;
each layer's Tucker ranks `[4, 4, 4, 2]` in the sidecar's `ranks`), P = 1,609, files ≤ 96 kB.
`tests/parity_tfno.rs` loads it into `FNOConfig::with_tfno_defaults`'s `FNO` and holds the
output and every gradient to D3 (f32; `parity_tfno_f64` `#[ignore]`d). Rerunning the script
on 2026-12-09 rewrote every CM2.1a `.npz` byte for byte.

Since CM2.2c also `uno2d_tucker_f32`: main's `UNO` with Tucker weights of rank 0.5, four layers of
widths 4, 6, 6, 4 at scalings 1, 0.5, 1, 2 with the default horizontal skips, on (2, 1, 16, 14), the
output and every gradient (P = 3,319, 69 kB; `tests/parity_uno.rs`).

Since CM2.3b2 also `localno2d_tucker_f32`: main's `LocalNO` with Tucker weights of rank 0.5,
pre-activation with DISCO layers only, instance norm and `tanh`, on (2, 1, 16, 14)
(`tests/parity_local_no.rs`). Its gradients, unlike the earlier fixtures', are main's f64
evaluation of the f32 model (`F64_GRADIENTS`: the model cast to f64 after init, its f32 weights
and DISCO filters kept), stored in f32; the output is the f32 one. The author's answer (a),
2026-12-18, for gradient fixtures from then on: an f32 gradient summed over every point (a bias's)
can be ill-conditioned enough that two correct f32 implementations differ by more than D3 (main's
own f32 error on this lifting bias is 7.8e-6), so the crate is held to the exact values.

`generate.py` writes main's `LocalNO` cases too (CM2.3b2, f32): `localno2d` (its defaults),
`localno2d_mixed`, `localno2d_scaled`, `localno1d`, `localno3d`. Main's `LocalNO` cannot combine
domain padding with scaled blocks (it hands the per-block factors to `DomainPadding` unconverted,
which fails on `round` of a list), so no case does.

## Training parity (CM1.8)

A result against 2.0.0, not rerun at main (the author, 2026-12-14). `train/` is a separate uv
project for training on the GPU VM (CM1.8 decision 4): `neuraloperator==2.0.0`, the other pins
above, every other package at this directory's `uv.lock` version (`constraint-dependencies`),
and torch 2.9.0 from PyPI on macOS but from PyTorch's `cu128` index on Linux aarch64 (PyPI's
aarch64 wheel is a CPU build).

```sh
cargo run --release --example poisson_parity -- export runs/cm1-8_data.npz
(cd tools/parity/train && uv sync --locked)
uv run --project tools/parity/train python tools/parity/train/train_poisson.py \
    --arm a --seed 42 --epochs 500 --data runs/cm1-8_data.npz --out runs/neuralop_a_s42
cargo run --release --example poisson_parity -- score runs/neuralop_a_s42
uv run --project tools/parity/train python tools/parity/train/summarise.py \
    --dmon dmon.log --gpu0 runs/... --gpu1 runs/...
```

`train_poisson.py` trains arm a (`CrateFNO`, the crate's initial distributions, torch's
Adam with coupled decay) or arm b (2.0.0's `FNO` at its defaults, 2.0.0's `AdamW`) as the
crate's trainer does: batch 20, the batch-summed relative L² on decoded outputs, Burn's
cosine per step, a test pass per epoch. `summarise.py` gives the report's table and the
parity verdict per arm.
