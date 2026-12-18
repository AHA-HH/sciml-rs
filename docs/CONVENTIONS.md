# Conventions

`CONVENTION_VERSION = 4`.

This file is the single source of truth for tensor layouts, coordinate grids, padding,
Fourier transforms, mode truncation and weight initialisation in `sciml-rs`, and records
the data normalisation and losses the training code uses. Code cites it as
`CONVENTIONS §n`. Any change to §1–§6 or §12, other than to a Verification list, bumps
`CONVENTION_VERSION`: §1–§6 can make a
saved checkpoint load but predict differently, and §12 fixes the layout of Chebyshev
dataset files and the grid transfers. §10 and §11 describe preprocessing and losses; a
change to them does not bump the version (§9).

Summary of the choices: channels-last at the model boundary and channels-first inside;
the model builds its own coordinate channels on the closed [0, 1], appended after the
data in reverse axis order; one-sided zero padding at the end of every axis; NumPy's
`norm="backward"` FFTs with a real transform on the last spatial axis; 2^(D−1) corner
blocks of retained modes, each with its own complex weight stored as two real tensors;
and Li et al.'s U(0, 1/(I·O)) initialisation by default.

Version 1 introduces nothing new: it records the code as of commit `f1ab313`. Every
statement below was checked against that code and the pinned Burn fork while drafting.
The tests named under each section's Verification are what confirm it; no separate
numerical check was run.

Notation: B batch, D spatial dimensions, R = D + 2 tensor rank, s_a the extent of spatial
axis a (a = 1..D), C data channels, H hidden channels, I and O the input and output
channels of a layer, m_a the retained modes on axis a.

## 1. Tensor layouts and data flow

`FNO::forward` maps channels-last `[B, s_1, .., s_D, C]` to `[B, s_1, .., s_D, 1]`.
Inside the model everything is channels-first, `[B, H, s_1, .., s_D]`: the input is
permuted once, while it is C + D wide, and the output once, while it is one channel wide.

```text
x ──append grid (§2)──► [B, s.., C+D] ──permute──► fc0 (C+D → H) ──pad (§3)──►
  n_layers × { v ← σ(K_ℓ v + W_ℓ v) }   (σ = ReLU, none after the last layer)
──crop──► fc1 (H → 128) ──ReLU──► fc2 (128 → 1) ──permute──► [B, s.., 1]
```

- K_ℓ is `SpectralConv<R>` (§4, §5), channels-first `[B, I, s..]` → `[B, O, s..]`;
  W_ℓ is the 1×1 convolution `w[ℓ]`.
- Pointwise layers (`fc0`, `w`, `fc1`, `fc2`) are applied as one batched matmul along the
  channel axis (`FNO::pointwise`), with the layers' own parameters. `Linear` stores
  `[d_in, d_out]`; `Conv1d` stores `[O, I, 1]`.
- Defaults: H = 32, n_layers = 4. `out_channels` must be 1 to train (asserted in
  `flatten_pair`; `FNOConfig::init` builds any width), and `modes.len() + 2 == R`.
- Configs are Burn `Config`s saved as JSON. Fields added after release are `Option<_>`
  (`spectral_init`, `padding`), so older configs load them as `None`.

### Verification
`forward_shape_{1d,2d,3d}`, `forward_matches_reference_*` and `gradients_match_reference`
(against a plain reference forward in the test), `lift_width_includes_grid_channels`,
`config_without_spectral_init_loads_as_default`, `checkpoint_round_trip_matches_old_forward`.

## 2. Coordinate grid channels

The model generates its coordinate channels (`layers::embedding::grid_cl`); inputs carry
data channels only, and `forward` panics if the last axis is not C wide. Along axis a,

```math
x_a[j] = \frac{j}{s_a - 1}, \qquad j = 0, \dots, s_a - 1, \qquad x_a[0] = 0 \text{ if } s_a = 1
```

- The D channels are appended **after** the data in **reverse axis order**:
  `[data, x_D, .., x_1]`, where x_a varies along axis a only. D = 1 gives `[data, x]`;
  D = 2 is `np.meshgrid` 'xy' order, as in Li et al.'s 2D script. `fc0`'s grid rows are
  trained against this order.
- The grid is built channels-last, in the input's dtype on its device, for the input's
  own resolution, and is a constant (not tracked by autodiff). Building it channels-first
  after the permute zeroed entries on Metal.

### Verification
`grid_2d_order_is_pinned`, `grid_controls_{1d,2d,3d,3d_padded}`,
`grid_matches_old_loader_grid`, `resolution_change_builds_that_grid`,
`batch_rows_see_identical_grids`.

## 3. Domain padding

`FNOConfig::padding = Some(p)` appends p zeros at the **end** of every spatial axis after
`fc0` and crops back to s_a after the last spectral layer, before `fc1` (Li et al.'s
one-sided `F.pad(x, [0, p, 0, p])`).

- `None` and `Some(0)` mean no padding. The padded extent s_a + p is used as is (no
  rounding to a power of two), and §5's mode limits apply to it.
- Every axis gets the same p, also in 3D (Li et al.'s `fourier_3d.py` pads only time).
- Padding is not a parameter and is not stored in the weights.
- On the padded grid every layer is circular-shift-equivariant, so symmetric padding
  with a centre crop equals end padding shifted back; only the crop alignment matters.

### Verification
`padding_zero_is_bitwise_identical`, `padded_forward_matches_reference_{1d,2d,3d}`,
`padded_gradients_match_reference`, `padded_input_gradient_finite_difference`,
`symmetric_padding_with_centre_crop_matches_end_padding`, `pad_crop_helpers_exact`,
`padding_adds_no_parameters`, `padding_does_not_change_checkpoint`.

## 4. Fourier transforms and normalisation

NumPy's `norm="backward"`: forward unscaled, inverse scaled by 1/N (Burn,
`burn-signal/src/functions/fft.rs`):

```math
X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-2\pi i k n / N}, \qquad
x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k]\, e^{2\pi i k n / N}
```

- Forward (`utils::fft::fft_ctensor`): `signal::rfft` along the **last** spatial axis
  (s_D → s_D/2 + 1 bins), then `signal::cfft` along the other spatial axes, from tensor
  axis R − 2 down to axis 2.
- Inverse (`ifft_ctensor`): `icfft_full_spectrum` along axes 2..R − 2, then
  `signal::irfft` along the last axis with output length s_D, so odd lengths reconstruct
  correctly.
- Burn has no inverse complex FFT. `icfft_full_spectrum` uses

  ```math
  \mathcal{F}^{-1}(X) = \frac{1}{N}\, \overline{\mathcal{F}\big(\overline{X}\big)}
  ```

  and is valid for non-Hermitian spectra.
- Any N is allowed; non-powers of two go through Bluestein's algorithm.
- Not yet fixed by a test: how `irfft` treats a nonzero imaginary part in the DC bin and,
  for even s_D, in the Nyquist bin s_D/2. A design that relies on it adds a test and
  records the result here.

### Verification
`fft_round_trip_{1d,2d,3d}`, `round_trips_an_asymmetric_signal`,
`round_trips_a_short_asymmetric_signal`; for the DC and Nyquist bins' imaginary parts,
`fno3d_scaling_matches_2_0_0` (`tests/parity_fno.rs`, library CM1.5b): a resize that breaks
Hermitian symmetry matches torch's C2R `irfftn` (which drops them) within D3, on Flex and
Metal.

## 5. Spectral convolution layout

For axes a < D the retained frequencies are a low and a high (negative-frequency) block;
on the last axis only the low block of the half spectrum:

```math
\mathcal{K}_a = \{0, \dots, m_a - 1\} \cup \{s_a - m_a, \dots, s_a - 1\} \ (a < D), \qquad
\mathcal{K}_D = \{0, \dots, m_D - 1\}
```

- This gives 2^(D−1) **corners**. In corner index `mask`, bit j (spatial axes counted
  from 0) selects the low (0) or high (1) block on axis j; the last axis is always low
  (`SpectralConv::corner_ranges`).
- Limits, asserted in `forward` (`check_modes_fit`): m_a ≤ s_a/2 for a < D, so the
  blocks never overlap, and m_D ≤ s_D/2 + 1.
- Weights: per corner, real and imaginary parameters `weights_re[corner]`,
  `weights_im[corner]`, each `[I, O, m_1, .., m_D]`, indexed by the position k' of the
  frequency k within its corner. Coefficients outside the corners are zero.
- Mode mixing, Li et al.'s `einsum("bix,iox->box")`:

  ```math
  \hat y_{b,o}(\mathbf{k}) = \sum_{i} \hat x_{b,i}(\mathbf{k})\, W^{c}_{i,o}(\mathbf{k}'),
  \qquad \mathbf{k} \in \text{corner } c
  ```

  computed in `complex_multiplication` with three real matmuls (Gauss's trick):
  for (a + bi)(c + di), Re = ac − bd and Im = (a + b)(c + d) − ac − bd.

### Verification
`corner_ranges_2d_matches_manual_indices`, `corner_ranges_3d_covers_all_four_combinations`,
`complex_multiplication_matches_python_einsum`, `forward_2d_matches_pytorch_reference`,
`forward_3d_matches_numpy_reference`, `check_modes_fit_limits_odd_and_even`,
`forward_at_mode_limit_is_identity_*`, `gradients_flow_{1d,2d,3d}`.

## 6. Spectral weight initialisation

`SpectralInit`, chosen by `FNOConfig::spectral_init` (`None` means `LiUniform`). The real
and imaginary parts of every weight are drawn independently from the same distribution:

| Variant | Distribution (per part) |
| --- | --- |
| `LiUniform` (default) | U(0, 1/(I·O)), as Li et al.'s `scale * torch.rand` |
| `Normal` | N(0, σ²), σ = 1/√(I·O) |
| `SymmetricUniform` | U(−1/√I, 1/√I) |

The draw order is per corner, real then imaginary. With a fixed seed it reproduces
earlier weights bit for bit, so it is part of this convention.

### Verification
`tests/spectral_init.rs` (own binary, reseeds Flex's global RNG):
`default_spectral_init_is_bit_identical`, `init_moments_and_support_match_formulas`,
`init_normal_has_gaussian_shape`, `init_parts_and_corners_are_independent`; plus
`spectral_init_reaches_every_layer`, `init_default_is_li_uniform`.

## 7. Identities the tests must confirm

- Transform round trips: `irfft ∘ rfft` and `icfft_full_spectrum ∘ cfft` are the identity
  (§4).
- Full retention: with I = O = 1, unit weights in every corner and m_a at its limit on
  every axis, `SpectralConv` is the identity, provided non-last extents are even (an odd
  extent drops its middle frequency).
- Padding off: `Some(0)` gives bit-identical output to `None` (§3).
- Shift equivariance on the padded grid (§3).
- Exact match: both losses of §11 are 0 with gradient 0.

A new fast path is tested against a slower trusted one (a reference forward, an einsum, or
a published PyTorch/NumPy value), with its tolerance stated relative to that reference.

## 8. Precision and range

- Model tensors use Burn's default float, f32; host-side reading and normalisation are
  f64, and datasets are cast to the storage type after normalisation.
- The identities of §7 hold to 1e-4 absolute in f32 at the tested sizes.
- Results must hold on the default `flex` backend. Other backends are not bit-identical
  to it: the generated grid may differ by up to 1 ulp (division rounding).
- `layers::embedding::grid_cl` is bit-identical to the old f64 `linspace` rounded to f32
  while s_a − 1 is exact in f32 (s_a ≤ 2^24).

## 9. Versioning

`CONVENTION_VERSION = 4`. Any change to §1–§6 bumps it: those sections fix parameter
names and shapes, the grid-channel order, the spectral layout and the initialisation draw
order, which saved checkpoints depend on. A design document that needs a new convention
proposes it as a diff to this file, and the change lands here before any code that
relies on it. §12 fixes how dataset files and grid transfers are laid out; a change to it
bumps `CONVENTION_VERSION`. A section's Verification list changes without a bump: it
names tests and states no convention (3D L1 gate, 2026-11-25). §7 and §8 change only with
the tests they describe. §10 and §11 do not bump the version; a change to them is noted in the pull request and changes
the code that implements it in the same pull request.

History: version 2 (Phase 5 T2) lets §12's uniform size s differ from n − 1 and names the
restriction R. Every version 1 dataset file is still valid at version 2: its s = n − 1
grid and T_cu are unchanged, and the loaders do not check a sidecar's version.
Version 3 (3D CL1.1, proposal `docs/design/3d-chebyshev-laplace-fno.md` §4) adds §12's
three-dimensional statements, records the 2D boundary norm the code already used
(`metrics::poisson`, Phase 4) and labels the 2D-only statements; no existing statement
changes meaning. Every version 1 and 2 dataset
file is still valid at version 3; a 2D sidecar's `convention_version` is metadata, outside
the 3D objective's bit identity of 2D outputs (its decision D2).
Version 4 (3D CL5.1c, signed off by the author 2026-12-09) adds §12's Laplace statements
(face order, draw order, the input field `g`, the boundary norm relative to g) in place of
version 3's one Laplace sentence, which no code implemented. Every version 1–3 dataset file
is still valid at version 4.

## 10. Data normalisation

```math
\text{encode}(x) = \frac{x - \mu}{\sigma + \varepsilon}, \qquad
\text{decode}(z) = z\,(\sigma + \varepsilon) + \mu
```

- `UnitGaussianNormalizer`: μ and σ per spatial point across the sample axis, σ with
  ddof = 1; ε = 1e-5 by default (`with_eps` to change). Needs at least 2 samples.
- Darcy and Poisson (`loaders::common::Normalizers`) normalise x and y pointwise;
  statistics are fitted on the training split only, in f64 on the host. `x_test` is
  encoded with the training x statistics. Both y splits are stored in physical units; the
  prediction is decoded with the y normaliser before the loss, in training and evaluation
  (Phase 4s T17, design §12 decision 28).
  Burgers does not normalise.
- Subsampling keeps every `rate`-th point along an axis (`transforms::strided::take_strided`).

### Verification
`encode_decode_round_trips`, `unit_gaussian_two_samples_uses_sample_std`,
`flat_decoder_matches_ndarray_decode`, `inputs_hold_the_normalized_coefficient_only`,
`normalization_matches_darcy`, `train_loss_matches_old_asymmetric_path`,
`single_train_sample_is_invalid_not_nan`.

## 11. Losses

```math
\mathrm{rel}(x, y) = \frac{\lVert x - y \rVert_p}{\lVert y \rVert_p}, \qquad
\mathrm{abs}(x, y) = \Big(\prod_{a=1}^{D} h_a^{1/p}\Big) \lVert x - y \rVert_p, \quad
h_a = \frac{1}{s_a - 1}
```

- Per example, then reduced by `Reduction::{Mean, Sum, None}`.
- `LpLoss::rel` takes flattened `[B, n_points]`; undefined (inf or NaN) for an all-zero
  target.
- `LpLoss::abs(D, x, y)` takes unflattened `[B, s_1, .., s_D]` and checks D against them;
  every s_a ≥ 2. `rel` needs no D: the quadrature weight cancels in the ratio.
- At an exact match both return 0 with gradient 0 (the `torch.norm` subgradient).
- The Gauss–Newton residual (Phase 10 T3, design §13.17, decision 31 G1 (A)):
  `training::gn::FnoResidual` gives, per sample of a batch of B,
  rᵢ = (ûᵢ − uᵢ) / (‖uᵢ‖₂ √B) on the flattened, decoded output and the physical target,
  with equal weights over the learning grid, so ½‖r‖² = (1/2B) Σᵢ eᵢ², eᵢ = `rel`(ûᵢ, uᵢ)
  for p = 2. The weight wᵢ = 1 / (‖uᵢ‖₂ √B) is the one place a reweighted residual would
  change. Training still reports the summed `rel` of `Reduction::Sum` in `metrics.csv`.

### Verification
`half_squared_residual_is_the_mean_squared_relative_error` (the Gauss–Newton residual),
`test_rel_known_value`, `test_abs_known_value`, `abs_2d_non_square_known_value`,
`abs_3d_known_value`, `abs_gradient_matches_analytic`,
`rel_gradient_at_exact_match_is_zero_not_nan`, `abs_gradient_at_exact_match_is_zero_not_nan`,
`rel_zero_target_is_inf_or_nan_as_documented`.

## 12. Chebyshev grids and transfers

Chebyshev datasets (design `docs/design/2d-chebyshev-poisson-fno.md`) are stored on a
Chebyshev grid and reach the unchanged model (§1–§6) on a uniform grid. This section fixes
both grids, the transfers between them and the norms on the Chebyshev grid. The degree d
and the uniform size rule were measured in Phase 0 T3 (`spikes/transfers/REPORT.md`), the
restriction in Phase 5 T1 (`spikes/transfer_floor/REPORT.md`). §12 was written before the
code that implements it (§9); its tests landed in Phase 1 T1, Phase 2 T1 and Phase 5 T2.

- Domain Ω = [−1, 1]² (2D; 3D below). The model's coordinates ξ ∈ [0, 1] (§2) map to it by x = 2ξ − 1.
- Chebyshev–Gauss–Lobatto nodes, n per axis (n = 2^k + 1), in **ascending** order, both
  endpoints included:

  ```math
  x_j = -\cos\Big(\frac{\pi j}{n - 1}\Big), \qquad j = 0, \dots, n - 1
  ```

  RLST's `chebychev_points(Kind::Second, n)` is descending; the tests reverse it to
  compare.
- Fields are stored 'ij' (2D): `F[i, j] = f(x_i, y_j)`, the first spatial axis is x and the
  second is y, as in §2 (x_a varies along axis a). The same holds on the uniform grid.
- Uniform grid (the learning grid): s points per axis, both endpoints included, so it is
  §2's grid mapped to Ω. s is chosen per dataset load, independently of n, with
  s ≥ d + 1 = 3 (T_uc of degree d needs d ≤ s − 1). The default is s = n − 1 (n = 33, 65,
  129, 257 gives s = 32, 64, 128, 256):

  ```math
  \tilde x_j = -1 + \frac{2j}{s - 1}, \qquad j = 0, \dots, s - 1
  ```

- Both transfers are rational barycentric interpolants with nodes z_k and weights w_k,
  evaluated as dense 1D matrices per (n, s), built once in f64 and applied along each
  axis, T F Tᵀ in 2D. A target equal to a node takes that node's value.

  ```math
  p(x) = \frac{\sum_k \frac{w_k}{x - z_k}\, f_k}{\sum_k \frac{w_k}{x - z_k}}
  ```

- Chebyshev → uniform, T_cu: polynomial interpolation on the CGL nodes, second-kind
  weights, w_j = (−1)^j δ_j with δ_0 = δ_{n−1} = 1/2 and δ_j = 1 otherwise.
- Restriction R, CGL grid → learning grid: R = T_cu at the chosen s, with no filter,
  applied to f and u alike. It samples the degree-(n − 1) interpolant at the uniform
  nodes, so content above what s resolves aliases onto the learning grid. Phase 5 T1 chose
  it over filtered and cell-average restrictions: the transfer-only error P R u − u is
  dominated by P, and a filter lowers it by less than 10% at s = 32 and 64 (design §12,
  decision 30, D1).
- Uniform → Chebyshev, T_uc: Floater–Hormann interpolation of degree **d = 2** on the
  uniform nodes (N = s − 1), with weights

  ```math
  w_k = (-1)^{k-d} \sum_{i \in J_k} \prod_{\substack{j = i \\ j \ne k}}^{i + d}
  \frac{1}{\lvert \tilde x_k - \tilde x_j \rvert}, \qquad
  J_k = \{\, i : \max(0, k - d) \le i \le \min(k, N - d) \,\}
  ```

  d is chosen on the solution u, the field T_uc acts on (design §12, decision 8). It is the
  prolongation P at every s (decision 30, D1).
- Norms on the Chebyshev grid use tensor-product Clenshaw–Curtis weights w_i, exact for
  polynomials of degree ≤ n − 1; in 2D:

  ```math
  \lVert v \rVert_{L^2(\Omega)}^2 \approx \sum_{i, j} w_i\, w_j\, v(x_i, y_j)^2
  ```

  Norms on the uniform grid stay `LpLoss` (§11).
- Boundary norm (error 5, 2D; `metrics::poisson`): the sum over the four edges of each
  edge's integral with the 1D Clenshaw–Curtis weights w_a. A corner node belongs to both
  its edges and is counted once per edge. The relative boundary RMS normalises by the
  perimeter 8 against the area 4, with û = T_uc(prediction) on the edges' CGL nodes:

  ```math
  e_5 = \frac{\sqrt{\tfrac{1}{8} \sum_{\text{edges}} \sum_{a} w_a\, \hat u^2}}
             {\sqrt{\tfrac{1}{4} \sum_{i, j} w_i\, w_j\, u^2}}
  ```

  The max ratio max_∂Ω |û| / max_Ω |u| on the CGL nodes is reported beside it.
- Reference data (nodes, transfer matrices, solver output, dataset files) are f64 on the
  host; the model sees f32 after normalisation (§8, §10).

### Three dimensions (version 3)

The 3D objective (design `docs/design/3d-chebyshev-laplace-fno.md`) uses the same grids on
Ω = [−1, 1]³ in place of [−1, 1]². The nodes, the uniform grid, s and the 1D transfer
matrices above hold per axis; these statements replace the 2D formulas (T F Tᵀ, the sum
over i, j, the four edges) at rank 3 and apply to rank 3 only. §1 and §2 are already rank-generic: an `FNO<5>` gets
`[data, z, y, x]`.

- Fields are stored 'ijk': `F[i, j, k] = f(x_i, y_j, z_k)`, the axes x, y, z in that
  order, on the CGL grid and the uniform grid alike, n (or s) points on every axis.
- Transfers apply the same 1D matrix T (T_cu, R or T_uc) along x, then y, then z, the
  order of the 2D T F Tᵀ (along x, then y).
- The Clenshaw–Curtis norm takes the tensor weights over three axes:

  ```math
  \lVert v \rVert_{L^2(\Omega)}^2 \approx \sum_{i, j, k} w_i\, w_j\, w_k\, v(x_i, y_j, z_k)^2
  ```

- Boundary norm (error 5 in 3D): the sum over the six faces of each face's integral with
  2D tensor Clenshaw–Curtis weights in the face's two coordinates. A node on an edge or
  a corner belongs to every face that contains it and is counted once per face, so each
  face's quadrature is complete on its own. The relative boundary RMS normalises by the
  total face area 24 against the volume 8, with (a, b) the face's nodes in its two
  coordinates and û taken there:

  ```math
  e_5 = \frac{\sqrt{\tfrac{1}{24} \sum_{\text{faces}} \sum_{a, b} w_a\, w_b\, \hat u^2}}
             {\sqrt{\tfrac{1}{8} \sum_{i, j, k} w_i\, w_j\, w_k\, u^2}}
  ```

- Laplace (Δu = 0, u = g on ∂Ω; proposal §3.4, D6, D7). Faces are numbered f = 0, …, 5:
  x = −1, x = +1, y = −1, y = +1, z = −1, z = +1 (normal axis ⌊f / 2⌋, at −1 for even
  f). A face's two coordinates are the other two axes in ascending order, the first
  indexed by k. g on face f is the 2D sine series Σ_{k,l=1}^{K} c_kl φ_k φ_l of design §3.3's
  2D GRF, so it vanishes on every edge.
- Draw order: a sample's standard normals fill a block [6, K_MAX, K_MAX] from one
  ChaCha8 stream (stream 4, seeded by the sample's seed) in row-major order, face-major:
  ξ_kl of face f is draw number (f · K_MAX + k − 1) · K_MAX + l − 1, and a truncation K
  uses each face's leading K × K block.
- Input (D6): one channel, the blend b = Σ_f g_f(p, q) (1 ± r)/2 of the six faces' data
  along their normals r, (1 − r)/2 on a face at −1 and (1 + r)/2 at +1. It equals g on
  ∂Ω because the face data vanish on the edges. A Laplace dataset file stores b as `g`
  and the solution as `u`, both [N, n, n, n] 'ijk', with `x`, `y`, `z`.
- Boundary norm (error 5 for Laplace): relative to g on ∂Ω, in the face quadrature
  above (the face area cancels):

  ```math
  e_5 = \frac{\sqrt{\sum_{\text{faces}} \sum_{a, b} w_a\, w_b\, (\hat u - g)^2}}
             {\sqrt{\sum_{\text{faces}} \sum_{a, b} w_a\, w_b\, g^2}}
  ```

  The max ratio max_∂Ω |û − g| / max_∂Ω |g| is reported beside it.

### Verification
Tests marked † need the `datagen` feature (named `chebyshev` before Phase 4s T16).
- CGL nodes and Clenshaw–Curtis weights (Phase 1 T1):
  `cgl_nodes_ascending_match_rlst_reversed`†, `clenshaw_curtis_exact_on_polynomials`†.
- Grids and transfers (Phase 2 T1, `chebyshev::transfer`):
  `uniform_grid_has_endpoints_and_n_minus_1_points`,
  `cgl_closed_form_is_ascending_and_antisymmetric`, `cgl_closed_form_matches_nodes`†,
  `cheb_bary_weights_match_closed_form`†, `cheb_to_uniform_matches_rlst_barycentric`†,
  `fh_reproduces_polynomials_to_degree_d`, `coincident_target_gives_unit_row`,
  `transfers_preserve_ij_layout`.
- Learning grid s ≠ n − 1 (Phase 5 T2, `chebyshev::transfer`):
  `restriction_exact_on_resolved_mode`, `restriction_rows_sum_to_one`,
  `transfers_preserve_ij_layout_at_any_s`, `transfers_with_s_panic_below_min_s`,
  `transfers_with_s_panic_below_min_n`; `transfers_round_trip_matches_manual_recipe`
  keeps `Transfers::new` bit for bit.
- 2D boundary norm (`metrics::poisson`): `boundary_offset_is_measured`.
- 3D transfers (3D CL1.2, `chebyshev::transfer`): `apply_nd_preserves_ijk_layout`,
  `apply_nd_on_separable_field_is_tensor_of_1d`,
  `transfers_round_trip_3d_exact_on_quadratics`, `restriction_exact_on_resolved_mode_3d`,
  `to_uniform_all_nd_matches_per_sample`; `rank_two_is_bit_identical_to_2d` keeps the 2D
  transfers bit for bit.
- 3D Clenshaw–Curtis norm (3D CL1.2, `chebyshev::clencurt`):
  `cc_norm_sq_nd_integrates_3d_polynomials`, `cc_rel_l2_error_nd_known_pair_3d`,
  `cc_rel_l2_error_nd_follows_permuted_axes`; `rank_two_is_bit_identical_to_2d` keeps the
  2D norms bit for bit.
- 3D errors and boundary norm (3D CL1.3, `metrics::poisson`):
  `nd_errors_match_direct_computation`, `nd_exact_prediction_has_only_transfer_error`,
  `nd_boundary_offset_is_measured`, `nd_u_norm_is_the_cc_norm`,
  `nd_boundary_at_rank_two_matches_2d`; `nd_rank_two_is_bit_identical_to_2d` keeps the 2D
  errors bit for bit.
- Laplace faces, draws and input (3D CL5.1a, CL5.1c, `pde::poisson::laplace3d`,
  `laplace_dataset3d`, `data::loaders::poisson`): `draw_order_is_face_major`†,
  `face_coeffs_are_the_2d_draws`†, `stream_differs_from_2d_and_3d`†,
  `extension_equals_g_on_boundary`†, `blend_equals_g_on_the_faces`†,
  `blend_is_linear_along_the_normal`†, `write_and_load_round_trip`†,
  `laplace_loader_reads_g`. The Laplace boundary norm's tests land with its code (CL5.1d).
