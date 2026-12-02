# CM2.4b `FourierDiff` options

Started 2026-12-02 on `operators/cm2-4b`. Roadmap: "CM2.4b `FourierDiff` options. `use_fc`
(Legendre or Gram, `fc_degree`, `fc_n_additional_pts`), `low_pass_filter_ratio`, the mixed
`derivative` and `compute_multiple_derivatives`. *Done when:* each against 2.0.0 fixtures
within D3 (f32; f64 `#[ignore]`d as CM1.6c's, Flex's f32 twiddles). *Needs:* CM2.4a. Also
CM2.4a's code-quality findings: one helper for the contraction along an axis shared by
`FourierContinuation::extend` and `MatrixDiff::partial` (F1, `MatrixDiff` bit for bit
unchanged), and the extension matrix uploaded once per axis length rather than on every
`extend` (F6), as `FourierDiff` will call it every step." CM2.4's *Needs: M1* waived by the
author 2026-12-02. Proposal: §10; §1.4, §2, §5, §6.4. D1, D2, D3 (as amended 2026-11-25), D8.

## Goal

2.0.0's `FourierDiff` options left out by CM1.6c (`neuralop/losses/differentiation.py`):
Fourier continuation for non-periodic fields, the low-pass filter, and derivatives of mixed
order, matching 2.0.0 on committed fixtures within D3.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- Roadmap: "each against 2.0.0 fixtures within D3 (f32; f64 `#[ignore]`d as CM1.6c's,
  Flex's f32 twiddles)"; F1 with `MatrixDiff` bit for bit unchanged; F6.
- D3 (amended 2026-11-25): 1e-5 in f32; f64 tests through an FFT `#[ignore]`d with the
  measured error recorded.
- Proposal §1.4 constraint 1: every existing FNO output bit for bit identical (no FNO code
  is touched). Every existing `FourierDiff` output is also kept bit for bit: with neither
  option set, `partial` runs CM1.6c's code unchanged.

## Read first

- 2.0.0 `FourierDiff` (`_compute_multiple_derivatives_{1,2,3}d`).
- `losses/differentiation.rs` (`FourierDiff`, `MatrixDiff`), `layers/fourier_continuation.rs`,
  `utils/fft.rs` (`icfft_full_spectrum`), `tests/parity_losses_common/`,
  `tools/parity/generate_losses.py`.

## Changes

- `losses/differentiation.rs`, `FourierDiff<D>`: new public fields `fc:
  Option<FourierContinuation>` (2.0.0's `use_fc`, `fc_degree`, `fc_n_additional_pts`: a
  caller builds `FourierContinuation::legendre(4, 50)` or `::gram(4, 50)`, 2.0.0's
  defaults) and `low_pass_filter_ratio: Option<f64>`; `FourierDiff::new(l)` (both `None`);
  no longer `Copy` (the five struct literals in tests become `new`).
  - `derivative(u, orders: [usize; D])` and `derivatives(u, &[[usize; D]])` (2.0.0's
    `derivative`, `compute_multiple_derivatives`): any orders, 0 included.
  - As 2.0.0: with `fc`, every spatial axis is extended, each length scaled by
    (n + n_added) / n, and every axis restricted after. In 1D `rfft`/`irfft`, the filter
    zeroing the bins from ⌊bins · r⌋. In 2D and 3D the full complex transform over the
    spatial axes, the real part of the inverse, and 2.0.0's filter as written: indices from
    ⌊n · r⌋ zeroed along each axis, negative frequencies included, with the cutoffs of x and
    y exchanged (x is cut at ⌊n_y · r⌋, y at ⌊n_x · r⌋). Mirrored for parity, documented.
  - `GridDiff::partial` runs CM1.6c's code when neither option is set (outputs unchanged bit
    for bit) and `derivative` otherwise, so `laplacian`, `gradient`, … take the options.
  - Departure: the domain scale uses the points the continuation adds; 2.0.0 uses the
    requested `fc_n_additional_pts`, which differs only for `FCGram` with an odd count
    (rounded down), where 2.0.0's length is off by one point. Not covered by a fixture.
- F1: `layers/fourier_continuation.rs` gains `pub(crate) fn contract_axis(u, dim, m_t)` and
  `upload_transposed(m, device)`; `extend` and `MatrixDiff::{new, partial}` call them (the
  same op sequence: `MatrixDiff` bit for bit unchanged, its tests unedited).
- F6: `FourierContinuation` keeps the uploaded transposed matrix per (axis length, device)
  (an `Arc<Mutex<…>>`, shared by clones; `PartialEq` dropped, unused); `n_additional_pts()`.
- `tools/parity/generate_losses.py`: `fourier_diff_options_{f32,f64}`.
- Conventions: none.

## Tests that prove it

- Parity (`fourier_diff_options_*`, fields `u<d>` (2, 2, *grid) on the CM1.6c grids 32,
  16 × 15, 8 × 6 × 5, L = (2, 3, 1.5)), per D = 1–3: `use_fc="Legendre"` and `"Gram"`
  (degree 4, 50 points): `dx` orders 1, 2, `dy`, the Laplacian; 1D Legendre degree 3, 21
  points; `low_pass_filter_ratio=0.5` alone and with Legendre; `derivative` at mixed orders
  ((2,), (1, 1), (1, 0, 2)) and `compute_multiple_derivatives` ((1, 2, 3); ((1, 0), (0, 2),
  (1, 1))). f32 within D3, the configurations with continuation within the bound of
  "Open questions"; f64 `#[ignore]`d, its error recorded (1.5e-7, Flex's f32 twiddles).
  Control: the 1D Legendre derivative on a domain scaled by one point too many fails the
  bound. Inputs: smooth non-periodic fields (sums of products of sines at non-periodic
  frequencies) on grids of at least 2d points per axis, 32, 24 × 19, 10 × 9 × 8: on random
  inputs the continuation extrapolates noise and 2.0.0's own f32 and f64 differ by O(1).
- Unit: `derivative` with one nonzero order equals `partial` without options (1e-5), order
  (0, 0) the identity; `derivatives` equals `derivative` one by one, bit for bit; the 1D
  low-pass filter removes a high mode (closed form); Legendre continuation differentiates
  t² on [0, 1) within 5e-3 (measured 2.2e-3) where the periodic path is off by more than 1;
  `extend` uploads each length once, clones sharing the uploads.
- Bit identity: the existing `FourierDiff` and `MatrixDiff` tests and parity tests pass
  unedited but for the five `FourierDiff { l }` literals; `fno_bit_identity`'s dumps against
  `main`.

## Checks

`/verify`; `uv run --locked python generate_losses.py --check`; `--features metal` for the
touched tests and `gpu_parity`. `CARGO_TARGET_DIR=~/sciml-rs-target/cm2-4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: no FNO or `training/` change (`training/` is held by optimisers CO3.3).
- Risk: Burn's `cfft` along non-last axes on Metal (the Bluestein bug): every transform
  runs on the last axis, swapped there and back, as `utils/fft.rs` does.

## Pending runs

None.

## Open questions

- The f32 bound with Fourier continuation. Signed off 2026-12-02 by the author: in f32,
  the use_fc configurations against 2.0.0's f32 fixture within 2e-3, with the control test
  showing a one-point domain-scaling error fails it; every configuration without
  continuation stays at D3; the f64 test `#[ignore]`d as in CM1.6c with its error recorded. Measured on the
  fixture: ours against 2.0.0's f32 at most 9.5e-4 (1D `low_pass_legendre` dx2), 2D 1.0e-4,
  3D 8.7e-4; 2.0.0's own f32 against its f64 on the same keys 2e-5 to 1.2e-3 (k² times f32
  rounding on n + 50 points). Recommended and implemented: those configurations within 2e-3
  (`FC_DIFF_BOUND`); a domain one point too long gives about 1e-2. The rest within D3
  (≤ 1.0e-6).

- The departure above (Gram with an odd count: the actual added points scale the domain).
- 2.0.0's 2D/3D low-pass filter is mirrored as written (exchanged cutoffs, a one-sided mask
  whose real part halves the kept negative-frequency modes); a corrected filter would be an
  opt-in option of its own task.
