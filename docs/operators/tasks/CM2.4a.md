# CM2.4a The continuation layer

Started 2026-12-02 on `operators/cm2-4a`. Roadmap: "CM2.4a The continuation layer.
`FCLegendre` and `FCGram` (2.0.0's precomputed matrices for d = 2–8, 50 points, vendored):
the extension matrix, `extend` along any axes, `restrict`. *Done when:* the extension
matrices and `extend`/`restrict` in 1D–3D against 2.0.0 fixtures within D3 (f32 and f64; no
FFT involved). *Needs:* CM0.5, M1 waived as above." CM2.4's *Needs: M1* waived by the author
2026-12-02 (no code dependency on CM1.7 or CM1.8; D6's order otherwise kept for the M1
gate). CM2.4 split 2026-12-02 into CM2.4a (this layer) and CM2.4b (`FourierDiff`'s options):
together over the size rule (two modules plus fixtures and generator, about 1,000 lines).
Proposal: §10; §1.4, §2, §5, §6.4. D1, D2, D3 (as amended 2026-11-25), D8.

## Goal

2.0.0's Fourier continuation (`neuralop/layers/fourier_continuation.py`: `FCLegendre`,
`FCGram`) as one layer in `layers/`, matching 2.0.0 on committed fixtures within D3.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- Roadmap: "the extension matrices and `extend`/`restrict` in 1D–3D against 2.0.0 fixtures
  within D3 (f32 and f64; no FFT involved)".
- D3 (amended 2026-11-25): max |a − e| / max |e| ≤ 1e-5 in f32, ≤ 1e-12 in f64, on the CPU.
- Proposal §5, output parity; §1.4 constraint 1: every existing FNO output bit for bit
  identical (no FNO code is touched).

## Read first

- 2.0.0 `neuralop/layers/fourier_continuation.py` (the wheel in the uv cache; equal to the
  tag's) and the tag's `neuralop/layers/fcgram_matrices/FCGram_data_d{2..8}_c25.npz`
  (absent from the wheel; the copies in `~/Code/neuraloperator` have the tag's git blob
  hashes, checked against the GitHub API 2026-12-02).
- `losses/differentiation.rs` (`MatrixDiff`: a contraction along one axis), `tests/parity_losses_common/`,
  `tools/parity/generate_losses.py`.

## Changes

- `src/neural_operators/layers/fourier_continuation.rs` (new), `layers/mod.rs`:
  `FourierContinuation` with `legendre(d, n_additional_pts)`, `gram(d, n_additional_pts)`
  (the vendored matrices), `gram_from_matrices(d, n_additional_pts, ar_qr, al_ql)` (2.0.0's
  `matrices_path`), `extension_matrix(n)` (`[n + n_additional_pts, n]`, host f64),
  `extend(x, dims)` and `restrict(x, dims)` on any rank, any listed axes (2.0.0's tuple
  `dim`; its integer form is the last n axes, which a caller lists). One struct for 2.0.0's
  base class and two subclasses; the matrix is assembled with 2.0.0's slice assignments in
  its order, so its overlaps for short axes are the same.
- `FCLegendre`'s boundary matrix `Q pinv(X)` is computed in closed form, as the Lagrange
  basis of the 2d fitting nodes evaluated at the continuation nodes: equal to `Q X⁻¹` (any
  polynomial basis), and so to `Q pinv(X)` while no singular value of X falls below
  `rcond · σ_max`. X's condition number at 50 points: 55 (d = 2), 7.1e3 (d = 4), 5.2e4
  (d = 5), 8.2e6 (d = 8), 4.8e12 (d = 20), far from 2.0.0's default `rcond` 1e-15, so `rcond`
  is not offered (named in the feature matrix).
- `src/neural_operators/layers/fcgram_matrices/`: the seven `.npz` files, unchanged, with
  2.0.0's MIT licence notice (`LICENSE`); read by `include_bytes!` and `ndarray-npy`'s
  `NpzReader` (already a dependency; the files are stored, not deflated).
- Departures, each a panic where 2.0.0 does something degenerate: `n_additional_pts < 2`
  (2.0.0's `restrict` then returns an empty tensor), an axis shorter than d (2.0.0's
  negative slice start), `gram` for a (d, c) with no vendored matrices (2.0.0's
  `FileNotFoundError`). `FCGram` rounds an odd `n_additional_pts` down, as 2.0.0 (which
  warns); `FCLegendre` keeps it, as 2.0.0 (one zero row between the middle and the right
  continuation, and `restrict` keeps n + 1 points).
- `tools/parity/generate_losses.py`: `fourier_continuation_{f32,f64}`; `FCGram` given the
  vendored directory as `matrices_path`.
- `tests/parity_losses_common/mod.rs`, `tests/parity_losses{,_f64}.rs`: the checks.
- Conventions: none.

## Tests that prove it

- Closed forms (unit, `fourier_continuation.rs`): the Legendre boundary matrix reproduces a
  polynomial of degree 2d − 1 at the continuation nodes (1e-10); `restrict(extend(x)) == x`
  bit for bit (the identity block); the vendored Gram matrices load for d = 2–8 with shape
  (25, d); panics for d = 9 or 40 points, `n_additional_pts` < 2, a short axis; the gradient
  through `extend` is the extension matrix's column sums.
- Parity (fixtures `fourier_continuation_{f32,f64}`): per configuration (Legendre d = 5,
  n = 50 (2.0.0's defaults); Legendre d = 3, 21 points (odd); Gram d = 5, 50; Gram d = 3,
  51 (rounded down)) the extension matrix for an axis of 20, `extend`/`restrict` on (2, 2,
  20) along the last axis, on (2, 1, 16, 13) along the last two, and on (1, 1, 12, 3, 11)
  along axes 2 and 4. D3 in f32 and f64 (Legendre in f64: within 1e-11 of 2.0.0 and D3 of
  the exact matrix, signed off). Control: Legendre with d = 4 against 2.0.0's d = 5 fails
  D3. FC-Gram's two ends read their own values (`gram_from_matrices`, review F5).

## Checks

`/verify` (fmt, clippy default/`--examples`/`--all-targets`/`--features datagen
--all-targets`, `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`, the
FNO bit-identity dumps); `uv run python generate_losses.py --check` in `tools/parity/`.
`CARGO_TARGET_DIR=~/sciml-rs-target/cm2-4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: no FNO, training or existing loss code changes; a new module only.
- `training/` is held by optimisers CO3.3: not touched.
- Risk: f64 parity of the Legendre matrix: 2.0.0's `pinv` carries an error of about
  cond(X) · ε (≈ 6e-12 at d = 5) that the closed form does not; measured, and if above
  1e-12 the bound becomes a question for sign-off.

## Pending runs

None.

## Open questions

- The f64 bound on Legendre against 2.0.0. Signed off 2026-12-02 by the author: in f64,
  FCLegendre outputs against 2.0.0 within 1e-11 (cond(X)·ε at d = 5), plus an
  exact-arithmetic matrix key in the fixture checked within D3 (1e-12); FCGram stays at D3. Measured: ours
  against 2.0.0 3.2e-12 on the outputs (1.9e-12 on the matrix), over D3's 1e-12; against
  the matrix in exact rational arithmetic (a fixture key, `ext_mat_exact`) ours is 5.9e-16
  and 2.0.0's 1.9e-12 (d = 5; 6.2e-13 at d = 4, 3.6e-10 at d = 8): the gap is 2.0.0's
  `pinv`, cond(X) · ε. Recommended and implemented: Legendre in f64 within 1e-11 of 2.0.0
  (`LEGENDRE_BOUND_F64`) and within D3 of the exact matrix; Gram and all f32 at D3.
- Vendoring 2.0.0's seven Gram matrix files (17 kB, MIT, notice kept beside them) in `src/`.
