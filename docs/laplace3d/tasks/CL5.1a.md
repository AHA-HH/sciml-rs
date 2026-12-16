# CL5.1a Face boundary family

Started 2026-12-02 on `laplace3d/cl5-1a`. Roadmap: "CL5.1a Face boundary family. D7: the
face draws, their closed-form harmonic extension (proposal §3.4), the ε_K table."
Proposal: §1.4, §2, §3.3 (the 3D GRF it mirrors), §3.4 (boundary data), §10; decision D7
(signed off at the L4 gate, `gates/L4.md` §7 and §10).

## Goal
The Laplace boundary data of D7 as code: six independent face draws with the 2D GRF's
spectrum on ChaCha8 stream 4, and their exact harmonic extension into the cube, the oracle
CL5.1b's solver and CL5.1c's label check are measured against.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"the extension is harmonic and equals g on ∂Ω to the f64 floor; ε_K measured per K."

Proposal §3.4: "Draw g on each face as a 2D sine series in the face's two coordinates, e.g.
on z = 1: g = Σ c_kl φ_k(x) φ_l(y). It vanishes on every edge … each term has the exact
harmonic extension φ_k(x) φ_l(y) sinh(κ(z + 1)) / sinh(2κ), κ = (π/2)√(k² + l²)." "Face
draws (D7): each face an independent 2D draw with the 2D GRF's spectrum (τ = 3, α = 2,
K = (n − 1)/2 per face axis), on ChaCha8 stream 4 with the 2D seed numbering; ε_K of the
face series measured before the datasets are written."

## Read first
`src/neural_operators/pde/poisson/grf.rs` (2D spectrum, `forcing_coeffs`, `sine_basis`,
`eps_k`), `grf3d.rs` (stream 3, the pattern this module follows),
`chebyshev/{differentiation,tensor}.rs` (`diff2_matrix`, `apply_nd`, for the harmonic test).

## Changes
One new module, `src/neural_operators/pde/poisson/laplace3d.rs` (behind `datagen`, as all of
`pde/`), named by the 3D rule A; registered in `pde/poisson/mod.rs`.

- `STREAM = 4`, `RNG` (the sidecar string, the 2D pins).
- Faces in the order x = −1, x = +1, y = −1, y = +1, z = −1, z = +1 (face f: normal axis
  f / 2, side f % 2). Each face's two coordinates are the other two axes in ascending order
  (on z = ±1: (x, y), as the proposal's example).
- `draw_xi(seed) -> Array3 [6, K_MAX, K_MAX]`: one ChaCha8 stream, the six faces' K_MAX²
  normals one face after another, each face row-major as `grf::draw_xi` (nested in K).
- `face_coeffs(xi, k) -> Array3 [6, K, K]`: per face `grf::forcing_coeffs` (the 2D spectrum
  and normalisation: each face's g has unit expected mean square).
- `extension(c, xs, ys, zs) -> Array3 [n_x, n_y, n_z]`: the harmonic u, Σ over faces and
  modes of φ_k φ_l h_kl along the normal, h = sinh(κ t)/sinh(2κ), t the distance from the
  opposite face, written as e^{κ(t − 2)}(1 − e^{−2κt})/(1 − e^{−4κ}) (no overflow at any
  K; exactly 1 at t = 2). Per normal node: S_p (C ∘ H_r) S_qᵀ, O(K² n² + K n³) per face.
- `face_values(c, f, ps, qs)`: g on face f, the 2D series `grf::evaluate` (no new code: the
  tests call `grf::evaluate` directly; not a public function).
- `eps_k_u(k)`: ε_K of u, 1 − T_K / T_∞ with T_K = Σ_{k,l ≤ K} λ_kl m(κ_kl), m(κ) the mean
  square of h over the normal (closed form, stable). ε_K of g is the 2D `grf::eps_k`
  exactly (each face is a 2D draw), so it gets no new function.
- Public API: those items and `FACES`, documented in the `grf3d` style. Conventions: none
  changed (CONVENTIONS §12's 'ijk' storage; the ‖g‖ boundary norm is CL5.1c's change).

## Tests that prove it
In `laplace3d.rs`'s `mod tests` (`cargo test --features datagen`):
1. `extension_matches_direct_sum`: the fast evaluation against a per-point sum with the
   plain sinh formula, n = 9, 7, 5, K = 4; ≤ 1e-14 relative (checks the axis permutations
   and the stable h).
2. `extension_equals_g_on_boundary`: on each of the six faces, u restricted equals that
   face's `grf::evaluate` at the CGL nodes, n = 33, K = 16; the f64 floor, ≤ 1e-14 × max|g|
   (other faces' terms vanish there only up to sin(kπ) ≈ 1e-16 k).
3. `extension_is_harmonic`: Δu by `diff2_matrix` along each axis (`apply_nd`) at the
   interior nodes, relative to Σ|c| κ² (the size of each term's Laplacian), at the spectral
   floor: tolerance set from the measured value with a 10× margin, printed.
   An independent check: the 7-point stencil at three interior points, O(h²) (as
   `grf3d::solution_3d_solves_poisson`).
4. `draws_are_nested_per_face`, `draw_order_is_face_major`, `stream_differs_from_2d_and_3d`
   (stream 4 against `grf::draw_xi` and `grf3d::draw_xi`), reproducibility.
5. `eps_k_table`: prints ε_K of g (`grf::eps_k`) and of u (`eps_k_u`) at K = 8, 16, 32, 64;
   asserts ε_K of u below ε_K of g and falling with K; T_∞ from a K = 2000 sum, its
   convergence shown by comparing with 1000 (printed). The table goes to the results file.

## Checks
`/verify` (fmt, the CI clippy jobs, `cargo clippy --all-targets`, `cargo doc`, `cargo test`,
`cargo test --features datagen`). No backend-sensitive code: no metal or `gpu_parity`.

## VM runs
None.

## Constraints and risks
- Constraint 1: no 2D code edited; `grf` is read (its `forcing_coeffs`, `evaluate`,
  `sine_basis`), not changed. The 2D and 3D Poisson streams (0, 3) untouched; the
  stream-separation test shows stream 4 differs.
- ε_K of g at n = 33 (K = 16) is 1.9e-2, above the 2D tolerance 5e-3 (D7's spectrum is the
  2D one); n = 65 (K = 32) is 4.9e-3, within it. n = 33 is for tests and Mac runs (D5), so
  this is reported, not acted on.
- Results: `docs/laplace3d/results/cl5-1a.md` (the ε_K table and the measured floors).

## Pending runs
None.

## Open questions
None.
