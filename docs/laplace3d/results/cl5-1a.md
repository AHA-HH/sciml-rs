# CL5.1a Face boundary family: measurements

2026-12-02, the Mac (M2 Pro; host f64, ndarray, no Burn backend), commit of this task's
code (`laplace3d/cl5-1a`). Plan: `docs/laplace3d/tasks/CL5.1a.md`. Module:
`src/neural_operators/pde/poisson/laplace3d.rs`. Every number below is printed by a test
(`cargo test --features datagen --lib neural_operators::pde::poisson::laplace3d -- --nocapture`); the runs are
deterministic.

## The closed form against the acceptance

| Check | Test | Measured | Tolerance |
| --- | --- | --- | --- |
| u = g on ∂Ω, six faces, n = 33, K = 16, seed 7 | `extension_equals_g_on_boundary` | worst 1.1e-15 relative to max \|g\| (three faces exactly 0) | 1e-14 |
| Δu = 0, CGL D² along each axis, interior nodes, n = 33, K = 4, seed 2 | `extension_is_harmonic` | 1.5e-10 against Σ\|c\|κ² = 809.5, 1.9e-13 relative | 2e-12 |
| Δu = 0, 7-point stencil, h = 1e-3, three points, K = 8, seed 9 | `extension_solves_laplace_by_stencil` | 7.9e-5 against 3917.1, 2.0e-8 relative (O(h²) bound 2.6e-5) | 1e-6 |
| Fast evaluation against the plain sinh sum, n = 9 × 7 × 5, K = 4 | `extension_matches_direct_sum` | 6.9e-16 against max 3.55 | 1e-14 |
| m(κ), the profile's mean square, against Simpson | `profile_mean_square_matches_quadrature` | agree to 12 digits at κ = 2.2, 5, 13.4 | 1e-10 |

D² is the spectral floor for a second derivative on 33 CGL nodes (about n⁴ ε of |u|); the
stencil, independent of D², agrees within its O(h²) truncation.

## ε_K per K

g on each face is a 2D draw with the 2D GRF's spectrum (τ = 3, α = 2), so its ε_K is
`grf::eps_k`, the 2D table. ε_K of u is the expected fraction of u's L²(Ω) energy outside the
truncation: 1 − T_K / T_∞, T_K = Σ_{k,l ≤ K} λ_kl m(κ_kl), m(κ) the mean square over the
normal of sinh(κt)/sinh(2κ) (about 1/(4κ) for large κ). T_∞ = 1.260883664990e-3 (sums to
1000 and 2000, K⁻³ tail extrapolated; the tail beyond 2000 is 1.0e-9 relative).

| K | n (K = (n − 1)/2) | ε_K of g (2D) | ε_K of u |
| --- | --- | --- | --- |
| 8 | 17 | 6.58e-2 | 1.16e-2 |
| 16 | 33 | 1.86e-2 | 1.72e-3 |
| 32 | 65 | 4.92e-3 | 2.32e-4 |
| 64 | 129 | 1.26e-3 | 3.00e-5 |

- At n = 65 (K = 32, the training stage) g meets the 2D tolerance 5e-3 (4.92e-3) and u is
  20× inside it.
- At n = 33 (K = 16, tests and Mac runs, D5) g's truncation is 1.86e-2, above 5e-3; u's is
  1.72e-3, within it. u's tail falls as K⁻³ (each face mode's energy is damped by the 1/κ
  boundary layer), g's as K⁻².
