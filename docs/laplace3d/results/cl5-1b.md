# CL5.1b Discrete-lifting solver: measurements

2026-12-03, the Mac (M2 Pro; host f64, ndarray and RLST, `--features datagen`, debug build).
Plan: `docs/laplace3d/tasks/CL5.1b.md`. Code: `CollocationSolver3d::solve_laplace`
(`src/neural_operators/pde/poisson/collocation.rs`). Printed by
`cargo test --features datagen --lib neural_operators::pde::poisson::collocation::tests::solver_3d_laplace -- --nocapture`;
deterministic.

## Against CL5.1a's closed form

g = `laplace3d::extension` on the CGL cube with its interior zeroed (the solver sees only
the faces), seed 3; errors of `solve_laplace` against the full `extension`, relative max and
3D CC L².

| K | n = 17 | n = 33 | n = 65 |
| --- | --- | --- | --- |
| 4 | 4.9e-8 / 2.6e-8 | 5.3e-14 / 6.9e-14 | 4.0e-13 / 5.7e-13 |
| 8 | 2.0e-4 / 1.4e-4 | 1.4e-13 / 8.3e-14 | 3.8e-13 / 5.6e-13 |
| 16 | 1.9e-2 / 2.0e-2 | 7.6e-6 / 3.3e-6 | 3.4e-13 / 5.6e-13 |
| 32 | 4.0e-2 / 4.6e-2 | 8.5e-3 / 5.8e-3 | 3.2e-8 / 9.7e-9 |

(max / L²)

- **The f64 floor from n = 33** (≤ 1e-12, asserted) wherever K ≤ (n − 1)/4: K ≤ 8 at
  n = 33, K ≤ 16 at n = 65. This is the same K-to-n ratio as CL2.1's Poisson closed-form
  check (K = 8 at 33, 16 at 65). The floor rises slowly with n (5e-14 to 4e-13), as for A3 on
  Poisson.
- **At the production truncation K = (n − 1)/2** (D7) the floor is not reached: 7.6e-6 at
  n = 33 (K = 16) and 3.2e-8 at n = 65 (K = 32, asserted ≤ 1e-7). Face mode (k, l) decays
  into the cube as e^{−κs}, κ = (π/2)√(k² + l²), up to about 71 at K = 32: a boundary layer
  of width about 1/κ that 65 CGL nodes resolve only to about 1e-8. A3 does not reach the
  floor at Poisson's production K either (`results/cl3-2.md`, "The label-check rule": about
  4e-7 at n = 33 and 4e-10 at n = 65); Laplace is about 25× further from it at n = 65 in the
  CC norm.
- Scaled residual of the full collocation Laplacian at the interior nodes: 3.9e-17, 9.9e-17,
  1.5e-16 at n = 9, 17, 33 (K = 4); the solve is exact for the discrete problem, so the
  errors above are the discretisation's.
- Non-cubic grid [33, 41, 49], K = 4: 2.0e-13 max (each axis its own size, so an axis mix-up
  cannot pass).
- Faces of the output equal the input's bit for bit.

## For CL5.1c

Poisson's label check (`dataset::LABEL_CHECK_TOL`) is relative CC-L² ≤ 1e-8, enforced for
n ≥ 65 (`results/cl3-2.md`; the 3D Poisson n = 65 split's worst sample 6.2e-10). At n = 65,
K = 32, A3 with the lifting is 9.7e-9 in that norm on seed 3 (3.2e-8 max): inside 1e-8 on
this one sample, with no margin, so over 1,200 samples some would likely fail it. Either
error is about 2e4× below CL4.2's error 2 at s = 32 (2.0e-4). CL5.1b's Q1 asks which labels
CL5.1c uses.
