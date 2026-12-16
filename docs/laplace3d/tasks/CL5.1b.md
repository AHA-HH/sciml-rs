# CL5.1b Discrete-lifting solver

Started 2026-12-03 on `laplace3d/cl5-1b`. Roadmap: "CL5.1b Discrete-lifting solver. A3 with
the boundary columns moved to the right-hand side." Proposal: §1.4, §2, §3.4 ("Discrete
lifting (proposed for the solver)"), §5 (A3), §10.

## Goal
Solve Δu = 0 on [−1, 1]³, u = g on ∂Ω, with A3: g on the boundary nodes, the boundary
columns of the collocation Laplacian moved to the right-hand side, the interior solve A3's.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"CL5.1a's closed form reached to the f64 floor from n = 33."

Proposal §3.4: "Put g on the boundary nodes and move the boundary columns of the 3D
collocation Laplacian to the right-hand side; the interior solve is A3 unchanged. No
continuous G is needed." §5: "convergence to the f64 floor in n, measured in the max norm
and in the 3D CC norm."

## Read first
`pde/poisson/collocation.rs` (`CollocationSolver3d`, its 3D tests, `rel_max`, `errors3`),
`pde/poisson/laplace3d.rs` (`extension`, `face_coeffs`, `draw_xi`), `chebyshev::diff2_matrix`.

## Changes
`pde/poisson/collocation.rs` only:
- `CollocationSolver3d` gains a private field, the two boundary columns of D² per axis at the
  interior rows, `[n_a − 2, 2]` (D²_a[1..n_a − 1, {0, n_a − 1}]), built in `new`.
- `CollocationSolver3d::solve_laplace(g: ArrayView3) -> Array3`: reads g on the six faces of
  an `[n_x, n_y, n_z]` array (its interior ignored), forms
  r = Σ_a Σ_{b ∈ {0, n_a − 1}} D²_a[int, b] g|_{a = b} on the interior (edges and corners
  never enter: interior rows of one axis meet only face-interior nodes), and returns u with
  u_int = `solve(r)` and u = g on the boundary nodes, bit for bit. In the interior rows,
  Δ_int u_int + r = 0, so −Δ_int u_int = r, which is what `solve` solves.
- Module and type docs name the Laplace path. No public API removed or changed; `solve` and
  `solve_full` untouched. Conventions: none.

## Tests that prove it
In `collocation.rs`'s 3D tests (`cargo test --features datagen`):
1. `solver_3d_laplace_closed_form_reaches_floor`: g = `laplace3d::extension` on the CGL grid
   with its interior zeroed (so the solver can only use the boundary), against the full
   `extension`; relative max and 3D CC L² errors ≤ 1e-12 from n = 33 for the K the grid
   resolves, the convergence in n printed for K = 4, 8, 16 (n = 17, 33, 65), and spectral
   decay asserted.
2. `solver_3d_laplace_keeps_boundary`: the output's six faces equal the input's bit for bit.
3. `solver_3d_laplace_residual_at_round_off`: the full collocation Laplacian (full D² along
   each axis) of the returned u at the interior nodes, scaled as
   `solver_3d_residual_at_round_off`, ≤ 1e-14.
4. `solver_3d_laplace_wrong_shape_panics`.
The existing A3 and 2D solver tests unedited (constraint 1, and A3's Poisson path).

## Checks
`/verify`: fmt, the CI clippy jobs, `cargo clippy --all-targets`, datagen clippy, `cargo doc`,
`cargo test`, `cargo test --features datagen`. No backend code: no metal or `gpu_parity`.

## VM runs
None.

## Constraints and risks
- Constraint 1: the 2D `CollocationSolver` is not touched; `CollocationSolver3d::solve` and
  `solve_full` are unchanged (one private field added), so the 3D Poisson labels are
  unchanged too; their tests stay unedited.
- Risk: at the production K = (n − 1)/2 the face modes' boundary layers (κ up to
  (π/2)√2 K) may not be resolved at n = 33; the floor is then reached from n = 33 at a
  smaller K. Measured and reported for CL5.1c (which K and n its label check uses).
- Results: `docs/laplace3d/results/cl5-1b.md` (the convergence table).

## Pending runs
None.

## Open questions
- **Q1 (for CL5.1c, not blocking this task).** At the production K = (n − 1)/2, A3 with the
  lifting is 7.6e-6 from the closed form at n = 33 (K = 16) and 9.7e-9 CC-L² (3.2e-8 max) at
  n = 65 (K = 32): the face modes' boundary layers (κ up to about 71) are not fully resolved
  (`results/cl5-1b.md`). Poisson's label check, CC-L² ≤ 1e-8 from n = 65, would pass this one
  sample with no margin. Recommended: **the closed form as the Laplace labels** (exact, and
  cheaper than A3: O(K² n² + K n³) per face against about 12 n⁴ flops, not timed), with A3's
  lifting as the check at a Laplace tolerance of 1e-7 CC-L² from n = 65. Alternatives: A3
  labels as in Poisson with that 1e-7 check (error 1 about 1e-8, 2e4× below error 2 at
  s = 32); or K = (n − 1)/4 (16 at n = 65), near the floor but with g's ε_K 1.9e-2.
