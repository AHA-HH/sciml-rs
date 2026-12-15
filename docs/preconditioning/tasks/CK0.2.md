# CK0.2 The HODLR core

Started 2026-12-14 on `preconditioning/ck0-2`. Roadmap: "CK0.2 The HODLR core.
`src/neural_operators/hmatrix/` (proposal §6, D6): `ClusterTree` (tensor-grid bisection),
`Hodlr` (`from_dense`, `apply`, `solve` by recursive Woodbury, `to_dense`), `peel`
(construction from a product closure and designed probes)." Proposal
(`docs/design/ntk-preconditioning.md`, draft 0.2): §10; §6, §9, §5.1–§5.2, §3 (host linear
algebra), D6. The side track's `docs/design/fitted-residual-preconditioner.md` §5.2 and §6
(its CF0.1 adds `hmatrix::fit` next).

## Goal

A host-f64 HODLR module, behind `datagen`, that builds a HODLR matrix from a dense one or
from products with a symmetric matrix, and applies, solves and densifies it; its API also
carries CF0.1's fit from data pairs without containing it.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "proposal §9's tests: `from_dense` then `to_dense` of a planted HODLR matrix exact
to 1e-12; `apply` and `solve` against dense products and LAPACK solves; `peel` recovers a
planted HODLR matrix from (k + p)(levels + 1) designed products to 1e-10; no existing module
imports it."

Proposal §9: "**HODLR core:** `from_dense` then `to_dense` of a planted HODLR matrix is exact
to 1e-12; `apply` and `solve` against dense products and LAPACK solves; `peel` recovers a
planted HODLR matrix from (k + p)(levels + 1) designed products to 1e-10."

Corrected 2026-12-15 (the author, Open question 1): `peel` recovers a planted **symmetric**
HODLR matrix from 2(k + p)·levels + leaf size designed products to 1e-10. The quotes above
are the texts as they stood when the task started; the roadmap and §9 now carry the
correction.

## Read first

- Proposal §3 (host linear algebra: LAPACK through `datagen`, `gesvd` not `gesdd`), §5.2
  (K̄ built by peeling, applied densely), §6, §9; D6.
- Side track §5.2: the cluster tree of the 127² interior CGL nodes by alternate bisection,
  leaves of about 64 nodes, rank-k off-diagonal blocks; the two fitting routes, "fit then
  compress" (a dense fit, then a truncated SVD per block) and "fit in structure" (ALS over
  the blocks' factors).
- `metrics/pod.rs` (the `gesvd` call through RLST's raw interface, column-major buffers);
  RLST 0.9's `dense/linalg/lapack/interface/{gesvd,getrf,getrs}.rs`.
- `pde/poisson/grf.rs` (ChaCha8 + `StandardNormal`, the crate's seeded Gaussian draws).

## Changes

One new module, `src/neural_operators/hmatrix/`, declared in `neural_operators/mod.rs` as
`#[cfg(feature = "datagen")] pub mod hmatrix;`. It imports nothing from `models/`,
`training/` or `optim/`, and nothing imports it. Host f64, ndarray, LAPACK through RLST.

- `tree.rs`: `ClusterTree::new(shape: &[usize], leaf_size)`: a tensor grid of any rank,
  points in row-major order (CONVENTIONS §12's 'ij' storage: point (i, j) is i·b + j); every
  level bisects every cluster along one axis, the one whose smallest extent over the level's
  clusters is largest (ties to the lowest axis), so no cluster is split into an empty half
  and a square grid alternates x, y; halves floor/ceil; uniform depth, the
  fewest levels for which every leaf has at most `leaf_size` points. `levels()`, `len()`,
  `shape()`, `perm()` (tree position → grid index), `inverse_perm()`, `to_tree` / `to_grid`
  (rows between the two orders), `cluster(level, i)` (a range of tree positions; node i of
  level ℓ has children 2i, 2i + 1 at ℓ + 1), `children(level, i)`,
  `leaves()` and `nodes(level)` (iterators over both), `max_leaf_size()`.
- `hodlr.rs`: `LowRank { u, v }` (U Vᵀ, public fields; `apply`, `to_dense`, `transpose`,
  `truncated`), `Truncation { max_rank, rel_tol }`
  (keep σ_i > rel_tol · σ_1 of the block, at most `max_rank`), and `Hodlr`:
  `from_dense(a, tree, truncation)` (a truncated `gesvd` per off-diagonal block),
  `from_parts(tree, leaves, blocks)` (shapes checked), `apply(x)` and `solve(b)` on
  `[n, m]` columns in grid order, `solve` by recursive Woodbury (the children solved with
  [b | U] together, leaves by LAPACK LU), `to_dense()`, accessors `tree()`, `leaves()`,
  `blocks()`, `max_rank()`. Blocks are stored per level and node: (A₁₂, A₂₁), rows and
  columns in tree order.
- `peel.rs`: `peel(tree, truncation, oversampling, seed, apply)` for a **symmetric** matrix
  given only by `apply: FnMut(ArrayView2<f64>) -> Array2<f64>` (products on columns in grid
  order): top down, per level two Gaussian probe sets of r = max_rank + oversampling columns,
  one on the first children of every node, one on the second, the known coarser levels
  subtracted; ranges by truncated SVD, the core by the two-sided sketch
  A₂₁ = Q₂ (Q₂ᵀ S₂ (Q₁ᵀ Ω₁)⁺) Q₁ᵀ, A₁₂ = A₂₁ᵀ; then the leaves with identity probes, one
  column per point of the largest leaf. Products: 2r · levels + max leaf size.
- `linalg.rs` (private): the LAPACK calls (`gesvd` thin SVD, `getrf`/`getrs` solve) on
  ndarray, column-major.
- For CF0.1: "fit then compress" is a dense fit, then `from_dense`; "fit in structure"
  updates factors and calls `from_parts`, with `apply` for its residuals. Nothing of the fit
  is added here.
- Root `CLAUDE.md` "Layout": a line for `hmatrix/`.
- Conventions: none changed.

## Tests that prove it

The tree's in `tree.rs`'s `#[cfg(test)] mod tests`, `Hodlr`'s and `peel`'s in
`hmatrix/tests.rs` (as `soap/tests.rs`); planted matrices from a seeded ChaCha8
stream, built with `from_parts`, their dense form by an independent entry-by-entry
assembly from the parts (not `to_dense`).

- Tree: 64 × 64 grid with leaves of 64: 6 levels, every leaf an 8 × 8 box, `perm` a
  permutation, each cluster the disjoint union of its children; 127 × 127 with leaves of
  64: uniform depth, every leaf ≤ 64 points; a 1D shape.
- `from_dense` then `to_dense` of a planted HODLR matrix (rank k = 8, 32 × 32 grid,
  leaves 16): max entry error ≤ 1e-12 × max entry.
- `apply` against the dense product on random columns: ≤ 1e-12 relative; `apply` and
  `solve` again on a 15 × 15 grid (unequal siblings).
- `solve` against a LAPACK solve (`getrf`/`getrs`) of the dense matrix, a planted matrix with
  a shifted diagonal (well conditioned): ≤ 1e-10 relative; and `apply(solve(b)) = b`.
- `peel` of a planted symmetric HODLR matrix (k = 8, p = 4) through a closure that counts
  columns: recovered to 1e-10 relative in max entry, the count equal to the documented
  budget.
- Zero off-diagonal blocks (a block-diagonal matrix, added 2026-12-15 after the second code
  quality review found `peel` panicking on them): `from_dense` and `peel` give rank 0, then
  `to_dense` ≤ 1e-12 and `solve` ≤ 1e-10.
- `from_dense` of a smooth non-HODLR kernel (exp(−|x − y|) on the grid): the max-entry
  error falls with `rel_tol` and stays ≤ `rel_tol` · ‖A‖_∞, the bound the per-block
  truncation guarantees (each block's 2-norm error ≤ `rel_tol` · σ₁(block) ≤ `rel_tol` ·
  ‖A‖₂ ≤ `rel_tol` · ‖A‖_∞ for symmetric A; `rel_tol` is relative to each block's σ₁, so a
  bound relative to the largest entry would not hold: corrected 2026-12-14 from "within 10×
  of `rel_tol` (max entry)").

## Checks

`/verify` (fmt, clippy default and `--features datagen --all-targets`, `cargo test`,
`cargo test --features datagen`, `cargo doc`), and `git grep -n hmatrix -- src examples tests`
showing only the module itself and its `mod` line (nothing imports it).

## VM runs

None.

## Constraints and risks

Constraint 1 (proposal §1.4): a new module that nothing imports; no existing code path
changes, so every output stays bit for bit identical; the existing tests pass unedited.
Behind `datagen`, so the default build is unchanged. Risk: Accelerate's `gesdd` is wrong
(Phase 6), so only `gesvd`. The peeled matrix must be symmetric (the NTK's K̄ is); a
nonsymmetric one would need transposed products, out of scope until a task needs it.

## Pending runs

None.

## Open questions

1. *Peeling's product count.* **Signed off 2026-12-15 (the author): yes, the count
   2(k + p)·levels + leaf size, symmetric matrices only, is accepted as a correction to
   proposal §9 and the roadmap's CK0.2 and CK0.3 lines.** The question as put:
   The roadmap and proposal §9 said (k + p)(levels + 1) products.
   One probe set per level gives only the range of each A₂₁; its co-range needs a second set
   on the other children (the symmetric case; a general matrix needs transposed products).
   So `peel` uses 2(k + p) · levels + leaf size. C2 peels the NTK's mean kernel on the
   s = 64 grid (64², 6 levels with leaves of 64): k = 20, p = 10 gives 424 products, inside
   C2's budget of 500, and k + p ≤ 36 fits it. (The side track's 127² grid has 8 levels,
   where the budget of 500 would allow k + p ≤ 27; it fits rather than peels.)
   Chen, Duman Keles, Halikias, Musco, Musco and Persson, "Near-optimal hierarchical matrix
   approximation from matrix-vector products" (SODA 2025, arXiv 2407.04686, the HODLR
   peeling reference CK0.1 names) agree: in the exact case (their §2.2) each level's
   off-diagonal blocks take k products on each side, "4k total queries", with A and Aᵀ
   (k each for A₁₂, A₁₂ᵀ, A₂₁, A₂₁ᵀ); their robust Algorithm 3 uses two sketch sets per level
   (Theorem 5.2: 2L s_R t_R products with A, (2L + 1) s_L t_L with Aᵀ). Symmetry turns the
   Aᵀ products into A products on the other children, which is `peel`'s two sets of k + p.
   No method in it recovers a level from one set. Recommendation: accept
   this count in §9 and the roadmap (a correction for sign-off); alternative: keep
   (k + p)(levels + 1) and leave `peel` to after CK0.1 checks for a one-set method.

   Two limits for CK0.3, found in review after the sign-off (2026-12-15). *The budget's unit:*
   the 424 above counts products with K̄, while proposal §5.1's 500 counts single-sample
   products; one product with a mean of b samples costs b of those, so 424 fits the 500 only
   at b = 1. *Accuracy off the HODLR class:* what truncation leaves in the coarse blocks
   enters the finer levels' sketches, so on a matrix that is only approximately HODLR `peel`
   is less accurate than `from_dense` at the same rank.
