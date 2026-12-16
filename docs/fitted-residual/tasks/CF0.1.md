# CF0.1 `hmatrix::fit`

Started 2026-12-15 on `fitted-residual/cf0-1`. Roadmap: "CF0.1 `hmatrix::fit`. Proposal
§5.2's two routes in the main line's `hmatrix/` (D7): **fit then compress** (the minimum-norm
dense fit, then a truncated SVD per block) and **fit in structure** (alternating least squares
over the blocks' factors), each with a ridge term." Proposal
(`docs/design/fitted-residual-preconditioner.md`, draft 0.2): §10; §5.2, §6, §9, D4, D7.

## Goal

Two functions that fit a HODLR matrix G to data pairs, G f_j ≈ u_j with a ridge term, one per
route of D4, cheap enough for CF0.2 at n = 129.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "proposal §9's test: `fit` recovers a planted HODLR G from enough synthetic pairs,
and its error grows as pairs are removed, for both routes."

Proposal §9: "**`fit`:** recovers a planted HODLR G from enough synthetic pairs, and its error
grows as pairs are removed."

## Read first

- `hmatrix/{hodlr,linalg,peel,tree}.rs` and `hmatrix/tests.rs` (CK0.2; its plan
  `docs/preconditioning/tasks/CK0.2.md`).
- Proposal §5.2 (the routes and their two limits), §7 (cost), §8 risk 1.

## Changes

Both routes minimise Φ(G) = ‖G F − U‖_F² + λ ‖G‖_F² over pairs F, U `[n, m]` in grid order,
λ ≥ 0 the `ridge` argument (absolute). No symmetry is assumed: L_h⁻¹ is not symmetric on the
CGL nodes.

- `hmatrix/fit.rs` (new):
  - `fit_then_compress(tree, f, u, ridge, truncation) -> Hodlr`. With the thin SVD
    F = P S Qᵀ the dense minimiser is G = W Pᵀ, W = U Q S (S² + λ)⁻¹ (λ = 0: the
    minimum-norm fit U F⁺). So every block is already a product of two factors of at most m
    columns, and its truncated SVD is taken from them: the dense n × n matrix is never formed.
  - `fit_in_structure(tree, f, u, ridge, max_rank, sweeps) -> Hodlr`. Alternating least
    squares over the blocks, from zero: each block in turn is replaced by its exact
    minimiser with the others fixed, finest first (leaves, then levels L − 1 … 0). A leaf is a
    ridge fit. An off-diagonal block's two factors are solved together, by the closed form of
    rank-constrained ridge regression: with R the block's target (the residual on its rows)
    and F_c = P S Qᵀ the inputs on its columns, the rank-k truncated SVD A Σ Bᵀ of
    R Q S (S² + λ)^(−1/2) gives the factors A and P (S² + λ)^(−1/2) B Σ. No random start, and Φ
    never increases.
- `hmatrix/hodlr.rs`: `LowRank::recompress(truncation)`, the truncated SVD of U Vᵀ from its
  factors; `Hodlr::from_blocks` (crate-private), the one walk over leaves and blocks, shared
  with `from_dense`. `hmatrix/linalg.rs`: `truncated_svd` and `full_rank_svd`, shared with
  `pinv`.
- `hmatrix/mod.rs`: the module, its exports and a sentence in its docs. Root `CLAUDE.md`
  "Layout": the same.
- Conventions: none changed. Dependencies: none added.

Chosen on a numpy prototype (not kept), a planted G with n = 256, 4 levels, rank 2: against the
same descent coarsest first, and against alternating all left factors (jointly per leaf) with
the right factors, finest first had the smallest or an equal residual after 50 sweeps at every
m tried from 48 to 256.

## What the pairs determine

Found on the prototype, and a correction to proposal §5.2 (Open question 1). A block with c
columns is determined only if the pairs' inputs restricted to those columns have rank c, so
m ≥ c is necessary: adding A Zᵀ to a block's U Vᵀ = A Σ Bᵀ, with Z orthogonal to those inputs,
leaves every G f_j and the block's rank unchanged. The root's blocks have n/2 columns, so a
planted G is recovered from about n/2 pairs, not from the counting bound (leaf size + 2 k L).
With fewer pairs the blocks of at most m columns can still be recovered, the coarser ones not.

Two limits the plan review found (2026-12-15):

- At λ = 0 the in-structure error peaks where m equals a level's column count (m = 64 on the
  test's grid: 0.25, against 0.015 at m = 96 and 0.038 at m = 56, the review's figures; the
  prototype had the same peak), since those blocks' inputs are then square and nearly
  singular. With λ = 1 it grows at every step tested.
- The dense fit is zero off the pairs' span; the compressed one is not, since truncating the
  blocks one by one breaks the cancellation between them. On the planted n = 256 problem with
  m = 64 pairs and Z a basis of the complement of F's columns, ‖G Z‖_F / ‖G‖_F is 0.67 at rank
  2, 0.48 at rank 8, 3e-15 without truncation.

## Tests that prove it

In `hmatrix/tests.rs`, planted matrices and Gaussian pairs from seeded ChaCha8 streams, on a
16 × 16 grid (n = 256, leaves of 16, 4 levels), rank 2, so the suite stays fast.

- **Recovery and growth, both routes** (the acceptance): relative Frobenius error of
  `to_dense` against the planted matrix over nested pairs. Fit then compress, λ = 0: ≤ 1e-9 at
  m = n, then strictly growing at m = 192, 128, 64. Fit in structure: ≤ 1e-9 at m = 160 with
  λ = 0, on the 16 × 16 grid (m < n) and a 15 × 15 one (unequal siblings); with λ = 1 strictly
  growing over m = 160, 96, 64, 48, 32, 16. (Corrected after the plan review: the first version
  tested growth at λ = 0 down to m = 64, the peak above.)
- **`recompress`** against `truncated` on the dense block, to 1e-12, at a rank limit and at a
  relative tolerance.
- **Fit then compress against the dense path:** λ > 0 and m < n: the dense ridge fit
  U Fᵀ (F Fᵀ + λI)⁻¹ by LAPACK's LU, then `Hodlr::from_dense`, equal to 1e-10; on a 15 × 15
  grid too (unequal siblings).
- **Fit in structure is a stationary point of Φ with λ > 0** (an 8 × 8 grid, 600 sweeps: the
  descent is linear, and on the 16 × 16 grid took 800 sweeps to 1e-8)**:** with the gradient
  E = (G F − U) Fᵀ + λG formed densely, E vanishes on every leaf, and E V and Eᵀ U on every
  off-diagonal block, to 1e-8 relative to ‖U Fᵀ‖; and Φ never increases from sweep to sweep.
- **What the pairs determine:** at m = 96 the blocks of at most 64 columns are recovered to
  1e-8 and a root block's error is above 1e-2, with the data fitted to 1e-8.
- **Edges:** zero labels give the zero matrix with rank 0; a single leaf gives the dense ridge
  fit by both routes; mismatched pairs and a negative ridge panic.

## Checks

`/verify`: fmt, clippy (default, examples, all targets, `datagen` all targets), `cargo test`,
`cargo test --features datagen`, `cargo doc`. Builds with `CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Cost of a CF0.2-sized fit

The note from CK0.2 (`from_dense` 20–37 s at n = 65, extrapolated to 20–35 minutes at
n = 129) does not apply: neither route calls `from_dense` or forms an n × n matrix. With
N = (n − 2)² points, L levels and m labels, both cost O(N m² L) (per sweep, in structure)
and O(N m L) memory.

Measured 2026-12-15 (M2 Pro, release, Gaussian pairs, leaves of 64, rank 20; one run each,
with other work on the machine):

| n | levels | m | fit then compress | in structure, setup | in structure, per sweep |
| --- | --- | --- | --- | --- | --- |
| 65 | 6 | 25 | 0.04 s | 0.03 s | 0.02 s |
| 65 | 6 | 250 | 2.1 s | 1.2 s | 1.0 s |
| 129 | 8 | 25 | 0.2 s | 0.1 s | 0.1 s |
| 129 | 8 | 250 | 9.9 s | 5.4 s | 4.7 s |

So CF0.2's largest fit is about 10 s compressed, and about 4 minutes in structure at 50
sweeps. How many sweeps the Poisson labels need is CF0.2's to find.

## Constraints and risks

Constraint 1 (proposal §1.4): nothing outside `hmatrix/` imports it, so no output elsewhere
can change. Inside it `Hodlr::from_dense`, `LowRank::truncated` and `pinv` were refactored to
share code with the fits: `from_dense` and `peel` give the same bits as on `main` (compared on
planted matrices on 16 × 16, 15 × 15 and 32 × 32 grids). Risk: the descent is slow near the
limit of what the pairs determine; `sweeps` is the caller's.

## Pending runs

None.

## Open questions

1. *Two statements of proposal §5.2* (corrections, for sign-off; CF0.1's acceptance does not
   depend on them). Signed off by the author 2026-12-16 with CF0.2; applied in draft 0.3.
   (a) "The structure is determined by counting from about 400 labels": the count is
   necessary, not sufficient. The coarsest blocks need as many pairs, with independent inputs,
   as they have columns: about 8,000 at n = 129 and 2,000 at n = 65. The forcings span at most
   K² sine directions (4,096 at n = 129, 1,024 at n = 65), so no number of these labels
   determines the root's blocks. With n_ℓ ≤ 250 only blocks of at most 250 columns can be
   determined: levels 6 and 7 of 0–7 and part of 5 at n = 129, levels 4 and 5 of 0–5 and part
   of 3 at n = 65. The coarser blocks are zero off the labels' span on their own columns.
   (b) "The fit-then-compress route is zero off the span": true of the dense fit, not of the
   compressed one ("What the pairs determine").
   Recommendation: correct §5.2 so, and let CF0.2 measure both routes as planned. An
   alternative to put to D10: a fit that imposes symmetry (G is symmetric in the
   Clenshaw–Curtis inner product up to discretisation), where a block's left factor, which few
   pairs determine, gives its transpose's right factor; not in this task, and untested.
