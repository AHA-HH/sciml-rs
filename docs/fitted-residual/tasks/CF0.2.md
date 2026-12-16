# CF0.2 The fitting study

Started 2026-12-16 on `fitted-residual/cf0-2`. Roadmap: "CF0.2 The fitting study. The example
`fit_study` (Mac, `datagen`): fit G from n_ℓ ∈ {25, 100, 250} labels at n = 65 and 129 (D1),
both routes (D4); accuracy on and off the forcings' span against L_h⁻¹; κ(P L_h) for P0, P3a,
P3b, P4 (host Lanczos)." Proposal (`docs/design/fitted-residual-preconditioner.md`, draft
0.2): §10; §1.1 (HB1), §5, §9, D1, D4.

## Goal

Measure whether a HODLR matrix fitted to at most 250 labels preconditions the residual (HB1),
and which fitting route does it better.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "the tables in `docs/fitted-residual/results/CF0.2.md`, with HB1 judged and a route
proposed."

Proposal §10: "accuracy on and off the forcings' span against L_h⁻¹; κ(P L_h) for P0, P3a, P3b,
P4 (host Lanczos). **Gate:** go on if HB1 holds for P3a or P3b at n_ℓ ≤ 250." HB1 (§1.1): the
fit "completed off the forcings' span by a cheap diagonal (Jacobi) tail, makes κ(P L) at least
100× smaller than the raw residual's κ(L), at n = 129."

## Read first

- `docs/fitted-residual/tasks/CF0.1.md` ("What the pairs determine", Open question 1).
- `hmatrix/{fit,hodlr,tree}.rs`; `pde/poisson/collocation.rs`; `data/loaders/poisson/`
  (`load_poisson_cheb_field`, `subset_indices`).

## Changes

- `examples/predict/fit_study/{main,problem,dense}.rs` (new, `datagen`, registered in `Cargo.toml` with
  `test = true` so its unit tests run with the datagen suite):
  `cargo run --release --features datagen --example fit_study -- <out.md> [<n> ...]`.
- `docs/fitted-residual/results/CF0.2.md`: the generated tables and the judgement.
- Root `CLAUDE.md` (Commands), the roadmap and the progress log. `hmatrix/`: not touched.
- Conventions: none changed. Dependencies: none added.

### Definitions

- **Grid and norm.** The interior CGL nodes, N = (n − 2)². Everything is in the
  Clenshaw–Curtis norm (D2's recommendation): with w the product weights, vectors are scaled by
  w^½ and L_h, G = L_h⁻¹ by W^½ · W^−½, so the norm is Euclidean and G is symmetric up to
  discretisation. The fits take the scaled pairs, so they minimise the CC misfit. D2 is open,
  so the main table is repeated at n = 65 with w = 1.
- **κ(P L)** = σ_max/σ_min of P L in that norm: the residual term's Hessian in the model's
  output is (P L)ᵀ(P L), of condition κ². σ_max by Lanczos on (P L)ᵀ(P L), σ_min by Lanczos on
  the inverse, G P⁻¹, with a dense LU of P.
- **The span** of the forcings: the K² sine modes on the interior nodes, Π its orthogonal
  projector (a tensor product of 1D ones). K = 32 at n = 65, 64 at n = 129.
- **Labels:** D6's nested subsets of the train split, subset seed 0; held-out: the 200
  test forcings.
- **Fits:** leaves of at most 64 points, rank 20 (proposal §5.2), ridge λ = ρ ‖F‖_F² over
  a grid of ρ. HB1 is judged at the ρ with the best κ: a choice made against the exact
  inverse, in the hypothesis's favour. The tables that need one fit per route take the ρ of
  least held-out error.

### Arms

| Row | P |
| --- | --- |
| P0, P4 | I; Jacobi J = diag(L)⁻¹ |
| P3a | the fit Ĝ |
| P3b | Ĝ Π + J (I − Π) |
| variant: labels' span | Ĝ Q Qᵀ + J (I − Q Qᵀ), Q a basis of the labels' own forcings: P3b with the tail wherever the labels say nothing |
| control: P3b's ceiling | G Π + J (I − Π): a perfect fit on the span |
| control: format | G's own HODLR form at rank 20, as P3a and P3b |
| control: no structure | U F⁺ on the labels' own span, J off it: labels and Jacobi with no hierarchical matrix (proposal §8, risk 1) |

### Tables, per n

1. References and controls: κ.
2. Both routes over n_ℓ and ρ: the misfit on the labels, the mean relative error on the
   held-out forcings, the relative Frobenius error of Ĝ on the span (Ĝ Π against G Π) and off
   it (I − Π), κ of P3a and P3b, the fit's time.
3. Sweeps: the in-structure fit against the number of sweeps (at n = 129 for 250 labels only).
4. Error per level (each level's off-diagonal blocks, then the leaves), and how many
   directions the labels excite on a block's columns: CF0.1's condition (as many pairs as
   columns) is necessary, and smooth forcings may not meet it in effect even where the count
   does.
5. What the undetermined coarse blocks cost: at n_ℓ = 250, the levels with blocks of more than
   n_ℓ columns replaced by G's own rank-20 blocks, and the reverse.
6. Rank, at n = 65 and n_ℓ = 250: k ∈ {5, 10, 20, 40}.

Changed after a first run at n = 65 (2026-12-16), before any at n = 129: the labels' span
variant and the excited directions added; the ridge grid moved from ρ ∈ {1e-10, …, 1e-4} to
{1e-8, 1e-6, 1e-4, 1e-2, 1}, as the in-structure fit was still improving at 1e-4.

For D10, at no extra fit: how far G is from symmetric, and how much of the part the labels
leave undetermined, G (I − Q Qᵀ) (Q a basis of F), symmetry would supply.

## Tests that prove it

Unit tests in the example, on n = 9 (N = 49), each against a dense reference:
- L applied and the dense G are inverses, and the transposed product is the transpose;
  G is symmetric to 0.05, which the inverse weights would break.
- κ by Lanczos against the dense SVD's σ_max/σ_min, for P = I, J and a nonsymmetric P; and
  P = G gives 1.
- Π is the orthogonal projector: symmetric, idempotent, fixes sampled sine modes; the on-span
  and off-span errors equal the dense ones.
- The compressed exact blocks equal `Hodlr::from_dense`'s to 1e-8 (measured 2e-9: the large
  blocks' range finder is randomised).
- The per-level error of a perturbed form equals the dense one; a fit equal to G's own form
  gives zero error at every level.
- U F⁺ with the tail fits the labels and is Jacobi off them; the held-out error is the mean
  relative error; the excited directions count the inputs' rank on each cluster.
- A singular P has infinite κ.
The study itself asserts G F ≈ U to 1e-6 on the held-out pairs before it fits anything.

## Checks

`/verify`: fmt, clippy (default, examples, all targets, `datagen` all targets), `cargo test`,
`cargo test --features datagen`, `cargo doc`. `CARGO_BUILD_JOBS=4`. The study itself under
`nice -n 10`.

## VM runs

None. The Mac run is estimated at one to two hours (n = 129: one LU of a 16,129² matrix per
κ, and about 4 minutes per in-structure fit at 250 labels and 50 sweeps).

## Constraints and risks

Constraint 1 (proposal §1.4): a new example and docs; no library code changes. Risk: a fit that
is singular to working precision has no meaningful κ: it is reported as such when the least
pivot of P's LU is below N ε times the largest. The pivots miss some (the results, "What was
not measured").

## Pending runs

None.

## Open questions

All five signed off by the author 2026-12-16, as recommended; the track closes at F0
(`docs/fitted-residual/gates/F0.md`). D10 (i) is not pursued. The evidence is in
`docs/fitted-residual/results/CF0.2.md`.

1. *The route (D4).* Proposed: `fit_then_compress`, if a fit from fixed labels is used at all.
2. *HB1's verdict and F0's gate.* HB1 fails for P3a and P3b. It would pass only with the tail
   taken off the labels' own span, a variant that U F⁺ matches without a hierarchical matrix,
   at 2.7× Jacobi (and, at n = 65, worse than Jacobi in the Euclidean norm).
   Recommendation: the gate is not met, and F1 does not start as drafted.
3. *D10 (i), where a fitted map enters training.* A metric on the data loss needs the inverse of
   the fitted map, and every map fitted here is singular to working precision, so it would
   need a damping or a tail as well, and that would set the metric off the labels' span. Not
   tested: whether such a metric helps training.
4. *D10 (ii), the sampling method.* Fixed smooth labels do not stand in for designed probes
   here: they leave 0.11 of G undetermined at 250 and excite few directions on the small
   clusters. Using G's symmetry lowers 0.11 to 0.095 only.
5. *Proposal §5.2* (CF0.1's Open question 1, still open). The data support (a). They do not
   test (b), which rests on CF0.1's planted matrices: the compressed fit's error off the sine
   span is 1.0 to the two digits printed, as a zero fit's would be. They add a third
   point: for smooth forcings the count of pairs overstates what is determined on the fine
   blocks too (17 of 64 directions above 1e-2 with 250 labels, n = 129).
