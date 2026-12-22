# CK0.5 A hierarchical matrix of the whole batch (C5) and the hybrid (C6)

Started 2026-12-22 on `preconditioning/ck0-5`. Roadmap: "CK0.5 A hierarchical matrix of the
whole batch (C5) and the hybrid (C6)" (added 2026-12-21, D8). Proposal
(`docs/design/ntk-preconditioning.md`, draft 0.3): §10; §0.2, §1.1 (HC4), §5.1–§5.3, §8
(risks 3, 6, 7), §13. Input: `docs/preconditioning/results/CK0.4.md` and its measurements.

## Goal

Decide, by a rule fixed here before any measurement, whether a hierarchical matrix of the whole
batch kernel, alone (C5) or on what C4's columns leave (C6), serves where C4 failed.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "`docs/preconditioning/results/CK0.5.md` with D10's verdict for C5 and C6." The work:
"First a reading note in its plan […]. Then […] the HODLR ranks of the whole B-sample matrix under
two trees (`ClusterTree::new` on [B, s, s]; samples split first) at tolerances from 1e-2 down to
Bλ/‖K‖, from dense, before any construction; then C5 by `peel` on products of the stored matrix
(and an HSS or H² sampling construction if the reading and the ranks ask for one), and C6 (C4's ℓ
columns, C5 on the remainder); κ and CG iterations of C5 and C6 at λ = 1e-2, 1e-5 and 1e-8
against none, C1 and C4 (ℓ ≤ 200) on the runs' residuals, plain and reorthogonalised as in
CK0.4, at D12's batch sizes; each construction's batch products against a step's 50–150 CG
iterations."

HC4 (proposal §1.1): K "is hierarchically compressible to the accuracy the shift asks for (an
error below about Bλ […]) at λ = 1e-5, and the preconditioner so built from batch products (C5, or
C6 with C4's columns) serves at λ = 1e-5 by K0's rewritten rule (§10), its construction counted,
where C4 did not."

## Reading note (2026-12-22)

Read: the arXiv sources, in the parts named. *Abstract only* and *not opened* are marked.

**Hybrids of a global low rank and a hierarchical or local part.**

- **R1. Chen, Avron, Sindhwani**, "Hierarchically compositional kernels for scalable nonparametric
  learning", JMLR 2017, arXiv:1608.00860 (abstract, the construction's sections). The closest to C6.
  Their one-level kernel is Nyström between domains and exact inside them: "an additive
  combination of a globally low-rank approximation and local Schur complements", then recursed,
  with landmarks chosen per cluster. It is **always positive definite**, because the remainder
  K − K̂_ℓ is a Schur complement, so any diagonal block of it is positive semidefinite. C6 has the
  same two parts, but a *truncated off-diagonal* remainder loses that guarantee. Theirs needs the
  entries of K inside each leaf; ours come only through products, where a leaf's block is seen
  mixed with every other leaf's unless the off-diagonal blocks are peeled first.
- **R2. Wang, Li, Mahoney, Darve**, "Block basis factorization for scalable kernel matrix
  evaluation", SIMAX 40 (2019) 1497–1526, arXiv:1505.00398 (abstract, introduction). One level of
  blocks, each with its own basis, for kernels whose bandwidth is too small for a global low rank:
  structure helps where the rank is local. It is about accuracy of K, not of (K + cI)⁻¹.
- **R3. Zhao, Xu, Huang, Chow, Xi**, "An adaptive factorized Nyström preconditioner for regularized
  kernel matrices", arXiv:2304.05460 (abstract, introduction; found beside the list). The regime of our
  λ = 1e-5: when the numerical rank above the shift is large, Nyström alone fails and a correction of
  its Schur complement is needed. Theirs is a *sparse* approximate inverse, which again needs K's
  entries, and points with a geometry.

**Hierarchical approximations as preconditioners of SPD matrices.**

- **R4. Xing, Huang, Chow**, "Efficient construction of an HSS preconditioner for symmetric positive
  definite H² matrices", arXiv:2011.07632 (abstract, introduction), and **Xing, Chow**, "Preserving
  positive definiteness in hierarchically semiseparable matrix approximations", SIMAX 39 (2018)
  829–855 (*abstract only*). "Most rank-structured preconditioners, if only focusing on matrix block
  approximation, are not able to guarantee that positive definiteness is preserved." Their remedy,
  scaling-and-compression, whitens the off-diagonal blocks by the diagonal blocks' factors before
  truncating, and costs O(n²) from the entries, or needs an H² form of K. The 2018 paper reports that
  theirs may precondition better even where the plain form is definite. **So C5's definiteness is a
  real risk at small c, and the known cure is not available from products alone.**
- **R5. Yu, Levitt, Reiz, Biros**, "Geometry-oblivious FMM for compressing dense SPD matrices",
  arXiv:1707.00164 (abstract, introduction). An index set without geometry: clusters by a Gram-space
  distance or angle, taken from entries. This is what a product set (sample, point) asks for
  between samples. It too warns that definiteness "may be compromised" when the error is large, and
  it adds a sparse correction for near blocks (strong admissibility).
- **R6. Ambikasaran, O'Neil, Singh**, "Fast symmetric factorization of hierarchical matrices with
  applications", arXiv:1405.0223 (*abstract only*). A = W Wᵀ for an SPD HODLR matrix in O(n log² n): the
  factorisation D6a could use to test and apply C5 in the trainer.
- **Product index sets.** No paper found treats a kernel over (sample, grid point) with cross-sample
  blocks as strong as the diagonal ones. A HODLR tree always asks one block, half the batch against
  the other, to have low rank. Between independent samples there is no distance for that rank to
  decay with, so R1's and R3's answer, a global part first, is C6's.

**Preconditioners for a sequence of systems (D4a; nothing here changes CK0.5).**

- **R7. Gratton, Sartenaer, Tshimanga**, "On a class of limited memory preconditioners for large
  scale linear systems with multiple right-hand sides", SIAM J. Optim. 21 (2011) 912–935 (*abstract
  only*; the proposal names it by topic). Three members, spectral, quasi-Newton and Ritz; the
  Ritz one is tested on an ocean data-assimilation problem. Supports §5.5's correction from CG's
  Ritz pairs.
- **R8. Parks, de Sturler, Mackey, Johnson, Maiti**, "Recycling Krylov subspaces for sequences of
  linear systems", SISC 28 (2006) 1651–1674 (*abstract only*). Matrix and right-hand side both
  change slowly, as ours do.
- **R9. Zahm, Nouy**, "Interpolation of inverse operators for preconditioning parameter-dependent
  equations", SISC 2016, arXiv:1504.07903 (abstract, introduction). Projects the inverse on a span
  of stored inverses in the Frobenius norm. Our parameter is the shift, which C4 takes exactly, so it
  would serve only the drift in θ.
- **R10. Knoll, Keyes**, "Jacobian-free Newton–Krylov methods: a survey of approaches and
  applications", JCP 193 (2004) 357–397 (*not opened*, no open copy; the citation is verified,
  the claim on lagged preconditioners is not).

Found beside the list: **Badia, Martín**, "A two-level Gauss–Newton method for the distributed
neural approximation of partial differential equations", arXiv:2612.06876, 2026-12-04 (*abstract
only*): a domain-decomposition preconditioner with a coarse space, in *parameter* space, for sums of
local networks. Not an FNO, not the kernel; for K0's gate and the proposal's §2.3.

**What the reading changes.** (1) C5 and C6 need a rule for an indefinite K̂ + cI, given below. (2) C6
is the form the literature supports; C5 is measured because the gate asks. (3) The definite
constructions (R1, R4) need entries and are not coded. (4) A nested (HSS) sampling construction is
decided by the ranks, below.

## What "serves" means (fixed before measuring)

D10, spelled out. Known when this was written: CK0.4's counts of none, C1 and C4; CK0.3's ranks of
single samples at 1e-1 and 1e-2. Not known: any rank of a batch matrix, any count of C5 or C6.

**The arms.** K̂ is the symmetric part of `peel`'s HODLR matrix of K (C5), or F Fᵀ plus that of
K − F Fᵀ, F Fᵀ being C4's Nyström matrix from ℓ columns, CK0.4's draw of the same seed (C6).

**Kept definite.** P = K̂ + (f + c)I, c = Bλ, f the smallest of Bλ₀ 10^(j/2), j = 0, 1, …, λ₀ = 1e-8,
with K̂ + fI positive definite (by Cholesky). f costs no product of the network, so a trainer can
apply this rule. It is §5.2's "keep K̂ positive semidefinite"; as with C4, P ≽ cI. Where f > c, the
proposal's own P = K̂ + cI is indefinite: that is reported, and by §5.2 fails the case for the
plain form.

**Cost of a step, in batch products**, as CK0.4: t = N + A/T, T = 10, N the CG iterations to 1e-2 on
the run's residual, cap 1,000. A is 0 for none, 10 for C1, (1 + 1/B)ℓ/2 for C4, 2(k + p)·levels + the
largest leaf for C5, and the sum of the last two for C6. Worst of 3 seeds. The *rival* at each B is
the cheapest, by t, of none, C1 and C4 at ℓ ∈ {50, 100, 200}.

A **setting** is (tree, k, p, ℓ), leaves of at most 64 points, p = k (CK0.3: better than a fixed p = 8
at equal products). It **serves a case** (run, λ) if, the same at every measured B:

1. **κ:** κ(rival)/κ(arm) ≥ 10 at every B.
2. **CG:** t(arm) ≤ ½ t(rival) at every B.
3. **Growth:** at B = 100, N extrapolated by CK0.4's power law and A by the formula on that B's tree
   (s = 32): N(arm) ≤ 150 and 2. still holds.

A case **needs no preconditioner** if plain CG takes at most 20 iterations at B = 16.

**Verdict:** C5 (or C6) *joins D3's arms* if at λ = 1e-5 some setting serves each case that needs a
preconditioner. λ = 1e-2 and 1e-8 are reported, not required. The rule on the counts without rounding
is printed beside it and does not decide.

**What condition 2 leaves, from CK0.4's counts.** A/T alone must stay below ½ t(rival), so even with
N = 0 the construction can take at most A products, and `peel` at most r = k + p (levels 6, 7, 8 at
B = 4, 8, 16; 11 at B = 100):

| λ | run | A at B = 4 / 8 / 16 / 100 | r at B = 4 / 8 / 16 / 100 |
| --- | --- | --- | --- |
| 1e-2 | Adam | 46 / 49 / 48 / 50 | none: the leaves alone take 64 |
| 1e-2 | GN200-D | 96 / 93 / 92 / 90 | 2 / 2 / 1 / 1 |
| 1e-2 | GN-D | 106 / 98 / 97 / 88 | 3 / 2 / 2 / 1 |
| 1e-5 | Adam | 348 / 366 / 398 / 493 | 23 / 21 / 20 / 19 |
| 1e-5 | GN200-D | 1172 / 1166 / 1253 / 1364 | 92 / 78 / 74 / 59 |
| 1e-5 | GN-D | 1288 / 1326 / 1413 / 1604 | 102 / 90 / 84 / 70 |
| 1e-8 | GN runs | 5000 at each B | 411 / 352 / 308 / 224 |

So at λ = 1e-2 no setting with r ≥ 4 can serve, whatever its κ, and at λ = 1e-5 a setting must do
with k ≤ 9 on the Adam run and k ≤ 29 and 35 on the GN runs.

## What is measured, and in what order

1. **Ranks, from dense**, per run, B ∈ {4, 8, 16} and tree: per level, the largest number of singular
   values above τ of an off-diagonal block (HODLR) and of a cluster's whole off-diagonal row (HSS),
   τ = 1e-2‖K‖₂, 1e-4‖K‖₂ and Bλ for the three λ.
2. **B = 4, every setting**: both trees; k = p ∈ {4, 8, 16, 24} with 3 seeds, ℓ ∈ {0 (C5), 50, 100,
   200}; k = p ∈ {32, 64, 128}, ℓ ∈ {0, 200}, for what rank it would take, also with 3 seeds (one seed
   until the code review of 2026-12-22, before any of them was read: k = 32 is within the table's r
   on the GN runs, so it can serve, and D10 asks for the worst of 3). Beside them the
   *best case*, `from_dense` at k ∈ {8, 24, 64, 128}, ℓ ∈ {0, 200}: whether the format or `peel`
   fails. It does not enter the rule.
3. **B = 8 and 16**: a setting that fails 1. or 2. at one B fails the case, so on each run only these
   go on: the settings that pass 1. and 2. at λ = 1e-5 or 1e-8 at every smaller B, and, for the
   tables, the C5 and the C6 of least t at λ = 1e-5 at B = 4 among k ≤ 24.
4. **B = 32, matrix-free (D12)**: only if a setting passes 1. and 2. at λ = 1e-5 at B = 4, 8 and 16;
   otherwise its verdict is already decided. A batch product should take well under a minute there
   (from CK0.4's blocks, about 41 ms a VJP), but central differences are accurate to 1e-6 to 1e-3 of
   ‖K‖ (§3), and Bλ/‖K‖ is 3e-9 to 3e-7 at λ = 1e-5, so such counts would carry that limit.
5. **An HSS construction** (Levitt and Martinsson, about 3k products of a symmetric matrix, CK0.1's
   A11) is coded only if 3k is within the table's A on every run at λ = 1e-5 and B = 16, k the least rank
   at which the best case serves by 1. (an HSS basis spans at least the HODLR block, so its rank is
   no smaller). An H² one is not: between samples there is no geometry to separate near from far.

## Read first

`examples/predict/ntk_study/` (all); `hmatrix/{tree,hodlr,peel}.rs`; CK0.4's plan and results.

## Changes

`src/` is unchanged. On a power-of-two batch both trees are the bisection of one line of B·s²
positions, in two orders of the index set, so no new `ClusterTree` constructor is needed. In
`examples/predict/ntk_study/`:

- `batch_tree.rs` (new): the two orders, `peel` and `from_dense` of the batch matrix on them, K̂
  densified in the matrix's own order, the ranks, the product count.
- `hierarchical.rs` (new): the settings, the measurements (resumable) and the tables.
- `system.rs`: a Cholesky that reports an indefinite matrix; CG and κ under any P = S Sᵀ, beside
  `Basis`.
- `rule.rs`: D10's rule, sharing CK0.4's bars and extrapolation. `columns.rs`: its store and arms
  readable.
- `main.rs`: `hierarchical <out_dir> <kernel_dir> ...`. The earlier commands and their tables stay
  as they are.

P is applied by its dense Cholesky factor: the same matrix as D6a's HODLR solve, up to rounding.

## Tests that prove it

Unit tests in the example: the two orders are permutations whose clusters are the trees' (the
[B, s, s] one against `ClusterTree::new`); K̂ from `peel` of a planted batch HODLR matrix equals it
to 1e-10, and the products applied are the formula's; C6 is exact where F Fᵀ plus a planted HODLR
is; ranks of planted blocks; f on a matrix of known least eigenvalue; κ and CG under a Cholesky
factor against `linalg.rs`'s dense path; the rule on made-up counts. Measured: CK0.4's `nystrom`
tables, regenerated from its stored measurements, byte for byte the same.

## Checks

`/verify` with the `datagen` line; `git diff origin/main -- src` empty.

## Runs (the Mac), time and disk

Into `runs/2d_poisson_ntk_hierarchical/` of the main checkout; CK0.4's folder only read. Estimated:
ranks about 10 min a run, most of it one 8,192² SVD per tree; B = 4 about 40 min a run; B = 8 and 16
about 1 h a run: **4–6 h** in all, one run at a time at B = 16, where it needs about 5 GB (K and P,
2.1 GB each). Disk: a few MB.

## VM runs

None.

## Constraints and risks

Constraint 1: no file of `src/` changes. CK0.4's limits stand: 16 samples, final weights, s = 32.

## Corrections for K0's gate

As CK0.1's: the proposal is not edited here; these go into its next draft at the gate, once the author
has signed off the verdict. None changes a decision.

1. §5.1, the rows C5 and C6, add: "Measured in CK0.5 (2026-12-22): neither passes D10's rule on 2D Poisson at
   s = 32, B = 4, 8, 16, built by `peel`; not in D3's arms."
2. §5.1, the row C3, add: "Dropped for its cost and because it ignores the cross-sample blocks, not for its
   compression: κ 7–29 times below C1's on average over single samples (2.2–67 individually), at λ = 1e-5
   with the floored shift (CK0.3)."
3. §5.1, after the table: "What CK0.5 rules out is a HODLR matrix over the whole batch, alone or beside C4, built by
   `peel`, on 2D Poisson at s = 32, B = 4–16, by D10's rule. K̂ + cI so built was indefinite at λ = 1e-5 in
   every setting and needed a shift of at least 100 c (exact truncations 3 c or more), and the ranks at that
   accuracy grew with B. C4 plus a hierarchical matrix of each sample's own block of the
   remainder K − K̂_ℓ is untested. With exact blocks it is positive semidefinite (Chen, Avron and
   Sindhwani's one-level form); compressed blocks need a rule that keeps it so. It is not an arm
   until the author asks."
4. §5.2, "may truncate so as to keep K̂ positive semidefinite": "CK0.5 kept it definite by a shift f, at least
   100 c at λ = 1e-5 for `peel`'s matrices; κ is then mostly close to f/c, and no setting beat C4 there. Scaling-and-compression (Xing, Huang and Chow)
   needs K's entries or an H² form."
5. §5.3, "CK0.5 measures the count each needs": it measured `peel`'s only. For HSS it gives a best case charged
   3k products, B = 4: at least 0.57 of C4's cost on the Adam run, 0.34–0.39 on the GN runs.
6. §13, draft 0.3's list: verified as this note's R1, R2 and R7–R9 say (R7 and R8 abstract only); of R10 the
   citation only, not its claim on lagged preconditioners, which §5.5 uses. Add R3 (Zhao, Xu, Huang, Chow, Xi, arXiv:2304.05460), R4 (Xing, Huang, Chow, arXiv:2011.07632;
   Xing, Chow, SIMAX 39 (2018) 829–855, abstract only), R5 (Yu, Levitt, Reiz, Biros, arXiv:1707.00164) and R6
   (Ambikasaran, O'Neil, Singh, arXiv:1405.0223, abstract only).

## Pending runs

None. Measured 2026-12-22: `docs/preconditioning/results/CK0.5.md`. Item 3 carried no setting beyond
the C5 and the C6 of least t among k ≤ 24; item 4 did not run (no setting passed at B = 4). Item 5: its product test
holds only if CG takes no iteration (384 products against 398 on the Adam run), so a bound was added
after the verdict was known, `best` at k ∈ {8, 16, 24, 32, 48, 64, 96, 128} and ℓ ∈ {0, 50, 100, 200}, B = 4, charged 3k
products; it fails condition 2 on the Adam run at every k, so no HSS construction was coded.
Time: about 12 h in all, against the 4–6 h estimated.

## Open questions

1. For the author's sign-off: D10's verdict, neither C5 nor C6 joins D3's arms (D3a), so CK1.4 falls
   away; and that no HSS construction was coded, although item 5's product test, read literally, held
   ("Pending runs" above says why). Recommended: accept both.
