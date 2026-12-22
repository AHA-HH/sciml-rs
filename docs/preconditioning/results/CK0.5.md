# CK0.5 A hierarchical matrix of the whole batch (C5) and the hybrid (C6): results

2026-12-22, `ntk_study -- hierarchical` (`examples/predict/ntk_study/`) on an Apple M2 Pro (16 GB,
macOS 26.6.2), LAPACK (Accelerate) in f64, release build. Plan, reading note and the rule:
`docs/preconditioning/tasks/CK0.5.md`. Proposal: `docs/design/ntk-preconditioning.md` (draft 0.3),
§5.1–§5.3, §10; the gate's rule is D10.

## Verdict

| Question | Answer |
| --- | --- |
| By D10's rule (restated in 01bc3a9, before any measurement): does C5 join D3's arms? | **No.** At λ = 1e-5 it serves none of the three runs, all of which need a preconditioner |
| Does C6? | **No**, the same |
| At λ = 1e-2 and 1e-8 (reported, not required) | neither serves any run |
| On the counts without rounding (does not decide) | the same |
| Could a nested (HSS) construction have served every run? (a bound added after the verdict was known) | **evidently not on the Adam run**, where even exact truncations fail at B = 4; on the two GN runs it is not ruled out |

The author's sign-off of this verdict, and with it of D3a's C5 and C6, is the open question of this
task's PR.

## Scope

This is a negative result about two preconditioners, not about hierarchical matrices in general.

**Ruled out.** A HODLR matrix of the *whole batch* kernel (C5) and C4 plus a HODLR matrix of the remainder
(C6), built by `peel`, as the preconditioner of Gauss–Newton's output-space solve; by D10's rule, on 2D
Poisson at s = 32, the final weights of three runs, B = 4, 8 and 16. The nested (HSS) form is not ruled
out in general: its best case misses condition 2 on the Adam run, and on the two GN runs it meets
conditions 1 and 2 at B = 4, the only B at which it was measured (finding 5).

**Why they fail.**

- *Definiteness at small damping.* At λ = 1e-5 K̂ + cI built by `peel` is indefinite for every setting, the
  shift that mends it is at least 100 c, and κ is then mostly close to f/c (finding 2). Exact truncations
  need less, down to 3 c on the Adam run at k = 128 with ℓ = 200, but still 100 c or more on the GN runs. C4
  needs no such shift: a Nyström matrix is positive semidefinite by construction. It is the cheapest rival at
  λ = 1e-5, though not a solution there: at ℓ ≤ 200 it serves the Adam run only (CK0.4, finding 3).
- *Ranks at the accuracy the damping asks for.* At the cut c = Bλ, λ = 1e-5, the coarsest block's rank
  is 575–1,175 at B = 4 over runs and trees and grows 1.9 to 2.8 times by B = 16 (finding 6). Samples in index order have no
  distance for a rank to decay with, which is consistent with the growth (ordering them by the forcings'
  distance was not tried). It is not all of it: at the same cut the largest
  off-diagonal block *inside* one sample, 512 points square, already has rank 240, 378 and 367 (Adam,
  GN200-D, GN-D; B = 4). At 1e-2‖K‖ every block, cross-sample ones included, has rank at most 4.

**What stays open.**

- *A hierarchical matrix inside each sample, beside C4 for the cross-sample part.* One sample's kernel
  compresses well at loose accuracy (CK0.3: ranks ≤ 2 at 1e-1, ≤ 5 at 1e-2), and per-sample HODLR (C3) lowered
  κ 7–29 times below C1's on average over single samples (2.2–67 individually), at λ = 1e-5 with its shift
  raised to its own error. C3 had no
  bar of its own; it was dropped for its cost (B times C2's) and because it ignores the cross-sample
  blocks. *Alone* it is not supported at λ = 1e-5: on CK0.3's 4-sample matrix even the exact Kᵢ in every
  block takes 46, 209 and 157 iterations, against 12, 42 and 48 for a 200-column Nyström. (At
  λ = 1e-8 the order reverses: 97, 406 and 309 against 356, 1,309 and 1,598. Both are at CK0.3's shift
  100λ and on its synthetic right-hand side, not the runs' residuals.) The combination, C4 plus the
  per-sample blocks of the remainder K − K̂_ℓ, was not measured. With exact blocks it is positive
  semidefinite (the reading note's R1); compressed ones can lose that, as C6 did. So it is the
  variant this evidence leaves open, not one it shows to work.
- *Other problems*, Navier–Stokes among them, and *hierarchical matrices of the PDE's own operator or its
  inverse*: not touched by this study. The fitted residual objective tests a fitted inverse of the
  Poisson operator as a change of metric: `docs/fitted-residual/results/CF0.3.md` (PR #335).

**Would a smaller batch help?** Not on this evidence. B = 4, the smallest measured, already fails. Smaller
B lowers the ranks, and f/c by a factor 3 to 10 from B = 16 to 4 for the settings carried, but the least
f/c at B = 4 is still 100. B = 1 was not measured at this damping: CK0.3's single samples used the shift
100λ, so its λ = 1e-5 column is B = 1 at λ = 1e-3, and B = 1 at λ = 1e-5 lies between its last two columns, where C3's gain over C1
falls from 7–29 to 0.8–2.5.

## What was measured

CK0.4's batch matrices K = [Kᵢⱼ], i, j < B, B = 4, 8, 16, at s = 32 (n = 1,024 points a sample), of the
same three runs: Adam (`…_1794397601`), GN200-D (`…_gn_1794402852`) and GN-D
(`…_N100_sub0_gn_1794396230`); c = Bλ. C5 is the symmetric part of `peel`'s HODLR matrix of K, C6
C4's F Fᵀ from ℓ columns plus the same of K − F Fᵀ, each on two trees: the longest axis first
("longest"), or samples first ("samples"). P = K̂ + (f + c)I, f the least shift, in half-decades,
that makes K̂ positive definite. κ by Lanczos; CG to 1e-2 on the run's own Gauss–Newton residual, cap
1,000, plain and with every residual reorthogonalised.

At B = 4: k = p ∈ {4, 8, 16, 24} with ℓ ∈ {0, 50, 100, 200} and k = p ∈ {32, 64, 128} with
ℓ ∈ {0, 200}, 3 seeds each, 44 settings. No setting met conditions 1 and 2 there at λ = 1e-5 or
1e-8, so only the C5 and the C6 of least t among k ≤ 24 (the plan's item 3) went on
to B = 8 and 16, and B = 32 (D12) was not run: its verdict was already decided.

**Checks.** `src/` is unchanged by this task. CK0.4's tables, regenerated from its stored measurements
with this task's code, are byte for byte the same, and its stored measurements unchanged. The ratios of
finding 1, the counts of settings that pass, those of finding 2 and the bound of finding 5 were
recomputed from the stored measurements by a separate Python script, with the same numbers. `peel`'s
product count is asserted equal to the formula in every measurement.

## Findings

1. **C5 and C6 cost more than C4 alone, not less, and more at B = 8 and 16 than at 4.** t = CG
   iterations plus a tenth of the construction's products, against the cheapest rival, C4 at ℓ = 200 in
   every case of λ = 1e-5; the rule asks for at most 0.5. The least over all settings at B = 4, then
   the settings carried on, the least among k ≤ 24:

   | run | C5, least at B = 4 | C5 carried, B = 4 / 8 / 16 | C6, least at B = 4 | C6 carried, B = 4 / 8 / 16 |
   | --- | --- | --- | --- | --- |
   | Adam | 3.00 | 3.45 / 4.75 / 4.69 | 2.12 | 2.12 / 2.63 / 3.43 |
   | GN200-D | 2.06 | 4.12 / 4.51 / 4.22 | 1.78 | 1.87 / 3.35 / 3.48 |
   | GN-D | 2.16 | 2.64 / 4.05 / 3.83 | 1.58 | 1.79 / 2.95 / 2.99 |

   Nor does κ fall: no setting of either arm meets condition 1 at λ = 1e-5 at any B.
2. **The cause is definiteness (the plan's R4).** At λ = 1e-5 K̂ + cI is indefinite for every setting,
   seed worst, run and B: f is at least 100 c, and 1e4 c (Adam) and 1e5 c (GN runs) for C5 at k = 24.
   κ under P is then mostly close to f/c (at B = 4 within a factor 2 in 369 of the
   396 draws), and D10's plain form P = K̂ + cI fails every case of λ = 1e-5 for that reason alone. Only
   at λ = 1e-2 on the Adam run is it ever definite (13 of 48 pairs of setting and B).
3. **At small ranks the gain is round-off, not conditioning.** Without rounding, C5 at k ≤ 24 takes
   109–116 iterations on the Adam run and 236–244 on the GN runs at B = 4, λ = 1e-5; no preconditioner
   takes 115, 238 and 243. The plain counts do fall (Adam 392 → 172 at k = 24, samples first), so what
   these ranks buy is less loss of orthogonality.
4. **`peel` loses one to two decades against the best HODLR matrix of the same rank.** With every
   block's truncated SVD at k = 24, C5's f falls from 1e4 c to 3e2 c on the Adam run and from about
   1e5 c to 1e4 c on the GN runs, and CG at B = 4 from 172–179 to 54–59 (Adam) and from 599–742 to 251–289
   (GN runs). So both fail: the construction, and the format at the ranks `peel` can pay for on the
   Adam run (k ≤ 9; C5's best case at k = 8 still takes 122–148 iterations, and
   C6's at ℓ = 200, 30, misses condition 1).
5. **A nested construction would evidently not serve the Adam run; the GN runs do not rule it out.** The
   plan codes one only if 3k products fit the budget at B = 16, k the least best-case rank meeting
   condition 1. Read literally that holds (for C5 k = 128, 384 products, against 398 on the Adam
   run; C6 at ℓ = 200 needs k = 48 there), but the budget assumes CG takes no iteration. So, after the verdict was known, the best case was measured at
   B = 4 for k ∈ {8, …, 128} and all four ℓ and charged 3k products, the least Levitt and Martinsson's
   construction takes (without oversampling or leaves). On the Adam run t is then at least 0.57 of C4's at every k and ℓ,
   condition 1 set aside, and 0.60 with it: it fails condition 2, so no such arm could join, and none was
   coded. On the GN runs the best case passes 1 and 2 at B = 4, at t 0.34–0.39 of C4's. That is a bound at
   one B from exact truncations, not a construction: `peel`'s loss (finding 4) and the growth of the ranks
   (finding 6) both count against it.
6. **The ranks grow with B, as the plan feared.** Between samples there is no distance for the rank to
   decay with. The coarsest block's rank at the cut Bλ goes, from B = 4 to 16 (longest first), 28 → 37
   (Adam), 118 → 161 and 126 → 190 (GN runs) at λ = 1e-2, and 575 → 1,112, 1,095 → 2,549 and
   1,127 → 3,101 at λ = 1e-5. At 1e-2‖K‖ it is 1–4 at every B: the kernel is compressible, but at the
   accuracy CK0.3 asked for, not at the one this damping needs. An HSS basis needs at each finer level
   a rank well above HODLR's.
7. **The tree hardly matters.** Neither order is better throughout (GN200-D, ℓ = 200: 607 iterations
   longest first against 689 at k = 4, 530 against 409 at k = 8), and none changes an outcome of
   the rule. In the bound of finding 5, GN200-D at ℓ = 0 meets condition 1 longest first only.

## Limitations

- CK0.4's: s = 32, B ≤ 16, the first 16 samples, the runs' final weights and residuals. At B = 100 only
  CK0.4's extrapolation, which is not needed for the verdict.
- P is applied by a dense Cholesky factor; a HODLR solve would give the same matrix up to rounding.
- A cure for definiteness that whitens by the diagonal blocks before truncating
  (scaling-and-compression, Xing, Huang and Chow, the plan's R4) needs the entries or an H² form of K
  and was not tried.
- The best case is one deterministic truncation, B = 4 only, and enters no verdict. The best block
  approximation need not give the fewest CG iterations, so finding 5's bound is strong evidence, not a proof.
- Wall times are not compared: the Mac was shared.

## Reproduce

From CK0.4's kernel directories (`batch-kernels`, `nystrom` first), in the main checkout's `runs/`:

```sh
cargo run --release --features datagen --example ntk_study -- hierarchical \
  runs/2d_poisson_ntk_hierarchical \
  runs/2d_poisson_ntk_nystrom/poisson_fno_n129_s64_p0_1794397601_s32 \
  runs/2d_poisson_ntk_nystrom/poisson_fno_n129_s64_p0_gn_1794402852_s32 \
  runs/2d_poisson_ntk_nystrom/poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230_s32
```

It resumes from `<out>/<run>_s32/measurements.tsv` and writes `<out>/tables.md`, copied below. Measured
with 1c1331f (the Adam run's first pass), b0d6b10 (the rest) and fe07f97 (the best case's further
ranks); the measurements' code is the same in all three, and later commits change only the tables' text. About 10 h at `nice -n 10` and 4 threads
beside other work, and 2 h for the bound; about 5 GB at B = 16; 14 MB on disk, the program included.

## Tables

- C5, λ = 1e-2: serves 0 of the 3 runs that need a preconditioner.
- C5, λ = 1e-5: serves 0 of the 3 runs that need a preconditioner: **it does not join D3's arms**.
- C5, λ = 1e-8: serves 0 of the 3 runs that need a preconditioner.
- C6, λ = 1e-2: serves 0 of the 3 runs that need a preconditioner.
- C6, λ = 1e-5: serves 0 of the 3 runs that need a preconditioner: **it does not join D3's arms**.
- C6, λ = 1e-8: serves 0 of the 3 runs that need a preconditioner.

The same rule on the counts without rounding, which does not decide, on the settings the plain counts carried to every B:
- C5, λ = 1e-2: serves 0 of the 2 runs that need a preconditioner.
- C5, λ = 1e-5: serves 0 of the 3 runs that need a preconditioner: **it does not join D3's arms**.
- C5, λ = 1e-8: serves 0 of the 3 runs that need a preconditioner.
- C6, λ = 1e-2: serves 0 of the 2 runs that need a preconditioner.
- C6, λ = 1e-5: serves 0 of the 3 runs that need a preconditioner: **it does not join D3's arms**.
- C6, λ = 1e-8: serves 0 of the 3 runs that need a preconditioner.

### The rivals

From CK0.4's counts, by the worst draw: the cheapest of none, C1 and C4 at ℓ ≤ 200, t its CG iterations plus a 10th of its construction's products; and the products a construction may take under condition 2 if CG then took no iteration.

| run | λ | B | rival | κ | CG | t | products left |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-2 | 4 | C4, ℓ = 50 | 8.89e0 | 6 | 9.1 | 46 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-2 | 8 | C4, ℓ = 50 | 9.02e0 | 7 | 9.8 | 49 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-2 | 16 | C4, ℓ = 50 | 1.03e1 | 7 | 9.7 | 48 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-5 | 4 | C4, ℓ = 200 | 5.61e2 | 57 | 69.5 | 348 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-5 | 8 | C4, ℓ = 200 | 6.74e2 | 62 | 73.2 | 366 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-5 | 16 | C4, ℓ = 200 | 8.46e2 | 69 | 79.6 | 398 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-8 | 4 | C1 | 7.86e5 | 674 | 675.0 | 3375 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-8 | 8 | none | 2.90e9 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_1794397601` | 1e-8 | 16 | none | 2.90e9 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-2 | 4 | C4, ℓ = 100 | 2.97e1 | 13 | 19.2 | 96 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-2 | 8 | C4, ℓ = 100 | 2.59e1 | 13 | 18.6 | 93 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-2 | 16 | C4, ℓ = 100 | 2.60e1 | 13 | 18.3 | 92 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-5 | 4 | C4, ℓ = 200 | 7.22e3 | 222 | 234.5 | 1172 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-5 | 8 | C4, ℓ = 200 | 7.03e3 | 222 | 233.2 | 1166 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-5 | 16 | C4, ℓ = 200 | 7.57e3 | 240 | 250.6 | 1253 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-8 | 4 | none | 3.73e11 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-8 | 8 | none | 3.07e11 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 1e-8 | 16 | none | 3.23e11 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-2 | 4 | C4, ℓ = 100 | 3.24e1 | 15 | 21.2 | 106 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-2 | 8 | C4, ℓ = 100 | 2.93e1 | 14 | 19.6 | 98 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-2 | 16 | C4, ℓ = 100 | 2.83e1 | 14 | 19.3 | 97 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-5 | 4 | C4, ℓ = 200 | 9.66e3 | 245 | 257.5 | 1288 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-5 | 8 | C4, ℓ = 200 | 8.99e3 | 254 | 265.2 | 1326 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-5 | 16 | C4, ℓ = 200 | 1.01e4 | 272 | 282.6 | 1413 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-8 | 4 | none | 1.99e11 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-8 | 8 | none | 1.61e11 | 1000 | 1000.0 | 5000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 1e-8 | 16 | none | 1.68e11 | 1000 | 1000.0 | 5000 |

### C5 and C6 as B grows

By the worst draw, over the measured B of [4, 8, 16]: on each run the C5 and the C6 of least t among k ≤ 24 at λ = 1e-5 and B = 4, and every setting that passes 1 and 2 there at a λ below 1e-2, to the last B it was carried to. f/(Bλ) above 1: K̂ + cI is indefinite. The conditions: 1, κ(arm)/κ(rival) ≤ 0.1 at every B; 2, t(arm)/t(rival) ≤ 0.5 at every B; 3, at B = 100, at most 150 iterations and 2.

| run | arm | λ | products | f/(Bλ) | κ | CG | largest κ(arm)/κ(rival) | largest t(arm)/t(rival) | CG at B = 100 | t(arm)/t(rival) at B = 100 | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | C5, samples, k = 24 | 1e-2 | 640 / 736 / 832 | 1.00e1 / 3.16e1 / 3.16e1 | 1.54e1 / 3.81e1 / 4.38e1 | 9 / 14 / 14 | 4.24e0 | 10.07 | 27 | 13.83 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_1794397601` | C5, samples, k = 24 | 1e-5 | 640 / 736 / 832 | 1.00e4 / 3.16e4 / 3.16e4 | 1.03e4 / 3.18e4 / 3.36e4 | 176 / 274 / 290 | 4.72e1 | 4.75 | 598 | 7.21 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_1794397601` | C5, samples, k = 24 | 1e-8 | 640 / 736 / 832 | 1.00e7 / 3.16e7 / 3.16e7 | 9.97e6 / 3.13e7 / 3.13e7 | 1000 / 1000 / 1000 | 1.27e1 | 1.58 | 1000 | 1.11 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_1794397601` | C6, ℓ = 200, samples, k = 16 | 1e-2 | 573 / 624 / 682 | 1.00e0 / 3.16e0 / 1.00e1 | 2.85e0 / 6.19e0 / 1.36e1 | 4 / 7 / 9 | 1.31e0 | 8.00 | 28 | 11.40 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_1794397601` | C6, ℓ = 200, samples, k = 16 | 1e-5 | 573 / 624 / 682 | 1.00e3 / 3.16e3 / 1.00e4 | 1.17e3 / 3.53e3 / 1.04e4 | 90 / 130 / 205 | 1.23e1 | 3.43 | 600 | 6.97 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_1794397601` | C6, ℓ = 200, samples, k = 16 | 1e-8 | 573 / 624 / 682 | 1.00e6 / 3.16e6 / 1.00e7 | 1.07e6 / 3.16e6 / 9.97e6 | 1000 / 1000 / 1000 | 1.36e0 | 1.57 | 1000 | 1.09 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C5, samples, k = 16 | 1e-2 | 448 / 512 / 576 | 3.16e2 / 1.00e3 / 1.00e3 | 4.40e2 / 1.20e3 / 1.28e3 | 46 / 54 / 57 | 4.92e1 | 6.26 | 77 | 8.52 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C5, samples, k = 16 | 1e-5 | 448 / 512 / 576 | 3.16e5 / 1.00e6 / 1.00e6 | 3.18e5 / 1.00e6 / 1.04e6 | 922 / 1000 / 1000 | 1.42e2 | 4.51 | 1128 | 4.42 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C5, samples, k = 16 | 1e-8 | 448 / 512 / 576 | 3.16e8 / 1.00e9 / 1.00e9 | 3.16e8 / 9.97e8 / 9.97e8 | 1000 / 1000 / 1000 | 3.25e-3 | 1.06 | 1000 | 1.08 | fails 2, 3 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C6, ℓ = 200, samples, k = 16 | 1e-2 | 573 / 624 / 682 | 3.16e1 / 1.00e2 / 1.00e2 | 4.41e1 / 1.21e2 / 1.44e2 | 23 / 29 / 32 | 5.53e0 | 5.47 | 51 | 7.62 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C6, ℓ = 200, samples, k = 16 | 1e-5 | 573 / 624 / 682 | 3.16e4 / 1.00e5 / 1.00e5 | 3.17e4 / 1.00e5 / 1.06e5 | 382 / 720 / 805 | 1.43e1 | 3.48 | 2353 | 8.95 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C6, ℓ = 200, samples, k = 16 | 1e-8 | 573 / 624 / 682 | 3.16e7 / 1.00e8 / 1.00e8 | 3.16e7 / 1.00e8 / 1.00e8 | 1000 / 1000 / 1000 | 3.26e-4 | 1.07 | 1000 | 1.09 | fails 2, 3 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C5, samples, k = 24 | 1e-2 | 640 / 736 / 832 | 1.00e2 / 3.16e2 / 3.16e2 | 1.42e2 / 3.88e2 / 4.41e2 | 33 / 41 / 45 | 1.56e1 | 6.64 | 69 | 10.25 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C5, samples, k = 24 | 1e-5 | 640 / 736 / 832 | 1.00e5 / 3.16e5 / 3.16e5 | 1.04e5 / 3.22e5 / 3.35e5 | 617 / 1000 / 1000 | 3.59e1 | 4.05 | 2052 | 6.75 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C5, samples, k = 24 | 1e-8 | 640 / 736 / 832 | 1.00e8 / 3.16e8 / 3.16e8 | 1.03e8 / 3.16e8 / 3.16e8 | 1000 / 1000 / 1000 | 1.96e-3 | 1.08 | 1000 | 1.11 | fails 2, 3 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C6, ℓ = 200, samples, k = 16 | 1e-2 | 573 / 624 / 682 | 3.16e1 / 1.00e2 / 1.00e2 | 6.44e1 / 1.33e2 / 1.33e2 | 26 / 31 / 32 | 4.71e0 | 5.19 | 43 | 7.35 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C6, ℓ = 200, samples, k = 16 | 1e-5 | 573 / 624 / 682 | 3.16e4 / 1.00e5 / 1.00e5 | 4.70e4 / 1.01e5 / 1.04e5 | 404 / 720 / 776 | 1.12e1 | 2.99 | 2000 | 6.51 | fails 1, 2, 3 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C6, ℓ = 200, samples, k = 16 | 1e-8 | 573 / 624 / 682 | 3.16e7 / 1.00e8 / 1.00e8 | 4.66e7 / 9.99e7 / 9.99e7 | 1000 / 1000 / 1000 | 6.21e-4 | 1.07 | 1000 | 1.09 | fails 2, 3 |

### Whether a nested construction could serve

At B = 4 and λ = 1e-5, with every block's truncated SVD and 3k products beside C4's, the least Levitt and Martinsson's nested construction takes: of k ∈ [8, 16, 24, 32, 48, 64, 96, 128] meeting condition 1, the one of least t; "none" if none of these k does. Above 0.5 in the last column even exact truncations fail condition 2 at this B: strong evidence against such a construction, not a proof, since the best blocks need not give the fewest iterations. At or below, it is not ruled out.

| run | ℓ | tree | k | products | κ(best case)/κ(rival) | CG | t(best case)/t(rival) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 0 | longest | 128 | 384 | 7.33e-2 | 16 | 0.78 |
| `poisson_fno_n129_s64_p0_1794397601` | 0 | samples | 128 | 384 | 9.43e-2 | 12 | 0.73 |
| `poisson_fno_n129_s64_p0_1794397601` | 50 | longest | 96 | 319 | 8.26e-2 | 15 | 0.68 |
| `poisson_fno_n129_s64_p0_1794397601` | 50 | samples | 96 | 319 | 8.63e-2 | 16 | 0.69 |
| `poisson_fno_n129_s64_p0_1794397601` | 100 | longest | 128 | 446 | 3.96e-2 | 9 | 0.77 |
| `poisson_fno_n129_s64_p0_1794397601` | 100 | samples | 96 | 350 | 9.62e-2 | 12 | 0.68 |
| `poisson_fno_n129_s64_p0_1794397601` | 200 | longest | 48 | 269 | 8.88e-2 | 17 | 0.63 |
| `poisson_fno_n129_s64_p0_1794397601` | 200 | samples | 48 | 269 | 8.28e-2 | 15 | 0.60 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 0 | longest | 128 | 384 | 8.79e-2 | 51 | 0.38 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 0 | samples | none | | | | |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | longest | 128 | 415 | 6.46e-2 | 48 | 0.38 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | samples | 128 | 415 | 6.30e-2 | 50 | 0.39 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | longest | 96 | 350 | 8.71e-2 | 53 | 0.38 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | samples | 128 | 446 | 5.54e-2 | 44 | 0.38 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | longest | 64 | 317 | 8.32e-2 | 55 | 0.37 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | samples | 128 | 509 | 3.66e-2 | 34 | 0.36 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 0 | longest | 128 | 384 | 6.93e-2 | 54 | 0.36 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 0 | samples | 128 | 384 | 7.91e-2 | 54 | 0.36 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | longest | 128 | 415 | 5.32e-2 | 49 | 0.35 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | samples | 128 | 415 | 5.05e-2 | 47 | 0.34 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | longest | 96 | 350 | 7.85e-2 | 53 | 0.34 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | samples | 96 | 350 | 6.80e-2 | 53 | 0.34 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | longest | 96 | 413 | 4.99e-2 | 47 | 0.34 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | samples | 64 | 317 | 7.33e-2 | 56 | 0.34 |

### Ranks of the batch matrix

From dense: per level, coarsest first, the most singular values above the cut of an off-diagonal block (HODLR); after the semicolon, of a child cluster's whole off-diagonal row (HSS).

| run | B | tree | 1e-2‖K‖ | 1e-4‖K‖ | Bλ, λ = 1e-2 | Bλ, λ = 1e-5 | Bλ, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 4 | longest | 4 2 2 2 2 2; 4 3 3 3 3 2 | 44 24 15 10 8 6; 44 38 32 24 18 14 | 28 15 9 6 6 4; 28 23 21 16 13 9 | 575 312 175 101 72 39; 575 482 352 225 128 64 | 1763 885 420 224 128 64; 1763 925 495 256 128 64 |
| `poisson_fno_n129_s64_p0_1794397601` | 4 | samples | 3 2 2 1 1 1; 3 4 3 2 2 2 | 45 23 18 11 6 4; 45 39 30 23 16 13 | 28 14 11 6 4 3; 28 24 20 13 11 7 | 591 331 240 136 69 41; 591 546 391 225 120 64 | 1771 895 449 225 108 57; 1771 931 490 254 128 64 |
| `poisson_fno_n129_s64_p0_1794397601` | 8 | longest | 4 3 2 2 2 2 1; 4 4 4 3 3 3 3 | 63 34 21 15 10 7 5; 63 55 47 36 24 18 13 | 32 19 12 8 7 5 4; 32 28 25 21 14 11 8 | 798 437 248 151 97 60 32; 798 672 527 358 226 127 64 | 3435 1730 840 448 253 127 64; 3435 1815 976 512 256 128 64 |
| `poisson_fno_n129_s64_p0_1794397601` | 8 | samples | 4 2 2 2 1 1 1; 4 4 4 3 2 2 2 | 65 36 19 15 8 5 3; 65 56 43 30 21 15 11 | 33 20 10 9 5 4 2; 33 29 22 17 11 9 7 | 833 461 258 192 111 56 35; 833 729 596 397 224 120 64 | 3457 1745 889 449 224 105 56; 3457 1816 942 489 253 128 64 |
| `poisson_fno_n129_s64_p0_1794397601` | 16 | longest | 4 3 3 2 2 2 1 1; 4 3 3 3 3 3 3 3 | 77 41 28 16 11 7 7 5; 77 67 52 43 34 23 17 12 | 37 21 15 9 6 5 5 3; 37 32 27 23 18 14 10 8 | 1112 612 387 209 127 80 55 30; 1112 953 739 553 387 241 128 64 | 6610 3344 1717 839 448 252 128 64; 6610 3604 1824 976 512 256 128 64 |
| `poisson_fno_n129_s64_p0_1794397601` | 16 | samples | 4 3 2 2 2 1 1 1; 4 4 4 3 3 2 2 2 | 88 45 29 19 11 6 4 3; 88 75 55 41 27 17 13 10 | 42 24 15 10 6 4 2 2; 42 37 29 21 15 10 8 6 | 1228 668 414 279 150 86 44 28; 1228 1076 817 611 392 223 120 64 | 6718 3428 1763 891 447 224 105 56; 6718 3604 1825 945 488 252 128 64 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 4 | longest | 1 1 1 1 1 1; 1 1 1 1 1 1 | 19 11 6 5 4 4; 19 17 17 13 10 9 | 118 64 38 24 19 12; 118 100 83 63 45 32 | 1095 603 314 185 113 58; 1095 828 480 256 128 64 | 1790 896 425 227 128 64; 1790 963 509 256 128 64 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 4 | samples | 1 1 1 1 1 1; 1 1 1 1 1 1 | 20 11 12 6 4 3; 20 18 16 12 10 8 | 130 77 63 33 19 11; 130 124 94 65 50 37 | 1160 667 378 194 99 55; 1160 881 450 225 121 64 | 1792 899 450 225 114 61; 1792 990 509 256 128 64 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 8 | longest | 1 1 1 1 1 1 1; 1 1 1 1 1 1 1 | 23 13 8 6 5 4 3; 23 22 19 16 12 9 7 | 139 76 47 30 24 15 9; 139 118 102 81 58 41 29 | 1666 950 538 327 199 107 55; 1666 1348 915 512 256 128 64 | 3551 1779 840 448 256 128 64; 3551 1832 993 512 256 128 64 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 8 | samples | 1 1 1 1 1 1 1; 1 1 1 1 1 1 1 | 25 15 9 10 5 3 2; 25 23 20 15 12 10 7 | 156 97 56 50 25 14 8; 156 144 124 88 60 47 33 | 1841 1031 606 352 182 94 54; 1841 1454 894 450 225 121 64 | 3566 1785 898 450 225 112 59; 3566 1867 998 509 256 128 64 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 16 | longest | 1 1 1 1 1 1 1 1; 1 1 1 1 1 1 1 1 | 26 14 11 6 5 4 3 2; 26 24 20 17 14 10 9 7 | 161 97 65 37 24 18 13 8; 161 144 117 98 77 55 40 29 | 2549 1425 931 500 310 191 108 56; 2549 2121 1475 929 512 256 128 64 | 7011 3521 1781 840 448 256 128 64; 7011 3607 1860 998 512 256 128 64 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 16 | samples | 1 1 1 1 1 1 1 1; 1 1 1 1 1 1 1 1 | 29 18 13 8 6 3 2 1; 29 27 23 18 14 10 7 6 | 188 113 76 49 34 17 10 6; 188 174 144 118 82 54 43 29 | 2925 1655 1008 587 320 168 87 52; 2925 2465 1583 895 450 225 121 64 | 7058 3558 1788 896 449 225 109 58; 7058 3630 1902 1000 508 256 128 64 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 4 | longest | 2 1 1 1 1 1; 2 2 2 1 1 1 | 25 13 7 6 6 4; 25 22 20 18 15 12 | 126 64 36 26 23 13; 126 106 93 76 54 36 | 1127 609 324 197 119 61; 1127 823 479 256 128 64 | 1781 892 425 230 128 64; 1781 958 508 256 128 64 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 4 | samples | 2 1 1 1 1 1; 2 2 1 1 1 1 | 24 12 12 6 4 3; 24 23 20 15 13 11 | 132 75 55 30 16 12; 132 128 96 63 49 37 | 1175 665 367 193 98 56; 1175 871 450 225 120 64 | 1787 898 449 225 113 61; 1787 982 508 256 128 64 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 8 | longest | 2 1 1 1 1 1 1; 2 2 2 2 1 1 1 | 31 19 10 9 7 5 3; 31 29 27 24 18 14 10 | 151 82 44 33 27 17 11; 151 129 114 96 65 47 30 | 1878 1000 560 357 217 113 59; 1878 1439 936 512 256 128 64 | 3521 1764 840 449 256 128 64; 3521 1837 998 512 256 128 64 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 8 | samples | 2 1 1 1 1 1 1; 2 2 2 1 1 1 1 | 32 19 10 9 6 3 3; 32 30 27 20 14 11 10 | 160 93 48 42 21 12 8; 160 148 126 87 57 43 33 | 1995 1050 605 340 180 93 55; 1995 1535 891 450 225 120 64 | 3541 1776 897 449 225 110 59; 3541 1861 996 508 256 128 64 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 16 | longest | 2 1 1 1 1 1 1 1; 2 2 2 2 2 1 1 1 | 37 22 13 7 6 5 5 3; 37 34 28 26 23 16 12 9 | 190 107 65 33 25 21 14 9; 190 166 129 111 93 66 45 30 | 3101 1635 956 524 340 210 117 60; 3101 2461 1550 946 512 256 128 64 | 6876 3475 1764 840 448 256 128 64; 6876 3610 1867 1003 512 256 128 64 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 16 | samples | 2 1 1 1 1 1 1 1; 2 2 1 1 1 1 1 1 | 38 24 14 9 6 4 3 2; 38 37 29 25 18 12 11 9 | 209 114 69 47 28 15 8 6; 209 193 150 119 79 51 39 30 | 3342 1818 1048 597 310 166 88 52; 3342 2708 1656 891 450 225 120 64 | 6959 3541 1787 896 448 225 107 58; 6959 3623 1916 998 508 256 128 64 |

### C5 and C6 at B = 4: `poisson_fno_n129_s64_p0_1794397601`

Every setting at B = 4: the construction's batch products; f/(Bλ) at λ = 1e-5, above 1 where K̂ + cI is indefinite; κ; CG on the residual, plain and without rounding, 1000 the cap. The geometric mean and the range over 3 seeds. "Best case": the blocks' truncated SVDs in place of `peel`, one seed, with 3k products, the least of the nested construction above.

| arm | products | f/(Bλ) | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 | CG without rounding, λ = 1e-2 | CG without rounding, λ = 1e-5 | CG without rounding, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C5, longest, k = 4 | 160 | 3.16e5 | 4.08e2 [3.67e2, 4.78e2] | 2.96e5 [2.93e5, 3.01e5] | 2.93e8 [2.92e8, 2.94e8] | 21 [21, 22] | 348 [339, 354] | 1000 | 18 [18, 19] | 115 [114, 115] | 484 |
| C5, longest, k = 8 | 256 | 1.00e5 | 1.36e2 [1.19e2, 1.66e2] | 9.88e4 [9.84e4, 9.91e4] | 9.75e7 [9.74e7, 9.75e7] | 17 [16, 17] | 301 [296, 304] | 1000 | 17 [16, 17] | 115 | 484 [482, 485] |
| C5, longest, k = 16 | 448 | 3.16e4 | 4.11e1 [4.05e1, 4.16e1] | 3.16e4 [3.15e4, 3.17e4] | 3.14e7 [3.14e7, 3.14e7] | 13 | 247 [238, 262] | 1000 | 13 | 114 | 483 [482, 485] |
| C5, longest, k = 24 | 640 | 1.00e4 | 1.53e1 [1.50e1, 1.57e1] | 1.03e4 [1.02e4, 1.03e4] | 9.97e6 [9.97e6, 9.97e6] | 8 [8, 9] | 179 [176, 185] | 1000 | 8 [8, 9] | 112 [111, 112] | 484 [482, 485] |
| C5, samples, k = 4 | 160 | 3.16e5 | 3.62e2 [3.20e2, 4.08e2] | 2.94e5 [2.93e5, 2.96e5] | 2.92e8 [2.91e8, 2.92e8] | 21 [20, 21] | 352 [344, 363] | 1000 | 18 [18, 19] | 115 [114, 115] | 485 [484, 486] |
| C5, samples, k = 8 | 256 | 1.00e5 | 1.14e2 [1.12e2, 1.16e2] | 9.79e4 [9.78e4, 9.82e4] | 9.74e7 [9.73e7, 9.74e7] | 17 | 309 [298, 321] | 1000 | 17 | 115 [114, 116] | 484 [484, 485] |
| C5, samples, k = 16 | 448 | 2.15e4 [1.00e4, 3.16e4] | 3.31e1 [2.11e1, 4.19e1] | 2.35e4 [1.26e4, 3.26e4] | 2.28e7 [1.20e7, 3.14e7] | 12 [10, 13] | 225 [194, 245] | 1000 | 12 [10, 13] | 113 | 483 [482, 483] |
| C5, samples, k = 24 | 640 | 1.00e4 | 1.48e1 [1.41e1, 1.54e1] | 1.02e4 [1.02e4, 1.03e4] | 9.97e6 [9.97e6, 9.97e6] | 9 | 172 [167, 176] | 1000 | 9 | 109 [109, 110] | 480 |
| C6, ℓ = 50, longest, k = 4 | 191 | 4.64e4 [3.16e4, 1.00e5] | 6.60e1 [4.46e1, 1.29e2] | 4.59e4 [3.15e4, 9.74e4] | 4.57e7 [3.14e7, 9.74e7] | 15 [13, 17] | 261 [241, 300] | 1000 | 15 [13, 17] | 114 [112, 115] | 482 [481, 485] |
| C6, ℓ = 50, longest, k = 8 | 287 | 2.15e4 [1.00e4, 3.16e4] | 3.12e1 [1.99e1, 3.94e1] | 2.35e4 [1.30e4, 3.16e4] | 2.32e7 [1.27e7, 3.14e7] | 12 [9, 13] | 220 [183, 243] | 1000 | 12 [9, 13] | 112 [111, 114] | 483 [482, 484] |
| C6, ℓ = 50, longest, k = 16 | 479 | 6.81e3 [3.16e3, 1.00e4] | 1.28e1 [9.94e0, 1.49e1] | 9.85e3 [9.35e3, 1.01e4] | 9.59e6 [8.87e6, 9.97e6] | 8 [6, 9] | 160 [135, 177] | 1000 | 8 [6, 9] | 109 [106, 111] | 482 [482, 483] |
| C6, ℓ = 50, longest, k = 24 | 671 | 3.16e3 | 6.25e0 [5.69e0, 6.72e0] | 3.34e3 [3.29e3, 3.42e3] | 3.20e6 [3.16e6, 3.28e6] | 6 | 122 [120, 124] | 1000 | 6 | 102 [101, 103] | 482 [481, 484] |
| C6, ℓ = 50, samples, k = 4 | 191 | 3.16e4 | 4.43e1 [4.06e1, 4.90e1] | 3.16e4 [3.14e4, 3.19e4] | 3.14e7 [3.14e7, 3.16e7] | 14 | 244 [234, 257] | 1000 | 14 | 113 [112, 113] | 482 [481, 484] |
| C6, ℓ = 50, samples, k = 8 | 287 | 1.00e4 | 1.95e1 [1.55e1, 2.68e1] | 1.20e4 [1.03e4, 1.60e4] | 1.15e7 [9.97e6, 1.52e7] | 9 [8, 9] | 182 [174, 190] | 1000 | 9 [8, 9] | 111 [110, 112] | 480 [480, 481] |
| C6, ℓ = 50, samples, k = 16 | 479 | 4.64e3 [3.16e3, 1.00e4] | 1.04e1 [8.19e0, 1.36e1] | 6.46e3 [3.87e3, 1.01e4] | 6.14e6 [3.61e6, 9.97e6] | 7 [6, 8] | 157 [133, 187] | 1000 | 7 [6, 8] | 107 [105, 110] | 480 [479, 481] |
| C6, ℓ = 50, samples, k = 24 | 671 | 3.16e3 | 5.70e0 [5.62e0, 5.80e0] | 3.29e3 [3.27e3, 3.31e3] | 3.16e6 [3.16e6, 3.16e6] | 6 | 118 [114, 125] | 1000 | 6 | 101 [100, 103] | 479 [478, 480] |
| C6, ℓ = 100, longest, k = 4 | 222 | 2.15e4 [1.00e4, 3.16e4] | 3.36e1 [2.26e1, 4.17e1] | 2.17e4 [1.04e4, 3.14e4] | 2.14e7 [9.97e6, 3.14e7] | 12 [9, 13] | 217 [181, 243] | 1000 | 12 [9, 13] | 112 [111, 113] | 482 |
| C6, ℓ = 100, longest, k = 8 | 318 | 1.00e4 | 1.45e1 [1.43e1, 1.47e1] | 1.00e4 [1.00e4, 1.01e4] | 9.97e6 [9.97e6, 9.97e6] | 8 [8, 9] | 171 | 1000 | 8 [8, 9] | 111 [110, 111] | 483 [481, 484] |
| C6, ℓ = 100, longest, k = 16 | 510 | 3.16e3 | 6.03e0 [5.97e0, 6.08e0] | 3.25e3 [3.24e3, 3.27e3] | 3.16e6 [3.16e6, 3.17e6] | 6 | 120 [114, 125] | 1000 | 6 | 102 [102, 103] | 481 [480, 483] |
| C6, ℓ = 100, longest, k = 24 | 702 | 3.16e3 | 5.47e0 [5.25e0, 5.70e0] | 3.22e3 [3.20e3, 3.25e3] | 3.16e6 [3.16e6, 3.16e6] | 6 | 117 [113, 121] | 1000 | 6 | 101 | 481 [479, 483] |
| C6, ℓ = 100, samples, k = 4 | 222 | 2.15e4 [1.00e4, 3.16e4] | 2.95e1 [1.56e1, 4.31e1] | 2.15e4 [1.00e4, 3.15e4] | 2.14e7 [9.97e6, 3.14e7] | 11 [8, 13] | 218 [178, 242] | 1000 | 11 [8, 13] | 113 [110, 114] | 483 [482, 484] |
| C6, ℓ = 100, samples, k = 8 | 318 | 6.81e3 [3.16e3, 1.00e4] | 1.20e1 [8.79e0, 1.41e1] | 9.10e3 [7.50e3, 1.00e4] | 8.86e6 [6.99e6, 9.97e6] | 8 [7, 8] | 167 [141, 183] | 1000 | 8 [7, 8] | 108 [104, 110] | 480 [479, 481] |
| C6, ℓ = 100, samples, k = 16 | 510 | 3.16e3 | 5.71e0 [5.64e0, 5.77e0] | 3.24e3 [3.21e3, 3.30e3] | 3.16e6 [3.16e6, 3.16e6] | 6 | 121 [118, 125] | 1000 | 6 | 101 [101, 102] | 478 [477, 479] |
| C6, ℓ = 100, samples, k = 24 | 702 | 3.16e3 | 5.16e0 [5.10e0, 5.20e0] | 3.21e3 [3.20e3, 3.22e3] | 3.16e6 [3.16e6, 3.16e6] | 6 | 120 [118, 121] | 1000 | 6 | 101 [101, 102] | 479 [479, 480] |
| C6, ℓ = 200, longest, k = 4 | 285 | 1.00e4 | 1.45e1 [1.30e1, 1.71e1] | 1.00e4 [1.00e4, 1.01e4] | 9.97e6 [9.97e6, 9.97e6] | 8 | 173 [168, 178] | 1000 | 8 | 110 [109, 111] | 484 [483, 484] |
| C6, ℓ = 200, longest, k = 8 | 381 | 3.16e3 | 5.72e0 [5.54e0, 6.05e0] | 3.21e3 [3.19e3, 3.24e3] | 3.16e6 [3.16e6, 3.16e6] | 6 | 121 [118, 124] | 1000 | 6 | 101 [101, 102] | 481 |
| C6, ℓ = 200, longest, k = 16 | 573 | 2.15e3 [1.00e3, 3.16e3] | 4.37e0 [3.16e0, 5.27e0] | 2.33e3 [1.23e3, 3.20e3] | 2.27e6 [1.17e6, 3.16e6] | 5 [4, 6] | 108 [89, 121] | 1000 | 5 [4, 6] | 96 [88, 101] | 479 [478, 480] |
| C6, ℓ = 200, longest, k = 24 | 765 | 1.00e3 | 2.67e0 [2.61e0, 2.71e0] | 1.06e3 [1.03e3, 1.09e3] | 1.00e6 [1.00e6, 1.01e6] | 4 | 81 [77, 83] | 1000 | 4 | 81 [77, 83] | 478 [476, 479] |
| C6, ℓ = 200, samples, k = 4 | 285 | 4.64e3 [3.16e3, 1.00e4] | 8.69e0 [6.52e0, 1.38e1] | 4.95e3 [3.49e3, 1.00e4] | 4.88e6 [3.38e6, 9.97e6] | 6 [5, 8] | 140 [126, 171] | 1000 | 6 [5, 8] | 105 [102, 110] | 481 [479, 483] |
| C6, ℓ = 200, samples, k = 8 | 381 | 3.16e3 | 5.43e0 [5.22e0, 5.59e0] | 3.22e3 [3.18e3, 3.24e3] | 3.16e6 [3.16e6, 3.16e6] | 6 | 122 [120, 123] | 1000 | 6 | 101 [100, 102] | 480 [479, 480] |
| C6, ℓ = 200, samples, k = 16 | 573 | 1.00e3 | 2.81e0 [2.75e0, 2.85e0] | 1.10e3 [1.06e3, 1.17e3] | 1.02e6 [1.00e6, 1.07e6] | 4 | 87 [83, 90] | 1000 | 4 | 85 [83, 87] | 475 [474, 476] |
| C6, ℓ = 200, samples, k = 24 | 765 | 1.00e3 | 2.52e0 [2.51e0, 2.53e0] | 1.04e3 [1.04e3, 1.04e3] | 1.00e6 [1.00e6, 1.00e6] | 4 | 80 [79, 81] | 1000 | 4 | 80 [79, 81] | 475 [473, 476] |
| C5, longest, k = 32 | 832 | 3.16e3 | 7.54e0 [6.63e0, 9.35e0] | 5.51e3 [3.45e3, 1.21e4] | 5.15e6 [3.26e6, 1.13e7] | 6 | 126 [125, 127] | 1000 | 6 | 104 [104, 105] | 484 [484, 485] |
| C5, longest, k = 64 | 1600 | 1.00e3 | 2.70e0 [2.70e0, 2.71e0] | 1.13e3 [1.12e3, 1.13e3] | 1.06e6 [1.06e6, 1.07e6] | 4 | 81 [76, 84] | 1000 | 4 | 81 [76, 84] | 478 [476, 479] |
| C5, longest, k = 128 | 3136 | 3.16e2 | 1.49e0 [1.49e0, 1.50e0] | 3.48e2 [3.47e2, 3.49e2] | 3.35e5 [3.34e5, 3.37e5] | 3 | 51 [50, 51] | 764 [747, 780] | 3 | 51 [50, 51] | 458 [457, 458] |
| C5, samples, k = 32 | 832 | 3.16e3 | 6.27e0 [6.13e0, 6.38e0] | 3.48e3 [3.43e3, 3.52e3] | 3.19e6 [3.16e6, 3.24e6] | 6 | 122 [120, 125] | 1000 | 6 | 104 [104, 105] | 480 [479, 480] |
| C5, samples, k = 64 | 1600 | 1.00e3 | 2.62e0 [2.57e0, 2.67e0] | 1.14e3 [1.12e3, 1.17e3] | 1.05e6 [1.04e6, 1.05e6] | 4 | 82 [81, 83] | 1000 | 4 | 82 [81, 83] | 475 [475, 476] |
| C5, samples, k = 128 | 3136 | 3.16e2 | 1.48e0 [1.47e0, 1.48e0] | 3.48e2 [3.47e2, 3.49e2] | 3.33e5 [3.31e5, 3.36e5] | 3 | 51 [51, 52] | 773 [750, 805] | 3 | 51 [51, 52] | 455 [454, 456] |
| C6, ℓ = 200, longest, k = 32 | 957 | 1.00e3 | 2.51e0 [2.48e0, 2.53e0] | 1.04e3 [1.04e3, 1.05e3] | 1.00e6 [1.00e6, 1.00e6] | 4 | 80 [78, 81] | 1000 | 4 | 80 [78, 81] | 476 [476, 477] |
| C6, ℓ = 200, longest, k = 64 | 1725 | 3.16e2 | 1.55e0 [1.53e0, 1.57e0] | 3.65e2 [3.62e2, 3.67e2] | 3.35e5 [3.34e5, 3.37e5] | 3 | 51 [50, 51] | 779 [749, 802] | 3 | 51 [50, 51] | 459 [458, 460] |
| C6, ℓ = 200, longest, k = 128 | 3261 | 1.00e2 | 1.18e0 [1.18e0, 1.18e0] | 1.17e2 [1.17e2, 1.18e2] | 1.10e5 [1.09e5, 1.10e5] | 2 | 31 [30, 31] | 496 [487, 513] | 2 | 31 [30, 31] | 411 [410, 412] |
| C6, ℓ = 200, samples, k = 32 | 957 | 1.00e3 | 2.42e0 [2.39e0, 2.46e0] | 1.03e3 [1.03e3, 1.04e3] | 1.00e6 [1.00e6, 1.00e6] | 4 | 80 [78, 82] | 1000 | 4 | 80 [78, 82] | 473 [473, 474] |
| C6, ℓ = 200, samples, k = 64 | 1725 | 3.16e2 | 1.51e0 [1.50e0, 1.52e0] | 3.54e2 [3.49e2, 3.58e2] | 3.35e5 [3.32e5, 3.39e5] | 3 | 51 | 751 [736, 772] | 3 | 51 | 455 [455, 456] |
| C6, ℓ = 200, samples, k = 128 | 3261 | 1.00e2 | 1.17e0 [1.17e0, 1.17e0] | 1.16e2 [1.16e2, 1.17e2] | 1.08e5 [1.07e5, 1.09e5] | 2 | 31 | 492 [488, 498] | 2 | 31 | 406 [404, 408] |
| C5, longest, k = 8, best case | 24 | 3.16e3 | 1.20e1 | 5.27e3 | 5.27e6 | 6 | 148 | 1000 | 6 | 105 | 478 |
| C5, longest, k = 16, best case | 48 | 1.00e3 | 4.84e0 | 1.66e3 | 1.65e6 | 4 | 88 | 1000 | 4 | 99 | 471 |
| C5, longest, k = 24, best case | 72 | 3.16e2 | 3.06e0 | 1.33e3 | 1.28e6 | 3 | 59 | 1000 | 3 | 56 | 456 |
| C5, longest, k = 32, best case | 96 | 3.16e2 | 2.13e0 | 4.65e2 | 4.56e5 | 2 | 48 | 822 | 2 | 48 | 455 |
| C5, longest, k = 48, best case | 144 | 1.00e2 | 1.56e0 | 2.82e2 | 2.61e5 | 2 | 32 | 579 | 2 | 33 | 446 |
| C5, longest, k = 64, best case | 192 | 1.00e2 | 1.35e0 | 1.43e2 | 1.33e5 | 2 | 25 | 517 | 2 | 25 | 444 |
| C5, longest, k = 96, best case | 288 | 3.16e1 | 1.17e0 | 6.54e1 | 5.64e4 | 2 | 18 | 294 | 2 | 18 | 358 |
| C5, longest, k = 128, best case | 384 | 3.16e1 | 1.09e0 | 4.11e1 | 3.71e4 | 2 | 16 | 271 | 2 | 16 | 324 |
| C5, samples, k = 8, best case | 24 | 1.00e3 | 1.36e1 | 1.55e4 | 1.56e7 | 7 | 122 | 1000 | 7 | 112 | 471 |
| C5, samples, k = 16, best case | 48 | 3.16e2 | 4.82e0 | 2.48e3 | 2.50e6 | 5 | 70 | 1000 | 5 | 64 | 451 |
| C5, samples, k = 24, best case | 72 | 3.16e2 | 2.88e0 | 5.55e2 | 5.47e5 | 3 | 54 | 964 | 3 | 55 | 454 |
| C5, samples, k = 32, best case | 96 | 1.00e2 | 2.21e0 | 1.17e3 | 8.22e5 | 2 | 41 | 698 | 2 | 35 | 436 |
| C5, samples, k = 48, best case | 144 | 1.00e2 | 1.56e0 | 2.28e2 | 1.72e5 | 2 | 29 | 531 | 2 | 29 | 440 |
| C5, samples, k = 64, best case | 192 | 3.16e1 | 1.34e0 | 3.59e2 | 2.35e5 | 2 | 25 | 406 | 2 | 25 | 314 |
| C5, samples, k = 96, best case | 288 | 3.16e1 | 1.16e0 | 6.28e1 | 4.99e4 | 2 | 17 | 295 | 2 | 17 | 355 |
| C5, samples, k = 128, best case | 384 | 1.00e1 | 1.09e0 | 5.29e1 | 3.06e4 | 1 | 12 | 197 | 1 | 12 | 171 |
| C6, ℓ = 50, longest, k = 8, best case | 55 | 3.16e2 | 2.98e0 | 5.82e3 | 6.02e6 | 3 | 66 | 1000 | 3 | 58 | 455 |
| C6, ℓ = 50, longest, k = 16, best case | 79 | 3.16e2 | 2.12e0 | 4.55e2 | 4.43e5 | 2 | 51 | 896 | 2 | 51 | 457 |
| C6, ℓ = 50, longest, k = 24, best case | 103 | 1.00e2 | 1.78e0 | 9.01e2 | 8.42e5 | 2 | 41 | 741 | 2 | 35 | 439 |
| C6, ℓ = 50, longest, k = 32, best case | 127 | 1.00e2 | 1.56e0 | 3.65e2 | 3.28e5 | 2 | 33 | 607 | 2 | 32 | 451 |
| C6, ℓ = 50, longest, k = 48, best case | 175 | 1.00e2 | 1.34e0 | 1.38e2 | 1.33e5 | 2 | 28 | 536 | 2 | 28 | 450 |
| C6, ℓ = 50, longest, k = 64, best case | 223 | 3.16e1 | 1.22e0 | 1.44e2 | 1.23e5 | 2 | 19 | 367 | 2 | 19 | 310 |
| C6, ℓ = 50, longest, k = 96, best case | 319 | 3.16e1 | 1.12e0 | 4.64e1 | 4.21e4 | 2 | 15 | 287 | 2 | 15 | 333 |
| C6, ℓ = 50, longest, k = 128, best case | 415 | 1.00e1 | 1.07e0 | 3.37e1 | 2.40e4 | 1 | 11 | 187 | 1 | 11 | 170 |
| C6, ℓ = 50, samples, k = 8, best case | 55 | 3.16e2 | 2.83e0 | 6.82e2 | 6.80e5 | 3 | 59 | 1000 | 3 | 57 | 453 |
| C6, ℓ = 50, samples, k = 16, best case | 79 | 1.00e2 | 2.11e0 | 9.91e2 | 7.97e5 | 3 | 42 | 760 | 3 | 37 | 425 |
| C6, ℓ = 50, samples, k = 24, best case | 103 | 1.00e2 | 1.73e0 | 3.28e2 | 2.56e5 | 2 | 34 | 622 | 2 | 35 | 438 |
| C6, ℓ = 50, samples, k = 32, best case | 127 | 1.00e2 | 1.53e0 | 2.07e2 | 1.82e5 | 2 | 33 | 557 | 2 | 33 | 451 |
| C6, ℓ = 50, samples, k = 48, best case | 175 | 3.16e1 | 1.32e0 | 4.42e2 | 3.79e5 | 2 | 25 | 439 | 2 | 24 | 319 |
| C6, ℓ = 50, samples, k = 64, best case | 223 | 3.16e1 | 1.23e0 | 9.92e1 | 7.40e4 | 2 | 20 | 353 | 2 | 20 | 308 |
| C6, ℓ = 50, samples, k = 96, best case | 319 | 3.16e1 | 1.11e0 | 4.85e1 | 4.04e4 | 2 | 16 | 283 | 2 | 16 | 387 |
| C6, ℓ = 50, samples, k = 128, best case | 415 | 1.00e1 | 1.07e0 | 3.17e1 | 2.19e4 | 1 | 12 | 174 | 1 | 12 | 162 |
| C6, ℓ = 100, longest, k = 8, best case | 86 | 3.16e2 | 2.16e0 | 4.86e2 | 4.75e5 | 2 | 50 | 909 | 2 | 53 | 456 |
| C6, ℓ = 100, longest, k = 16, best case | 110 | 1.00e2 | 1.73e0 | 1.15e3 | 1.17e6 | 2 | 37 | 697 | 2 | 38 | 442 |
| C6, ℓ = 100, longest, k = 24, best case | 134 | 1.00e2 | 1.49e0 | 2.05e2 | 1.89e5 | 2 | 29 | 565 | 2 | 29 | 447 |
| C6, ℓ = 100, longest, k = 32, best case | 158 | 1.00e2 | 1.36e0 | 1.47e2 | 1.40e5 | 2 | 27 | 510 | 2 | 27 | 454 |
| C6, ℓ = 100, longest, k = 48, best case | 206 | 3.16e1 | 1.24e0 | 1.53e2 | 1.35e5 | 2 | 21 | 371 | 2 | 21 | 317 |
| C6, ℓ = 100, longest, k = 64, best case | 254 | 3.16e1 | 1.16e0 | 6.77e1 | 6.06e4 | 2 | 18 | 319 | 2 | 18 | 324 |
| C6, ℓ = 100, longest, k = 96, best case | 350 | 1.00e1 | 1.09e0 | 8.53e1 | 1.08e5 | 1 | 14 | 241 | 1 | 14 | 183 |
| C6, ℓ = 100, longest, k = 128, best case | 446 | 1.00e1 | 1.05e0 | 2.22e1 | 1.69e4 | 1 | 9 | 170 | 1 | 9 | 161 |
| C6, ℓ = 100, samples, k = 8, best case | 86 | 1.00e2 | 1.94e0 | 4.54e2 | 4.52e5 | 2 | 38 | 719 | 2 | 38 | 416 |
| C6, ℓ = 100, samples, k = 16, best case | 110 | 1.00e2 | 1.60e0 | 2.13e2 | 2.05e5 | 2 | 32 | 603 | 2 | 32 | 439 |
| C6, ℓ = 100, samples, k = 24, best case | 134 | 1.00e2 | 1.46e0 | 1.65e2 | 1.57e5 | 2 | 31 | 547 | 2 | 31 | 442 |
| C6, ℓ = 100, samples, k = 32, best case | 158 | 3.16e1 | 1.34e0 | 5.32e2 | 5.38e5 | 2 | 25 | 468 | 2 | 26 | 324 |
| C6, ℓ = 100, samples, k = 48, best case | 206 | 3.16e1 | 1.22e0 | 9.90e1 | 7.62e4 | 2 | 20 | 343 | 2 | 20 | 308 |
| C6, ℓ = 100, samples, k = 64, best case | 254 | 3.16e1 | 1.16e0 | 5.75e1 | 4.86e4 | 2 | 15 | 311 | 2 | 15 | 385 |
| C6, ℓ = 100, samples, k = 96, best case | 350 | 1.00e1 | 1.09e0 | 5.40e1 | 4.07e4 | 1 | 12 | 209 | 1 | 12 | 181 |
| C6, ℓ = 100, samples, k = 128, best case | 446 | 1.00e1 | 1.05e0 | 2.28e1 | 1.65e4 | 1 | 9 | 166 | 1 | 9 | 161 |
| C6, ℓ = 200, longest, k = 8, best case | 149 | 1.00e2 | 1.55e0 | 1.93e2 | 1.75e5 | 2 | 30 | 575 | 2 | 30 | 449 |
| C6, ℓ = 200, longest, k = 16, best case | 173 | 1.00e2 | 1.35e0 | 1.40e2 | 1.34e5 | 2 | 27 | 523 | 2 | 27 | 448 |
| C6, ℓ = 200, longest, k = 24, best case | 197 | 3.16e1 | 1.24e0 | 1.25e2 | 1.03e5 | 2 | 22 | 373 | 2 | 22 | 326 |
| C6, ℓ = 200, longest, k = 32, best case | 221 | 3.16e1 | 1.20e0 | 7.46e1 | 6.40e4 | 2 | 19 | 319 | 2 | 19 | 303 |
| C6, ℓ = 200, longest, k = 48, best case | 269 | 3.16e1 | 1.13e0 | 4.98e1 | 4.49e4 | 2 | 17 | 294 | 2 | 17 | 300 |
| C6, ℓ = 200, longest, k = 64, best case | 317 | 1.00e1 | 1.10e0 | 7.61e1 | 8.91e4 | 1 | 14 | 237 | 1 | 14 | 184 |
| C6, ℓ = 200, longest, k = 96, best case | 413 | 1.00e1 | 1.06e0 | 2.22e1 | 1.68e4 | 1 | 9 | 168 | 1 | 9 | 166 |
| C6, ℓ = 200, longest, k = 128, best case | 509 | 1.00e1 | 1.04e0 | 1.57e1 | 1.24e4 | 1 | 10 | 153 | 1 | 10 | 147 |
| C6, ℓ = 200, samples, k = 8, best case | 149 | 1.00e2 | 1.46e0 | 1.60e2 | 1.59e5 | 2 | 30 | 558 | 2 | 30 | 435 |
| C6, ℓ = 200, samples, k = 16, best case | 173 | 3.16e1 | 1.29e0 | 1.37e2 | 1.18e5 | 2 | 24 | 400 | 2 | 24 | 317 |
| C6, ℓ = 200, samples, k = 24, best case | 197 | 3.16e1 | 1.23e0 | 9.31e1 | 7.90e4 | 2 | 20 | 346 | 2 | 20 | 306 |
| C6, ℓ = 200, samples, k = 32, best case | 221 | 3.16e1 | 1.18e0 | 6.41e1 | 5.51e4 | 2 | 18 | 316 | 2 | 18 | 303 |
| C6, ℓ = 200, samples, k = 48, best case | 269 | 3.16e1 | 1.12e0 | 4.65e1 | 4.21e4 | 2 | 15 | 282 | 2 | 15 | 320 |
| C6, ℓ = 200, samples, k = 64, best case | 317 | 1.00e1 | 1.09e0 | 4.40e1 | 3.23e4 | 1 | 12 | 209 | 1 | 12 | 178 |
| C6, ℓ = 200, samples, k = 96, best case | 413 | 1.00e1 | 1.05e0 | 2.14e1 | 1.55e4 | 1 | 10 | 157 | 1 | 10 | 166 |
| C6, ℓ = 200, samples, k = 128, best case | 509 | 3.16e0 | 1.04e0 | 2.32e1 | 2.06e4 | 1 | 10 | 124 | 1 | 10 | 111 |

### C5 and C6 at B = 4: `poisson_fno_n129_s64_p0_gn_1794402852`

Every setting at B = 4: the construction's batch products; f/(Bλ) at λ = 1e-5, above 1 where K̂ + cI is indefinite; κ; CG on the residual, plain and without rounding, 1000 the cap. The geometric mean and the range over 3 seeds. "Best case": the blocks' truncated SVDs in place of `peel`, one seed, with 3k products, the least of the nested construction above.

| arm | products | f/(Bλ) | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 | CG without rounding, λ = 1e-2 | CG without rounding, λ = 1e-5 | CG without rounding, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C5, longest, k = 4 | 160 | 6.81e6 [3.16e6, 1.00e7] | 7.78e3 [4.33e3, 1.05e4] | 6.94e6 [3.52e6, 9.75e6] | 6.93e9 [3.51e9, 9.75e9] | 71 [68, 75] | 1000 | 1000 | 43 [43, 44] | 238 | 922 [919, 924] |
| C5, longest, k = 8 | 256 | 1.00e6 | 1.27e3 [1.24e3, 1.30e3] | 1.00e6 [1.00e6, 1.00e6] | 9.98e8 [9.98e8, 9.98e8] | 56 [54, 58] | 1000 | 1000 | 43 [42, 43] | 238 [237, 238] | 923 [922, 924] |
| C5, longest, k = 16 | 448 | 3.16e5 | 3.98e2 [3.91e2, 4.05e2] | 3.17e5 [3.17e5, 3.18e5] | 3.16e8 [3.16e8, 3.16e8] | 45 [44, 46] | 904 [881, 930] | 1000 | 40 [40, 41] | 237 [236, 238] | 923 [921, 924] |
| C5, longest, k = 24 | 640 | 1.47e5 [1.00e5, 3.16e5] | 2.92e2 [1.54e2, 4.57e2] | 2.22e5 [1.06e5, 3.26e5] | 2.19e8 [1.04e8, 3.19e8] | 39 [32, 43] | 736 [616, 938] | 1000 | 36 [32, 39] | 238 [237, 238] | 923 [919, 927] |
| C5, samples, k = 4 | 160 | 4.64e6 [3.16e6, 1.00e7] | 5.71e3 [4.11e3, 1.04e4] | 4.59e6 [3.15e6, 9.75e6] | 4.58e9 [3.14e9, 9.74e9] | 66 [62, 68] | 1000 | 1000 | 42 [42, 43] | 237 [237, 238] | 924 [923, 924] |
| C5, samples, k = 8 | 256 | 1.47e6 [1.00e6, 3.16e6] | 4.13e3 [1.27e3, 1.55e4] | 3.88e6 [9.99e5, 1.87e7] | 3.87e9 [9.97e8, 1.86e10] | 64 [59, 73] | 1000 | 1000 | 43 [42, 44] | 238 [237, 239] | 925 [924, 925] |
| C5, samples, k = 16 | 448 | 3.16e5 | 4.08e2 [3.76e2, 4.40e2] | 3.18e5 [3.17e5, 3.18e5] | 3.16e8 [3.16e8, 3.16e8] | 44 [41, 46] | 911 [903, 922] | 1000 | 40 [39, 41] | 237 | 923 [923, 924] |
| C5, samples, k = 24 | 640 | 1.47e5 [1.00e5, 3.16e5] | 2.56e2 [1.85e2, 3.60e2] | 1.90e5 [1.25e5, 3.16e5] | 1.88e8 [1.23e8, 3.16e8] | 39 [38, 40] | 742 [638, 929] | 1000 | 38 [37, 39] | 237 [237, 238] | 922 [921, 924] |
| C6, ℓ = 50, longest, k = 4 | 191 | 4.64e5 [3.16e5, 1.00e6] | 5.89e2 [3.97e2, 1.04e3] | 4.65e5 [3.16e5, 9.97e5] | 4.64e8 [3.16e8, 9.97e8] | 46 [43, 49] | 925 [855, 1000] | 1000 | 40 [39, 41] | 237 [236, 237] | 923 [922, 923] |
| C6, ℓ = 50, longest, k = 8 | 287 | 3.16e5 | 3.75e2 [3.69e2, 3.83e2] | 3.17e5 [3.16e5, 3.17e5] | 3.16e8 [3.16e8, 3.16e8] | 43 | 889 [873, 906] | 1000 | 39 [38, 39] | 237 [236, 237] | 923 [922, 923] |
| C6, ℓ = 50, longest, k = 16 | 479 | 1.00e5 | 1.35e2 [1.28e2, 1.40e2] | 1.01e5 [1.01e5, 1.02e5] | 1.00e8 [1.00e8, 1.01e8] | 32 [32, 33] | 623 [614, 632] | 1000 | 32 [32, 33] | 237 [236, 237] | 922 [921, 923] |
| C6, ℓ = 50, longest, k = 24 | 671 | 1.00e5 | 1.22e2 [1.21e2, 1.24e2] | 1.01e5 [1.00e5, 1.01e5] | 1.00e8 [1.00e8, 1.00e8] | 32 [31, 32] | 619 [607, 627] | 1000 | 32 [31, 32] | 236 | 923 [923, 924] |
| C6, ℓ = 50, samples, k = 4 | 191 | 4.64e5 [3.16e5, 1.00e6] | 5.36e2 [3.74e2, 1.09e3] | 4.64e5 [3.16e5, 9.97e5] | 4.64e8 [3.16e8, 9.97e8] | 48 [45, 53] | 946 [896, 1000] | 1000 | 40 | 237 [237, 238] | 923 [923, 924] |
| C6, ℓ = 50, samples, k = 8 | 287 | 3.16e5 | 3.62e2 [3.51e2, 3.75e2] | 3.16e5 [3.16e5, 3.16e5] | 3.16e8 [3.16e8, 3.16e8] | 43 | 891 [870, 906] | 1000 | 39 [38, 39] | 236 [235, 237] | 923 [922, 923] |
| C6, ℓ = 50, samples, k = 16 | 479 | 1.00e5 | 1.29e2 [1.27e2, 1.31e2] | 1.00e5 [1.00e5, 1.00e5] | 1.00e8 [1.00e8, 1.00e8] | 32 [29, 33] | 614 [608, 620] | 1000 | 32 [29, 33] | 235 [234, 236] | 922 [920, 923] |
| C6, ℓ = 50, samples, k = 24 | 671 | 1.00e5 | 1.21e2 [1.20e2, 1.23e2] | 1.00e5 [1.00e5, 1.00e5] | 1.00e8 [1.00e8, 1.00e8] | 31 [30, 32] | 619 [607, 641] | 1000 | 31 [30, 32] | 234 [233, 235] | 922 [922, 923] |
| C6, ℓ = 100, longest, k = 4 | 222 | 3.16e5 | 3.70e2 [3.50e2, 4.11e2] | 3.16e5 [3.16e5, 3.17e5] | 3.16e8 [3.16e8, 3.16e8] | 43 | 880 [847, 903] | 1000 | 39 | 237 | 923 [923, 924] |
| C6, ℓ = 100, longest, k = 8 | 318 | 2.15e5 [1.00e5, 3.16e5] | 2.66e2 [1.53e2, 3.53e2] | 2.16e5 [1.00e5, 3.16e5] | 2.15e8 [1.00e8, 3.16e8] | 39 [32, 43] | 803 [654, 892] | 1000 | 36 [32, 38] | 236 [234, 237] | 923 [922, 924] |
| C6, ℓ = 100, longest, k = 16 | 510 | 1.00e5 | 1.24e2 [1.19e2, 1.33e2] | 1.00e5 [1.00e5, 1.01e5] | 1.00e8 [1.00e8, 1.00e8] | 31 [30, 32] | 618 [605, 632] | 1000 | 31 [30, 32] | 235 [234, 236] | 922 [922, 923] |
| C6, ℓ = 100, longest, k = 24 | 702 | 6.81e4 [3.16e4, 1.00e5] | 8.61e1 [4.84e1, 1.16e2] | 6.89e4 [3.25e4, 1.00e5] | 6.85e7 [3.22e7, 1.00e8] | 27 [20, 32] | 535 [397, 632] | 1000 | 27 [20, 32] | 233 [229, 236] | 923 [922, 924] |
| C6, ℓ = 100, samples, k = 4 | 222 | 2.15e5 [1.00e5, 3.16e5] | 4.34e2 [3.57e2, 6.11e2] | 4.11e5 [3.16e5, 6.94e5] | 4.10e8 [3.16e8, 6.92e8] | 43 [41, 44] | 807 [668, 893] | 1000 | 39 [38, 39] | 235 [234, 237] | 923 [922, 923] |
| C6, ℓ = 100, samples, k = 8 | 318 | 1.00e5 | 1.33e2 [1.30e2, 1.38e2] | 1.00e5 [1.00e5, 1.00e5] | 1.00e8 [1.00e8, 1.00e8] | 32 [30, 34] | 625 [616, 634] | 1000 | 32 [30, 34] | 234 [232, 235] | 921 [920, 922] |
| C6, ℓ = 100, samples, k = 16 | 510 | 1.00e5 | 1.19e2 [1.16e2, 1.23e2] | 1.00e5 [1.00e5, 1.00e5] | 1.00e8 [1.00e8, 1.00e8] | 31 [30, 32] | 615 [608, 619] | 1000 | 31 [30, 32] | 234 [233, 235] | 922 [921, 922] |
| C6, ℓ = 100, samples, k = 24 | 702 | 4.64e4 [3.16e4, 1.00e5] | 6.52e1 [4.83e1, 1.13e2] | 4.70e4 [3.19e4, 1.00e5] | 4.66e7 [3.16e7, 1.00e8] | 25 [20, 32] | 451 [376, 606] | 1000 | 25 [20, 32] | 230 [228, 234] | 920 [918, 921] |
| C6, ℓ = 200, longest, k = 4 | 285 | 1.00e5 | 1.31e2 [1.22e2, 1.36e2] | 1.00e5 [1.00e5, 1.00e5] | 1.00e8 [1.00e8, 1.00e8] | 30 [30, 31] | 607 [600, 615] | 1000 | 30 [30, 31] | 235 [234, 236] | 923 [922, 924] |
| C6, ℓ = 200, longest, k = 8 | 381 | 6.81e4 [3.16e4, 1.00e5] | 8.78e1 [5.11e1, 1.16e2] | 7.04e4 [3.49e4, 1.00e5] | 7.02e7 [3.47e7, 1.00e8] | 28 [24, 30] | 530 [399, 625] | 1000 | 28 [24, 30] | 234 [231, 236] | 921 [916, 923] |
| C6, ℓ = 200, longest, k = 16 | 573 | 3.16e4 | 4.46e1 [4.38e1, 4.53e1] | 3.18e4 [3.18e4, 3.18e4] | 3.16e7 [3.16e7, 3.16e7] | 24 [23, 24] | 386 [383, 388] | 1000 | 24 [23, 24] | 229 [229, 230] | 922 [922, 923] |
| C6, ℓ = 200, longest, k = 24 | 765 | 3.16e4 | 4.03e1 [3.95e1, 4.16e1] | 3.18e4 [3.18e4, 3.20e4] | 3.16e7 [3.16e7, 3.16e7] | 23 [22, 24] | 374 [370, 376] | 1000 | 23 [22, 24] | 228 | 922 |
| C6, ℓ = 200, samples, k = 4 | 285 | 1.47e5 [1.00e5, 3.16e5] | 1.72e2 [1.19e2, 3.43e2] | 1.47e5 [1.00e5, 3.16e5] | 1.47e8 [1.00e8, 3.16e8] | 34 [30, 42] | 689 [607, 881] | 1000 | 33 [30, 38] | 235 [234, 236] | 923 [922, 924] |
| C6, ℓ = 200, samples, k = 8 | 381 | 3.16e4 | 7.64e1 [5.47e1, 1.14e2] | 5.56e4 [3.19e4, 9.70e4] | 5.54e7 [3.16e7, 9.67e7] | 19 [19, 20] | 409 [375, 432] | 1000 | 19 | 229 [228, 229] | 919 [919, 920] |
| C6, ℓ = 200, samples, k = 16 | 573 | 3.16e4 | 4.28e1 [4.13e1, 4.41e1] | 3.17e4 [3.17e4, 3.17e4] | 3.16e7 [3.16e7, 3.16e7] | 22 [22, 23] | 381 [380, 382] | 1000 | 22 [22, 23] | 227 [227, 228] | 921 [920, 921] |
| C6, ℓ = 200, samples, k = 24 | 765 | 2.15e4 [1.00e4, 3.16e4] | 3.57e1 [2.91e1, 3.97e1] | 2.62e4 [1.78e4, 3.17e4] | 2.60e7 [1.75e7, 3.16e7] | 20 [14, 24] | 333 [260, 380] | 1000 | 20 [14, 24] | 222 [210, 228] | 919 [917, 920] |
| C5, longest, k = 32 | 832 | 1.00e5 | 1.28e2 [1.20e2, 1.37e2] | 1.02e5 [1.01e5, 1.02e5] | 1.00e8 [1.00e8, 1.00e8] | 32 [31, 33] | 599 [595, 606] | 1000 | 32 [31, 33] | 236 [236, 237] | 923 [922, 924] |
| C5, longest, k = 64 | 1600 | 3.16e4 | 4.09e1 [4.05e1, 4.17e1] | 3.32e4 [3.30e4, 3.34e4] | 3.29e7 [3.28e7, 3.32e7] | 24 [23, 24] | 381 [379, 383] | 1000 | 24 [23, 24] | 229 [229, 230] | 921 [920, 922] |
| C5, longest, k = 128 | 3136 | 3.16e3 | 7.52e0 [7.40e0, 7.69e0] | 5.02e3 [4.74e3, 5.32e3] | 4.88e6 [4.65e6, 5.16e6] | 7 | 168 [155, 198] | 1000 | 7 | 183 [157, 203] | 916 [914, 917] |
| C5, samples, k = 32 | 832 | 1.00e5 | 1.25e2 [1.23e2, 1.27e2] | 1.01e5 [1.00e5, 1.01e5] | 1.00e8 [1.00e8, 1.00e8] | 31 [30, 33] | 614 [601, 622] | 1000 | 31 [30, 33] | 235 [235, 236] | 922 [921, 923] |
| C5, samples, k = 64 | 1600 | 3.16e4 | 4.21e1 [4.16e1, 4.29e1] | 3.30e4 [3.28e4, 3.31e4] | 3.27e7 [3.25e7, 3.29e7] | 24 [23, 24] | 376 [375, 379] | 1000 | 24 [23, 24] | 229 [228, 229] | 920 |
| C5, samples, k = 128 | 3136 | 3.16e3 | 9.40e0 [9.10e0, 9.68e0] | 8.43e3 [7.04e3, 9.49e3] | 8.31e6 [6.94e6, 9.32e6] | 8 | 164 [159, 169] | 1000 | 8 | 186 [172, 211] | 917 [915, 918] |
| C6, ℓ = 200, longest, k = 32 | 957 | 2.15e4 [1.00e4, 3.16e4] | 3.71e1 [3.42e1, 3.91e1] | 4.02e4 [3.19e4, 6.41e4] | 3.96e7 [3.16e7, 6.21e7] | 19 [14, 23] | 341 [281, 379] | 1000 | 19 [14, 23] | 222 [210, 229] | 921 [920, 922] |
| C6, ℓ = 200, longest, k = 64 | 1725 | 1.00e4 | 1.41e1 [1.39e1, 1.43e1] | 1.05e4 [1.05e4, 1.06e4] | 1.05e7 [1.04e7, 1.05e7] | 11 | 242 [239, 245] | 1000 | 11 | 203 [202, 204] | 919 [916, 922] |
| C6, ℓ = 200, longest, k = 128 | 3261 | 3.16e3 | 5.26e0 [5.22e0, 5.29e0] | 3.42e3 [3.39e3, 3.44e3] | 3.37e6 [3.34e6, 3.39e6] | 7 | 171 [170, 173] | 1000 | 7 | 171 [170, 173] | 904 [899, 906] |
| C6, ℓ = 200, samples, k = 32 | 957 | 1.47e4 [1.00e4, 3.16e4] | 2.79e1 [2.26e1, 3.79e1] | 2.03e4 [1.61e4, 3.17e4] | 2.01e7 [1.57e7, 3.16e7] | 15 [12, 23] | 329 [275, 435] | 1000 | 15 [12, 23] | 215 [208, 227] | 919 [917, 920] |
| C6, ℓ = 200, samples, k = 64 | 1725 | 1.00e4 | 1.38e1 [1.37e1, 1.40e1] | 1.05e4 [1.04e4, 1.06e4] | 1.04e7 [1.03e7, 1.06e7] | 11 | 248 [248, 249] | 1000 | 11 | 203 [203, 204] | 918 [918, 919] |
| C6, ℓ = 200, samples, k = 128 | 3261 | 3.16e3 | 5.24e0 [5.23e0, 5.27e0] | 3.38e3 [3.34e3, 3.41e3] | 3.35e6 [3.31e6, 3.38e6] | 7 | 172 [171, 173] | 1000 | 7 | 172 [171, 173] | 904 [903, 905] |
| C5, longest, k = 8, best case | 24 | 1.00e5 | 1.71e2 | 1.50e5 | 1.50e8 | 37 | 623 | 1000 | 37 | 234 | 922 |
| C5, longest, k = 16, best case | 48 | 3.16e4 | 4.75e1 | 3.99e4 | 3.99e7 | 18 | 413 | 1000 | 18 | 229 | 918 |
| C5, longest, k = 24, best case | 72 | 1.00e4 | 3.26e1 | 2.46e4 | 2.46e7 | 13 | 285 | 1000 | 13 | 212 | 911 |
| C5, longest, k = 32, best case | 96 | 1.00e4 | 1.70e1 | 1.20e4 | 1.20e7 | 10 | 229 | 1000 | 10 | 210 | 909 |
| C5, longest, k = 48, best case | 144 | 3.16e3 | 9.09e0 | 4.74e3 | 4.74e6 | 8 | 159 | 1000 | 8 | 211 | 898 |
| C5, longest, k = 64, best case | 192 | 1.00e3 | 7.90e0 | 1.53e4 | 1.56e7 | 6 | 123 | 1000 | 6 | 102 | 860 |
| C5, longest, k = 96, best case | 288 | 1.00e3 | 3.28e0 | 1.21e3 | 1.21e6 | 4 | 79 | 1000 | 4 | 83 | 860 |
| C5, longest, k = 128, best case | 384 | 3.16e2 | 2.28e0 | 6.35e2 | 6.24e5 | 3 | 51 | 867 | 3 | 50 | 871 |
| C5, samples, k = 8, best case | 24 | 1.00e5 | 1.63e2 | 1.40e5 | 1.40e8 | 38 | 671 | 1000 | 38 | 234 | 922 |
| C5, samples, k = 16, best case | 48 | 3.16e4 | 5.04e1 | 4.10e4 | 4.10e7 | 17 | 447 | 1000 | 17 | 229 | 919 |
| C5, samples, k = 24, best case | 72 | 1.00e4 | 4.26e1 | 3.08e4 | 3.09e7 | 13 | 289 | 1000 | 13 | 213 | 910 |
| C5, samples, k = 32, best case | 96 | 1.00e4 | 1.72e1 | 1.17e4 | 1.17e7 | 11 | 236 | 1000 | 11 | 211 | 912 |
| C5, samples, k = 48, best case | 144 | 3.16e3 | 1.06e1 | 6.22e3 | 6.22e6 | 8 | 171 | 1000 | 8 | 240 | 895 |
| C5, samples, k = 64, best case | 192 | 3.16e3 | 6.67e0 | 3.63e3 | 3.63e6 | 7 | 143 | 1000 | 7 | 216 | 900 |
| C5, samples, k = 96, best case | 288 | 1.00e3 | 3.98e0 | 1.49e3 | 1.49e6 | 5 | 94 | 1000 | 5 | 89 | 859 |
| C5, samples, k = 128, best case | 384 | 3.16e2 | 2.63e0 | 8.23e2 | 8.25e5 | 4 | 55 | 950 | 4 | 56 | 884 |
| C6, ℓ = 50, longest, k = 8, best case | 55 | 1.00e4 | 3.10e1 | 2.21e4 | 2.21e7 | 13 | 298 | 1000 | 13 | 212 | 911 |
| C6, ℓ = 50, longest, k = 16, best case | 79 | 1.00e4 | 1.60e1 | 1.17e4 | 1.17e7 | 11 | 231 | 1000 | 11 | 210 | 913 |
| C6, ℓ = 50, longest, k = 24, best case | 103 | 3.16e3 | 1.29e1 | 7.02e3 | 6.98e6 | 8 | 186 | 1000 | 8 | 178 | 897 |
| C6, ℓ = 50, longest, k = 32, best case | 127 | 3.16e3 | 8.90e0 | 4.65e3 | 4.64e6 | 8 | 160 | 1000 | 8 | 224 | 897 |
| C6, ℓ = 50, longest, k = 48, best case | 175 | 1.00e3 | 6.36e0 | 3.24e3 | 3.19e6 | 6 | 109 | 1000 | 6 | 101 | 859 |
| C6, ℓ = 50, longest, k = 64, best case | 223 | 1.00e3 | 4.08e0 | 1.49e3 | 1.47e6 | 5 | 92 | 1000 | 5 | 90 | 861 |
| C6, ℓ = 50, longest, k = 96, best case | 319 | 3.16e2 | 2.64e0 | 1.56e3 | 1.53e6 | 4 | 60 | 1000 | 4 | 56 | 918 |
| C6, ℓ = 50, longest, k = 128, best case | 415 | 3.16e2 | 2.01e0 | 4.66e2 | 4.53e5 | 3 | 48 | 795 | 3 | 48 | 852 |
| C6, ℓ = 50, samples, k = 8, best case | 55 | 1.00e4 | 2.38e1 | 1.75e4 | 1.75e7 | 13 | 282 | 1000 | 13 | 213 | 910 |
| C6, ℓ = 50, samples, k = 16, best case | 79 | 3.16e3 | 2.68e1 | 6.85e5 | 7.75e8 | 11 | 282 | 1000 | 11 | 185 | 891 |
| C6, ℓ = 50, samples, k = 24, best case | 103 | 3.16e3 | 1.36e1 | 7.68e3 | 7.68e6 | 9 | 187 | 1000 | 9 | 188 | 894 |
| C6, ℓ = 50, samples, k = 32, best case | 127 | 3.16e3 | 8.90e0 | 4.86e3 | 4.86e6 | 7 | 169 | 1000 | 7 | 180 | 899 |
| C6, ℓ = 50, samples, k = 48, best case | 175 | 1.00e3 | 7.22e0 | 7.89e3 | 7.96e6 | 6 | 122 | 1000 | 6 | 105 | 858 |
| C6, ℓ = 50, samples, k = 64, best case | 223 | 1.00e3 | 4.92e0 | 2.01e3 | 2.01e6 | 5 | 99 | 1000 | 5 | 95 | 860 |
| C6, ℓ = 50, samples, k = 96, best case | 319 | 3.16e2 | 2.94e0 | 1.56e3 | 1.57e6 | 4 | 68 | 1000 | 4 | 61 | 882 |
| C6, ℓ = 50, samples, k = 128, best case | 415 | 3.16e2 | 2.08e0 | 4.55e2 | 4.54e5 | 3 | 50 | 815 | 3 | 50 | 870 |
| C6, ℓ = 100, longest, k = 8, best case | 86 | 1.00e4 | 1.60e1 | 1.20e4 | 1.20e7 | 11 | 238 | 1000 | 11 | 210 | 913 |
| C6, ℓ = 100, longest, k = 16, best case | 110 | 3.16e3 | 1.15e1 | 6.10e3 | 6.07e6 | 8 | 176 | 1000 | 8 | 177 | 896 |
| C6, ℓ = 100, longest, k = 24, best case | 134 | 3.16e3 | 8.15e0 | 4.40e3 | 4.40e6 | 7 | 162 | 1000 | 7 | 191 | 897 |
| C6, ℓ = 100, longest, k = 32, best case | 158 | 1.00e3 | 7.28e0 | 9.24e3 | 9.10e6 | 6 | 128 | 1000 | 6 | 106 | 860 |
| C6, ℓ = 100, longest, k = 48, best case | 206 | 1.00e3 | 4.27e0 | 1.53e3 | 1.52e6 | 5 | 95 | 1000 | 5 | 91 | 859 |
| C6, ℓ = 100, longest, k = 64, best case | 254 | 1.00e3 | 3.34e0 | 1.25e3 | 1.24e6 | 4 | 87 | 1000 | 4 | 85 | 859 |
| C6, ℓ = 100, longest, k = 96, best case | 350 | 3.16e2 | 2.29e0 | 6.28e2 | 6.02e5 | 3 | 53 | 884 | 3 | 54 | 909 |
| C6, ℓ = 100, longest, k = 128, best case | 446 | 3.16e2 | 1.85e0 | 3.99e2 | 3.89e5 | 3 | 47 | 766 | 3 | 47 | 905 |
| C6, ℓ = 100, samples, k = 8, best case | 86 | 3.16e3 | 1.82e1 | 2.28e4 | 2.29e7 | 10 | 229 | 1000 | 10 | 195 | 887 |
| C6, ℓ = 100, samples, k = 16, best case | 110 | 3.16e3 | 1.05e1 | 6.01e3 | 6.01e6 | 8 | 180 | 1000 | 8 | 186 | 895 |
| C6, ℓ = 100, samples, k = 24, best case | 134 | 3.16e3 | 7.95e0 | 4.59e3 | 4.59e6 | 7 | 156 | 1000 | 7 | 172 | 898 |
| C6, ℓ = 100, samples, k = 32, best case | 158 | 1.00e3 | 7.28e0 | 7.29e3 | 7.35e6 | 6 | 128 | 1000 | 6 | 110 | 858 |
| C6, ℓ = 100, samples, k = 48, best case | 206 | 1.00e3 | 4.62e0 | 1.71e3 | 1.71e6 | 5 | 98 | 1000 | 5 | 96 | 858 |
| C6, ℓ = 100, samples, k = 64, best case | 254 | 1.00e3 | 3.55e0 | 1.32e3 | 1.32e6 | 5 | 91 | 1000 | 5 | 87 | 861 |
| C6, ℓ = 100, samples, k = 96, best case | 350 | 3.16e2 | 2.46e0 | 7.07e2 | 7.07e5 | 3 | 54 | 917 | 3 | 53 | 908 |
| C6, ℓ = 100, samples, k = 128, best case | 446 | 3.16e2 | 1.87e0 | 4.00e2 | 3.99e5 | 3 | 44 | 765 | 3 | 44 | 895 |
| C6, ℓ = 200, longest, k = 8, best case | 149 | 3.16e3 | 7.80e0 | 4.29e3 | 4.29e6 | 7 | 159 | 1000 | 7 | 176 | 897 |
| C6, ℓ = 200, longest, k = 16, best case | 173 | 1.00e3 | 6.84e0 | 4.15e3 | 4.09e6 | 5 | 115 | 1000 | 5 | 103 | 857 |
| C6, ℓ = 200, longest, k = 24, best case | 197 | 1.00e3 | 4.81e0 | 1.78e3 | 1.76e6 | 5 | 96 | 1000 | 5 | 96 | 859 |
| C6, ℓ = 200, longest, k = 32, best case | 221 | 1.00e3 | 3.88e0 | 1.45e3 | 1.44e6 | 4 | 95 | 1000 | 4 | 94 | 859 |
| C6, ℓ = 200, longest, k = 48, best case | 269 | 3.16e2 | 3.03e0 | 1.98e3 | 1.90e6 | 4 | 71 | 1000 | 4 | 60 | 954 |
| C6, ℓ = 200, longest, k = 64, best case | 317 | 3.16e2 | 2.43e0 | 6.00e2 | 5.75e5 | 4 | 55 | 913 | 4 | 53 | 947 |
| C6, ℓ = 200, longest, k = 96, best case | 413 | 3.16e2 | 1.90e0 | 4.13e2 | 3.99e5 | 3 | 47 | 807 | 3 | 47 | 877 |
| C6, ℓ = 200, longest, k = 128, best case | 509 | 1.00e2 | 1.62e0 | 1.04e3 | 1.07e6 | 2 | 40 | 651 | 2 | 36 | 479 |
| C6, ℓ = 200, samples, k = 8, best case | 149 | 3.16e3 | 7.33e0 | 4.48e3 | 4.48e6 | 7 | 163 | 1000 | 7 | 171 | 898 |
| C6, ℓ = 200, samples, k = 16, best case | 173 | 1.00e3 | 5.99e0 | 2.70e3 | 2.70e6 | 6 | 114 | 1000 | 6 | 104 | 854 |
| C6, ℓ = 200, samples, k = 24, best case | 197 | 1.00e3 | 4.69e0 | 1.97e3 | 1.97e6 | 5 | 103 | 1000 | 5 | 96 | 858 |
| C6, ℓ = 200, samples, k = 32, best case | 221 | 1.00e3 | 3.88e0 | 1.49e3 | 1.49e6 | 5 | 95 | 1000 | 5 | 92 | 858 |
| C6, ℓ = 200, samples, k = 48, best case | 269 | 3.16e2 | 3.20e0 | 1.45e3 | 1.46e6 | 4 | 71 | 1000 | 4 | 65 | 942 |
| C6, ℓ = 200, samples, k = 64, best case | 317 | 3.16e2 | 2.52e0 | 6.60e2 | 6.60e5 | 4 | 56 | 958 | 4 | 55 | 973 |
| C6, ℓ = 200, samples, k = 96, best case | 413 | 3.16e2 | 1.93e0 | 4.13e2 | 4.12e5 | 3 | 48 | 812 | 3 | 48 | 942 |
| C6, ℓ = 200, samples, k = 128, best case | 509 | 1.00e2 | 1.64e0 | 2.64e2 | 2.65e5 | 2 | 34 | 564 | 2 | 34 | 486 |

### C5 and C6 at B = 4: `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230`

Every setting at B = 4: the construction's batch products; f/(Bλ) at λ = 1e-5, above 1 where K̂ + cI is indefinite; κ; CG on the residual, plain and without rounding, 1000 the cap. The geometric mean and the range over 3 seeds. "Best case": the blocks' truncated SVDs in place of `peel`, one seed, with 3k products, the least of the nested construction above.

| arm | products | f/(Bλ) | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 | CG without rounding, λ = 1e-2 | CG without rounding, λ = 1e-5 | CG without rounding, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C5, longest, k = 4 | 160 | 4.64e6 [3.16e6, 1.00e7] | 5.49e3 [3.85e3, 9.80e3] | 4.63e6 [3.13e6, 9.53e6] | 4.62e9 [3.12e9, 9.53e9] | 66 [65, 67] | 1000 | 1000 | 43 [42, 44] | 243 [242, 243] | 811 [810, 811] |
| C5, longest, k = 8 | 256 | 1.00e6 | 1.21e3 [1.12e3, 1.37e3] | 1.00e6 [9.98e5, 1.00e6] | 9.95e8 [9.95e8, 9.95e8] | 53 [50, 55] | 1000 | 1000 | 42 [40, 43] | 243 [243, 244] | 804 [800, 811] |
| C5, longest, k = 16 | 448 | 3.16e5 | 3.93e2 [3.76e2, 4.03e2] | 3.18e5 [3.18e5, 3.19e5] | 3.16e8 [3.16e8, 3.16e8] | 41 [39, 42] | 868 [853, 893] | 1000 | 39 [38, 40] | 242 [242, 243] | 811 [810, 811] |
| C5, longest, k = 24 | 640 | 1.00e5 | 1.93e2 [1.52e2, 2.49e2] | 1.42e5 [1.08e5, 1.93e5] | 1.39e8 [1.05e8, 1.89e8] | 32 [30, 33] | 625 [621, 630] | 1000 | 32 [29, 35] | 243 [242, 243] | 817 [812, 819] |
| C5, samples, k = 4 | 160 | 4.64e6 [3.16e6, 1.00e7] | 4.91e3 [3.40e3, 1.02e4] | 4.53e6 [3.12e6, 9.51e6] | 4.52e9 [3.12e9, 9.51e9] | 63 [62, 65] | 1000 | 1000 | 43 [42, 43] | 244 [243, 244] | 811 [811, 812] |
| C5, samples, k = 8 | 256 | 1.00e6 | 1.16e3 [1.10e3, 1.21e3] | 9.98e5 [9.97e5, 1.00e6] | 9.96e8 [9.95e8, 9.99e8] | 53 [52, 54] | 1000 | 1000 | 42 [41, 42] | 243 [242, 243] | 808 [802, 811] |
| C5, samples, k = 16 | 448 | 3.16e5 | 3.74e2 [3.71e2, 3.78e2] | 3.17e5 [3.17e5, 3.17e5] | 3.16e8 [3.16e8, 3.16e8] | 41 [41, 42] | 854 [841, 869] | 1000 | 39 [38, 39] | 242 [241, 243] | 810 [810, 811] |
| C5, samples, k = 24 | 640 | 1.00e5 | 1.36e2 [1.30e2, 1.42e2] | 1.02e5 [1.01e5, 1.04e5] | 1.01e8 [1.00e8, 1.03e8] | 32 [32, 33] | 599 [580, 617] | 1000 | 32 [32, 33] | 240 [240, 241] | 812 [808, 818] |
| C6, ℓ = 50, longest, k = 4 | 191 | 1.00e6 | 1.20e3 [1.11e3, 1.37e3] | 9.96e5 [9.96e5, 9.97e5] | 9.95e8 [9.95e8, 9.95e8] | 51 [50, 52] | 1000 | 1000 | 41 | 242 | 808 [800, 813] |
| C6, ℓ = 50, longest, k = 8 | 287 | 4.64e5 [3.16e5, 1.00e6] | 5.17e2 [3.54e2, 1.07e3] | 4.64e5 [3.16e5, 9.95e5] | 4.63e8 [3.16e8, 9.95e8] | 43 [40, 50] | 881 [826, 1000] | 1000 | 39 [38, 41] | 241 [241, 242] | 815 [810, 824] |
| C6, ℓ = 50, longest, k = 16 | 479 | 1.00e5 | 1.32e2 [1.26e2, 1.39e2] | 1.01e5 [1.01e5, 1.03e5] | 1.00e8 [1.00e8, 1.00e8] | 32 [31, 32] | 585 [577, 601] | 1000 | 32 [31, 32] | 241 [239, 242] | 810 |
| C6, ℓ = 50, longest, k = 24 | 671 | 1.00e5 | 1.20e2 [1.19e2, 1.21e2] | 1.01e5 [1.01e5, 1.01e5] | 1.00e8 [9.99e7, 1.00e8] | 30 [28, 31] | 584 [576, 593] | 1000 | 30 [28, 31] | 238 [237, 239] | 810 [809, 810] |
| C6, ℓ = 50, samples, k = 4 | 191 | 4.64e5 [3.16e5, 1.00e6] | 6.32e2 [4.07e2, 1.13e3] | 5.32e5 [3.17e5, 9.96e5] | 5.31e8 [3.16e8, 9.95e8] | 44 [41, 52] | 912 [854, 1000] | 1000 | 39 [38, 42] | 242 [241, 242] | 810 [810, 811] |
| C6, ℓ = 50, samples, k = 8 | 287 | 3.16e5 | 3.55e2 [3.49e2, 3.63e2] | 3.16e5 [3.16e5, 3.16e5] | 3.16e8 [3.16e8, 3.16e8] | 41 [40, 42] | 863 [860, 864] | 1000 | 38 [37, 38] | 242 [241, 242] | 810 |
| C6, ℓ = 50, samples, k = 16 | 479 | 1.00e5 | 1.21e2 [1.20e2, 1.22e2] | 1.01e5 [1.00e5, 1.01e5] | 1.00e8 [1.00e8, 1.00e8] | 30 [29, 31] | 592 [569, 618] | 1000 | 30 [29, 31] | 238 [237, 240] | 816 [809, 822] |
| C6, ℓ = 50, samples, k = 24 | 671 | 6.81e4 [3.16e4, 1.00e5] | 1.29e2 [1.14e2, 1.63e2] | 1.05e5 [1.00e5, 1.17e5] | 1.04e8 [1.00e8, 1.13e8] | 28 [26, 31] | 564 [482, 618] | 1000 | 28 [26, 31] | 238 [235, 239] | 817 [809, 823] |
| C6, ℓ = 100, longest, k = 4 | 222 | 3.16e5 | 3.72e2 [3.63e2, 3.78e2] | 3.17e5 [3.17e5, 3.17e5] | 3.16e8 [3.16e8, 3.16e8] | 40 [40, 41] | 857 [839, 886] | 1000 | 38 [37, 38] | 241 [240, 242] | 810 |
| C6, ℓ = 100, longest, k = 8 | 318 | 2.15e5 [1.00e5, 3.16e5] | 3.90e2 [3.38e2, 5.13e2] | 3.46e5 [3.16e5, 4.14e5] | 3.45e8 [3.16e8, 4.11e8] | 40 [38, 41] | 800 [691, 862] | 1000 | 36 [35, 37] | 241 [240, 242] | 810 [810, 811] |
| C6, ℓ = 100, longest, k = 16 | 510 | 1.00e5 | 1.24e2 [1.17e2, 1.37e2] | 1.01e5 [1.00e5, 1.01e5] | 1.00e8 [1.00e8, 1.00e8] | 30 [28, 32] | 583 [559, 596] | 1000 | 30 [28, 32] | 240 [240, 241] | 812 [809, 818] |
| C6, ℓ = 100, longest, k = 24 | 702 | 6.81e4 [3.16e4, 1.00e5] | 9.36e1 [6.45e1, 1.13e2] | 7.82e4 [4.73e4, 1.01e5] | 7.69e7 [4.55e7, 9.99e7] | 26 [23, 28] | 528 [412, 598] | 1000 | 26 [23, 28] | 238 [237, 239] | 814 [809, 822] |
| C6, ℓ = 100, samples, k = 4 | 222 | 2.15e5 [1.00e5, 3.16e5] | 4.44e2 [3.32e2, 7.29e2] | 6.98e5 [3.16e5, 3.41e6] | 6.98e8 [3.16e8, 3.41e9] | 39 [38, 40] | 807 [744, 842] | 1000 | 37 [34, 38] | 240 [239, 241] | 811 [809, 813] |
| C6, ℓ = 100, samples, k = 8 | 318 | 1.47e5 [1.00e5, 3.16e5] | 3.51e2 [1.60e2, 8.15e2] | 3.58e5 [1.31e5, 1.11e6] | 3.58e8 [1.30e8, 1.11e9] | 34 [32, 40] | 698 [629, 850] | 1000 | 33 [30, 37] | 240 [240, 241] | 809 [808, 810] |
| C6, ℓ = 100, samples, k = 16 | 510 | 1.00e5 | 1.15e2 [1.15e2, 1.15e2] | 1.00e5 [1.00e5, 1.00e5] | 1.00e8 [9.99e7, 1.00e8] | 31 [31, 32] | 585 [575, 594] | 1000 | 31 [31, 32] | 239 [238, 239] | 812 [809, 817] |
| C6, ℓ = 100, samples, k = 24 | 702 | 3.16e4 | 7.73e1 [4.86e1, 1.07e2] | 6.71e4 [3.43e4, 1.27e5] | 6.65e7 [3.40e7, 1.26e8] | 24 [23, 26] | 414 [390, 448] | 1000 | 24 [23, 26] | 233 [231, 235] | 815 [805, 821] |
| C6, ℓ = 200, longest, k = 4 | 285 | 1.00e5 | 2.16e2 [1.25e2, 6.06e2] | 1.96e5 [1.00e5, 7.47e5] | 1.95e8 [1.00e8, 7.44e8] | 31 [30, 32] | 628 [589, 694] | 1000 | 30 [30, 31] | 239 [238, 240] | 814 [810, 823] |
| C6, ℓ = 200, longest, k = 8 | 381 | 6.81e4 [3.16e4, 1.00e5] | 1.12e2 [8.69e1, 1.40e2] | 9.12e4 [6.56e4, 1.15e5] | 9.06e7 [6.49e7, 1.15e8] | 27 [24, 29] | 530 [427, 607] | 1000 | 27 [24, 29] | 237 [234, 239] | 813 [807, 822] |
| C6, ℓ = 200, longest, k = 16 | 573 | 3.16e4 | 5.02e1 [4.47e1, 5.52e1] | 3.54e4 [3.19e4, 3.87e4] | 3.49e7 [3.17e7, 3.83e7] | 23 [20, 26] | 400 [394, 407] | 1000 | 23 [20, 26] | 234 [234, 235] | 809 [808, 809] |
| C6, ℓ = 200, longest, k = 24 | 765 | 3.16e4 | 4.32e1 [4.14e1, 4.52e1] | 3.21e4 [3.20e4, 3.22e4] | 3.16e7 [3.16e7, 3.16e7] | 24 [24, 25] | 385 [372, 399] | 1000 | 24 [24, 25] | 232 [230, 233] | 812 [807, 821] |
| C6, ℓ = 200, samples, k = 4 | 285 | 1.47e5 [1.00e5, 3.16e5] | 1.71e2 [1.19e2, 3.44e2] | 1.47e5 [1.00e5, 3.16e5] | 1.47e8 [1.00e8, 3.16e8] | 33 [29, 40] | 670 [582, 881] | 1000 | 32 [29, 38] | 240 [238, 242] | 814 [810, 822] |
| C6, ℓ = 200, samples, k = 8 | 381 | 3.16e4 | 1.80e2 [1.16e2, 2.55e2] | 1.78e5 [8.73e4, 3.33e5] | 1.77e8 [8.65e7, 3.32e8] | 24 [23, 26] | 445 [415, 492] | 1000 | 23 [22, 25] | 232 [231, 233] | 809 [805, 815] |
| C6, ℓ = 200, samples, k = 16 | 573 | 3.16e4 | 4.98e1 [4.08e1, 6.44e1] | 3.63e4 [3.18e4, 4.70e4] | 3.60e7 [3.16e7, 4.66e7] | 24 [23, 26] | 393 [388, 404] | 1000 | 24 [23, 26] | 232 [231, 233] | 811 [807, 819] |
| C6, ℓ = 200, samples, k = 24 | 765 | 3.16e4 | 3.96e1 [3.92e1, 4.00e1] | 3.17e4 [3.17e4, 3.18e4] | 3.16e7 [3.16e7, 3.16e7] | 24 [23, 24] | 399 [390, 407] | 1000 | 24 [23, 24] | 230 [229, 230] | 809 [806, 815] |
| C5, longest, k = 32 | 832 | 1.00e5 | 1.25e2 [1.22e2, 1.31e2] | 1.02e5 [1.01e5, 1.02e5] | 1.00e8 [1.00e8, 1.00e8] | 31 [29, 32] | 611 [606, 621] | 1000 | 31 [29, 32] | 240 [239, 242] | 810 [810, 811] |
| C5, longest, k = 64 | 1600 | 3.16e4 | 4.06e1 [4.01e1, 4.12e1] | 3.32e4 [3.31e4, 3.33e4] | 3.28e7 [3.28e7, 3.29e7] | 24 | 394 [391, 397] | 1000 | 24 | 232 [231, 234] | 813 [808, 821] |
| C5, longest, k = 128 | 3136 | 4.64e3 [3.16e3, 1.00e4] | 1.20e1 [1.12e1, 1.32e1] | 5.82e4 [1.06e4, 3.47e5] | 5.96e7 [1.05e7, 3.91e8] | 9 [8, 13] | 224 [203, 253] | 1000 | 9 [8, 13] | 205 [187, 228] | 817 [813, 822] |
| C5, samples, k = 32 | 832 | 1.00e5 | 1.22e2 [1.19e2, 1.26e2] | 1.02e5 [1.01e5, 1.03e5] | 1.00e8 [1.00e8, 1.00e8] | 31 [29, 32] | 593 [579, 619] | 1000 | 31 [29, 32] | 240 [239, 240] | 810 [799, 822] |
| C5, samples, k = 64 | 1600 | 3.16e4 | 4.03e1 [3.98e1, 4.10e1] | 3.33e4 [3.32e4, 3.35e4] | 3.30e7 [3.28e7, 3.32e7] | 24 | 386 [373, 397] | 1000 | 24 | 232 [231, 232] | 810 [807, 814] |
| C5, samples, k = 128 | 3136 | 4.64e3 [3.16e3, 1.00e4] | 1.09e1 [9.82e0, 1.31e1] | 9.81e3 [8.92e3, 1.06e4] | 9.37e6 [8.51e6, 1.05e7] | 9 [7, 13] | 195 [164, 252] | 1000 | 9 [7, 13] | 202 [194, 210] | 816 [813, 820] |
| C6, ℓ = 200, longest, k = 32 | 957 | 3.16e4 | 3.89e1 [3.79e1, 3.97e1] | 3.20e4 [3.20e4, 3.20e4] | 3.16e7 [3.16e7, 3.16e7] | 23 [23, 24] | 397 [388, 403] | 1000 | 23 [23, 24] | 231 | 814 [807, 820] |
| C6, ℓ = 200, longest, k = 64 | 1725 | 1.00e4 | 1.48e1 [1.46e1, 1.52e1] | 1.08e4 [1.07e4, 1.09e4] | 1.05e7 [1.04e7, 1.05e7] | 13 | 234 [234, 235] | 1000 | 13 | 203 [203, 204] | 811 [802, 816] |
| C6, ℓ = 200, longest, k = 128 | 3261 | 3.16e3 | 5.57e0 [5.55e0, 5.59e0] | 3.54e3 [3.51e3, 3.57e3] | 3.45e6 [3.40e6, 3.48e6] | 8 [7, 8] | 148 [147, 150] | 1000 | 8 [7, 8] | 148 [147, 150] | 803 [798, 808] |
| C6, ℓ = 200, samples, k = 32 | 957 | 3.16e4 | 3.78e1 [3.70e1, 3.89e1] | 3.18e4 [3.17e4, 3.19e4] | 3.16e7 [3.16e7, 3.16e7] | 24 [23, 24] | 397 [392, 400] | 1000 | 24 [23, 24] | 230 [229, 230] | 807 [806, 807] |
| C6, ℓ = 200, samples, k = 64 | 1725 | 1.00e4 | 1.41e1 [1.40e1, 1.43e1] | 1.06e4 [1.05e4, 1.08e4] | 1.05e7 [1.04e7, 1.07e7] | 13 | 238 [237, 239] | 1000 | 13 | 203 | 809 [800, 814] |
| C6, ℓ = 200, samples, k = 128 | 3261 | 3.16e3 | 5.38e0 [5.38e0, 5.39e0] | 3.49e3 [3.46e3, 3.51e3] | 3.43e6 [3.43e6, 3.44e6] | 8 [7, 8] | 164 [160, 167] | 1000 | 8 [7, 8] | 164 [160, 167] | 802 [801, 804] |
| C5, longest, k = 8, best case | 24 | 1.00e5 | 1.23e2 | 1.15e5 | 1.15e8 | 32 | 607 | 1000 | 32 | 237 | 799 |
| C5, longest, k = 16, best case | 48 | 3.16e4 | 4.18e1 | 3.68e4 | 3.68e7 | 19 | 410 | 1000 | 19 | 229 | 805 |
| C5, longest, k = 24, best case | 72 | 1.00e4 | 2.15e1 | 1.58e4 | 1.58e7 | 12 | 259 | 1000 | 12 | 211 | 810 |
| C5, longest, k = 32, best case | 96 | 1.00e4 | 1.46e1 | 1.11e4 | 1.11e7 | 11 | 229 | 1000 | 11 | 210 | 810 |
| C5, longest, k = 48, best case | 144 | 3.16e3 | 7.96e0 | 4.60e3 | 4.60e6 | 7 | 153 | 1000 | 7 | 220 | 792 |
| C5, longest, k = 64, best case | 192 | 1.00e3 | 6.14e0 | 4.13e3 | 4.12e6 | 6 | 105 | 1000 | 6 | 95 | 797 |
| C5, longest, k = 96, best case | 288 | 1.00e3 | 3.24e0 | 1.24e3 | 1.24e6 | 4 | 83 | 1000 | 4 | 80 | 794 |
| C5, longest, k = 128, best case | 384 | 3.16e2 | 2.39e0 | 6.69e2 | 6.60e5 | 3 | 54 | 953 | 3 | 55 | 956 |
| C5, samples, k = 8, best case | 24 | 3.16e4 | 4.61e2 | 1.07e6 | 1.07e9 | 26 | 513 | 1000 | 24 | 232 | 804 |
| C5, samples, k = 16, best case | 48 | 3.16e4 | 3.85e1 | 3.51e4 | 3.51e7 | 22 | 396 | 1000 | 22 | 232 | 806 |
| C5, samples, k = 24, best case | 72 | 1.00e4 | 1.85e1 | 1.33e4 | 1.33e7 | 12 | 251 | 1000 | 12 | 210 | 808 |
| C5, samples, k = 32, best case | 96 | 3.16e3 | 1.80e1 | 1.81e4 | 1.81e7 | 9 | 194 | 1000 | 9 | 237 | 800 |
| C5, samples, k = 48, best case | 144 | 3.16e3 | 7.51e0 | 4.30e3 | 4.30e6 | 7 | 154 | 1000 | 7 | 200 | 803 |
| C5, samples, k = 64, best case | 192 | 1.00e3 | 6.70e0 | 9.40e3 | 9.50e6 | 6 | 117 | 1000 | 6 | 97 | 797 |
| C5, samples, k = 96, best case | 288 | 1.00e3 | 3.50e0 | 1.31e3 | 1.31e6 | 5 | 81 | 1000 | 5 | 82 | 797 |
| C5, samples, k = 128, best case | 384 | 3.16e2 | 2.55e0 | 7.64e2 | 7.65e5 | 4 | 54 | 973 | 4 | 52 | 1000 |
| C6, ℓ = 50, longest, k = 8, best case | 55 | 1.00e4 | 2.28e1 | 1.62e4 | 1.62e7 | 12 | 270 | 1000 | 12 | 212 | 808 |
| C6, ℓ = 50, longest, k = 16, best case | 79 | 1.00e4 | 1.47e1 | 1.14e4 | 1.14e7 | 10 | 233 | 1000 | 10 | 211 | 809 |
| C6, ℓ = 50, longest, k = 24, best case | 103 | 3.16e3 | 1.25e1 | 7.55e3 | 7.54e6 | 8 | 177 | 1000 | 8 | 177 | 804 |
| C6, ℓ = 50, longest, k = 32, best case | 127 | 3.16e3 | 7.79e0 | 4.34e3 | 4.34e6 | 7 | 167 | 1000 | 7 | 210 | 786 |
| C6, ℓ = 50, longest, k = 48, best case | 175 | 1.00e3 | 5.65e0 | 2.92e3 | 2.89e6 | 6 | 102 | 1000 | 6 | 95 | 796 |
| C6, ℓ = 50, longest, k = 64, best case | 223 | 1.00e3 | 3.92e0 | 1.47e3 | 1.46e6 | 5 | 91 | 1000 | 5 | 87 | 794 |
| C6, ℓ = 50, longest, k = 96, best case | 319 | 3.16e2 | 2.80e0 | 1.30e3 | 1.29e6 | 4 | 65 | 1000 | 4 | 58 | 968 |
| C6, ℓ = 50, longest, k = 128, best case | 415 | 3.16e2 | 2.14e0 | 5.14e2 | 5.06e5 | 3 | 49 | 889 | 3 | 49 | 961 |
| C6, ℓ = 50, samples, k = 8, best case | 55 | 1.00e4 | 1.85e1 | 1.43e4 | 1.43e7 | 12 | 254 | 1000 | 12 | 209 | 808 |
| C6, ℓ = 50, samples, k = 16, best case | 79 | 3.16e3 | 1.62e1 | 1.49e4 | 1.49e7 | 9 | 192 | 1000 | 9 | 166 | 793 |
| C6, ℓ = 50, samples, k = 24, best case | 103 | 3.16e3 | 8.97e0 | 5.08e3 | 5.08e6 | 7 | 166 | 1000 | 7 | 167 | 805 |
| C6, ℓ = 50, samples, k = 32, best case | 127 | 3.16e3 | 7.17e0 | 4.26e3 | 4.26e6 | 7 | 150 | 1000 | 7 | 162 | 803 |
| C6, ℓ = 50, samples, k = 48, best case | 175 | 1.00e3 | 5.63e0 | 2.90e3 | 2.90e6 | 6 | 106 | 1000 | 6 | 99 | 796 |
| C6, ℓ = 50, samples, k = 64, best case | 223 | 1.00e3 | 4.02e0 | 1.57e3 | 1.57e6 | 5 | 88 | 1000 | 5 | 88 | 798 |
| C6, ℓ = 50, samples, k = 96, best case | 319 | 3.16e2 | 2.83e0 | 1.07e3 | 1.07e6 | 4 | 62 | 1000 | 4 | 57 | 966 |
| C6, ℓ = 50, samples, k = 128, best case | 415 | 3.16e2 | 2.15e0 | 4.87e2 | 4.86e5 | 3 | 47 | 870 | 3 | 47 | 978 |
| C6, ℓ = 100, longest, k = 8, best case | 86 | 1.00e4 | 1.65e1 | 1.23e4 | 1.23e7 | 10 | 234 | 1000 | 10 | 210 | 797 |
| C6, ℓ = 100, longest, k = 16, best case | 110 | 3.16e3 | 1.15e1 | 7.24e3 | 7.24e6 | 8 | 177 | 1000 | 8 | 169 | 793 |
| C6, ℓ = 100, longest, k = 24, best case | 134 | 3.16e3 | 7.87e0 | 4.44e3 | 4.44e6 | 7 | 163 | 1000 | 7 | 174 | 792 |
| C6, ℓ = 100, longest, k = 32, best case | 158 | 1.00e3 | 7.24e0 | 1.07e4 | 1.06e7 | 6 | 120 | 1000 | 6 | 102 | 802 |
| C6, ℓ = 100, longest, k = 48, best case | 206 | 1.00e3 | 4.40e0 | 1.71e3 | 1.70e6 | 5 | 90 | 1000 | 5 | 87 | 793 |
| C6, ℓ = 100, longest, k = 64, best case | 254 | 1.00e3 | 3.44e0 | 1.31e3 | 1.30e6 | 4 | 83 | 1000 | 4 | 84 | 793 |
| C6, ℓ = 100, longest, k = 96, best case | 350 | 3.16e2 | 2.48e0 | 7.58e2 | 7.45e5 | 3 | 53 | 988 | 3 | 52 | 978 |
| C6, ℓ = 100, longest, k = 128, best case | 446 | 3.16e2 | 1.99e0 | 4.40e2 | 4.35e5 | 3 | 48 | 863 | 3 | 48 | 967 |
| C6, ℓ = 100, samples, k = 8, best case | 86 | 3.16e3 | 1.38e1 | 9.94e3 | 9.95e6 | 9 | 196 | 1000 | 9 | 174 | 792 |
| C6, ℓ = 100, samples, k = 16, best case | 110 | 3.16e3 | 8.49e0 | 5.11e3 | 5.11e6 | 7 | 171 | 1000 | 7 | 168 | 796 |
| C6, ℓ = 100, samples, k = 24, best case | 134 | 1.00e3 | 9.14e0 | 8.55e3 | 8.61e6 | 7 | 134 | 1000 | 7 | 109 | 794 |
| C6, ℓ = 100, samples, k = 32, best case | 158 | 1.00e3 | 5.91e0 | 2.85e3 | 2.85e6 | 6 | 110 | 1000 | 6 | 101 | 797 |
| C6, ℓ = 100, samples, k = 48, best case | 206 | 1.00e3 | 4.18e0 | 1.66e3 | 1.66e6 | 5 | 93 | 1000 | 5 | 91 | 796 |
| C6, ℓ = 100, samples, k = 64, best case | 254 | 1.00e3 | 3.38e0 | 1.31e3 | 1.31e6 | 5 | 85 | 1000 | 5 | 86 | 796 |
| C6, ℓ = 100, samples, k = 96, best case | 350 | 3.16e2 | 2.46e0 | 6.57e2 | 6.56e5 | 4 | 53 | 973 | 4 | 51 | 1000 |
| C6, ℓ = 100, samples, k = 128, best case | 446 | 3.16e2 | 1.98e0 | 4.26e2 | 4.25e5 | 3 | 46 | 883 | 3 | 46 | 939 |
| C6, ℓ = 200, longest, k = 8, best case | 149 | 3.16e3 | 9.01e0 | 5.02e3 | 5.02e6 | 7 | 168 | 1000 | 7 | 169 | 793 |
| C6, ℓ = 200, longest, k = 16, best case | 173 | 1.00e3 | 7.20e0 | 5.58e3 | 5.53e6 | 6 | 122 | 1000 | 6 | 104 | 799 |
| C6, ℓ = 200, longest, k = 24, best case | 197 | 1.00e3 | 4.96e0 | 2.09e3 | 2.08e6 | 5 | 97 | 1000 | 5 | 93 | 797 |
| C6, ℓ = 200, longest, k = 32, best case | 221 | 1.00e3 | 4.24e0 | 1.66e3 | 1.66e6 | 5 | 94 | 1000 | 5 | 91 | 795 |
| C6, ℓ = 200, longest, k = 48, best case | 269 | 3.16e2 | 3.32e0 | 5.49e3 | 5.64e6 | 4 | 79 | 1000 | 4 | 66 | 994 |
| C6, ℓ = 200, longest, k = 64, best case | 317 | 3.16e2 | 2.74e0 | 9.49e2 | 9.30e5 | 4 | 58 | 1000 | 4 | 55 | 993 |
| C6, ℓ = 200, longest, k = 96, best case | 413 | 3.16e2 | 2.07e0 | 4.82e2 | 4.75e5 | 3 | 47 | 855 | 3 | 47 | 1000 |
| C6, ℓ = 200, longest, k = 128, best case | 509 | 3.16e2 | 1.76e0 | 3.74e2 | 3.69e5 | 3 | 45 | 824 | 3 | 45 | 927 |
| C6, ℓ = 200, samples, k = 8, best case | 149 | 1.00e3 | 8.27e0 | 5.85e4 | 6.30e7 | 7 | 143 | 1000 | 7 | 109 | 790 |
| C6, ℓ = 200, samples, k = 16, best case | 173 | 1.00e3 | 5.67e0 | 2.83e3 | 2.83e6 | 6 | 111 | 1000 | 6 | 101 | 802 |
| C6, ℓ = 200, samples, k = 24, best case | 197 | 1.00e3 | 4.51e0 | 1.82e3 | 1.82e6 | 5 | 98 | 1000 | 5 | 96 | 792 |
| C6, ℓ = 200, samples, k = 32, best case | 221 | 1.00e3 | 3.86e0 | 1.56e3 | 1.56e6 | 5 | 93 | 1000 | 5 | 90 | 790 |
| C6, ℓ = 200, samples, k = 48, best case | 269 | 3.16e2 | 3.20e0 | 1.58e3 | 1.59e6 | 4 | 69 | 1000 | 4 | 65 | 968 |
| C6, ℓ = 200, samples, k = 64, best case | 317 | 3.16e2 | 2.63e0 | 7.07e2 | 7.07e5 | 4 | 56 | 1000 | 4 | 55 | 993 |
| C6, ℓ = 200, samples, k = 96, best case | 413 | 3.16e2 | 2.04e0 | 4.42e2 | 4.41e5 | 3 | 48 | 857 | 3 | 48 | 982 |
| C6, ℓ = 200, samples, k = 128, best case | 509 | 1.00e2 | 1.74e0 | 4.07e2 | 4.13e5 | 3 | 37 | 636 | 3 | 36 | 509 |
