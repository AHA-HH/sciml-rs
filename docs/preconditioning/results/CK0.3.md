# CK0.3 The NTK study: results

2026-12-15, `ntk_study` (`examples/predict/ntk_study/`) on an Apple M2 Pro (16 GB, macOS
26.6.2), Burn 0.23.0-pre.2 on Flex for the gradients, LAPACK (Accelerate) in f64 for the
rest, release build. Plan and definitions: `docs/preconditioning/tasks/CK0.3.md`. Proposal:
`docs/design/ntk-preconditioning.md` (draft 0.2), §1.1, §5, §10.

## Verdicts

| Question | Answer |
| --- | --- |
| HC1, first half: HODLR-compressible to 1e-1 – 1e-2 at ranks k ≤ 32 | **holds**, by a wide margin: ranks ≤ 2 at 1e-1 and ≤ 5 at 1e-2 |
| HC1, second half: the samples' kernels differ little, so one mean kernel can serve the batch | **fails**: they differ by 0.4 to 4.6 times their own size, and on average a mean kernel is a worse preconditioner than C1 at λ ≤ 1e-5, with either shift rule measured |
| The gate's κ bar: C2 lowers κ at least 10× below C1 within 500 products | **not met**: κ(C1)/κ(C2) is at most 1.45 in any single case, and on average 0.66–0.73, 0.020–0.18 and 1e-5 – 9e-4 at λ = 1e-2, 1e-5 and 1e-8 with P's shift Bλ, 0.62–0.89 at every λ with δ |

**K0's gate, as written, is not met.** The cause is the spread between samples, not the
compression: the mean of other samples' kernels, *uncompressed*, also misses the bar (best
single case 1.5×; 6.8× if rescaled to the sample's own norm, which would have to be known).

## What was measured

Kᵢ = JᵢJᵢᵀ of the first 4 samples of Phase 7's subset 0, at s = 32 and 64, from three trained
FNOs: an Adam run (`…_1794397601`), GN200-D (`…_gn_1794402852`), and T4's GN-D on N = 100
(`…_N100_sub0_gn_1794396230`). In a batch of B the block is Kᵢ/B, so λ acts on Kᵢ as the
shift Bλ; B = 100, λ ∈ {1e-2, 1e-5, 1e-8}. The preconditioner for sample i never uses sample
i, except under C3 and "of Kᵢ". A cell is the geometric mean over the 4 samples, then the range.

Each arm is measured with P's shift Bλ, as proposal §5.2 applies it, and with max(Bλ, δ), δ =
‖Kᵢ − K̂‖₂ the approximation's error. "C2's limit" is C2 without compression; a
compressed kernel can do slightly better by chance. CG counts the iterations to a relative
residual of 1e-2 on a right-hand side with equal parts in every eigenvector, capped at 5000; the
gate is judged on κ.

**Check against Phase 10 T6**, a different code path (Jᵢᵀφ_kl, one VJP per sine mode): the
diagonal of K₀ in the sine basis at s = 64, relative to its (1, 1) entry, gives T6's printed
value to all four digits on all three runs, at the six modes it lists from (1, 2) to (16, 16).
The top eigenvalue of the 4-sample matrix over 4 is 36.7, 3.73e3 and 1.99e3 at s = 32; T6's
θ_max on all 100 samples is 34.2, 4.10e3 and 2.09e3.

## Findings

"On average" is the geometric mean over a run's 4 samples; ranges are over the 6 (run, s) pairs.

1. **The kernel compresses very well, but not to the accuracy that matters.** Ranks grow by at
   most 1 from s = 32 to 64. But λ₁ is 20 to 1e4 and the shift Bλ is 1e-3 at λ = 1e-5, so an
   approximation good to 1e-2 is in error by 1e2 to 1e5 shifts. HC1's "a preconditioner's
   accuracy (1e-1 to 1e-2)" is enough only at large damping.
2. **The samples' kernels agree in their leading direction and differ everywhere else.** On the
   GN runs the cosine is 0.995–0.9996, yet λ₁ varies more than 20-fold between samples.
   Rescaling the mean kernel to the sample's norm hardly helps at λ ≤ 1e-5, so the difference is
   not only a scale. Flooring P's shift at δ does not rescue C2: κ is then only 1.6 to 2.7
   times below that of no preconditioner on average (4 to 45 for the rescaled mean).
3. **A kernel per sample (C3) does beat C1 on its own block at λ ≥ 1e-5**, with the floored
   shift: κ(C1)/κ(C3 by `peel`) is on average 8–24 and 7–29 at λ = 1e-2 and 1e-5 (single samples
   4.7–33 and 2.2–67). At 1e-8 it is 0.8–2.5, no clear gain. C3 costs B times C2.
4. **The cross-sample blocks are as large as the diagonal ones** (0.67–0.99 of their size), so
   a block-diagonal preconditioner of any quality is limited (risk 4 of the proposal's §8). On
   the 4-sample matrix at s = 32, even the exact Kᵢ in every block needs 157–209 iterations at
   λ = 1e-5 on the GN runs. With shift Bλ, every block-diagonal arm takes more iterations than
   no preconditioner at λ = 1e-2, and **C1 does so at λ = 1e-5 too, on all three runs**; it saves
   iterations only at 1e-8. (With shift δ they all stay within 10 % of no preconditioner,
   since δ is then close to λ₁.)

   | CG iterations, 4-sample matrix, shift Bλ | Adam | GN200-D | GN-D |
   | --- | --- | --- | --- |
   | none | 6 / 107 / 3469 | 18 / 474 / 5000 | 17 / 418 / 5000 |
   | C1 | 12 / 135 / 510 | 94 / 1050 / 2659 | 76 / 986 / 2709 |
   | C2, `peel` of K₀ | 15 / 219 / 5000 | 111 / 5000 / 5000 | 89 / 3335 / 5000 |
   | C2's limit, the mean of all 4 | 13 / 101 / 448 | 85 / 584 / 1915 | 65 / 415 / 1382 |
   | C3's limit, each Kᵢ | 9 / 46 / 97 | 52 / 209 / 406 | 39 / 157 / 309 |
   | Nyström of the whole matrix, 200 columns (500 products) | 1 / 12 / 356 | 2 / 42 / 1309 | 3 / 48 / 1598 |
   | Nyström of the whole matrix, 500 columns (1,250 products) | 1 / 6 / 147 | 2 / 18 / 585 | 2 / 23 / 757 |

   (λ = 1e-2 / 1e-5 / 1e-8; 5000 is the cap.) Here the mean kernel does beat C1 on κ, by up
   to about 23×, but it is uncompressed and contains the samples it preconditions.
5. **A Nyström preconditioner of the whole matrix is the only arm that saves iterations at
   every λ in this table**, because it sees the cross-sample blocks. (The exact Kᵢ in every
   block is better at λ = 1e-8.) A Nyström approximation of *another sample's* kernel fails as C2
   does: what matters is which matrix is approximated, not the format.

### How far the two rules carry

Two checks outside `ntk_study`, at s = 32, test choices the tables depend on.

- **P's shift.** Neither Bλ nor δ is the best shift. With the best of a half-decade scan up to
  1e4, chosen in hindsight per sample, C2's limit at b = 3 improves by up to 22× on average at
  λ = 1e-5, to κ(C1)/κ(C2) = 1.0–1.8 on average over λ = 1e-2 and 1e-5. The best single case is
  7.4, still below 10; with C1's shift tuned too it is 1.4, and C1 leads on average.
  The verdict therefore does not depend on the rule, but "C2 is worse than C1" does.
- **CG's right-hand side.** The counts above are for one with equal parts in every eigenvector
  of each preconditioned matrix. With one white right-hand side shared by the arms, C1 at λ =
  1e-5 is a draw on the Adam run (99 iterations against 110) and still costs more on the GN
  runs (1251 against 477, 847 against 450). With a smooth one (K times white noise), **no
  preconditioner is needed**: plain CG takes 2–6 iterations at every λ, C1 5–24, and the
  200-column Nyström 5–10 at λ = 1e-5 and 64–140 at 1e-8. Training's residual is probably not
  that smooth: over the last ten steps CG always ended at its cap of 50, with a relative
  residual of 0.02–0.36 (GN200-D) and 0.009–0.11 (GN-D), though on the primal system with the
  Hutchinson diagonal. Where it lies between the two was not measured.

## The two limits CK0.2 found

1. **The budget of 500 single-sample products.** A probe with the mean of b samples costs b
   of them. At b = 1 the budget gives k = 27 at s = 32 and k = 18 at s = 64, which is ample for
   HC1's tolerances: k = p = 8 (192 products at s = 32, 256 at s = 64) already reaches
   4e-3 – 2e-2. At b = 3 it leaves k = 6 and 4, and C2 by `peel` at λ = 1e-5 becomes 6 to
   140 times worse than at b = 1, although its limit is better. So a mean of 3 samples does not
   fit; b = 2 (k = 11 and 7) was not measured.
   (k = p = 32, HC1's bound, takes 576 and 832 products.)
2. **`peel` against `from_dense`.** At p = k and k ≥ 8, `peel`'s error is 5–9 times that of
   `from_dense` at the same rank. At the usual p = 8 it hardly improves beyond k = 8 and is
   30–100 times worse at k = 32. So from k = 16 on p = k is worth its products; at k = 4, p = 8 is
   the more accurate, and p > k was not tried. At λ = 1e-5 it costs C3 a factor of 3–6 in κ with
   the floored shift and 5–62 with Bλ. It costs C2 at most 3.1 at b = 1, where the sample spread
   dominates, but 14–270 at b = 3, where k is so small that `peel`'s own error does.

## Proposals for the author

**D3, the arms.** (Signed off 2026-12-16, the author: as recommended here; CK0.4 is in the
roadmap.) The proposal's rule is "C3 only if K0 finds the samples' kernels differ".
They do, so K0 asks for C3 by the letter; I recommend against it, because of finding 4 and its
cost. In batch products (B single-sample ones) at B = 100, against 50–150 CG iterations per step:

| Arm | One construction | Recommendation |
| --- | --- | --- |
| C0p, C0d | none | keep: the baselines |
| C1 | 10–30 | keep, as the reference HC2 names; on the batch it saved iterations at λ = 1e-8 only |
| C2 | 5 | drop: fails the gate |
| C3 | 496 | drop: limited by the cross-sample blocks |
| new, **C4**: Nyström of the whole batch matrix, ℓ columns | (1 + 1/B)ℓ/2: 101 at ℓ = 200, 252 at ℓ = 500 | add, if the check below passes |

C4 is D-NGD's preconditioner (arXiv:2505.21404), so it would not be a new method; the
hierarchical format would have no role left in K1 and K2. It also breaks HC2's budget: 500
single-sample products buy 9 columns at B = 100. **Not shown here:** how ℓ must grow with B, which 4
samples cannot tell, and whether C4 helps on a training residual (above). I therefore propose
a short Mac task before K1, CK0.4: at s = 32, the κ and CG counts of C4 against ℓ at B = 4, 8
and, if memory allows, 16, with the runs' own residuals as right-hand sides; and K1 only if
ℓ ≤ 200 still serves.

The alternatives: (b) the arms as planned, C2 included, accepting the failed gate; (c) stop at
K0 and record the negative result.

**D4, the refresh.** (Signed off 2026-12-16, the author: as recommended here.) Keep **T ∈ {10, 50}**, with T = 10 the default. K0 cannot measure
staleness: the runs keep only their final weights. Two indirect facts favour the short
interval. Cost: at T = 10, ℓ = 200 adds 10 batch products per step and ℓ = 500 adds 25, at
T = 50, 2 and 5. Sensitivity: an error of δ/λ₁ = 1e-4 to 4e-4 (C3 by `peel`) already
raises κ from 1 to 2e2–2e4 at λ = 1e-5 on the GN runs, so a kernel a few steps old may be useless
there. CK1.2 should log CG iterations against the preconditioner's age, and D4 be revisited then.

## Limitations

- Four samples, three runs, one seed each: a feasibility study. The ratios that decide the
  gate miss it by a factor of about 7 in the best single case, and by 1.35
  there with C2's shift tuned in hindsight.
- All three runs trained with weight decay μ = 1e-4, and the GN ones with a CG cap of 50
  (the proposal's §3 describes the later μ = 0, cap-150 setting). Training therefore
  solved with the shift λ + μ ≥ 1e-4. The table's λ = 1e-8 is the case of D5's μ = 0, on
  weights not trained that way; μ = 1e-4 lies between its first two columns.
- Only final weights: the early steps, where HC3's slow start is, were not seen.
- C1 uses the exact mean diagonal, the limit of its Hutchinson probes, which favours C1. Real
  probes would raise its κ by an amount not measured here; on average C2 misses the bar by a
  factor of 5 or more even with its own shift tuned in hindsight.
- The cross-sample matrix is measured at s = 32 only, with 4 of a batch's 100 samples.
- The 124 boundary points at s = 32 (252 at s = 64) carry a kernel whose diagonal is at most
  1.4e-7: where u = 0 the target normaliser's deviation is its ε alone. They add eigenvalues
  close to the shift.

## Reproduce

Stage 3 in `datasets/poisson/` and the three runs are needed. Both commands resume where
they stopped. Here the kernels took about 4 minutes per sample at s = 64 and the tables 5.5 h.

```sh
R="cargo run --release --features datagen --example ntk_study --"
$R kernels <out_dir> 32 <run_dir> ...     # then s = 64
$R tables <tables.md> <out_dir>/<run>_s32 ... <out_dir>/<run>_s64 ...
```

The tables below are that output, unedited but for blank lines. The scans of "How far the two rules
carry" were one-off scripts and are not kept; CK0.4 should produce them in code.

## Tables

### Spectra of Kᵢ

| run | s | λ₁ | λ₁₀/λ₁ | λ₁₀₀/λ₁ | λ₁₀₀₀/λ₁ | λ_n/λ₁ | eigenvalues above Bλ, λ = 1e-2 | eigenvalues above Bλ, λ = 1e-5 | eigenvalues above Bλ, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | 3.53e1 [2.00e1, 8.26e1] | 3.92e-3 [2.34e-3, 6.67e-3] | 3.36e-5 [1.69e-5, 5.58e-5] | 5.56e-14 [1.69e-14, 1.28e-13] | 4.84e-15 [1.18e-15, 1.49e-14] | 3 [1, 7] | 111 [65, 206] | 860 [783, 900] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | 2.03e3 [4.39e2, 1.01e4] | 9.71e-4 [7.87e-4, 1.10e-3] | 1.17e-5 [1.05e-5, 1.28e-5] | 1.43e-15 [1.31e-15, 1.60e-15] | 3.62e-17 [1.35e-17, 9.39e-17] | 13 [6, 32] | 356 [216, 569] | 892 [879, 900] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | 1.13e3 [2.47e2, 5.33e3] | 1.33e-3 [1.14e-3, 1.58e-3] | 2.32e-5 [2.03e-5, 2.65e-5] | 1.00e-15 [8.41e-16, 1.21e-15] | 2.05e-17 [1.58e-18, 6.19e-17] | 12 [5, 31] | 373 [227, 584] | 881 [855, 899] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | 3.57e1 [2.05e1, 8.35e1] | 4.18e-3 [2.45e-3, 7.28e-3] | 3.74e-5 [1.91e-5, 5.91e-5] | 1.47e-7 [4.85e-8, 3.51e-7] | 3.95e-17 [6.98e-18, 2.42e-16] | 3 [1, 7] | 118 [67, 221] | 1617 [999, 2588] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | 2.05e3 [4.44e2, 1.01e4] | 9.92e-4 [8.02e-4, 1.14e-3] | 1.21e-5 [1.06e-5, 1.40e-5] | 1.01e-8 [8.19e-9, 1.23e-8] | 0.00e0 | 13 [6, 32] | 374 [219, 623] | 1712 [1363, 2239] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | 1.14e3 [2.49e2, 5.36e3] | 1.36e-3 [1.18e-3, 1.61e-3] | 2.31e-5 [1.94e-5, 2.78e-5] | 1.72e-8 [1.22e-8, 2.54e-8] | 0.00e0 | 12 [5, 31] | 394 [228, 652] | 1621 [1248, 2174] |

### HODLR ranks

Kᵢ on a cluster tree with leaves of 64 points: the largest rank over blocks and samples, each block's singular values cut at tol times its own largest, or at tol · ‖K‖₂. The error is the first cut's, relative, in the Frobenius norm.

| run | s | tol | max rank | by level, coarsest first | max rank at tol · ‖K‖₂ | error |
| --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | 1e-1 | 2 | 2, 1, 2, 1 | 2 | 4.01e-2 [2.33e-2, 5.39e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | 1e-1 | 1 | 1, 1, 1, 1 | 1 | 1.37e-2 [1.12e-2, 1.98e-2] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | 1e-1 | 1 | 1, 1, 1, 1 | 1 | 1.70e-2 [1.18e-2, 3.06e-2] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | 1e-1 | 2 | 2, 1, 2, 1, 2, 1 | 2 | 4.30e-2 [2.54e-2, 5.83e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | 1e-1 | 1 | 1, 1, 1, 1, 1, 1 | 1 | 1.43e-2 [1.18e-2, 2.04e-2] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | 1e-1 | 1 | 1, 1, 1, 1, 1, 1 | 1 | 1.75e-2 [1.23e-2, 3.12e-2] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | 1e-2 | 4 | 4, 3, 3, 3 | 4 | 9.60e-3 [9.28e-3, 1.04e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | 1e-2 | 3 | 3, 2, 2, 2 | 2 | 6.27e-3 [3.98e-3, 8.85e-3] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | 1e-2 | 3 | 3, 2, 2, 2 | 2 | 7.90e-3 [6.80e-3, 1.03e-2] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | 1e-2 | 5 | 5, 3, 3, 3, 4, 3 | 4 | 1.00e-2 [9.56e-3, 1.04e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | 1e-2 | 3 | 3, 2, 2, 2, 2, 2 | 2 | 6.07e-3 [4.52e-3, 7.77e-3] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | 1e-2 | 3 | 3, 2, 2, 2, 2, 2 | 2 | 8.32e-3 [7.20e-3, 1.08e-2] |

### `peel` against `from_dense`

Relative Frobenius errors of Kᵢ at rank k in every block: `peel` with p = 8 / `peel` with p = k / `from_dense`; geometric means over the samples.

| run | s | k = 4 | k = 8 | k = 16 | k = 32 |
| --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | 1.93e-2 / 4.51e-2 / 6.77e-3 | 1.13e-2 / 1.13e-2 / 2.15e-3 | 7.59e-3 / 3.90e-3 / 7.13e-4 | 7.04e-3 / 1.14e-3 / 2.26e-4 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | 5.81e-3 / 1.38e-2 / 2.10e-3 | 4.61e-3 / 4.61e-3 / 7.28e-4 | 2.68e-3 / 1.17e-3 / 2.28e-4 | 2.63e-3 / 3.91e-4 / 8.26e-5 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | 7.12e-3 / 1.69e-2 / 2.46e-3 | 4.20e-3 / 4.20e-3 / 8.28e-4 | 4.06e-3 / 1.55e-3 / 3.05e-4 | 3.25e-3 / 5.42e-4 / 1.12e-4 |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | 3.24e-2 / 1.07e-1 / 7.44e-3 | 1.99e-2 / 1.99e-2 / 2.39e-3 | 2.18e-2 / 6.14e-3 / 8.13e-4 | 2.37e-2 / 2.03e-3 / 2.77e-4 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | 1.07e-2 / 2.71e-2 / 2.20e-3 | 6.26e-3 / 6.26e-3 / 7.66e-4 | 5.96e-3 / 2.01e-3 / 2.36e-4 | 8.68e-3 / 6.40e-4 / 8.53e-5 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | 1.15e-2 / 3.42e-2 / 2.57e-3 | 7.55e-3 / 7.55e-3 / 8.81e-4 | 8.05e-3 / 2.68e-3 / 3.27e-4 | 8.77e-3 / 8.79e-4 / 1.20e-4 |

### What the budget buys

2(k + p)·levels + 64 products with a mean of b samples cost b times as many single-sample products; the largest k + p within 500 of those, halved.

| s | samples per probe b | products with the mean | k | p | single-sample products |
| --- | --- | --- | --- | --- | --- |
| 32 | 1 | 500 | 27 | 27 | 496 |
| 32 | 2 | 250 | 11 | 12 | 496 |
| 32 | 3 | 166 | 6 | 6 | 480 |
| 64 | 1 | 500 | 18 | 18 | 496 |
| 64 | 2 | 250 | 7 | 8 | 488 |
| 64 | 3 | 166 | 4 | 4 | 480 |

### Between samples

i ≠ j, Frobenius norms; the cosine is ⟨Kᵢ, Kⱼ⟩ / (‖Kᵢ‖‖Kⱼ‖), 1 for kernels equal up to scale; the last column is the size of the cross-sample block Kᵢⱼ.

| run | s | ‖Kᵢ − Kⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖) | cosine | ‖Kᵢⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖) |
| --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | 8.22e-1 [4.07e-1, 1.58e0] | 0.9429 [0.9001, 0.9683] | 8.30e-1 [6.70e-1, 9.57e-1] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | 1.83e0 [1.01e0, 4.58e0] | 0.9993 [0.9989, 0.9996] | 9.81e-1 [9.62e-1, 9.90e-1] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | 1.78e0 [1.05e0, 4.43e0] | 0.9971 [0.9956, 0.9983] | 9.58e-1 [9.17e-1, 9.76e-1] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | 8.15e-1 [3.96e-1, 1.56e0] | 0.9422 [0.8995, 0.9671] | 7.93e-1 [6.71e-1, 9.27e-1] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | 1.83e0 [1.00e0, 4.57e0] | 0.9993 [0.9989, 0.9996] | 9.81e-1 [9.66e-1, 9.90e-1] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | 1.78e0 [1.05e0, 4.42e0] | 0.9970 [0.9955, 0.9982] | 9.61e-1 [9.40e-1, 9.73e-1] |

### κ of Kᵢ + BλI: `poisson_fno_n129_s64_p0_1794397601`, s = 32

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0d, none | | 3.64e1 [2.10e1, 8.36e1] | 3.53e4 [2.00e4, 8.26e4] | 3.53e7 [2.00e7, 8.26e7] | 4 [3, 6] | 43 [27, 75] | 891 [639, 1243] |
| C1, sine diagonal | Bλ | 8.10e0 [4.75e0, 1.28e1] | 2.09e2 [1.14e2, 4.40e2] | 8.16e3 [5.57e3, 1.23e4] | 4 | 19 [17, 25] | 99 [93, 110] |
| C1, sine diagonal | δ | 1.53e1 [8.16e0, 5.77e1] | 1.46e4 [7.66e3, 5.70e4] | 1.46e7 [7.66e6, 5.70e7] | 4 [3, 6] | 43 [27, 74] | 868 [617, 1233] |
| **C2**, `peel`, b = 1, k = 27, p = 27 | Bλ | 1.17e1 [9.08e0, 1.65e1] | 1.14e3 [4.87e2, 1.86e3] | 8.83e6 [2.97e6, 2.00e7] | 5 [3, 6] | 41 [31, 47] | 3690 [2775, 4416] |
| **C2**, `peel`, b = 1, k = 27, p = 27 | δ | 1.84e1 [1.08e1, 6.40e1] | 1.65e4 [7.86e3, 6.33e4] | 1.65e7 [7.86e6, 6.33e7] | 4 [3, 6] | 43 [27, 75] | 863 [615, 1233] |
| C2, `from_dense`, b = 1, k = 27 | Bλ | 1.17e1 [9.08e0, 1.65e1] | 1.07e3 [4.31e2, 1.74e3] | 1.82e6 [6.68e5, 2.94e6] | 5 [3, 6] | 38 [27, 44] | 1165 [1017, 1344] |
| C2, `from_dense`, b = 1, k = 27 | δ | 1.84e1 [1.08e1, 6.40e1] | 1.65e4 [7.86e3, 6.33e4] | 1.65e7 [7.86e6, 6.33e7] | 4 [3, 6] | 43 [27, 74] | 860 [610, 1227] |
| C2's limit, b = 1 | Bλ | 1.17e1 [9.08e0, 1.65e1] | 1.07e3 [4.27e2, 1.77e3] | 8.21e5 [4.57e5, 1.82e6] | 5 [3, 6] | 38 [27, 45] | 728 [537, 954] |
| C2's limit, b = 1 | δ | 1.84e1 [1.08e1, 6.40e1] | 1.65e4 [7.86e3, 6.33e4] | 1.65e7 [7.86e6, 6.33e7] | 4 [3, 6] | 44 [27, 75] | 856 [596, 1235] |
| C2, `peel`, b = 3, k = 6, p = 6 | Bλ | 9.52e0 [5.56e0, 1.63e1] | 6.86e3 [3.33e3, 1.17e4] | 9.53e8 [2.98e8, 3.21e9] | 4 [4, 5] | 84 [77, 99] | 5000 |
| C2, `peel`, b = 3, k = 6, p = 6 | δ | 1.51e1 [8.49e0, 5.70e1] | 1.42e4 [7.88e3, 5.63e4] | 1.42e7 [7.88e6, 5.63e7] | 4 [3, 6] | 43 [27, 75] | 871 [630, 1271] |
| C2, `from_dense`, b = 3, k = 6 | Bλ | 9.54e0 [5.65e0, 1.65e1] | 4.66e2 [3.36e2, 7.15e2] | 2.39e6 [1.70e6, 2.91e6] | 4 [4, 5] | 29 [26, 32] | 963 [816, 1083] |
| C2, `from_dense`, b = 3, k = 6 | δ | 1.51e1 [8.47e0, 5.69e1] | 1.42e4 [7.88e3, 5.63e4] | 1.42e7 [7.87e6, 5.63e7] | 4 [3, 6] | 43 [27, 74] | 867 [621, 1207] |
| C2's limit, b = 3 | Bλ | 9.54e0 [5.68e0, 1.66e1] | 4.71e2 [3.51e2, 7.40e2] | 2.12e5 [1.19e5, 5.59e5] | 4 [4, 5] | 27 [24, 30] | 372 [299, 479] |
| C2's limit, b = 3 | δ | 1.51e1 [8.47e0, 5.69e1] | 1.42e4 [7.88e3, 5.63e4] | 1.42e7 [7.87e6, 5.63e7] | 4 [3, 6] | 43 [27, 73] | 853 [633, 1251] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | Bλ | 9.47e0 [4.70e0, 2.08e1] | 4.22e2 [3.43e2, 6.65e2] | 2.10e5 [1.26e5, 5.24e5] | 4 [3, 5] | 25 [23, 29] | 367 [320, 451] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | δ | 8.38e0 [5.31e0, 1.41e1] | 6.84e3 [3.71e3, 1.37e4] | 6.84e6 [3.70e6, 1.37e7] | 4 [3, 5] | 41 [26, 71] | 842 [617, 1146] |
| C3, `peel`, k = 27, p = 27 | Bλ | 1.02e0 [1.01e0, 1.05e0] | 2.48e1 [9.76e0, 8.79e1] | 1.24e6 [2.94e5, 8.91e6] | 1 | 10 [6, 19] | 1949 [944, 4622] |
| C3, `peel`, k = 27, p = 27 | δ | 1.02e0 [1.01e0, 1.05e0] | 1.36e1 [6.93e0, 3.21e1] | 1.06e4 [4.77e3, 2.95e4] | 1 | 8 [6, 14] | 225 [175, 301] |
| C3, `from_dense`, k = 27 | Bλ | 1.01e0 [1.00e0, 1.01e0] | 4.82e0 [2.79e0, 9.33e0] | 1.78e4 [9.74e3, 3.53e4] | 1 | 4 [3, 6] | 156 [139, 182] |
| C3, `from_dense`, k = 27 | δ | 1.01e0 [1.00e0, 1.01e0] | 4.33e0 [2.72e0, 7.35e0] | 2.45e3 [1.19e3, 6.21e3] | 1 | 4 [3, 6] | 123 [102, 152] |
| Nyström, b = 1, 500 columns | Bλ | 1.17e1 [9.08e0, 1.65e1] | 1.10e3 [4.28e2, 1.77e3] | 7.98e6 [2.64e6, 1.96e7] | 5 [3, 6] | 38 [27, 45] | 2426 [1754, 3347] |
| Nyström, b = 1, 500 columns | δ | 1.84e1 [1.08e1, 6.40e1] | 1.65e4 [7.86e3, 6.33e4] | 1.65e7 [7.86e6, 6.33e7] | 4 [3, 6] | 44 [27, 75] | 861 [602, 1228] |
| Nyström, b = 3, 166 columns | Bλ | 9.55e0 [5.68e0, 1.66e1] | 5.61e2 [3.85e2, 9.29e2] | 9.67e6 [3.58e6, 3.32e7] | 4 [4, 5] | 30 [26, 35] | 2634 [2110, 3244] |
| Nyström, b = 3, 166 columns | δ | 1.51e1 [8.47e0, 5.69e1] | 1.42e4 [7.88e3, 5.63e4] | 1.42e7 [7.87e6, 5.63e7] | 4 [3, 6] | 43 [27, 73] | 864 [622, 1237] |
| Nyström of Kᵢ, 500 columns | Bλ | 1.00e0 [1.00e0, 1.00e0] | 1.52e0 [1.09e0, 2.10e0] | 1.26e2 [2.54e1, 5.89e2] | 1 | 2 [1, 3] | 26 [13, 55] |
| Nyström of Kᵢ, 500 columns | δ | 1.00e0 [1.00e0, 1.00e0] | 1.87e0 [1.09e0, 3.91e0] | 8.16e2 [2.00e2, 3.85e3] | 1 | 2 [1, 5] | 69 [40, 118] |

### κ of Kᵢ + BλI: `poisson_fno_n129_s64_p0_gn_1794402852`, s = 32

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0d, none | | 2.04e3 [4.40e2, 1.01e4] | 2.03e6 [4.39e5, 1.01e7] | 2.03e9 [4.39e8, 1.01e10] | 10 [6, 17] | 153 [78, 328] | 3322 [1946, 5000] |
| C1, sine diagonal | Bλ | 2.99e1 [2.53e1, 3.56e1] | 3.50e3 [2.24e3, 6.54e3] | 2.02e5 [1.29e5, 3.97e5] | 9 [9, 10] | 60 [47, 82] | 416 [316, 547] |
| C1, sine diagonal | δ | 8.22e2 [2.11e2, 8.44e3] | 8.22e5 [2.11e5, 8.44e6] | 8.22e8 [2.11e8, 8.44e9] | 10 [6, 17] | 150 [73, 334] | 3181 [1817, 5000] |
| **C2**, `peel`, b = 1, k = 27, p = 27 | Bλ | 4.17e1 [2.20e1, 7.12e1] | 1.71e5 [1.08e5, 4.34e5] | 4.70e9 [2.96e9, 1.32e10] | 10 [7, 14] | 398 [306, 636] | 5000 |
| **C2**, `peel`, b = 1, k = 27, p = 27 | δ | 1.24e3 [2.05e2, 9.62e3] | 1.24e6 [2.04e5, 9.62e6] | 1.24e9 [2.04e8, 9.62e9] | 10 [6, 17] | 154 [76, 340] | 3283 [1923, 5000] |
| C2, `from_dense`, b = 1, k = 27 | Bλ | 4.15e1 [2.20e1, 7.00e1] | 9.27e4 [6.66e4, 1.31e5] | 2.43e8 [5.44e7, 1.20e9] | 10 [7, 14] | 267 [204, 330] | 5000 |
| C2, `from_dense`, b = 1, k = 27 | δ | 1.24e3 [2.05e2, 9.62e3] | 1.24e6 [2.04e5, 9.62e6] | 1.24e9 [2.04e8, 9.62e9] | 10 [6, 17] | 151 [72, 329] | 3287 [1853, 5000] |
| C2's limit, b = 1 | Bλ | 4.15e1 [2.20e1, 6.99e1] | 9.58e4 [7.07e4, 1.27e5] | 1.41e7 [1.04e7, 2.22e7] | 10 [7, 14] | 256 [197, 313] | 3087 [2824, 3271] |
| C2's limit, b = 1 | δ | 1.24e3 [2.05e2, 9.62e3] | 1.24e6 [2.04e5, 9.62e6] | 1.24e9 [2.04e8, 9.62e9] | 10 [6, 17] | 152 [77, 322] | 3265 [1840, 5000] |
| C2, `peel`, b = 3, k = 6, p = 6 | Bλ | 5.10e1 [3.06e1, 1.02e2] | 1.48e6 [6.49e5, 3.07e6] | 5.03e11 [1.66e11, 1.54e12] | 10 [10, 11] | 946 [645, 1267] | 5000 |
| C2, `peel`, b = 3, k = 6, p = 6 | δ | 7.73e2 [2.10e2, 8.41e3] | 7.72e5 [2.09e5, 8.41e6] | 7.72e8 [2.09e8, 8.41e9] | 10 [6, 17] | 149 [76, 326] | 3238 [1913, 5000] |
| C2, `from_dense`, b = 3, k = 6 | Bλ | 3.69e1 [2.40e1, 5.30e1] | 8.61e4 [6.04e4, 1.34e5] | 8.32e8 [2.84e8, 1.44e9] | 9 [8, 10] | 259 [190, 339] | 5000 |
| C2, `from_dense`, b = 3, k = 6 | δ | 7.72e2 [2.10e2, 8.41e3] | 7.71e5 [2.09e5, 8.41e6] | 7.71e8 [2.09e8, 8.41e9] | 10 [6, 17] | 152 [76, 333] | 3237 [1934, 5000] |
| C2's limit, b = 3 | Bλ | 3.71e1 [2.39e1, 5.67e1] | 7.90e4 [4.69e4, 1.39e5] | 4.52e6 [3.43e6, 6.87e6] | 9 [8, 10] | 233 [176, 299] | 1806 [1548, 2105] |
| C2's limit, b = 3 | δ | 7.72e2 [2.10e2, 8.41e3] | 7.71e5 [2.09e5, 8.41e6] | 7.71e8 [2.09e8, 8.41e9] | 10 [6, 17] | 148 [76, 312] | 3234 [1837, 5000] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | Bλ | 2.33e1 [5.41e0, 9.54e1] | 5.73e4 [1.22e4, 3.13e5] | 4.45e6 [3.36e6, 6.86e6] | 7 [4, 13] | 198 [82, 481] | 1783 [1511, 2149] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | δ | 4.54e1 [1.24e1, 1.99e2] | 4.47e4 [1.22e4, 1.98e5] | 4.47e7 [1.22e7, 1.98e8] | 8 [5, 14] | 134 [66, 285] | 2939 [1668, 5000] |
| C3, `peel`, k = 27, p = 27 | Bλ | 1.48e0 [1.07e0, 2.48e0] | 2.46e3 [1.94e2, 3.21e4] | 5.05e8 [2.57e7, 1.19e10] | 2 [1, 3] | 97 [30, 350] | 5000 |
| C3, `peel`, k = 27, p = 27 | δ | 1.48e0 [1.07e0, 2.48e0] | 2.19e2 [5.20e1, 9.56e2] | 2.06e5 [4.58e4, 9.49e5] | 2 [1, 3] | 39 [18, 84] | 978 [490, 1958] |
| C3, `from_dense`, k = 27 | Bλ | 1.15e0 [1.02e0, 1.41e0] | 1.13e2 [1.85e1, 7.79e2] | 1.50e6 [2.78e5, 5.06e6] | 1 [1, 2] | 20 [9, 46] | 767 [465, 968] |
| C3, `from_dense`, k = 27 | δ | 1.15e0 [1.02e0, 1.41e0] | 5.05e1 [1.28e1, 2.38e2] | 4.66e4 [1.09e4, 2.37e5] | 1 [1, 2] | 19 [9, 44] | 489 [285, 835] |
| Nyström, b = 1, 500 columns | Bλ | 4.15e1 [2.20e1, 7.01e1] | 1.30e5 [8.32e4, 2.49e5] | 1.06e9 [2.28e8, 4.53e9] | 10 [7, 14] | 299 [234, 431] | 5000 |
| Nyström, b = 1, 500 columns | δ | 1.24e3 [2.05e2, 9.62e3] | 1.24e6 [2.04e5, 9.62e6] | 1.24e9 [2.04e8, 9.62e9] | 10 [6, 17] | 151 [75, 324] | 3266 [1879, 5000] |
| Nyström, b = 3, 166 columns | Bλ | 3.78e1 [2.44e1, 5.65e1] | 2.56e5 [1.76e5, 4.59e5] | 3.10e9 [1.29e9, 4.52e9] | 9 [9, 10] | 462 [326, 642] | 5000 |
| Nyström, b = 3, 166 columns | δ | 7.72e2 [2.10e2, 8.41e3] | 7.71e5 [2.09e5, 8.41e6] | 7.71e8 [2.09e8, 8.41e9] | 10 [6, 17] | 152 [76, 338] | 3197 [1855, 5000] |
| Nyström of Kᵢ, 500 columns | Bλ | 1.02e0 [1.00e0, 1.06e0] | 5.54e0 [2.22e0, 1.92e1] | 2.84e3 [6.52e2, 1.57e4] | 1 | 5 [3, 11] | 100 [58, 182] |
| Nyström of Kᵢ, 500 columns | δ | 1.02e0 [1.00e0, 1.06e0] | 1.69e1 [4.01e0, 8.94e1] | 1.68e4 [3.94e3, 8.94e4] | 1 | 11 [5, 26] | 305 [178, 537] |

### κ of Kᵢ + BλI: `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230`, s = 32

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0d, none | | 1.13e3 [2.48e2, 5.33e3] | 1.13e6 [2.47e5, 5.33e6] | 1.13e9 [2.47e8, 5.33e9] | 9 [6, 16] | 139 [67, 291] | 3369 [1833, 5000] |
| C1, sine diagonal | Bλ | 3.31e1 [1.91e1, 5.02e1] | 4.87e3 [2.56e3, 8.87e3] | 2.27e5 [9.14e4, 5.26e5] | 8 [7, 9] | 75 [61, 106] | 536 [377, 844] |
| C1, sine diagonal | δ | 4.25e2 [1.18e2, 4.42e3] | 4.25e5 [1.18e5, 4.42e6] | 4.25e8 [1.18e8, 4.42e9] | 9 [6, 16] | 136 [68, 299] | 3273 [1817, 5000] |
| **C2**, `peel`, b = 1, k = 27, p = 27 | Bλ | 5.02e1 [2.99e1, 8.21e1] | 7.51e4 [4.24e4, 2.46e5] | 2.31e9 [1.29e9, 6.04e9] | 10 [7, 14] | 274 [210, 491] | 5000 |
| **C2**, `peel`, b = 1, k = 27, p = 27 | δ | 6.83e2 [1.16e2, 5.09e3] | 6.82e5 [1.15e5, 5.09e6] | 6.82e8 [1.15e8, 5.09e9] | 9 [6, 16] | 137 [66, 291] | 3308 [1791, 5000] |
| C2, `from_dense`, b = 1, k = 27 | Bλ | 5.02e1 [3.00e1, 8.20e1] | 3.13e4 [2.25e4, 4.97e4] | 7.11e7 [1.40e7, 2.97e8] | 10 [7, 14] | 173 [146, 232] | 4383 [3363, 5000] |
| C2, `from_dense`, b = 1, k = 27 | δ | 6.83e2 [1.16e2, 5.09e3] | 6.82e5 [1.15e5, 5.09e6] | 6.82e8 [1.15e8, 5.09e9] | 9 [6, 16] | 139 [68, 300] | 3358 [1798, 5000] |
| C2's limit, b = 1 | Bλ | 5.02e1 [3.00e1, 8.24e1] | 3.14e4 [2.18e4, 4.84e4] | 5.75e6 [4.39e6, 8.45e6] | 10 [7, 14] | 173 [152, 223] | 2160 [1892, 2346] |
| C2's limit, b = 1 | δ | 6.83e2 [1.16e2, 5.09e3] | 6.82e5 [1.15e5, 5.09e6] | 6.82e8 [1.15e8, 5.09e9] | 9 [6, 16] | 137 [65, 291] | 3327 [1802, 5000] |
| C2, `peel`, b = 3, k = 6, p = 6 | Bλ | 5.25e1 [2.78e1, 8.25e1] | 6.60e5 [3.64e5, 1.11e6] | 1.86e11 [4.97e10, 4.56e11] | 10 [9, 11] | 648 [531, 817] | 5000 |
| C2, `peel`, b = 3, k = 6, p = 6 | δ | 4.24e2 [1.18e2, 4.41e3] | 4.23e5 [1.18e5, 4.41e6] | 4.23e8 [1.18e8, 4.41e9] | 9 [6, 16] | 137 [65, 296] | 3310 [1813, 5000] |
| C2, `from_dense`, b = 3, k = 6 | Bλ | 4.71e1 [2.48e1, 7.51e1] | 4.58e4 [1.96e4, 1.02e5] | 4.38e8 [1.52e8, 8.23e8] | 9 [8, 10] | 186 [141, 234] | 4903 [4622, 5000] |
| C2, `from_dense`, b = 3, k = 6 | δ | 4.24e2 [1.18e2, 4.41e3] | 4.23e5 [1.18e5, 4.41e6] | 4.23e8 [1.18e8, 4.41e9] | 9 [6, 16] | 136 [66, 301] | 3324 [1823, 5000] |
| C2's limit, b = 3 | Bλ | 4.65e1 [2.45e1, 7.64e1] | 2.55e4 [1.24e4, 4.43e4] | 1.46e6 [1.21e6, 2.00e6] | 9 [8, 10] | 159 [121, 201] | 1151 [1014, 1377] |
| C2's limit, b = 3 | δ | 4.24e2 [1.18e2, 4.41e3] | 4.23e5 [1.18e5, 4.41e6] | 4.23e8 [1.18e8, 4.41e9] | 9 [6, 14] | 135 [65, 295] | 3251 [1781, 5000] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | Bλ | 3.24e1 [7.34e0, 1.42e2] | 2.02e4 [4.07e3, 8.31e4] | 1.39e6 [1.07e6, 1.99e6] | 7 [4, 13] | 135 [61, 275] | 1130 [950, 1395] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | δ | 5.57e1 [1.41e1, 2.66e2] | 5.46e4 [1.37e4, 2.66e5] | 5.46e7 [1.37e7, 2.66e8] | 8 [5, 14] | 128 [63, 269] | 3092 [1686, 5000] |
| C3, `peel`, k = 27, p = 27 | Bλ | 1.38e0 [1.05e0, 2.07e0] | 1.23e3 [1.12e2, 1.56e4] | 2.57e8 [1.42e7, 5.70e9] | 2 [1, 3] | 71 [22, 251] | 5000 |
| C3, `peel`, k = 27, p = 27 | δ | 1.38e0 [1.05e0, 2.07e0] | 1.70e2 [3.83e1, 7.61e2] | 1.61e5 [3.40e4, 7.58e5] | 2 [1, 3] | 34 [15, 77] | 980 [483, 1949] |
| C3, `from_dense`, k = 27 | Bλ | 1.11e0 [1.02e0, 1.28e0] | 5.02e1 [8.93e0, 3.72e2] | 5.66e5 [9.10e4, 4.33e6] | 1 [1, 2] | 14 [6, 33] | 493 [299, 866] |
| C3, `from_dense`, k = 27 | δ | 1.11e0 [1.02e0, 1.28e0] | 3.69e1 [8.58e0, 1.69e2] | 3.51e4 [7.59e3, 1.69e5] | 1 [1, 2] | 16 [7, 37] | 503 [250, 989] |
| Nyström, b = 1, 500 columns | Bλ | 5.04e1 [3.00e1, 8.32e1] | 4.74e4 [3.30e4, 1.16e5] | 3.28e8 [5.94e7, 1.47e9] | 10 [7, 14] | 215 [172, 353] | 5000 |
| Nyström, b = 1, 500 columns | δ | 6.83e2 [1.16e2, 5.09e3] | 6.82e5 [1.15e5, 5.09e6] | 6.82e8 [1.15e8, 5.09e9] | 9 [6, 16] | 137 [65, 298] | 3307 [1780, 5000] |
| Nyström, b = 3, 166 columns | Bλ | 4.83e1 [2.60e1, 7.68e1] | 1.47e5 [8.58e4, 3.08e5] | 1.65e9 [6.30e8, 2.90e9] | 9 [8, 10] | 362 [270, 498] | 5000 |
| Nyström, b = 3, 166 columns | δ | 4.24e2 [1.18e2, 4.41e3] | 4.23e5 [1.18e5, 4.41e6] | 4.23e8 [1.18e8, 4.41e9] | 9 [6, 16] | 139 [68, 298] | 3291 [1787, 5000] |
| Nyström of Kᵢ, 500 columns | Bλ | 1.05e0 [1.01e0, 1.15e0] | 8.11e0 [2.83e0, 2.72e1] | 4.25e3 [8.18e2, 2.21e4] | 1 [1, 2] | 7 [4, 13] | 139 [70, 283] |
| Nyström of Kᵢ, 500 columns | δ | 1.05e0 [1.01e0, 1.15e0] | 3.89e1 [7.57e0, 2.50e2] | 3.88e4 [7.53e3, 2.50e5] | 1 [1, 2] | 17 [7, 45] | 526 [248, 1182] |

### κ of Kᵢ + BλI: `poisson_fno_n129_s64_p0_1794397601`, s = 64

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0d, none | | 3.69e1 [2.15e1, 8.45e1] | 3.57e4 [2.05e4, 8.35e4] | 3.57e7 [2.05e7, 8.35e7] | 4 [3, 5] | 42 [26, 74] | 1140 [670, 2156] |
| C1, sine diagonal | Bλ | 8.33e0 [4.84e0, 1.32e1] | 3.53e2 [2.29e2, 7.39e2] | 8.63e4 [5.40e4, 1.61e5] | 3 [3, 4] | 19 [17, 24] | 262 [219, 336] |
| C1, sine diagonal | δ | 1.55e1 [8.36e0, 5.82e1] | 1.48e4 [7.83e3, 5.75e4] | 1.48e7 [7.83e6, 5.75e7] | 3 [2, 5] | 40 [26, 72] | 1086 [631, 2064] |
| **C2**, `peel`, b = 1, k = 18, p = 18 | Bλ | 1.22e1 [9.27e0, 1.72e1] | 2.20e3 [9.79e2, 3.77e3] | 2.15e8 [1.06e8, 4.56e8] | 4 [3, 5] | 50 [37, 64] | 5000 |
| **C2**, `peel`, b = 1, k = 18, p = 18 | δ | 1.86e1 [1.11e1, 6.44e1] | 1.66e4 [8.02e3, 6.36e4] | 1.66e7 [8.02e6, 6.36e7] | 3 [2, 5] | 40 [25, 72] | 1128 [641, 2177] |
| C2, `from_dense`, b = 1, k = 18 | Bλ | 1.22e1 [9.27e0, 1.72e1] | 1.62e3 [5.96e2, 2.66e3] | 4.94e7 [2.42e7, 8.15e7] | 4 [3, 5] | 38 [28, 48] | 4670 [3991, 5000] |
| C2, `from_dense`, b = 1, k = 18 | δ | 1.86e1 [1.11e1, 6.44e1] | 1.66e4 [8.02e3, 6.36e4] | 1.66e7 [8.02e6, 6.36e7] | 3 [2, 5] | 41 [26, 74] | 1118 [647, 2160] |
| C2's limit, b = 1 | Bλ | 1.22e1 [9.27e0, 1.72e1] | 1.62e3 [5.88e2, 2.78e3] | 5.44e7 [2.90e7, 9.91e7] | 4 [3, 5] | 38 [29, 48] | 4824 [4370, 5000] |
| C2's limit, b = 1 | δ | 1.86e1 [1.11e1, 6.44e1] | 1.66e4 [8.02e3, 6.36e4] | 1.66e7 [8.02e6, 6.36e7] | 3 [2, 5] | 41 [26, 69] | 1119 [629, 2145] |
| C2, `peel`, b = 3, k = 4, p = 4 | Bλ | 1.24e1 [6.61e0, 2.38e1] | 3.12e5 [1.86e5, 7.03e5] | 5.25e10 [3.22e10, 7.85e10] | 4 [4, 5] | 338 [239, 407] | 5000 |
| C2, `peel`, b = 3, k = 4, p = 4 | δ | 1.62e1 [8.92e0, 5.86e1] | 1.48e4 [8.18e3, 5.68e4] | 1.44e7 [8.08e6, 5.68e7] | 3 [2, 5] | 40 [26, 72] | 1095 [637, 2169] |
| C2, `from_dense`, b = 3, k = 4 | Bλ | 9.85e0 [5.89e0, 1.71e1] | 1.16e3 [8.65e2, 1.88e3] | 7.34e7 [5.41e7, 1.06e8] | 3 [3, 4] | 34 [32, 36] | 5000 |
| C2, `from_dense`, b = 3, k = 4 | δ | 1.54e1 [8.68e0, 5.74e1] | 1.44e4 [8.06e3, 5.68e4] | 1.44e7 [8.05e6, 5.68e7] | 3 [2, 5] | 41 [26, 73] | 1093 [631, 2079] |
| C2's limit, b = 3 | Bλ | 9.82e0 [5.87e0, 1.71e1] | 7.66e2 [5.85e2, 1.09e3] | 2.32e7 [1.83e7, 2.63e7] | 3 [3, 4] | 27 [26, 28] | 3400 [2948, 4040] |
| C2's limit, b = 3 | δ | 1.54e1 [8.68e0, 5.74e1] | 1.44e4 [8.06e3, 5.68e4] | 1.44e7 [8.05e6, 5.68e7] | 3 [2, 5] | 40 [26, 68] | 1106 [634, 2126] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | Bλ | 9.76e0 [4.85e0, 2.13e1] | 6.97e2 [4.95e2, 1.61e3] | 2.26e7 [1.36e7, 4.73e7] | 3 [3, 4] | 26 [22, 35] | 3313 [2371, 5000] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | δ | 8.53e0 [5.43e0, 1.42e1] | 6.94e3 [3.84e3, 1.37e4] | 6.94e6 [3.83e6, 1.37e7] | 3 [2, 4] | 39 [25, 66] | 1037 [603, 1911] |
| C3, `peel`, k = 18, p = 18 | Bλ | 1.07e0 [1.03e0, 1.17e0] | 1.74e2 [5.44e1, 9.10e2] | 2.84e7 [1.03e7, 1.02e8] | 1 | 24 [14, 54] | 5000 |
| C3, `peel`, k = 18, p = 18 | δ | 1.07e0 [1.03e0, 1.17e0] | 4.92e1 [2.56e1, 1.42e2] | 3.65e4 [1.77e4, 1.13e5] | 1 | 15 [10, 27] | 429 [273, 796] |
| C3, `from_dense`, k = 18 | Bλ | 1.02e0 [1.01e0, 1.03e0] | 1.09e1 [6.48e0, 2.24e1] | 1.68e5 [7.54e4, 5.68e5] | 1 | 5 [4, 8] | 526 [350, 965] |
| C3, `from_dense`, k = 18 | δ | 1.02e0 [1.01e0, 1.03e0] | 8.92e0 [5.53e0, 1.69e1] | 6.37e3 [3.34e3, 1.56e4] | 1 | 6 [4, 9] | 225 [155, 369] |
| Nyström, b = 1, 500 columns | Bλ | 1.22e1 [9.27e0, 1.72e1] | 1.65e3 [5.91e2, 2.79e3] | 1.27e8 [4.48e7, 3.05e8] | 4 [3, 5] | 38 [29, 48] | 5000 |
| Nyström, b = 1, 500 columns | δ | 1.86e1 [1.11e1, 6.44e1] | 1.66e4 [8.02e3, 6.36e4] | 1.66e7 [8.02e6, 6.36e7] | 3 [2, 5] | 41 [26, 73] | 1111 [624, 2159] |
| Nyström, b = 3, 166 columns | Bλ | 9.84e0 [5.87e0, 1.71e1] | 8.52e2 [6.09e2, 1.23e3] | 1.10e8 [6.82e7, 1.89e8] | 3 [3, 4] | 30 [30, 32] | 5000 |
| Nyström, b = 3, 166 columns | δ | 1.54e1 [8.68e0, 5.74e1] | 1.44e4 [8.06e3, 5.68e4] | 1.44e7 [8.05e6, 5.68e7] | 3 [2, 5] | 40 [26, 68] | 1100 [629, 2094] |
| Nyström of Kᵢ, 500 columns | Bλ | 1.00e0 [1.00e0, 1.00e0] | 1.50e0 [1.10e0, 2.31e0] | 1.39e2 [3.18e1, 6.91e2] | 1 | 2 [1, 3] | 30 [14, 70] |
| Nyström of Kᵢ, 500 columns | δ | 1.00e0 [1.00e0, 1.00e0] | 1.93e0 [1.10e0, 5.32e0] | 9.64e2 [1.92e2, 5.29e3] | 1 | 2 [1, 5] | 92 [39, 226] |

### κ of Kᵢ + BλI: `poisson_fno_n129_s64_p0_gn_1794402852`, s = 64

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0d, none | | 2.05e3 [4.45e2, 1.01e4] | 2.05e6 [4.44e5, 1.01e7] | 2.05e9 [4.44e8, 1.01e10] | 9 [5, 16] | 145 [73, 311] | 3646 [2120, 5000] |
| C1, sine diagonal | Bλ | 3.10e1 [2.64e1, 3.71e1] | 1.04e4 [7.42e3, 1.46e4] | 1.45e6 [7.10e5, 4.15e6] | 7 [7, 8] | 81 [71, 98] | 989 [573, 1897] |
| C1, sine diagonal | δ | 8.30e2 [2.13e2, 8.50e3] | 8.30e5 [2.13e5, 8.50e6] | 8.30e8 [2.13e8, 8.50e9] | 9 [5, 16] | 138 [68, 305] | 3573 [2011, 5000] |
| **C2**, `peel`, b = 1, k = 18, p = 18 | Bλ | 4.28e1 [2.23e1, 7.41e1] | 4.20e5 [2.59e5, 9.56e5] | 1.07e11 [6.73e10, 2.82e11] | 9 [6, 12] | 605 [400, 992] | 5000 |
| **C2**, `peel`, b = 1, k = 18, p = 18 | δ | 1.25e3 [2.07e2, 9.68e3] | 1.25e6 [2.06e5, 9.68e6] | 1.25e9 [2.06e8, 9.68e9] | 9 [5, 16] | 142 [70, 305] | 3588 [2095, 5000] |
| C2, `from_dense`, b = 1, k = 18 | Bλ | 4.28e1 [2.23e1, 7.35e1] | 2.32e5 [1.36e5, 4.03e5] | 2.30e10 [1.30e10, 4.96e10] | 9 [6, 12] | 341 [238, 458] | 5000 |
| C2, `from_dense`, b = 1, k = 18 | δ | 1.25e3 [2.07e2, 9.68e3] | 1.25e6 [2.06e5, 9.68e6] | 1.25e9 [2.06e8, 9.68e9] | 9 [5, 16] | 143 [70, 324] | 3601 [2092, 5000] |
| C2's limit, b = 1 | Bλ | 4.26e1 [2.23e1, 7.22e1] | 2.36e5 [1.46e5, 3.95e5] | 1.88e10 [1.09e10, 3.01e10] | 9 [6, 12] | 324 [209, 455] | 5000 |
| C2's limit, b = 1 | δ | 1.25e3 [2.07e2, 9.68e3] | 1.25e6 [2.06e5, 9.68e6] | 1.25e9 [2.06e8, 9.68e9] | 9 [5, 16] | 144 [69, 313] | 3596 [2056, 5000] |
| C2, `peel`, b = 3, k = 4, p = 4 | Bλ | 1.17e2 [3.28e1, 4.23e2] | 1.11e7 [2.89e6, 3.91e7] | 3.96e12 [7.85e11, 1.44e13] | 14 [9, 21] | 2724 [1606, 4451] | 5000 |
| C2, `peel`, b = 3, k = 4, p = 4 | δ | 7.83e2 [2.12e2, 8.47e3] | 7.80e5 [2.11e5, 8.47e6] | 7.79e8 [2.11e8, 8.47e9] | 9 [5, 16] | 138 [67, 300] | 3592 [2035, 5000] |
| C2, `from_dense`, b = 3, k = 4 | Bλ | 3.84e1 [2.49e1, 5.44e1] | 1.77e5 [9.99e4, 2.86e5] | 3.61e10 [1.43e10, 7.02e10] | 8 [7, 8] | 330 [211, 453] | 5000 |
| C2, `from_dense`, b = 3, k = 4 | δ | 7.80e2 [2.12e2, 8.47e3] | 7.79e5 [2.11e5, 8.47e6] | 7.79e8 [2.11e8, 8.47e9] | 9 [5, 16] | 141 [71, 313] | 3588 [2047, 5000] |
| C2's limit, b = 3 | Bλ | 3.79e1 [2.48e1, 5.78e1] | 2.15e5 [1.27e5, 3.57e5] | 8.86e9 [5.03e9, 1.61e10] | 8 [7, 8] | 303 [204, 409] | 5000 |
| C2's limit, b = 3 | δ | 7.80e2 [2.12e2, 8.47e3] | 7.79e5 [2.11e5, 8.47e6] | 7.79e8 [2.11e8, 8.47e9] | 9 [5, 16] | 140 [66, 313] | 3562 [1985, 5000] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | Bλ | 2.37e1 [5.48e0, 9.72e1] | 1.41e5 [1.90e4, 1.49e6] | 6.50e9 [1.20e9, 4.69e10] | 6 [3, 11] | 249 [82, 834] | 5000 |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | δ | 4.63e1 [1.24e1, 2.03e2] | 4.56e4 [1.22e4, 2.02e5] | 4.55e7 [1.22e7, 2.02e8] | 7 [4, 13] | 124 [60, 270] | 3377 [1860, 5000] |
| C3, `peel`, k = 18, p = 18 | Bλ | 2.22e0 [1.18e0, 6.01e0] | 1.99e4 [1.64e3, 3.56e5] | 7.19e9 [4.69e8, 1.56e11] | 2 [1, 4] | 246 [67, 1121] | 5000 |
| C3, `peel`, k = 18, p = 18 | δ | 2.14e0 [1.18e0, 5.17e0] | 6.82e2 [1.67e2, 3.74e3] | 5.83e5 [1.32e5, 3.39e6] | 2 [1, 4] | 56 [28, 123] | 1709 [775, 4071] |
| C3, `from_dense`, k = 18 | Bλ | 1.29e0 [1.04e0, 1.87e0] | 3.94e2 [5.30e1, 4.33e3] | 8.10e7 [6.50e6, 1.31e9] | 1 [1, 2] | 30 [12, 85] | 4218 [2532, 5000] |
| C3, `from_dense`, k = 18 | δ | 1.29e0 [1.04e0, 1.87e0] | 1.10e2 [2.54e1, 5.62e2] | 1.03e5 [2.17e4, 5.45e5] | 1 [1, 2] | 25 [11, 64] | 906 [406, 2155] |
| Nyström, b = 1, 500 columns | Bλ | 4.27e1 [2.23e1, 7.27e1] | 2.76e5 [1.62e5, 5.35e5] | 6.05e10 [3.15e10, 1.50e11] | 9 [6, 12] | 360 [247, 521] | 5000 |
| Nyström, b = 1, 500 columns | δ | 1.25e3 [2.07e2, 9.68e3] | 1.25e6 [2.06e5, 9.68e6] | 1.25e9 [2.06e8, 9.68e9] | 9 [5, 16] | 143 [70, 321] | 3601 [2073, 5000] |
| Nyström, b = 3, 166 columns | Bλ | 3.92e1 [2.57e1, 6.00e1] | 4.43e5 [2.79e5, 6.94e5] | 1.22e11 [7.77e10, 2.22e11] | 7 [7, 8] | 506 [327, 687] | 5000 |
| Nyström, b = 3, 166 columns | δ | 7.80e2 [2.12e2, 8.47e3] | 7.79e5 [2.11e5, 8.47e6] | 7.79e8 [2.11e8, 8.47e9] | 9 [5, 16] | 141 [71, 309] | 3598 [2052, 5000] |
| Nyström of Kᵢ, 500 columns | Bλ | 1.03e0 [1.00e0, 1.08e0] | 6.13e0 [2.43e0, 2.37e1] | 3.05e3 [6.88e2, 1.95e4] | 1 | 5 [3, 11] | 136 [63, 341] |
| Nyström of Kᵢ, 500 columns | δ | 1.03e0 [1.00e0, 1.08e0] | 2.15e1 [4.68e0, 1.11e2] | 2.13e4 [4.57e3, 1.11e5] | 1 | 11 [5, 27] | 452 [205, 1065] |

### κ of Kᵢ + BλI: `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230`, s = 64

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0d, none | | 1.14e3 [2.50e2, 5.37e3] | 1.14e6 [2.49e5, 5.36e6] | 1.14e9 [2.49e8, 5.36e9] | 8 [5, 14] | 131 [62, 289] | 3452 [1874, 5000] |
| C1, sine diagonal | Bλ | 3.40e1 [1.94e1, 5.36e1] | 1.17e4 [7.43e3, 1.82e4] | 1.08e6 [4.75e5, 2.03e6] | 7 [6, 7] | 104 [87, 129] | 1047 [656, 1799] |
| C1, sine diagonal | δ | 4.30e2 [1.20e2, 4.45e3] | 4.29e5 [1.19e5, 4.45e6] | 4.29e8 [1.19e8, 4.45e9] | 8 [5, 14] | 129 [64, 287] | 3424 [1864, 5000] |
| **C2**, `peel`, b = 1, k = 18, p = 18 | Bλ | 5.15e1 [3.00e1, 8.43e1] | 1.89e5 [1.22e5, 4.62e5] | 5.73e10 [3.53e10, 1.23e11] | 8 [6, 12] | 409 [329, 660] | 5000 |
| **C2**, `peel`, b = 1, k = 18, p = 18 | δ | 6.87e2 [1.17e2, 5.12e3] | 6.86e5 [1.16e5, 5.12e6] | 6.86e8 [1.16e8, 5.12e9] | 8 [5, 14] | 129 [62, 286] | 3438 [1854, 5000] |
| C2, `from_dense`, b = 1, k = 18 | Bλ | 5.10e1 [3.01e1, 8.34e1] | 6.10e4 [3.64e4, 1.06e5] | 5.80e9 [4.23e9, 1.13e10] | 8 [5, 11] | 217 [159, 319] | 5000 |
| C2, `from_dense`, b = 1, k = 18 | δ | 6.87e2 [1.17e2, 5.12e3] | 6.86e5 [1.16e5, 5.12e6] | 6.86e8 [1.16e8, 5.12e9] | 8 [5, 14] | 130 [62, 286] | 3449 [1866, 5000] |
| C2's limit, b = 1 | Bλ | 5.10e1 [3.01e1, 8.36e1] | 6.39e4 [3.55e4, 1.19e5] | 6.41e9 [4.36e9, 1.26e10] | 8 [5, 11] | 217 [164, 323] | 5000 |
| C2's limit, b = 1 | δ | 6.87e2 [1.17e2, 5.12e3] | 6.86e5 [1.16e5, 5.12e6] | 6.86e8 [1.16e8, 5.12e9] | 8 [5, 14] | 131 [63, 293] | 3402 [1858, 5000] |
| C2, `peel`, b = 3, k = 4, p = 4 | Bλ | 1.26e2 [4.98e1, 2.70e2] | 1.24e7 [3.36e6, 2.53e7] | 3.84e12 [1.09e12, 6.58e12] | 13 [10, 15] | 2584 [1435, 3681] | 5000 |
| C2, `peel`, b = 3, k = 4, p = 4 | δ | 4.33e2 [1.20e2, 4.44e3] | 4.29e5 [1.19e5, 4.44e6] | 4.28e8 [1.19e8, 4.44e9] | 8 [5, 14] | 129 [62, 292] | 3398 [1834, 5000] |
| C2, `from_dense`, b = 3, k = 4 | Bλ | 4.87e1 [2.54e1, 8.41e1] | 9.11e4 [3.81e4, 2.53e5] | 1.64e10 [5.07e9, 5.33e10] | 7 [7, 9] | 243 [169, 327] | 5000 |
| C2, `from_dense`, b = 3, k = 4 | δ | 4.29e2 [1.19e2, 4.44e3] | 4.28e5 [1.19e5, 4.44e6] | 4.28e8 [1.19e8, 4.44e9] | 8 [5, 14] | 128 [62, 290] | 3428 [1837, 5000] |
| C2's limit, b = 3 | Bλ | 4.78e1 [2.50e1, 7.89e1] | 6.09e4 [2.55e4, 1.18e5] | 3.05e9 [7.42e8, 8.56e9] | 7 [7, 8] | 215 [150, 299] | 5000 |
| C2's limit, b = 3 | δ | 4.29e2 [1.19e2, 4.44e3] | 4.28e5 [1.19e5, 4.44e6] | 4.28e8 [1.19e8, 4.44e9] | 8 [5, 14] | 125 [60, 278] | 3415 [1822, 5000] |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | Bλ | 3.33e1 [7.40e0, 1.46e2] | 4.29e4 [5.01e3, 4.19e5] | 2.28e9 [1.72e8, 2.66e10] | 6 [3, 11] | 177 [60, 613] | 5000 |
| C2's limit, b = 3, scaled to ‖Kᵢ‖ | δ | 5.70e1 [1.45e1, 2.71e2] | 5.60e4 [1.41e4, 2.70e5] | 5.59e7 [1.41e7, 2.70e8] | 7 [4, 12] | 118 [58, 252] | 3264 [1693, 5000] |
| C3, `peel`, k = 18, p = 18 | Bλ | 1.98e0 [1.14e0, 4.25e0] | 1.45e4 [7.85e2, 1.92e5] | 4.98e9 [2.73e8, 7.42e10] | 2 [1, 3] | 209 [51, 795] | 5000 |
| C3, `peel`, k = 18, p = 18 | δ | 1.90e0 [1.14e0, 3.59e0] | 5.51e2 [1.22e2, 2.43e3] | 4.61e5 [9.83e4, 2.21e6] | 2 [1, 3] | 51 [24, 109] | 1604 [707, 3731] |
| C3, `from_dense`, k = 18 | Bλ | 1.23e0 [1.03e0, 1.60e0] | 2.33e2 [2.29e1, 3.02e3] | 4.23e7 [1.70e6, 1.13e9] | 1 [1, 2] | 22 [8, 65] | 3308 [1464, 5000] |
| C3, `from_dense`, k = 18 | δ | 1.23e0 [1.03e0, 1.60e0] | 8.76e1 [1.95e1, 4.22e2] | 8.14e4 [1.72e4, 4.04e5] | 1 [1, 2] | 23 [10, 54] | 821 [362, 1886] |
| Nyström, b = 1, 500 columns | Bλ | 5.13e1 [3.01e1, 8.47e1] | 7.84e4 [4.53e4, 1.58e5] | 1.49e10 [9.18e9, 3.71e10] | 8 [5, 11] | 243 [184, 377] | 5000 |
| Nyström, b = 1, 500 columns | δ | 6.87e2 [1.17e2, 5.12e3] | 6.86e5 [1.16e5, 5.12e6] | 6.86e8 [1.16e8, 5.12e9] | 8 [5, 14] | 130 [64, 274] | 3429 [1825, 5000] |
| Nyström, b = 3, 166 columns | Bλ | 5.06e1 [2.70e1, 8.28e1] | 2.06e5 [1.02e5, 3.81e5] | 5.43e10 [1.85e10, 1.23e11] | 7 [7, 8] | 402 [258, 529] | 5000 |
| Nyström, b = 3, 166 columns | δ | 4.29e2 [1.19e2, 4.44e3] | 4.28e5 [1.19e5, 4.44e6] | 4.28e8 [1.19e8, 4.44e9] | 8 [5, 14] | 129 [63, 287] | 3445 [1874, 5000] |
| Nyström of Kᵢ, 500 columns | Bλ | 1.06e0 [1.01e0, 1.17e0] | 9.10e0 [3.06e0, 3.49e1] | 4.29e3 [8.30e2, 2.73e4] | 1 | 6 [3, 13] | 159 [70, 404] |
| Nyström of Kᵢ, 500 columns | δ | 1.06e0 [1.01e0, 1.17e0] | 5.62e1 [1.00e1, 3.28e2] | 5.61e4 [9.95e3, 3.28e5] | 1 | 18 [7, 49] | 708 [291, 1771] |

### The gate's κ bar

C2 by `peel` at b = 1, within the budget, both arms with the same rule for P's shift. The gate asks for at least 10.

| run | s | shift of P | κ(C1)/κ(C2), λ = 1e-2 | κ(C1)/κ(C2), λ = 1e-5 | κ(C1)/κ(C2), λ = 1e-8 |
| --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | Bλ | 6.90e-1 [3.60e-1, 1.41e0] | 1.83e-1 [1.15e-1, 3.23e-1] | 9.24e-4 [3.36e-4, 1.88e-3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | Bλ | 7.17e-1 [3.56e-1, 1.40e0] | 2.04e-2 [5.15e-3, 4.25e-2] | 4.29e-5 [1.18e-5, 9.89e-5] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | Bλ | 6.58e-1 [2.33e-1, 1.37e0] | 6.48e-2 [1.55e-2, 2.09e-1] | 9.85e-5 [2.52e-5, 2.41e-4] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | Bλ | 6.83e-1 [3.60e-1, 1.42e0] | 1.60e-1 [8.10e-2, 3.62e-1] | 4.01e-4 [1.36e-4, 6.44e-4] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | Bλ | 7.25e-1 [3.57e-1, 1.45e0] | 2.48e-2 [7.76e-3, 4.01e-2] | 1.35e-5 [2.56e-6, 4.27e-5] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | Bλ | 6.60e-1 [2.30e-1, 1.40e0] | 6.21e-2 [2.13e-2, 1.10e-1] | 1.88e-5 [5.94e-6, 4.88e-5] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | δ | 8.31e-1 [7.58e-1, 9.01e-1] | 8.88e-1 [8.25e-1, 9.74e-1] | 8.88e-1 [8.25e-1, 9.74e-1] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | δ | 6.63e-1 [2.32e-1, 1.03e0] | 6.63e-1 [2.32e-1, 1.03e0] | 6.63e-1 [2.32e-1, 1.03e0] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | δ | 6.22e-1 [1.86e-1, 1.02e0] | 6.22e-1 [1.86e-1, 1.02e0] | 6.22e-1 [1.86e-1, 1.02e0] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | δ | 8.32e-1 [7.55e-1, 9.04e-1] | 8.91e-1 [8.28e-1, 9.76e-1] | 8.92e-1 [8.28e-1, 9.76e-1] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | δ | 6.65e-1 [2.35e-1, 1.03e0] | 6.65e-1 [2.35e-1, 1.03e0] | 6.65e-1 [2.35e-1, 1.03e0] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | δ | 6.26e-1 [1.90e-1, 1.02e0] | 6.26e-1 [1.90e-1, 1.02e0] | 6.26e-1 [1.90e-1, 1.02e0] |

### C1 against the other arms

C1 always with P's shift Bλ, its better one on average; the arm with the shift given. δ = ‖Kᵢ − K̂‖₂ is the error of the arm's approximation.

| run | s | arm | shift of P | δ/λ₁ | κ(C1)/κ(arm), λ = 1e-2 | κ(C1)/κ(arm), λ = 1e-5 | κ(C1)/κ(arm), λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C2, `peel`, b = 1 | Bλ | 9.06e-1 [3.65e-1, 2.31e0] | 6.90e-1 [3.60e-1, 1.41e0] | 1.83e-1 [1.15e-1, 3.23e-1] | 9.24e-4 [3.36e-4, 1.88e-3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C2, `peel`, b = 1 | Bλ | 2.38e0 [6.56e-1, 7.71e0] | 7.17e-1 [3.56e-1, 1.40e0] | 2.04e-2 [5.15e-3, 4.25e-2] | 4.29e-5 [1.18e-5, 9.89e-5] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C2, `peel`, b = 1 | Bλ | 2.28e0 [6.35e-1, 6.89e0] | 6.58e-1 [2.33e-1, 1.37e0] | 6.48e-2 [1.55e-2, 2.09e-1] | 9.85e-5 [2.52e-5, 2.41e-4] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C2, `peel`, b = 1 | Bλ | 8.96e-1 [3.64e-1, 2.32e0] | 6.83e-1 [3.60e-1, 1.42e0] | 1.60e-1 [8.10e-2, 3.62e-1] | 4.01e-4 [1.36e-4, 6.44e-4] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C2, `peel`, b = 1 | Bλ | 2.38e0 [6.55e-1, 7.70e0] | 7.25e-1 [3.57e-1, 1.45e0] | 2.48e-2 [7.76e-3, 4.01e-2] | 1.35e-5 [2.56e-6, 4.27e-5] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C2, `peel`, b = 1 | Bλ | 2.27e0 [6.34e-1, 6.89e0] | 6.60e-1 [2.30e-1, 1.40e0] | 6.21e-2 [2.13e-2, 1.10e-1] | 1.88e-5 [5.94e-6, 4.88e-5] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C2's limit, b = 1 | Bλ | 9.06e-1 [3.65e-1, 2.31e0] | 6.90e-1 [3.60e-1, 1.41e0] | 1.95e-1 [1.21e-1, 3.28e-1] | 9.94e-3 [5.29e-3, 1.27e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C2's limit, b = 1 | Bλ | 2.38e0 [6.56e-1, 7.71e0] | 7.21e-1 [3.63e-1, 1.40e0] | 3.65e-2 [1.77e-2, 5.46e-2] | 1.43e-2 [5.84e-3, 3.26e-2] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C2's limit, b = 1 | Bλ | 2.28e0 [6.35e-1, 6.89e0] | 6.58e-1 [2.32e-1, 1.36e0] | 1.55e-1 [7.89e-2, 2.86e-1] | 3.96e-2 [1.08e-2, 1.14e-1] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C2's limit, b = 1 | Bλ | 8.96e-1 [3.64e-1, 2.32e0] | 6.85e-1 [3.60e-1, 1.42e0] | 2.17e-1 [1.10e-1, 3.90e-1] | 1.59e-3 [9.07e-4, 2.31e-3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C2's limit, b = 1 | Bλ | 2.38e0 [6.55e-1, 7.70e0] | 7.29e-1 [3.66e-1, 1.44e0] | 4.43e-2 [1.88e-2, 7.55e-2] | 7.70e-5 [2.39e-5, 1.88e-4] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C2's limit, b = 1 | Bλ | 2.27e0 [6.34e-1, 6.89e0] | 6.66e-1 [2.32e-1, 1.39e0] | 1.84e-1 [8.29e-2, 3.31e-1] | 1.68e-4 [5.81e-5, 4.25e-4] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C2's limit, b = 3 | Bλ | 7.08e-1 [2.94e-1, 1.45e0] | 8.49e-1 [7.71e-1, 9.54e-1] | 4.44e-1 [3.24e-1, 5.99e-1] | 3.84e-2 [2.20e-2, 8.07e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C2's limit, b = 3 | Bλ | 1.41e0 [1.59e-1, 1.01e1] | 8.07e-1 [5.07e-1, 1.49e0] | 4.43e-2 [2.73e-2, 5.44e-2] | 4.47e-2 [2.96e-2, 9.84e-2] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C2's limit, b = 3 | Bλ | 1.33e0 [1.46e-1, 9.61e0] | 7.11e-1 [5.53e-1, 1.24e0] | 1.91e-1 [1.46e-1, 2.30e-1] | 1.56e-1 [7.08e-2, 3.60e-1] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C2's limit, b = 3 | Bλ | 7.04e-1 [2.94e-1, 1.41e0] | 8.48e-1 [7.70e-1, 9.50e-1] | 4.60e-1 [3.73e-1, 6.81e-1] | 3.73e-3 [2.06e-3, 6.51e-3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C2's limit, b = 3 | Bλ | 1.42e0 [1.61e-1, 1.00e1] | 8.18e-1 [5.08e-1, 1.49e0] | 4.84e-2 [3.15e-2, 7.84e-2] | 1.63e-4 [1.37e-4, 2.57e-4] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C2's limit, b = 3 | Bλ | 1.33e0 [1.51e-1, 9.55e0] | 7.11e-1 [5.50e-1, 1.23e0] | 1.93e-1 [1.21e-1, 2.91e-1] | 3.53e-4 [2.29e-4, 6.40e-4] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C2's limit, b = 3, scaled | Bλ | 2.00e-1 [1.51e-1, 3.08e-1] | 8.55e-1 [5.74e-1, 1.17e0] | 4.96e-1 [3.22e-1, 1.10e0] | 3.88e-2 [2.35e-2, 7.62e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C2's limit, b = 3, scaled | Bλ | 2.20e-2 [1.90e-2, 2.77e-2] | 1.29e0 [3.01e-1, 6.58e0] | 6.10e-2 [2.09e-2, 2.21e-1] | 4.54e-2 [3.03e-2, 9.62e-2] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C2's limit, b = 3, scaled | Bλ | 4.84e-2 [3.21e-2, 6.09e-2] | 1.02e0 [3.54e-1, 4.15e0] | 2.41e-1 [1.07e-1, 6.29e-1] | 1.64e-1 [8.56e-2, 3.41e-1] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C2's limit, b = 3, scaled | Bλ | 2.00e-1 [1.52e-1, 3.08e-1] | 8.53e-1 [5.74e-1, 1.18e0] | 5.06e-1 [1.90e-1, 1.37e0] | 3.82e-3 [2.18e-3, 6.31e-3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C2's limit, b = 3, scaled | Bλ | 2.23e-2 [1.96e-2, 2.74e-2] | 1.31e0 [3.02e-1, 6.77e0] | 7.39e-2 [9.80e-3, 5.25e-1] | 2.22e-4 [8.86e-5, 5.90e-4] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C2's limit, b = 3, scaled | Bλ | 4.92e-2 [3.31e-2, 6.17e-2] | 1.02e0 [3.66e-1, 4.15e0] | 2.74e-1 [3.41e-2, 1.48e0] | 4.71e-4 [7.64e-5, 2.76e-3] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C3, `peel` | Bλ | 2.87e-4 [2.30e-4, 3.65e-4] | 7.93e0 [4.70e0, 1.25e1] | 8.44e0 [2.44e0, 4.51e1] | 6.58e-3 [1.08e-3, 4.19e-2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C3, `peel` | Bλ | 9.65e-5 [8.94e-5, 9.93e-5] | 2.02e1 [1.16e1, 3.32e1] | 1.43e0 [2.04e-1, 1.39e1] | 4.00e-4 [3.33e-5, 5.04e-3] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C3, `peel` | Bλ | 1.36e-4 [1.07e-4, 1.81e-4] | 2.39e1 [1.70e1, 2.89e1] | 3.95e0 [5.70e-1, 2.28e1] | 8.85e-4 [9.24e-5, 6.44e-3] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C3, `peel` | Bλ | 9.65e-4 [6.95e-4, 1.32e-3] | 7.77e0 [4.70e0, 1.23e1] | 2.03e0 [3.36e-1, 1.18e1] | 3.03e-3 [9.10e-4, 9.76e-3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C3, `peel` | Bλ | 2.60e-4 [2.23e-4, 3.12e-4] | 1.39e1 [4.89e0, 3.15e1] | 5.24e-1 [4.09e-2, 6.07e0] | 2.01e-4 [2.66e-5, 1.51e-3] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C3, `peel` | Bλ | 3.70e-4 [2.75e-4, 5.01e-4] | 1.72e1 [1.26e1, 2.70e1] | 8.09e-1 [7.43e-2, 9.46e0] | 2.16e-4 [2.74e-5, 1.74e-3] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C3, `peel` | δ | 2.87e-4 [2.30e-4, 3.65e-4] | 7.93e0 [4.70e0, 1.25e1] | 1.53e1 [6.25e0, 6.35e1] | 7.71e-1 [3.25e-1, 2.58e0] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C3, `peel` | δ | 9.65e-5 [8.94e-5, 9.93e-5] | 2.02e1 [1.16e1, 3.32e1] | 1.60e1 [6.84e0, 5.19e1] | 9.78e-1 [4.18e-1, 2.83e0] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C3, `peel` | δ | 1.36e-4 [1.07e-4, 1.81e-4] | 2.39e1 [1.70e1, 2.89e1] | 2.87e1 [1.17e1, 6.69e1] | 1.41e0 [6.95e-1, 2.69e0] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C3, `peel` | δ | 9.65e-4 [6.95e-4, 1.32e-3] | 7.77e0 [4.70e0, 1.23e1] | 7.17e0 [2.15e0, 2.85e1] | 2.36e0 [1.16e0, 5.82e0] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C3, `peel` | δ | 2.60e-4 [2.23e-4, 3.12e-4] | 1.45e1 [5.68e0, 3.15e1] | 1.53e1 [3.90e0, 5.99e1] | 2.48e0 [1.23e0, 5.39e0] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C3, `peel` | δ | 3.70e-4 [2.75e-4, 5.01e-4] | 1.79e1 [1.49e1, 2.70e1] | 2.13e1 [5.87e0, 6.09e1] | 2.33e0 [9.21e-1, 4.83e0] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | C3, `from_dense` | δ | 6.94e-5 [5.75e-5, 9.02e-5] | 8.05e0 [4.73e0, 1.27e1] | 4.83e1 [2.06e1, 1.62e2] | 3.33e0 [1.55e0, 1.04e1] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | C3, `from_dense` | δ | 2.29e-5 [2.04e-5, 2.49e-5] | 2.61e1 [2.04e1, 3.48e1] | 6.94e1 [2.75e1, 2.11e2] | 4.33e0 [1.67e0, 1.19e1] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | C3, `from_dense` | δ | 3.10e-5 [2.44e-5, 3.89e-5] | 2.98e1 [1.85e1, 3.93e1] | 1.32e2 [5.24e1, 2.99e2] | 6.48e0 [3.12e0, 1.20e1] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | C3, `from_dense` | δ | 1.77e-4 [1.30e-4, 2.44e-4] | 8.21e0 [4.80e0, 1.29e1] | 3.95e1 [1.81e1, 1.31e2] | 1.36e1 [5.92e0, 2.99e1] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | C3, `from_dense` | δ | 4.85e-5 [4.55e-5, 5.30e-5] | 2.40e1 [1.57e1, 3.56e1] | 9.47e1 [2.59e1, 3.94e2] | 1.41e1 [7.61e0, 3.27e1] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | C3, `from_dense` | δ | 6.93e-5 [5.39e-5, 8.76e-5] | 2.77e1 [1.82e1, 3.35e1] | 1.34e2 [3.38e1, 3.82e2] | 1.32e1 [5.04e0, 2.76e1] |
| `poisson_fno_n129_s64_p0_1794397601` | 32 | Nyström of Kᵢ | Bλ | 2.32e-5 [1.00e-5, 5.65e-5] | 8.09e0 [4.75e0, 1.27e1] | 1.37e2 [5.42e1, 4.04e2] | 6.49e1 [1.59e1, 4.85e2] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 32 | Nyström of Kᵢ | Bλ | 8.25e-6 [7.56e-6, 8.96e-6] | 2.93e1 [2.52e1, 3.55e1] | 6.31e2 [3.41e2, 1.22e3] | 7.10e1 [2.53e1, 1.99e2] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 32 | Nyström of Kᵢ | Bλ | 3.43e-5 [2.81e-5, 4.68e-5] | 3.14e1 [1.88e1, 4.35e1] | 6.00e2 [3.26e2, 9.07e2] | 5.35e1 [2.38e1, 1.12e2] |
| `poisson_fno_n129_s64_p0_1794397601` | 64 | Nyström of Kᵢ | Bλ | 2.70e-5 [9.35e-6, 6.34e-5] | 8.32e0 [4.83e0, 1.31e1] | 2.35e2 [1.33e2, 6.69e2] | 6.21e2 [1.90e2, 3.24e3] |
| `poisson_fno_n129_s64_p0_gn_1794402852` | 64 | Nyström of Kᵢ | Bλ | 1.04e-5 [8.94e-6, 1.16e-5] | 3.01e1 [2.62e1, 3.69e1] | 1.70e3 [6.14e2, 4.12e3] | 4.74e2 [2.13e2, 1.03e3] |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 64 | Nyström of Kᵢ | Bλ | 4.93e-5 [3.99e-5, 6.11e-5] | 3.20e1 [1.88e1, 4.57e1] | 1.29e3 [4.09e2, 2.43e3] | 2.51e2 [7.46e1, 5.73e2] |

### κ of the 4-sample matrix: `poisson_fno_n129_s64_p0_1794397601`, s = 32

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | | 1.48e2 | 1.47e5 | 1.47e8 | 6 | 107 | 3469 |
| C1 | Bλ | 2.78e2 | 2.02e4 | 3.09e5 | 12 | 135 | 510 |
| C1 | δ | 1.23e2 | 1.09e5 | 1.09e8 | 6 | 105 | 3234 |
| C2, `peel` of K₀ | Bλ | 2.93e2 | 3.43e4 | 1.89e8 | 15 | 219 | 5000 |
| C2, `peel` of K₀ | δ | 1.20e2 | 7.46e4 | 7.46e7 | 6 | 106 | 3243 |
| C2's limit, the mean kernel | Bλ | 1.93e2 | 5.13e3 | 4.69e4 | 13 | 101 | 448 |
| C2's limit, the mean kernel | δ | 1.24e2 | 1.07e5 | 1.07e8 | 6 | 108 | 3273 |
| C3's limit, each Kᵢ | Bλ | 7.45e1 | 9.60e2 | 2.52e3 | 9 | 46 | 97 |
| C3's limit, each Kᵢ | δ | 1.02e2 | 9.47e4 | 9.47e7 | 6 | 105 | 3262 |
| Nyström of the whole matrix, 500 columns (1250 products) | Bλ | 1.03e0 | 7.15e0 | 3.67e3 | 1 | 6 | 147 |
| Nyström of the whole matrix, 500 columns (1250 products) | δ | 1.03e0 | 4.38e1 | 4.38e4 | 1 | 17 | 613 |
| Nyström of the whole matrix, 200 columns (500 products) | Bλ | 1.17e0 | 2.72e1 | 2.22e4 | 1 | 12 | 356 |
| Nyström of the whole matrix, 200 columns (500 products) | δ | 1.17e0 | 3.89e2 | 3.89e5 | 1 | 47 | 1436 |

### κ of the 4-sample matrix: `poisson_fno_n129_s64_p0_gn_1794402852`, s = 32

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | | 1.49e4 | 1.49e7 | 1.49e10 | 18 | 474 | 5000 |
| C1 | Bλ | 3.17e4 | 5.03e6 | 1.60e7 | 94 | 1050 | 2659 |
| C1 | δ | 1.13e4 | 1.12e7 | 1.12e10 | 18 | 443 | 5000 |
| C2, `peel` of K₀ | Bλ | 2.87e4 | 3.64e7 | 1.28e11 | 111 | 5000 | 5000 |
| C2, `peel` of K₀ | δ | 8.56e3 | 7.46e6 | 7.46e9 | 18 | 437 | 5000 |
| C2's limit, the mean kernel | Bλ | 1.25e4 | 2.14e5 | 7.02e5 | 85 | 584 | 1915 |
| C2's limit, the mean kernel | δ | 1.12e4 | 1.12e7 | 1.12e10 | 18 | 458 | 5000 |
| C3's limit, each Kᵢ | Bλ | 1.86e3 | 1.47e4 | 4.03e4 | 52 | 209 | 406 |
| C3's limit, each Kᵢ | δ | 8.30e3 | 8.30e6 | 8.30e9 | 18 | 434 | 5000 |
| Nyström of the whole matrix, 500 columns (1250 products) | Bλ | 1.22e0 | 4.95e1 | 4.68e4 | 2 | 18 | 585 |
| Nyström of the whole matrix, 500 columns (1250 products) | δ | 1.22e0 | 5.78e2 | 5.78e5 | 2 | 70 | 2232 |
| Nyström of the whole matrix, 200 columns (500 products) | Bλ | 1.75e0 | 2.66e2 | 2.63e5 | 2 | 42 | 1309 |
| Nyström of the whole matrix, 200 columns (500 products) | δ | 4.25e0 | 4.22e3 | 4.22e6 | 4 | 165 | 5000 |

### κ of the 4-sample matrix: `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230`, s = 32

| preconditioner | shift of P | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | | 7.97e3 | 7.97e6 | 7.97e9 | 17 | 418 | 5000 |
| C1 | Bλ | 1.87e4 | 1.85e6 | 5.41e6 | 76 | 986 | 2709 |
| C1 | δ | 5.99e3 | 5.98e6 | 5.98e9 | 17 | 411 | 5000 |
| C2, `peel` of K₀ | Bλ | 1.53e4 | 1.58e7 | 6.94e10 | 89 | 3335 | 5000 |
| C2, `peel` of K₀ | δ | 4.33e3 | 3.99e6 | 3.99e9 | 17 | 399 | 5000 |
| C2's limit, the mean kernel | Bλ | 5.92e3 | 1.09e5 | 3.94e5 | 65 | 415 | 1382 |
| C2's limit, the mean kernel | δ | 5.97e3 | 5.95e6 | 5.95e9 | 17 | 408 | 5000 |
| C3's limit, each Kᵢ | Bλ | 9.39e2 | 8.28e3 | 2.17e4 | 39 | 157 | 309 |
| C3's limit, each Kᵢ | δ | 4.47e3 | 4.47e6 | 4.47e9 | 17 | 401 | 5000 |
| Nyström of the whole matrix, 500 columns (1250 products) | Bλ | 1.40e0 | 8.04e1 | 7.72e4 | 2 | 23 | 757 |
| Nyström of the whole matrix, 500 columns (1250 products) | δ | 1.64e0 | 1.41e3 | 1.41e6 | 2 | 106 | 3320 |
| Nyström of the whole matrix, 200 columns (500 products) | Bλ | 1.99e0 | 3.73e2 | 3.69e5 | 3 | 48 | 1598 |
| Nyström of the whole matrix, 200 columns (500 products) | δ | 7.23e0 | 7.23e3 | 7.23e6 | 5 | 198 | 5000 |
