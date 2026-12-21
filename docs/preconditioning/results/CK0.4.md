# CK0.4 Nyström columns against the batch: results

2026-12-18, `ntk_study` (`examples/predict/ntk_study/`) on an Apple M2 Pro (16 GB, macOS
26.6.2), Burn 0.23.0-pre.2 on Flex for the gradients, LAPACK (Accelerate) in f64 for the
rest, release build. Plan, definitions and the rule: `docs/preconditioning/tasks/CK0.4.md`.
Proposal: `docs/design/ntk-preconditioning.md` (draft 0.2), §1.1 (HC2), §5, §10.

## Verdict

| Question | Answer |
| --- | --- |
| By the plan's rule (fixed in 2768263, before any measurement): does C4 with ℓ ≤ 200 still serve as B grows? | **serves in part**: at λ = 1e-2 on all three runs, not at λ = 1e-5 or 1e-8 |
| The same rule on the counts without rounding (a diagnostic added after the rule, not deciding it) | **does not serve**: at λ = 1e-2 the Adam run then needs no preconditioner and GN-D misses condition 2 by 0.51 against 0.5; λ = 1e-5 and 1e-8 fail as before |

"In part" is, by the plan, put to the author: whether C4 joins D3's arms and K1 starts is the
open question of this task's PR. The roadmap's rule decides only the two clean outcomes.

## What was measured

The batch matrix [Kᵢⱼ] + cI, i, j < B, of the first B = 4, 8, 16 samples of Phase 7's subset 0
(nested, CK0.3's 4 first), at s = 32 (n = 1,024 points per sample, so up to 16,384 rows), from
CK0.3's three runs: Adam (`…_1794397601`), GN200-D (`…_gn_1794402852`) and GN-D
(`…_N100_sub0_gn_1794396230`). c = Bλ, the system a step on those B samples solves, scaled by B.
Arms: no preconditioner; C1, the exact mean sine diagonal; C4, Nyström of the whole matrix from
ℓ ∈ {50, 100, 200, 400, 800} uniform columns, 3 draws for ℓ ≤ 200 and one above. P's shift is c.
CG stops at ‖b − (K + cI)y‖₂ ≤ 1e-2‖b‖₂, cap 1,000, on the run's own Gauss–Newton residual at its
final weights; beside it on white noise and on K times white noise ("smooth"). κ by Lanczos.
Every count on the residual also without rounding: CG with each residual reorthogonalised
against all before it.

**Checks.** The rebuilt blocks of samples 0–3 equal CK0.3's bit for bit (10 of 10 files, Adam
run; by `cmp`, not logged), so CK0.3's blocks were reused. κ at B = 4 with CK0.3's shift 100λ and C4 at 200 columns, by
this task's code path, equals CK0.3's printed values to at most 2.3e-5 relative, on all 27
(3 runs × 3 λ × none, C1, C4) (the table "Check against CK0.3"). The reorthogonalised count
on the Adam run at B = 4, λ = 1e-5 (none 115, C1 180, C4 at ℓ = 200 52–54) agrees with an
independent NumPy CG of the code review (115, 180, about 55).

## Findings

1. **C4 holds its quality as B grows; it is λ, not B, that defeats it.** With ℓ fixed while n
   grows fourfold, κ under C4 hardly moves: at ℓ = 200, λ = 1e-5, from B = 4 to 16 it goes
   5.2e2 → 8.3e2 (Adam), 6.9e3 → 7.3e3 (GN200-D), 9.2e3 → 9.7e3 (GN-D), and its CG count on the
   residual (geometric mean over the draws) 56 → 68, 213 → 236, 234 → 270. The worst draw,
   extrapolated to B = 100 as the rule does, gives 88, 263 and 311.
   C1's κ grows 15–130× over the same range (1.4e5 → 2.1e6, 1.1e7 → 5.6e8, 3.8e6 → 5.0e8),
   none's not at all. So where C4 serves at B = 4 it serves at 16, and where it fails it fails
   already at B = 4: the question the task was set ("does ℓ ≤ 200 still serve as B grows")
   has the answer yes, and the verdict is decided by the damping.
2. **At λ = 1e-2 C4 serves every run** with 50 to 200 columns: plain CG's 22–83 iterations
   become 3–21, and κ falls 370 to 60,000-fold below C1's. On the Adam run only ℓ = 50 meets
   condition 2, because its plain count (22–24) is so small that the construction ((1 + 1/B)ℓ/2
   products over 10 steps: 2.6–3.1 at ℓ = 50, 10–12.5 at ℓ = 200) is a large part of t.
3. **At λ = 1e-5 C4 serves the Adam run (ℓ = 100, 200), not the GN runs.** On those it already
   needs 213–252 iterations at ℓ = 200 and B ≤ 8, above the 150 of condition 3, while beating the
   rival by 3–4× (condition 2 holds). The column count that would serve is beyond the
   rule: ℓ = 800 serves GN200-D (109 at B = 100), and nothing measured serves GN-D (164 at ℓ = 800).
4. **At λ = 1e-8 no arm solves the system within 1,000 iterations** on the GN runs at
   B ≥ 8, C4 at ℓ = 800 included; on the Adam run only C4 at ℓ = 800 converges at every B (320–597). At ℓ ≤ 200 C4's κ is
   never 10× below C1's, and at ℓ = 50 and 100 it is above it (up to 7.6× on the Adam run): C1
   gains at this λ. This is the case of D5's μ = 0.
5. **Much of plain CG's count is round-off, and mostly the rivals'.** Without rounding, plain CG
   with no preconditioner at λ = 1e-5 takes 115–134 iterations on the Adam run instead of
   392–493, and 238–301 on the GN runs instead of the cap; C4's counts barely change (56 → 53 at
   ℓ = 200, Adam). So C4's advantage at λ = 1e-5 is in part that its short Krylov space loses less
   orthogonality. The training step's CG (`optim/gauss_newton/cg`) does not reorthogonalise, so
   the plain counts are what K1 would see, but a reorthogonalising rival would be cheaper than
   the rule's.
6. **P's shift matters to C1, hardly to C4.** The best half-decade shift, in hindsight, cuts C1's
   counts 5–11× at λ = 1e-2 on the GN runs (GN200-D: 387 → 72 at 3e4·c at B = 4; 1000, the cap,
   → 91 at B = 16); C4's by at most 20%, at
   c' = 3c to 300c. At λ = 1e-2 and 1e-5 C4 at shift c still beats the best-shifted C1 (λ = 1e-2,
   GN runs: 8–9 against 66–91); at 1e-8 on the Adam run at B = 4 the best-shifted C1 converges
   (651) and C4 at ℓ = 200 does not.
7. **The residual behaves as white noise, not as a smooth right-hand side.** At ℓ = 200 and λ = 1e-5
   C4's counts on the residual are within 15% of its counts on white noise ( 56, 213, 234 against 60,
   240, 273), and every other arm's are between half and twice its white-noise counts (at ℓ = 800 C4's
   are up to 38% below). On K times white noise no preconditioner is needed (2–5 iterations at
   every λ): C1 always costs more, and C4 at λ ≤ 1e-5 too; at λ = 1e-2 it saves up to three at
   large ℓ, and costs more at ℓ = 50 on the GN runs.
   CK0.3's question "where training's residual lies between the two" has this answer at final
   weights: at the white end.
8. **The damping training actually used spans all three columns.** GN200-D's `gn_steps.csv`: λ
   from 1 down to its floor of 1e-8, the median of its 80 steps 1e-5, the last steps at 1e-8;
   GN-D's 25 steps stay at 1.2e-2 and above. Both trained with μ = 1e-4 on top of that damping,
   which puts the effective shift at or above the λ = 1e-5 column for every step (CK0.3's
   limitation); with D5's μ = 0 the 1e-8 column would be reached.

### C1 before and after its correction (Adam run)

The first code review found C1's P⁻¹ applied in a form that loses digits where c is small; C1
was corrected and measured again (the GN runs had no C1 count before). κ is unchanged to 12
digits; the plain counts on the residual:

| B | λ = 1e-2 | λ = 1e-5 | λ = 1e-8 |
| --- | --- | --- | --- |
| 4 | 42 → 44 | 346 → 333 | 771 → 674 |
| 8 | 62 → 61 | 466 → 456 | 1000 → 1000 |
| 16 | 73 → 74 | 1000 → 1000 | not measured → 1000 |

C1 is the rival only where it is cheaper than no preconditioner (Adam, λ = 1e-5 and 1e-8 at B = 4), so the verdict is the same with either.

## For the author: the verdict on K1

**Decided 2026-12-18 (the author): option (c), stop at K0** (reversed 2026-12-21, the author,
D8: the proposal's draft 0.3 reopens the objective). The objective closes at K0 with a
negative result; K1–K3 are not started, and `hmatrix/` stays, shared with the fitted residual
preconditioner. The options as they were put:

The rule's outcome is "serves in part", which the roadmap leaves to the author. The options:

- **(a) K1 with C4 at ℓ ≤ 200**, knowing that it serves only at large damping (λ ≈ 1e-2), which
  GN-D used throughout and GN200-D in its first steps. CK1.2's logs of CG iterations per step
  would show where it stops paying.
- **(b) K1 with C4 at a larger ℓ** (800 served GN200-D at λ = 1e-5): outside the rule, 400
  products per construction at B = 100, and still no arm at λ = 1e-8.
- **(c) Stop at K0** and record the negative result: the hierarchical preconditioner (C2) failed
  CK0.3's gate, and its replacement, D-NGD's Nyström, serves only the easy end of the damping
  range, where plain CG already needs fewer than 85 iterations at s = 32.

The measurement that weighs most is D5's setting: K2 is planned at μ = 0, where findings 4 and 8 place most of
GN200-D's late steps, and where nothing measured here converges. (a) is worth its cost only if
the author expects K2's steps to stay at large damping, as GN-D's did.

## Limitations

- Sixteen samples of a batch of 100: condition 3 extrapolates N over a factor of about 6 by a
  power law fitted to three points. The counts grow slowly, so the extrapolation decides
  only cases already close to 150.
- Final weights only, trained with μ = 1e-4: no staleness, no early steps.
- s = 32 only (D1's testbed is s = 64). CK0.3 found κ and ranks change little between the two.
- About 12% of the points at s = 32 are boundary points, whose kernel is nearly zero; they add
  eigenvalues close to the shift.
- CG stops on the residual norm, not on Martens' criterion of the training step.
- The rule was written knowing CK0.3's B = 4 results with equal parts in every eigenvector, but
  no count on a residual and nothing at B > 4.
- C1 uses the exact mean diagonal, which favours it.

## Reproduce

Stage 3 in `datasets/poisson/`, the three runs and CK0.3's s = 32 kernels are needed. Both
commands resume where they stopped; `batch-kernels` keeps the blocks already in `<out_dir>`
(here CK0.3's, cloned). Here the blocks took about 1.5 h and the measurements about 6 h of
running (`nice -n 10`, `RAYON_NUM_THREADS=4`, other work beside it); B = 16 needs about 2.9 GB (the program's estimate; 2.1 GB of it the matrix).

```sh
R="cargo run --release --features datagen --example ntk_study --"
$R batch-kernels <out_dir> <run_dir> ...
$R nystrom <tables.md> <out_dir>/<run>_s32 ...
```

Output and logs: `runs/2d_poisson_ntk_nystrom/` of the main checkout (git-ignored), with
`logs/measurements_adam_before_c1_fix.tsv`, the Adam run's counts before C1's correction.
The tables below are `nystrom`'s output from this branch's final code, unedited (regenerated
from the stored measurements, byte for byte the same as the run's own). The Adam run's B = 4 and 8
rows of none and C4 were measured by an earlier binary, before a change to the Lanczos stop of
`largest_eigenvalue`, and kept by the resume; the check against CK0.3 above covers B = 4.

## Tables

**By the plan's rule, C4 with ℓ ≤ 200: serves in part: at λ = 1e-2, not at λ = 1e-5, 1e-8.**

The same rule on the counts without rounding, a diagnostic added after the plan: does not serve.

### The rule

The plan's conditions, C4 by its worst draw: 1, κ(C4)/κ(C1) ≤ 0.1 at every B; 2, t(C4)/t(rival) ≤ 0.5 at every B, t the CG iterations on the residual plus the construction's products over 10 steps; 3, both N(C4) ≤ 150 and 2's ratio when extrapolated to B = 100. Only ℓ ≤ 200 counts for the verdict.

| λ | run | ℓ | largest κ(C4)/κ(C1) | largest t(C4)/t(rival) | N(C4) at B = 100 | t(C4)/t(rival) at B = 100 | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 50 | 2.72e-3 | 0.41 | 9 | 0.41 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 100 | 1.43e-3 | 0.51 | 5 | 0.37 | fails 2 |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 200 | 7.62e-4 | 0.70 | 6 | 0.57 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 400 | 4.71e-4 | 1.23 | 5 | 0.91 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 800 | 3.68e-4 | 2.36 | 2 | 1.55 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | 1.34e-4 | 0.29 | 20 | 0.26 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | 4.93e-5 | 0.24 | 13 | 0.20 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | 1.59e-5 | 0.26 | 8 | 0.21 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 400 | 6.43e-6 | 0.38 | 5 | 0.29 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 800 | 3.40e-6 | 0.67 | 3 | 0.49 | fails 2 |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | 3.76e-4 | 0.34 | 21 | 0.30 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | 1.22e-4 | 0.29 | 13 | 0.22 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | 4.65e-5 | 0.29 | 9 | 0.24 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 400 | 1.94e-5 | 0.42 | 6 | 0.33 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 800 | 1.00e-5 | 0.73 | 4 | 0.55 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 50 | 4.19e-2 | 0.44 | 180 | 0.27 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 100 | 1.43e-2 | 0.31 | 131 | 0.20 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 200 | 3.95e-3 | 0.21 | 88 | 0.15 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 400 | 9.89e-4 | 0.16 | 59 | 0.12 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 800 | 2.81e-4 | 0.20 | 30 | 0.10 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | 7.11e-3 | 0.61 | 612 | 0.61 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | 2.39e-3 | 0.40 | 360 | 0.37 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | 6.51e-4 | 0.25 | 263 | 0.27 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 400 | 1.68e-4 | 0.15 | 170 | 0.19 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 800 | 4.36e-5 | 0.11 | 109 | 0.15 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | 2.53e-2 | 0.64 | 615 | 0.62 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | 7.62e-3 | 0.43 | 387 | 0.39 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | 2.53e-3 | 0.28 | 311 | 0.32 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 400 | 7.26e-4 | 0.19 | 238 | 0.26 | fails 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 800 | 1.87e-4 | 0.14 | 164 | 0.20 | fails 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 50 | 7.58e0 | 1.49 | 1000 | 1.00 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 100 | 2.58e0 | 1.49 | 1000 | 1.01 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 200 | 7.07e-1 | 1.50 | 1000 | 1.01 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 400 | 1.71e-1 | 1.05 | 1684 | 1.70 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 800 | 4.32e-2 | 0.64 | 1359 | 1.40 | fails 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | 4.51e0 | 1.00 | 1000 | 1.00 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | 1.52e0 | 1.01 | 1000 | 1.01 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | 4.13e-1 | 1.01 | 1000 | 1.01 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 400 | 1.07e-1 | 1.02 | 1000 | 1.02 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 800 | 2.75e-2 | 1.04 | 1166 | 1.21 | fails 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | 3.62e0 | 1.00 | 1000 | 1.00 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | 1.09e0 | 1.01 | 1000 | 1.01 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | 3.62e-1 | 1.01 | 1000 | 1.01 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 400 | 1.04e-1 | 1.02 | 1000 | 1.02 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 800 | 2.67e-2 | 1.05 | 1000 | 1.04 | fails 2, 3 |

### The rule on counts without rounding

The plan's conditions, C4 by its worst draw: 1, κ(C4)/κ(C1) ≤ 0.1 at every B; 2, t(C4)/t(rival) ≤ 0.5 at every B, t the CG iterations on the residual plus the construction's products over 10 steps; 3, both N(C4) ≤ 150 and 2's ratio when extrapolated to B = 100. Only ℓ ≤ 200 counts for the verdict.

| λ | run | ℓ | largest κ(C4)/κ(C1) | largest t(C4)/t(rival) | N(C4) at B = 100 | t(C4)/t(rival) at B = 100 | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 50 | 2.72e-3 | 0.52 | 9 | 0.60 | needs no preconditioner |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 100 | 1.43e-3 | 0.59 | 5 | 0.53 | needs no preconditioner |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 200 | 7.62e-4 | 0.82 | 6 | 0.83 | needs no preconditioner |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 400 | 4.71e-4 | 1.42 | 5 | 1.32 | needs no preconditioner |
| 1e-2 | `poisson_fno_n129_s64_p0_1794397601` | 800 | 3.68e-4 | 2.74 | 2 | 2.23 | needs no preconditioner |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | 1.34e-4 | 0.55 | 20 | 0.46 | fails 2 |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | 4.93e-5 | 0.46 | 13 | 0.36 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | 1.59e-5 | 0.49 | 8 | 0.37 | serves |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 400 | 6.43e-6 | 0.71 | 5 | 0.51 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_gn_1794402852` | 800 | 3.40e-6 | 1.26 | 3 | 0.88 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | 3.76e-4 | 0.58 | 21 | 0.54 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | 1.22e-4 | 0.51 | 13 | 0.40 | fails 2 |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | 4.65e-5 | 0.51 | 9 | 0.43 | fails 2 |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 400 | 1.94e-5 | 0.74 | 6 | 0.59 | fails 2, 3 |
| 1e-2 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 800 | 1.00e-5 | 1.29 | 4 | 1.00 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 50 | 4.19e-2 | 0.91 | 127 | 0.79 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 100 | 1.43e-2 | 0.76 | 109 | 0.69 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 200 | 3.95e-3 | 0.58 | 86 | 0.59 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 400 | 9.89e-4 | 0.48 | 59 | 0.48 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_1794397601` | 800 | 2.81e-4 | 0.57 | 30 | 0.43 | fails 2 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | 7.11e-3 | 1.11 | 265 | 0.73 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | 2.39e-3 | 0.96 | 245 | 0.68 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | 6.51e-4 | 0.76 | 205 | 0.58 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 400 | 1.68e-4 | 0.54 | 158 | 0.48 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_gn_1794402852` | 800 | 4.36e-5 | 0.43 | 108 | 0.40 | serves |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | 2.53e-2 | 1.16 | 312 | 0.79 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | 7.62e-3 | 1.04 | 274 | 0.70 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | 2.53e-3 | 0.82 | 248 | 0.65 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 400 | 7.26e-4 | 0.61 | 214 | 0.59 | fails 2, 3 |
| 1e-5 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 800 | 1.87e-4 | 0.46 | 159 | 0.50 | fails 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 50 | 7.58e0 | 2.45 | 1224 | 1.10 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 100 | 2.58e0 | 2.29 | 1184 | 1.07 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 200 | 7.07e-1 | 1.98 | 1181 | 1.07 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 400 | 1.71e-1 | 1.52 | 1111 | 1.02 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_1794397601` | 800 | 4.32e-2 | 1.07 | 944 | 0.88 | fails 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 50 | 4.51e0 | 1.37 | 1000 | 0.89 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 100 | 1.52e0 | 1.38 | 1000 | 0.89 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 200 | 4.13e-1 | 1.39 | 1000 | 0.90 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 400 | 1.07e-1 | 1.40 | 1000 | 0.91 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_gn_1794402852` | 800 | 2.75e-2 | 1.04 | 2281 | 2.06 | fails 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 50 | 3.62e0 | 1.26 | 1000 | 0.74 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 100 | 1.09e0 | 1.27 | 1000 | 0.74 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 200 | 3.62e-1 | 1.27 | 1000 | 0.74 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 400 | 1.04e-1 | 1.28 | 1007 | 0.76 | fails 1, 2, 3 |
| 1e-8 | `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | 800 | 2.67e-2 | 1.04 | 1648 | 1.24 | fails 2, 3 |

### CG without rounding

CG iterations on the residual with every residual reorthogonalised against all before it, the count of exact arithmetic; otherwise as the tables below.

| run | preconditioner | B | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | none | 4 | 19 | 115 | 484 |
| `poisson_fno_n129_s64_p0_1794397601` | none | 8 | 19 | 125 | 602 |
| `poisson_fno_n129_s64_p0_1794397601` | none | 16 | 19 | 134 | 689 |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 4 | 36 | 180 | 280 |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 8 | 49 | 224 | 406 |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 16 | 55 | 387 | 662 |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 50 | 4 | 6 | 102 | 680 [674, 684] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 50 | 8 | 7 [6, 7] | 107 [106, 108] | 735 [718, 758] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 50 | 16 | 7 | 111 [111, 112] | 880 [879, 882] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 100 | 4 | 5 [4, 5] | 81 | 635 [633, 637] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 100 | 8 | 5 [4, 5] | 86 [85, 86] | 688 [677, 695] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 100 | 16 | 5 | 91 [89, 92] | 836 [834, 838] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 200 | 4 | 3 | 53 [52, 54] | 542 [540, 545] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 200 | 8 | 3 | 59 [58, 60] | 614 [601, 629] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 200 | 16 | 4 | 65 [64, 66] | 756 [752, 763] |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 400 | 4 | 2 | 30 | 402 |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 400 | 8 | 2 | 35 | 489 |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 400 | 16 | 3 | 40 | 625 |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 800 | 4 | 2 | 16 | 252 |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 800 | 8 | 2 | 18 | 330 |
| `poisson_fno_n129_s64_p0_1794397601` | C4, ℓ = 800 | 16 | 2 | 21 | 446 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | none | 4 | 42 | 238 | 924 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | none | 8 | 44 | 262 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | none | 16 | 45 | 287 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 4 | 161 | 453 | 730 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 8 | 214 | 892 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 16 | 376 | 1000 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 50 | 4 | 19 [19, 20] | 259 [259, 260] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 50 | 8 | 20 [19, 20] | 261 [259, 263] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 50 | 16 | 20 | 260 [258, 262] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 100 | 4 | 13 | 221 [219, 223] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 100 | 8 | 13 [12, 13] | 223 [223, 224] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 100 | 16 | 12 [12, 13] | 230 [227, 233] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 200 | 4 | 8 | 165 [162, 169] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 200 | 8 | 8 [7, 8] | 171 [169, 173] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 200 | 16 | 8 | 183 [182, 184] | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 400 | 4 | 5 | 103 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 400 | 8 | 5 | 117 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 400 | 16 | 5 | 123 | 1000 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 800 | 4 | 3 | 52 | 557 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 800 | 8 | 3 | 63 | 870 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4, ℓ = 800 | 16 | 3 | 71 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | none | 4 | 42 | 243 | 813 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | none | 8 | 43 | 272 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | none | 16 | 43 | 301 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 4 | 157 | 398 | 794 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 8 | 256 | 1000 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 16 | 326 | 1000 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 50 | 4 | 21 [20, 21] | 274 [269, 279] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 50 | 8 | 21 [20, 22] | 286 [281, 290] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 50 | 16 | 21 [20, 21] | 286 [274, 292] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 100 | 4 | 14 [14, 15] | 240 [237, 246] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 100 | 8 | 14 [13, 14] | 245 [242, 250] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 100 | 16 | 13 [13, 14] | 256 [253, 258] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 200 | 4 | 9 | 182 [179, 186] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 200 | 8 | 9 | 195 [194, 196] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 200 | 16 | 9 | 209 [208, 211] | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 400 | 4 | 6 | 119 | 995 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 400 | 8 | 6 | 143 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 400 | 16 | 6 | 152 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 800 | 4 | 4 | 62 | 715 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 800 | 8 | 4 | 81 | 1000 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4, ℓ = 800 | 16 | 4 | 92 | 1000 |

### κ and CG as B grows: `poisson_fno_n129_s64_p0_1794397601`

P's shift is the system's, c = Bλ. CG to ‖b − (K + cI)y‖ ≤ 0.01‖b‖, 1000 the cap; on white noise and on K times it, the counts at the three λ. C4: the geometric mean and the range over 3 column draws, one draw above ℓ = 200.

| preconditioner | B | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, residual, λ = 1e-2 | CG, residual, λ = 1e-5 | CG, residual, λ = 1e-8 | CG, white | CG, smooth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 4 | 3.67e3 | 3.67e6 | 3.67e9 | 22 | 392 | 1000 | 22 / 602 / 1000 | 4 / 4 / 4 |
| none | 8 | 2.90e3 | 2.90e6 | 2.90e9 | 24 | 453 | 1000 | 20 / 584 / 1000 | 5 / 5 / 5 |
| none | 16 | 2.90e3 | 2.90e6 | 2.90e9 | 24 | 493 | 1000 | 20 / 588 / 1000 | 5 / 5 / 5 |
| C1 | 4 | 3.27e3 | 1.42e5 | 7.86e5 | 44 | 333 | 674 | 42 / 406 / 1000 | 9 / 15 / 18 |
| C1 | 8 | 6.63e3 | 4.38e5 | 1.88e6 | 61 | 456 | 1000 | 36 / 547 / 1000 | 8 / 16 / 17 |
| C1 | 16 | 8.14e3 | 2.07e6 | 1.20e7 | 74 | 1000 | 1000 | 43 / 774 / 1000 | 7 / 15 / 16 |
| C4, ℓ = 50 | 4 | 8.37e0 [7.68e0, 8.89e0] | 5.51e3 [5.13e3, 5.96e3] | 5.51e6 [5.12e6, 5.96e6] | 6 | 142 [140, 145] | 1000 | 6 [6, 7] / 162 [157, 166] / 1000 | 3 / 35 [33, 36] / 426 [403, 456] |
| C4, ℓ = 50 | 8 | 8.24e0 [7.06e0, 9.02e0] | 5.41e3 [4.85e3, 5.89e3] | 5.40e6 [4.85e6, 5.89e6] | 7 [6, 7] | 149 [145, 153] | 1000 | 6 [5, 6] / 166 [164, 167] / 1000 | 3 / 39 [38, 41] / 490 [454, 534] |
| C4, ℓ = 50 | 16 | 8.61e0 [7.08e0, 1.03e1] | 5.94e3 [4.98e3, 7.09e3] | 5.94e6 [4.98e6, 7.08e6] | 7 | 152 [145, 159] | 1000 | 5 [5, 6] / 173 [170, 176] / 1000 | 3 [3, 4] / 41 [39, 43] / 537 [507, 562] |
| C4, ℓ = 100 | 4 | 4.37e0 [4.21e0, 4.68e0] | 1.86e3 [1.74e3, 2.03e3] | 1.86e6 [1.73e6, 2.03e6] | 5 [4, 5] | 96 [95, 96] | 1000 | 4 / 105 [102, 108] / 1000 | 2 [2, 3] / 23 [22, 24] / 272 [260, 282] |
| C4, ℓ = 100 | 8 | 4.15e0 [3.87e0, 4.60e0] | 1.96e3 [1.83e3, 2.17e3] | 1.96e6 [1.83e6, 2.17e6] | 5 [4, 5] | 100 [97, 102] | 1000 | 4 / 111 [107, 114] / 1000 | 2 / 25 [24, 26] / 310 [287, 327] |
| C4, ℓ = 100 | 16 | 4.28e0 [3.99e0, 4.49e0] | 2.37e3 [2.26e3, 2.46e3] | 2.36e6 [2.26e6, 2.46e6] | 5 | 107 [103, 110] | 1000 | 4 / 123 [118, 126] / 1000 | 2 / 29 [28, 30] / 373 [349, 391] |
| C4, ℓ = 200 | 4 | 2.26e0 [2.09e0, 2.49e0] | 5.23e2 [4.57e2, 5.61e2] | 5.17e5 [4.53e5, 5.55e5] | 3 | 56 [54, 57] | 1000 | 3 / 60 [59, 62] / 1000 | 1 [1, 2] / 13 [12, 14] / 148 [141, 152] |
| C4, ℓ = 200 | 8 | 2.38e0 [2.33e0, 2.42e0] | 6.54e2 [6.24e2, 6.74e2] | 6.50e5 [6.20e5, 6.69e5] | 3 | 62 [61, 62] | 1000 | 3 / 69 [66, 72] / 1000 | 2 [1, 2] / 16 [15, 16] / 192 [189, 194] |
| C4, ℓ = 200 | 16 | 2.60e0 [2.49e0, 2.69e0] | 8.33e2 [8.19e2, 8.46e2] | 8.28e5 [8.15e5, 8.42e5] | 4 | 68 [67, 69] | 1000 | 3 / 75 [74, 77] / 1000 | 2 / 18 [18, 19] / 242 [236, 252] |
| C4, ℓ = 400 | 4 | 1.54e0 | 1.41e2 | 1.35e5 | 2 | 30 | 681 | 2 / 32 / 1000 | 1 / 7 / 77 |
| C4, ℓ = 400 | 8 | 1.59e0 | 1.88e2 | 1.83e5 | 2 | 35 | 859 | 2 / 38 / 1000 | 1 / 9 / 108 |
| C4, ℓ = 400 | 16 | 1.74e0 | 2.62e2 | 2.57e5 | 3 | 40 | 1000 | 2 / 45 / 1000 | 1 / 11 / 147 |
| C4, ℓ = 800 | 4 | 1.21e0 | 3.99e1 | 3.40e4 | 2 | 16 | 320 | 2 / 17 / 515 | 1 / 3 / 39 |
| C4, ℓ = 800 | 8 | 1.28e0 | 5.30e1 | 4.72e4 | 2 | 18 | 435 | 2 / 20 / 653 | 1 / 4 / 55 |
| C4, ℓ = 800 | 16 | 1.35e0 | 6.94e1 | 6.53e4 | 2 | 21 | 597 | 2 / 23 / 792 | 1 / 5 / 74 |

### κ and CG as B grows: `poisson_fno_n129_s64_p0_gn_1794402852`

P's shift is the system's, c = Bλ. CG to ‖b − (K + cI)y‖ ≤ 0.01‖b‖, 1000 the cap; on white noise and on K times it, the counts at the three λ. C4: the geometric mean and the range over 3 column draws, one draw above ℓ = 200.

| preconditioner | B | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, residual, λ = 1e-2 | CG, residual, λ = 1e-5 | CG, residual, λ = 1e-8 | CG, white | CG, smooth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 4 | 3.73e5 | 3.73e8 | 3.73e11 | 79 | 1000 | 1000 | 80 / 1000 / 1000 | 2 / 2 / 2 |
| none | 8 | 3.07e5 | 3.07e8 | 3.07e11 | 80 | 1000 | 1000 | 74 / 1000 / 1000 | 2 / 2 / 2 |
| none | 16 | 3.23e5 | 3.23e8 | 3.23e11 | 83 | 1000 | 1000 | 73 / 1000 / 1000 | 2 / 2 / 2 |
| C1 | 4 | 6.02e5 | 1.11e7 | 1.75e7 | 387 | 1000 | 1000 | 414 / 1000 / 1000 | 13 / 18 / 16 |
| C1 | 8 | 9.60e5 | 6.25e7 | 1.50e8 | 511 | 1000 | 1000 | 317 / 1000 / 1000 | 9 / 17 / 16 |
| C1 | 16 | 2.20e6 | 5.62e8 | 2.71e9 | 1000 | 1000 | 1000 | 663 / 1000 / 1000 | 8 / 19 / 16 |
| C4, ℓ = 50 | 4 | 6.93e1 [6.37e1, 8.08e1] | 6.70e4 [6.12e4, 7.88e4] | 6.70e7 [6.12e7, 7.88e7] | 19 [19, 20] | 594 [586, 601] | 1000 | 19 / 617 [608, 633] / 1000 | 6 [6, 7] / 79 [75, 86] / 962 [938, 1000] |
| C4, ℓ = 50 | 8 | 7.23e1 [6.76e1, 8.05e1] | 6.92e4 [6.53e4, 7.71e4] | 6.92e7 [6.53e7, 7.71e7] | 20 [19, 20] | 590 [579, 601] | 1000 | 18 [18, 19] / 625 [617, 631] / 1000 | 7 [6, 7] / 84 [80, 88] / 1000 |
| C4, ℓ = 50 | 16 | 7.86e1 [6.62e1, 9.16e1] | 7.61e4 [6.37e4, 8.89e4] | 7.61e7 [6.37e7, 8.89e7] | 20 | 596 [582, 606] | 1000 | 18 [18, 19] / 644 [634, 656] / 1000 | 7 / 87 [84, 91] / 1000 |
| C4, ℓ = 100 | 4 | 2.57e1 [2.22e1, 2.97e1] | 2.30e4 [2.02e4, 2.65e4] | 2.30e7 [2.02e7, 2.65e7] | 13 | 381 [373, 393] | 1000 | 12 [12, 13] / 408 [398, 423] / 1000 | 4 / 52 [50, 54] / 622 [587, 669] |
| C4, ℓ = 100 | 8 | 2.40e1 [2.26e1, 2.59e1] | 2.14e4 [1.99e4, 2.35e4] | 2.14e7 [1.99e7, 2.35e7] | 13 [12, 13] | 370 [366, 377] | 1000 | 11 / 396 [392, 399] / 1000 | 4 / 51 [48, 55] / 673 [628, 730] |
| C4, ℓ = 100 | 16 | 2.40e1 [2.21e1, 2.60e1] | 2.14e4 [2.00e4, 2.32e4] | 2.14e7 [2.00e7, 2.32e7] | 12 [12, 13] | 376 [374, 380] | 1000 | 11 / 407 [398, 414] / 1000 | 4 / 54 [52, 57] / 721 [672, 759] |
| C4, ℓ = 200 | 4 | 9.41e0 [9.14e0, 9.57e0] | 6.91e3 [6.57e3, 7.22e3] | 6.90e6 [6.57e6, 7.22e6] | 8 | 213 [207, 222] | 1000 | 7 [7, 8] / 240 [233, 248] / 1000 | 2 / 28 [27, 29] / 330 [321, 348] |
| C4, ℓ = 200 | 8 | 9.08e0 [8.76e0, 9.24e0] | 6.80e3 [6.57e3, 7.03e3] | 6.80e6 [6.57e6, 7.03e6] | 8 [7, 8] | 221 [220, 222] | 1000 | 7 / 238 [235, 240] / 1000 | 2 / 31 [30, 31] / 375 [347, 391] |
| C4, ℓ = 200 | 16 | 9.54e0 [9.24e0, 1.01e1] | 7.34e3 [7.22e3, 7.57e3] | 7.34e6 [7.22e6, 7.56e6] | 8 | 236 [232, 240] | 1000 | 7 / 257 [255, 260] / 1000 | 2 / 34 [33, 35] / 447 [436, 461] |
| C4, ℓ = 400 | 4 | 3.87e0 | 1.87e3 | 1.86e6 | 5 | 109 | 1000 | 5 / 129 / 1000 | 1 / 15 / 172 |
| C4, ℓ = 400 | 8 | 3.78e0 | 1.93e3 | 1.92e6 | 5 | 125 | 1000 | 4 / 134 / 1000 | 1 / 17 / 207 |
| C4, ℓ = 400 | 16 | 4.08e0 | 2.26e3 | 2.26e6 | 5 | 131 | 1000 | 4 / 144 / 1000 | 1 / 19 / 248 |
| C4, ℓ = 800 | 4 | 2.05e0 | 4.84e2 | 4.80e5 | 3 | 53 | 902 | 3 / 65 / 1000 | 1 / 8 / 88 |
| C4, ℓ = 800 | 8 | 2.10e0 | 5.51e2 | 5.48e5 | 3 | 64 | 1000 | 3 / 71 / 1000 | 1 / 9 / 114 |
| C4, ℓ = 800 | 16 | 2.13e0 | 6.72e2 | 6.70e5 | 3 | 72 | 1000 | 3 / 78 / 1000 | 1 / 10 / 136 |

### κ and CG as B grows: `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230`

P's shift is the system's, c = Bλ. CG to ‖b − (K + cI)y‖ ≤ 0.01‖b‖, 1000 the cap; on white noise and on K times it, the counts at the three λ. C4: the geometric mean and the range over 3 column draws, one draw above ℓ = 200.

| preconditioner | B | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 | CG, residual, λ = 1e-2 | CG, residual, λ = 1e-5 | CG, residual, λ = 1e-8 | CG, white | CG, smooth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 4 | 1.99e5 | 1.99e8 | 1.99e11 | 74 | 1000 | 1000 | 72 / 1000 / 1000 | 3 / 3 / 3 |
| none | 8 | 1.61e5 | 1.61e8 | 1.61e11 | 73 | 1000 | 1000 | 67 / 1000 / 1000 | 3 / 3 / 3 |
| none | 16 | 1.68e5 | 1.68e8 | 1.68e11 | 77 | 1000 | 1000 | 64 / 1000 / 1000 | 3 / 3 / 3 |
| C1 | 4 | 2.66e5 | 3.82e6 | 2.67e7 | 315 | 1000 | 1000 | 273 / 1000 / 1000 | 13 / 24 / 17 |
| C1 | 8 | 7.55e5 | 4.67e7 | 1.23e8 | 599 | 1000 | 1000 | 324 / 1000 / 1000 | 11 / 25 / 17 |
| C1 | 16 | 1.49e6 | 5.01e8 | 2.93e9 | 828 | 1000 | 1000 | 424 / 1000 / 1000 | 10 / 23 / 17 |
| C4, ℓ = 50 | 4 | 8.66e1 [7.49e1, 9.98e1] | 8.32e4 [7.13e4, 9.66e4] | 8.32e7 [7.13e7, 9.66e7] | 21 [20, 21] | 613 [585, 637] | 1000 | 20 [19, 20] / 655 [637, 664] / 1000 | 8 / 96 [92, 104] / 1000 |
| C4, ℓ = 50 | 8 | 7.19e1 [6.27e1, 9.38e1] | 6.90e4 [6.01e4, 9.07e4] | 6.90e7 [6.01e7, 9.06e7] | 21 [20, 22] | 621 [620, 623] | 1000 | 18 / 636 [621, 665] / 1000 | 8 [7, 9] / 99 [92, 108] / 1000 |
| C4, ℓ = 50 | 16 | 7.56e1 [7.20e1, 7.92e1] | 7.31e4 [6.97e4, 7.66e4] | 7.31e7 [6.97e7, 7.66e7] | 21 [20, 21] | 610 [584, 629] | 1000 | 19 [18, 19] / 660 [649, 670] / 1000 | 8 / 102 [98, 106] / 1000 |
| C4, ℓ = 100 | 4 | 2.99e1 [2.83e1, 3.24e1] | 2.68e4 [2.56e4, 2.91e4] | 2.68e7 [2.56e7, 2.91e7] | 14 [14, 15] | 408 [398, 424] | 1000 | 13 [13, 14] / 448 [439, 456] / 1000 | 5 / 64 [62, 66] / 849 [803, 919] |
| C4, ℓ = 100 | 8 | 2.83e1 [2.71e1, 2.93e1] | 2.55e4 [2.46e4, 2.62e4] | 2.55e7 [2.46e7, 2.62e7] | 14 [13, 14] | 403 [393, 415] | 1000 | 12 / 427 [423, 430] / 1000 | 5 / 66 [62, 68] / 929 [826, 1000] |
| C4, ℓ = 100 | 16 | 2.70e1 [2.59e1, 2.83e1] | 2.46e4 [2.36e4, 2.59e4] | 2.46e7 [2.36e7, 2.59e7] | 13 [13, 14] | 406 [405, 408] | 1000 | 12 / 434 [426, 442] / 1000 | 5 / 66 [64, 68] / 882 [840, 907] |
| C4, ℓ = 200 | 4 | 1.19e1 [1.12e1, 1.23e1] | 9.22e3 [8.79e3, 9.66e3] | 9.22e6 [8.78e6, 9.65e6] | 9 | 234 [226, 245] | 1000 | 8 / 273 [268, 279] / 1000 | 3 / 37 [34, 39] / 467 [417, 503] |
| C4, ℓ = 200 | 8 | 1.12e1 [1.09e1, 1.14e1] | 8.68e3 [8.34e3, 8.99e3] | 8.68e6 [8.33e6, 8.98e6] | 9 | 252 [251, 254] | 1000 | 8 / 270 [266, 272] / 1000 | 3 / 41 [40, 42] / 527 [497, 549] |
| C4, ℓ = 200 | 16 | 1.19e1 [1.12e1, 1.23e1] | 9.73e3 [9.28e3, 1.01e4] | 9.73e6 [9.28e6, 1.01e7] | 9 | 270 [268, 272] | 1000 | 8 [7, 8] / 287 [283, 294] / 1000 | 3 / 44 [44, 45] / 584 [580, 588] |
| C4, ℓ = 400 | 4 | 5.15e0 | 2.77e3 | 2.77e6 | 6 | 130 | 1000 | 5 / 162 / 1000 | 2 / 22 / 279 |
| C4, ℓ = 400 | 8 | 5.25e0 | 3.08e3 | 3.07e6 | 6 | 157 | 1000 | 5 / 171 / 1000 | 2 / 26 / 336 |
| C4, ℓ = 400 | 16 | 5.60e0 | 3.50e3 | 3.50e6 | 6 | 167 | 1000 | 5 / 180 / 1000 | 2 / 28 / 353 |
| C4, ℓ = 800 | 4 | 2.66e0 | 7.15e2 | 7.11e5 | 4 | 63 | 1000 | 4 / 82 / 1000 | 1 / 11 / 139 |
| C4, ℓ = 800 | 8 | 2.76e0 | 9.17e2 | 9.13e5 | 4 | 83 | 1000 | 4 / 95 / 1000 | 1 / 14 / 184 |
| C4, ℓ = 800 | 16 | 2.86e0 | 1.13e3 | 1.12e6 | 4 | 94 | 1000 | 3 / 103 / 1000 | 1 / 16 / 206 |

### The scan of P's shift

CG iterations on the residual with P's shift c → with the best c' of a half-decade scan from c to the largest eigenvalue of P's approximation, chosen in hindsight, at c'/c. C4 at ℓ = 200, the first draw.

| run | preconditioner | B | CG, λ = 1e-2 | CG, λ = 1e-5 | CG, λ = 1e-8 |
| --- | --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 4 | 44 → 19 at 3e2 | 333 → 150 at 1e3 | 674 → 651 at 3e2 |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 8 | 61 → 20 at 3e2 | 456 → 160 at 1e3 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 16 | 74 → 27 at 1e2 | 1000 → 273 at 1e3 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_1794397601` | C4 | 4 | 3 → 3 at 1e0 | 57 → 47 at 1e1 | 1000 → 840 at 3e2 |
| `poisson_fno_n129_s64_p0_1794397601` | C4 | 8 | 3 → 3 at 1e0 | 61 → 54 at 3e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_1794397601` | C4 | 16 | 4 → 4 at 1e0 | 68 → 64 at 3e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 4 | 387 → 72 at 3e4 | 1000 → 861 at 3e4 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 8 | 511 → 73 at 1e4 | 1000 → 1000 at 1e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 16 | 1000 → 91 at 1e4 | 1000 → 1000 at 1e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4 | 4 | 8 → 8 at 1e0 | 207 → 170 at 1e1 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4 | 8 | 8 → 8 at 1e0 | 222 → 196 at 3e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4 | 16 | 8 → 8 at 1e0 | 237 → 230 at 3e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 4 | 315 → 66 at 1e4 | 1000 → 650 at 3e3 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 8 | 599 → 68 at 1e4 | 1000 → 1000 at 1e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 16 | 828 → 82 at 1e4 | 1000 → 1000 at 1e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4 | 4 | 9 → 9 at 1e0 | 232 → 198 at 3e1 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4 | 8 | 9 → 9 at 1e0 | 254 → 224 at 3e0 | 1000 → 1000 at 1e0 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4 | 16 | 9 → 9 at 1e0 | 272 → 259 at 3e0 | 1000 → 1000 at 1e0 |

### Check against CK0.3

κ at B = 4 with CK0.3's shift 100λ and, for C4, its 200 columns, by this task's code path.

| run | preconditioner | κ, λ = 1e-2 | κ, λ = 1e-5 | κ, λ = 1e-8 |
| --- | --- | --- | --- | --- |
| `poisson_fno_n129_s64_p0_1794397601` | none | 1.48e2 | 1.47e5 | 1.47e8 |
| `poisson_fno_n129_s64_p0_1794397601` | C1 | 2.78e2 | 2.02e4 | 3.09e5 |
| `poisson_fno_n129_s64_p0_1794397601` | C4 | 1.17e0 | 2.72e1 | 2.22e4 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | none | 1.49e4 | 1.49e7 | 1.49e10 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C1 | 3.17e4 | 5.03e6 | 1.60e7 |
| `poisson_fno_n129_s64_p0_gn_1794402852` | C4 | 1.75e0 | 2.66e2 | 2.63e5 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | none | 7.97e3 | 7.97e6 | 7.97e9 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C1 | 1.87e4 | 1.85e6 | 5.41e6 |
| `poisson_fno_n129_s64_p0_N100_sub0_gn_1794396230` | C4 | 1.99e0 | 3.73e2 | 3.69e5 |
