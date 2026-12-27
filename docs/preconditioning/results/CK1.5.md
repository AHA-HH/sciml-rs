# CK1.5 The 1D Burgers stage: results

CK1.5b, seed 42 (plan `docs/preconditioning/tasks/CK1.5b.md`; proposal draft 0.4 §5.7; D19–D23).
`train_burgers` with `RECIPE=petscml` (the first 1,000 samples, s = 128, the 549,569-parameter FNO
with GELU, PETScML's squared loss), Gauss–Newton at D12 with μ = 0 (G0: full batch, CG cap 100,
λ₀ = 1, D4a's refresh rule), 100 steps per Gauss–Newton arm and 500 epochs of AdamW (A1, batch
20, lr 1e-3 halved every 100 epochs, weight decay 1e-4). Metal, M2 Pro, one release build at
d603ab3 (`main` cf8a99f), one run at a time.

**The runs** (`runs/1d_burgers_ntk_preconditioners/` of the main checkout, git-ignored):
`burgers_fno_gn_1798040176` (C0p), `burgers_fno_gn_dual_c0d_1798039588`,
`burgers_fno_gn_dual_c1f_1798041363` (all 2026-12-23), `burgers_fno_gn_dual_c4_1798408831` and
`burgers_fno_adamw_1798413042` (A1; both 2026-12-27, under `caffeinate -i`). The first C4 and A1
runs (2026-12-23 – 2026-12-24, kept in `excluded/`) were slowed by something outside the run,
most likely the Mac sleeping: C4's steps from step 57 on ran at 0.53 s a batch product against
0.136 s before, and each run's 100 steps or 500 epochs spanned 8–14 h of wall clock for minutes
of work. They were rerun from the same binary, and every number below is from the clean runs.
A1's rerun is identical to its first run epoch for epoch. C4's is not: Φ differs already at step
0 (by about 2e-7 relative), the CG counts first at step 7 (13 iterations against 12), and from
there most steps differ in CG iterations, acceptance, builds or λ (builds at 0, 5, 8, 10, 12,
14, 16, 18, 22, 72 against 0, 5, 9, 11, 14, 16, 18, 22, 27, 77; 38 rejected steps against 37;
1,518 CG iterations against 1,637; final test L² 2.21e-3 against 1.79e-3). Metal is not
bit-repeatable for this run (its kernels' summation order), so one seed of C4 carries a spread of
about 20% in its final error, and the other runs are probably not bit-repeatable either.
The other three runs are clean (0.131–0.134 s a product throughout, 12–20 min each).

Seconds are the sum of `epoch_time_s` (training only, the test evaluation excluded); each run's
first step or epoch includes Metal's kernel autotune (C0p's step 0: 5.6 s; A1's epoch 0: 3.1 s
against 0.27 s later). Steps are numbered from 0, as in `gn_steps.csv`: "after 42 steps" is step
41. Passes are forward plus backward from `gn_steps.csv` (builds included, the 100 metrics
forwards that `costs.json` adds excluded); a batch product (one CG iteration, or one build column)
is 4.

## Findings

1. **Only the primal arms reach 1e-3; A1 is fastest.** A1 reaches test L² 1e-3 after 304 epochs
   in 86 s and ends at 7.1e-4. C0p reaches it after 42 steps (step 41) in 398 s and ends at
   2.6e-4, the lowest of all. No dual arm reaches it within 100 steps: C4 ends at 2.2e-3, C0d at
   6.2e-3, C1f at 6.9e-3. On this problem AdamW is 4.6× faster to 1e-3 than the best
   Gauss–Newton arm, which only wins later, on the final error.
2. **Why the dual arms stall at ~20× C0p's error (the orchestrator's question of 2026-12-27).**
   It is neither the CG cap nor the tolerance: no C0d or C4 step reaches the cap of 100 (C1f 12),
   while C0p does in 72 of its 100 steps. It is the dual's truncated iterates and its stopping
   rule:
   - From step 16 on, the dual arms reject steps: C0d 42 of 100, C1f 46 (from step 18), C4 38
     (from step 24); C0p rejects none. **Every rejected dual step has a positive predicted
     reduction** (42 of 42, 46 of 46, 38 of 38): the candidate p(y) = −Jᵀy raises the quadratic
     model of Φ, and Φ itself rises with it (ρ ≈ 1 on many rejected steps). A rejection raises λ,
     so after step 20 the dual arms' λ stays between about 1e-4 and 1e-1 (C0d 1.0e-3 to 1.7e-2,
     C1f 6.8e-4 to 8.8e-2, C4 1.3e-4 to 2.3e-3), while C0p's falls to its floor of 1e-8. With λ
     held there the steps are short and damped, and Φ creeps (after 100 steps: C0d 2.9e-5, C4
     2.7e-6, C0p 7.8e-9).
   - CG on the dual system (K + cI) y = d minimizes, over its Krylov space, the dual quadratic,
     q_d(y) − q_d(y*) = ½(‖p − p*‖² + c‖y − y*‖²) with p = −Jᵀy (μ = 0): the error of the step,
     not the primal model m(p) + ½λ‖p‖² that primal CG minimizes (Craig's method against CGLS on
     the same normal equations). The dual step's predicted reduction, gᵀp + ½‖Jp‖² =
     ½‖r − Ky‖² − ½‖r‖², is not monotone along dual CG and can be positive. Primal CG lowers its
     model at every iteration from its start, a decayed warm start (0.95 times the last step), so
     a truncated primal iterate is never worse on the model than that start. The two forms agree
     at full convergence (CK1.1's test), not along the way.
   - The dual CG stops on Martens' progress rule (C0d on 96 steps of 100, C1f 84, C4 82), which
     watches q_d, at a median relative residual of 0.33 (C1f 0.29, C4 0.32), against C0p's 0.01:
     far from convergence, where the error-minimising iterate need not be a model descent.
   - So C4 is affected directly: it halves the CG iterations (15.2 a step against C0d's 33.3) and
     gets furthest of the dual arms (Φ 2.7e-6, test 2.2e-3), but it stops on the same rule at the
     same residual and stalls the same way. Every arm's fully converged steps (C4: steps 0–14 and
     16–18)
     come before its first rejection, so these runs cannot say whether converging fully would
     prevent the rejections; CK1.5d (proposed below) tests exactly that.
3. **C1f does not pay.** It takes more CG iterations than C0d (49.4 a step against 33.3; 12 steps
   at the cap), more seconds (761 against 554) and ends higher (6.9e-3). The real Fourier basis
   does not diagonalise the Burgers FNO's kernel enough for a mean diagonal to help (§5.7's open
   question). So the code review's merge of C1 and C1f (the roadmap's line) has no use yet and is
   not done.
4. **C4 roughly breaks even in seconds.** Ten builds of 200 products (2,000 products, about
   280 s) against about 1,800 CG iterations fewer than C0d's over 100 steps: C4 takes 587 s to
   C0d's 554 s, and ends lower (2.2e-3 against 6.2e-3). D4a's rule rebuilt it every 2.75 steps on
   average while λ fell through its first decades (builds at steps 0, 5, 8, 10, 12, 14, 16, 18,
   22), then once at the 50-step limit (step 72): each new decade's first count sets a reference,
   and the falling λ raised the counts past 1.5× it within steps. C1f was rebuilt 5 times (steps
   0, 4, 11, 17, 67).
5. **D23's condition is not met here.** It asks for C4 at λ ≤ 1e-5 above half of C0d's CG
   iterations a step; no dual arm reaches λ ≤ 1e-5 (finding 2), so there is no such step, and
   C4's iterations are below half of C0d's at the λ it reaches (15.2 against 33.3 on average).
   CK1.5c (C4b) is not started. D23 as signed off says that if G0's λ never falls to 1e-5 on
   Burgers, C4b stays untested here and the variant is left to 2D. Here λ ≤ 1e-5 is out of reach
   only because of the dual's stall, so judging D23 again after CK1.5d is proposed, as a change
   to D23 for the author's sign-off.
6. **Seeds 43–44 are not run (an open question).** D20 asks for them "only where arms separate
   (best preconditioned arm outside 0.8–1.25× C0d's time to target)". The arms separated in final
   error (C4's 2.8× below C0d's, or 3.4× with its excluded first run, a spread of about 20% from
   Metal alone; C0p and A1 reach 1e-3, the dual arms do not), but the measure D20
   names is undefined when no dual arm reaches the target, and the dual's stall is mechanical
   (finding 2). Whether to run them now or after CK1.5d is put to the author.

## Per arm

| Arm | Steps to 1e-3 | Seconds to 1e-3 | Passes to 1e-3 | Best test L² (step or epoch; s to it) | Final test L² | Total s | Passes | Builds (products) | CG its (total) | Rejected steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 304 epochs | 86 | – | 7.07e-4 (epoch 413; 116) | 7.11e-4 | 140 | – | – | – | – |
| C0p | 42 | 398 | 11,650 | 2.64e-4 (step 99; 1,179) | 2.64e-4 | 1,179 | 34,968 | – | 8,508 | 0 |
| C0d | – | – | – | 6.16e-3 (step 98; 549) | 6.16e-3 | 554 | 15,577 | – | 3,326 | 42 |
| C1f | – | – | – | 6.88e-3 (step 99; 761) | 6.88e-3 | 761 | 22,793 | 5 (100) | 4,943 | 46 |
| C4 | – | – | – | 2.21e-3 (step 99; 587) | 2.21e-3 | 587 | 15,877 | 10 (2,000) | 1,518 | 38 |

An arm that misses 1e-3 reports its best test L² and the seconds to it. A1's epochs are 50
minibatch steps each (batch 20), so its passes are not comparable and are not counted.

| Arm | Mean CG its a step | Steps at the cap | Stops (Converged / Progress / MaxIters) | Median CG rel. residual at a Progress stop | λ min |
| --- | --- | --- | --- | --- | --- |
| C0p | 85.1 | 72 | 4 / 24 / 72 | 0.01 | 1.0e-8 |
| C0d | 33.3 | 0 | 4 / 96 / 0 | 0.33 | 1.0e-3 |
| C1f | 49.4 | 12 | 4 / 84 / 12 | 0.29 | 6.8e-4 |
| C4 | 15.2 | 0 | 18 / 82 / 0 | 0.32 | 1.3e-4 |

## The algorithms and their measured cost

B = 1,000 samples, s = 128 points a sample, m = B s = 128,000 outputs, P = 549,569 parameters,
ℓ = 200 columns, q = 20 probes. A batch product K v = J(Jᵀv) is a VJP and a finite-difference JVP
(4 passes). Measured on Metal, steps after the first:

| | §5.7's cost | Measured |
| --- | --- | --- |
| A batch product (a CG iteration), no preconditioner | 4 passes | 0.131 s (C0d), 0.134 s (C0p, with its diagonal) |
| C1f build | q products + 2q transforms of O(B s²) | 2.6 s a build, 0.128 s a product: the transforms not measurable |
| C1f apply, M⁻¹r = F diag(d̂ + c)⁻¹ Fᵀr per sample | O(B s²) a CG iteration | not measurable (0.132 s a product against C0d's 0.131) |
| C4 build (`Nystrom::build`) | ℓ products, O(m ℓ²) on the device, O(ℓ³) on the host | 28.3 s a build (26.4–34.4), 0.141 s a column: about one product each; the factorisation not measurable |
| C4 apply, M⁻¹r = U((Λ + c)⁻¹ − c⁻¹)Uᵀr + r/c | O(m k) a CG iteration | within noise, 0.004–0.01 s (0.135 s a product over steps 70–99 and 0.141 overall, against C0d's 0.131; steps 52–67 ran at 0.15–0.19 s a product) |
| C4 memory | ≤ 2 m ℓ during a build, m k kept | 205 MB, then U 102 MB at k = 200 (f32; from the sizes, not measured) |

A build pays when it saves more CG iterations than its products before the next build. C4 at
ℓ = 200 saved about 18 iterations a step (33.3 → 15.2) and lasted 2.75 steps on average up to
step 22 under D4a's rule (finding 4), so a build saved about 50 iterations against its 200
products while λ fell; the one build that lasted 50 steps (step 22 to 72) saved about 900.

## CK1.3's settings (D19 as changed)

- **The dual's stopping rule first (a question for sign-off).** CK1.3's C0d and C4 arms would
  meet finding 2 on Poisson. Before CK1.3 starts, the dual solve needs a stop whose iterate is a
  descent step: (a) the progress rule off for the dual, CG to its relative-residual tolerance or
  the cap (a preconditioner then pays in iterations directly); (b) candidates judged by the
  primal model, an iterate whose m(p) rises never taken (a JVP each); (c) the progress rule on the
  primal model computed from dual quantities. Proposed as a short follow-up on this testbed
  (CK1.5d, a roadmap line in this PR): (a) as a setting and a `GN_CG_PROGRESS_TOL` variable, C0d
  and C4 rerun at seed 42.
- **ℓ: 200, unchanged.** C4 at ℓ = 200 halved the CG iterations and broke even in seconds even
  with D4a's frequent rebuilds; nothing here argues for another ℓ, and a cheaper build cannot be
  judged until the dual solve stops on its residual.
- **Refresh: D4a's rule with the fixed T = 10 logged beside it, as CK1.3 already plans.** D4a's
  rule rebuilt C4 every 2–5 steps while λ fell through new decades, where the counts rise
  whether or not the preconditioner is stale (the rule's own caveat, §5.5), while the single
  long-lived build paid many times over. Until the stopping rule is fixed, the counts that drive
  D4a measure the stop, not the staleness, so the rule cannot be revised on these runs.
- **CG cap: 50, GN-D's, unchanged for CK1.3.** Here the cap bound only the primal arm (72 of
  C0p's steps); no C0d or C4 step reached it. Nothing here moves CK1.3 off Phase 10 T4's
  like-for-like cap.

## Per step

Every Gauss–Newton arm, every step (numbered from 0): λ, CG iterations and stop, the
preconditioner's age and the products of a build on that step, whether the step was accepted,
its seconds, and the test L² after it.


<details><summary>C0p per step (`burgers_fno_gn_1798040176`)</summary>

| Step | λ | CG its | Stop | Age | Built (products) | Accepted | s | Test L² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.00e+00 | 6 | Converged | – | – | true | 5.59 | 9.961e-01 |
| 1 | 6.67e-01 | 8 | Converged | – | – | true | 1.48 | 9.879e-01 |
| 2 | 4.44e-01 | 7 | Converged | – | – | true | 1.19 | 9.529e-01 |
| 3 | 2.96e-01 | 10 | Converged | – | – | true | 1.58 | 4.526e-01 |
| 4 | 1.98e-01 | 15 | Progress | – | – | true | 2.24 | 2.802e-01 |
| 5 | 1.32e-01 | 29 | Progress | – | – | true | 4.52 | 2.138e-01 |
| 6 | 8.78e-02 | 19 | Progress | – | – | true | 2.82 | 1.669e-01 |
| 7 | 5.85e-02 | 19 | Progress | – | – | true | 2.82 | 1.323e-01 |
| 8 | 3.90e-02 | 21 | Progress | – | – | true | 3.09 | 1.087e-01 |
| 9 | 2.60e-02 | 23 | Progress | – | – | true | 3.34 | 8.986e-02 |
| 10 | 1.73e-02 | 27 | Progress | – | – | true | 4.75 | 7.354e-02 |
| 11 | 1.16e-02 | 30 | Progress | – | – | true | 4.29 | 5.995e-02 |
| 12 | 7.71e-03 | 36 | Progress | – | – | true | 5.08 | 4.823e-02 |
| 13 | 5.14e-03 | 37 | Progress | – | – | true | 5.21 | 3.824e-02 |
| 14 | 3.43e-03 | 49 | Progress | – | – | true | 6.82 | 3.055e-02 |
| 15 | 2.28e-03 | 57 | Progress | – | – | true | 7.89 | 2.487e-02 |
| 16 | 1.52e-03 | 58 | Progress | – | – | true | 8.00 | 2.030e-02 |
| 17 | 1.01e-03 | 60 | Progress | – | – | true | 8.31 | 1.663e-02 |
| 18 | 6.77e-04 | 84 | Progress | – | – | true | 11.49 | 1.367e-02 |
| 19 | 4.51e-04 | 80 | Progress | – | – | true | 10.96 | 1.147e-02 |
| 20 | 3.01e-04 | 73 | Progress | – | – | true | 10.90 | 9.516e-03 |
| 21 | 2.00e-04 | 79 | Progress | – | – | true | 10.82 | 7.835e-03 |
| 22 | 1.34e-04 | 83 | Progress | – | – | true | 11.35 | 6.261e-03 |
| 23 | 8.91e-05 | 100 | MaxIters | – | – | true | 13.62 | 5.221e-03 |
| 24 | 5.94e-05 | 100 | MaxIters | – | – | true | 13.68 | 4.527e-03 |
| 25 | 5.94e-05 | 100 | MaxIters | – | – | true | 13.64 | 3.847e-03 |
| 26 | 5.94e-05 | 100 | MaxIters | – | – | true | 13.63 | 3.360e-03 |
| 27 | 5.94e-05 | 100 | MaxIters | – | – | true | 13.63 | 3.019e-03 |
| 28 | 5.94e-05 | 100 | MaxIters | – | – | true | 13.67 | 2.764e-03 |
| 29 | 5.94e-05 | 100 | MaxIters | – | – | true | 13.62 | 2.526e-03 |
| 30 | 3.96e-05 | 100 | MaxIters | – | – | true | 14.49 | 2.270e-03 |
| 31 | 2.64e-05 | 100 | MaxIters | – | – | true | 13.60 | 2.068e-03 |
| 32 | 1.76e-05 | 100 | MaxIters | – | – | true | 13.60 | 1.887e-03 |
| 33 | 1.17e-05 | 100 | MaxIters | – | – | true | 13.64 | 1.730e-03 |
| 34 | 7.82e-06 | 100 | MaxIters | – | – | true | 13.63 | 1.582e-03 |
| 35 | 5.22e-06 | 100 | MaxIters | – | – | true | 13.61 | 1.454e-03 |
| 36 | 3.48e-06 | 100 | MaxIters | – | – | true | 13.59 | 1.338e-03 |
| 37 | 2.32e-06 | 100 | MaxIters | – | – | true | 13.66 | 1.238e-03 |
| 38 | 1.55e-06 | 100 | MaxIters | – | – | true | 13.62 | 1.151e-03 |
| 39 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.63 | 1.081e-03 |
| 40 | 1.03e-06 | 100 | MaxIters | – | – | true | 15.07 | 1.011e-03 |
| 41 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.63 | 9.550e-04 |
| 42 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.64 | 9.005e-04 |
| 43 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.62 | 8.579e-04 |
| 44 | 1.03e-06 | 72 | Progress | – | – | true | 9.89 | 8.183e-04 |
| 45 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.60 | 7.841e-04 |
| 46 | 1.03e-06 | 92 | Progress | – | – | true | 12.58 | 7.513e-04 |
| 47 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.63 | 7.236e-04 |
| 48 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.60 | 6.983e-04 |
| 49 | 1.03e-06 | 68 | Progress | – | – | true | 9.34 | 6.763e-04 |
| 50 | 1.03e-06 | 100 | MaxIters | – | – | true | 14.47 | 6.556e-04 |
| 51 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.64 | 6.393e-04 |
| 52 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.60 | 6.229e-04 |
| 53 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.61 | 6.086e-04 |
| 54 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.63 | 5.948e-04 |
| 55 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.64 | 5.821e-04 |
| 56 | 1.03e-06 | 70 | Progress | – | – | true | 9.59 | 5.709e-04 |
| 57 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.61 | 5.600e-04 |
| 58 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.63 | 5.486e-04 |
| 59 | 1.03e-06 | 100 | MaxIters | – | – | true | 13.61 | 5.389e-04 |
| 60 | 1.03e-06 | 100 | MaxIters | – | – | true | 14.51 | 5.289e-04 |
| 61 | 6.87e-07 | 100 | MaxIters | – | – | true | 13.62 | 5.197e-04 |
| 62 | 4.58e-07 | 100 | MaxIters | – | – | true | 13.62 | 5.079e-04 |
| 63 | 3.05e-07 | 100 | MaxIters | – | – | true | 13.62 | 4.987e-04 |
| 64 | 2.03e-07 | 100 | MaxIters | – | – | true | 13.64 | 4.864e-04 |
| 65 | 1.36e-07 | 100 | MaxIters | – | – | true | 13.60 | 4.759e-04 |
| 66 | 9.04e-08 | 100 | MaxIters | – | – | true | 13.61 | 4.635e-04 |
| 67 | 6.03e-08 | 100 | MaxIters | – | – | true | 13.65 | 4.538e-04 |
| 68 | 4.02e-08 | 100 | MaxIters | – | – | true | 13.63 | 4.421e-04 |
| 69 | 2.68e-08 | 100 | MaxIters | – | – | true | 13.69 | 4.326e-04 |
| 70 | 1.79e-08 | 100 | MaxIters | – | – | true | 14.48 | 4.220e-04 |
| 71 | 1.19e-08 | 100 | MaxIters | – | – | true | 13.64 | 4.131e-04 |
| 72 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.64 | 4.039e-04 |
| 73 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.66 | 3.962e-04 |
| 74 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.62 | 3.881e-04 |
| 75 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 3.811e-04 |
| 76 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.63 | 3.736e-04 |
| 77 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.63 | 3.672e-04 |
| 78 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.65 | 3.608e-04 |
| 79 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 3.549e-04 |
| 80 | 1.00e-08 | 100 | MaxIters | – | – | true | 14.49 | 3.488e-04 |
| 81 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 3.428e-04 |
| 82 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.64 | 3.367e-04 |
| 83 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.60 | 3.304e-04 |
| 84 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 3.250e-04 |
| 85 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.62 | 3.196e-04 |
| 86 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.62 | 3.146e-04 |
| 87 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.63 | 3.090e-04 |
| 88 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.60 | 3.043e-04 |
| 89 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.64 | 2.994e-04 |
| 90 | 1.00e-08 | 100 | MaxIters | – | – | true | 14.49 | 2.949e-04 |
| 91 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.66 | 2.906e-04 |
| 92 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.63 | 2.868e-04 |
| 93 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.63 | 2.831e-04 |
| 94 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.64 | 2.795e-04 |
| 95 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.67 | 2.762e-04 |
| 96 | 1.00e-08 | 96 | Progress | – | – | true | 13.07 | 2.730e-04 |
| 97 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 2.698e-04 |
| 98 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 2.670e-04 |
| 99 | 1.00e-08 | 100 | MaxIters | – | – | true | 13.61 | 2.642e-04 |

</details>

<details><summary>C0d per step (`burgers_fno_gn_dual_c0d_1798039588`)</summary>

| Step | λ | CG its | Stop | Age | Built (products) | Accepted | s | Test L² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.00e+00 | 3 | Converged |  |  | true | 29.71 | 9.961e-01 |
| 1 | 6.67e-01 | 3 | Converged |  |  | true | 0.65 | 9.879e-01 |
| 2 | 4.44e-01 | 3 | Converged |  |  | true | 0.65 | 9.529e-01 |
| 3 | 2.96e-01 | 5 | Converged |  |  | true | 0.91 | 4.527e-01 |
| 4 | 1.98e-01 | 16 | Progress |  |  | true | 2.37 | 2.803e-01 |
| 5 | 1.32e-01 | 17 | Progress |  |  | true | 2.45 | 2.138e-01 |
| 6 | 8.78e-02 | 19 | Progress |  |  | true | 2.73 | 1.671e-01 |
| 7 | 5.85e-02 | 21 | Progress |  |  | true | 2.97 | 1.325e-01 |
| 8 | 3.90e-02 | 21 | Progress |  |  | true | 2.98 | 1.089e-01 |
| 9 | 2.60e-02 | 25 | Progress |  |  | true | 3.50 | 9.005e-02 |
| 10 | 1.73e-02 | 26 | Progress |  |  | true | 3.81 | 7.423e-02 |
| 11 | 1.16e-02 | 33 | Progress |  |  | true | 4.60 | 5.976e-02 |
| 12 | 7.71e-03 | 34 | Progress |  |  | true | 4.66 | 4.835e-02 |
| 13 | 5.14e-03 | 41 | Progress |  |  | true | 5.55 | 4.194e-02 |
| 14 | 3.43e-03 | 54 | Progress |  |  | true | 7.24 | 3.428e-02 |
| 15 | 2.28e-03 | 64 | Progress |  |  | true | 8.53 | 2.663e-02 |
| 16 | 1.52e-03 | 72 | Progress |  |  | false | 11.08 | 2.663e-02 |
| 17 | 2.28e-03 | 54 | Progress |  |  | true | 7.33 | 2.860e-02 |
| 18 | 3.43e-03 | 44 | Progress |  |  | true | 5.95 | 2.126e-02 |
| 19 | 2.28e-03 | 43 | Progress |  |  | true | 5.86 | 1.824e-02 |
| 20 | 1.52e-03 | 45 | Progress |  |  | false | 7.52 | 1.824e-02 |
| 21 | 2.28e-03 | 42 | Progress |  |  | true | 5.71 | 1.948e-02 |
| 22 | 2.28e-03 | 35 | Progress |  |  | true | 4.78 | 1.525e-02 |
| 23 | 1.52e-03 | 40 | Progress |  |  | true | 5.41 | 1.601e-02 |
| 24 | 1.01e-03 | 55 | Progress |  |  | false | 12.82 | 1.601e-02 |
| 25 | 1.52e-03 | 43 | Progress |  |  | false | 7.13 | 1.601e-02 |
| 26 | 2.28e-03 | 40 | Progress |  |  | false | 6.65 | 1.601e-02 |
| 27 | 3.43e-03 | 38 | Progress |  |  | true | 5.21 | 1.483e-02 |
| 28 | 2.28e-03 | 39 | Progress |  |  | true | 5.39 | 1.485e-02 |
| 29 | 1.52e-03 | 54 | Progress |  |  | true | 7.37 | 1.140e-02 |
| 30 | 1.01e-03 | 48 | Progress |  |  | false | 7.90 | 1.140e-02 |
| 31 | 1.52e-03 | 47 | Progress |  |  | false | 7.64 | 1.140e-02 |
| 32 | 2.28e-03 | 45 | Progress |  |  | false | 7.37 | 1.140e-02 |
| 33 | 3.43e-03 | 42 | Progress |  |  | true | 5.69 | 1.077e-02 |
| 34 | 2.28e-03 | 36 | Progress |  |  | true | 4.91 | 1.101e-02 |
| 35 | 1.52e-03 | 50 | Progress |  |  | true | 6.71 | 1.028e-02 |
| 36 | 1.01e-03 | 47 | Progress |  |  | false | 7.63 | 1.028e-02 |
| 37 | 1.52e-03 | 47 | Progress |  |  | false | 7.64 | 1.028e-02 |
| 38 | 2.28e-03 | 44 | Progress |  |  | true | 6.01 | 1.014e-02 |
| 39 | 1.52e-03 | 45 | Progress |  |  | false | 7.53 | 1.014e-02 |
| 40 | 2.28e-03 | 42 | Progress |  |  | true | 5.82 | 9.367e-03 |
| 41 | 1.52e-03 | 54 | Progress |  |  | false | 8.65 | 9.367e-03 |
| 42 | 2.28e-03 | 41 | Progress |  |  | false | 6.87 | 9.367e-03 |
| 43 | 3.43e-03 | 40 | Progress |  |  | true | 5.44 | 9.422e-03 |
| 44 | 2.28e-03 | 45 | Progress |  |  | false | 7.39 | 9.422e-03 |
| 45 | 3.43e-03 | 42 | Progress |  |  | false | 7.03 | 9.422e-03 |
| 46 | 5.14e-03 | 38 | Progress |  |  | true | 5.17 | 8.142e-03 |
| 47 | 3.43e-03 | 33 | Progress |  |  | false | 5.75 | 8.142e-03 |
| 48 | 5.14e-03 | 32 | Progress |  |  | false | 5.60 | 8.142e-03 |
| 49 | 7.71e-03 | 31 | Progress |  |  | false | 5.39 | 8.142e-03 |
| 50 | 1.16e-02 | 28 | Progress |  |  | true | 4.00 | 8.035e-03 |
| 51 | 7.71e-03 | 24 | Progress |  |  | true | 3.35 | 7.973e-03 |
| 52 | 5.14e-03 | 25 | Progress |  |  | true | 3.58 | 8.008e-03 |
| 53 | 3.43e-03 | 35 | Progress |  |  | true | 4.78 | 7.877e-03 |
| 54 | 2.28e-03 | 35 | Progress |  |  | false | 6.01 | 7.877e-03 |
| 55 | 3.43e-03 | 33 | Progress |  |  | true | 4.54 | 7.904e-03 |
| 56 | 2.28e-03 | 40 | Progress |  |  | true | 5.46 | 8.076e-03 |
| 57 | 2.28e-03 | 44 | Progress |  |  | false | 7.26 | 8.076e-03 |
| 58 | 3.43e-03 | 40 | Progress |  |  | false | 6.63 | 8.076e-03 |
| 59 | 5.14e-03 | 36 | Progress |  |  | true | 4.90 | 7.720e-03 |
| 60 | 3.43e-03 | 35 | Progress |  |  | false | 6.12 | 7.720e-03 |
| 61 | 5.14e-03 | 33 | Progress |  |  | true | 4.52 | 7.671e-03 |
| 62 | 3.43e-03 | 41 | Progress |  |  | false | 6.87 | 7.671e-03 |
| 63 | 5.14e-03 | 35 | Progress |  |  | false | 6.00 | 7.671e-03 |
| 64 | 7.71e-03 | 33 | Progress |  |  | true | 4.53 | 7.258e-03 |
| 65 | 5.14e-03 | 31 | Progress |  |  | true | 4.25 | 7.401e-03 |
| 66 | 3.43e-03 | 35 | Progress |  |  | false | 6.00 | 7.401e-03 |
| 67 | 5.14e-03 | 32 | Progress |  |  | true | 4.40 | 7.049e-03 |
| 68 | 3.43e-03 | 36 | Progress |  |  | false | 6.18 | 7.049e-03 |
| 69 | 5.14e-03 | 32 | Progress |  |  | false | 5.62 | 7.049e-03 |
| 70 | 7.71e-03 | 29 | Progress |  |  | false | 5.26 | 7.049e-03 |
| 71 | 1.16e-02 | 28 | Progress |  |  | true | 3.87 | 6.838e-03 |
| 72 | 7.71e-03 | 24 | Progress |  |  | true | 3.37 | 6.687e-03 |
| 73 | 5.14e-03 | 29 | Progress |  |  | false | 5.11 | 6.687e-03 |
| 74 | 7.71e-03 | 25 | Progress |  |  | false | 4.59 | 6.687e-03 |
| 75 | 1.16e-02 | 24 | Progress |  |  | true | 3.37 | 6.729e-03 |
| 76 | 7.71e-03 | 24 | Progress |  |  | false | 4.38 | 6.729e-03 |
| 77 | 1.16e-02 | 24 | Progress |  |  | false | 4.37 | 6.729e-03 |
| 78 | 1.73e-02 | 23 | Progress |  |  | true | 3.23 | 6.602e-03 |
| 79 | 1.16e-02 | 20 | Progress |  |  | true | 2.84 | 6.545e-03 |
| 80 | 7.71e-03 | 29 | Progress |  |  | true | 4.24 | 6.462e-03 |
| 81 | 5.14e-03 | 31 | Progress |  |  | false | 5.40 | 6.462e-03 |
| 82 | 7.71e-03 | 29 | Progress |  |  | true | 4.01 | 6.394e-03 |
| 83 | 5.14e-03 | 27 | Progress |  |  | false | 4.87 | 6.394e-03 |
| 84 | 7.71e-03 | 26 | Progress |  |  | false | 4.74 | 6.394e-03 |
| 85 | 1.16e-02 | 24 | Progress |  |  | false | 4.36 | 6.394e-03 |
| 86 | 1.73e-02 | 23 | Progress |  |  | true | 3.22 | 6.320e-03 |
| 87 | 1.16e-02 | 21 | Progress |  |  | true | 2.96 | 6.282e-03 |
| 88 | 7.71e-03 | 23 | Progress |  |  | true | 3.23 | 6.298e-03 |
| 89 | 5.14e-03 | 29 | Progress |  |  | false | 5.12 | 6.298e-03 |
| 90 | 7.71e-03 | 26 | Progress |  |  | false | 4.85 | 6.298e-03 |
| 91 | 1.16e-02 | 26 | Progress |  |  | true | 3.70 | 6.309e-03 |
| 92 | 7.71e-03 | 26 | Progress |  |  | false | 4.74 | 6.309e-03 |
| 93 | 1.16e-02 | 22 | Progress |  |  | true | 3.11 | 6.237e-03 |
| 94 | 7.71e-03 | 27 | Progress |  |  | false | 4.86 | 6.237e-03 |
| 95 | 1.16e-02 | 26 | Progress |  |  | false | 4.73 | 6.237e-03 |
| 96 | 1.73e-02 | 25 | Progress |  |  | true | 3.48 | 6.202e-03 |
| 97 | 1.16e-02 | 21 | Progress |  |  | true | 2.97 | 6.174e-03 |
| 98 | 7.71e-03 | 25 | Progress |  |  | true | 3.49 | 6.160e-03 |
| 99 | 5.14e-03 | 29 | Progress |  |  | false | 5.12 | 6.160e-03 |

</details>

<details><summary>C1f per step (`burgers_fno_gn_dual_c1f_1798041363`)</summary>

| Step | λ | CG its | Stop | Age | Built (products) | Accepted | s | Test L² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.00e+00 | 3 | Converged | 0 | 20 | true | 12.51 | 9.961e-01 |
| 1 | 6.67e-01 | 3 | Converged | 1 |  | true | 0.65 | 9.879e-01 |
| 2 | 4.44e-01 | 3 | Converged | 2 |  | true | 0.65 | 9.529e-01 |
| 3 | 2.96e-01 | 5 | Converged | 3 |  | true | 0.91 | 4.527e-01 |
| 4 | 1.98e-01 | 15 | Progress | 0 | 20 | true | 4.79 | 2.803e-01 |
| 5 | 1.32e-01 | 17 | Progress | 1 |  | true | 2.47 | 2.137e-01 |
| 6 | 8.78e-02 | 19 | Progress | 2 |  | true | 2.74 | 1.670e-01 |
| 7 | 5.85e-02 | 20 | Progress | 3 |  | true | 2.87 | 1.324e-01 |
| 8 | 3.90e-02 | 23 | Progress | 4 |  | true | 3.26 | 1.090e-01 |
| 9 | 2.60e-02 | 27 | Progress | 5 |  | true | 3.79 | 9.039e-02 |
| 10 | 1.73e-02 | 31 | Progress | 6 |  | true | 4.43 | 7.515e-02 |
| 11 | 1.16e-02 | 38 | Progress | 0 | 20 | true | 7.80 | 6.048e-02 |
| 12 | 7.71e-03 | 39 | Progress | 1 |  | true | 5.38 | 5.317e-02 |
| 13 | 5.14e-03 | 42 | Progress | 2 |  | true | 6.28 | 3.964e-02 |
| 14 | 3.43e-03 | 50 | Progress | 3 |  | true | 6.78 | 3.316e-02 |
| 15 | 2.28e-03 | 55 | Progress | 4 |  | true | 7.43 | 2.862e-02 |
| 16 | 1.52e-03 | 72 | Progress | 5 |  | true | 9.64 | 2.444e-02 |
| 17 | 1.01e-03 | 95 | Progress | 0 | 20 | true | 15.23 | 2.427e-02 |
| 18 | 6.77e-04 | 100 | MaxIters | 1 |  | false | 14.95 | 2.427e-02 |
| 19 | 1.01e-03 | 98 | Progress | 2 |  | true | 13.05 | 2.127e-02 |
| 20 | 6.77e-04 | 100 | MaxIters | 3 |  | false | 15.06 | 2.127e-02 |
| 21 | 1.01e-03 | 100 | MaxIters | 4 |  | false | 14.94 | 2.127e-02 |
| 22 | 1.52e-03 | 88 | Progress | 5 |  | true | 11.75 | 1.829e-02 |
| 23 | 1.01e-03 | 100 | MaxIters | 6 |  | false | 15.01 | 1.829e-02 |
| 24 | 1.52e-03 | 89 | Progress | 7 |  | true | 11.90 | 1.658e-02 |
| 25 | 1.01e-03 | 100 | MaxIters | 8 |  | true | 13.42 | 1.551e-02 |
| 26 | 6.77e-04 | 100 | MaxIters | 9 |  | false | 14.95 | 1.551e-02 |
| 27 | 1.01e-03 | 100 | MaxIters | 10 |  | true | 13.55 | 1.319e-02 |
| 28 | 6.77e-04 | 100 | MaxIters | 11 |  | false | 14.94 | 1.319e-02 |
| 29 | 1.01e-03 | 100 | MaxIters | 12 |  | false | 14.92 | 1.319e-02 |
| 30 | 1.52e-03 | 100 | MaxIters | 13 |  | true | 13.52 | 1.160e-02 |
| 31 | 1.01e-03 | 100 | MaxIters | 14 |  | false | 14.94 | 1.160e-02 |
| 32 | 1.52e-03 | 100 | MaxIters | 15 |  | false | 14.93 | 1.160e-02 |
| 33 | 2.28e-03 | 80 | Progress | 16 |  | false | 12.25 | 1.160e-02 |
| 34 | 3.43e-03 | 65 | Progress | 17 |  | true | 8.74 | 1.053e-02 |
| 35 | 2.28e-03 | 78 | Progress | 18 |  | false | 11.97 | 1.053e-02 |
| 36 | 3.43e-03 | 67 | Progress | 19 |  | true | 9.04 | 1.022e-02 |
| 37 | 2.28e-03 | 80 | Progress | 20 |  | false | 12.22 | 1.022e-02 |
| 38 | 3.43e-03 | 67 | Progress | 21 |  | true | 9.11 | 9.742e-03 |
| 39 | 2.28e-03 | 75 | Progress | 22 |  | false | 11.58 | 9.742e-03 |
| 40 | 3.43e-03 | 72 | Progress | 23 |  | false | 11.31 | 9.742e-03 |
| 41 | 5.14e-03 | 53 | Progress | 24 |  | true | 7.17 | 9.146e-03 |
| 42 | 3.43e-03 | 66 | Progress | 25 |  | false | 10.31 | 9.146e-03 |
| 43 | 5.14e-03 | 52 | Progress | 26 |  | true | 7.05 | 8.681e-03 |
| 44 | 3.43e-03 | 65 | Progress | 27 |  | false | 10.16 | 8.681e-03 |
| 45 | 5.14e-03 | 63 | Progress | 28 |  | true | 8.59 | 8.592e-03 |
| 46 | 3.43e-03 | 67 | Progress | 29 |  | false | 10.45 | 8.592e-03 |
| 47 | 5.14e-03 | 63 | Progress | 30 |  | false | 9.90 | 8.592e-03 |
| 48 | 7.71e-03 | 48 | Progress | 31 |  | true | 6.52 | 8.463e-03 |
| 49 | 5.14e-03 | 54 | Progress | 32 |  | true | 7.45 | 8.478e-03 |
| 50 | 3.43e-03 | 63 | Progress | 33 |  | false | 10.11 | 8.478e-03 |
| 51 | 5.14e-03 | 58 | Progress | 34 |  | true | 8.05 | 7.752e-03 |
| 52 | 3.43e-03 | 66 | Progress | 35 |  | false | 10.29 | 7.752e-03 |
| 53 | 5.14e-03 | 62 | Progress | 36 |  | false | 9.79 | 7.752e-03 |
| 54 | 7.71e-03 | 52 | Progress | 37 |  | true | 7.04 | 7.835e-03 |
| 55 | 5.14e-03 | 52 | Progress | 38 |  | false | 8.36 | 7.835e-03 |
| 56 | 7.71e-03 | 49 | Progress | 39 |  | true | 6.69 | 7.436e-03 |
| 57 | 5.14e-03 | 55 | Progress | 40 |  | false | 8.86 | 7.436e-03 |
| 58 | 7.71e-03 | 46 | Progress | 41 |  | true | 6.36 | 7.310e-03 |
| 59 | 5.14e-03 | 51 | Progress | 42 |  | false | 8.22 | 7.310e-03 |
| 60 | 7.71e-03 | 49 | Progress | 43 |  | false | 8.11 | 7.310e-03 |
| 61 | 1.16e-02 | 39 | Progress | 44 |  | false | 6.56 | 7.310e-03 |
| 62 | 1.73e-02 | 36 | Progress | 45 |  | false | 6.18 | 7.310e-03 |
| 63 | 2.60e-02 | 33 | Progress | 46 |  | true | 4.67 | 7.265e-03 |
| 64 | 1.73e-02 | 34 | Progress | 47 |  | true | 4.80 | 7.204e-03 |
| 65 | 1.16e-02 | 40 | Progress | 48 |  | true | 5.49 | 7.232e-03 |
| 66 | 7.71e-03 | 44 | Progress | 49 |  | true | 6.10 | 7.174e-03 |
| 67 | 5.14e-03 | 63 | Progress | 0 | 20 | false | 12.49 | 7.174e-03 |
| 68 | 7.71e-03 | 52 | Progress | 1 |  | false | 8.37 | 7.174e-03 |
| 69 | 1.16e-02 | 52 | Progress | 2 |  | false | 8.37 | 7.174e-03 |
| 70 | 1.73e-02 | 38 | Progress | 3 |  | false | 6.57 | 7.174e-03 |
| 71 | 2.60e-02 | 34 | Progress | 4 |  | true | 4.70 | 7.173e-03 |
| 72 | 1.73e-02 | 45 | Progress | 5 |  | true | 6.14 | 7.179e-03 |
| 73 | 1.16e-02 | 37 | Progress | 6 |  | false | 6.32 | 7.179e-03 |
| 74 | 1.73e-02 | 35 | Progress | 7 |  | false | 6.05 | 7.179e-03 |
| 75 | 2.60e-02 | 35 | Progress | 8 |  | false | 6.05 | 7.179e-03 |
| 76 | 3.90e-02 | 30 | Progress | 9 |  | true | 4.17 | 7.073e-03 |
| 77 | 2.60e-02 | 28 | Progress | 10 |  | false | 5.03 | 7.073e-03 |
| 78 | 3.90e-02 | 26 | Progress | 11 |  | false | 4.77 | 7.073e-03 |
| 79 | 5.85e-02 | 25 | Progress | 12 |  | true | 3.52 | 6.965e-03 |
| 80 | 3.90e-02 | 23 | Progress | 13 |  | false | 4.41 | 6.965e-03 |
| 81 | 5.85e-02 | 23 | Progress | 14 |  | true | 3.37 | 6.965e-03 |
| 82 | 3.90e-02 | 25 | Progress | 15 |  | false | 4.64 | 6.965e-03 |
| 83 | 5.85e-02 | 24 | Progress | 16 |  | true | 3.39 | 6.987e-03 |
| 84 | 3.90e-02 | 25 | Progress | 17 |  | false | 4.64 | 6.987e-03 |
| 85 | 5.85e-02 | 23 | Progress | 18 |  | false | 4.29 | 6.987e-03 |
| 86 | 8.78e-02 | 21 | Progress | 19 |  | true | 3.11 | 6.937e-03 |
| 87 | 5.85e-02 | 20 | Progress | 20 |  | true | 2.88 | 6.925e-03 |
| 88 | 3.90e-02 | 26 | Progress | 21 |  | false | 4.77 | 6.925e-03 |
| 89 | 5.85e-02 | 23 | Progress | 22 |  | true | 3.26 | 6.936e-03 |
| 90 | 3.90e-02 | 25 | Progress | 23 |  | false | 4.77 | 6.936e-03 |
| 91 | 5.85e-02 | 22 | Progress | 24 |  | false | 4.15 | 6.936e-03 |
| 92 | 8.78e-02 | 20 | Progress | 25 |  | true | 2.97 | 6.941e-03 |
| 93 | 5.85e-02 | 22 | Progress | 26 |  | true | 3.13 | 6.915e-03 |
| 94 | 3.90e-02 | 25 | Progress | 27 |  | false | 4.63 | 6.915e-03 |
| 95 | 5.85e-02 | 24 | Progress | 28 |  | true | 3.39 | 6.898e-03 |
| 96 | 3.90e-02 | 26 | Progress | 29 |  | false | 4.77 | 6.898e-03 |
| 97 | 5.85e-02 | 24 | Progress | 30 |  | true | 3.39 | 6.878e-03 |
| 98 | 3.90e-02 | 24 | Progress | 31 |  | false | 4.39 | 6.878e-03 |
| 99 | 5.85e-02 | 22 | Progress | 32 |  | true | 3.13 | 6.877e-03 |

</details>

<details><summary>C4 per step (`burgers_fno_gn_dual_c4_1798408831`)</summary>

| Step | λ | CG its | Stop | Age | Built (products) | Accepted | s | Test L² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.00e+00 | 1 | Converged | 0 | 200 | true | 39.30 | 9.961e-01 |
| 1 | 6.67e-01 | 2 | Converged | 1 |  | true | 0.57 | 9.879e-01 |
| 2 | 4.44e-01 | 2 | Converged | 2 |  | true | 0.54 | 9.529e-01 |
| 3 | 2.96e-01 | 3 | Converged | 3 |  | true | 0.70 | 4.527e-01 |
| 4 | 1.98e-01 | 11 | Converged | 4 |  | true | 1.85 | 2.803e-01 |
| 5 | 1.32e-01 | 3 | Converged | 0 | 200 | true | 27.23 | 2.139e-01 |
| 6 | 8.78e-02 | 8 | Converged | 1 |  | true | 1.33 | 1.669e-01 |
| 7 | 5.85e-02 | 13 | Converged | 2 |  | true | 2.00 | 1.324e-01 |
| 8 | 3.90e-02 | 3 | Converged | 0 | 200 | true | 35.05 | 1.088e-01 |
| 9 | 2.60e-02 | 7 | Converged | 1 |  | true | 1.23 | 8.989e-02 |
| 10 | 1.73e-02 | 4 | Converged | 0 | 200 | true | 27.38 | 7.351e-02 |
| 11 | 1.16e-02 | 8 | Converged | 1 |  | true | 1.33 | 5.975e-02 |
| 12 | 7.71e-03 | 4 | Converged | 0 | 200 | true | 28.06 | 4.797e-02 |
| 13 | 5.14e-03 | 9 | Converged | 1 |  | true | 1.51 | 3.789e-02 |
| 14 | 3.43e-03 | 7 | Converged | 0 | 200 | true | 27.82 | 3.032e-02 |
| 15 | 2.28e-03 | 16 | Progress | 1 |  | true | 2.51 | 2.453e-02 |
| 16 | 1.52e-03 | 9 | Converged | 0 | 200 | true | 28.37 | 1.995e-02 |
| 17 | 1.01e-03 | 14 | Converged | 1 |  | true | 2.35 | 1.612e-02 |
| 18 | 6.77e-04 | 14 | Converged | 0 | 200 | true | 30.33 | 1.332e-02 |
| 19 | 4.51e-04 | 17 | Progress | 1 |  | true | 2.68 | 1.227e-02 |
| 20 | 4.51e-04 | 20 | Progress | 2 |  | true | 3.22 | 9.997e-03 |
| 21 | 3.01e-04 | 25 | Progress | 3 |  | true | 4.01 | 9.609e-03 |
| 22 | 3.01e-04 | 20 | Progress | 0 | 200 | true | 30.86 | 6.152e-03 |
| 23 | 2.00e-04 | 24 | Progress | 1 |  | true | 3.53 | 5.548e-03 |
| 24 | 1.34e-04 | 24 | Progress | 2 |  | false | 4.55 | 5.548e-03 |
| 25 | 2.00e-04 | 23 | Progress | 3 |  | true | 3.38 | 5.618e-03 |
| 26 | 2.00e-04 | 23 | Progress | 4 |  | false | 4.56 | 5.618e-03 |
| 27 | 3.01e-04 | 20 | Progress | 5 |  | true | 3.12 | 5.620e-03 |
| 28 | 2.00e-04 | 23 | Progress | 6 |  | false | 4.48 | 5.620e-03 |
| 29 | 3.01e-04 | 20 | Progress | 7 |  | false | 4.45 | 5.620e-03 |
| 30 | 4.51e-04 | 19 | Progress | 8 |  | true | 3.03 | 5.110e-03 |
| 31 | 3.01e-04 | 22 | Progress | 9 |  | false | 4.71 | 5.110e-03 |
| 32 | 4.51e-04 | 21 | Progress | 10 |  | true | 3.28 | 4.739e-03 |
| 33 | 3.01e-04 | 22 | Progress | 11 |  | false | 4.32 | 4.739e-03 |
| 34 | 4.51e-04 | 18 | Progress | 12 |  | true | 2.70 | 4.350e-03 |
| 35 | 3.01e-04 | 23 | Progress | 13 |  | false | 5.06 | 4.350e-03 |
| 36 | 4.51e-04 | 20 | Progress | 14 |  | true | 4.04 | 3.888e-03 |
| 37 | 3.01e-04 | 23 | Progress | 15 |  | false | 5.11 | 3.888e-03 |
| 38 | 4.51e-04 | 19 | Progress | 16 |  | true | 3.59 | 3.725e-03 |
| 39 | 3.01e-04 | 23 | Progress | 17 |  | false | 4.83 | 3.725e-03 |
| 40 | 4.51e-04 | 19 | Progress | 18 |  | true | 3.23 | 3.512e-03 |
| 41 | 3.01e-04 | 23 | Progress | 19 |  | false | 4.61 | 3.512e-03 |
| 42 | 4.51e-04 | 19 | Progress | 20 |  | true | 3.15 | 3.647e-03 |
| 43 | 4.51e-04 | 19 | Progress | 21 |  | false | 4.04 | 3.647e-03 |
| 44 | 6.77e-04 | 17 | Progress | 22 |  | true | 2.63 | 3.378e-03 |
| 45 | 4.51e-04 | 18 | Progress | 23 |  | false | 4.00 | 3.378e-03 |
| 46 | 6.77e-04 | 15 | Progress | 24 |  | true | 2.45 | 3.191e-03 |
| 47 | 4.51e-04 | 19 | Progress | 25 |  | false | 4.02 | 3.191e-03 |
| 48 | 6.77e-04 | 18 | Progress | 26 |  | true | 2.98 | 3.179e-03 |
| 49 | 4.51e-04 | 19 | Progress | 27 |  | false | 4.19 | 3.179e-03 |
| 50 | 6.77e-04 | 17 | Progress | 28 |  | false | 4.07 | 3.179e-03 |
| 51 | 1.01e-03 | 15 | Progress | 29 |  | true | 2.58 | 2.907e-03 |
| 52 | 6.77e-04 | 15 | Progress | 30 |  | false | 4.23 | 2.907e-03 |
| 53 | 1.01e-03 | 15 | Progress | 31 |  | true | 3.04 | 2.852e-03 |
| 54 | 6.77e-04 | 15 | Progress | 32 |  | false | 4.15 | 2.852e-03 |
| 55 | 1.01e-03 | 14 | Progress | 33 |  | true | 2.64 | 2.828e-03 |
| 56 | 6.77e-04 | 16 | Progress | 34 |  | false | 4.01 | 2.828e-03 |
| 57 | 1.01e-03 | 14 | Progress | 35 |  | true | 2.95 | 2.821e-03 |
| 58 | 6.77e-04 | 16 | Progress | 36 |  | false | 4.27 | 2.821e-03 |
| 59 | 1.01e-03 | 14 | Progress | 37 |  | true | 2.97 | 2.812e-03 |
| 60 | 6.77e-04 | 16 | Progress | 38 |  | false | 4.93 | 2.812e-03 |
| 61 | 1.01e-03 | 14 | Progress | 39 |  | false | 4.00 | 2.812e-03 |
| 62 | 1.52e-03 | 14 | Progress | 40 |  | true | 2.68 | 2.700e-03 |
| 63 | 1.01e-03 | 14 | Progress | 41 |  | false | 3.71 | 2.700e-03 |
| 64 | 1.52e-03 | 13 | Progress | 42 |  | false | 3.27 | 2.700e-03 |
| 65 | 2.28e-03 | 13 | Progress | 43 |  | true | 2.42 | 2.669e-03 |
| 66 | 1.52e-03 | 13 | Progress | 44 |  | false | 3.14 | 2.669e-03 |
| 67 | 2.28e-03 | 13 | Progress | 45 |  | true | 2.52 | 2.658e-03 |
| 68 | 1.52e-03 | 13 | Progress | 46 |  | false | 2.99 | 2.658e-03 |
| 69 | 2.28e-03 | 13 | Progress | 47 |  | true | 2.01 | 2.646e-03 |
| 70 | 1.52e-03 | 13 | Progress | 48 |  | false | 2.94 | 2.646e-03 |
| 71 | 2.28e-03 | 13 | Progress | 49 |  | true | 2.00 | 2.634e-03 |
| 72 | 1.52e-03 | 13 | Progress | 0 | 200 | true | 32.49 | 2.597e-03 |
| 73 | 1.01e-03 | 14 | Progress | 1 |  | true | 2.21 | 2.569e-03 |
| 74 | 6.77e-04 | 15 | Progress | 2 |  | true | 2.27 | 2.582e-03 |
| 75 | 4.51e-04 | 16 | Progress | 3 |  | true | 2.40 | 2.594e-03 |
| 76 | 3.01e-04 | 19 | Progress | 4 |  | false | 3.80 | 2.594e-03 |
| 77 | 4.51e-04 | 17 | Progress | 5 |  | true | 2.53 | 2.561e-03 |
| 78 | 3.01e-04 | 18 | Progress | 6 |  | false | 3.64 | 2.561e-03 |
| 79 | 4.51e-04 | 16 | Progress | 7 |  | true | 2.40 | 2.512e-03 |
| 80 | 3.01e-04 | 19 | Progress | 8 |  | false | 3.99 | 2.512e-03 |
| 81 | 4.51e-04 | 16 | Progress | 9 |  | true | 2.43 | 2.511e-03 |
| 82 | 4.51e-04 | 16 | Progress | 10 |  | true | 2.42 | 2.453e-03 |
| 83 | 3.01e-04 | 18 | Progress | 11 |  | false | 3.62 | 2.453e-03 |
| 84 | 4.51e-04 | 16 | Progress | 12 |  | false | 3.38 | 2.453e-03 |
| 85 | 6.77e-04 | 14 | Progress | 13 |  | true | 2.15 | 2.360e-03 |
| 86 | 4.51e-04 | 16 | Progress | 14 |  | false | 3.37 | 2.360e-03 |
| 87 | 6.77e-04 | 14 | Progress | 15 |  | true | 2.16 | 2.342e-03 |
| 88 | 4.51e-04 | 16 | Progress | 16 |  | false | 3.40 | 2.342e-03 |
| 89 | 6.77e-04 | 14 | Progress | 17 |  | true | 2.17 | 2.314e-03 |
| 90 | 4.51e-04 | 15 | Progress | 18 |  | false | 3.40 | 2.314e-03 |
| 91 | 6.77e-04 | 14 | Progress | 19 |  | true | 2.10 | 2.289e-03 |
| 92 | 4.51e-04 | 15 | Progress | 20 |  | false | 3.15 | 2.289e-03 |
| 93 | 6.77e-04 | 14 | Progress | 21 |  | true | 2.15 | 2.271e-03 |
| 94 | 4.51e-04 | 15 | Progress | 22 |  | false | 3.17 | 2.271e-03 |
| 95 | 6.77e-04 | 14 | Progress | 23 |  | true | 2.12 | 2.241e-03 |
| 96 | 4.51e-04 | 15 | Progress | 24 |  | false | 3.15 | 2.241e-03 |
| 97 | 6.77e-04 | 14 | Progress | 25 |  | true | 2.12 | 2.230e-03 |
| 98 | 4.51e-04 | 15 | Progress | 26 |  | false | 3.14 | 2.230e-03 |
| 99 | 6.77e-04 | 14 | Progress | 27 |  | true | 2.13 | 2.207e-03 |

</details>
