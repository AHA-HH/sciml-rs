# CF0.3 The metric study: results

Measured 2026-12-22, 10:27 to 22:09 UTC, on an M2 Pro (release build, host f64, Accelerate)
beside other work, by `metric_study`. Plan, definitions and verdict rules:
`docs/fitted-residual/tasks/CF0.3.md`. "Tables", at the end, is the program's output, unedited.

```sh
metric_study measure runs/2d_poisson_metric_study <s> <kernels_dir> runs/<run_dir> ...
metric_study tables <out.md> runs/2d_poisson_metric_study/*_s32.tsv runs/2d_poisson_metric_study/*_s64.tsv
```

## Verdict

**HM1 fails and HM2 fails.** The gate's branch (proposal §15.8): "HM1 (a) and HM2 both fail → the
form fails on Poisson whatever the fit, and the track closes again." This waits for the author's
sign-off.

A case is one run, grid and λ (HM2: one run and grid) and holds only if all its matrices do.

| Condition | Judged cases that hold | |
| --- | --- | --- |
| HM1 (a): Mex needs ≤ ½ of M0's iterations and fewer than C1 | 1 of 12 | fails |
| HM1 (b): Mfit within 2× of Mex, ≤ ½ of Mspan and of Mpod (s = 64) | 0 of 6 | fails |
| HM1 (b): the same for Mprobe | 0 of 6 | fails |
| HM1 (c): the metric loss's step leaves no more error than M0's | 12 of 12 (Mex), 6 of 6 (Mfit, Mprobe) | holds |
| HM2: Mex reaches ≤ ½ of M0's error in 1,000 descent steps | 0 of 6 | fails |
| HM2: the same for Mfit | 0 of 6 | fails |

The bar arms do not pass either: in Mex's place Mspan meets (a) in 3 of 12 cases, Mpod in none.

**One α (the author's decision, 2026-12-22).** The verdict takes one α per arm for all runs, grids
and λ, and HM2 its own: Mex 1, the others 2 for HM1; Mex 0.5, Mpod 2, the others 1.5 for HM2. The
rule was written before the study's results were looked at (the plan says what was already
known). Each α is chosen on the cases it is judged on, which favours the arms somewhat; they fail
all the same. Not judged, each case at its own best α: (a) 3 of 12, (b) 0 of 6, HM2 0 of 6.

**Two controls are left out (the author's decision, 2026-12-22),** and the verdict is judged
without them: Mex as a sine-transform power law, and D14's Jacobi tail for Mspan.

## Scope: what this rules out, and what it does not

**Ruled out, if the author accepts the verdicts:** M_α, from the exact, the fitted or the probed
map, as a change of metric on the data loss, on 2D Poisson at s = 32 and 64, for the three judged
runs, under HM1 and HM2 at one α per arm and the judged τ = 1e-2. These are linearised measurements
on dense kernels; no network was trained with a metric.

Two things fail, and they are separate:

- **The hierarchical fit adds too little** (HM1 (b)). At λ = 1e-5 Mfit needs 4–18% fewer
  iterations than Mspan, which uses the same pairs without a hierarchical matrix; Mprobe is
  between 20% fewer and 2% more. (b) asked for half. The fit is not inaccurate; the labels' span
  already holds most of what helps.
- **The metric does not help enough, even without a fit** (HM1 (a), HM2). With the exact map, Mex
  takes 0.61, 0.78 and 0.64 of M0's iterations on the worst matrix of the Adam, "GN-D, N = 100" and
  GN200-D runs at s = 64, λ = 1e-5, against a bar of 0.50, and no arm halves the descent error.

The exact map is not a ceiling, so its miss does not speak for the fitted arms. At λ = 1e-5 they
meet (a)'s bar, just (Mfit 0.43–0.50 of M0). They fail (a) at λ = 1e-8, and part of that is their
own: Mfit needs at least 1.4–2.9× Mex's iterations there.

**Not shown:**

- *That preconditioning the data loss does not help.* C1, the sine diagonal measured from the
  network's own kernel, takes 0.13–0.21 of M0's iterations on the Adam run at λ = 1e-8.
- *That hierarchical matrices do not help.* The fit and the solve are accurate; it is this use of
  them that fails. The NTK objective asks the other question, a hierarchical matrix of the kernel
  itself: `docs/preconditioning/results/CK0.3.md` for one sample, CK0.5 (PR #336, its verdict
  awaiting sign-off) for the whole batch.

**Open:**

- *A labels-only preconditioner*, an idea and not a task: Mspan with τ = 1e-4 ("A smaller τ",
  below).
- *Other problems.* Only 2D Poisson was measured, where the map is linear and known. Darcy, 3D and
  nonlinear maps are untested.

## How firm the verdict is

- **What decides (a).** The three cases at s = 64, λ = 1e-5. There Mex's worst matrix takes 0.61,
  0.64 and 0.78 of M0's iterations against a bar of 0.50, with nothing capped. (a) asks for every
  case, so these are enough.
- **Noise.** Rounding alone moves a count by about 5%. Each count is also from one random
  right-hand side, which moves it more. At s = 32, λ = 1e-5, CK0.3 found with other right-hand
  sides:

  | | M0, here | M0, CK0.3's table | C1, here | C1, CK0.3's table |
  | --- | --- | --- | --- | --- |
  | Adam | 108 | 107 | 120 | 135 |
  | GN200-D | 502 | 474 | 1,127 | 1,050 |
  | GN-D, N = 100 | 447 | 418 | 1,010 | 986 |

  CK0.3's own check on a white right-hand side gave C1 99, 1,251 and 847. So M0 is good to about 7%
  and C1 to some 10–20%. Mex's two failures at s = 32, λ = 1e-5 (0.53 of M0) and all six at
  λ = 1e-8, which fail on C1 by 5–28%, are therefore not firm one by one.
- **The cap of 5,000.** M0 reaches it in the four Gauss–Newton cases at λ = 1e-8, where ½ of the
  cap is a stricter bar than ½ of M0's true count. In each of them Mex also needs more iterations
  than C1 on some matrix, so none fails by the cap alone; in two that margin is within the noise
  (1.05× and 1.07×). In (b)'s two such cases Mfit, Mprobe, Mspan and Mpod all reach the cap, so
  those two are undecided; the other four fail clearly.
- **α.** No single α brings Mex above 2 of 12 cases, and none brings HM2 above 0 of 6.
- **Missing values.** None: every step (c) compares was computed.
- **Size.** Three trained runs and four samples: a feasibility study, not statistics.

## What the numbers say

- **At λ = 1e-5 the fitted metrics about halve the count.** At the judged α Mfit takes 0.43–0.50
  of M0's iterations (at each case's best α down to 0.34), Mex 0.42–0.78.
- **At λ = 1e-8 the measured sine diagonal is better.** At the judged α Mfit and Mprobe take
  2.1–3.1× C1's iterations on the Adam run and reach the cap on the Gauss–Newton runs, which C1
  does not. Mex, which uses the exact map, is within 0.73–1.28× of C1.
- **The hierarchical fit adds almost nothing.** Mfit takes 0.82–0.96 of Mspan's count wherever
  neither is capped. Mspan uses the same pairs and no hierarchical matrix. (b) asked for 0.5.
- **Mex is not a ceiling.** At λ = 1e-5 the fitted arms, damped at τ = 1e-2, mostly need fewer
  iterations than the exact map. So Mex's failure alone does not rule them out; their own counts
  do. In Mex's place Mfit and Mprobe each meet (a) in all six cases at λ = 1e-5, several of them exactly
  on the bar (0.500 of M0) or within 5% of C1, and in none at 1e-8.
- **The missing shift is not the reason.** "Mex, shifted" adds the shift that C1 has and Mex lacks.
  It meets (a) in at most 2 of 12 cases at any one α, as Mex does.
- **Gradient descent gains little.** After 1,000 steps Mex leaves 0.86–0.97 of M0's error and
  Mfit 0.67–0.90. The least of any judged arm at any α is Mpod's 0.57. From the one-epoch run
  (not judged) Mfit's error is 1.4–1.6× M0's on three of four matrices.
- **The pieces work.** The shifted hierarchical solve agrees with the dense one to 3e-15, in 11 to 13 ms
  against 170 to 210 ms at s = 64. G's asymmetry is 0.3% (s = 64) and 0.7% (s = 32). Mfit is
  within 4% of G at s = 64 from 1,000 pairs, 18% from 100; Mprobe within 8%. The form fails, not
  the approximation of the map.

### A smaller τ, not judged

D14's rule admits τ = 1e-2 only. In the sweep a smaller τ helps at λ = 1e-8: for the Adam run at
s = 64 Mfit falls from 1,243–1,456 iterations to 335–385 (τ = 1e-4, α = 2), below C1's 471–697.
No single (α, τ) meets (a) for any arm in more than 6 of 12 cases. Choosing both per case brings
Mspan, Mfit and Mprobe to 8 each. Mspan and Mfit then fail only on the Gauss–Newton runs at
λ = 1e-8. For Mfit the two GN200-D cases there may be wrong failures, by M0's cap; the two
"GN-D, N = 100" cases also lose to C1. Mspan gains as much as Mfit. This was seen after the fact
and changes no verdict; if it is worth following, it is as a labels-only preconditioner, not as a
fitted map.

## For the author's sign-off

1. **The verdicts and the branch.** Recommended: accept both failures and close the track.
   CF0.4 and F1–F3 are then not run; `hmatrix/` stays, as the NTK objective uses it.
2. **D13 (V1, the metric in the loss).** (c) holds in every judged case, but V1 does not make the solve
   cheaper: at λ = 1e-5 its system takes 6.3–9.4× M0's iterations with Mfit, and at 1e-8 it
   reaches the cap in every judged case. At the same λ it acts like a smaller damping, so its
   smaller error is not evidence for the metric. Moot if the track closes; if not, D13 should be
   reopened towards V2, the metric as a preconditioner only.
3. **D15 (one fixed fit, α refitted from K only if it differs between runs).** Over the judged
   runs the best α per run is the same for Mex (1), Mspan and Mpod (2). Mfit and Mprobe take 3 on
   the Adam run and 2 on the others, a difference without weight: on the Adam run Mfit averages
   0.42 of M0 at α = 3 and 0.43 at α = 2. After one epoch the best α is lower (0.5–1.5). p on
   k, l ≤ 12 is 1.8–2.4. So no reason to refit between trained runs. Moot if the track closes.

### Proposed corrections to the proposal, for F0b's gate

`docs/design/fitted-residual-preconditioner.md` is not edited here.

1. §15.8, the gate's last branch, "the form fails on Poisson whatever the fit": replace by "M_α
   fails on Poisson for the maps and damping measured, and the track closes again". Mex is not a
   ceiling, so its failure does not cover every fit; the fitted arms fail by their own counts.
2. §15.7, the arms' table, Mex_α's role, "ceiling: what a perfect map gives": replace by
   "reference: the exact map, undamped; a damped fit can need fewer iterations".
3. The status paragraph and Section 15: add the result with the scope above, once the author has
   answered question 1.

## Provenance

- The runs and kernels are CK0.3's, with a one-epoch Adam run and its kernels made for this study.
- `measure` ran as one binary, SHA-256 `b6fce736…`, the code of commit `6fd4766`. It was built
  from the uncommitted tree just before that commit; a rebuild of the commit from a clean checkout
  is identical byte for byte (`runs/2d_poisson_metric_study/PROVENANCE.md`).
- The tables were made by `tables` of commit `99e2530`, which has the later fixes of the verdict
  rules and the one α. `measure` stored every α, so nothing was run again.
- An earlier trial under two wrong definitions was discarded (the plan, "Changed after the trial").

## Tables

### The maps and the kernels

|  | Adam, s = 32 | Adam, one epoch, s = 32 | GN-D, N = 100, s = 32 | GN200-D, s = 32 | Adam, s = 64 | Adam, one epoch, s = 64 | GN-D, N = 100, s = 64 | GN200-D, s = 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ‖G − Gᵀ‖/2 over ‖G‖ | 6.706e-3 | 6.706e-3 | 6.706e-3 | 6.706e-3 | 2.630e-3 | 2.630e-3 | 2.630e-3 | 2.630e-3 |
| the same, interior points | 3.297e-3 | 3.297e-3 | 3.297e-3 | 3.297e-3 | 1.300e-3 | 1.300e-3 | 1.300e-3 | 1.300e-3 |
| null directions of G Gᵀ | 1.240e2 | 1.240e2 | 1.240e2 | 1.240e2 | 2.520e2 | 2.520e2 | 2.520e2 | 2.520e2 |
| Mex's largest eigenvalue, α = 1 | 9.103e2 | 9.103e2 | 9.103e2 | 9.103e2 | 3.873e3 | 3.873e3 | 3.873e3 | 3.873e3 |
| rank of the labels, τ = 1e-2 | 1.900e1 | 1.900e1 | 1.800e1 | 1.900e1 | 1.900e1 | 1.900e1 | 1.800e1 | 1.900e1 |
| rank of the labels, τ = 1e-4 | 2.350e2 | 2.350e2 | 1.000e2 | 2.350e2 | 2.350e2 | 2.350e2 | 1.000e2 | 2.350e2 |
| rank of the labels, τ = 1e-6 | 8.970e2 | 8.970e2 | 1.000e2 | 8.970e2 | 1.000e3 | 1.000e3 | 1.000e2 | 1.000e3 |
| Mfit: ridge ρ | 1.000e-4 | 1.000e-4 | 1.000e-8 | 1.000e-4 | 1.000e-8 | 1.000e-8 | 1.000e-8 | 1.000e-8 |
| Mfit: error on the held-out fifth of the pairs | 7.595e-3 | 7.595e-3 | 2.831e-2 | 7.595e-3 | 1.001e-3 | 1.001e-3 | 2.839e-2 | 1.001e-3 |
| Mfit: ‖Ĝ − G‖/‖G‖ | 8.626e-2 | 8.626e-2 | 1.818e-1 | 8.626e-2 | 3.946e-2 | 3.946e-2 | 1.792e-1 | 3.946e-2 |
| Mprobe: products | 3.040e2 | 3.040e2 | 3.040e2 | 3.040e2 | 4.240e2 | 4.240e2 | 4.240e2 | 4.240e2 |
| Mprobe: error against (G + Gᵀ)/2 | 2.659e-2 | 2.659e-2 | 2.659e-2 | 2.659e-2 | 7.616e-2 | 7.616e-2 | 7.616e-2 | 7.616e-2 |
| Mprobe: ‖Ĝ − G‖/‖G‖ | 2.738e-2 | 2.738e-2 | 2.738e-2 | 2.738e-2 | 7.621e-2 | 7.621e-2 | 7.621e-2 | 7.621e-2 |
| shifted solve: δ | 1.381e-2 | 1.381e-2 | 1.239e-2 | 1.381e-2 | 1.381e-2 | 1.381e-2 | 1.237e-2 | 1.381e-2 |
| shifted solve: relative error | 1.699e-15 | 1.699e-15 | 1.688e-15 | 1.699e-15 | 3.271e-15 | 3.271e-15 | 3.434e-15 | 3.271e-15 |
| shifted solve: hierarchical, s | 1.839e-3 | 1.737e-3 | 1.687e-3 | 1.882e-3 | 1.328e-2 | 1.063e-2 | 1.292e-2 | 1.290e-2 |
| shifted solve: dense LU, s | 1.194e-2 | 5.718e-3 | 4.963e-3 | 4.948e-3 | 1.712e-1 | 1.735e-1 | 1.841e-1 | 2.106e-1 |
| shifted solve: least |eigenvalue| of Ĝ + δI | 1.378e-2 | 1.378e-2 | 1.192e-2 | 1.378e-2 | 1.377e-2 | 1.377e-2 | 1.183e-2 | 1.377e-2 |
| p of sample 0, k, l ≤ 12 | 2.352e0 | 2.153e0 | 1.872e0 | 2.025e0 | 2.396e0 | 2.170e0 | 1.881e0 | 2.039e0 |
| its correlation, sample 0, k, l ≤ 12 | 9.585e-1 | 9.585e-1 | 9.646e-1 | 9.501e-1 | 9.582e-1 | 9.594e-1 | 9.685e-1 | 9.535e-1 |
| p of sample 0, all | 1.524e0 | 1.288e0 | 1.537e0 | 1.498e0 | 1.296e0 | 1.220e0 | 1.456e0 | 1.383e0 |
| its correlation, sample 0, all | 9.101e-1 | 8.906e-1 | 9.603e-1 | 9.375e-1 | 9.130e-1 | 9.344e-1 | 9.458e-1 | 9.331e-1 |
| p of sample 1, k, l ≤ 12 | 2.364e0 | 2.077e0 | 1.806e0 | 1.991e0 | 2.382e0 | 2.122e0 | 1.837e0 | 2.032e0 |
| its correlation, sample 1, k, l ≤ 12 | 9.424e-1 | 9.758e-1 | 9.521e-1 | 9.376e-1 | 9.407e-1 | 9.782e-1 | 9.555e-1 | 9.419e-1 |
| p of sample 1, all | 1.472e0 | 1.223e0 | 1.588e0 | 1.495e0 | 1.266e0 | 1.152e0 | 1.468e0 | 1.392e0 |
| its correlation, sample 1, all | 8.928e-1 | 8.863e-1 | 9.567e-1 | 9.272e-1 | 8.921e-1 | 9.328e-1 | 9.436e-1 | 9.210e-1 |
| p of sample 2, k, l ≤ 12 | 2.379e0 | 2.136e0 | 1.885e0 | 2.036e0 | 2.405e0 | 2.153e0 | 1.866e0 | 2.051e0 |
| its correlation, sample 2, k, l ≤ 12 | 9.441e-1 | 9.347e-1 | 9.668e-1 | 9.543e-1 | 9.404e-1 | 9.346e-1 | 9.652e-1 | 9.544e-1 |
| p of sample 2, all | 1.516e0 | 1.314e0 | 1.587e0 | 1.526e0 | 1.284e0 | 1.200e0 | 1.445e0 | 1.391e0 |
| its correlation, sample 2, all | 8.965e-1 | 8.723e-1 | 9.600e-1 | 9.382e-1 | 8.967e-1 | 9.143e-1 | 9.428e-1 | 9.286e-1 |
| p of sample 3, k, l ≤ 12 | 2.242e0 | 2.045e0 | 1.950e0 | 2.071e0 | 2.309e0 | 2.072e0 | 1.952e0 | 2.065e0 |
| its correlation, sample 3, k, l ≤ 12 | 9.374e-1 | 9.404e-1 | 9.683e-1 | 9.556e-1 | 9.402e-1 | 9.392e-1 | 9.704e-1 | 9.577e-1 |
| p of sample 3, all | 1.410e0 | 1.294e0 | 1.544e0 | 1.472e0 | 1.241e0 | 1.181e0 | 1.437e0 | 1.362e0 |
| its correlation, sample 3, all | 8.881e-1 | 8.913e-1 | 9.508e-1 | 9.339e-1 | 8.862e-1 | 9.158e-1 | 9.342e-1 | 9.255e-1 |

### The verdicts: judged cases that hold, of all

| α | (a) Mex | (a) Mspan | (a) Mpod | (b) Mfit | (b) Mprobe | (c) Mex | (c) Mspan | (c) Mpod | (c) Mfit | (c) Mprobe | Mspan as good | Mpod as good | HM2 Mex | HM2 Mfit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **one per arm (judged)** | 1/12 | 3/12 | 0/12 | 0/6 | 0/6 | 12/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |
| each case's best | 3/12 | 5/12 | 0/12 | 0/6 | 0/6 | 12/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |
| 0.5 for all | 0/12 | 0/12 | 0/12 | 0/6 | 0/6 | 12/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |
| 1 for all | 1/12 | 0/12 | 0/12 | 0/6 | 0/6 | 12/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |
| 1.5 for all | 2/12 | 0/12 | 0/12 | 0/6 | 0/6 | 12/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |
| 2 for all | 0/12 | 3/12 | 0/12 | 0/6 | 0/6 | 8/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |
| 3 for all | 0/12 | 2/12 | 0/12 | 0/6 | 0/6 | 4/12 | 12/12 | 12/12 | 6/6 | 6/6 | 4/6 | 4/6 | 0/6 | 0/6 |

| the one α | Mex | Mspan | Mpod | Mfit | Mprobe |
| --- | --- | --- | --- | --- | --- |
| HM1 | 1 | 2 | 2 | 2 | 2 |
| HM2 | 0.5 | 1.5 | 2 | 1.5 | 1.5 |

### HM1 (judged): white CG iterations at one α per arm

| run | s | λ | M0 | C1 | Mex (α) | Mspan (α) | Mpod (α) | Mfit (α) | Mprobe (α) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-2 | 6 | 11 | 50 (1) | 12 (2) | 17 (2) | 19 (2) | 19 (2) |
| Adam | 32 | 1e-5 | 108 | 120 | 57 (1) | 51 (2) | 73 (2) | 49 (2) | 52 (2) |
| Adam | 32 | 1e-8 | 3685 | 464 | 536 (1) | 1599 (2) | 2295 (2) | 1440 (2) | 1429 (2) |
| Adam, one epoch | 32 | 1e-2 | 6 | 10 | 53 (1) | 19 (2) | 13 (2) | 20 (2) | 20 (2) |
| Adam, one epoch | 32 | 1e-5 | 81 | 424 | 122 (1) | 90 (2) | 114 (2) | 122 (2) | 124 (2) |
| Adam, one epoch | 32 | 1e-8 | 2627 | 2550 | 1146 (1) | 1368 (2) | 1844 (2) | 1235 (2) | 1240 (2) |
| GN-D, N = 100 | 32 | 1e-2 | 17 | 76 | 47 (1) | 46 (2) | 31 (2) | 38 (2) | 37 (2) |
| GN-D, N = 100 | 32 | 1e-5 | 447 | 1010 | 239 (1) | 220 (2) | 292 (2) | 197 (2) | 207 (2) |
| GN-D, N = 100 | 32 | 1e-8 | ≥ 5000 | 2699 | 3451 (1) | ≥ 5000 (2) | ≥ 5000 (2) | ≥ 5000 (2) | ≥ 5000 (2) |
| GN200-D | 32 | 1e-2 | 18 | 90 | 53 (1) | 30 (2) | 36 (2) | 45 (2) | 41 (2) |
| GN200-D | 32 | 1e-5 | 502 | 1127 | 242 (1) | 248 (2) | 330 (2) | 227 (2) | 222 (2) |
| GN200-D | 32 | 1e-8 | ≥ 5000 | 2924 | 3140 (1) | ≥ 5000 (2) | ≥ 5000 (2) | ≥ 5000 (2) | ≥ 5000 (2) |
| Adam | 64 | 1e-2 | 5 / 5 / 5 | 3 / 5 / 3 | 58 / 48 / 66 (1) | 11 / 12 / 10 (2) | 3 / 5 / 5 (2) | 5 / 4 / 7 (2) | 7 / 6 / 7 (2) |
| Adam | 64 | 1e-5 | 82 / 95 / 80 | 38 / 47 / 42 | 43 / 40 / 49 (1) | 45 / 48 / 41 (2) | 58 / 63 / 57 (2) | 37 / 41 / 36 (2) | 36 / 45 / 36 (2) |
| Adam | 64 | 1e-8 | 2919 / 3393 / 2929 | 471 / 697 / 511 | 528 / 509 / 585 (1) | 1382 / 1666 / 1424 (2) | 1971 / 2202 / 1932 (2) | 1272 / 1456 / 1243 (2) | 1297 / 1475 / 1239 (2) |
| Adam, one epoch | 64 | 1e-2 | 5 / 5 / 4 | 5 / 5 / 4 | 67 / 65 / 73 (1) | 17 / 15 / 18 (2) | 5 / 5 / 5 (2) | 6 / 6 / 9 (2) | 8 / 8 / 8 (2) |
| Adam, one epoch | 64 | 1e-5 | 64 / 70 / 60 | 121 / 116 / 152 | 89 / 83 / 107 (1) | 52 / 44 / 55 (2) | 46 / 54 / 46 (2) | 42 / 40 / 45 (2) | 43 / 35 / 47 (2) |
| Adam, one epoch | 64 | 1e-8 | 2119 / 2535 / 2038 | 2466 / 1399 / 3347 | 1136 / 987 / 1230 (1) | 1206 / 1381 / 1141 (2) | 1557 / 1783 / 1515 (2) | 1096 / 1233 / 1044 (2) | 1060 / 1250 / 1025 (2) |
| GN-D, N = 100 | 64 | 1e-2 | 15 / 16 / 13 | 12 / 14 / 13 | 50 / 38 / 58 (1) | 14 / 12 / 18 (2) | 10 / 11 / 11 (2) | 13 / 13 / 15 (2) | 14 / 10 / 14 (2) |
| GN-D, N = 100 | 64 | 1e-5 | 338 / 397 / 310 | 322 / 415 / 448 | 207 / 187 / 243 (1) | 179 / 197 / 176 (2) | 235 / 270 / 233 (2) | 159 / 183 / 155 (2) | 152 / 170 / 154 (2) |
| GN-D, N = 100 | 64 | 1e-8 | ≥ 5000 / ≥ 5000 / ≥ 5000 | 3513 / 2955 / 4115 | 3145 / 3112 / 3422 (1) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) |
| GN200-D | 64 | 1e-2 | 15 / 17 / 15 | 17 / 32 / 17 | 52 / 38 / 56 (1) | 20 / 16 / 19 (2) | 11 / 11 / 12 (2) | 15 / 12 / 16 (2) | 16 / 12 / 16 (2) |
| GN200-D | 64 | 1e-5 | 374 / 436 / 364 | 427 / 395 / 371 | 208 / 181 / 233 (1) | 205 / 230 / 195 (2) | 260 / 305 / 254 (2) | 185 / 201 / 179 (2) | 187 / 206 / 182 (2) |
| GN200-D | 64 | 1e-8 | ≥ 5000 / ≥ 5000 / ≥ 5000 | 2863 / 2775 / 3013 | 3265 / 3170 / 3541 (1) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) |

| run | s | λ | (a) Mex | (a) Mspan | (a) Mpod | (b) Mfit | (b) Mprobe | (c) Mex | (c) Mspan | (c) Mpod | (c) Mfit | (c) Mprobe | Mspan as good | Mpod as good |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-5 | no | yes | no | (no) | (no) | yes | yes | yes | (yes) | (yes) | (yes) | (yes) |
| Adam | 32 | 1e-8 | no | no | no | (no) | (no) | yes | yes | yes | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 32 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 32 | 1e-8 | (yes) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 32 | 1e-5 | no | yes | no | (no) | (no) | yes | yes | yes | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 32 | 1e-8 | no | no | no | (no) | (no) | yes | yes | yes | (yes) | (yes) | (no) | (no) |
| GN200-D | 32 | 1e-5 | yes | yes | no | (no) | (no) | yes | yes | yes | (yes) | (yes) | (yes) | (yes) |
| GN200-D | 32 | 1e-8 | no | no | no | (no) | (no) | yes | yes | yes | (yes) | (yes) | (no) | (no) |
| Adam | 64 | 1e-5 | no | no | no | no | no | yes | yes | yes | yes | yes | yes | yes |
| Adam | 64 | 1e-8 | no | no | no | no | no | yes | yes | yes | yes | yes | yes | yes |
| Adam, one epoch | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 64 | 1e-5 | no | no | no | no | no | yes | yes | yes | yes | yes | yes | yes |
| GN-D, N = 100 | 64 | 1e-8 | no | no | no | no | no | yes | yes | yes | yes | yes | no | no |
| GN200-D | 64 | 1e-5 | no | no | no | no | no | yes | yes | yes | yes | yes | yes | yes |
| GN200-D | 64 | 1e-8 | no | no | no | no | no | yes | yes | yes | yes | yes | no | no |

### HM1, not judged: white CG iterations at each case's best α

| run | s | λ | M0 | C1 | Mex (α) | Mspan (α) | Mpod (α) | Mfit (α) | Mprobe (α) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-2 | 6 | 11 | 11 (0.5) | 6 (0.5) | 6 (0.5) | 6 (0.5) | 6 (0.5) |
| Adam | 32 | 1e-5 | 108 | 120 | 57 (1) | 51 (2) | 73 (2) | 49 (2) | 52 (2) |
| Adam | 32 | 1e-8 | 3685 | 464 | 400 (1.5) | 1362 (3) | 2055 (3) | 1084 (3) | 1102 (3) |
| Adam, one epoch | 32 | 1e-2 | 6 | 10 | 12 (0.5) | 6 (0.5) | 7 (0.5) | 6 (0.5) | 6 (0.5) |
| Adam, one epoch | 32 | 1e-5 | 81 | 424 | 72 (0.5) | 60 (1) | 69 (1) | 67 (0.5) | 66 (1) |
| Adam, one epoch | 32 | 1e-8 | 2627 | 2550 | 1146 (1) | 1200 (3) | 1638 (3) | 1235 (2) | 1240 (2) |
| GN-D, N = 100 | 32 | 1e-2 | 17 | 76 | 20 (0.5) | 16 (0.5) | 15 (0.5) | 16 (0.5) | 15 (0.5) |
| GN-D, N = 100 | 32 | 1e-5 | 447 | 1010 | 239 (1) | 220 (2) | 292 (2) | 197 (2) | 207 (2) |
| GN-D, N = 100 | 32 | 1e-8 | ≥ 5000 | 2699 | 2992 (1.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) |
| GN200-D | 32 | 1e-2 | 18 | 90 | 24 (0.5) | 18 (0.5) | 17 (0.5) | 17 (0.5) | 18 (0.5) |
| GN200-D | 32 | 1e-5 | 502 | 1127 | 242 (1) | 248 (2) | 330 (2) | 227 (2) | 222 (2) |
| GN200-D | 32 | 1e-8 | ≥ 5000 | 2924 | 2389 (1.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) |
| Adam | 64 | 1e-2 | 5 / 5 / 5 | 3 / 5 / 3 | 10 / 10 / 10 (0.5) | 4 / 4 / 4 (0.5) | 3 / 3 / 3 (1.5) | 4 / 4 / 4 (0.5) | 4 / 4 / 4 (0.5) |
| Adam | 64 | 1e-5 | 82 / 95 / 80 | 38 / 47 / 42 | 43 / 40 / 49 (1) | 45 / 48 / 41 (2) | 52 / 62 / 52 (3) | 30 / 32 / 29 (3) | 29 / 33 / 31 (3) |
| Adam | 64 | 1e-8 | 2919 / 3393 / 2929 | 471 / 697 / 511 | 528 / 509 / 585 (1) | 1252 / 1440 / 1203 (3) | 1802 / 2075 / 1757 (3) | 993 / 1125 / 992 (3) | 995 / 1130 / 953 (3) |
| Adam, one epoch | 64 | 1e-2 | 5 / 5 / 4 | 5 / 5 / 4 | 11 / 11 / 11 (0.5) | 5 / 5 / 5 (0.5) | 4 / 4 / 3 (1.5) | 4 / 4 / 5 (0.5) | 5 / 5 / 5 (0.5) |
| Adam, one epoch | 64 | 1e-5 | 64 / 70 / 60 | 121 / 116 / 152 | 58 / 60 / 60 (0.5) | 42 / 45 / 43 (1.5) | 45 / 47 / 43 (3) | 39 / 43 / 43 (1.5) | 41 / 41 / 43 (1.5) |
| Adam, one epoch | 64 | 1e-8 | 2119 / 2535 / 2038 | 2466 / 1399 / 3347 | 1136 / 987 / 1230 (1) | 1063 / 1215 / 1035 (3) | 1444 / 1656 / 1416 (3) | 886 / 1005 / 868 (3) | 887 / 999 / 884 (3) |
| GN-D, N = 100 | 64 | 1e-2 | 15 / 16 / 13 | 12 / 14 / 13 | 14 / 14 / 15 (0.5) | 12 / 11 / 12 (1) | 10 / 11 / 11 (2) | 12 / 11 / 12 (1) | 11 / 10 / 10 (1.5) |
| GN-D, N = 100 | 64 | 1e-5 | 338 / 397 / 310 | 322 / 415 / 448 | 200 / 196 / 207 (0.5) | 156 / 173 / 151 (3) | 219 / 247 / 206 (3) | 135 / 145 / 168 (3) | 126 / 135 / 127 (3) |
| GN-D, N = 100 | 64 | 1e-8 | ≥ 5000 / ≥ 5000 / ≥ 5000 | 3513 / 2955 / 4115 | 3145 / 3112 / 3422 (1) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 4899 / ≥ 5000 / 4894 (3) | 4783 / ≥ 5000 / 4637 (3) |
| GN200-D | 64 | 1e-2 | 15 / 17 / 15 | 17 / 32 / 17 | 17 / 16 / 18 (0.5) | 12 / 12 / 13 (1) | 11 / 11 / 12 (2) | 12 / 12 / 13 (1) | 12 / 12 / 13 (1) |
| GN200-D | 64 | 1e-5 | 374 / 436 / 364 | 427 / 395 / 371 | 208 / 181 / 233 (1) | 181 / 193 / 169 (3) | 230 / 269 / 222 (3) | 151 / 157 / 142 (3) | 145 / 160 / 144 (3) |
| GN200-D | 64 | 1e-8 | ≥ 5000 / ≥ 5000 / ≥ 5000 | 2863 / 2775 / 3013 | 3073 / 2778 / 3765 (1.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) |

| run | s | λ | (a) Mex | (a) Mspan | (a) Mpod | (b) Mfit | (b) Mprobe | (c) Mex | (c) Mspan | (c) Mpod | (c) Mfit | (c) Mprobe | Mspan as good | Mpod as good |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-5 | (no) | (yes) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam | 32 | 1e-8 | (yes) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 32 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 32 | 1e-8 | (yes) | (yes) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 32 | 1e-5 | (no) | (yes) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 32 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) | (no) |
| GN200-D | 32 | 1e-5 | (yes) | (yes) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN200-D | 32 | 1e-8 | (yes) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) | (no) |
| Adam | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 64 | 1e-5 | (no) | (yes) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) | (no) |
| GN200-D | 64 | 1e-5 | (no) | (yes) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN200-D | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) | (no) |

### HM1, not judged: CG iterations on the runs' own errors, at the α chosen on the white ones

| run | s | λ | M0 | C1 | Mex (α) | Mspan (α) | Mpod (α) | Mfit (α) | Mprobe (α) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-2 | 8 | 17 | 52 (1) | 31 (2) | 24 (2) | 29 (2) | 29 (2) |
| Adam | 32 | 1e-5 | 98 | 139 | 50 (1) | 62 (2) | 70 (2) | 55 (2) | 58 (2) |
| Adam | 32 | 1e-8 | 2045 | 548 | 442 (1) | 1043 (2) | 1287 (2) | 845 (2) | 918 (2) |
| Adam, one epoch | 32 | 1e-2 | 7 | 15 | 58 (1) | 32 (2) | 22 (2) | 31 (2) | 31 (2) |
| Adam, one epoch | 32 | 1e-5 | 70 | 474 | 110 (1) | 140 (2) | 118 (2) | 128 (2) | 134 (2) |
| Adam, one epoch | 32 | 1e-8 | 1148 | 1831 | 587 (1) | 649 (2) | 807 (2) | 602 (2) | 581 (2) |
| GN-D, N = 100 | 32 | 1e-2 | 21 | 76 | 49 (1) | 52 (2) | 41 (2) | 49 (2) | 49 (2) |
| GN-D, N = 100 | 32 | 1e-5 | 399 | 1043 | 316 (1) | 258 (2) | 273 (2) | 231 (2) | 223 (2) |
| GN-D, N = 100 | 32 | 1e-8 | ≥ 5000 | 2417 | 2591 (1) | 3629 (2) | 4875 (2) | 3566 (2) | 3383 (2) |
| GN200-D | 32 | 1e-2 | 22 | 99 | 57 (1) | 59 (2) | 45 (2) | 51 (2) | 49 (2) |
| GN200-D | 32 | 1e-5 | 436 | 1283 | 299 (1) | 260 (2) | 316 (2) | 231 (2) | 239 (2) |
| GN200-D | 32 | 1e-8 | ≥ 5000 | 2905 | 2528 (1) | 4651 (2) | ≥ 5000 (2) | 4170 (2) | 4071 (2) |
| Adam | 64 | 1e-2 | 6 / 7 / 6 | 10 / 7 / 8 | 78 / 57 / 76 (1) | 16 / 11 / 14 (2) | 11 / 9 / 9 (2) | 16 / 11 / 14 (2) | 16 / 11 / 14 (2) |
| Adam | 64 | 1e-5 | 94 / 106 / 91 | 65 / 77 / 68 | 54 / 53 / 56 (1) | 51 / 61 / 51 (2) | 65 / 76 / 68 (2) | 50 / 52 / 45 (2) | 49 / 52 / 45 (2) |
| Adam | 64 | 1e-8 | 2563 / 2915 / 2553 | 765 / 866 / 762 | 558 / 598 / 726 (1) | 1404 / 1526 / 1336 (2) | 1721 / 2096 / 1796 (2) | 1171 / 1331 / 1196 (2) | 1231 / 1328 / 1210 (2) |
| Adam, one epoch | 64 | 1e-2 | 6 / 7 / 6 | 11 / 12 / 11 | 99 / 97 / 101 (1) | 21 / 21 / 21 (2) | 13 / 14 / 14 (2) | 20 / 20 / 20 (2) | 20 / 20 / 20 (2) |
| Adam, one epoch | 64 | 1e-5 | 58 / 65 / 53 | 216 / 231 / 241 | 72 / 69 / 90 (1) | 53 / 60 / 66 (2) | 57 / 56 / 58 (2) | 51 / 55 / 60 (2) | 51 / 54 / 59 (2) |
| Adam, one epoch | 64 | 1e-8 | 953 / 1273 / 907 | 2419 / 2045 / 2116 | 605 / 615 / 687 (1) | 558 / 765 / 573 (2) | 761 / 960 / 733 (2) | 562 / 686 / 518 (2) | 568 / 651 / 542 (2) |
| GN-D, N = 100 | 64 | 1e-2 | 17 / 18 / 17 | 38 / 38 / 43 | 58 / 54 / 68 (1) | 28 / 25 / 31 (2) | 22 / 20 / 24 (2) | 27 / 23 / 28 (2) | 29 / 22 / 27 (2) |
| GN-D, N = 100 | 64 | 1e-5 | 294 / 355 / 286 | 647 / 673 / 685 | 229 / 217 / 275 (1) | 165 / 197 / 167 (2) | 230 / 251 / 221 (2) | 161 / 170 / 164 (2) | 152 / 173 / 169 (2) |
| GN-D, N = 100 | 64 | 1e-8 | ≥ 5000 / ≥ 5000 / ≥ 5000 | 2723 / 2520 / 4135 | 1857 / 2206 / 2595 (1) | 3761 / 4122 / 3796 (2) | 4818 / ≥ 5000 / 4695 (2) | 3191 / 3806 / 3397 (2) | 3221 / 3773 / 3048 (2) |
| GN200-D | 64 | 1e-2 | 18 / 20 / 18 | 50 / 44 / 45 | 59 / 51 / 73 (1) | 31 / 25 / 32 (2) | 27 / 26 / 27 (2) | 28 / 26 / 29 (2) | 28 / 26 / 29 (2) |
| GN200-D | 64 | 1e-5 | 345 / 416 / 323 | 565 / 567 / 684 | 231 / 229 / 272 (1) | 200 / 219 / 212 (2) | 262 / 288 / 241 (2) | 186 / 207 / 187 (2) | 187 / 208 / 187 (2) |
| GN200-D | 64 | 1e-8 | ≥ 5000 / ≥ 5000 / ≥ 5000 | 2432 / 2601 / 3193 | 2203 / 2509 / 2865 (1) | 4754 / ≥ 5000 / 4634 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (2) | 4366 / 4846 / 4275 (2) | 4437 / ≥ 5000 / 4304 (2) |

| run | s | λ | (a) Mex | (a) Mspan | (a) Mpod | (b) Mfit | (b) Mprobe | (c) Mex | (c) Mspan | (c) Mpod | (c) Mfit | (c) Mprobe | Mspan as good | Mpod as good |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam | 32 | 1e-8 | (yes) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 32 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 32 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 32 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 32 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN200-D | 32 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN200-D | 32 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) |
| Adam | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam | 64 | 1e-8 | (yes) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| Adam, one epoch | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN-D, N = 100 | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) |
| GN200-D | 64 | 1e-5 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) | (yes) |
| GN200-D | 64 | 1e-8 | (no) | (no) | (no) | (no) | (no) | (yes) | (yes) | (yes) | (yes) | (yes) | (no) | (no) |

### HM2 (judged): the L² error after 1,000 steps of gradient descent, one α per arm

| run | s | M0 | Mex (α), half of M0's? | Mspan (α), half of M0's? | Mpod (α), half of M0's? | Mfit (α), half of M0's? | Mprobe (α), half of M0's? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 8.00e-3 | 6.90e-3 (0.5), no | 5.94e-3 (1.5), no | 6.80e-3 (2), no | 5.93e-3 (1.5), no | 5.93e-3 (1.5), no |
| Adam, one epoch | 32 | 3.53e-1 | 3.59e-1 (0.5), no | 5.23e-1 (1.5), no | 6.74e-1 (2), no | 4.98e-1 (1.5), no | 4.97e-1 (1.5), no |
| GN-D, N = 100 | 32 | 8.68e-2 | 8.18e-2 (0.5), no | 7.32e-2 (1.5), no | 6.60e-2 (2), no | 7.28e-2 (1.5), no | 7.27e-2 (1.5), no |
| GN200-D | 32 | 3.38e-2 | 3.28e-2 (0.5), no | 3.02e-2 (1.5), no | 2.78e-2 (2), no | 3.02e-2 (1.5), no | 3.02e-2 (1.5), no |
| Adam | 64 | 4.88e-3 / 5.44e-3 / 4.83e-3 | 4.51e-3 / 5.06e-3 / 4.46e-3 (0.5), no | 4.13e-3 / 4.68e-3 / 4.11e-3 (1.5), no | 4.32e-3 / 4.85e-3 / 4.28e-3 (2), no | 4.12e-3 / 4.67e-3 / 4.09e-3 (1.5), no | 4.12e-3 / 4.67e-3 / 4.09e-3 (1.5), no |
| Adam, one epoch | 64 | 2.39e-1 / 1.90e-1 / 2.81e-1 | 2.44e-1 / 1.62e-1 / 3.05e-1 (0.5), no | 3.81e-1 / 1.50e-1 / 4.65e-1 (1.5), no | 5.06e-1 / 1.47e-1 / 6.05e-1 (2), no | 3.57e-1 / 1.43e-1 / 4.42e-1 (1.5), no | 3.56e-1 / 1.43e-1 / 4.41e-1 (1.5), no |
| GN-D, N = 100 | 64 | 6.08e-2 / 7.81e-2 / 6.01e-2 | 5.31e-2 / 7.08e-2 / 5.19e-2 (0.5), no | 4.00e-2 / 5.77e-2 / 3.99e-2 (1.5), no | 3.49e-2 / 4.43e-2 / 3.54e-2 (2), no | 4.05e-2 / 5.83e-2 / 4.00e-2 (1.5), no | 4.05e-2 / 5.83e-2 / 4.02e-2 (1.5), no |
| GN200-D | 64 | 2.56e-2 / 3.17e-2 / 2.51e-2 | 2.39e-2 / 3.00e-2 / 2.33e-2 (0.5), no | 2.09e-2 / 2.68e-2 / 2.10e-2 (1.5), no | 2.05e-2 / 2.45e-2 / 2.16e-2 (2), no | 2.09e-2 / 2.68e-2 / 2.09e-2 (1.5), no | 2.09e-2 / 2.68e-2 / 2.09e-2 (1.5), no |

### HM2, not judged: the L² error after 1,000 steps of gradient descent, each run and grid's best α

| run | s | M0 | Mex (α), half of M0's? | Mspan (α), half of M0's? | Mpod (α), half of M0's? | Mfit (α), half of M0's? | Mprobe (α), half of M0's? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 8.00e-3 | 6.48e-3 (1), no | 5.94e-3 (1.5), no | 6.51e-3 (1.5), no | 5.93e-3 (1.5), no | 5.93e-3 (1.5), no |
| Adam, one epoch | 32 | 3.53e-1 | 3.59e-1 (0.5), no | 3.38e-1 (0.5), no | 3.36e-1 (0.5), no | 3.38e-1 (0.5), no | 3.38e-1 (0.5), no |
| GN-D, N = 100 | 32 | 8.68e-2 | 8.18e-2 (0.5), no | 7.32e-2 (1.5), no | 6.60e-2 (2), no | 7.28e-2 (1.5), no | 7.27e-2 (1.5), no |
| GN200-D | 32 | 3.38e-2 | 3.28e-2 (0.5), no | 3.02e-2 (1.5), no | 2.78e-2 (2), no | 3.02e-2 (1.5), no | 3.02e-2 (1.5), no |
| Adam | 64 | 4.88e-3 / 5.44e-3 / 4.83e-3 | 4.51e-3 / 5.06e-3 / 4.46e-3 (0.5), no | 4.01e-3 / 4.49e-3 / 4.01e-3 (2), no | 4.32e-3 / 4.85e-3 / 4.28e-3 (2), no | 3.95e-3 / 4.44e-3 / 3.95e-3 (2), no | 3.96e-3 / 4.44e-3 / 3.95e-3 (2), no |
| Adam, one epoch | 64 | 2.39e-1 / 1.90e-1 / 2.81e-1 | 2.44e-1 / 1.62e-1 / 3.05e-1 (0.5), no | 2.22e-1 / 1.56e-1 / 2.77e-1 (0.5), no | 2.19e-1 / 1.53e-1 / 2.76e-1 (0.5), no | 2.22e-1 / 1.58e-1 / 2.76e-1 (0.5), no | 2.22e-1 / 1.58e-1 / 2.76e-1 (0.5), no |
| GN-D, N = 100 | 64 | 6.08e-2 / 7.81e-2 / 6.01e-2 | 5.20e-2 / 7.49e-2 / 4.79e-2 (1), no | 4.00e-2 / 5.77e-2 / 3.99e-2 (1.5), no | 3.49e-2 / 4.43e-2 / 3.54e-2 (2), no | 4.05e-2 / 5.83e-2 / 4.00e-2 (1.5), no | 4.05e-2 / 5.83e-2 / 4.02e-2 (1.5), no |
| GN200-D | 64 | 2.56e-2 / 3.17e-2 / 2.51e-2 | 2.35e-2 / 3.06e-2 / 2.23e-2 (1), no | 2.09e-2 / 2.68e-2 / 2.10e-2 (1.5), no | 2.05e-2 / 2.45e-2 / 2.16e-2 (2), no | 2.09e-2 / 2.68e-2 / 2.09e-2 (1.5), no | 2.09e-2 / 2.68e-2 / 2.09e-2 (1.5), no |

### The labels' tolerance τ: white iterations at the best α

| run | s | λ | τ | Mpod (α) | Mspan (α) | Mspan, c = 1 (α) | Mfit (α) | Mprobe (α) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 32 | 1e-5 | 1e-2 | 73 (2) | 51 (2) | 157 (0.5) | 49 (2) | 52 (2) |
| Adam | 32 | 1e-5 | 1e-4 | 52 (1) | 50 (1) | 181 (0.5) | 51 (1) | 50 (1) |
| Adam | 32 | 1e-5 | 1e-6 | 52 (0.5) | 70 (1) | 116 (0.5) | 66 (0.5) | 54 (1) |
| Adam | 32 | 1e-8 | 1e-2 | 2055 (3) | 1362 (3) | 4902 (0.5) | 1084 (3) | 1102 (3) |
| Adam | 32 | 1e-8 | 1e-4 | 1126 (2) | 380 (2) | ≥ 5000 (0.5) | 395 (2) | 396 (2) |
| Adam | 32 | 1e-8 | 1e-6 | 596 (1.5) | 638 (1) | 4274 (0.5) | 505 (1) | 511 (1.5) |
| Adam, one epoch | 32 | 1e-5 | 1e-2 | 69 (1) | 60 (1) | 108 (0.5) | 67 (0.5) | 66 (1) |
| Adam, one epoch | 32 | 1e-5 | 1e-4 | 65 (0.5) | 74 (0.5) | 134 (0.5) | 67 (0.5) | 70 (0.5) |
| Adam, one epoch | 32 | 1e-5 | 1e-6 | 73 (0.5) | 80 (0.5) | 113 (0.5) | 80 (0.5) | 71 (0.5) |
| Adam, one epoch | 32 | 1e-8 | 1e-2 | 1638 (3) | 1200 (3) | 3559 (0.5) | 1235 (2) | 1240 (2) |
| Adam, one epoch | 32 | 1e-8 | 1e-4 | 1116 (1.5) | 981 (1) | 4663 (0.5) | 954 (1) | 942 (1) |
| Adam, one epoch | 32 | 1e-8 | 1e-6 | 780 (1) | 1429 (1) | 3948 (0.5) | 1350 (0.5) | 1147 (1) |
| GN-D, N = 100 | 32 | 1e-5 | 1e-2 | 292 (2) | 220 (2) | 598 (0.5) | 197 (2) | 207 (2) |
| GN-D, N = 100 | 32 | 1e-5 | 1e-4 | 217 (1) | 260 (1) | 745 (0.5) | 219 (1) | 245 (1) |
| GN-D, N = 100 | 32 | 1e-5 | 1e-6 | 230 (0.5) | 260 (1) | 745 (0.5) | 219 (1) | 245 (1) |
| GN-D, N = 100 | 32 | 1e-8 | 1e-2 | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) |
| GN-D, N = 100 | 32 | 1e-8 | 1e-4 | ≥ 5000 (0.5) | 3426 (2) | ≥ 5000 (0.5) | 3277 (2) | 2735 (2) |
| GN-D, N = 100 | 32 | 1e-8 | 1e-6 | 3811 (1.5) | 3426 (2) | ≥ 5000 (0.5) | 3277 (2) | 2735 (2) |
| GN200-D | 32 | 1e-5 | 1e-2 | 330 (2) | 248 (2) | 632 (0.5) | 227 (2) | 222 (2) |
| GN200-D | 32 | 1e-5 | 1e-4 | 247 (1) | 244 (1) | 822 (0.5) | 235 (1) | 238 (1) |
| GN200-D | 32 | 1e-5 | 1e-6 | 225 (0.5) | 299 (0.5) | 640 (0.5) | 286 (0.5) | 250 (1) |
| GN200-D | 32 | 1e-8 | 1e-2 | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) | ≥ 5000 (0.5) |
| GN200-D | 32 | 1e-8 | 1e-4 | ≥ 5000 (0.5) | 2619 (2) | ≥ 5000 (0.5) | 2668 (2) | 2474 (2) |
| GN200-D | 32 | 1e-8 | 1e-6 | 3574 (1.5) | 3327 (1) | ≥ 5000 (0.5) | 2841 (1) | 2879 (1.5) |
| Adam | 64 | 1e-5 | 1e-2 | 52 / 62 / 52 (3) | 45 / 48 / 41 (2) | 107 / 127 / 107 (0.5) | 30 / 32 / 29 (3) | 29 / 33 / 31 (3) |
| Adam | 64 | 1e-5 | 1e-4 | 32 / 37 / 32 (1.5) | 31 / 27 / 37 (1.5) | 131 / 153 / 131 (0.5) | 29 / 27 / 35 (1.5) | 31 / 34 / 37 (1.5) |
| Adam | 64 | 1e-5 | 1e-6 | 26 / 24 / 30 (1) | 43 / 39 / 45 (1) | 128 / 136 / 130 (0.5) | 40 / 40 / 45 (1) | 42 / 41 / 45 (1) |
| Adam | 64 | 1e-8 | 1e-2 | 1802 / 2075 / 1757 (3) | 1252 / 1440 / 1203 (3) | 3690 / 4329 / 3667 (0.5) | 993 / 1125 / 992 (3) | 995 / 1130 / 953 (3) |
| Adam | 64 | 1e-8 | 1e-4 | 1029 / 1119 / 980 (2) | 377 / 417 / 365 (2) | ≥ 5000 / ≥ 5000 / 4900 (0.5) | 346 / 385 / 335 (2) | 671 / 732 / 700 (1.5) |
| Adam | 64 | 1e-8 | 1e-6 | 561 / 621 / 558 (1.5) | 467 / 454 / 539 (1) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 417 / 360 / 548 (1.5) | 899 / 948 / 916 (1) |
| Adam, one epoch | 64 | 1e-5 | 1e-2 | 45 / 47 / 43 (3) | 42 / 45 / 43 (1.5) | 78 / 98 / 72 (0.5) | 39 / 43 / 43 (1.5) | 41 / 41 / 43 (1.5) |
| Adam, one epoch | 64 | 1e-5 | 1e-4 | 38 / 40 / 49 (1) | 50 / 49 / 50 (0.5) | 103 / 118 / 94 (0.5) | 50 / 51 / 51 (0.5) | 53 / 49 / 50 (0.5) |
| Adam, one epoch | 64 | 1e-5 | 1e-6 | 43 / 40 / 47 (0.5) | 51 / 54 / 55 (0.5) | 110 / 126 / 110 (0.5) | 52 / 54 / 58 (0.5) | 57 / 57 / 58 (0.5) |
| Adam, one epoch | 64 | 1e-8 | 1e-2 | 1444 / 1656 / 1416 (3) | 1063 / 1215 / 1035 (3) | 2746 / 3262 / 2513 (0.5) | 886 / 1005 / 868 (3) | 887 / 999 / 884 (3) |
| Adam, one epoch | 64 | 1e-8 | 1e-4 | 900 / 1000 / 906 (2) | 670 / 578 / 680 (1.5) | 3858 / 4485 / 3714 (0.5) | 626 / 599 / 787 (1.5) | 833 / 882 / 894 (1.5) |
| Adam, one epoch | 64 | 1e-8 | 1e-6 | 689 / 756 / 663 (1) | 1072 / 991 / 1187 (1) | 4385 / 4915 / 4170 (0.5) | 924 / 829 / 1045 (1) | 1134 / 1097 / 1241 (1) |
| GN-D, N = 100 | 64 | 1e-5 | 1e-2 | 219 / 247 / 206 (3) | 156 / 173 / 151 (3) | 420 / 526 / 401 (0.5) | 135 / 145 / 168 (3) | 126 / 135 / 127 (3) |
| GN-D, N = 100 | 64 | 1e-5 | 1e-4 | 155 / 172 / 152 (1.5) | 148 / 135 / 164 (1) | 570 / 664 / 543 (0.5) | 126 / 132 / 158 (1) | 145 / 154 / 165 (1) |
| GN-D, N = 100 | 64 | 1e-5 | 1e-6 | 133 / 127 / 189 (1) | 148 / 135 / 164 (1) | 570 / 664 / 543 (0.5) | 126 / 132 / 158 (1) | 145 / 154 / 165 (1) |
| GN-D, N = 100 | 64 | 1e-8 | 1e-2 | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 4899 / ≥ 5000 / 4894 (3) | 4783 / ≥ 5000 / 4637 (3) |
| GN-D, N = 100 | 64 | 1e-8 | 1e-4 | 4943 / ≥ 5000 / 4875 (3) | 3227 / 3593 / 3145 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 3109 / 3457 / 3081 (2) | 4387 / 4671 / 4204 (1.5) |
| GN-D, N = 100 | 64 | 1e-8 | 1e-6 | 3698 / 4045 / 3626 (1.5) | 3227 / 3593 / 3145 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 3109 / 3457 / 3081 (2) | 4387 / 4671 / 4204 (1.5) |
| GN200-D | 64 | 1e-5 | 1e-2 | 230 / 269 / 222 (3) | 181 / 193 / 169 (3) | 471 / 548 / 437 (0.5) | 151 / 157 / 142 (3) | 145 / 160 / 144 (3) |
| GN200-D | 64 | 1e-5 | 1e-4 | 151 / 163 / 185 (2) | 136 / 125 / 149 (1) | 673 / 767 / 620 (0.5) | 141 / 113 / 189 (1.5) | 164 / 173 / 168 (1.5) |
| GN200-D | 64 | 1e-5 | 1e-6 | 114 / 123 / 136 (1) | 207 / 185 / 237 (1) | 638 / 686 / 643 (0.5) | 183 / 166 / 218 (1) | 206 / 212 / 213 (1) |
| GN200-D | 64 | 1e-8 | 1e-2 | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) |
| GN200-D | 64 | 1e-8 | 1e-4 | ≥ 5000 / ≥ 5000 / 4888 (3) | 2658 / 2835 / 2527 (2) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 2377 / 2554 / 2277 (2) | 4772 / ≥ 5000 / 4575 (1.5) |
| GN200-D | 64 | 1e-8 | 1e-6 | 3322 / 3560 / 3179 (2) | 2521 / 2355 / 3236 (1.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) | 2350 / 2141 / 2831 (1.5) | ≥ 5000 / ≥ 5000 / ≥ 5000 (0.5) |

### Every arm: Adam, s = 32

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 1.5e5 | 108 | 98 | 114 | 94 | 1.00 | 1.5e8 | 3685 | 2045 | 3747 | 2046 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 2.0e4 | 120 | 139 | 1988 | 1307 | 0.08 | 3.1e5 | 464 | 548 | ≥ 5000 | ≥ 5000 | 0.03 | 2.23 | 4.21 | 7.81 |
| Mex | 0.5 | 2.4e4 | 67 | 58 | 187 | 177 | 0.56 | 7.5e6 | 1215 | 833 | ≥ 5000 | 3046 | 0.21 | 0.94 | 0.91 | 0.86 |
| Mex | 1 | 6.2e3 | 57 | 50 | 361 | 300 | 0.21 | 6.2e5 | 536 | 442 | ≥ 5000 | ≥ 5000 | 0.10 | 0.90 | 0.85 | 0.81 |
| Mex | 1.5 | 6.6e3 | 77 | 75 | 838 | 697 | 0.11 | 1.6e5 | 400 | 390 | ≥ 5000 | ≥ 5000 | 0.03 | 1.19 | 1.32 | 1.55 |
| Mex | 2 | 8.8e4 | 270 | 238 | 3266 | 2547 | 0.15 | 2.8e5 | 545 | 507 | ≥ 5000 | ≥ 5000 | 0.03 | 2.81 | 6.52 | 7.67 |
| Mex | 3 | 4.1e7 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 2.04 | 1.2e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.03 | 3.83 | 24.12 | 75.20 |
| Mex, shifted | 0.5 | 2.4e4 | 70 | 57 | 188 | 169 | 0.56 | 7.5e6 | 1234 | 765 | ≥ 5000 | 3041 | 0.21 | 0.94 | 0.91 | 0.86 |
| Mex, shifted | 1 | 6.2e3 | 56 | 50 | 361 | 303 | 0.21 | 6.2e5 | 520 | 437 | ≥ 5000 | ≥ 5000 | 0.10 | 0.90 | 0.85 | 0.81 |
| Mex, shifted | 1.5 | 5.6e3 | 74 | 72 | 784 | 636 | 0.11 | 1.6e5 | 395 | 378 | ≥ 5000 | ≥ 5000 | 0.03 | 1.19 | 1.32 | 1.55 |
| Mex, shifted | 2 | 1.7e4 | 125 | 126 | 1647 | 1158 | 0.09 | 2.8e5 | 549 | 508 | ≥ 5000 | ≥ 5000 | 0.03 | 2.81 | 6.49 | 7.64 |
| Mex, shifted | 3 | 8.0e4 | 198 | 228 | 3794 | 2424 | 0.07 | 3.0e7 | 3425 | 4436 | ≥ 5000 | ≥ 5000 | 0.03 | 3.93 | 21.22 | 54.18 |
| Mpod | 0.5 | 4.9e4 | 97 | 85 | 179 | 147 | 0.82 | 4.9e7 | 3177 | 1664 | ≥ 5000 | 2944 | 0.49 | 0.93 | 0.90 | 0.89 |
| Mpod | 1 | 1.9e4 | 87 | 73 | 268 | 229 | 0.63 | 1.9e7 | 2760 | 1544 | ≥ 5000 | 4491 | 0.26 | 0.91 | 0.84 | 0.83 |
| Mpod | 1.5 | 9.6e3 | 80 | 68 | 446 | 354 | 0.44 | 9.6e6 | 2492 | 1433 | ≥ 5000 | ≥ 5000 | 0.19 | 0.95 | 0.85 | 0.81 |
| Mpod | 2 | 7.5e3 | 73 | 70 | 741 | 537 | 0.28 | 6.4e6 | 2295 | 1287 | ≥ 5000 | ≥ 5000 | 0.16 | 1.05 | 0.96 | 0.85 |
| Mpod | 3 | 3.5e4 | 104 | 111 | 2068 | 1334 | 0.10 | 4.0e6 | 2055 | 1203 | ≥ 5000 | ≥ 5000 | 0.09 | 1.58 | 1.32 | 1.00 |
| Mspan | 0.5 | 4.0e4 | 91 | 74 | 175 | 145 | 0.79 | 4.0e7 | 2823 | 1509 | ≥ 5000 | 3044 | 0.43 | 0.94 | 0.91 | 0.89 |
| Mspan | 1 | 1.2e4 | 69 | 61 | 276 | 221 | 0.57 | 1.2e7 | 2267 | 1286 | ≥ 5000 | 4402 | 0.23 | 0.92 | 0.84 | 0.80 |
| Mspan | 1.5 | 4.1e3 | 58 | 57 | 460 | 356 | 0.36 | 4.0e6 | 1852 | 1140 | ≥ 5000 | ≥ 5000 | 0.18 | 0.95 | 0.81 | 0.74 |
| Mspan | 2 | 3.9e3 | 51 | 62 | 769 | 570 | 0.21 | 1.9e6 | 1599 | 1043 | ≥ 5000 | ≥ 5000 | 0.14 | 1.04 | 0.87 | 0.76 |
| Mspan | 3 | 2.4e4 | 79 | 133 | 2332 | 1670 | 0.08 | 9.0e5 | 1362 | 928 | ≥ 5000 | ≥ 5000 | 0.07 | 1.59 | 1.40 | 0.94 |
| Mspan, c = 1 | 0.5 | 1.5e5 | 157 | 130 | 152 | 127 | 1.00 | 1.5e8 | 4902 | 2534 | 4934 | 2393 | 1.00 | 0.94 | 0.92 | 0.94 |
| Mspan, c = 1 | 1 | 1.7e5 | 212 | 169 | 210 | 155 | 1.00 | 1.7e8 | ≥ 5000 | 3304 | ≥ 5000 | 3012 | 1.00 | 0.92 | 0.86 | 0.93 |
| Mspan, c = 1 | 1.5 | 2.2e5 | 314 | 240 | 315 | 217 | 1.00 | 2.2e8 | ≥ 5000 | 4494 | ≥ 5000 | 3646 | 1.00 | 0.93 | 0.85 | 0.95 |
| Mspan, c = 1 | 2 | 3.7e5 | 404 | 302 | 388 | 261 | 1.00 | 3.7e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 4400 | 1.00 | 1.00 | 0.92 | 1.00 |
| Mspan, c = 1 | 3 | 2.2e6 | 671 | 521 | 711 | 329 | 1.00 | 2.2e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 4998 | 1.00 | 1.52 | 1.35 | 1.18 |
| Mfit | 0.5 | 4.0e4 | 88 | 81 | 176 | 142 | 0.79 | 4.0e7 | 2719 | 1575 | ≥ 5000 | 2962 | 0.43 | 0.94 | 0.92 | 0.89 |
| Mfit | 1 | 1.2e4 | 70 | 65 | 263 | 218 | 0.57 | 1.1e7 | 2116 | 1221 | ≥ 5000 | 3981 | 0.23 | 0.92 | 0.85 | 0.80 |
| Mfit | 1.5 | 4.0e3 | 56 | 52 | 413 | 336 | 0.36 | 3.8e6 | 1694 | 1018 | ≥ 5000 | ≥ 5000 | 0.17 | 0.93 | 0.81 | 0.74 |
| Mfit | 2 | 3.5e3 | 49 | 55 | 680 | 529 | 0.20 | 1.6e6 | 1440 | 845 | ≥ 5000 | ≥ 5000 | 0.14 | 1.00 | 0.84 | 0.75 |
| Mfit | 3 | 1.5e4 | 96 | 109 | 1889 | 1380 | 0.08 | 5.5e5 | 1084 | 692 | ≥ 5000 | ≥ 5000 | 0.07 | 1.44 | 1.12 | 0.96 |
| Mprobe | 0.5 | 4.0e4 | 87 | 76 | 170 | 144 | 0.79 | 4.0e7 | 2815 | 1445 | ≥ 5000 | 2989 | 0.43 | 0.94 | 0.92 | 0.89 |
| Mprobe | 1 | 1.2e4 | 66 | 62 | 262 | 216 | 0.57 | 1.1e7 | 2123 | 1120 | ≥ 5000 | 4306 | 0.23 | 0.92 | 0.85 | 0.80 |
| Mprobe | 1.5 | 4.1e3 | 53 | 51 | 405 | 332 | 0.36 | 3.8e6 | 1704 | 1020 | ≥ 5000 | ≥ 5000 | 0.18 | 0.93 | 0.81 | 0.74 |
| Mprobe | 2 | 3.5e3 | 52 | 58 | 676 | 511 | 0.21 | 1.6e6 | 1429 | 918 | ≥ 5000 | ≥ 5000 | 0.14 | 1.00 | 0.84 | 0.75 |
| Mprobe | 3 | 1.5e4 | 104 | 106 | 1834 | 1343 | 0.10 | 5.5e5 | 1102 | 747 | ≥ 5000 | ≥ 5000 | 0.24 | 1.43 | 1.09 | 0.95 |

### Every arm: Adam, one epoch, s = 32

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 1.0e5 | 81 | 70 | 81 | 66 | 1.00 | 1.0e8 | 2627 | 1148 | 2651 | 1109 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 8.4e5 | 424 | 474 | 2382 | 1467 | 0.66 | 8.5e6 | 2550 | 1831 | ≥ 5000 | ≥ 5000 | 0.31 | 1.79 | 1.99 | 3.05 |
| Mex | 0.5 | 3.1e4 | 72 | 65 | 151 | 132 | 0.72 | 1.0e7 | 1316 | 620 | 4712 | 2026 | 0.25 | 1.01 | 0.99 | 1.02 |
| Mex | 1 | 3.3e4 | 122 | 110 | 376 | 302 | 0.67 | 2.2e6 | 1146 | 587 | ≥ 5000 | 4626 | 0.06 | 1.12 | 1.13 | 1.46 |
| Mex | 1.5 | 2.3e5 | 373 | 329 | 1309 | 902 | 0.73 | 3.1e6 | 1622 | 1034 | ≥ 5000 | ≥ 5000 | 0.03 | 1.57 | 1.48 | 2.48 |
| Mex | 2 | 3.7e6 | 1386 | 1212 | ≥ 5000 | 3156 | 0.74 | 1.6e7 | 3899 | 2353 | ≥ 5000 | ≥ 5000 | 0.08 | 1.89 | 2.22 | 3.46 |
| Mex | 3 | 1.7e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 3.37 | 6.8e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.41 | 1.93 | 2.43 | 5.35 |
| Mex, shifted | 0.5 | 3.1e4 | 73 | 66 | 151 | 127 | 0.72 | 1.0e7 | 1321 | 635 | 4779 | 1978 | 0.25 | 1.01 | 0.99 | 1.02 |
| Mex, shifted | 1 | 3.3e4 | 122 | 106 | 382 | 303 | 0.67 | 2.2e6 | 1131 | 671 | ≥ 5000 | 4439 | 0.06 | 1.12 | 1.13 | 1.46 |
| Mex, shifted | 1.5 | 1.8e5 | 319 | 277 | 1149 | 809 | 0.72 | 3.1e6 | 1580 | 969 | ≥ 5000 | ≥ 5000 | 0.03 | 1.57 | 1.48 | 2.48 |
| Mex, shifted | 2 | 7.2e5 | 494 | 462 | 2141 | 1447 | 0.71 | 1.6e7 | 3865 | 2381 | ≥ 5000 | ≥ 5000 | 0.08 | 1.89 | 2.22 | 3.45 |
| Mex, shifted | 3 | 3.1e6 | 555 | 615 | 3728 | 2038 | 0.61 | 1.3e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.30 | 1.92 | 2.46 | 5.32 |
| Mpod | 0.5 | 3.4e4 | 73 | 62 | 129 | 107 | 0.73 | 3.4e7 | 2386 | 1009 | 4252 | 1722 | 0.54 | 1.00 | 0.98 | 0.95 |
| Mpod | 1 | 2.7e4 | 69 | 74 | 199 | 165 | 0.55 | 1.4e7 | 2109 | 869 | ≥ 5000 | 2386 | 0.26 | 1.03 | 1.00 | 1.08 |
| Mpod | 1.5 | 5.4e4 | 91 | 92 | 343 | 254 | 0.45 | 1.0e7 | 1946 | 845 | ≥ 5000 | 3435 | 0.12 | 1.08 | 1.08 | 1.54 |
| Mpod | 2 | 1.3e5 | 114 | 118 | 571 | 416 | 0.42 | 8.1e6 | 1844 | 807 | ≥ 5000 | 4696 | 0.05 | 1.16 | 1.15 | 1.91 |
| Mpod | 3 | 1.0e6 | 199 | 216 | 1684 | 923 | 0.49 | 6.2e6 | 1638 | 786 | ≥ 5000 | ≥ 5000 | 0.02 | 1.37 | 1.31 | 2.36 |
| Mspan | 0.5 | 3.3e4 | 67 | 63 | 130 | 111 | 0.73 | 2.8e7 | 2149 | 958 | 4059 | 1703 | 0.48 | 1.01 | 0.98 | 0.96 |
| Mspan | 1 | 2.5e4 | 60 | 68 | 220 | 169 | 0.55 | 8.4e6 | 1777 | 808 | ≥ 5000 | 2601 | 0.20 | 1.04 | 1.00 | 1.06 |
| Mspan | 1.5 | 4.1e4 | 68 | 96 | 352 | 271 | 0.48 | 4.2e6 | 1540 | 660 | ≥ 5000 | 3565 | 0.08 | 1.10 | 1.09 | 1.48 |
| Mspan | 2 | 1.1e5 | 90 | 140 | 617 | 450 | 0.49 | 3.0e6 | 1368 | 649 | ≥ 5000 | 4518 | 0.03 | 1.22 | 1.23 | 1.99 |
| Mspan | 3 | 1.2e6 | 160 | 340 | 2116 | 1255 | 0.56 | 5.2e6 | 1200 | 960 | ≥ 5000 | ≥ 5000 | 0.02 | 1.56 | 1.52 | 2.92 |
| Mspan, c = 1 | 0.5 | 1.0e5 | 108 | 86 | 108 | 91 | 0.90 | 1.0e8 | 3559 | 1436 | 3544 | 1426 | 0.99 | 1.00 | 0.97 | 0.96 |
| Mspan, c = 1 | 1 | 1.2e5 | 153 | 112 | 145 | 122 | 0.90 | 1.2e8 | 4691 | 1782 | 4754 | 1827 | 0.99 | 1.03 | 0.96 | 1.00 |
| Mspan, c = 1 | 1.5 | 2.1e5 | 228 | 160 | 206 | 164 | 0.91 | 2.1e8 | ≥ 5000 | 2700 | ≥ 5000 | 2360 | 0.99 | 1.08 | 1.03 | 1.30 |
| Mspan, c = 1 | 2 | 5.0e5 | 311 | 231 | 305 | 212 | 0.92 | 5.0e8 | ≥ 5000 | 3751 | ≥ 5000 | 2545 | 1.00 | 1.16 | 1.13 | 1.70 |
| Mspan, c = 1 | 3 | 3.9e6 | 627 | 428 | 615 | 309 | 0.93 | 3.9e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 2361 | 1.00 | 1.40 | 1.35 | 2.18 |
| Mfit | 0.5 | 3.4e4 | 67 | 58 | 120 | 104 | 0.74 | 2.7e7 | 2090 | 841 | 4133 | 1691 | 0.48 | 1.00 | 0.98 | 0.96 |
| Mfit | 1 | 2.4e4 | 74 | 73 | 200 | 164 | 0.56 | 8.1e6 | 1672 | 777 | ≥ 5000 | 2500 | 0.20 | 1.03 | 0.99 | 1.04 |
| Mfit | 1.5 | 3.7e4 | 89 | 94 | 324 | 263 | 0.49 | 3.7e6 | 1450 | 605 | ≥ 5000 | 3365 | 0.08 | 1.08 | 1.08 | 1.41 |
| Mfit | 2 | 8.4e4 | 122 | 128 | 560 | 430 | 0.49 | 2.3e6 | 1235 | 602 | ≥ 5000 | 4051 | 0.03 | 1.18 | 1.19 | 1.90 |
| Mfit | 3 | 7.4e5 | 246 | 288 | 1780 | 1062 | 0.56 | 3.2e6 | 1296 | 837 | ≥ 5000 | ≥ 5000 | 0.02 | 1.52 | 1.45 | 2.72 |
| Mprobe | 0.5 | 3.4e4 | 67 | 57 | 129 | 109 | 0.74 | 2.7e7 | 2056 | 844 | 4072 | 1540 | 0.48 | 1.00 | 0.98 | 0.96 |
| Mprobe | 1 | 2.4e4 | 66 | 64 | 194 | 160 | 0.57 | 8.1e6 | 1730 | 748 | ≥ 5000 | 2379 | 0.21 | 1.03 | 0.99 | 1.04 |
| Mprobe | 1.5 | 3.6e4 | 91 | 89 | 332 | 253 | 0.49 | 3.6e6 | 1413 | 699 | ≥ 5000 | 3400 | 0.08 | 1.08 | 1.07 | 1.41 |
| Mprobe | 2 | 8.3e4 | 124 | 134 | 543 | 412 | 0.49 | 2.3e6 | 1240 | 581 | ≥ 5000 | 4312 | 0.03 | 1.17 | 1.19 | 1.90 |
| Mprobe | 3 | 7.2e5 | 261 | 288 | 1740 | 1069 | 0.56 | 3.2e6 | 1259 | 834 | ≥ 5000 | ≥ 5000 | 0.04 | 1.51 | 1.45 | 2.71 |

### Every arm: GN-D, N = 100, s = 32

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 8.0e6 | 447 | 399 | 443 | 392 | 1.00 | 8.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 1.9e6 | 1010 | 1043 | ≥ 5000 | ≥ 5000 | 0.13 | 5.4e6 | 2699 | 2417 | ≥ 5000 | ≥ 5000 | 0.25 | 1.67 | 3.26 | 7.40 |
| Mex | 0.5 | 1.3e6 | 269 | 271 | 814 | 667 | 0.44 | 4.6e8 | ≥ 5000 | 3605 | ≥ 5000 | ≥ 5000 | 0.20 | 0.99 | 0.98 | 0.94 |
| Mex | 1 | 3.0e5 | 239 | 316 | 1935 | 1391 | 0.19 | 3.7e7 | 3451 | 2591 | ≥ 5000 | ≥ 5000 | 0.12 | 1.02 | 1.03 | 0.96 |
| Mex | 1.5 | 2.1e5 | 456 | 474 | ≥ 5000 | 3900 | 0.10 | 6.7e6 | 2992 | 2688 | ≥ 5000 | ≥ 5000 | 0.07 | 1.21 | 1.47 | 1.69 |
| Mex | 2 | 1.5e6 | 1382 | 1393 | ≥ 5000 | ≥ 5000 | 0.08 | 1.3e7 | 4118 | 3658 | ≥ 5000 | ≥ 5000 | 0.17 | 1.35 | 2.11 | 3.63 |
| Mex | 3 | 4.0e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 4.99 | 1.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.25 | 1.45 | 2.11 | 5.46 |
| Mex, shifted | 0.5 | 1.3e6 | 253 | 266 | 832 | 653 | 0.44 | 4.6e8 | ≥ 5000 | 3570 | ≥ 5000 | ≥ 5000 | 0.20 | 0.99 | 0.98 | 0.94 |
| Mex, shifted | 1 | 3.0e5 | 239 | 289 | 1937 | 1396 | 0.19 | 3.7e7 | 3429 | 2619 | ≥ 5000 | ≥ 5000 | 0.12 | 1.02 | 1.03 | 0.96 |
| Mex, shifted | 1.5 | 2.1e5 | 444 | 475 | ≥ 5000 | 4112 | 0.10 | 6.7e6 | 3080 | 2664 | ≥ 5000 | ≥ 5000 | 0.07 | 1.21 | 1.47 | 1.69 |
| Mex, shifted | 2 | 1.4e6 | 1280 | 1291 | ≥ 5000 | ≥ 5000 | 0.07 | 1.3e7 | 4224 | 3670 | ≥ 5000 | ≥ 5000 | 0.17 | 1.35 | 2.11 | 3.63 |
| Mex, shifted | 3 | 1.7e7 | 3830 | 4340 | ≥ 5000 | ≥ 5000 | 0.13 | 9.1e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.25 | 1.45 | 2.12 | 5.55 |
| Mpod | 0.5 | 2.5e6 | 393 | 338 | 725 | 584 | 0.65 | 2.5e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.49 | 0.98 | 0.97 | 0.94 |
| Mpod | 1 | 8.1e5 | 357 | 300 | 1145 | 888 | 0.40 | 8.1e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.25 | 0.96 | 0.93 | 0.86 |
| Mpod | 1.5 | 2.7e5 | 321 | 293 | 1871 | 1334 | 0.23 | 2.7e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.16 | 0.93 | 0.89 | 0.79 |
| Mpod | 2 | 1.1e5 | 292 | 273 | 3141 | 2011 | 0.13 | 1.1e8 | ≥ 5000 | 4875 | ≥ 5000 | ≥ 5000 | 0.14 | 0.91 | 0.85 | 0.76 |
| Mpod | 3 | 2.3e5 | 363 | 357 | ≥ 5000 | 4296 | 0.04 | 6.6e7 | ≥ 5000 | 4586 | ≥ 5000 | ≥ 5000 | 0.12 | 1.02 | 1.15 | 0.95 |
| Mspan | 0.5 | 2.0e6 | 355 | 300 | 720 | 585 | 0.59 | 2.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.42 | 0.99 | 0.98 | 0.94 |
| Mspan | 1 | 5.0e5 | 290 | 248 | 1195 | 901 | 0.32 | 5.0e8 | ≥ 5000 | 4614 | ≥ 5000 | ≥ 5000 | 0.20 | 0.98 | 0.95 | 0.88 |
| Mspan | 1.5 | 1.4e5 | 249 | 234 | 2094 | 1461 | 0.17 | 1.3e8 | ≥ 5000 | 4062 | ≥ 5000 | ≥ 5000 | 0.14 | 0.97 | 0.96 | 0.84 |
| Mspan | 2 | 7.1e4 | 220 | 258 | 3651 | 2249 | 0.08 | 3.9e7 | ≥ 5000 | 3629 | ≥ 5000 | ≥ 5000 | 0.13 | 1.02 | 1.11 | 0.95 |
| Mspan | 3 | 3.7e5 | 454 | 537 | ≥ 5000 | ≥ 5000 | 0.02 | 2.6e7 | ≥ 5000 | 3580 | ≥ 5000 | ≥ 5000 | 0.10 | 1.17 | 1.90 | 2.44 |
| Mspan, c = 1 | 0.5 | 8.0e6 | 598 | 499 | 585 | 491 | 0.99 | 8.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.99 | 0.98 | 0.97 |
| Mspan, c = 1 | 1 | 8.1e6 | 773 | 648 | 763 | 625 | 0.99 | 8.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.98 | 0.96 | 0.97 |
| Mspan, c = 1 | 1.5 | 8.4e6 | 1096 | 909 | 1065 | 782 | 0.99 | 8.4e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.97 | 0.95 | 0.98 |
| Mspan, c = 1 | 2 | 9.1e6 | 1547 | 1243 | 1579 | 1009 | 0.99 | 9.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.97 | 0.97 | 1.05 |
| Mspan, c = 1 | 3 | 4.3e7 | 3104 | 2353 | 3019 | 1403 | 0.99 | 4.3e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 1.04 | 1.10 | 1.25 |
| Mfit | 0.5 | 2.0e6 | 348 | 308 | 711 | 572 | 0.59 | 2.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.42 | 0.99 | 0.98 | 0.94 |
| Mfit | 1 | 5.2e5 | 263 | 247 | 1122 | 867 | 0.33 | 5.0e8 | ≥ 5000 | 4484 | ≥ 5000 | ≥ 5000 | 0.20 | 0.98 | 0.95 | 0.88 |
| Mfit | 1.5 | 1.6e5 | 223 | 229 | 1944 | 1328 | 0.17 | 1.3e8 | ≥ 5000 | 3815 | ≥ 5000 | ≥ 5000 | 0.14 | 0.97 | 0.95 | 0.84 |
| Mfit | 2 | 7.2e4 | 197 | 231 | 3411 | 2066 | 0.08 | 3.6e7 | ≥ 5000 | 3566 | ≥ 5000 | ≥ 5000 | 0.13 | 1.01 | 1.05 | 0.91 |
| Mfit | 3 | 2.7e5 | 356 | 497 | ≥ 5000 | ≥ 5000 | 0.02 | 1.8e7 | ≥ 5000 | 3194 | ≥ 5000 | ≥ 5000 | 0.09 | 1.18 | 1.79 | 2.24 |
| Mprobe | 0.5 | 2.0e6 | 341 | 318 | 712 | 571 | 0.60 | 2.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.42 | 0.99 | 0.98 | 0.94 |
| Mprobe | 1 | 5.3e5 | 277 | 241 | 1126 | 876 | 0.33 | 5.0e8 | ≥ 5000 | 4554 | ≥ 5000 | ≥ 5000 | 0.20 | 0.98 | 0.96 | 0.88 |
| Mprobe | 1.5 | 1.6e5 | 226 | 225 | 1904 | 1333 | 0.17 | 1.3e8 | ≥ 5000 | 3757 | ≥ 5000 | ≥ 5000 | 0.14 | 0.97 | 0.95 | 0.84 |
| Mprobe | 2 | 7.3e4 | 207 | 223 | 3335 | 2067 | 0.08 | 3.6e7 | ≥ 5000 | 3383 | ≥ 5000 | ≥ 5000 | 0.14 | 1.01 | 1.04 | 0.90 |
| Mprobe | 3 | 2.5e5 | 379 | 470 | ≥ 5000 | ≥ 5000 | 0.03 | 1.7e7 | ≥ 5000 | 3023 | ≥ 5000 | ≥ 5000 | 0.47 | 1.18 | 1.75 | 2.17 |

### Every arm: GN200-D, s = 32

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 1.5e7 | 502 | 436 | 496 | 447 | 1.00 | 1.5e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 5.0e6 | 1127 | 1283 | ≥ 5000 | ≥ 5000 | 0.31 | 1.6e7 | 2924 | 2905 | ≥ 5000 | ≥ 5000 | 0.17 | 4.18 | 19.85 | 26.26 |
| Mex | 0.5 | 2.0e6 | 273 | 294 | 927 | 747 | 0.40 | 7.2e8 | ≥ 5000 | 3639 | ≥ 5000 | ≥ 5000 | 0.34 | 0.98 | 0.99 | 0.97 |
| Mex | 1 | 4.0e5 | 242 | 299 | 2054 | 1532 | 0.15 | 4.8e7 | 3140 | 2528 | ≥ 5000 | ≥ 5000 | 0.23 | 1.01 | 1.12 | 1.00 |
| Mex | 1.5 | 2.4e5 | 388 | 476 | ≥ 5000 | 4154 | 0.07 | 6.8e6 | 2389 | 2281 | ≥ 5000 | ≥ 5000 | 0.10 | 1.22 | 1.46 | 1.71 |
| Mex | 2 | 1.9e6 | 1092 | 1242 | ≥ 5000 | ≥ 5000 | 0.11 | 1.1e7 | 2764 | 3151 | ≥ 5000 | ≥ 5000 | 0.13 | 1.37 | 1.91 | 3.24 |
| Mex | 3 | 7.6e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 3.78 | 2.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.17 | 1.53 | 2.83 | 7.18 |
| Mex, shifted | 0.5 | 2.0e6 | 283 | 275 | 925 | 749 | 0.40 | 7.2e8 | ≥ 5000 | 3811 | ≥ 5000 | ≥ 5000 | 0.34 | 0.98 | 0.99 | 0.97 |
| Mex, shifted | 1 | 4.0e5 | 252 | 274 | 2031 | 1589 | 0.15 | 4.8e7 | 3135 | 2431 | ≥ 5000 | ≥ 5000 | 0.23 | 1.01 | 1.12 | 1.00 |
| Mex, shifted | 1.5 | 2.4e5 | 389 | 488 | ≥ 5000 | 4111 | 0.07 | 6.8e6 | 2386 | 2369 | ≥ 5000 | ≥ 5000 | 0.10 | 1.22 | 1.46 | 1.71 |
| Mex, shifted | 2 | 1.8e6 | 1115 | 1219 | ≥ 5000 | ≥ 5000 | 0.10 | 1.1e7 | 2677 | 3033 | ≥ 5000 | ≥ 5000 | 0.13 | 1.37 | 1.91 | 3.24 |
| Mex, shifted | 3 | 4.2e7 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.31 | 2.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.17 | 1.52 | 2.82 | 7.13 |
| Mpod | 0.5 | 4.8e6 | 456 | 387 | 796 | 661 | 0.66 | 4.8e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.52 | 0.96 | 0.95 | 0.96 |
| Mpod | 1 | 1.6e6 | 399 | 341 | 1330 | 1023 | 0.41 | 1.6e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.36 | 0.90 | 0.92 | 0.91 |
| Mpod | 1.5 | 5.6e5 | 363 | 326 | 2168 | 1604 | 0.24 | 5.6e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.32 | 0.83 | 0.90 | 0.86 |
| Mpod | 2 | 2.6e5 | 330 | 316 | 3440 | 2341 | 0.13 | 2.6e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.31 | 0.81 | 0.89 | 0.82 |
| Mpod | 3 | 5.4e5 | 415 | 411 | ≥ 5000 | ≥ 5000 | 0.03 | 1.4e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.23 | 0.84 | 1.00 | 0.86 |
| Mspan | 0.5 | 3.9e6 | 397 | 349 | 821 | 681 | 0.62 | 3.9e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.48 | 0.97 | 0.97 | 0.96 |
| Mspan | 1 | 1.1e6 | 318 | 289 | 1314 | 1013 | 0.35 | 1.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.34 | 0.93 | 0.96 | 0.92 |
| Mspan | 1.5 | 3.0e5 | 291 | 257 | 2239 | 1566 | 0.18 | 3.0e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.31 | 0.90 | 0.98 | 0.89 |
| Mspan | 2 | 1.2e5 | 248 | 260 | 3866 | 2482 | 0.09 | 9.6e7 | ≥ 5000 | 4651 | ≥ 5000 | ≥ 5000 | 0.29 | 0.92 | 1.04 | 0.91 |
| Mspan | 3 | 4.2e5 | 341 | 520 | ≥ 5000 | ≥ 5000 | 0.02 | 3.6e7 | ≥ 5000 | 4604 | ≥ 5000 | ≥ 5000 | 0.18 | 1.08 | 1.49 | 1.63 |
| Mspan, c = 1 | 0.5 | 1.5e7 | 632 | 548 | 653 | 540 | 1.00 | 1.5e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.97 | 0.96 | 0.99 |
| Mspan, c = 1 | 1 | 1.5e7 | 861 | 755 | 893 | 710 | 1.00 | 1.5e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.92 | 0.93 | 0.98 |
| Mspan, c = 1 | 1.5 | 1.7e7 | 1272 | 1076 | 1270 | 930 | 1.00 | 1.7e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.86 | 0.91 | 1.00 |
| Mspan, c = 1 | 2 | 2.0e7 | 1741 | 1478 | 1770 | 1202 | 1.00 | 2.0e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.81 | 0.91 | 1.03 |
| Mspan, c = 1 | 3 | 8.9e7 | 3276 | 2695 | 3374 | 1816 | 1.00 | 8.9e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.83 | 0.95 | 1.11 |
| Mfit | 0.5 | 3.9e6 | 394 | 350 | 774 | 661 | 0.62 | 3.9e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.48 | 0.97 | 0.97 | 0.96 |
| Mfit | 1 | 1.0e6 | 318 | 283 | 1234 | 958 | 0.35 | 1.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.34 | 0.94 | 0.96 | 0.93 |
| Mfit | 1.5 | 3.0e5 | 258 | 249 | 2102 | 1454 | 0.18 | 2.9e8 | ≥ 5000 | 4661 | ≥ 5000 | ≥ 5000 | 0.31 | 0.91 | 0.97 | 0.90 |
| Mfit | 2 | 1.2e5 | 227 | 231 | 3521 | 2279 | 0.09 | 8.9e7 | ≥ 5000 | 4170 | ≥ 5000 | ≥ 5000 | 0.29 | 0.92 | 1.03 | 0.90 |
| Mfit | 3 | 2.7e5 | 350 | 444 | ≥ 5000 | ≥ 5000 | 0.02 | 2.3e7 | ≥ 5000 | 3522 | ≥ 5000 | ≥ 5000 | 0.18 | 1.08 | 1.44 | 1.51 |
| Mprobe | 0.5 | 3.9e6 | 390 | 352 | 785 | 664 | 0.62 | 3.9e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.48 | 0.97 | 0.97 | 0.96 |
| Mprobe | 1 | 1.1e6 | 301 | 269 | 1273 | 958 | 0.35 | 1.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.34 | 0.94 | 0.96 | 0.93 |
| Mprobe | 1.5 | 3.0e5 | 259 | 249 | 2112 | 1506 | 0.18 | 2.9e8 | ≥ 5000 | 4823 | ≥ 5000 | ≥ 5000 | 0.32 | 0.91 | 0.97 | 0.90 |
| Mprobe | 2 | 1.2e5 | 222 | 239 | 3412 | 2226 | 0.09 | 9.0e7 | ≥ 5000 | 4071 | ≥ 5000 | ≥ 5000 | 0.30 | 0.92 | 1.03 | 0.90 |
| Mprobe | 3 | 2.7e5 | 379 | 452 | ≥ 5000 | ≥ 5000 | 0.04 | 2.3e7 | ≥ 5000 | 3730 | ≥ 5000 | ≥ 5000 | 0.67 | 1.08 | 1.42 | 1.49 |

### Every arm: Adam, s = 64

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 1.0e5 | 85 | 97 | 86 | 96 | 1.00 | 1.0e8 | 3073 | 2672 | 3055 | 2648 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 3.0e3 | 42 | 70 | 2651 | 1932 | 0.12 | 4.9e5 | 552 | 796 | ≥ 5000 | ≥ 5000 | 0.11 | 4.58 | 20.18 | 28.35 |
| Mex | 0.5 | 1.3e4 | 50 | 59 | 159 | 161 | 0.66 | 5.1e6 | 1049 | 1048 | ≥ 5000 | 4388 | 0.19 | 1.00 | 0.98 | 0.93 |
| Mex | 1 | 3.1e3 | 44 | 54 | 394 | 367 | 0.31 | 4.5e5 | 540 | 623 | ≥ 5000 | ≥ 5000 | 0.05 | 1.06 | 1.08 | 0.97 |
| Mex | 1.5 | 9.6e3 | 89 | 102 | 1764 | 1392 | 0.31 | 4.8e5 | 570 | 708 | ≥ 5000 | ≥ 5000 | 0.04 | 2.55 | 5.32 | 6.66 |
| Mex | 2 | 1.5e5 | 336 | 473 | ≥ 5000 | ≥ 5000 | 1.21 | 2.0e6 | 1022 | 1413 | ≥ 5000 | ≥ 5000 | 0.10 | 2.93 | 18.90 | 45.39 |
| Mex | 3 | 1.6e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 20.08 | 1.5e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.13 | 2.43 | 18.26 | 99.48 |
| Mex, shifted | 0.5 | 1.3e4 | 50 | 60 | 159 | 162 | 0.66 | 5.1e6 | 1074 | 1077 | ≥ 5000 | 4338 | 0.19 | 1.00 | 0.98 | 0.93 |
| Mex, shifted | 1 | 3.1e3 | 43 | 54 | 390 | 363 | 0.31 | 4.5e5 | 546 | 645 | ≥ 5000 | ≥ 5000 | 0.05 | 1.06 | 1.08 | 0.97 |
| Mex, shifted | 1.5 | 4.6e3 | 59 | 79 | 1300 | 1034 | 0.27 | 4.8e5 | 575 | 722 | ≥ 5000 | ≥ 5000 | 0.04 | 2.55 | 5.32 | 6.66 |
| Mex, shifted | 2 | 4.4e3 | 48 | 84 | 2420 | 1766 | 0.19 | 1.9e6 | 988 | 1380 | ≥ 5000 | ≥ 5000 | 0.10 | 2.99 | 19.05 | 44.22 |
| Mex, shifted | 3 | 8.5e3 | 42 | 112 | ≥ 4950 | 3627 | 0.10 | 2.0e7 | 2313 | 3856 | ≥ 5000 | ≥ 5000 | 0.11 | 4.98 | 32.04 | 91.53 |
| Mpod | 0.5 | 3.4e4 | 76 | 89 | 136 | 147 | 0.89 | 3.4e7 | 2691 | 2335 | ≥ 4751 | 4058 | 0.61 | 1.00 | 0.99 | 0.97 |
| Mpod | 1 | 1.3e4 | 69 | 80 | 220 | 229 | 0.75 | 1.3e7 | 2413 | 2132 | ≥ 5000 | ≥ 5000 | 0.35 | 0.99 | 0.97 | 0.93 |
| Mpod | 1.5 | 7.0e3 | 63 | 73 | 368 | 369 | 0.60 | 7.0e6 | 2208 | 1990 | ≥ 5000 | ≥ 5000 | 0.20 | 0.99 | 0.95 | 0.90 |
| Mpod | 2 | 5.1e3 | 59 | 70 | 611 | 589 | 0.45 | 5.1e6 | 2032 | 1864 | ≥ 5000 | ≥ 5000 | 0.11 | 0.98 | 0.95 | 0.89 |
| Mpod | 3 | 4.4e3 | 55 | 73 | 1867 | 1645 | 0.21 | 3.5e6 | 1873 | 1744 | ≥ 5000 | ≥ 5000 | 0.05 | 0.98 | 0.95 | 0.98 |
| Mspan | 0.5 | 2.8e4 | 71 | 80 | 135 | 151 | 0.87 | 2.8e7 | 2451 | 2189 | ≥ 4790 | 4046 | 0.56 | 1.00 | 0.98 | 0.96 |
| Mspan | 1 | 8.0e3 | 60 | 69 | 227 | 236 | 0.71 | 8.0e6 | 2005 | 1810 | ≥ 5000 | ≥ 5000 | 0.29 | 0.99 | 0.96 | 0.90 |
| Mspan | 1.5 | 2.9e3 | 49 | 60 | 385 | 379 | 0.53 | 2.9e6 | 1715 | 1518 | ≥ 5000 | ≥ 5000 | 0.14 | 0.98 | 0.93 | 0.85 |
| Mspan | 2 | 1.5e3 | 45 | 54 | 660 | 638 | 0.36 | 1.5e6 | 1486 | 1420 | ≥ 5000 | ≥ 5000 | 0.08 | 0.97 | 0.92 | 0.83 |
| Mspan | 3 | 2.2e3 | 47 | 68 | 2350 | 1920 | 0.14 | 7.4e5 | 1294 | 1302 | ≥ 5000 | ≥ 5000 | 0.04 | 0.98 | 1.03 | 1.32 |
| Mspan, c = 1 | 0.5 | 1.1e5 | 113 | 126 | 113 | 129 | 1.00 | 1.1e8 | 3884 | 3352 | 3860 | 3354 | 1.00 | 1.00 | 0.99 | 1.00 |
| Mspan, c = 1 | 1 | 1.2e5 | 152 | 162 | 151 | 158 | 1.00 | 1.2e8 | ≥ 4808 | 4315 | ≥ 4828 | 4136 | 1.00 | 0.99 | 0.99 | 1.00 |
| Mspan, c = 1 | 1.5 | 1.5e5 | 185 | 191 | 178 | 193 | 1.00 | 1.5e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 4805 | 1.00 | 0.99 | 0.99 | 1.00 |
| Mspan, c = 1 | 2 | 3.0e5 | 214 | 235 | 219 | 212 | 1.00 | 3.0e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.99 | 0.99 | 1.01 |
| Mspan, c = 1 | 3 | 2.0e6 | 303 | 347 | 315 | 246 | 1.00 | 2.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 1.01 | 1.00 | 1.03 |
| Mfit | 0.5 | 2.8e4 | 70 | 79 | 130 | 147 | 0.87 | 2.8e7 | 2369 | 2131 | ≥ 4732 | 3951 | 0.56 | 1.00 | 0.99 | 0.96 |
| Mfit | 1 | 7.9e3 | 58 | 65 | 213 | 223 | 0.71 | 7.9e6 | 1929 | 1717 | ≥ 5000 | ≥ 5000 | 0.29 | 0.99 | 0.96 | 0.91 |
| Mfit | 1.5 | 2.7e3 | 45 | 55 | 353 | 351 | 0.53 | 2.7e6 | 1592 | 1462 | ≥ 5000 | ≥ 5000 | 0.14 | 0.98 | 0.93 | 0.85 |
| Mfit | 2 | 1.3e3 | 38 | 49 | 596 | 565 | 0.36 | 1.2e6 | 1320 | 1231 | ≥ 5000 | ≥ 5000 | 0.08 | 0.97 | 0.92 | 0.81 |
| Mfit | 3 | 1.4e3 | 30 | 57 | 1895 | 1550 | 0.14 | 4.6e5 | 1035 | 1047 | ≥ 5000 | ≥ 5000 | 0.04 | 0.99 | 1.08 | 1.34 |
| Mprobe | 0.5 | 2.9e4 | 71 | 80 | 133 | 143 | 0.87 | 2.8e7 | 2424 | 2094 | ≥ 4717 | 3902 | 0.56 | 1.00 | 0.99 | 0.96 |
| Mprobe | 1 | 8.4e3 | 56 | 64 | 212 | 224 | 0.71 | 8.0e6 | 1909 | 1758 | ≥ 5000 | ≥ 5000 | 0.29 | 0.99 | 0.96 | 0.91 |
| Mprobe | 1.5 | 2.9e3 | 44 | 56 | 352 | 357 | 0.53 | 2.7e6 | 1574 | 1419 | ≥ 5000 | ≥ 5000 | 0.14 | 0.98 | 0.93 | 0.85 |
| Mprobe | 2 | 1.4e3 | 39 | 49 | 590 | 559 | 0.36 | 1.3e6 | 1333 | 1255 | ≥ 5000 | ≥ 5000 | 0.08 | 0.97 | 0.92 | 0.81 |
| Mprobe | 3 | 1.4e3 | 31 | 57 | 1855 | 1546 | 0.14 | 4.9e5 | 1023 | 1077 | ≥ 5000 | ≥ 5000 | 0.07 | 0.99 | 1.09 | 1.34 |

### Every arm: Adam, one epoch, s = 64

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 8.2e4 | 65 | 58 | 65 | 59 | 1.00 | 8.2e7 | 2220 | 1032 | 2225 | 1002 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 9.6e4 | 129 | 229 | 3034 | 2006 | 1.40 | 7.6e6 | 2260 | 2188 | ≥ 5000 | ≥ 5000 | 0.56 | 2.00 | 2.56 | 3.82 |
| Mex | 0.5 | 1.9e4 | 59 | 53 | 138 | 119 | 0.68 | 7.3e6 | 1163 | 591 | ≥ 4918 | 2634 | 0.35 | 1.00 | 0.97 | 0.98 |
| Mex | 1 | 1.2e4 | 92 | 76 | 466 | 373 | 0.83 | 1.7e6 | 1113 | 635 | ≥ 5000 | ≥ 5000 | 0.12 | 1.18 | 1.15 | 1.49 |
| Mex | 1.5 | 8.5e4 | 293 | 249 | 2510 | 1714 | 1.58 | 4.4e6 | 2043 | 1219 | ≥ 5000 | ≥ 5000 | 0.07 | 1.86 | 1.97 | 2.66 |
| Mex | 2 | 2.1e6 | 1414 | 1515 | ≥ 5000 | ≥ 5000 | 2.24 | 3.4e7 | ≥ 4749 | 3610 | ≥ 5000 | ≥ 5000 | 0.34 | 2.00 | 2.67 | 5.01 |
| Mex | 3 | 3.9e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 12.24 | 1.7e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.98 | 1.95 | 2.70 | 5.57 |
| Mex, shifted | 0.5 | 1.9e4 | 58 | 53 | 141 | 118 | 0.68 | 7.3e6 | 1159 | 594 | ≥ 4927 | 2620 | 0.35 | 1.00 | 0.97 | 0.98 |
| Mex, shifted | 1 | 1.2e4 | 88 | 79 | 457 | 369 | 0.82 | 1.7e6 | 1116 | 618 | ≥ 5000 | ≥ 5000 | 0.12 | 1.18 | 1.15 | 1.49 |
| Mex, shifted | 1.5 | 4.1e4 | 169 | 163 | 1646 | 1153 | 1.41 | 4.4e6 | 2052 | 1237 | ≥ 5000 | ≥ 5000 | 0.07 | 1.86 | 1.97 | 2.66 |
| Mex, shifted | 2 | 8.8e4 | 159 | 237 | 2809 | 1892 | 1.54 | 3.0e7 | ≥ 4687 | 3470 | ≥ 5000 | ≥ 5000 | 0.29 | 2.00 | 2.66 | 4.96 |
| Mex, shifted | 3 | 3.4e5 | 111 | 242 | ≥ 4566 | 2862 | 1.17 | 2.3e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.54 | 2.05 | 2.76 | 5.71 |
| Mpod | 0.5 | 2.7e4 | 62 | 54 | 102 | 91 | 0.72 | 2.7e7 | 1983 | 937 | 3721 | 1682 | 0.66 | 0.98 | 0.94 | 0.90 |
| Mpod | 1 | 1.1e4 | 56 | 51 | 168 | 144 | 0.54 | 1.1e7 | 1837 | 867 | ≥ 5000 | 2953 | 0.43 | 0.99 | 0.92 | 0.95 |
| Mpod | 1.5 | 8.6e3 | 52 | 48 | 285 | 218 | 0.43 | 8.1e6 | 1690 | 812 | ≥ 5000 | ≥ 4679 | 0.27 | 1.04 | 0.98 | 1.27 |
| Mpod | 2 | 1.3e4 | 49 | 57 | 475 | 345 | 0.39 | 6.9e6 | 1614 | 812 | ≥ 5000 | ≥ 5000 | 0.16 | 1.16 | 1.06 | 1.52 |
| Mpod | 3 | 8.8e4 | 45 | 88 | 1480 | 867 | 0.48 | 5.5e6 | 1502 | 753 | ≥ 5000 | ≥ 5000 | 0.05 | 1.44 | 1.26 | 1.97 |
| Mspan | 0.5 | 2.3e4 | 56 | 53 | 104 | 92 | 0.70 | 2.2e7 | 1867 | 842 | 3775 | 1802 | 0.62 | 0.99 | 0.95 | 0.91 |
| Mspan | 1 | 8.1e3 | 47 | 47 | 175 | 148 | 0.52 | 6.8e6 | 1580 | 760 | ≥ 5000 | 3149 | 0.37 | 1.01 | 0.93 | 0.95 |
| Mspan | 1.5 | 5.6e3 | 43 | 45 | 303 | 239 | 0.44 | 3.5e6 | 1374 | 694 | ≥ 5000 | ≥ 5000 | 0.21 | 1.07 | 1.03 | 1.28 |
| Mspan | 2 | 9.9e3 | 50 | 59 | 541 | 408 | 0.45 | 2.6e6 | 1239 | 625 | ≥ 5000 | ≥ 5000 | 0.11 | 1.22 | 1.19 | 1.74 |
| Mspan | 3 | 9.6e4 | 103 | 120 | 1989 | 1278 | 0.68 | 1.9e6 | 1102 | 642 | ≥ 5000 | ≥ 5000 | 0.03 | 1.62 | 1.52 | 2.81 |
| Mspan, c = 1 | 0.5 | 8.5e4 | 82 | 74 | 81 | 73 | 0.94 | 8.5e7 | 2824 | 1292 | 2852 | 1279 | 1.00 | 0.99 | 0.94 | 0.93 |
| Mspan, c = 1 | 1 | 9.3e4 | 109 | 97 | 108 | 91 | 0.94 | 9.3e7 | 3687 | 1618 | 3654 | 1507 | 1.00 | 1.00 | 0.90 | 0.98 |
| Mspan, c = 1 | 1.5 | 1.7e5 | 150 | 121 | 139 | 108 | 0.94 | 1.7e8 | ≥ 4547 | 2124 | ≥ 4644 | 1599 | 1.00 | 1.05 | 0.95 | 1.24 |
| Mspan, c = 1 | 2 | 4.2e5 | 189 | 155 | 182 | 127 | 0.94 | 4.2e8 | ≥ 5000 | 2619 | ≥ 5000 | 1783 | 1.00 | 1.13 | 1.06 | 1.54 |
| Mspan, c = 1 | 3 | 3.2e6 | 281 | 230 | 276 | 141 | 0.95 | 3.2e9 | ≥ 5000 | 4143 | ≥ 5000 | 1109 | 1.00 | 1.41 | 1.35 | 1.83 |
| Mfit | 0.5 | 2.4e4 | 54 | 51 | 102 | 88 | 0.71 | 2.2e7 | 1826 | 859 | 3763 | 1782 | 0.62 | 0.99 | 0.95 | 0.91 |
| Mfit | 1 | 8.9e3 | 47 | 48 | 167 | 141 | 0.53 | 6.6e6 | 1500 | 758 | ≥ 5000 | 2996 | 0.37 | 1.00 | 0.93 | 0.94 |
| Mfit | 1.5 | 5.6e3 | 42 | 42 | 283 | 227 | 0.45 | 3.0e6 | 1289 | 625 | ≥ 5000 | ≥ 4896 | 0.21 | 1.05 | 1.00 | 1.21 |
| Mfit | 2 | 7.8e3 | 42 | 55 | 495 | 373 | 0.45 | 2.0e6 | 1122 | 585 | ≥ 5000 | ≥ 5000 | 0.11 | 1.17 | 1.14 | 1.63 |
| Mfit | 3 | 5.9e4 | 55 | 107 | 1692 | 1116 | 0.68 | 1.2e6 | 918 | 525 | ≥ 5000 | ≥ 5000 | 0.03 | 1.57 | 1.46 | 2.57 |
| Mprobe | 0.5 | 2.4e4 | 54 | 51 | 98 | 91 | 0.71 | 2.3e7 | 1826 | 829 | 3693 | 1784 | 0.62 | 0.99 | 0.95 | 0.91 |
| Mprobe | 1 | 8.9e3 | 45 | 47 | 168 | 143 | 0.53 | 6.8e6 | 1531 | 716 | ≥ 5000 | 2981 | 0.37 | 1.00 | 0.93 | 0.94 |
| Mprobe | 1.5 | 5.6e3 | 42 | 44 | 282 | 228 | 0.45 | 3.1e6 | 1289 | 641 | ≥ 5000 | ≥ 4918 | 0.21 | 1.05 | 1.00 | 1.21 |
| Mprobe | 2 | 7.8e3 | 41 | 55 | 494 | 371 | 0.45 | 2.1e6 | 1107 | 585 | ≥ 5000 | ≥ 5000 | 0.11 | 1.17 | 1.14 | 1.63 |
| Mprobe | 3 | 5.9e4 | 50 | 107 | 1647 | 1083 | 0.68 | 1.3e6 | 922 | 536 | ≥ 5000 | ≥ 5000 | 0.03 | 1.57 | 1.46 | 2.55 |

### Every arm: GN-D, N = 100, s = 64

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 6.2e6 | 346 | 310 | 353 | 311 | 1.00 | 6.2e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 2.4e5 | 391 | 668 | ≥ 5000 | ≥ 5000 | 0.16 | 8.3e6 | 3496 | 3050 | ≥ 5000 | ≥ 5000 | 44.43 | 1.28 | 1.99 | 5.65 |
| Mex | 0.5 | 7.4e5 | 201 | 209 | 727 | 598 | 0.40 | 3.0e8 | ≥ 5000 | 2967 | ≥ 5000 | ≥ 5000 | 0.25 | 0.99 | 0.96 | 0.88 |
| Mex | 1 | 1.3e5 | 211 | 239 | 2227 | 1607 | 0.17 | 1.9e7 | 3223 | 2199 | ≥ 5000 | ≥ 5000 | 0.10 | 1.00 | 0.97 | 0.87 |
| Mex | 1.5 | 1.7e5 | 413 | 451 | ≥ 5000 | ≥ 5000 | 0.11 | 8.4e6 | 3643 | 2810 | ≥ 5000 | ≥ 5000 | 0.21 | 1.12 | 1.33 | 1.91 |
| Mex | 2 | 1.9e6 | 1350 | 1482 | ≥ 5000 | ≥ 5000 | 0.77 | 2.9e7 | ≥ 4983 | ≥ 4609 | ≥ 5000 | ≥ 5000 | 4.34 | 1.24 | 1.61 | 4.00 |
| Mex | 3 | 8.7e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 88.28 | 5.3e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 157.25 | 1.30 | 1.62 | 3.92 |
| Mex, shifted | 0.5 | 7.4e5 | 203 | 209 | 726 | 590 | 0.40 | 3.0e8 | ≥ 5000 | 3055 | ≥ 5000 | ≥ 5000 | 0.25 | 0.99 | 0.96 | 0.88 |
| Mex, shifted | 1 | 1.3e5 | 209 | 236 | 2235 | 1621 | 0.17 | 1.9e7 | 3272 | 2214 | ≥ 5000 | ≥ 5000 | 0.10 | 1.00 | 0.97 | 0.87 |
| Mex, shifted | 1.5 | 1.6e5 | 402 | 446 | ≥ 5000 | ≥ 5000 | 0.11 | 8.4e6 | 3637 | 2809 | ≥ 5000 | ≥ 5000 | 0.21 | 1.12 | 1.33 | 1.91 |
| Mex, shifted | 2 | 9.1e5 | 905 | 1037 | ≥ 5000 | ≥ 5000 | 0.17 | 2.9e7 | ≥ 5000 | ≥ 4618 | ≥ 5000 | ≥ 5000 | 4.33 | 1.24 | 1.61 | 4.00 |
| Mex, shifted | 3 | 1.5e6 | 817 | 1512 | ≥ 5000 | ≥ 5000 | 0.17 | 1.4e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 64.45 | 1.28 | 1.69 | 4.77 |
| Mpod | 0.5 | 2.0e6 | 317 | 283 | 567 | 475 | 0.66 | 2.0e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.61 | 0.99 | 0.96 | 0.89 |
| Mpod | 1 | 6.3e5 | 294 | 260 | 964 | 749 | 0.42 | 6.3e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.38 | 0.97 | 0.90 | 0.78 |
| Mpod | 1.5 | 2.1e5 | 268 | 242 | 1615 | 1144 | 0.26 | 2.1e8 | ≥ 5000 | ≥ 4922 | ≥ 5000 | ≥ 5000 | 0.24 | 0.94 | 0.82 | 0.66 |
| Mpod | 2 | 8.6e4 | 245 | 234 | 2815 | 1789 | 0.16 | 8.6e7 | ≥ 5000 | ≥ 4836 | ≥ 5000 | ≥ 5000 | 0.17 | 0.91 | 0.76 | 0.58 |
| Mpod | 3 | 5.8e4 | 223 | 220 | ≥ 5000 | 4124 | 0.06 | 5.8e7 | ≥ 5000 | ≥ 4707 | ≥ 5000 | ≥ 5000 | 0.10 | 0.96 | 0.97 | 0.74 |
| Mspan | 0.5 | 1.5e6 | 284 | 260 | 587 | 487 | 0.61 | 1.5e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.55 | 0.99 | 0.96 | 0.89 |
| Mspan | 1 | 3.9e5 | 236 | 228 | 1039 | 777 | 0.35 | 3.9e8 | ≥ 5000 | ≥ 4669 | ≥ 5000 | ≥ 5000 | 0.31 | 0.97 | 0.90 | 0.77 |
| Mspan | 1.5 | 1.0e5 | 205 | 195 | 1860 | 1230 | 0.19 | 1.0e8 | ≥ 5000 | 4148 | ≥ 5000 | ≥ 5000 | 0.19 | 0.95 | 0.86 | 0.69 |
| Mspan | 2 | 3.2e4 | 184 | 176 | 3419 | 2065 | 0.11 | 3.2e7 | ≥ 5000 | 3890 | ≥ 5000 | ≥ 5000 | 0.13 | 0.96 | 0.93 | 0.75 |
| Mspan | 3 | 3.1e4 | 160 | 188 | ≥ 5000 | ≥ 5000 | 0.04 | 2.1e7 | ≥ 5000 | 3691 | ≥ 5000 | ≥ 5000 | 0.09 | 1.33 | 1.60 | 1.78 |
| Mspan, c = 1 | 0.5 | 6.2e6 | 446 | 385 | 449 | 373 | 0.99 | 6.2e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.99 | 0.98 | 0.97 |
| Mspan, c = 1 | 1 | 6.3e6 | 560 | 492 | 565 | 445 | 1.00 | 6.3e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.98 | 0.96 | 0.97 |
| Mspan, c = 1 | 1.5 | 6.5e6 | 738 | 631 | 734 | 517 | 1.00 | 6.5e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.98 | 0.96 | 1.00 |
| Mspan, c = 1 | 2 | 7.2e6 | 912 | 793 | 898 | 557 | 1.00 | 7.2e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.98 | 1.00 | 1.05 |
| Mspan, c = 1 | 3 | 3.7e7 | 1407 | 1208 | 1434 | 606 | 1.00 | 3.7e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 4595 | 1.00 | 1.14 | 1.16 | 1.22 |
| Mfit | 0.5 | 1.5e6 | 280 | 254 | 574 | 479 | 0.61 | 1.5e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.55 | 0.99 | 0.96 | 0.89 |
| Mfit | 1 | 3.9e5 | 233 | 210 | 985 | 759 | 0.35 | 3.9e8 | ≥ 5000 | ≥ 4575 | ≥ 5000 | ≥ 5000 | 0.31 | 0.98 | 0.91 | 0.78 |
| Mfit | 1.5 | 1.0e5 | 190 | 181 | 1736 | 1215 | 0.19 | 1.0e8 | ≥ 5000 | 3919 | ≥ 5000 | ≥ 5000 | 0.19 | 0.96 | 0.86 | 0.69 |
| Mfit | 2 | 3.0e4 | 165 | 165 | 3096 | 1927 | 0.11 | 2.9e7 | ≥ 5000 | 3455 | ≥ 5000 | ≥ 5000 | 0.13 | 0.95 | 0.90 | 0.73 |
| Mfit | 3 | 2.5e4 | 149 | 163 | ≥ 5000 | ≥ 5000 | 0.03 | 1.5e7 | ≥ 4931 | 3181 | ≥ 5000 | ≥ 5000 | 0.09 | 1.17 | 1.52 | 1.67 |
| Mprobe | 0.5 | 1.6e6 | 280 | 251 | 575 | 481 | 0.61 | 1.6e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.55 | 0.99 | 0.96 | 0.89 |
| Mprobe | 1 | 4.1e5 | 224 | 212 | 982 | 753 | 0.35 | 4.0e8 | ≥ 5000 | 4416 | ≥ 5000 | ≥ 5000 | 0.31 | 0.98 | 0.91 | 0.78 |
| Mprobe | 1.5 | 1.1e5 | 189 | 179 | 1685 | 1202 | 0.19 | 1.0e8 | ≥ 5000 | 3832 | ≥ 5000 | ≥ 5000 | 0.19 | 0.96 | 0.86 | 0.69 |
| Mprobe | 2 | 3.3e4 | 158 | 164 | 3055 | 1912 | 0.11 | 3.0e7 | ≥ 5000 | 3333 | ≥ 5000 | ≥ 5000 | 0.13 | 0.94 | 0.89 | 0.72 |
| Mprobe | 3 | 2.4e4 | 129 | 164 | ≥ 5000 | ≥ 5000 | 0.03 | 1.5e7 | ≥ 4804 | 3038 | ≥ 5000 | ≥ 5000 | 0.14 | 1.10 | 1.48 | 1.63 |

### Every arm: GN200-D, s = 64

| arm | α | κ, 1e-5 | white, 1e-5 | own, 1e-5 | V1 white, 1e-5 | V1 own, 1e-5 | V1 step / M0's, 1e-5 | κ, 1e-8 | white, 1e-8 | own, 1e-8 | V1 white, 1e-8 | V1 own, 1e-8 | V1 step / M0's, 1e-8 | descent / M0's, 10 | descent / M0's, 100 | descent / M0's, 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 1.2e7 | 390 | 359 | 391 | 364 | 1.00 | 1.2e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 1.00 | 1.00 | 1.00 |
| C1 | – | 6.6e5 | 397 | 603 | ≥ 5000 | ≥ 5000 | 0.51 | 7.4e6 | 2882 | 2723 | ≥ 5000 | ≥ 5000 | 36.85 | 1.50 | 8.53 | 24.71 |
| Mex | 0.5 | 1.2e6 | 220 | 236 | 839 | 719 | 0.41 | 5.1e8 | ≥ 5000 | 3700 | ≥ 5000 | ≥ 5000 | 0.23 | 0.99 | 0.97 | 0.94 |
| Mex | 1 | 1.7e5 | 206 | 243 | 2527 | 1934 | 0.15 | 2.9e7 | 3322 | 2511 | ≥ 5000 | ≥ 5000 | 0.13 | 0.99 | 0.99 | 0.92 |
| Mex | 1.5 | 2.1e5 | 356 | 418 | ≥ 5000 | ≥ 5000 | 0.10 | 1.2e7 | 3179 | 2779 | ≥ 5000 | ≥ 5000 | 0.27 | 1.07 | 1.16 | 1.65 |
| Mex | 2 | 2.1e6 | 1064 | 1332 | ≥ 5000 | ≥ 5000 | 1.31 | 3.2e7 | ≥ 4580 | ≥ 4277 | ≥ 5000 | ≥ 5000 | 4.61 | 1.08 | 1.35 | 2.24 |
| Mex | 3 | 1.3e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 161.74 | 4.2e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 121.35 | 1.07 | 1.45 | 4.51 |
| Mex, shifted | 0.5 | 1.2e6 | 222 | 238 | 829 | 732 | 0.41 | 5.1e8 | ≥ 5000 | 3577 | ≥ 5000 | ≥ 5000 | 0.23 | 0.99 | 0.97 | 0.94 |
| Mex, shifted | 1 | 1.7e5 | 205 | 245 | 2527 | 1961 | 0.15 | 2.9e7 | 3318 | 2480 | ≥ 5000 | ≥ 5000 | 0.13 | 0.99 | 0.99 | 0.92 |
| Mex, shifted | 1.5 | 2.1e5 | 357 | 413 | ≥ 5000 | ≥ 5000 | 0.10 | 1.2e7 | 3216 | 2841 | ≥ 5000 | ≥ 5000 | 0.27 | 1.07 | 1.16 | 1.65 |
| Mex, shifted | 2 | 1.4e6 | 789 | 1070 | ≥ 5000 | ≥ 5000 | 0.40 | 3.2e7 | ≥ 4539 | ≥ 4344 | ≥ 5000 | ≥ 5000 | 4.60 | 1.08 | 1.35 | 2.24 |
| Mex, shifted | 3 | 3.5e6 | 935 | 1745 | ≥ 5000 | ≥ 5000 | 0.51 | 1.8e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 74.89 | 1.09 | 1.40 | 3.59 |
| Mpod | 0.5 | 3.7e6 | 355 | 339 | 634 | 564 | 0.72 | 3.7e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.58 | 0.98 | 0.95 | 0.95 |
| Mpod | 1 | 1.2e6 | 321 | 305 | 1092 | 912 | 0.50 | 1.2e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.35 | 0.95 | 0.92 | 0.88 |
| Mpod | 1.5 | 4.4e5 | 308 | 291 | 1822 | 1407 | 0.33 | 4.4e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.24 | 0.92 | 0.90 | 0.82 |
| Mpod | 2 | 2.1e5 | 272 | 263 | 3137 | 2193 | 0.21 | 2.1e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.18 | 0.90 | 0.90 | 0.81 |
| Mpod | 3 | 1.2e5 | 239 | 243 | ≥ 5000 | ≥ 5000 | 0.07 | 1.2e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.13 | 0.95 | 0.95 | 0.97 |
| Mspan | 0.5 | 3.1e6 | 323 | 304 | 653 | 584 | 0.68 | 3.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.53 | 0.99 | 0.96 | 0.95 |
| Mspan | 1 | 8.3e5 | 277 | 270 | 1104 | 952 | 0.44 | 8.3e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.30 | 0.97 | 0.93 | 0.88 |
| Mspan | 1.5 | 2.3e5 | 237 | 234 | 1977 | 1550 | 0.26 | 2.3e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.20 | 0.95 | 0.92 | 0.83 |
| Mspan | 2 | 7.6e4 | 209 | 210 | 3594 | 2440 | 0.15 | 7.6e7 | ≥ 5000 | ≥ 4794 | ≥ 5000 | ≥ 5000 | 0.15 | 0.95 | 0.95 | 0.86 |
| Mspan | 3 | 3.3e4 | 181 | 205 | ≥ 5000 | ≥ 5000 | 0.04 | 2.9e7 | ≥ 5000 | ≥ 4646 | ≥ 5000 | ≥ 5000 | 0.12 | 1.11 | 1.20 | 1.46 |
| Mspan, c = 1 | 0.5 | 1.2e7 | 483 | 461 | 489 | 455 | 1.00 | 1.2e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.99 | 0.96 | 0.98 |
| Mspan, c = 1 | 1 | 1.2e7 | 658 | 591 | 654 | 576 | 1.00 | 1.2e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.96 | 0.93 | 0.97 |
| Mspan, c = 1 | 1.5 | 1.3e7 | 825 | 759 | 849 | 646 | 1.00 | 1.3e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.93 | 0.92 | 0.98 |
| Mspan, c = 1 | 2 | 1.6e7 | 1046 | 954 | 1048 | 730 | 1.00 | 1.6e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.91 | 0.94 | 1.01 |
| Mspan, c = 1 | 3 | 7.2e7 | 1617 | 1453 | 1580 | 847 | 1.00 | 7.2e10 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 1.00 | 0.94 | 0.99 | 1.13 |
| Mfit | 0.5 | 3.1e6 | 317 | 306 | 639 | 554 | 0.68 | 3.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.53 | 0.99 | 0.96 | 0.95 |
| Mfit | 1 | 8.2e5 | 260 | 256 | 1062 | 907 | 0.44 | 8.2e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.30 | 0.97 | 0.93 | 0.89 |
| Mfit | 1.5 | 2.3e5 | 219 | 220 | 1865 | 1413 | 0.26 | 2.3e8 | ≥ 5000 | ≥ 4999 | ≥ 5000 | ≥ 5000 | 0.20 | 0.95 | 0.92 | 0.83 |
| Mfit | 2 | 7.1e4 | 188 | 193 | 3191 | 2240 | 0.15 | 7.1e7 | ≥ 5000 | 4489 | ≥ 5000 | ≥ 5000 | 0.15 | 0.95 | 0.94 | 0.84 |
| Mfit | 3 | 2.2e4 | 150 | 171 | ≥ 5000 | ≥ 5000 | 0.04 | 1.8e7 | ≥ 5000 | 3972 | ≥ 5000 | ≥ 5000 | 0.12 | 1.08 | 1.16 | 1.43 |
| Mprobe | 0.5 | 3.1e6 | 319 | 308 | 638 | 581 | 0.68 | 3.1e9 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.53 | 0.99 | 0.96 | 0.95 |
| Mprobe | 1 | 8.6e5 | 262 | 258 | 1071 | 907 | 0.44 | 8.4e8 | ≥ 5000 | ≥ 5000 | ≥ 5000 | ≥ 5000 | 0.30 | 0.97 | 0.93 | 0.89 |
| Mprobe | 1.5 | 2.5e5 | 222 | 224 | 1817 | 1418 | 0.26 | 2.4e8 | ≥ 5000 | ≥ 4857 | ≥ 5000 | ≥ 5000 | 0.20 | 0.95 | 0.92 | 0.83 |
| Mprobe | 2 | 7.9e4 | 191 | 194 | 3276 | 2221 | 0.15 | 7.4e7 | ≥ 5000 | ≥ 4571 | ≥ 5000 | ≥ 5000 | 0.15 | 0.95 | 0.94 | 0.84 |
| Mprobe | 3 | 2.3e4 | 149 | 176 | ≥ 5000 | ≥ 5000 | 0.04 | 2.0e7 | ≥ 5000 | 3853 | ≥ 5000 | ≥ 5000 | 0.17 | 1.06 | 1.16 | 1.41 |
