# CK1.2b The Mac runs: one short run per arm

The wiring's smoke test (plan `docs/preconditioning/tasks/CK1.2b.md`, "Mac runs"): one run
per arm of `train_poisson` with the output-space solve, each step's CG iterations logged
against λ and the output preconditioner's age and builds. Not a comparison of the arms: that
is CK1.3's, on the VM at s = 64.

## Setup

- Stage 3 (n = 129, K = 64), s = 32, p = 0, modes min(12, s/2) = 12, width 32, 4 layers;
  Phase 7's N = 100 subset 0; seed 42.
- Gauss–Newton at GN-D's setting otherwise: full batch (`GN_BATCH_SIZE=100`), μ = 1e-4, CG cap
  50, λ₀ = 1, 25 steps (`EPOCHS=25`, one step an epoch).
- Arms: C0p (`OPTIMIZER=gauss-newton`, the primal step, no preconditioner), C0d
  (`GN_SOLVE=dual`), C1 (`GN_OUTPUT_PRECONDITIONER=c1`, 20 probes), C4
  (`GN_OUTPUT_PRECONDITIONER=c4`, ℓ = 200); the refresh D4a's rule (ratio 1.5, at most 50
  steps old). C4 at full batch, unshuffled (the author's decision of 2026-12-21).
- Mac (M2 Pro), Flex, release, at commit 9239466 (the branch before its docs), 2026-12-22.
  The Mac ran two other studies under `nice` beside these runs, so the wall times are
  indicative only.
- Run folders: `/Users/aneeshussain/Code/sciml-rs/runs/2d_poisson_preconditioner_smoke/`
  (the main checkout's `runs/`).

Command (each arm adds its variables):

```sh
OPTIMIZER=gauss-newton GN_BATCH_SIZE=100 EPOCHS=25 [GN_SOLVE=dual [GN_OUTPUT_PRECONDITIONER=c1|c4]] \
  cargo run --release --example train_poisson -- 0 129 32 42 100 0
```

## Summary

| Arm | CG per step, steps 0–4 / 5–24 | Builds (steps), products | Final Φ (step 24) | Test L² | Training |
| --- | --- | --- | --- | --- | --- |
| C0p | 4–15 / 19–50 (two at the cap) | none | 1.265e-2 | 1.277e-1 | 2,429 s |
| C0d | 3–15 / 16–36 | none | 2.128e-2 | 1.806e-1 | 1,367 s |
| C1 | 4–16 / 17–46 | 3 (0, 4, 6), 60 | 2.926e-2 | 2.113e-1 | 1,571 s |
| C4 | 3–10 / 12–14 | 2 (0, 5), 400 | 2.949e-2 | 2.107e-1 | 1,862 s |

What it shows:

- The record works end to end: a dual run's `gn_steps.csv` names its solve, the preconditioner's
  age and builds and each build's products; `costs.json` sums them (60 and 400; `null` for C0p
  and C0d); the run names are `_gn`, `_gn_dual_c0d`, `_gn_dual_c1`, `_gn_dual_c4`.
- D4a's rule fires as written, a step over 1.5 times its decade's reference asking for the
  next step's rebuild: C1 rebuilt at step 4 (step 3's 7 iterations against step 2's 4, both in
  λ's decade 10⁻¹) and at step 6 (step 5's 25 against step 4's 16, the references cleared by the
  build); C4 at step 5 (step 4's 10 against step 2's 3). No rebuild after: neither went stale
  enough to trigger the rule over the remaining 18–19 steps.
- C4 holds CG at 12–14 iterations a step for 20 steps after its second build, where C0d takes
  16–36 and C0p 19–50 at comparable λ; C1 does not lower the count against C0d here. Each C4
  build costs 200 batch products, about 520 s here against a step's 25–50 s, so at this size
  the builds cost more than C4 saves in 25 steps.
- The arms' trajectories differ (rejected steps, λ), so their Φ and test errors are not
  comparable from one seed and 25 steps; C0p and C0d agree on the first steps, as CK1.1's
  equality says (Φ after step 0: 0.49768 both).

## Per step

### C0p: `runs/2d_poisson_preconditioner_smoke/poisson_fno_n129_s32_p0_N100_sub0_gn_1797933539/`

training 2429.2 s; passes 2474 forward, 811 backward; construction products None; final test L² 1.2765e-01

| step | λ | CG | stop | age | built | products | Φ after | accepted | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 5 | Converged |  |  |  | 0.49768 | true | 12.4 |
| 1 | 1 | 4 | Converged |  |  |  | 0.48705 | true | 10.8 |
| 2 | 0.667 | 4 | Converged |  |  |  | 0.44532 | true | 10.3 |
| 3 | 0.444 | 6 | Converged |  |  |  | 0.25213 | true | 13.6 |
| 4 | 0.296 | 15 | Converged |  |  |  | 0.11804 | true | 30.5 |
| 5 | 0.198 | 19 | Progress |  |  |  | 0.065192 | true | 37.4 |
| 6 | 0.132 | 20 | Progress |  |  |  | 0.046983 | true | 39.2 |
| 7 | 0.0878 | 31 | Progress |  |  |  | 0.044909 | true | 70.7 |
| 8 | 0.0878 | 38 | Progress |  |  |  | 0.041554 | true | 91.0 |
| 9 | 0.0878 | 38 | Progress |  |  |  | 0.039086 | true | 81.4 |
| 10 | 0.0878 | 35 | Progress |  |  |  | 0.036269 | true | 102.4 |
| 11 | 0.0878 | 37 | Progress |  |  |  | 0.033418 | true | 122.7 |
| 12 | 0.0878 | 28 | Progress |  |  |  | 0.032035 | true | 117.0 |
| 13 | 0.132 | 31 | Progress |  |  |  | 0.024164 | true | 98.3 |
| 14 | 0.0878 | 50 | MaxIters |  |  |  | 0.023865 | true | 239.9 |
| 15 | 0.132 | 50 | MaxIters |  |  |  | 0.023561 | true | 181.4 |
| 16 | 0.198 | 40 | Progress |  |  |  | 0.020783 | true | 169.4 |
| 17 | 0.198 | 30 | Progress |  |  |  | 0.019684 | true | 87.2 |
| 18 | 0.198 | 38 | Progress |  |  |  | 0.017474 | true | 111.0 |
| 19 | 0.198 | 31 | Progress |  |  |  | 0.017004 | true | 86.2 |
| 20 | 0.296 | 30 | Progress |  |  |  | 0.014938 | true | 94.6 |
| 21 | 0.198 | 42 | Progress |  |  |  | 0.014329 | true | 186.3 |
| 22 | 0.198 | 46 | Progress |  |  |  | 0.013549 | true | 142.1 |
| 23 | 0.198 | 44 | Progress |  |  |  | 0.012776 | true | 134.6 |
| 24 | 0.132 | 47 | Progress |  |  |  | 0.012645 | true | 109.4 |

### C0d: `runs/2d_poisson_preconditioner_smoke/poisson_fno_n129_s32_p0_N100_sub0_gn_dual_c0d_1797935970/`

training 1367.1 s; passes 1867 forward, 626 backward; construction products None; final test L² 1.8060e-01

| step | λ | CG | stop | age | built | products | Φ after | accepted | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 4 | Converged |  |  |  | 0.49768 | true | 15.4 |
| 1 | 1 | 3 | Converged |  |  |  | 0.48707 | true | 12.2 |
| 2 | 0.667 | 3 | Converged |  |  |  | 0.44541 | true | 10.5 |
| 3 | 0.444 | 7 | Converged |  |  |  | 0.25245 | true | 19.0 |
| 4 | 0.296 | 15 | Progress |  |  |  | 0.11963 | true | 38.3 |
| 5 | 0.198 | 17 | Progress |  |  |  | 0.076776 | true | 41.8 |
| 6 | 0.132 | 19 | Progress |  |  |  | 0.047918 | true | 47.0 |
| 7 | 0.0878 | 23 | Progress |  |  |  | 0.046487 | true | 58.5 |
| 8 | 0.132 | 21 | Progress |  |  |  | 0.039666 | true | 51.4 |
| 9 | 0.0878 | 23 | Progress |  |  |  | 0.0351 | true | 55.5 |
| 10 | 0.0585 | 27 | Progress |  |  |  | 0.0351 | false | 88.5 |
| 11 | 0.0878 | 27 | Progress |  |  |  | 0.032942 | true | 68.1 |
| 12 | 0.0878 | 28 | Progress |  |  |  | 0.031181 | true | 70.0 |
| 13 | 0.0878 | 35 | Progress |  |  |  | 0.031181 | false | 101.1 |
| 14 | 0.132 | 31 | Progress |  |  |  | 0.028417 | true | 72.3 |
| 15 | 0.0878 | 36 | Progress |  |  |  | 0.028417 | false | 101.8 |
| 16 | 0.132 | 29 | Progress |  |  |  | 0.028417 | false | 90.0 |
| 17 | 0.198 | 28 | Progress |  |  |  | 0.028417 | false | 83.8 |
| 18 | 0.296 | 25 | Progress |  |  |  | 0.02666 | true | 56.9 |
| 19 | 0.296 | 20 | Progress |  |  |  | 0.024561 | true | 45.9 |
| 20 | 0.296 | 19 | Progress |  |  |  | 0.024339 | true | 44.2 |
| 21 | 0.444 | 18 | Progress |  |  |  | 0.023908 | true | 39.6 |
| 22 | 0.444 | 20 | Progress |  |  |  | 0.023655 | true | 46.8 |
| 23 | 0.667 | 18 | Progress |  |  |  | 0.021992 | true | 37.5 |
| 24 | 0.667 | 16 | Progress |  |  |  | 0.021283 | true | 34.4 |

### C1: `runs/2d_poisson_preconditioner_smoke/poisson_fno_n129_s32_p0_N100_sub0_gn_dual_c1_1797937338/`

training 1570.7 s; passes 2303 forward, 775 backward; construction products 60; final test L² 2.1131e-01

| step | λ | CG | stop | age | built | products | Φ after | accepted | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 5 | Converged | 0 | true | 20 | 0.49768 | true | 57.3 |
| 1 | 1 | 4 | Converged | 1 | false | 0 | 0.48707 | true | 11.8 |
| 2 | 0.667 | 4 | Converged | 2 | false | 0 | 0.44541 | true | 12.2 |
| 3 | 0.444 | 7 | Converged | 3 | false | 0 | 0.25246 | true | 16.3 |
| 4 | 0.296 | 16 | Progress | 0 | true | 20 | 0.1198 | true | 76.4 |
| 5 | 0.198 | 25 | Progress | 1 | false | 0 | 0.070852 | true | 55.9 |
| 6 | 0.132 | 26 | Progress | 0 | true | 20 | 0.050758 | true | 95.7 |
| 7 | 0.0878 | 36 | Progress | 1 | false | 0 | 0.044108 | true | 78.1 |
| 8 | 0.0878 | 38 | Progress | 2 | false | 0 | 0.044108 | false | 98.5 |
| 9 | 0.132 | 30 | Progress | 3 | false | 0 | 0.039475 | true | 77.5 |
| 10 | 0.0878 | 46 | Progress | 4 | false | 0 | 0.039475 | false | 117.0 |
| 11 | 0.132 | 36 | Progress | 5 | false | 0 | 0.039475 | false | 87.0 |
| 12 | 0.198 | 30 | Progress | 6 | false | 0 | 0.039475 | false | 77.1 |
| 13 | 0.296 | 23 | Progress | 7 | false | 0 | 0.039014 | true | 47.7 |
| 14 | 0.296 | 28 | Progress | 8 | false | 0 | 0.039014 | false | 69.8 |
| 15 | 0.444 | 24 | Progress | 9 | false | 0 | 0.039014 | false | 60.8 |
| 16 | 0.667 | 21 | Progress | 10 | false | 0 | 0.037865 | true | 47.3 |
| 17 | 0.667 | 20 | Progress | 11 | false | 0 | 0.037562 | true | 44.2 |
| 18 | 1 | 19 | Progress | 12 | false | 0 | 0.036047 | true | 50.2 |
| 19 | 1 | 20 | Progress | 13 | false | 0 | 0.03491 | true | 50.3 |
| 20 | 1 | 17 | Progress | 14 | false | 0 | 0.034219 | true | 40.5 |
| 21 | 0.667 | 21 | Progress | 15 | false | 0 | 0.033251 | true | 46.6 |
| 22 | 0.444 | 22 | Progress | 16 | false | 0 | 0.032618 | true | 59.5 |
| 23 | 0.296 | 29 | Progress | 17 | false | 0 | 0.03127 | true | 66.4 |
| 24 | 0.198 | 43 | Progress | 18 | false | 0 | 0.029264 | true | 92.5 |

### C4: `runs/2d_poisson_preconditioner_smoke/poisson_fno_n129_s32_p0_N100_sub0_gn_dual_c4_1797938910/`

training 1862.4 s; passes 2322 forward, 769 backward; construction products 400; final test L² 2.1069e-01

| step | λ | CG | stop | age | built | products | Φ after | accepted | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 3 | Converged | 0 | true | 200 | 0.49768 | true | 518.0 |
| 1 | 1 | 3 | Converged | 1 | false | 0 | 0.48705 | true | 26.7 |
| 2 | 0.667 | 3 | Converged | 2 | false | 0 | 0.44532 | true | 14.9 |
| 3 | 0.444 | 4 | Converged | 3 | false | 0 | 0.2523 | true | 12.1 |
| 4 | 0.296 | 10 | Converged | 4 | false | 0 | 0.1181 | true | 26.3 |
| 5 | 0.198 | 12 | Progress | 0 | true | 200 | 0.06495 | true | 526.9 |
| 6 | 0.132 | 14 | Progress | 1 | false | 0 | 0.047037 | true | 31.8 |
| 7 | 0.0878 | 14 | Progress | 2 | false | 0 | 0.042965 | true | 31.1 |
| 8 | 0.0878 | 14 | Progress | 3 | false | 0 | 0.042965 | false | 45.1 |
| 9 | 0.132 | 14 | Progress | 4 | false | 0 | 0.042514 | true | 51.5 |
| 10 | 0.198 | 14 | Progress | 5 | false | 0 | 0.04108 | true | 44.7 |
| 11 | 0.198 | 13 | Progress | 6 | false | 0 | 0.04108 | false | 39.6 |
| 12 | 0.296 | 13 | Progress | 7 | false | 0 | 0.04108 | false | 40.1 |
| 13 | 0.444 | 13 | Progress | 8 | false | 0 | 0.041069 | true | 29.3 |
| 14 | 0.667 | 13 | Progress | 9 | false | 0 | 0.038018 | true | 28.7 |
| 15 | 0.667 | 13 | Progress | 10 | false | 0 | 0.036355 | true | 28.8 |
| 16 | 0.667 | 13 | Progress | 11 | false | 0 | 0.036355 | false | 42.7 |
| 17 | 1 | 13 | Progress | 12 | false | 0 | 0.035413 | true | 29.9 |
| 18 | 1.5 | 13 | Progress | 13 | false | 0 | 0.033848 | true | 29.7 |
| 19 | 1.5 | 12 | Progress | 14 | false | 0 | 0.033242 | true | 30.4 |
| 20 | 1 | 12 | Progress | 15 | false | 0 | 0.032714 | true | 48.6 |
| 21 | 1 | 12 | Progress | 16 | false | 0 | 0.03188 | true | 60.1 |
| 22 | 1 | 12 | Progress | 17 | false | 0 | 0.031317 | true | 26.9 |
| 23 | 1 | 12 | Progress | 18 | false | 0 | 0.030284 | true | 28.1 |
| 24 | 0.667 | 12 | Progress | 19 | false | 0 | 0.029494 | true | 26.3 |
