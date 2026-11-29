# CO1.3 results: the Burgers 2 × 2

Branch `optimisers/co1-3`, plan `docs/optimisers/tasks/CO1.3.md`. **Stages 1 and 2 (equal
time, seeds 42–46) are done; stage 3 (the long budget, seeds 42–44) is pending**, so every
verdict below is at equal time only.

## Setting and provenance

PETScML's Burgers setting (`RECIPE=petscml`: Li et al.'s data at s = 128, the first 1,000
samples for training, the last 100 for testing; the FNO of 549,569 parameters with GELU;
the squared relative L² as the Adam path's objective; D10). The cells (D11, D12):

| cell | optimiser | weight decay / μ | batch | budget |
| --- | --- | --- | --- | --- |
| A1 | AdamW, lr 1e-3 halved every 100 epochs (PETScML's reference) | 1e-4 (decoupled) | 20 | 500 epochs |
| A0 | the same | 0 | 20 | 500 epochs |
| C1 | our Adam, cosine to 1e-5 | 1e-4 (coupled L2) | 20 | 500 epochs |
| C0 | the same | 0 | 20 | 500 epochs |
| G0 | Gauss–Newton (D12: CG cap 100, Hutchinson diagonal, Phase 10's damping) | μ = 0 | 1,000 (full) | T |
| G1 | the same | μ = 1e-4 | 1,000 (full) | T |
| G0-200 | the same | μ = 0 | 200 | T |

The VM, one A100 per run, two runs at a time (one per GPU), cuda, f32, TF32 off; commit
`9290193` (this branch; the binary built once into `~/sciml-rs-target/co1-3`), run through
`docs/optimisers/co1_3_runs.sh`. Stage 1 ran 2026-11-27 13:55–17:14 UTC, stage 2 17:27–20:12
UTC; no failures, no reused run directory. Run directories and logs on the Mac in
`runs/co1-3/` (git-ignored).

Every run's configs were checked against its cell before it entered a table: optimiser,
weight decay or μ, CG cap, batch, schedule, seed and the squared loss in `train_cfg.json`,
n_train 1,000 and subsample 64 in `data_cfg.json`, GELU in `model_cfg.json`.

**T** (the equal-time budget) = A1's mean `training_time_s` = **1,198.9 s** (seeds 42–46:
1,248.9, 1,166.7, 1,263.0, 1,139.3, 1,176.8 s). The side-by-side check: the median epoch
time of the A1 runs on GPU 1 (2.2998 s) within 0.12 % of those on GPU 0 (2.3027 s), against
the 3 % allowed, so the pairs did not slow each other.

## Test L² per cell (equal time)

Test L² is the mean relative L² over the 100 test pairs (PETScML's eq. 7), from
`metrics.csv`; "best so far" is the minimum over the run's epochs, PETScML's legend metric.
Mean and [min, max] over seeds 42–46.

| cell | final test L² | best so far | final train L² | time (s) | epochs | steps |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | **1.05e-3** [7.45e-4, 1.37e-3] | 7.29e-4 [6.80e-4, 8.42e-4] | 8.83e-4 | 1,199 | 500 | 25,000 |
| A0 | 1.05e-3 [7.02e-4, 1.44e-3] | 7.25e-4 [6.85e-4, 8.11e-4] | 8.46e-4 | 1,026 | 500 | 25,000 |
| C1 | 8.38e-3 [8.11e-3, 8.81e-3] | 8.30e-3 [8.06e-3, 8.65e-3] | 8.74e-3 | 1,222 | 500 | 25,000 |
| C0 | 6.39e-4 [6.08e-4, 6.64e-4] | 6.08e-4 [5.70e-4, 6.42e-4] | 4.11e-4 | 1,234 | 500 | 25,000 |
| G0 | **2.13e-4** [1.81e-4, 2.35e-4] | 2.13e-4 [1.81e-4, 2.35e-4] | 7.97e-5 | 1,204 | 121 | 121 |
| G1 | 1.02e-2 [1.00e-2, 1.03e-2] | 1.01e-2 [9.89e-3, 1.02e-2] | 1.07e-2 | 1,207 | 124 | 124 |
| G0-200 | 2.25e-4 [1.92e-4, 2.48e-4] | 2.25e-4 [1.92e-4, 2.46e-4] | 1.36e-4 | 1,235 | 24 | 120 |

Per seed (final test L²):

| cell | 42 | 43 | 44 | 45 | 46 |
| --- | --- | --- | --- | --- | --- |
| A1 | 8.65e-4 | 1.37e-3 | 1.34e-3 | 9.17e-4 | 7.45e-4 |
| A0 | 8.82e-4 | 1.44e-3 | 1.43e-3 | 7.80e-4 | 7.02e-4 |
| C1 | 8.11e-3 | 8.36e-3 | 8.28e-3 | 8.33e-3 | 8.81e-3 |
| C0 | 6.36e-4 | 6.64e-4 | 6.50e-4 | 6.35e-4 | 6.08e-4 |
| G0 | 2.35e-4 | 1.88e-4 | 2.28e-4 | 1.81e-4 | 2.35e-4 |
| G1 | 1.00e-2 | 1.03e-2 | 1.02e-2 | 1.02e-2 | 1.02e-2 |
| G0-200 | 2.48e-4 | 2.12e-4 | 2.41e-4 | 1.92e-4 | 2.34e-4 |

## Against time, passes and oracle calls

Mean test L² at fractions of T (the last epoch ending at or before that much training
time; the GN runs' first epoch includes about 70 s of kernel compilation):

| cell | 0.1T | 0.25T | 0.5T | 0.75T | T (final) |
| --- | --- | --- | --- | --- | --- |
| A1 | 7.76e-3 | 3.96e-3 | 2.21e-3 | 1.57e-3 | 1.05e-3 |
| A0 | 6.73e-3 | 4.27e-3 | 2.70e-3 | 1.26e-3 | 1.05e-3 |
| C1 | 1.64e-2 | 1.54e-2 | 1.16e-2 | 9.29e-3 | 8.38e-3 |
| C0 | 8.87e-3 | 5.41e-3 | 3.19e-3 | 1.76e-3 | 6.39e-4 |
| G0 | 1.11e-2 | 1.25e-3 | 4.18e-4 | 2.67e-4 | 2.13e-4 |
| G1 | 1.61e-2 | 1.10e-2 | 1.03e-2 | 1.02e-2 | 1.02e-2 |
| G0-200 | 1.25e-2 | 1.79e-3 | 5.40e-4 | 3.13e-4 | 2.25e-4 |

The A and C cells' step schedules span their epochs, so their curves against time are their
curves against epochs (500 epochs in T); the AdamW halvings fall at 0.2T, 0.4T, ….

Cost per run (means; passes by Phase 10's rule, one forward or backward on one batch;
**oracle calls** by PETScML's rule, a gradient or a Gauss–Newton product 2 on the whole
training set, here 2 × backward passes × B / N less the adjoint check's backward every 10th
GN step; objective evaluations not counted):

| cell | forward passes | backward passes | oracle calls | median epoch time (s) | to reach 1.05e-3 (A1's final mean): time | oracle calls |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 25,000 | 25,000 | 1,000 | 2.30 | 792 s (5/5 seeds) | 649 |
| A0 | 25,000 | 25,000 | 1,000 | 2.02 | 668 s (5/5) | 646 |
| C1 | 25,000 | 25,000 | 1,000 | 2.43 | never | – |
| C0 | 25,000 | 25,000 | 1,000 | 2.45 | 813 s (5/5) | 657 |
| G0 | 31,824 | 10,690 | 21,355 | 11.3 (one step) | 326 s (5/5) | 7,093 |
| G1 | 32,216 | 10,823 | 21,620 | 11.3 | never | – |
| G0-200 | 33,077 | 11,105 | 4,437 | 56.7 (five steps) | 405 s (5/5) | 1,738 |

"To reach" is the first epoch whose test L² is at or below 1.05e-3; the A cells' test error
oscillates between halvings, so they touch it before their last epoch.

Gauss–Newton diagnostics (`gn_steps.csv`): no step rejected and no NaN in any of the 15 GN
runs; CG used on average 81–89 of its 100 iterations (G0), 83–86 (G1), 89–90 (G0-200); the
damping λ fell from 1 to its floor 1e-8 in every G0 and G0-200 run (undamped Gauss–Newton
by the end), while G1's λ stopped between 1e-8 and 4e-5.

Peak GPU memory (whole device, sampled every second): 459–608 MiB for the A and C cells and
641–1,400 MiB for the GN cells, except four runs at 2,657–3,298 MiB (A1 seeds 42 and 44, G0
seed 42, G0-200 seed 44), each the first or second run of its GPU's stage, which looks like
another process on the device then rather than these runs; not explained, and the
whole-device sampling cannot tell.

## Verdicts at equal time

- **D10: reproduced.** A1's mean final test L² over seeds 42–46 is 1.05e-3, inside the band
  [7.0e-4, 2.8e-3] around PETScML's 1.4e-3 (ratio 0.75); its best-so-far mean, PETScML's
  legend metric, is 7.29e-4, also inside (0.52).
- **A1 → G0, PETScML's gap: 4.9×** (1.05e-3 → 2.13e-4), every G0 seed below every A1 seed.
  - **A1 → A0 (the weight decay): none.** A0's mean equals A1's to three digits (1.046e-3
    against 1.047e-3), and the seeds pair up closely. AdamW's decoupled decay at 1e-4 is
    scaled by the learning rate (lr × 1e-4 ≤ 1e-7 per step, about 0.1 % shrinkage over the
    whole run), too small to matter here.
  - **A0 → G0 (the optimiser): 4.9×**, all of it. On Burgers at equal time, Gauss–Newton's
    advantage is real and not the weight decay.
- **G1 against G0: Phase 10's trap again.** The Tikhonov term at μ = 1e-4 stops G1 at
  1.02e-2, 48× worse than G0 and 10× worse than A1, from 0.5T on (it converges to the
  penalised minimiser; its train L², 1.07e-2, is as high as its test L²).
- **G0-200 against G0:** the same error at equal time (2.25e-4 against 2.13e-4) at a fifth
  of the oracle calls: a batch-200 step takes as long as a full-batch step (11.3 s; the step
  is not bound by the batch at this size), so G0 and G0-200 take the same number of steps.
- **Coupled against decoupled weight decay (C against A, D13's hypothesis):** coupled L2 at
  1e-4 hurts our Adam 13× (C1 8.38e-3 against C0 6.39e-4), as it trapped G1, while AdamW's
  decoupled decay does nothing. And C0, our Adam with the cosine and no decay, beats the
  reference recipe (6.39e-4 against A0's 1.05e-3, 1.6×) with a far smaller spread across
  seeds: on Burgers the schedule matters more than the decay, and weight decay helps
  neither first-order method here.
- **Time against oracle calls.** PETScML's "training times are always strongly correlated"
  with oracle calls does not hold on this GPU: G0 spends 21× A1's oracle calls in the same
  time, and 11× A1's oracle calls but 2.4× less time to reach A1's final error. The batch-20
  Adam step is bound by per-step overhead, not by the work (CO0.2, Phase 9 T3).

The verdicts at the long budget (6T, seeds 42–44) come with stage 3.
