# CO1.3 results: the Burgers 2 × 2

Branch `optimisers/co1-3`, plan `docs/optimisers/tasks/CO1.3.md`. Stages 1 and 2: every
cell at equal time, seeds 42–46. Stage 3: the long budget, seeds 42–44, without G1 and C1
(the author, 2026-12-02; a departure from D2 and §3.1, since both sat on their penalised
plateau from 0.5T on). The O1 verdict on Burgers is the last section.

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
UTC, stage 3 2026-12-02 14:08 to 2026-12-03 05:29 UTC; no failures, no reused run directory
(50 runs, every `git_commit` `9290193`). Run directories and logs on the Mac in
`runs/1d_burgers_optimisers_adam_vs_gn/` (git-ignored).

Every run's configs were checked against its cell before it entered a table: optimiser,
weight decay or μ, CG cap, batch, schedule, epochs, seed and the squared loss in
`train_cfg.json`, n_train 1,000 and subsample 64 in `data_cfg.json`, GELU in
`model_cfg.json`.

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
| A0 | 8.82e-4 | 1.44e-3 | 1.42e-3 | 7.80e-4 | 7.02e-4 |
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
    advantage is the optimiser's, not the weight decay's (its size: the O1 verdict below).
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

## The long budget (6T, seeds 42–44)

6T = 7,193.4 s. The A and C cells run 3,000 epochs (D11: 6 × the epochs, AdamW's halving
every 600), so their time is not exactly 6T: A1 6,911 s (0.96 × 6T), A0 6,205 s (0.86),
C0 7,230 s (1.01). The GN cells stop at 6T. G1 and C1 were not run (above). Mean and
[min, max] over seeds 42–44:

| cell | final test L² | best so far | mean of the last 600 epochs | final train L² | time (s) | epochs | steps | oracle calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | **6.70e-4** [5.97e-4, 7.17e-4] | 4.60e-4 [4.27e-4, 4.77e-4] | 6.05e-4 | 4.09e-4 | 6,911 | 3,000 | 150,000 | 6,000 |
| A0 | 1.11e-3 [5.53e-4, 2.01e-3] | 4.53e-4 [4.24e-4, 4.75e-4] | 6.04e-4 | 4.91e-4 | 6,205 | 3,000 | 150,000 | 6,000 |
| C0 | 5.06e-4 [4.89e-4, 5.34e-4] | 4.94e-4 [4.74e-4, 5.15e-4] | 5.81e-4 | 1.96e-4 | 7,230 | 3,000 | 150,000 | 6,000 |
| G0 | **1.34e-4** [1.17e-4, 1.56e-4] | 1.34e-4 [1.17e-4, 1.56e-4] | – | 2.53e-5 | 7,195 | 944 | 944 | 129,623 |
| G0-200 | 1.25e-4 [1.12e-4, 1.34e-4] | 1.24e-4 [1.10e-4, 1.34e-4] | – | 4.09e-5 | 7,231 | 122 | 610 | 24,618 |

Per seed, final test L² at T (stages 1–2) → at 6T:

| cell | 42 | 43 | 44 | mean |
| --- | --- | --- | --- | --- |
| A1 | 8.65e-4 → 7.17e-4 | 1.37e-3 → 5.97e-4 | 1.34e-3 → 6.94e-4 | 1.19e-3 → 6.70e-4 |
| A0 | 8.82e-4 → 5.53e-4 | 1.44e-3 → 2.01e-3 | 1.42e-3 → 7.69e-4 | 1.25e-3 → 1.11e-3 |
| C0 | 6.36e-4 → 5.34e-4 | 6.64e-4 → 4.96e-4 | 6.50e-4 → 4.89e-4 | 6.50e-4 → 5.06e-4 |
| G0 | 2.35e-4 → 1.29e-4 | 1.88e-4 → 1.17e-4 | 2.28e-4 → 1.56e-4 | 2.17e-4 → 1.34e-4 |
| G0-200 | 2.48e-4 → 1.34e-4 | 2.12e-4 → 1.12e-4 | 2.41e-4 → 1.30e-4 | 2.34e-4 → 1.25e-4 |

The A cells' test error still oscillates at the last learning rate (1e-3 / 16): over the
last 600 epochs each A run ranges from 4.2e-4–4.8e-4 up to 1.3e-3–2.0e-3, so its final value is
one draw from that range. A0 seed 43's final 2.01e-3 is the highest test L² of its last 600
epochs; its best so far, 4.61e-4, is like the others'. The mean over the last 600 epochs is
the steadier figure for the A cells.

Mean test L² against time (the last epoch ending at or before that time; the long A and C
runs' schedules are stretched over 3,000 epochs, so at T they are behind their equal-time
runs):

| cell | T | 1.5T | 3T | 4.5T | 6T |
| --- | --- | --- | --- | --- | --- |
| A1 | 4.52e-3 | 2.58e-3 | 1.13e-3 | 7.32e-4 | 6.70e-4 |
| A0 | 2.89e-3 | 1.83e-3 | 1.22e-3 | 5.95e-4 | 1.11e-3 |
| C0 | 7.30e-3 | 4.02e-3 | 3.11e-3 | 9.03e-4 | 5.06e-4 |
| G0 | 2.20e-4 | 1.82e-4 | 1.52e-4 | 1.40e-4 | 1.34e-4 |
| G0-200 | 2.49e-4 | 1.94e-4 | 1.49e-4 | 1.34e-4 | 1.24e-4 |

Time and oracle calls to reach a test L² (first epoch at or below it; mean over the seeds
that reach it):

| cell | 6.70e-4 (A1's final mean): time | oracle calls | 4.60e-4 (A1's best-so-far mean): time | oracle calls | 2.0e-4 |
| --- | --- | --- | --- | --- | --- |
| A1 | 3,403 s (3/3) | 2,975 | 5,420 s (1/3) | 4,804 | never |
| A0 | 3,114 s (3/3) | 3,006 | 4,926 s (1/3) | 4,806 | never |
| C0 | 5,073 s (3/3) | 4,171 | never | – | never |
| G0 | 419 s (3/3) | 6,731 | 553 s (3/3) | 8,338 | 1,478 s (3/3) |
| G0-200 | 523 s (3/3) | 2,287 | 719 s (3/3) | 2,959 | 1,677 s (3/3) |

Gauss–Newton diagnostics: no step rejected and no NaN in the six long GN runs; λ at its
floor 1e-8 in each; CG used on average 64–66 of its 100 iterations in G0 (81–89 at equal
time: later steps converge sooner, so G0's median step took 8.9 s here against 11.3 s) and
98 in G0-200.

Peak GPU memory: 3.7–17.7 GiB in 12 of the 15 runs, far above any run of stages 1–2, and
459–1,344 MiB in the last three (A0 and C0 seed 44, G0-200 seed 44), as in stages 1–2. The
sampling is of the whole device, so the 12 high values most likely include another process;
they are not a measure of these runs.

## Verdicts at the long budget

- **A1 → G0: 5.0×** (6.70e-4 → 1.34e-4; every G0 seed below every A1 seed's best so far).
  On the A cells' steadier figures, 4.5× (the mean of the last 600 epochs) and 3.4× (best so
  far, PETScML's legend metric, against G0's final). Six times the budget does not close
  the gap: A1 gains 1.8× from T to 6T (paired seeds 42–44), G0 1.6×.
- **A1 → A0 (the weight decay): none, again.** The final means differ (6.70e-4 against
  1.11e-3) only through A0 seed 43's last epoch; the means of the last 600 epochs are equal
  (6.05e-4 and 6.04e-4) and so are the best-so-far means (4.60e-4 against 4.53e-4).
- **A0 → G0 (the optimiser): all of the gap**, 4.5× on the last 600 epochs' mean (8.3× on
  the final, inflated by seed 43).
- **In time:** G0 reaches A1's final mean in 419 s, 8.1× sooner than A1 (3,403 s), and A1's
  best-so-far mean in 553 s, which A1 reaches on one seed only (5,420 s). No first-order run
  reaches 2.0e-4; every GN run does (in 1,478 s on
  average for G0, 1,677 s for G0-200).
- **G0-200 against G0: the same** (1.25e-4 against 1.34e-4; G0 lower on seed 42, G0-200 on
  43 and 44) at a fifth of the oracle calls (24,618 against 129,623).
- **C0 against A:** our Adam with the cosine ends below both A cells' final means (5.06e-4)
  but not below their best so far (4.94e-4 against 4.60e-4 and 4.53e-4); its edge at equal
  time (1.6×) is the annealing to 1e-5, which removes the A cells' oscillation; at 6T the
  last 600 epochs' means are within 4 % (5.81e-4 against 6.05e-4).

## O1 verdict on Burgers

1. **The replication holds.** A1 lands inside D10's band (1.05e-3 at T, ratio 0.75 to
   PETScML's 1.4e-3).
2. **PETScML's gap is the optimiser, not the weight decay.** G0 beats the reference recipe
   by 4.9× at equal time and 5.0× at 6T on the final error (3.4× at 6T on the best so far),
   on every seed; A0 closes none of it.
3. **The size of the gap is about 5×, not an order of magnitude.** §3.1 phrases the test as
   "if G0 still wins by an order of magnitude over A0, Gauss–Newton's advantage on Burgers is
   real". A0 closes none of the gap, so it is not the weight decay. In error the advantage is
   3.4–5×; in time to reach the A cells' error it is 2.4× at equal time (to A1's final at T)
   and 8.1× at the long budget (to A1's final at 6T).
4. **Coupled weight decay traps both methods.** μ = 1e-4 stops G1 at 1.02e-2 (48× worse than
   G0) and coupled L2 at 1e-4 stops C1 at 8.38e-3 (13× worse than C0). AdamW's decoupled
   decay at the same 1e-4 does nothing either way.
5. **Batch 200 Gauss–Newton equals full batch** in error at both budgets with a fifth of
   PETScML's oracle calls.
6. **Oracle calls do not predict time on this GPU.** G0 spends about 21× A1's oracle calls in
   the same time, at both budgets.
