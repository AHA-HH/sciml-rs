# CO2.2 L-BFGS pilot: results

Plan: `docs/optimisers/tasks/CO2.2.md`. Run 2026-11-28, 16:03–17:43 UTC, on the VM (2× A100,
cuda, Burn 0.23.0-pre.2) at commit `b223ca0`, from `docs/optimisers/co0_1_runs.sh`. Seed 42,
stage 3 (n 129, s 64, p 0, N 1,000), full batch (D4), strong Wolfe, lr 1, μ 0, equal time
B = 2,952 s (CO0.1). Two cells per GPU one after the other, the GPUs at once: GPU 0 ran H10-I1
then H100-I20, GPU 1 H100-I1 then H10-I20. Every number below is read from the run files
(`metrics.csv`, `lbfgs_steps.csv`, `costs.json`, `errors.json`); the run directories are
`runs/poisson_fno_n129_s64_p0_lbfgs_{1795881816, 1795881816_1, 1795884787, 1795884789}`.

## The pilot table

| cell | history | `max_iter` | `max_eval` | steps | closure evals | per step (mean / max) | median step | final Φ | train L² | test L² | error 3 | error 4 | peak memory | checkpoint share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H10-I1 | 10 | 1 | 10 | 1,564 | 3,396 | 2.17 / 5 | 1.15 s | 3.69e-4 | 2.480e-2 | 2.559e-2 | 2.559e-2 | 2.560e-2 | 12,650 MiB | 5.7 % |
| H100-I1 | 100 | 1 | 10 | 1,187 | 2,532 | 2.13 / 5 | 1.23 s | 2.90e-4 | 2.194e-2 | 2.256e-2 | 2.256e-2 | 2.257e-2 | 14,461 MiB | 24.3 % |
| H10-I20 | 10 | 20 | 25 | 201 | 4,894 | 24.35 / 26 | 14.37 s | 2.14e-4 | 1.890e-2 | 1.931e-2 | 1.931e-2 | **1.932e-2** | 17,187 MiB | 0.5 % |
| H100-I20 | 100 | 20 | 25 | 176 | 4,237 | 24.07 / 26 | 16.03 s | 1.98e-4 | 1.818e-2 | 1.845e-2 | 1.845e-2 | **1.845e-2** | 19,334 MiB | 2.8 % |

CO0.1, seed 42 at B (error 4): Adam 9.637e-3; GN200-D (cap 150) 5.846e-3.

- **Columns:** closure evaluations are `costs.json`'s backward passes. Each one is a forward
  and a backward (D7). The forward count is higher by one per step (the metrics forward).
  Training times: 2,960–2,970 s, since the budget stops a run after the first epoch that ends
  over B. The checkpoint share is (`training_time_s` − Σ `epoch_time_s`) / `training_time_s`:
  checkpoint writes plus setup, since `epoch_time_s` stops before the checkpoint.
- **No stalls:** no step has `phi_after == phi_before`. The I1 cells' `max_eval` of 10 never
  bound (at most 5 evaluations in a step). The I20 cells reached 26 = `max_eval` + 1 in 10
  and 12 steps (Burn's line search makes one trial before its own count, plan "Read first").
- **Φ:** still falling at B in every cell (H100-I20: 7.1e-4, 3.8e-4, 2.6e-4 and 2.0e-4 at a
  quarter, half, three quarters and all of its steps). None has converged.
- **The first step** takes 52 s in every cell (cuda kernel compilation). Its share of B is
  the same everywhere.

## What it shows

1. **`max_iter` 20 beats 1 at both histories.** Error 4 is 1.93e-2 against 2.56e-2 at
   history 10, and 1.85e-2 against 2.26e-2 at history 100. Each I20 step costs about 24
   closure evaluations and moves θ up to 20 times. An I1 step costs about 2.2 evaluations and
   moves it once, and its fixed per-epoch costs (the metrics forward, the test evaluation,
   checkpoints every 25 epochs) come about 11× as often for the same number of evaluations.
   With the per-epoch costs counted, I20 made 1.4–1.7× the closure evaluations of I1 in the
   same time.
2. **History 100 beats 10 at equal time** (−4.5 % at I20, −11.8 % at I1), at +2.1 GiB peak
   memory and a 12 % slower step at I20. At I1, history 100 lost 24 % of its time to
   checkpoints (about 1.9 GB written every 25 short epochs) and still won. Without that
   share, its margin would likely be larger.
3. **L-BFGS is about 2× Adam's error 4 at equal time**, and 3.2× GN200-D's. Its best cell,
   1.845e-2, against Adam's 9.637e-3 and GN's 5.846e-3 on the same seed. The reason is not
   settled by this pilot; candidates are Φ in f32 on a line search (CO2.1's R1) and the full
   batch's few steps against Adam's 50 batches per epoch. O4 compares the arms; this table
   only chooses L-BFGS's settings.
4. **Updates:** steps and passes were enough to compare the cells. Closure evaluations are
   the cost, and an I20 step's inner iterations are at most `max_iter`. The uncounted inner
   iterations (accepted 2026-11-27) did not get in the way.

## D5, proposed

Rule (plan): the lowest error 4; among cells within 5 % of the lowest, the smaller history,
then the smaller `max_iter`.

- The lowest is H100-I20, 1.845e-2. H10-I20 is 1.932e-2, +4.7 %, inside the 5 %. The I1
  cells are 22 % and 39 % above it.
- **Proposed: strong Wolfe, lr 1, history 10, `max_iter` 20, `max_eval` 25 (H10-I20).** It
  carries 2.1 GiB less peak memory and a faster step.
- The alternative is history 100 (H100-I20, the lowest error).
- **Limitation:** one seed. Adam's error 4 at B spreads about 14 % over seeds 42–46 (CO0.1),
  so the 4.7 % between the two I20 cells is not resolved. The 5 % rule decides on cost, not
  on a measured difference.
- Either way, `max_eval` must travel with D5: the literal `LBFGS_MAX_EVAL` is `None`, Burn's
  ⌊1.25 `max_iter`⌋ = 25 at `max_iter` 20, the same value. So at `max_iter` 20 the literals
  need only `LBFGS_HISTORY` changed for H10-I20.
