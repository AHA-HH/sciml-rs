# Does 2D Poisson training stall? (the supervisors' step 2)

2026-12-14. Adam against Gauss–Newton at batch 200 and at full batch, on 2D Poisson
(stage 3, n = 129, K = 64, s = 64, p = 0, N = 1000, the 200 test samples), on PETScML's
four axes, from runs already on the Mac. No training was done for this note. Wall clock is the
headline axis (the supervisors asked for runtime plots); epochs, steps and oracle calls are the
supporting axes.

## Answer

**No long stall on Poisson.** Gauss–Newton, at batch 200 and at full batch, starts at the zero
predictor's level and leaves it within 5 steps. The training batch's RMS relative L² stays
near 1 for 2–3 steps (0.96–0.99 after step 2) and is 0.53–0.87 after step 4. It falls below
0.5 after step 5 (step 6 on one seed). That takes **20–29 s at batch 200 and 71–76 s at full
batch**. Adam shows no stall that the records can see: its test metric is already 0.27–0.38
after its first epoch (50 steps). That epoch ends at 9 s on the fork and at 16–19 s on Burn
0.23, or 79 s for seed 42, which had a slow start (see the notes under the tables). Steps
inside that epoch were not recorded.
This is the short stall of our Burgers runs (P2: 1–6 steps) and of Navier–Stokes' TR-GN at
δ₀ 10 (CP4.2a: 4 steps). PETScML's long plateau is not seen: Fig. 1's 5–60 epochs on Burgers
and Fig. 3's 5–6 epochs at the top on Navier–Stokes.

Later in training some arms flatten, and none of this is the initial stall:
- **Gauss–Newton at μ = 1e-4 stops at about 2.2e-2** (batch 200) and 2.8e-2 (full batch).
  This is the weight-decay floor of Phase 10 ([results.md](results.md), "Weight decay is what
  limits Gauss–Newton"). At batch 200 and μ = 0 the curves keep falling (best 3.95e-3 in the
  5,400 s run, though its final test L² is 5.58e-3).
- **Full-batch Gauss–Newton at μ = 0 also levels off, at about 2.1e-2**: test L² 2.172e-2 at
  2,799 s (epoch 60, `metrics.csv`) and 2.120e-2 at 5,411 s, with φ at 2.26e-4 to 2.25e-4 over its last 40
  steps. So full batch flattens late at both μ, near 2.1e-2 and 2.8e-2.
- **Full-batch Gauss–Newton has a shoulder at 0.26–0.21** from step 7 to step 11, before it
  falls again: 0.264, 0.245, 0.240 (0.234 at μ = 0), 0.232, 0.215 (0.225), over about 190 s
  (138–329 s at μ = 1e-4, 132–319 s at μ = 0). It is seed 42 only, the one full-batch seed.

## Runs

Two sets, each on its own time axis. Every run is `cuda` (`costs.json`'s `backend_features`)
on one A100 of the VM, f32, but the two sets differ in Burn. Adam's step is 3.4× slower on
Burn 0.23 than on the fork (optimisers CO0.1), so their seconds do not compare.

- **Fork** (Phase 10: Burn fork `ddfa9af`, commit `9dbeb91`, equal-time budget 859.4 s):
  Adam, seeds 42–44 (`runs/2d_poisson_gauss_newton_matrix/`); GN200-D at μ = 1e-4, seeds
  42–44 (same folder); GN200-D at μ = 0, seeds 42–44 (`…_followups/mu0_seeds/`); GN200-D at
  μ = 0 over 5,400 s, seed 42 (`…_followups/run2_mu0/`); full-batch GN (batch 1000) at
  μ = 1e-4 and at μ = 0 over 5,400 s, seed 42 (`…_followups/run3_fullbatch_mu1e-4/`,
  `run3b_fullbatch_mu0/`). Full-batch GN exists only here.
- **Burn 0.23** (optimisers CO0.1: binaries built at `911a64e`, except Adam seeds 42 and 44 at
  `29a21e2`, which differs only in docs and the run script (CO0.1, "Provenance"; their
  `costs.json` commits are wrong there); equal-time budget B = 2,952 s): Adam,
  seeds 42–46, and GN200-D at μ = 0 with CG cap 150, seeds 42–46
  (`runs/2d_poisson_optimisers_reference_arms/`). These are the runs behind the reference
  means: Adam 1.029e-2 and GN200-D 6.341e-3 ([CO0.1](../../optimisers/results/CO0.1.md)).
  The two-GPU seed-46 run (`seed46_1795627012`) is left out.

Each run's arm is from its `train_cfg.json` (batch size, `optimizer`, its `weight_decay`
and `cg_max_iters`) and `costs.json` (budget, time), matched to
[results.md](results.md) and CO0.1's tables (CO0.1's run directories through its
`progress.txt`). GN200-D is Gauss–Newton at batch 200 with the Hutchinson-diagonal
preconditioner; μ is its weight decay.

## How the curves start

These runs predate CP0.4, so they have no `initial.json`. Each test curve starts at the end
of the first epoch: after 50 steps for Adam, 5 for GN200, 1 for full-batch GN. The D5
plateau below is therefore a lower bound by one epoch, and it reads 0 whenever the first
epoch already ends below 0.5. That is the case for every Adam run and for all but one
GN200 run.

For Gauss–Newton, `gn_steps.csv` does record every step. At μ = 0 its φ is ½·mean eᵢ² on the
step's batch of training samples, so √(2φ) is the batch's RMS relative L². At step 0 it is
0.996–1.014 in every GN run: they start at the zero predictor's level. At μ = 1e-4, φ also
holds ½μ‖θ‖², so √(2φ) is approximate there. The column "train < 0.5" uses it to place the
end of the stall within epoch 1, on training batches, not the test set. Adam has no
per-step record.

## Plateau table

D5: from the first point with test metric ≤ 1.1 to the first below 0.5 (`replication_plots`).
"First test" is the test metric after epoch 1 and the seconds when that epoch ended.
"Train < 0.5" is the first step after which √(2φ) is below 0.5, and its seconds from the start
of training (GN only). The tables `replication_plots` wrote are
[stall/fork.md](stall/fork.md) and [stall/burn023.md](stall/burn023.md); the columns here are
theirs, reordered, plus the two early columns.

### Fork (Phase 10)

| run | D5 plateau s | D5 plateau steps | first test (s) | train < 0.5: step (s) | best test | final test | epochs | steps | oracle calls | time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam-42 | 0.0 | 0 | 0.277 (9) | – | 1.094e-2 | 1.095e-2 | 500 | 25000 | 1000 | 862.7 |
| Adam-43 | 0.0 | 0 | 0.296 (9) | – | 1.039e-2 | 1.040e-2 | 500 | 25000 | 1000 | 869.7 |
| Adam-44 | 0.0 | 0 | 0.309 (9) | – | 1.045e-2 | 1.046e-2 | 500 | 25000 | 1000 | 845.9 |
| GN200-D μ 1e-4, 42 | 0.0 | 0 | 0.407 (25) | 5 (21) | 2.161e-2 | 2.161e-2 | 16 | 80 | 1568 | 890.7 |
| GN200-D μ 1e-4, 43 | 0.0 | 0 | 0.411 (25) | 5 (21) | 2.156e-2 | 2.156e-2 | 17 | 85 | 1559 | 872.2 |
| GN200-D μ 1e-4, 44 | 0.0 | 0 | 0.437 (23) | 5 (20) | 2.169e-2 | 2.169e-2 | 16 | 80 | 1630 | 913.2 |
| GN200-D μ 0, 42 | 0.0 | 0 | 0.407 (25) | 5 (21) | 1.199e-2 | 1.199e-2 | 16 | 80 | 1607 | 896.4 |
| GN200-D μ 0, 43 | 0.0 | 0 | 0.410 (25) | 5 (21) | 8.633e-3 | 8.633e-3 | 17 | 85 | 1655 | 915.2 |
| GN200-D μ 0, 44 | 0.0 | 0 | 0.437 (23) | 5 (20) | 6.537e-3 | 6.537e-3 | 16 | 80 | 1653 | 910.3 |
| GN200-D μ 0, 5,400 s, 42 | 0.0 | 0 | 0.407 (25) | 5 (21) | 3.950e-3 | 5.581e-3 | 95 | 475 | 9878 | 5419.5 |
| GN full μ 1e-4, 42 | 53.7 | 4 | 0.993 (30) | 5 (76) | 2.837e-2 | 2.837e-2 | 108 | 108 | 10570 | 5402.6 |
| GN full μ 0, 42 | 53.8 | 4 | 0.993 (22) | 5 (71) | 2.120e-2 | 2.120e-2 | 133 | 133 | 10677 | 5412.9 |

### Burn 0.23 (CO0.1)

| run | D5 plateau s | D5 plateau steps | first test (s) | train < 0.5: step (s) | best test | final test | epochs | steps | oracle calls | time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam-42 | 0.0 | 0 | 0.302 (79) | – | 9.599e-3 | 9.633e-3 | 500 | 25000 | 1000 | 3064.9 |
| Adam-43 | 0.0 | 0 | 0.300 (19) | – | 1.095e-2 | 1.095e-2 | 500 | 25000 | 1000 | 2912.2 |
| Adam-44 | 0.0 | 0 | 0.375 (18) | – | 1.104e-2 | 1.105e-2 | 500 | 25000 | 1000 | 3035.7 |
| Adam-45 | 0.0 | 0 | 0.269 (18) | – | 9.929e-3 | 9.933e-3 | 500 | 25000 | 1000 | 2919.2 |
| Adam-46 | 0.0 | 0 | 0.289 (16) | – | 9.806e-3 | 9.841e-3 | 500 | 25000 | 1000 | 2813.5 |
| GN200-D cap 150 μ 0, 42 | 0.0 | 0 | 0.427 (31) | 5 (26) | 5.841e-3 | 5.841e-3 | 23 | 115 | 4551 | 3123.8 |
| GN200-D cap 150 μ 0, 43 | 0.0 | 0 | 0.425 (31) | 5 (25) | 4.850e-3 | 4.850e-3 | 27 | 135 | 4774 | 3136.4 |
| GN200-D cap 150 μ 0, 44 | 42.0 | 5 | 0.609 (29) | 6 (29) | 4.473e-3 | 4.473e-3 | 25 | 125 | 4573 | 2988.5 |
| GN200-D cap 150 μ 0, 45 | 0.0 | 0 | 0.370 (31) | 5 (26) | 1.008e-2 | 1.008e-2 | 25 | 125 | 4633 | 3002.1 |
| GN200-D cap 150 μ 0, 46 | 0.0 | 0 | 0.363 (33) | 5 (27) | 6.421e-3 | 6.421e-3 | 25 | 125 | 4613 | 2976.6 |

Notes:
- Adam-42 on Burn 0.23 took 79 s for its first epoch, against about 6 s for each later
  epoch and 16–19 s for the other seeds' first. CO0.1 suspects another process on GPU 0 when
  this run started (its 3,048 MiB peak). Its wall-clock curve is shifted right by about 60 s.
- Best and final test are the tables' last-epoch test L², not error 4. Error 4 is in
  [results.md](results.md) and CO0.1.
- Full-batch GN's D5 plateau (4 steps, 54 s) starts at its first recorded point, step 1. With
  the initial point at the zero level, which √(2φ) at step 0 indicates (1.006 and 1.001), it
  would be 5 steps.

## Plots

Best-so-far test metric and training loss, four log–log panels each (epochs, optimiser steps,
oracle calls, wall clock; **wall clock is the lower right panel**):

- Fork: `docs/poisson2d/phase10/stall/fork_test.png`, `stall/fork_loss.png`
- Burn 0.23: `docs/poisson2d/phase10/stall/burn023_test.png`, `stall/burn023_loss.png`

The repository ignores `*.png`, so the plots are not committed. Regenerate them, and the
tables `stall/fork.md` and `stall/burn023.md`, from the repository root (needs gnuplot) with:

```sh
R=runs   # the Mac's run folders
M=$R/2d_poisson_gauss_newton_matrix
F=$R/2d_poisson_gauss_newton_followups
C=$R/2d_poisson_optimisers_reference_arms
cargo run --release --example replication_plots -- docs/poisson2d/phase10/stall/fork.md \
  Adam-42=$M/poisson_fno_n129_s64_p0_1794397601 \
  Adam-43=$M/poisson_fno_n129_s64_p0_seed43_1794398465 \
  Adam-44=$M/poisson_fno_n129_s64_p0_seed44_1794399337 \
  GN200-mu1e-4-42=$M/poisson_fno_n129_s64_p0_gn_1794402852 \
  GN200-mu1e-4-43=$M/poisson_fno_n129_s64_p0_seed43_gn_1794406583 \
  GN200-mu1e-4-44=$M/poisson_fno_n129_s64_p0_seed44_gn_1794410282 \
  GN200-mu0-42=$F/mu0_seeds/poisson_fno_n129_s64_p0_gn_1794488531 \
  GN200-mu0-43=$F/mu0_seeds/poisson_fno_n129_s64_p0_seed43_gn_1794489434 \
  GN200-mu0-44=$F/mu0_seeds/poisson_fno_n129_s64_p0_seed44_gn_1794488536 \
  GN200-mu0-long-42=$F/run2_mu0/poisson_fno_n129_s64_p0_gn_1794430200 \
  GNfull-mu1e-4-42=$F/run3_fullbatch_mu1e-4/poisson_fno_n129_s64_p0_gn_1794435638 \
  GNfull-mu0-42=$F/run3b_fullbatch_mu0/poisson_fno_n129_s64_p0_gn_1794489454
cargo run --release --example replication_plots -- docs/poisson2d/phase10/stall/burn023.md \
  Adam-42=$C/poisson_fno_n129_s64_p0_1795608958 \
  Adam-43=$C/poisson_fno_n129_s64_p0_seed43_1795621243 \
  Adam-44=$C/poisson_fno_n129_s64_p0_seed44_1795612026 \
  Adam-45=$C/poisson_fno_n129_s64_p0_seed45_1795621243 \
  Adam-46=$C/poisson_fno_n129_s64_p0_seed46_1795624198 \
  GN200-cap150-mu0-42=$C/poisson_fno_n129_s64_p0_gn_1795695598 \
  GN200-cap150-mu0-43=$C/poisson_fno_n129_s64_p0_seed43_gn_1795734177 \
  GN200-cap150-mu0-44=$C/poisson_fno_n129_s64_p0_seed44_gn_1795734197 \
  GN200-cap150-mu0-45=$C/poisson_fno_n129_s64_p0_seed45_gn_1795737314 \
  GN200-cap150-mu0-46=$C/poisson_fno_n129_s64_p0_seed46_gn_1795737186
```

What the wall-clock panels show (crossings computed from `metrics.csv`, each run's
best-so-far test L² against the same seed's Adam at the same second): Adam leads early in
every pair, except for seconds 79–85 of Burn 0.23 seed 42. That is an artefact of Adam-42's
slow first epoch: GN is at 0.221 there, while Adam is at 0.302, then 0.209 from 85 s. On the fork, GN200-D at μ = 0 crosses Adam at 570 s (seed 43) and 360 s (seed
44). Its equal-time seed 42 never does (1.199e-2 at the end against Adam's 1.094e-2), but the
5,400 s run of the same seed and settings crosses at 558 s. GN at μ = 1e-4 never crosses. On
Burn 0.23, where Adam's step is 3.4× slower, GN200-D crosses at 951 s, 1,278 s, 1,680 s and
2,245 s (seeds 42, 43, 44, 46). Seed 45 never crosses (1.008e-2 against 9.929e-3).
Neither set has a flat stretch at the top beyond the 4–5 GN steps above.

## Against Burgers (P2) and Navier–Stokes (CP4.2a)

| problem, code | solver | at the zero level / D5 plateau | source |
| --- | --- | --- | --- |
| 2D Poisson, ours | GN200-D (any μ, cap) | below 0.5 after 5 steps (6 on one seed), 20–29 s | this note |
| 2D Poisson, ours | full-batch GN | below 0.5 after 5 steps, 71–76 s; D5 4 steps from step 1 | this note |
| 2D Poisson, ours | Adam | none visible; 0.27–0.38 after the first epoch (50 steps) | this note |
| 1D Burgers, PETScML's code and ours | TR-GN, LS-GN, L-BFGS, LS-H, TR-H; our full-batch GN | 1–6 steps in every setting; full-batch runs leave the zero level within 0–6 steps and 0–8.3 s | [P2 gate](../../replication/gates/P2.md) §2.1 |
| 1D Burgers, PETScML's Fig. 1 | the same | about 5–60 epochs (not reproduced) | P2 gate §2.1 |
| 2D Navier–Stokes, PETScML's code | TR-GN δ₀ 10 | below 0.5 at step 5 (4 steps), 2 steps at the top; about 3,767 s a step | [CP4.2a](../../replication/results/CP4.2a.md) |
| 2D Navier–Stokes, PETScML's code | L-BFGS | below 0.5 at step 16 (15 steps), 8 steps at the top | CP4.2a |
| 2D Navier–Stokes, PETScML's code | REF (Adam) | below 0.5 within the first epoch | CP4.2a |
| 2D Navier–Stokes, PETScML's Fig. 3 | TR-GN, L-BFGS | 5–6 epochs at the top | CP4.2a |

On Poisson, Gauss–Newton's stall is the length of Burgers' (4–5 steps against 1–6) and of
Navier–Stokes' TR-GN at δ₀ 10 (4 steps). Adam leaves the top within an epoch on all three
problems. In wall clock the Poisson stall is short, 20–76 s. On Navier–Stokes a TR-GN step
alone takes about an hour. CP4.2b, the Navier–Stokes runs to D5's 24 h cap (TR-GN δ₀ 0.2,
LS-GN), is still open.

## Limits

- No initial points (pre-CP0.4) and no per-step record for Adam. Whether Adam stalls inside
  its first 50 steps is not measured; its first point is already at 0.27–0.38.
- Full-batch GN is one seed (42) on the fork only.
- The "train < 0.5" column reads the training batch, not the test set. At μ = 1e-4, φ includes
  the weight-decay term.
- The seconds of the two sets are on different Burns and must not be compared with each
  other.
