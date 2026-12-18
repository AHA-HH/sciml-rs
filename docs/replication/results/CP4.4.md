# CP4.4 Our Navier–Stokes runs: results

*The memory probe, 2026-12-18; D7 signed off the same day. The AdamW and Gauss–Newton runs at
seeds 42–44 are CP4.4b's, after CP4.4a and a new go.*

## The memory probe

Run on the VM (A100 80GB PCIe, driver 610.57.04, 81,920 MiB; GPU 1, nothing else on it) by
the orchestrator, 2026-12-18, 13:50–14:47, from `replication/cp4-4` at `f4d911a` through
`docs/replication/cp4_4_probe.sh` (the plan's "The probe"): `train_navier_stokes`,
`OPTIMIZER=gauss-newton`, the N1200 file's 1,000 / 200 split, seed 42, f32, cuda, the example's
Gauss–Newton literals (CG at most 100, Hutchinson with 10 probes, μ 1e-4, λ₀ 1). Each size was
stopped after 3 steps or 600 s. Runs, logs and `summary.csv` on the Mac in
`~/Code/sciml-rs/runs/2d_ns_gauss_newton_memory_probe/`. The initial test metric is 0.5662 in
every run (PETScML's 0.5666 from its own initialisation, CP4.2).

| Batch | Peak memory (the process, MiB) | Steps in 600 s | Step 0 (s) | Steps 1, 2 (s) | CG iterations | State |
|---|---|---|---|---|---|---|
| 10 | 32,488 | 3 | 188 | 56, 76 | 3, 3, 4 | fits |
| 20 | 32,518 | 3 | 315 | 106, 100 | 3, 3, 3 | fits |
| 40 | 50,450 | 1 | 463 | – | 3 | fits |
| 50 | 51,494 | 1 | 491 | – | 3 | fits |
| 100 | 80,450 | 0 | – | – | – | no step in 600 s; not tried further |

Every step was accepted, ρ 0.996–1.003, CG `Converged` at its tolerance in 3–4 iterations,
the adjoint error 3.3e-8 to 4.2e-8 (step 0). 125 and 200 were not tried: the ladder stops at the
first size without a step.

**Batch 100: slow, not shown out of memory.** Its log ends at the data's load with no error,
and the process was alive when the probe stopped it at 600 s. Step 0 took 188, 315, 463, 491 s
at 10, 20, 40, 50: at 100 between about 630 s (the slope from 40 to 50) and 890 s (a line
fitted to all four), after the load and the initial evaluation (25–79 s for the evaluation
alone). So step 0 could not have ended within 600 s even at the lower figure, and the probe
cannot say whether it would have. Its peak, 80,450 MiB of 81,920 (98 %), leaves 1,470 MiB, little beside CG's
kept iterates at 100 iterations (about 400 MiB) and any fragmentation: so 100 is not a
usable batch either way.

**Memory.** The peak is what Burn's allocator holds, cached pages included, so it moves in
steps: 10 and 20 the same, 40 and 50 nearly so. The uploaded splits are 8.65 GB (8,250 MiB) of it. From 20
to 100 the peak grows by about 600 MiB a sample, as the plan's estimate of the activations;
the full batch of 1,000 needs some 600,000 MiB in one forward, so it cannot fit in one pass, and the
projection's hidden layer alone (80,000 MiB at 1,000) rules it out before the probe.

**Time.** Step 0 carries the 10 Hutchinson probes, the adjoint check and the kernels'
compilation and tuning; steps 1 and 2 are a pass's cost: 56–106 s for 19 passes (14 forward, 5
backward; 23 for batch 10's step 2, 4 CG iterations), 0.26–0.33 s per sample and pass (0.30–0.33 at 10, 0.26–0.28 at 20). So a larger batch does not
make a pass cheaper per sample, and a full-batch pass costs about 1,000 × 0.28 ≈ 280 s
(260–330 s), whether in one piece or in chunks.

## D7: the proposal

**Signed off 2026-12-18 (the author): "A, the full batch accumulated over chunks of 50".**
CP4.4 split into CP4.4a (the chunked residual, `GN_CHUNK`, the Mac) and CP4.4b (the runs, the
VM). AdamW's length (the plan's Q2), signed off the same day: "the 500-epoch schedule,
stopped at D5's 24 h".

The full batch does not fit (above), so D7's "full batch if it fits" does not apply as worded,
and R6's alternative, gradient accumulation, is the way to keep the full batch.

**Recommended: A, the full batch accumulated over chunks of 50.** Each step's residual,
gradient and curvature products are taken over the 1,000 samples in 20 chunks of 50 (each
chunk's graph freed before the next), so the step is the full-batch Gauss–Newton step up to f32
summation order, as PETScML's runs are (CP4.2: the full batch in chunks of 20, f64). Peak about
51,500 MiB (the probe's batch 50), so room for CG's iterates. It needs code: a chunked residual for
`LeastSquares` in `optim/gauss_newton/` (`vjp`, `jvp` and the objective summed or concatenated
over chunks), with today's unchunked path bit for bit unchanged (constraint 1), and a
`GN_CHUNK` variable; a new code sub-task before the runs. Cost: a step is 7 + 4k passes for k
CG iterations (as measured: the gradient's 2, the warm start's product 4, the ρ check 1; each
iteration's product three forwards and a backward), about 280 s each: 89 min at k = 3, 3.7 h
at k = 10, and 1.6 h more every 10th step for the Hutchinson probes (20 passes). Within D5's
24 h that is roughly 6–14 steps (the probes at steps 0 and 10 included), beside CP4.2's LS-GN 11 and TR-GN 19 steps
within 24 h, enough to judge the plateau (Fig. 3: first below 0.5 at step 6 for LS-GN, 14 for
TR-GN).

**Alternative: B, mini-batch 50, no code.** `GN_BATCH_SIZE=50`, 20 Gauss–Newton steps an epoch,
each on its own batch (G3), at about the same cost per epoch as A's step. It runs now, but it is
stochastic Gauss–Newton, not the method of Fig. 3's curves, so its plateau is not comparable
step for step. Batch 10 or 20 would fit too, at the same cost per epoch.

Not recommended: batch 100 (above).

## AdamW: the cost it implies

From the same pass cost, an AdamW step at batch 10 (one forward and one backward with autodiff)
is at least 2 × 3 s, so an epoch of 100 steps is about 10 min and 500 epochs (Fig. 3's REF,
`fourier_3d.py`'s schedule) about 3.5 days a seed on one GPU, against PETScML's 44 s an epoch
(CP4.2a's 2,192 s for 50). An estimate, not a measurement; the runs' plan measures it first.
