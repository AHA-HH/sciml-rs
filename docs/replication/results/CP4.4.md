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

## CP4.4c: the profile

*Runs 2026-12-22, written the same day. Plan and method: `docs/replication/tasks/CP4.4c.md`.*

**A Gauss–Newton step is forward passes.** About 90 % of its time is forwards, over half of it
in the finite-difference J v alone; backwards are about 10 %, CG's own vectors 0.01 %. The
measured parts add up to the step to within 4 % in 41 of CP4.4b's 42 steps. **Neither TF32 nor
f16 makes this model faster.**

Run by the orchestrator on the VM (A100 80GB PCIe, driver 610.57.04, GPU 1, cuda) through
`docs/replication/cp4_4c_profile.sh`, seed 42: `gn_*` at commit `23886c2`, the rest at
`7476fb2`. All seven cases ended with exit code 0, 57 min in all without the builds. Logs, run directories and
utilisation samples on the Mac: `~/Code/sciml-rs/runs/2d_ns_profile/`.

### One chunk of 50

Medians of 3, in seconds, each part synchronised to the host (`spikes/ns_profile`):

| Part | Passes | f32 | TF32 |
|---|---|---|---|
| `residual` | 1 forward, with the autodiff graph | 11.327 | 11.347 |
| `vjp` (Jᵀu) | 1 forward, 1 backward | 14.759 | 14.735 |
| `jvp` (J v, central differences) | 2 forwards, no graph | 23.013 | 22.889 |
| `cg_vectors` | one CG iteration's vector work | 0.058 | 0.057 |

So a backward alone is 3.43 s, under a third of a forward, and the graph costs a forward nothing
visible (11.33 s with it, 11.51 s without). One CG product (`vjp` + `jvp`) is 37.8 s a chunk.

### The step, scaled to the full batch

The parts are the f32 unit costs above times the pass counts, times 20 chunks; an extrapolation
from one chunk, checked here against the wall times of CP4.4b's `gn_steps.csv` (42 steps, seeds
42–44). A plain step is one without the Hutchinson probes and the adjoint check.

| Step | Backwards (s) | Tracked forwards (s) | J v forwards (s) | Φ forwards (s) | CG vectors (s) | Sum (s) | Measured (s) |
|---|---|---|---|---|---|---|---|
| Plain, 3 CG iterations | 343 | 1,133 | 1,841 | 230 | 0.2 | 3,547 | 3,461–3,536 |
| All 42 steps, share of the measured time | 10.5 % | 34.5 % | 52.4 % | 3.6 % | 0.01 % | 101.0 % | 265,275 (100 %) |

Tracked forwards are the gradient's and each Jᵀu's; Φ forwards are the candidate's in the ρ test.
Other steps, sum against measured:

| Step | Sum (s) | Measured (s) |
|---|---|---|
| Plain, 4 CG iterations | 4,303 | 4,203–4,392 |
| Plain, 5 | 5,058 | 4,979–5,019 |
| Plain, 7 | 6,569 | 6,469–6,472 |
| Plain, 12 | 10,347 | 10,193–10,264 |
| Plain, 13 | 11,102 | 10,918–11,867 |
| Step 0 (probes, adjoint check) | 6,499 | 6,259–6,374 |
| Step 10 (the same), seeds 42, 43, 44 | 11,787, 10,276, 11,032 | 11,565, 10,101, 10,913 |

- The remainder (measured minus sum) is −1.0 % over all 42 steps, median −1.5 %, from −3.8 % to
  +6.4 %. The +6.4 % is one step, seed 44's last, 11,867 s; its cause was not looked for.
- The parts predict 1,281 s + 755 s a CG iteration for a plain step. A least-squares line through
  35 of the 36 plain steps, that one left out, gives 1,251 s + 749 s.
- The probe's own two steps (100 samples, two chunks) agree too: step 0 644 s against 650 s, step
  1 358 s against 355 s.

**Host overhead.** None is visible outside the passes: the remainder is about zero. It is not
shown to be zero inside them. Over about the second Gauss–Newton step the GPU's utilisation
averaged 43 %, with about 31 % of the samples at 0 %; over AdamW's epochs 1–4 (f32) it averaged 55 %, with
under 1 % at 0 %. The unit costs include that idle time, and 0.5 s samples cannot say which operation it
belongs to. `cg_vectors` is a slight underestimate (it leaves out two dot products, an axpy and a
division of a preconditioned iteration), which changes nothing at 0.01 %.

### AdamW

Five epochs of 10 batches of 10, and 50 test samples; the rate halves every epoch, so the metrics
compare the arms and are no training result.

| Arm | Epoch 0 (s) | Epochs 1–4, median (s) | Test metric after epoch 4 (initial 0.5672) |
|---|---|---|---|
| f32 | 115.5 | 32.31 | 0.5307 |
| TF32 | 45.4 | 32.43 | 0.5307 |
| Mixed precision (f16) | 247.6 | 32.49 | 0.5618 |

**Per batch of 10: 2.6–3.2 s.** The epoch's time includes the test evaluation. The upper figure
subtracts nothing; the lower one subtracts the 6.76 s that the same evaluation took before
training, tuning included. The plan's correction (half a `jvp`, 11.5 s) is not used: it is more
than that measured evaluation. CP4.4b agrees: its epochs of 100 batches and 200 test samples have
medians of 315–317 s, so at most 3.2 s a batch. That replaces the estimate of 10 min an epoch
below; likewise the probe's 280 s for a full-batch pass is measured here as 227 s a forward and
69 s a backward.

### TF32 and mixed precision

| | Speed | Accuracy |
|---|---|---|
| TF32, Gauss–Newton | step 1: 356.6 s against 362.8 s for the epoch, 1.7 % less; the spike's three pass parts within 0.6 % | Φ after each step equal to 2e-7 (relative); step 0's adjoint error 8.7e-7 against 3.5e-8 |
| TF32, AdamW | none (32.43 s against 32.31 s) | test metric equal to 3e-6 (relative) |
| f16, AdamW | none (32.49 s against 32.31 s) | test metric 0.5618 against 0.5307: over five epochs it falls 0.005 where f32 falls 0.037 |

Epoch 0 differs probably because of compilation and tuning; the cases ran in the order f32, TF32,
mixed on shared caches, so it is not read as a speed-up. The f16 arm ran without a loss scale
(`LOSS_SCALE` unset); small gradients rounding to zero is a possible cause of its worse training,
not tested. One seed and five epochs. No time is saved, probably because little of the time is
in the arithmetic these settings change (matrix products for TF32); the profile does not split a
forward into its layers, so this too is untested.

### Against PETScML

On the same model of GPU, their code in f64 at chunks of 20 (CP4.2), ours in f32 at chunks of 50:

| | Ours | PETScML | Ratio |
|---|---|---|---|
| Navier–Stokes, one CG iteration (full batch, s) | 755 | LS-GN 320, TR-GN 346 | 2.2–2.4 times slower |
| Navier–Stokes, one full-batch pass (the run's `costs.json` time over all its forwards and backwards, s) | 178 (seed 42) | LS-GN 98, TR-GN 99 | 1.8 times slower |
| Navier–Stokes, oracle calls per second | 0.0031 (seed 42) | TR-GN 0.0069, LS-GN 0.0071 | 2.2–2.3 |
| Burgers, oracle calls per second (`gates/P2.md` §2.2) | 18 | TR-GN 63, LS-GN 59 | 3.2–3.5 |

Ours is slower a pass although it computes in f32. A CG iteration also takes one pass more: three
forwards and a backward, with J v by central differences, against their two forwards and a
backward. The framework, the precision, the chunk and the J v method all differ, so this is the
cost of each code, not of one cause.

### Recommendation

The probe was to say whether to run CP4.4b as planned or change something first. CP4.4b has
since run, by the author's decision, so this looks back:

- **Keep CP4.4b's runs.** Neither TF32 nor f16 would have bought steps within the 24 h, and the
  runs' cost is explained by their passes.
- **For later runs, leave TF32 and f16 off on this model.** Their cost comparison is the library's
  M5 (D20); this result is one input to it.
- **The lever is the forward pass**: its own cost (the utilisation says the GPU is not full), and
  the two forwards of each J v, half the step. The next measurement would be a forward's split by
  layer. Any such change or task is a decision for the author.

## AdamW: the cost it implies

From the same pass cost, an AdamW step at batch 10 (one forward and one backward with autodiff)
is at least 2 × 3 s, so an epoch of 100 steps is about 10 min and 500 epochs (Fig. 3's REF,
`fourier_3d.py`'s schedule) about 3.5 days a seed on one GPU, against PETScML's 44 s an epoch
(CP4.2a's 2,192 s for 50). An estimate, not a measurement; the runs' plan measures it first.
