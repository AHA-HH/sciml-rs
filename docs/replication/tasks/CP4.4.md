# CP4.4 Our Navier–Stokes runs

Started 2026-12-16 on `replication/cp4-4`. Roadmap: "CP4.4 Our Navier–Stokes runs" (P4).
Proposal: §7 ("Our side"), §10 (P4), R6, D7.

**The go (the author, 2026-12-16) covers the memory probe only.** The AdamW and Gauss–Newton
runs at seeds 42–44 wait for D7's sign-off and a new go.

## Goal
Measure what batch our Gauss–Newton step fits on one A100 for the Navier–Stokes `FNO<5>`,
propose D7's batch from it, then run our AdamW and Gauss–Newton at seeds 42–44 beside CP4.2.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
Roadmap: "A memory probe of our Gauss–Newton step (D7's batch proposed from it; the 1,000
repeated inputs are 6.6 GB in f32, CP4.3), then our AdamW and Gauss–Newton at seeds 42–44, set
beside CP4.2 on the four axes. *Done when:* `docs/replication/results/CP4.4.md`."
D7: "from a memory probe; full batch if it fits". R6: "D7's probe; batch or gradient
accumulation".

| Step | Shown by | State |
| --- | --- | --- |
| 1. The memory probe | `results/CP4.4.md`, "The memory probe" | done 2026-12-18 |
| 2. D7's batch | the author's sign-off, the roadmap's D7 row | signed off 2026-12-18 (Q1) |
| 3. AdamW and Gauss–Newton, seeds 42–44 | `results/CP4.4.md` | CP4.4b, after CP4.4a and a new go |

## Read first
`examples/train/navier_stokes.rs`, `examples/train/common/`; `training/gn.rs`,
`optim/gauss_newton/{step,products,cg}.rs`; `results/CP4.2.md`; CP4.1's probe
(`tasks/CP4.1.md`); CP4.3's plan.

## Changes
- `docs/replication/cp4_4_probe.sh` (new): the probe. Nothing in the crate: the batch is
  `GN_BATCH_SIZE`, each step's time, CG iterations and passes are `gn_steps.csv`'s.
- This plan; later the results file, the roadmap and the progress log.
- Conventions: none. Dependencies: none.

## What to expect
A step holds one batch's autodiff graph at a time (`vjp`; `jvp`'s two forwards record none),
beside the uploaded splits: inputs 1,200 · 64 · 64 · 40 · 10 and targets 1,200 · 64 · 64 · 40
in f32, 8.7 GB. The largest activation is the projection's hidden layer, 128 channels on
64 · 64 · 40 points: 84 MB a sample, so 84 GB (80,000 MiB) at the full batch of 1,000, in one
tensor. With the splits that is over the card's 81,920 MiB, so the full batch cannot fit in one
forward whatever the probe says. The probe finds the largest batch that does, and the seconds
per sample that price the alternative, the full batch accumulated over chunks, as PETScML's
Gauss–Newton runs do (CP4.2: chunk 20, f64).

## The probe
`train_navier_stokes`, `OPTIMIZER=gauss-newton`, the 1,000 / 200 split, seed 42, the example's
literals (CG at most 100, Hutchinson with 10 probes, μ 1e-4, λ₀ 1), f32, GPU 1, at
`GN_BATCH_SIZE` 10, 20, 40, 50, 100, 125, 200 (divisors of 1,000), ascending, up to the first
that fails. Each run is stopped after 3 steps or 600 s:
- **peak memory:** the process's, `nvidia-smi --query-compute-apps=pid,used_memory` every
  0.5 s. It is what Burn's allocator reserves, its cached blocks included, so it is the number
  that must fit but not the least memory the step needs. Step 0 runs every pass kind (the
  gradient, the Hutchinson probes, CG, the ρ check, the adjoint check); later steps add only
  the warm start (26 MB).
- **seconds per step:** `gn_steps.csv`'s `wall_time_s` with the step's CG iterations and
  passes. Step 0 also carries the probes, the adjoint check and the kernels' compilation and
  tuning, so the cost of a pass is read from steps 1 and 2.

The first steps understate a later step's CG count (CP4.1, CP4.2: 1–2 iterations at the top,
up to 100 later), so the projection to D5's 24 h is given per CG iteration, not per step.

## Tests that prove it
No new Rust code, so no new test. The script: `bash -n`, and a run on the Mac against stand-ins
for `cargo`, `nvidia-smi` and the example (Checks).

## Checks
- The stand-in run, 2026-12-16: three sizes stopped at 3 steps or at the limit, a fourth that
  fails ends the ladder; the peak is the example's own process's with a second process on the
  GPU; a second run skips every finished size; a training variable set in the shell does not
  reach the example.
- The Gauss–Newton arm on the Mac (Flex), which no run had used on `FNO<5>`,
  2026-12-18 (M2 Pro): `OPTIMIZER=gauss-newton N_TRAIN=4 N_TEST=2 GN_BATCH_SIZE=2
  GN_CG_MAX_ITERS=3 EPOCHS=1`. Two steps, each accepted (ρ 0.99993 and 1.0003, λ 1 then
  0.667), CG 3 iterations, `Converged`; adjoint error 3.1e-7; passes 24 / 15 and 14 / 5
  forward / backward, as the pass rule (`ObjectiveEvaluations`) gives them (step 0: the
  gradient, 10 probes, 3 products, a ρ check, the adjoint check; step 1: the gradient, 4
  products with the warm start's, a ρ check); 358 s and 116 s a step on Flex; test metric
  0.7373 after the epoch (4 samples); `costs.json` written. The run stays local.
- Docs: the links of the changed files.

## VM runs
The orchestrator runs them, at the author's go. The probe, GPU 1, about 1 h (the build included):

```sh
tmux new -d -s cp4-4 "bash cp4_4_probe.sh 2>&1 | tee ~/sciml-rs/logs/cp4-4-probe.log"
```

It makes its own worktree `~/sciml-rs-wt/cp4-4` at the pushed branch and builds into
`~/sciml-rs-target/cp4-4`. Output: the worktree's `runs/2d_ns_gauss_newton_memory_probe/`
(`summary.csv`, a log and a run directory per size), copied to the Mac's `runs/` under the same
name. It decides D7.

## Constraints and risks
- Constraint 1: no crate file changes, so every existing output is unchanged.
- A size that fits for 3 steps may still fail later if CG takes more iterations: CG keeps its
  iterates ⌈1.3ʲ⌉ for backtracking, at 100 iterations about 15 of 26 MB, 0.4 GB. D7's batch
  needs that margin.

## Pending runs
None. The memory probe ran 2026-12-18 (GPU 1, 13:50–14:47, `EXIT 0`): `results/CP4.4.md`.
The runs at seeds 42–44 are CP4.4b's: they wait for CP4.4a and a new go.

## Open questions
1. **D7, our Navier–Stokes Gauss–Newton batch** (`results/CP4.4.md`, "D7: the proposal").
   The full batch does not fit in one pass (batch 50 peaks at 51,494 MiB; 100 reached 80,450 of
   81,920 MiB without finishing a step in 600 s). Recommended: **A, the full batch accumulated
   over chunks of 50** (R6's gradient accumulation; PETScML's runs chunk the full batch too),
   which needs a code sub-task first (a chunked residual in `optim/gauss_newton/`, today's
   path bit for bit unchanged, `GN_CHUNK`): CP4.4 split into CP4.4a (that code, the Mac) and
   CP4.4b (the runs, the VM). About 89 min a step at 3 CG iterations, 3.7 h at 10, so 6–14
   steps within D5's 24 h. Alternative: **B, mini-batch 50** (`GN_BATCH_SIZE=50`, no code,
   runs now), stochastic Gauss–Newton, its curve not comparable step for step with Fig. 3's.
   **Signed off 2026-12-18 (the author): "A, the full batch accumulated over chunks of 50";
   CP4.4 split into CP4.4a and CP4.4b in the roadmap.**
2. **AdamW's length** (for the runs' go, not now). Our pass cost puts 500 epochs at about
   3.5 days a seed on one GPU (an estimate, `results/CP4.4.md`). Recommended: AdamW on the
   500-epoch schedule, stopped at D5's 24 h (about 140 epochs), as CP4.2's REF was judged on
   a part of its curve; alternative: all 500 epochs, about 3.5 days a seed (three seeds on two GPUs, two
   rounds, about 7 days).
   **Signed off 2026-12-18 (the author): "the 500-epoch schedule, stopped at D5's 24 h".**
