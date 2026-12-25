# CP5.4 GN-200: the batch (H11, H12)

*Run 2026-12-23 to 2026-12-24, written 2026-12-25. Plan: `docs/replication/tasks/CP5.4.md`. One seed, 42.
The runtime figure (CP5.10) is still to be added.*

**A batch of 200 does not remove the stall; it makes it cheaper.** Over the 14 steps the full batch
was seen for, GN-200 takes the same steps at the same seed. It stays at the top for at least 10
steps and leaves the plateau between steps 16 and 20. It gets there within 24 h, which the full
batch does not, because a step costs about a fifth as much.

Our Gauss–Newton at batch 200 in chunks of 50, everything else CP4.4b's (`train_cfg.json` differs in
the batch alone, and in three later options, unset). Run by the orchestrator on the VM (A100 80GB
PCIe, GPU 1, cuda, f32) through `docs/replication/p5_runs.sh` at commit `8c1cc28`. Files on the Mac:
`~/Code/sciml-rs/runs/2d_ns_stall_causes/`.

## The run

The baseline is CP4.4b's Gauss–Newton (`results/CP4.4.md`). Steps are counted from 1 (`gn_steps.csv`
counts from 0). An epoch is 5 steps, and the test metric is measured once an epoch.

| Epoch | Steps | Ends at (s) | Test metric |
|---|---|---|---|
| initial | 0 | 0 | 0.5662 |
| 1 | 5 | 5,070 | 0.5661 |
| 2 | 10 | 11,106 | 0.5659 |
| 3 | 15 | 23,466 | 0.5022 |
| 4 | 20 | 76,310 (21.2 h) | 0.1942 |

**Stopped by the guard.** Epoch 4 ended before the 24 h budget, so a fifth began. Its first step (21)
passed 24 h, and the guard stopped the run at 30 h of wall time (108,003 s) in step 22. As the plan
has it, only the four epochs that end within 24 h count, and those are complete in the files. The run has no `costs.json`
and no `model_weights.bpk`; they are not reconstructed. `checkpoint.bin` holds the weights after step 20;
step 21's are lost. Peak memory was 50,452 MiB (`summary.csv`), as the chunk check's 50,472 at batch 100.

## Step for step, against the full batch

GN-42 is the baseline at the same seed.

| Step | λ (both) | ρ: GN-200, GN-42 | Step norm: GN-200, GN-42 | CG: GN-200, GN-42 | Test metric after: GN-200, GN-42 |
|---|---|---|---|---|---|
| 1 | 1 | 1.000, 1.003 | 0.0040, 0.0041 | 3, 3 | –, 0.5661 |
| 5 | 0.198 | 0.997, 1.003 | 0.0071, 0.0070 | 4, 4 | 0.5661, 0.5661 |
| 10 | 0.0260 | 1.047, 1.048 | 0.0554, 0.0557 | 7, 7 | 0.5659, 0.5659 |
| 12 | 0.0116 | 1.307, 1.294 | 0.167, 0.164 | 11, 11 | –, 0.5651 |
| 13 | 0.0077 | 1.636, 1.636 | 0.331, 0.327 | 13, 12 | –, 0.5625 |
| 14 | 0.0051 | 1.727, 1.723 | 0.607, 0.593 | 13, 13 | –, 0.5556 |

Over all 14 steps, λ is identical, the step norm is within 2.4 % and ρ within 1 % of GN-42's, and
CG's iterations within one. Seeds 43 and 44 differ from 42 by far more: up to 50 % in the step norm and 7 % in ρ.

What GN-200 did after that, where the baseline was not seen:

| Step | λ | ρ | Step norm | CG iterations | √(2Φ) after, on the step's batch | Time (s) |
|---|---|---|---|---|---|---|
| 14 | 0.0051 | 1.73 | 0.61 | 13 | 0.566 | 2,461 |
| 15 | 0.0034 | 2.33 | 1.74 | 14 | 0.512 | 2,690 |
| 16 | 0.0023 | 0.87 | 2.07 | 20 | 0.452 | 4,131 |
| 17 | 0.0015 | 0.91 | 2.44 | 48 | 0.316 | 8,784 |
| 18 | 0.0010 | 0.61 | 2.28 | 53 | 0.283 | 9,663 |
| 19 | 0.0010 | 0.85 | 2.01 | 75 | 0.241 | 13,398 |
| 20 | 0.00068 | 0.91 | 1.99 | 98 | 0.212 | 16,811 |
| 21 (past the cap) | 0.00045 | 0.57 | 2.26 | 100 (the cap) | 0.203 | 17,817 |

√(2Φ) is a root-mean-square relative error (Φ includes ½μ‖θ‖²) on a batch that changes every step, so
it is a guide to the test metric between epochs, not a measure of it. Every step was accepted, all but one at
CG's last iterate. Step 16, the first after the ramp's largest ρ, was backtracked to iterate 5 of 20, which is also why it took 26 % more
than its CG count predicts.

## The plateau (D5)

"At the top" is at or above 0.56, as in CP4.4b.

| | GN-200 | Baseline, seeds 42–44 | Do they differ? |
|---|---|---|---|
| Steps | at the top at step 10; 0.5022 at 15; below 0.5 by 20 | at the top through 13; 0.551–0.556 at 14 | not shown: no difference over the 14 shared steps, and the baseline ends there |
| Epochs | below 0.5 in epoch 4 | not in 14 | yes |
| Oracle calls | below 0.5 by 188 | not by 274–290 | yes |
| Wall clock | below 0.5 between 6.5 and 21.2 h | not within 24 h | yes |

The crossing lies between steps 16 and 20. √(2Φ) falls below 0.5 at step 16, which suggests the early
end; the test metric was not measured there. On the last three axes the difference follows from the
price: a step sees 200 samples, not 1,000. The first 14 steps took 20,613 s against 86,164–91,641 s.

## The verdicts

**H11 (the batch): not the cause of the stall.** H11's test was a GN-200 *without* a stall, in steps or in
epochs. It has one in both, and step for step it is the full batch's. The batch does set what the stall costs, in
epochs, oracle calls and time.

**H12 (stochastic against deterministic): no sign that sampling noise ends the stall.** GN-200 draws a new batch at
each step, and its first 14 steps are the deterministic run's. This is one stochastic arm, at a batch
large enough to follow the full batch; it says nothing of smaller ones, or of why AdamW at batch 10 has no stall.
H12 itself is closed by CP5.1's reading (§5.1), still open.

The arm changes batch and noise together. It could not have told H11 from H12 had the stall gone; since the
steps did not change, neither effect shows, unless the two cancel at every step.

**On H10 (the damping), a reading, not a test.** Over the 14 shared steps the batch changed
neither the steps nor the λ schedule (× 2/3 after each). The steps grew as λ fell, and the plateau ended
once λ was below about 0.004 and the steps were longer than 1. That fits CP4.4b's reading of a stall made by the damping ramp, and gives no support, at one
seed, to the batch as the other explanation. It does not show the ramp is the cause: no arm here has another λ schedule. CP5.6 is that test.

## The cost of a step

- **During the stall** a plain step takes 788–2,690 s (3–14 CG iterations), 10–13 % above a fifth of
  CP4.4c's full-batch cost (steps 1 and 11, with the probes, aside).
- **After it, CG dominates.** Its iterations go from 14 to 98 in five steps as λ falls, and a step from
  0.75 to 4.7 h. Steps 17–20 took 64 % of the time of the first 20.
- So 20 steps fit in 24 h, between the plan's figures for 13 CG iterations throughout (38) and for the cap of 100 (5).
  The plan named the guard's stop as what a step at the cap would bring.

## On the four axes

`replication_plots`; its plateau has the resolution of an epoch, so 20 is the upper end of 16–20.

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GN-200 | 20 | 76309.6 | 1.942e-1 | 1.942e-1 | 4 | 20 | 188 | – | 76309.6 | – |
| GN-42 | ≥ 14 | ≥ 92366.9 | 5.556e-1 | 5.556e-1 | 14 | 14 | 290 | 380 / 140 | 92391.5 | unavailable |
| GN-43 | ≥ 14 | ≥ 86897.4 | 5.542e-1 | 5.542e-1 | 14 | 14 | 274 | 356 / 132 | 86945.2 | unavailable |
| GN-44 | ≥ 14 | ≥ 88204.0 | 5.511e-1 | 5.511e-1 | 14 | 14 | 274 | 356 / 132 | 88229.6 | unavailable |
| PETScML-TR-GN | 6 | 9006.5 | 5.674e-2 | 5.674e-2 | 25 | 25 | 1305 | 1277 / 626 | 187876.7 | 32138 MiB |
| PETScML-LS-GN | 6 | 6767.5 | 2.466e-1 | 2.466e-1 | 11 | 11 | 401 | 389 / 187 | 56375.2 | – |
| PETScML-L-BFGS | 16 | 589.2 | 1.973e-1 | 1.973e-1 | 60 | 60 | 262 | 201 / 61 | 2078.4 | 39985 MiB |

GN-200's passes are blank without `costs.json`; by its 20 steps' rows they are 1,343 forwards (one
a step for the training metrics included) and 459 backwards, each on 200 samples, not 1,000. Wall clock across the
two codes is each code's time to a result, not a controlled comparison (proposal §4).

The figures (`gn200_test.png`, `gn200_loss.png`) are not committed; they are in the run folder's `plots/`.

```sh
P=~/Code/sciml-rs/runs/2d_ns_stall_causes
S=~/Code/sciml-rs/runs/2d_ns_adamw_gauss_newton_seeds
R=~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/runs-cp4-2
cargo run --release --example replication_plots -- target/p5/gn200.md \
  GN-200=$P/gn200_42_navier_stokes_fno_gn_1798026074 \
  GN-42=$S/navier_stokes_fno_gn_1797688107 \
  GN-43=$S/navier_stokes_fno_seed43_gn_1797780530 \
  GN-44=$S/navier_stokes_fno_seed44_gn_1797867513 \
  PETScML-TR-GN=$R/navier_stokes_petscml_tr-gn_chunk20_seed42_1796846080 \
  PETScML-LS-GN=$R/navier_stokes_petscml_ls-gn_chunk20_seed42_1796896930 \
  PETScML-L-BFGS=$R/navier_stokes_petscml_l-bfgs_seed42_1796835061
```

## What it changes for P5

- **LM-200 has to be run (CP5.6).** It was to be skipped if GN-200 never took more than 20 CG iterations;
  it took 48 to 100 from step 17.
- **CP5.6's cap of 20 would bind for LM-200 too**, from about step 17, against the proposal's expectation (§5.1, H10). Up to there, the plateau included,
  GN-fixed and LM-200 still differ in the damping alone; after it, a comparison is also one of truncated solves. For CP5.6's plan.
- **Seeds 43–44 (D21)**: to be run at `EPOCHS=4` (the author, 2026-12-25); H11's verdict here is seed 42's.
