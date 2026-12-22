# CL5.1f results: 3D Laplace baseline at s = 64

3D CL5.1f (`docs/laplace3d/tasks/CL5.1f.md`), under L5's rule "s = 64 only if error 2 or
error 5 dominates error 4" (both did at s = 32, `results/cl5-1e.md`); the author's go
2026-12-16.

## Setting

- As CL5.1e but for the learning grid: n = 65, K = 32, the `laplace3d_n65_K32` splits (1,000
  train, 200 test; input g, D6's blend; label u, the closed-form harmonic extension), p = 0,
  modes 12³, D4's model (`FNO<5>`, 56,631,841 parameters), 500 epochs of Adam at batch 20
  (25,000 steps), seeds 42, 43, 44, **s = 64**.
- VM, A100 80 GB, commit `e496078` (this branch's code), Burn 0.23.0-pre.2, cuda, TF32 off
  (`cubek.toml`). Seeds 42 then 44 on GPU 0 (2026-12-18 14:09 to 2026-12-19 08:09 UTC),
  seed 43 on GPU 1 (2026-12-18 15:38 to 2026-12-19 00:32 UTC), from the scripts
  `cl5-1f-setup.sh` and `cl5-1f-run.sh <gpu> <seed>...` run by the coordinating session at
  the author's go. Logs `cl5-1f-{setup,g0,g1}.log`, copied to the Mac's
  `runs/3d_laplace_baseline/` beside the run directories.
- Before the runs: `gpu_parity` 9/9 on cuda (with `flex`). Each log says `problem: laplace`,
  `s: 64` and names `laplace3d_n65_K32_train.npz`; no run resumed; every seed ended "ALL OK".
- Evaluation: `predict_poisson3d` on cuda, the test split, right after each run. Every run's
  error 2 matches the sidecar's (s = 64) to 1.3e-14 (tolerance 1e-12), and its mean error 3
  its `metrics.csv` test_l2 at epoch 499 (relative difference ≤ 4.6e-8, tolerance 1e-5):
  `cross_checks_passed` on all three.

## Errors (test split, 200 samples)

Error 5 for Laplace is ‖û − g‖ on ∂Ω relative to ‖g‖ on ∂Ω in the face CC norm, and the max
ratio max_∂Ω |û − g| / max_∂Ω |g| (CONVENTIONS §12, version 4).

| s | Seed | Error 2 (transfer, CC) | Error 3 (model) mean / max | Error 4 (total, CC) mean / max | Error 5 relative RMS mean / max | Error 5 max ratio mean / max | Worst sample | ln e4 vs ln ‖u‖ |
|---|---|---|---|---|---|---|---|---|
| 64 | 42 | 1.836e-3 | 2.410e-2 / 3.193e-2 | 2.568e-2 / 3.451e-2 | 1.217e-2 / 2.558e-2 | 4.350e-2 / 1.081e-1 | 57 | −0.602 |
| 64 | 43 | 1.836e-3 | 2.260e-2 / 4.014e-2 | 2.399e-2 / 4.079e-2 | 1.236e-2 / 2.995e-2 | 4.007e-2 / 1.200e-1 | 140 | −0.611 |
| 64 | 44 | 1.836e-3 | 2.550e-2 / 3.676e-2 | 2.693e-2 / 3.982e-2 | 1.515e-2 / 3.024e-2 | 3.909e-2 / 8.303e-2 | 26 | −0.674 |
| **64** | **Mean [min–max]** | 1.836e-3 | 2.41e-2 [2.26e-2–2.55e-2] | **2.55e-2 [2.40e-2–2.69e-2]** | 1.32e-2 [1.22e-2–1.51e-2] | 4.09e-2 [3.91e-2–4.35e-2] | | |
| **32** | **Mean [min–max]** (CL5.1e) | 1.376e-2 | 1.27e-2 [1.17e-2–1.37e-2] | **1.92e-2 [1.84e-2–1.99e-2]** | 3.29e-2 [3.27e-2–3.31e-2] | 5.19e-2 [5.18e-2–5.20e-2] | | |

Error 1: the labels are the closed form (exact); A3 with the discrete lifting agrees within
1.6e-8 at n = 65 (CL5.1b, CL5.1c).

**s = 64 lowers the transfer's error and raises the model's.** Error 2 falls 7.5× (1.38e-2 to
1.84e-3) and is now 7 % of error 4 (6.8–7.7 % by seed; 72 % at s = 32). But error 3, the
model's own error against R u, nearly doubles (1.27e-2 to 2.41e-2, the seed ranges apart),
so error 4 is 33 % higher than at s = 32 (2.55e-2 against 1.92e-2, the ranges apart). The
training error rises with it: train MSE at epoch 499 is 1.14e-4–1.53e-4 at s = 64 against
3.05e-5–4.25e-5 at s = 32 (3.7× in the mean), so the model fits the finer target less well
rather than overfitting it. Both grids' test error was still falling when the cosine schedule
ended (s = 64: 2.47e-2 at epoch 449 to 2.41e-2 at 499 for seed 42). Why the s = 64 target is
harder is not measured here; it carries more of g's fine scale near ∂Ω (the transfer floor
shows how much the s = 32 grid drops), with the same 12 modes per axis.

In 3D Poisson s = 64 left error 4 unchanged (CL4.2, 9.68e-3 at both); in Laplace it makes it
worse.

## The boundary verdict against the transfer floor

`predict_poisson3d` now prints a perfect learner's error 5 (R u through P) beside the run's.
At s = 64 the floor is the same on every run (it depends on the data only) and matches
CL5.1e's measurement:

| s | Floor error 5 relative RMS mean / max | Floor max ratio mean / max | Runs' mean relative RMS / floor's | Share of the runs' error 5 that is the floor's | Verdict ratio (runs' error 5 / error 4) | Floor's error 5 / runs' error 4 |
|---|---|---|---|---|---|---|
| 32 | 3.200e-2 / 4.029e-2 | 5.072e-2 / 7.904e-2 | 1.02 (seed 42; CL5.1e: 97 % in the mean) | 97 % | 1.67–1.78 | 1.67 (seed 42) |
| 64 | 1.066e-3 / 1.332e-3 | 4.775e-3 / 7.200e-3 | 11.4, 11.6, 14.2 (seeds 42, 43, 44) | 7.0–8.8 % | 0.474, 0.515, 0.562 | 0.040–0.044 |

(The s = 32 row's floor columns are CL5.1e's; its last column is this branch's binary on
CL5.1e's seed 42 run, the bit-identity check of the plan.)

**At s = 64 the boundary error is the model's.** The runs' boundary RMS (1.32e-2) is 11–14×
the floor's, so 91–93 % of it is the model's, not the round trip; the floor alone would give
a verdict ratio of 0.04, under the 0.1 threshold. The printed verdict, "the hard-constraint
ablation is warranted" (0.47–0.56), therefore holds against the floor at s = 64, where at
s = 32 it was the transfer's. A hard constraint on the model's uniform-grid output could act
on this part, since it is no longer the part P adds afterwards. Two caveats from earlier
tasks stand: the verdict compares error 5 relative to ‖g‖ on ∂Ω with error 4 relative to ‖u‖
in Ω (CL5.1d), and the max ratio (0.041 mean, up to 0.12) is 3× the relative RMS, so the
worst boundary points are well above the face average.

In absolute terms s = 64 is better on ∂Ω: the boundary RMS is 0.40× s = 32's (1.32e-2 against
3.29e-2) and the max ratio 0.79× (4.09e-2 against 5.19e-2), while error 4 inside is 1.33×.

## Against the 3D Poisson baseline (CL4.2, s = 64)

| Problem | Error 2 | Error 3 mean | Error 4 mean [min–max] |
|---|---|---|---|
| Poisson | 2.075e-5 | 9.67e-3 | 9.68e-3 [9.47e-3–9.84e-3] |
| Laplace | 1.836e-3 | 2.41e-2 | 2.55e-2 [2.40e-2–2.69e-2] |

At s = 64 the model's error on Laplace is 2.5× its error on Poisson (1.3× at s = 32).

## Cost

| Seed | GPU | Training time | Median epoch | Inference, 200 samples |
|---|---|---|---|---|
| 42 | 0 | 32,320 s | 64.21 s | 4.71 s |
| 43 | 1 | 31,970 s | 63.73 s | 4.41 s |
| 44 | 0 | 32,233 s | 64.24 s | 4.29 s |

About 8.9 h per run, 27 GPU-h in all, as planned, and the same as CL4.2's s = 64 Poisson runs
(31,929–32,257 s, median epoch 63.64–64.16 s): the Laplace data cost nothing extra at s = 64
(CL5.1e's 22 % at s = 32 was on a shared GPU). 4.6× the s = 32 runs' time. Peak GPU memory
was not sampled (`costs.json` "unavailable").

## Run directories

On the VM in `~/sciml-rs-wt/cl5-1f/runs/`, copied to the Mac's `runs/3d_laplace_baseline/`
(git-ignored, checkpoints excluded): `laplace3d_fno_n65_s64_p0_1797602982` (seed 42),
`laplace3d_fno_n65_s64_p0_seed43_1797608325`, `laplace3d_fno_n65_s64_p0_seed44_1797635436`.
