# CL5.1e results: 3D Laplace baseline (s = 32)

3D CL5.1e (`docs/laplace3d/tasks/CL5.1e.md`). The author chose p = 0, as CL4.2's baseline
(Q1, 2026-12-10).

## Setting

- n = 65, K = 32, the `laplace3d_n65_K32` splits (1,000 train, 200 test; input g, D6's blend
  of the face data; label u, the closed-form harmonic extension), padding p = 0, modes 12³,
  D4's model (`FNO<5>`, 56,631,841 parameters), 500 epochs of Adam at batch 20 (25,000
  steps), seeds 42, 43, 44, learning grid s = 32.
- VM, A100 80 GB, GPU 0, the three seeds in sequence (only one GPU free; the plan had two
  queues), 2026-12-11 10:10–16:04 GMT, commit `20995cb` (the plan's; the code is `main`'s
  after #258), Burn 0.23.0-pre.2, cuda, TF32 off (`cubek.toml`). Queued by the coordinating
  session at the author's go: tmux `cl5-1e`, `~/sciml-rs/logs/q/cl5-1e.sh`; logs
  `cl5-1e-{queue,parity,g0,predict}.log`, copied to the Mac's
  `runs/3d_laplace_baseline/` beside the run directories. The GPU was shared with other
  users' jobs.
- Before the runs: `gpu_parity` 9/9 on cuda (with `flex`). Each run's log says `problem:
  laplace` and names `laplace3d_n65_K32_train.npz`; each seed exited 0; the three run
  directories are distinct.
- Evaluation: `predict_poisson3d` on cuda, the test split. Every run's mean error 3 matches
  its `metrics.csv` test_l2 at epoch 499 (relative difference ≤ 7.2e-8, tolerance 1e-5). The
  error 2 check against the sidecar was skipped, as `predict_poisson3d` does whenever the
  sidecar's s (64) is not the run's; the transfer measurement below reproduces both the
  runs' error 2 at s = 32 (1.3759e-2) and the sidecar's at s = 64 (1.8355e-3).

## Errors (test split, 200 samples)

Error 5 for Laplace is ‖û − g‖ on ∂Ω relative to ‖g‖ on ∂Ω, in the face CC norm, and the
max ratio max_∂Ω |û − g| / max_∂Ω |g| (CONVENTIONS §12, version 4).

| Seed | Error 2 (transfer, CC) | Error 3 (model) mean / max | Error 4 (total, CC) mean / max | Error 5 relative RMS mean / max | Error 5 max ratio mean / max | Worst sample | ln e4 vs ln ‖u‖ |
|---|---|---|---|---|---|---|---|
| 42 | 1.376e-2 | 1.258e-2 / 3.264e-2 | 1.918e-2 / 3.561e-2 | 3.272e-2 / 4.090e-2 | 5.196e-2 / 7.796e-2 | 140 | −0.456 |
| 43 | 1.376e-2 | 1.170e-2 / 2.732e-2 | 1.841e-2 / 2.982e-2 | 3.277e-2 / 4.099e-2 | 5.192e-2 / 7.932e-2 | 140 | −0.540 |
| 44 | 1.376e-2 | 1.369e-2 / 2.645e-2 | 1.988e-2 / 2.886e-2 | 3.314e-2 / 4.124e-2 | 5.184e-2 / 7.770e-2 | 140 | −0.529 |
| **Mean [min–max]** | 1.376e-2 | 1.27e-2 [1.17e-2–1.37e-2] | **1.92e-2 [1.84e-2–1.99e-2]** | 3.29e-2 [3.27e-2–3.31e-2] | 5.19e-2 [5.18e-2–5.20e-2] | | |

Error 1: the labels are the closed form (exact); A3 with the discrete lifting agrees within
1.6e-8 at n = 65 (CL5.1b, CL5.1c).

## The transfer floor

A perfect learner (prediction = R u, so error 3 = 0) on the same 200 test samples, measured
on the Mac with `laplace_errors_nd` and `poisson_errors_nd` (a scratch example, not
committed; it reproduces CL4.2's Poisson error 2 at both s to four figures):

| Problem | s | Error 2 = error 4 mean / max | Error 5 relative RMS mean / max | Error 5 max ratio mean / max |
|---|---|---|---|---|
| Laplace | 32 | 1.376e-2 / 2.001e-2 | 3.200e-2 / 4.029e-2 | 5.072e-2 / 7.904e-2 |
| Laplace | 64 | 1.836e-3 / 2.639e-3 | 1.066e-3 / 1.332e-3 | 4.775e-3 / 7.200e-3 |
| Poisson | 32 | 1.994e-4 / 4.559e-4 | 0 | 0 |
| Poisson | 64 | 2.076e-5 / 4.664e-5 | 0 | 0 |

**At s = 32 the transfer dominates.** Error 2 is 72 % of error 4 (69–75 % by seed), and the
transfer alone gives error 5 of 3.20e-2 against the trained runs' 3.29e-2: 97 % of the
boundary error is the round trip through the uniform grid, not the model. The Laplace
solution carries g's roughness up to ∂Ω, where 32 uniform points do not resolve it; the
Poisson solution vanishes there and, Δ⁻¹ of a GRF, is smoother, so its floor is 69× lower. At
s = 64 the Laplace floor falls 7.5× in error 2 and 30× in error 5.

**The boundary verdict is the transfer's.** `predict_poisson3d` prints "the hard-constraint
ablation is warranted" on every run (mean relative boundary RMS / mean error 4 = 1.67–1.78,
threshold 0.1). That ratio is set by the transfer floor, which a hard constraint on the
model's uniform-grid output cannot remove (P is applied after the model). It also compares
error 5 relative to ‖g‖ on ∂Ω with error 4 relative to ‖u‖ in Ω (CL5.1d's note). So it does
not say that the model misses the boundary data, and the ablation is not decided here.

**The roadmap's s = 64 rule applies.** L5: "Learning grid s = 32 (the L4 gate), s = 64 only
if error 2 or error 5 dominates error 4." Both do at s = 32. Proposed: a CL5.1f at s = 64,
seeds 42–44 (question 1 in the PR).

## Against the 3D Poisson baseline (CL4.2, s = 32)

| Problem | Error 2 | Error 3 mean | Error 4 mean [min–max] | Error 5 relative RMS |
|---|---|---|---|---|
| Poisson | 1.994e-4 | 9.66e-3 | 9.68e-3 [9.45e-3–1.01e-2] | 1.22e-4 (relative to ‖u‖ in Ω) |
| Laplace | 1.376e-2 | 1.27e-2 | 1.92e-2 [1.84e-2–1.99e-2] | 3.29e-2 (relative to ‖g‖ on ∂Ω) |

The model's own error (error 3) is 1.3× Poisson's; error 4 is 2× Poisson's, the difference
mostly the transfer. The two error 5 columns measure different things (CONVENTIONS §12) and
are not compared.

## Cost

| Seed | Training time | Median epoch | Inference, 200 samples |
|---|---|---|---|
| 42 | 7,076 s | 13.86 s | 0.97 s |
| 43 | 7,025 s | 13.86 s | 0.90 s |
| 44 | 7,021 s | 13.85 s | 0.91 s |

About 1.95 h per run, 22 % above CL4.2's s = 32 Poisson runs (11.3–11.5 s per epoch). The
GPU was shared with other users' jobs, so the difference is not attributed to the Laplace
data (on the Mac the two cost the same, CL5.1d). Peak GPU memory was not sampled
(`costs.json` "unavailable").

## Run directories

On the VM in `~/sciml-rs-wt/cl5-1e/runs/`, copied to the Mac's `runs/3d_laplace_baseline/`
(git-ignored, checkpoints excluded): `laplace3d_fno_n65_s32_p0_1796983834` (seed 42),
`laplace3d_fno_n65_s32_p0_seed43_1796990960`, `laplace3d_fno_n65_s32_p0_seed44_1796997998`.
