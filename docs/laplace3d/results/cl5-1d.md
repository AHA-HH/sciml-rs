# CL5.1d results: the short Laplace run at n = 33

2026-12-09, the Mac (M2 Pro), Metal, release build, commit b66a850 (the run's `costs.json`).
The acceptance run of CL5.1d ("a short n = 33 run on the Mac is evaluated"); a smoke test
of the training and evaluation path, not a baseline (CL5.1e is the baseline, on the VM).

## Commands

```sh
PROBLEM=laplace EPOCHS=2 cargo run --release --features metal --example train_poisson3d -- 4 33
cargo run --release --features metal --example predict_poisson3d -- runs/laplace3d_fno_n33_s32_p4_1796831747
```

Padding 4, n = 33, s = 32, modes 12³, K = 16, seed 42, 1,000 train and 200 test samples
(`laplace3d_n33_K16_*`), 56,631,841 parameters, Adam with the cosine schedule.

## Training

| epoch | train L² | test L² | time (s) |
|---|---|---|---|
| 0 | 0.654 | 0.450 | 900 |
| 1 | 0.410 | 0.400 | 940 |

Total 1,843 s; data load 0.87 s.

## Errors on the test split (200 samples)

| error | mean | max |
|---|---|---|
| 1 solver (quoted) | closed-form labels; A3 lifting check ≤ 1e-7 from n = 65 | |
| 2 transfer (CC norm) | 5.573e-3 | 8.056e-3 |
| 3 model (uniform) | 3.997e-1 | 5.265e-1 |
| 4 total (CC norm) | 4.416e-1 | 6.090e-1 |
| 5 boundary max ratio, max\|û − g\| / max\|g\| | 3.122e-1 | 4.374e-1 |
| 5 boundary relative RMS, ‖û − g‖∂Ω / ‖g‖∂Ω | 1.965e-1 | 2.480e-1 |

Worst sample (max error 4): 31. Correlation of ln(error 4) with ln ‖u‖: −0.514. Inference
on the 200 test samples (warm): 56.8 s.

Re-evaluated with the branch's final code (after the review refactors, commit df2076d):
`errors.json` identical to the first evaluation's.

Cross-checks: error 2 equals the test sidecar's mean and max exactly (rel diff 0, tol 1e-12;
CL5.1c recorded 5.6e-3 at n = 33); mean error 3 matches `metrics.csv`'s last test L² to
1.1e-7 (tol 1e-5).

The boundary verdict reads 0.445 ≥ 0.1. After two epochs it says nothing about the model;
it also compares error 5, relative to g on ∂Ω, with error 4, relative to u in Ω, which
CL5.1e should keep in mind when it reads the verdict for the baseline.

## Resume

`train_poisson3d -- --resume runs/laplace3d_fno_n33_s32_p4_1796831747` found the Laplace
set from the run's `data_cfg.json` (it loaded `laplace3d_n33_K16_train.npz`). The run had
already finished both epochs, so it trained nothing and then panicked when saving the
weights a second time (`model_weights.bpk` already exists). That save is on `main` too
(`examples/train/poisson3d.rs`), unrelated to this task, and recorded as a follow-up; the
run directory was restored from a copy.

## The Poisson branch

`EPOCHS=1 train_poisson3d -- 4 33`, then `predict_poisson3d` on
`runs/poisson3d_fno_n33_s32_p4_1796834248` (Metal, the same day, after the review fixes):
the 3D Poisson problem through the same code. One epoch, 1,032 s (another build shared the
Mac); test L² 0.433. Errors: 2 1.908e-4 (the sidecar's, rel diff 1.4e-16), 3 and 4 0.433,
5 RMS 6.1e-5 and max ratio 4.0e-5 (û against 0 relative to u, as before); both
cross-checks pass, error 1 quoted from CL2.1. No earlier 3D Poisson run was on the Mac to
compare with, so this shows the path works, not that its numbers match an old run.
