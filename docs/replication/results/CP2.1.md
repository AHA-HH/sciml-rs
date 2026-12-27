# CP2.1 Seeds and the zero-output level: results

Plan: `docs/replication/tasks/CP2.1.md`. TR-GN, LS-GN and L-BFGS at the published setting
(f64, full batch, CP1.1's caps: 500, 500 and 10⁴ steps, PETSc 3.25.6 with `tao_max_funcs`
unlimited) at seeds 42, 43 and 44, from two starts: `haiku` (D9's default) and `--init he`
(CP1.3's start, signed off 2026-12-07). Each step logs ‖ŷ‖ / ‖y‖ and the Frobenius norms of
the projection's kernels, `fc1` (64 × 128) and `fc2` (128 × 1).

## The runs

Run 2026-12-08 on the VM (A100 80GB PCIe), at the author's go, by the orchestrator, as the
plan's "Pending runs" say: one worktree of `replication/cp2-1`, `haiku` on GPU 0 and `he` on
GPU 1, in parallel. Both queues ended `ALL DONE`, every call `EXIT 0`, and PETSc reported no
unused options. The VM's network dropped from 13:15 to 15:15, but the VM itself stayed up
(uptime 32 days), and so did the runs. Run directories and the logs `cp2-1-haiku.log` and
`cp2-1-he.log` are in the main checkout's `runs/1d_burgers_petscml_seeds/`. At seed 42 every run's
`init_sha256` and `initial` equal CP1.1's (`haiku`: `ee364c50…`, test metric 1.0258) and
CP1.3's (`he`: `06c7cf72…`, 2.9735). Settings and versions are equal too. `initial` carries
`fc1_weight_norm` and `fc2_weight_norm`, so the new columns work end to end in a real
PETScML run.

`replication_plots` (Reproduce, below). The plateau (D5) is counted from the initial point:

| Run | Stop | Plateau (D5), steps (s) | Best test | Final test | Steps | Oracle calls | Time (s) | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN-42 | cap (SNES −5) | 3 (2.3) | 3.22e-5 | 3.23e-5 | 500 | 89,733 | 1,207 | 1,299 MiB |
| TR-GN-43 | cap | 3 (2.5) | 3.38e-5 | 3.44e-5 | 500 | 86,555 | 1,163 | 1,299 MiB |
| TR-GN-44 | cap | 3 (2.3) | 3.79e-5 | 3.80e-5 | 500 | 88,581 | 1,185 | 1,299 MiB |
| LS-GN-42 | cap (SNES −5) | 2 (2.1) | 4.52e-5 | 4.60e-5 | 500 | 80,657 | 1,069 | 1,299 MiB |
| LS-GN-43 | cap | 2 (2.2) | 5.17e-5 | 5.37e-5 | 500 | 77,480 | 1,072 | 1,299 MiB |
| LS-GN-44 | cap | 2 (2.2) | 4.28e-5 | 4.30e-5 | 500 | 79,928 | 1,076 | 1,295 MiB |
| L-BFGS-42 | cap (TAO −2) | 4 (1.3) | 7.28e-5 | 7.31e-5 | 10,000 | 40,384 | 623 | 1,127 MiB |
| L-BFGS-43 | cap | 5 (1.4) | 8.12e-5 | 8.12e-5 | 10,000 | 40,427 | 648 | 1,127 MiB |
| L-BFGS-44 | cap | 4 (1.3) | 7.91e-5 | 7.93e-5 | 10,000 | 40,417 | 637 | 1,127 MiB |
| TR-GN-he-42 | SNES 3, ‖F‖ rtol | 1 (0.5) | 1.03e-4 | 1.03e-4 | 471 | 82,782 | 1,132 | 1,299 MiB |
| TR-GN-he-43 | SNES 3 | 1 (0.4) | 1.64e-4 | 1.64e-4 | 475 | 79,807 | 1,082 | 1,299 MiB |
| TR-GN-he-44 | cap (SNES −5) | 0 (0.0) | 1.08e-4 | 1.09e-4 | 500 | 91,202 | 1,224 | 1,299 MiB |
| LS-GN-he-42 | SNES 3 | 1 (0.1) | 1.99e-4 | 1.99e-4 | 305 | 45,919 | 620 | 1,299 MiB |
| LS-GN-he-43 | SNES 3 | 1 (0.2) | 2.33e-4 | 2.33e-4 | 313 | 43,823 | 593 | 1,299 MiB |
| LS-GN-he-44 | cap (SNES −5) | 2 (0.4) | 1.35e-4 | 1.38e-4 | 500 | 80,877 | 1,078 | 1,299 MiB |
| L-BFGS-he-42 | cap (TAO −2) | 3 (0.2) | 2.35e-4 | 2.35e-4 | 10,000 | 40,370 | 641 | 1,126 MiB |
| L-BFGS-he-43 | cap | 2 (0.1) | 3.24e-4 | 3.24e-4 | 10,000 | 40,318 | 633 | 1,126 MiB |
| L-BFGS-he-44 | cap | 4 (0.2) | 3.20e-4 | 3.20e-4 | 10,000 | 40,418 | 622 | 1,126 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp2-1_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_seeds/plots/`. Wall clock across the two code bases is each code's
time to a result, not a controlled comparison of the methods: libraries, precision and solver
internals differ (proposal §4).

Best test metric across seeds, from `haiku`, against Fig. 1's legend (proposal §2.2):

| Solver | 42–44 | Legend |
| --- | --- | --- |
| TR-GN | 3.22e-5 to 3.79e-5 | 3.2e-5 |
| LS-GN | 4.28e-5 to 5.17e-5 | 4.8e-5 |
| L-BFGS | 7.28e-5 to 8.12e-5 | 9.0e-5 |

All nine runs are within a factor 1.25 of the legend (L-BFGS's below it). From `he`, the
best test metric is 2.9 to 4.8 times `haiku`'s at the same seed. Four of the six `he` GN runs stop early at SNES reason 3: the relative
gradient stop `snes_rtol` 1e-10, which is looser in absolute terms from `he`'s large first
gradient (CP1.3). The two that reach the cap are seed 44's. Their start is the smallest of
the three (test metric 1.415), and they come closest to `haiku`'s best.

## Through the plateau

From each run's `train_cfg.json` (`initial`, step 0) and `steps.csv`. The D5 window runs
from the first step with test metric ≤ 1.1 to the first below 0.5, and its length is the
plateau above. "Ratio" is ‖ŷ‖ / ‖y‖. The norms are Frobenius norms.

| Run | test₀ | ratio₀ | ‖fc1‖₀ | ‖fc2‖₀ | D5 window | ratio in the window | ‖fc2‖ min in the window | ‖fc2‖ final | test metric, steps 1–5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN-42 | 1.026 | 0.030 | 9.93 | 0.875 | 0–3 | 0.030–0.64 | 0.869 | 1.15 | 0.922 0.527 0.442 0.194 0.167 |
| TR-GN-43 | 1.025 | 0.089 | 10.02 | 0.809 | 0–3 | 0.089–0.50 | 0.803 | 1.16 | 0.946 0.605 0.499 0.166 0.076 |
| TR-GN-44 | 1.026 | 0.033 | 9.95 | 0.935 | 0–3 | 0.033–0.62 | 0.929 | 1.28 | 0.930 0.518 0.430 0.197 0.076 |
| LS-GN-42 | 1.026 | 0.030 | 9.93 | 0.875 | 0–2 | 0.030–0.56 | 0.875 | 1.14 | 0.653 0.478 0.419 0.241 0.129 |
| LS-GN-43 | 1.025 | 0.089 | 10.02 | 0.809 | 0–2 | 0.089–0.87 | 0.809 | 1.13 | 0.746 0.315 0.224 0.113 0.079 |
| LS-GN-44 | 1.026 | 0.033 | 9.95 | 0.935 | 0–2 | 0.033–0.71 | 0.935 | 1.19 | 0.529 0.474 0.334 0.197 0.110 |
| L-BFGS-42 | 1.026 | 0.030 | 9.93 | 0.875 | 0–4 | 0.030–1.43 | 0.875 | 1.10 | 0.771 0.653 0.588 0.471 0.356 |
| L-BFGS-43 | 1.025 | 0.089 | 10.02 | 0.809 | 0–5 | 0.089–0.86 | 0.803 | 1.04 | 0.982 0.784 0.593 0.508 0.410 |
| L-BFGS-44 | 1.026 | 0.033 | 9.95 | 0.935 | 0–4 | 0.033–1.18 | 0.935 | 0.93 | 0.786 0.518 0.562 0.431 0.352 |
| TR-GN-he-42 | 2.973 | 2.51 | 15.96 | 1.407 | 1–2 | 0.89 | 1.389 | 1.27 | 0.548 0.109 0.060 0.045 0.038 |
| TR-GN-he-43 | 4.469 | 3.97 | 16.11 | 1.301 | 1–2 | 0.79 | 1.286 | 1.16 | 0.894 0.164 0.086 0.062 0.034 |
| TR-GN-he-44 | 1.415 | 0.62 | 16.00 | 1.503 | none | – | – | 1.34 | 0.248 0.086 0.060 0.054 0.030 |
| LS-GN-he-42 | 2.973 | 2.51 | 15.96 | 1.407 | 2–3 | 1.31 | 1.400 | 1.29 | 1.63 0.979 0.476 0.191 0.099 |
| LS-GN-he-43 | 4.469 | 3.97 | 16.11 | 1.301 | 2–3 | 1.13 | 1.290 | 1.19 | 1.64 0.913 0.385 0.151 0.070 |
| LS-GN-he-44 | 1.415 | 0.62 | 16.00 | 1.503 | 1–3 | 0.73–0.92 | 1.503 | 1.36 | 0.901 0.636 0.204 0.098 0.056 |
| L-BFGS-he-42 | 2.973 | 2.51 | 15.96 | 1.407 | 2–5 | 1.10–1.21 | 1.395 | 1.27 | 1.51 0.993 0.869 0.651 0.487 |
| L-BFGS-he-43 | 4.469 | 3.97 | 16.11 | 1.301 | 3–5 | 0.99–1.00 | 1.288 | 1.18 | 1.57 1.26 0.766 0.624 0.447 |
| L-BFGS-he-44 | 1.415 | 0.62 | 16.00 | 1.503 | 2–6 | 0.87–0.92 | 1.500 | 1.36 | 1.11 0.669 0.630 0.605 0.535 |

The smallest ratio along each `haiku` run is its starting ratio. From `he`, the smallest
ratio is 0.79–0.92 (the starting 0.62 at seed 44), so no `he` run comes near ŷ ≈ 0.

## H6: the plateau's spread across seeds

**The seeds hardly change the plateau.** From `haiku` the D5 statistic is 3, 3 and 3 steps
for TR-GN, 2, 2 and 2 for LS-GN, and 4, 5 and 4 for L-BFGS. From `he` it is 1, 1, 0; 1, 1,
2; and 3, 2, 4. The `he` start spreads widely, from test metric 1.42 to 4.47, and still
gives at most 4 steps. Fig. 1's plateaus are about 10 (TR-GN), 5 (LS-GN) and 20 (L-BFGS)
epochs (proposal §2.2). From `haiku` ours are 2.5 to 5 times shorter at every seed, but in
the same order, LS-GN < TR-GN < L-BFGS. From `he` they are shorter still (TR-GN 10 times or
more), and the order does not hold. Three seeds per start are few, so this is weak evidence. It still
says that neither the seed nor these two schemes produces Fig. 1's length: H6's
initialisation part is not supported by seeds 42–44 of either start. The scale of PETScML's
own draw stays open.

**How far reruns repeat.** Seed 42 repeats CP1.1's and CP1.3's runs from the same draw
(equal `init_sha256` and `initial`). The test metrics are equal bit for bit for the first
steps only. GN differs from step 4 (`haiku`) or steps 1–2 (`he`), at first by 2e-16 to 7e-11
relative. By step 10 the difference is 0.1–12 %, and by step 50 2–37 %. L-BFGS differs from
step 8 (`haiku`) or step 3 (`he`), and is still within 3.1e-12 relative at step 50. So the A100
runs are not deterministic: the reductions in the GN product are the likely source. The
plateau statistic is the same in the rerun (TR-GN 3, LS-GN 2, L-BFGS 4; `he` 1, 1, 3). The
end of a run is not: TR-GN-42's best is 3.22e-5 here against CP1.1's 3.58e-5, and TR-GN-he
stops at step 471 against 498. The spread of the best test metric across seeds is of the
same size as one seed's rerun spread, so it cannot be read as the seed's effect.

## H7: does the plateau sit at the zero-output level?

**Where the runs start.** From `haiku` every run starts at the zero predictor's level: test
metric 1.025–1.026, ‖ŷ‖ / ‖y‖ 0.030–0.089. (CP2.2's smoke, TR-GN with δ₀ = 1e-6, sees the
same start, 0.03 and 1.026.) So the `haiku` runs start on the level where Fig. 1's solvers
stall. Their plateau is the 2–5 steps they take to leave it. Through those steps the ratio
climbs from about 0.03 to 0.5–1.4, and the test metric falls below 0.5. The plateau is
nowhere near Fig. 1's 5–20 epochs at a test metric of 1. From `he` the few flat steps sit
at a ratio of 0.73–1.31, at the target's scale, and the outputs never shrink towards zero.

**The projection's weights are not small.** H7's mechanism (proposal §5) is that ŷ ≈ 0
because the projection's weights are small. Then the residual's Jacobian with respect to
the inner layers is small too, and the Gauss–Newton matrix is nearly singular. That is not
how these starts reach ŷ ≈ 0. At the `haiku` start ‖fc2‖ is 0.81–0.94, the size Haiku's
draw gives a 128 × 1 kernel (about 0.88 expected). Through the plateau it never falls more than 0.7 %
below that. It grows instead: by the window's last step it is 5–19 % above its start (TR-GN
5–7 %, LS-GN 13–17 %, L-BFGS 6–19 %), and it ends at 0.93–1.28. ‖fc1‖ is about 10. The output is small because of what
the layers before `fc2` feed it, not because `fc2` is small. So the inner layers' gradients
are not suppressed, and the solvers leave the zero level in a few steps.

**Verdict for P2's gate (with CP2.3).** H7's evidence from CP2.1 is negative but does not
settle it. Every plateau seen does sit at or next to the zero predictor's level: the
`haiku` runs start there and leave it within 2–5 steps. But no run has ŷ ≈ 0 through small
projection weights, which is the state H7 needs, so H7 is not tested by CP2.1 and not
refuted. **What this implies for CP2.5:** a start at ‖ŷ‖ / ‖y‖ ≈ 0.03 alone is not enough
to stall the solvers. CP2.5's starts scale `fc2` itself by c, which shrinks the inner
layers' gradients by the same factor. That is H7's mechanism, absent here. CP2.5 should
read its result against this baseline: a stall at small c, where `haiku`'s 0.03 start does
not stall, would point to small projection weights, not small outputs, as the cause.

## Reproduce

From the main checkout (the runs are in its `runs/1d_burgers_petscml_seeds/runs/`):

```sh
cargo run --release --example replication_plots -- target/cp2-1.md \
  TR-GN-42=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_seed42_1796730612 \
  TR-GN-43=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_seed43_1796732931 \
  TR-GN-44=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_seed44_1796735210 \
  LS-GN-42=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_seed42_1796731841 \
  LS-GN-43=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_seed43_1796734116 \
  LS-GN-44=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_seed44_1796736417 \
  L-BFGS-42=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_seed42_1796737515 \
  L-BFGS-43=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_seed43_1796738159 \
  L-BFGS-44=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_seed44_1796738828 \
  TR-GN-he-42=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_he_seed42_1796730105 \
  TR-GN-he-43=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_he_seed43_1796731900 \
  TR-GN-he-44=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_he_seed44_1796733619 \
  LS-GN-he-42=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_he_seed42_1796731259 \
  LS-GN-he-43=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_he_seed43_1796733004 \
  LS-GN-he-44=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_he_seed44_1796734865 \
  L-BFGS-he-42=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_he_seed42_1796735965 \
  L-BFGS-he-43=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_he_seed43_1796736628 \
  L-BFGS-he-44=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_he_seed44_1796737283
```

The plots go beside the table (`_test.png`, `_loss.png`; git-ignored). The "Through the
plateau" table and the rerun comparison are from `steps.csv` and `train_cfg.json`
(`initial`), read with Python's `csv` and `json`. The rerun comparison is against
`runs/1d_burgers_petscml_four_solvers/` (CP1.1) and `runs/1d_burgers_petscml_fig1_start/runs/` (CP1.3), the directories named in
CP1.3's results.
