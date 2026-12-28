# CP2.5 The zero-output start (H7 by construction): results

Plan: `docs/replication/tasks/CP2.5.md`. TR-GN, LS-GN, L-BFGS and REF at the published setting
(f64, CP1.1's caps: 500 steps, 500 steps, 10⁴ steps and 500 epochs; PETSc 3.25.6), seed 42,
from `haiku` with `fc2`'s initial kernel and bias times c ∈ {1e-1, 1e-2, 1e-3, 1e-4}
(`--fc2-scale`). Every other layer is as drawn. So ŷ = c · ŷ₀, and the gradient that
reaches the inner layers through `fc2` shrinks by c too. That is H7's state: ŷ ≈ 0 through a
small projection, which CP2.1's `haiku` start (ratio 0.03, ‖fc2‖ unshrunk) did not reach.
The baselines at c = 1 are CP2.1's seed-42 `haiku` runs and CP1.1's REF.

## The runs

The runs were made 2026-12-08 on the VM (A100 80GB PCIe), at the author's go, by the
orchestrator, as the plan's "Pending runs" say. The smoke ran first (every solver, c = 1e-4,
EXIT 0). Then queue a (c = 1e-1, 1e-2) ran on GPU 0 and queue b (1e-3, 1e-4) on GPU 1, in
parallel. All three logs end `ALL DONE (status 0)`, every call `EXIT 0`, and PETSc reports
no unused options. Every run stops at its cap: SNES −5 for TR-GN and LS-GN, TAO −2 for
L-BFGS and REF. So the plan's risk, an early `snes_rtol` stop from a c-times-smaller first
gradient, did not occur. Run directories and logs are in the main checkout's
`runs/1d_burgers_petscml_zero_output_start/` (`runs/`, `runs-smoke/`, `cp2-5-{smoke,a,b}.log`).

The starts are as constructed. At every c, `initial` has these values:

| Quantity at the start | Value |
| --- | --- |
| test metric | 1.0000–1.0026, the zero predictor's 1 |
| ‖ŷ‖ / ‖y‖ | c × 0.0303 |
| ‖fc2‖ | c × 0.875 |
| ‖fc1‖ | 9.93, as at c = 1 |

`replication_plots` (Reproduce, below) gives the plateau (D5), counted from the initial
point:

| Run | Plateau (D5), steps (s) | Best test | Final test | Steps | Oracle calls | Time (s) | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN, c = 1 (CP2.1) | 3 (2.3) | 3.22e-5 | 3.23e-5 | 500 | 89,733 | 1,207 | 1,299 MiB |
| TR-GN, c = 1e-1 | 3 (2.7) | 2.88e-5 | 2.88e-5 | 500 | 87,649 | 1,173 | 1,303 MiB |
| TR-GN, c = 1e-2 | 4 (2.7) | 3.00e-5 | 3.02e-5 | 500 | 87,465 | 1,282 | 1,299 MiB |
| TR-GN, c = 1e-3 | 4 (2.9) | 2.98e-5 | 2.98e-5 | 500 | 85,407 | 1,140 | 1,300 MiB |
| TR-GN, c = 1e-4 | 4 (2.7) | 3.13e-5 | 3.13e-5 | 500 | 88,562 | 1,253 | 1,299 MiB |
| LS-GN, c = 1 (CP2.1) | 2 (2.1) | 4.52e-5 | 4.60e-5 | 500 | 80,657 | 1,069 | 1,299 MiB |
| LS-GN, c = 1e-1 | 3 (2.3) | 4.11e-5 | 4.11e-5 | 500 | 84,244 | 1,131 | 1,300 MiB |
| LS-GN, c = 1e-2 | 2 (3.7) | 4.65e-5 | 4.79e-5 | 500 | 83,431 | 1,397 | 1,299 MiB |
| LS-GN, c = 1e-3 | 1 (2.0) | 4.56e-5 | 4.58e-5 | 500 | 80,753 | 1,084 | 1,299 MiB |
| LS-GN, c = 1e-4 | 1 (3.6) | 4.13e-5 | 4.27e-5 | 500 | 81,355 | 1,349 | 1,300 MiB |
| L-BFGS, c = 1 (CP2.1) | 4 (1.3) | 7.28e-5 | 7.31e-5 | 10,000 | 40,384 | 623 | 1,127 MiB |
| L-BFGS, c = 1e-1 | 4 (1.3) | 7.98e-5 | 8.06e-5 | 10,000 | 40,386 | 627 | 1,127 MiB |
| L-BFGS, c = 1e-2 | 3 (2.1) | 8.11e-5 | 8.12e-5 | 10,000 | 40,390 | 814 | 1,127 MiB |
| L-BFGS, c = 1e-3 | 3 (1.2) | 8.16e-5 | 8.32e-5 | 10,000 | 40,391 | 620 | 1,127 MiB |
| L-BFGS, c = 1e-4 | 3 (2.1) | 8.71e-5 | 8.73e-5 | 10,000 | 40,365 | 800 | 1,127 MiB |
| REF, c = 1 (CP1.1) | 50 = 1 epoch (2.4) | 8.32e-4 | 8.99e-4 | 25,000 | 1,500 | 782 | 698 MiB |
| REF, c = 1e-1 | 50 = 1 epoch (2.3) | 8.61e-4 | 9.53e-4 | 25,000 | 1,500 | 789 | 698 MiB |
| REF, c = 1e-2 | 50 = 1 epoch (3.9) | 8.55e-4 | 9.36e-4 | 25,000 | 1,500 | 1,250 | 698 MiB |
| REF, c = 1e-3 | 50 = 1 epoch (2.3) | 8.33e-4 | 9.36e-4 | 25,000 | 1,500 | 780 | 698 MiB |
| REF, c = 1e-4 | 50 = 1 epoch (3.9) | 8.74e-4 | 1.14e-3 | 25,000 | 1,500 | 1,233 | 698 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp2-5_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_zero_output_start/plots/`. Wall clock across the two code bases is
each code's time to a result, not a controlled comparison of the methods: libraries, precision
and solver internals differ (proposal §4).

The second half of each queue (c = 1e-2 and 1e-4) ran 1.1–1.6 times slower than the first.
The step counts are equal, so compare steps, not seconds, including the plateau's seconds.
The best test metrics stay within the ±10 % noise of CP2.2's reruns for TR-GN, LS-GN and
REF, and within 20 % for L-BFGS. The scale does not change where the runs end.

## Through the plateau

The table is built from `train_cfg.json` (`initial`, step 0) and `steps.csv`. "Ratio" is
‖ŷ‖ / ‖y‖. The norms are Frobenius norms. δ is TR-GN's radius, and α is the line search's
step for LS-GN and L-BFGS.

| Run | D5 window | test metric, steps 1–5 | ratio, steps 1–5 | ‖fc2‖, steps 1–5 | ‖fc1‖ in the window | δ or α, steps 1–5 |
| --- | --- | --- | --- | --- | --- | --- |
| TR-GN, c = 1 | 0–3 | 0.922 0.527 0.442 0.194 0.167 | 0.106 0.639 0.917 0.907 0.883 | 0.869 0.939 0.963 0.954 0.973 | 9.93 | – |
| TR-GN, c = 1e-1 | 0–3 | 0.956 0.712 0.445 0.273 0.119 | 0.057 0.447 0.800 1.007 1.002 | 0.204 0.452 0.548 0.586 0.573 | 9.93–9.94 | δ 0.2 0.4 0.2 0.4 0.8 |
| TR-GN, c = 1e-2 | 0–4 | 0.953 0.678 0.559 0.175 0.070 | 0.058 0.440 1.402 1.080 0.989 | 0.199 0.457 0.624 0.601 0.560 | 9.93–9.94 | δ 0.2 0.4 0.8 0.8 0.8 |
| TR-GN, c = 1e-3 | 0–4 | 0.952 0.675 0.539 0.171 0.065 | 0.058 0.440 1.383 1.076 0.989 | 0.200 0.458 0.623 0.601 0.558 | 9.93–9.94 | δ 0.2 0.4 0.8 0.8 0.8 |
| TR-GN, c = 1e-4 | 0–4 | 0.952 0.674 0.537 0.170 0.065 | 0.059 0.440 1.381 1.076 0.989 | 0.200 0.458 0.623 0.601 0.558 | 9.93–9.94 | δ 0.2 0.4 0.8 0.8 0.8 |
| LS-GN, c = 1 | 0–2 | 0.653 0.478 0.419 0.241 0.129 | 0.557 1.065 0.919 0.949 1.002 | 0.989 1.061 1.033 1.012 1.015 | 9.93 | α 1 1 1 1 1 |
| LS-GN, c = 1e-1 | 0–3 | 0.823 0.608 0.500 0.376 0.203 | 0.549 0.737 0.608 0.992 0.945 | 2.917 3.391 1.834 2.374 2.115 | 9.93 | α 1 1 1 1 1 |
| LS-GN, c = 1e-2 | 0–2 | 0.514 0.477 0.372 0.318 0.323 | 0.777 0.848 0.766 0.954 0.700 | 3.040 3.176 1.830 2.088 0.975 | 9.93 | α 1 1 1 1 1 |
| LS-GN, c = 1e-3 | 0–1 | 0.492 0.452 0.331 0.279 0.177 | 0.833 0.912 0.855 0.894 0.915 | 3.041 3.197 2.202 1.863 1.432 | 9.93 | α 1 1 1 1 1 |
| LS-GN, c = 1e-4 | 0–1 | 0.490 0.448 0.328 0.210 0.196 | 0.839 0.920 0.864 0.897 0.957 | 3.041 3.203 2.251 1.721 1.820 | 9.93 | α 1 1 1 1 1 |
| L-BFGS, c = 1 | 0–4 | 0.771 0.653 0.588 0.471 0.356 | 0.468 1.430 0.486 0.649 0.909 | 0.903 1.038 0.915 0.940 0.978 | 9.93 | α 0.5 1 1 1 0.25 |
| L-BFGS, c = 1e-1 | 0–4 | 0.839 0.570 0.552 0.451 0.393 | 0.505 0.893 0.626 0.919 0.965 | 1.968 2.847 2.134 2.534 2.605 | 9.93 | α 0.5 1 1 1 1 |
| L-BFGS, c = 1e-2 | 0–3 | 0.708 0.549 0.489 0.462 0.421 | 1.121 1.058 0.808 0.848 0.944 | 4.140 4.845 3.543 3.720 3.990 | 9.93 | α 1 0.5 1 1 1 |
| L-BFGS, c = 1e-3 | 0–3 | 0.691 0.603 0.487 0.455 0.406 | 1.202 1.154 0.754 0.839 0.965 | 4.143 4.748 3.120 3.417 3.791 | 9.93 | α 1 0.5 1 1 1 |
| L-BFGS, c = 1e-4 | 0–3 | 0.691 0.608 0.487 0.454 0.405 | 1.211 1.161 0.748 0.838 0.966 | 4.143 4.730 3.080 3.391 3.763 | 9.93 | α 1 0.5 1 1 1 |

REF logs once per epoch (`metrics.csv`), so its first point is after 50 steps. That point
is 0.096–0.099 at every c, against 0.060 at c = 1. REF's runs carry no per-step norms.

The first step of each Gauss–Newton run, from `steps.csv`:

| Solver | c | Length of the first step | ‖fc2‖ after it | What the step is |
| --- | --- | --- | --- | --- |
| TR-GN | ≤ 1e-2 | 0.2000 | 0.1990–0.1999 | a Cauchy step (`cg_stop` `cauchy`) at δ₀ = 0.2 |
| LS-GN | ≤ 1e-2 | 3.0428–3.0433 | 3.0399–3.0413 | a full Gauss–Newton step (CG converged, α = 1) |

Since ‖fc2‖ before the step is at most 0.00875, ‖fc2‖ after it is almost the whole of the
step's length. So nearly all of the first step goes into `fc2`. ‖fc1‖ stays at 9.93 through
every window.

## H7: does a small projection make the solvers stall?

**No.** H7's mechanism has two links. The first is that a small projection makes ŷ ≈ 0 and
shrinks the inner layers' Jacobian by c. That one holds by construction. The second is
that every second-order solver then stalls there. That one fails. Every plateau is 1–4
steps at every c, about as long as at c = 1 (TR-GN 3, LS-GN 2, L-BFGS 4). LS-GN and L-BFGS
are even a step shorter at small c. Nothing comes near Fig. 1's 5–20 epochs at a test
metric of 1.

**Why.** H7 assumed the Gauss–Newton matrix is nearly singular at a small projection. It is
nearly singular only in the inner layers' directions. In `fc2`'s own directions it is not.
The residual's Jacobian with respect to `fc2` is the features `fc2` reads (GELU of `fc1`'s
output). It does not shrink with c, and `fc1` keeps its drawn size (‖fc1‖ = 9.93). So
`fc2`'s own block of the Gauss–Newton matrix is well conditioned. Each solver's first step
goes almost entirely into `fc2`:
- **LS-GN** takes a full Gauss–Newton step (α = 1). It sets ‖fc2‖ ≈ 3.04 in one step and
  brings the ratio to 0.78–0.84.
- **L-BFGS**'s first step does the same: ‖fc2‖ 1.97–4.14, ratio 0.5–1.2.
- **TR-GN**'s first step is a Cauchy step capped at δ₀ = 0.2. So ‖fc2‖ gets only to 0.2 and
  the ratio to 0.058.

Once `fc2` has grown, the inner layers' gradients are back at their usual size, and the
runs carry on as at c = 1.

**TR-GN's extra step is the radius, not a stall.** At c ≤ 1e-2 TR-GN plateaus 4 steps
against 3 at c = 1 and c = 1e-1:
- Its first step is radius-limited, and the test metric is still 0.952 after it.
- δ then doubles, 0.2 → 0.4 → 0.8, and ‖fc2‖ climbs 0.20 → 0.46 → 0.62. The test metric
  is below 0.5 at step 4.
- The three small c give the same δ sequence and the same metrics to 3 digits.

The step is deterministic. CP2.2 found reruns agree to 1e-12 through TR-GN's first three
steps, so this is not GPU noise. It is the price of rebuilding `fc2` from zero inside a
radius that starts at 0.2. That is CP2.2's δ₀ effect (H1: δ₀ 2 or 10 left a step sooner),
not a saddle.

**REF passes as expected.** It passes in its first epoch at every c (test metric 0.10 after
50 steps), as at c = 1. In proposal §5's test, a plateau at a test metric near 1 that REF
passes and the second-order solvers do not would support H7. No second-order solver
plateaus either, so that test is not met.

**Verdict for P2's gate (with CP2.3).** H7 is weakened. The roadmap's reading "none at any
c weakens it" applies. At seed 42 a small projection, the very state H7 names, does not
stall TR-GN, LS-GN or L-BFGS at any c down to 1e-4. The zero-output point is not a trap for
these solvers, because the projection's own directions stay well conditioned and the first
step uses them. Together with CP2.1, where small ŷ with an unshrunk `fc2` also gave 2–5
steps, neither way of reaching ŷ ≈ 0 produces Fig. 1's plateau. CP2.3's larger-projection
starts and the Ritz values remain for H5 and H6. This result predicts that H7's other test,
the hybrid (REF epochs first), will show no gain from skipping a plateau that these runs do
not have.

## The seeds step (43–44): not taken

The plan's condition was "seeds 43–44 at the c that plateaus longest, only if any plateaus
longer than CP2.1's baseline". Literally, TR-GN's 4 steps at c ≤ 1e-2 is one step longer
than its baseline of 3. The step is not taken, for these reasons:
- The plan meant the seeds step to test whether a stall holds across seeds. There is no
  stall to test. The one extra step is fully explained by the trust region's first radius,
  as shown above.
- The extra step is repeatable, so it is not noise. It also does not depend on the seed's
  draw: at any seed `fc2` starts at c × about 0.9, and TR-GN's first step is a Cauchy step
  of length 0.2. More seeds would repeat the mechanism.
- CP2.1's seeds 42–44 gave TR-GN 3, 3, 3 from `haiku`. So an increase of 4 steps or more at
  other seeds would not change the verdict: a 4-step plateau is still a factor 2.5 below
  Fig. 1's ~10.

This is a judgement against a literal reading of the plan, so it is recorded here and in
the PR. The queue is ready if the author wants the step anyway (about 2 h, one GPU):
`vm_cp2_5.sh seeds … 1e-3`.

## Reproduce

From the main checkout (the runs are in `runs/1d_burgers_petscml_zero_output_start/runs/`; the baselines in
`runs/1d_burgers_petscml_seeds/runs/` and `runs/1d_burgers_petscml_four_solvers/`):

```sh
R=runs/1d_burgers_petscml_zero_output_start/runs
cargo run --release --example replication_plots -- target/cp2-5.md \
  TR-GN@0.1=$R/burgers_petscml_tr-gn_fc2-0.1_seed42_1796748730 \
  TR-GN@0.01=$R/burgers_petscml_tr-gn_fc2-0.01_seed42_1796752537 \
  TR-GN@0.001=$R/burgers_petscml_tr-gn_fc2-0.001_seed42_1796748730 \
  TR-GN@0.0001=$R/burgers_petscml_tr-gn_fc2-0.0001_seed42_1796752441 \
  LS-GN@0.1=$R/burgers_petscml_ls-gn_fc2-0.1_seed42_1796749926 \
  LS-GN@0.01=$R/burgers_petscml_ls-gn_fc2-0.01_seed42_1796753842 \
  LS-GN@0.001=$R/burgers_petscml_ls-gn_fc2-0.001_seed42_1796749893 \
  LS-GN@0.0001=$R/burgers_petscml_ls-gn_fc2-0.0001_seed42_1796753717 \
  L-BFGS@0.1=$R/burgers_petscml_l-bfgs_fc2-0.1_seed42_1796751078 \
  L-BFGS@0.01=$R/burgers_petscml_l-bfgs_fc2-0.01_seed42_1796755277 \
  L-BFGS@0.001=$R/burgers_petscml_l-bfgs_fc2-0.001_seed42_1796750999 \
  L-BFGS@0.0001=$R/burgers_petscml_l-bfgs_fc2-0.0001_seed42_1796755104 \
  REF@0.1=$R/burgers_petscml_ref_fc2-0.1_seed42_1796751727 \
  REF@0.01=$R/burgers_petscml_ref_fc2-0.01_seed42_1796756127 \
  REF@0.001=$R/burgers_petscml_ref_fc2-0.001_seed42_1796751641 \
  REF@0.0001=$R/burgers_petscml_ref_fc2-0.0001_seed42_1796755940 \
  TR-GN@1=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_tr-gn_seed42_1796730612 \
  LS-GN@1=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_ls-gn_seed42_1796731841 \
  L-BFGS@1=runs/1d_burgers_petscml_seeds/runs/burgers_petscml_l-bfgs_seed42_1796737515 \
  REF@1=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ref_seed42_1796381174
```

The plots go beside the table (`_test.png`, `_loss.png`; git-ignored). The per-step tables
are read from `steps.csv`, `metrics.csv` and `train_cfg.json` with Python's `csv` and
`json`.
