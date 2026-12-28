# CP2.7 TR with the exact Hessian (TR-H): results

Runs of 2026-12-09 on the VM (A100 80GB PCIe, f64), at the author's go, by the orchestrator,
from `replication/cp2-7` at `ea5cd5b`: `tools/petscml/burgers_fno.py --solver tr-h` through
PETScML `a253a8bf` and PETSc 3.25.6, seed 42. `train_cfg.json`: `pasc.py`'s `tr` options (as
TR-GN's), `gauss_newton: false`, oracle rule "objective 1, gradient 2, exact Hessian product
4, x B/N"; PETSc reported no unused options. Two starts: CP1.1's Haiku initialisation
(SHA-256 `ee364c50…`, initial test metric 1.026) and CP1.3's `--init he` (`06c7cf72…`,
2.973). Both runs on GPU 0 one after the other (started 15:16 and 16:11 UTC, by the run
directories' stamps; the He run was moved from GPU 1's queue, same command otherwise); GPU 1
ran CP4.1's Navier–Stokes probe throughout, so the seconds share the host (the GPUs as the
orchestrator reported them; the logs do not record them). Run directories and logs in the main checkout's
`runs/1d_burgers_petscml_tr_exact_hessian/`. Plan: `docs/replication/tasks/CP2.7.md`.

- **Smoke** (5 steps): EXIT 0, 0.26 s a step after the first, 2,182 MiB.
- **Haiku start** (650 steps, D5's cap): SNES −5 (the cap), EXIT 0; 1,946 s, 2.99 s a step,
  226,522 oracle calls, peak 2,186 MiB.
- **He start** (650 steps): SNES −5, EXIT 0; 1,930 s, 2.96 s a step, 223,819 oracle calls,
  peak 2,186 MiB.

## The table

`CP2.7-table.md`, made by `replication_plots` (reproduce below; plots beside it, not
committed), with CP1.1's and CP1.3's TR-GN and CP1.4's LS-H. Plateau and seconds as in
CP1.1: from the initial point as step 0, the first step's JIT compilation included.

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-H | 4 | 3.6 | 4.091e-5 | 4.098e-5 | 650 | 650 | 226522 | 113926 / 112596 | 1946.5 | 2186 MiB |
| TR-H-he | 1 | 0.3 | 2.604e-4 | 2.608e-4 | 650 | 650 | 223819 | 112574 / 111245 | 1929.6 | 2186 MiB |
| TR-GN | 3 | 2.4 | 3.577e-5 | 3.589e-5 | 500 | 500 | 88636 | 88134 / 43817 | 1411.2 | 1299 MiB |
| TR-GN-he | 1 | 0.5 | 9.842e-5 | 9.938e-5 | 498 | 498 | 86859 | 86356 / 42929 | 1302.7 | 1304 MiB |
| LS-H | 6 | 4.3 | 1.319e-4 | 1.322e-4 | 650 | 650 | 166171 | 84016 / 82155 | 1812.1 | 2183 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp2-7_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_tr_exact_hessian/plots/`. Wall clock across the two code bases is each
code's time to a result, not a controlled comparison of the methods: libraries, precision and
solver internals differ (proposal §4).

## D3's verdict

Theirs (Fig. 1, the plan's reading): TR test metric 5.3e-5 (legend), loss 1.5e-11; D3's band
2.65e-5 to 1.06e-4; the curve ≤ 1.1 from about epoch 4 and below 0.5 at about epoch 10, so a
D5 plateau of about 6 epochs; it ends at 599 epochs and about 1.9 × 10⁵ oracle calls.

| Start | Best test, ours / theirs | Within a factor 2 | Min loss, ours / theirs | D5 plateau, ours / theirs | D3 |
| --- | --- | --- | --- | --- | --- |
| Haiku | 4.091e-5 / 5.3e-5 = 0.77 | **yes** (≤ 1.06e-4 from epoch 181) | 5.1e-12 / 1.5e-11 | 4 / ~6 epochs | met |
| He | 2.604e-4 / 5.3e-5 = 4.9 | **no** (never below 2.6e-4) | 3.3e-11 / 1.5e-11 | 1 / ~6 epochs | missed |

From the Haiku start TR-H reproduces Fig. 1's pink curve: the best metric inside the band
(best at epoch 586, final 4.10e-5), the loss 3× below theirs, and the early descent close to
Fig. 1's (no stall: 1.026 → 0.922 → 0.655 → 0.535 → 0.362, below 0.5 at step 4 against
theirs at about 10). From the He start the same solver ends 4.9× above the legend. Neither
start shows the long exact-Hessian stall the paper describes for TR and LS.

**D3, signed off 2026-12-09 (the author):** "Haiku start, accuracy reproduced (4.09e-5, 0.77x of 5.3e-5), plateau not reproduced from our initialisation (4 steps against about 6, no long stall); He start, accuracy not reproduced (2.60e-4, 4.9x; a generalisation miss, the training loss as TR-GN-he's), plateau 1 step".

## The curve

Test metric after each epoch (an epoch is one SNES iteration, CP1.1), beside TR-GN's from the
same starts:

| Epoch | 0 (initial) | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 50 | 100 | 200 | 400 | 650 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-H | 1.026 | 0.922 | 0.655 | 0.535 | 0.362 | 0.234 | 0.080 | 0.024 | 3.1e-3 | 4.7e-4 | 9.6e-5 | 4.4e-5 | 4.1e-5 |
| TR-GN | 1.026 | 0.922 | 0.527 | 0.442 | 0.194 | 0.167 | 0.015 | 3.3e-3 | 5.4e-4 | 1.5e-4 | 7.0e-5 | 3.6e-5 | (500: 3.6e-5) |
| TR-H-he | 2.973 | 1.189 | 0.619 | 0.410 | 0.261 | 0.206 | 0.062 | 0.024 | 5.4e-3 | 8.6e-4 | 3.5e-4 | 2.7e-4 | 2.6e-4 |
| TR-GN-he | 2.973 | 0.548 | 0.109 | 0.060 | 0.046 | 0.039 | 0.019 | 5.5e-3 | 1.0e-3 | 3.3e-4 | 1.5e-4 | 9.9e-5 | (498: 9.9e-5) |

Where the best test metric first falls below 1e-2, 1e-3 and D3's 1.06e-4 (epoch, oracle
calls, seconds): TR-H 32, 1,780, 18 s; 78, 8,486, 76 s; 181, 45,390, 394 s (TR-GN: 13, 553,
9 s; 37, 2,942, 40 s; 128, 17,566, 233 s). TR-H-he 38, 4,021, 38 s; 96, 18,775, 163 s;
never. The exact product makes TR slower per epoch than Gauss–Newton's, as in Fig. 1 (pink
ends later than TR-GN's curve), and costs about 2× the oracle calls per epoch late in the run
(410 against 203 over the last 100: CG at its cap of 100 in most steps, 99.6 iterations on
average, a product weighing 4 against 2).

**The He start: fitted, not generalised.** TR-H-he's training loss reaches 3.3e-11, within 2× of TR-GN-he's 1.89e-11 (2.2×
Fig. 1's 1.5e-11), but its train metric (5.6e-6 at epoch 650)
and test metric (2.6e-4) are 46× apart, against 23× for TR-GN-he (4.2e-6, 9.9e-5) and 19×
for TR-H from Haiku's start (2.2e-6, 4.1e-5). The test metric flattens from about epoch 400
(2.68e-4 → 2.61e-4) while the loss falls ninefold. So the miss is in generalisation from He's
start, not in the solver's progress on Φ; it is the same start that left TR-GN-he 2.8× above
TR-GN (CP1.3).

**Trust-region steps (the trial log, CP2.2).** Haiku start: δ starts at 0.2, stays in 0.05–0.8,
ends at 0.8; 29 rejected trials over 650 steps; CG stops at its cap 482 times, on the
boundary 84, on the residual 82; two Cauchy steps. He start: δ falls to 0.025–0.1 over the
first ten steps (the first step's ρ 0.52, CG stopped on negative curvature after 3
iterations; the least, 0.0125, at step 41) and ends at 0.4; 28 rejected trials; negative curvature stops CG only that
once. Negative curvature, the exact Hessian's difference from Gauss–Newton's, ends CG in one
step out of 1,300 in all.

**Oracle calls against Fig. 1.** 205,598 (Haiku) and 203,131 (He) at epoch 599, against
about 1.9 × 10⁵ read from panel D: within 10%, unlike LS-H's twofold excess (CP1.4).

## Reproduce

```sh
cargo run --release --example replication_plots -- docs/replication/results/CP2.7-table.md \
  TR-H=runs/1d_burgers_petscml_tr_exact_hessian/runs/burgers_petscml_tr-h_seed42_1796829395 \
  TR-H-he=runs/1d_burgers_petscml_tr_exact_hessian/runs/burgers_petscml_tr-h_he_seed42_1796832696 \
  TR-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_tr-gn_seed42_1796378185 \
  TR-GN-he=runs/1d_burgers_petscml_fig1_start/runs/burgers_petscml_tr-gn_he_seed42_1796638741 \
  LS-H=runs/1d_burgers_petscml_ls_exact_hessian/runs/burgers_petscml_ls-h_seed42_1796639330
```
(run from the main checkout, whose `runs/` holds the directories; the logs
`cp2-7-{smoke,haiku,he}.log` in `runs/1d_burgers_petscml_tr_exact_hessian/logs/`, the smoke's run directory in
`runs/1d_burgers_petscml_tr_exact_hessian/runs-smoke/`). The curves' tables are from the runs' `steps.csv`.
