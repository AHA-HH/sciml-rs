# CP1.2 The hybrid (Fig. 2): results

Runs of 2026-12-09 on the VM (A100 80GB PCIe, f64), `tools/petscml/burgers_fno.py` through
PETScML `a253a8bf` and PETSc 3.25.6 (CP0.1), seed 42, `haiku` (CP1.1's start, SHA-256
`ee364c50…`), from `replication/cp1-2` at `8e9cfed`, by the orchestrator at the author's go:
the smoke and `ref` on GPU 1, queues b (LS-GN) and c (LS-H) on GPU 1, queue a (TR-GN, L-BFGS)
on GPU 0. Every run EXIT 0 at its cap (TR-GN and LS-GN 500 steps, SNES −5; L-BFGS 10⁴, TAO −2;
LS-H 650), "There are no unused options" in every log, "ALL DONE (status 0)" in each queue's
log. Run directories and logs in the main checkout's `runs/1d_burgers_petscml_hybrid/` (`runs/`, `runs-smoke/`,
`logs/`). Plan: `docs/replication/tasks/CP1.2.md`.

## The start files

REF ran 80 epochs and wrote `ref-epoch{1,10,20,80}.npz`. Each hybrid run's initial test
metric (`train_cfg.json`'s `initial`) equals REF's `metrics.csv` row with `epoch` K − 1 exactly
(as floats), for all 16 runs and the smoke's 4: the file after epoch K holds the parameters of
the end of epoch K. REF's rerun repeats CP1.1's REF through its 80 epochs to a relative
4.2e-9 (same start hash, same GPU type).

| k | REF's test metric after epoch k |
| --- | --- |
| 1 | 5.97e-2 |
| 10 | 1.26e-2 |
| 20 | 8.69e-3 |
| 80 | 7.03e-3 |

## The table

Made by `replication_plots` (reproduce below; plots `<stem>_test.png`, `<stem>_loss.png`
beside the table, not committed). k = 0 is CP1.1's TR-GN and LS-GN, the L-BFGS rerun and
CP1.4's LS-H, from `haiku`.

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| REF (80 epochs) | 50 | 2.5 | 4.221e-3 | 7.035e-3 | 80 | 4000 | 240 | 8002 / 4001 | 126.7 | 698 MiB |
| tr-gn-k0 | 3 | 2.4 | 3.577e-5 | 3.589e-5 | 500 | 500 | 88636 | 88134 / 43817 | 1411.2 | 1299 MiB |
| tr-gn-k1 | 0 | 0.0 | 3.398e-5 | 3.425e-5 | 500 | 500 | 89274 | 88770 / 44135 | 1192.1 | 1299 MiB |
| tr-gn-k10 | 0 | 0.0 | 3.300e-5 | 3.352e-5 | 500 | 500 | 92076 | 91574 / 45537 | 1222.5 | 1299 MiB |
| tr-gn-k20 | 0 | 0.0 | 3.558e-5 | 3.561e-5 | 500 | 500 | 90912 | 90408 / 44954 | 1207.4 | 1299 MiB |
| tr-gn-k80 | 0 | 0.0 | 3.027e-5 | 3.084e-5 | 500 | 500 | 92667 | 92164 / 45832 | 1246.5 | 1299 MiB |
| ls-gn-k0 | 2 | 2.3 | 5.034e-5 | 5.035e-5 | 500 | 500 | 79877 | 79376 / 39429 | 1346.6 | 1300 MiB |
| ls-gn-k1 | 0 | 0.0 | 4.072e-5 | 4.188e-5 | 500 | 500 | 86161 | 85660 / 42577 | 1149.5 | 1295 MiB |
| ls-gn-k10 | 0 | 0.0 | 4.467e-5 | 4.506e-5 | 500 | 500 | 86494 | 85993 / 42742 | 1141.8 | 1295 MiB |
| ls-gn-k20 | 0 | 0.0 | 4.483e-5 | 4.626e-5 | 500 | 500 | 88211 | 87710 / 43604 | 1187.6 | 1295 MiB |
| ls-gn-k80 | 0 | 0.0 | 6.019e-5 | 6.186e-5 | 500 | 500 | 92317 | 91816 / 45654 | 1240.5 | 1295 MiB |
| l-bfgs-k0 | 4 | 1.3 | 7.109e-5 | 7.123e-5 | 10000 | 10000 | 40394 | 30393 / 10001 | 623.4 | 1127 MiB |
| l-bfgs-k1 | 0 | 0.0 | 8.589e-5 | 8.653e-5 | 10000 | 10000 | 40414 | 30413 / 10001 | 635.6 | 1126 MiB |
| l-bfgs-k10 | 0 | 0.0 | 7.883e-5 | 7.980e-5 | 10000 | 10000 | 40391 | 30390 / 10001 | 643.7 | 1126 MiB |
| l-bfgs-k20 | 0 | 0.0 | 8.004e-5 | 8.153e-5 | 10000 | 10000 | 40315 | 30314 / 10001 | 625.9 | 1126 MiB |
| l-bfgs-k80 | 0 | 0.0 | 8.547e-5 | 8.676e-5 | 10000 | 10000 | 40313 | 30312 / 10001 | 617.0 | 1126 MiB |
| ls-h-k0 | 6 | 4.3 | 1.319e-4 | 1.322e-4 | 650 | 650 | 166171 | 84016 / 82155 | 1812.1 | 2183 MiB |
| ls-h-k1 | 0 | 0.0 | 7.094e-5 | 7.459e-5 | 650 | 650 | 153145 | 77438 / 75707 | 1324.8 | 2182 MiB |
| ls-h-k10 | 0 | 0.0 | 8.535e-5 | 8.859e-5 | 650 | 650 | 153911 | 77816 / 76095 | 1336.9 | 2182 MiB |
| ls-h-k20 | 0 | 0.0 | 1.650e-4 | 1.703e-4 | 650 | 650 | 154847 | 78260 / 76587 | 1363.8 | 2182 MiB |
| ls-h-k80 | 0 | 0.0 | 7.538e-5 | 7.996e-5 | 650 | 650 | 175064 | 88343 / 86721 | 1599.4 | 2180 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp1-2_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_hybrid/plots/`. Wall clock across the two code bases is each code's
time to a result, not a controlled comparison of the methods: libraries, precision and solver
internals differ (proposal §4).

The hybrid rows count the solver's own steps from 0 and leave out REF's k epochs (their
cost: 0.03 s per REF step, 50 steps and 3 oracle calls an epoch). On Fig. 2's epoch axis a
hybrid run starts at epoch k; the plots beside the table are not shifted. The plateau is 0 at
every k ≥ 1 by construction: the start is already below D5's 0.5 (REF's 5.97e-2 after one
epoch). Times include the per-step evaluation; the GPUs also ran other jobs (CM1.7h) part of
the time, so seconds are indicative only.

## Against Fig. 2

Best test metric over the whole run (ours) against Fig. 2's read values (the plan; about
±15 %); ratio ours / theirs. Restricting ours to Fig. 2's span (the GN curves end at epoch
300–400, i.e. 400 − k solver steps) changes no ratio by more than 0.02.

| Solver | k = 0 | k = 1 | k = 10 | k = 20 | k = 80 |
| --- | --- | --- | --- | --- | --- |
| TR-GN | 3.58e-5 / 3.2e-5 = 1.12 | 3.40e-5 / 3.8e-5 = 0.89 | 3.30e-5 / 4.0e-5 = 0.82 | 3.56e-5 / 6.3e-5 = 0.56 | 3.03e-5 / 6.7e-5 = **0.45** |
| LS-GN | 5.03e-5 / 4.8e-5 = 1.05 | 4.07e-5 / 4.3e-5 = 0.95 | 4.47e-5 / 1.0e-4 = **0.45** | 4.48e-5 / 7.4e-5 = 0.61 | 6.02e-5 / 1.8e-4 = **0.33** |
| L-BFGS | 7.11e-5 / 9.0e-5 = 0.79 | 8.59e-5 / 8e-5 = 1.07 | 7.88e-5 / 8e-5 = 0.99 | 8.00e-5 / 8e-5 = 1.00 | 8.55e-5 / 1.1e-4 = 0.78 |
| LS-H | 1.32e-4 / 1.2e-4 = 1.10 | 7.09e-5 / 7.4e-5 = 0.96 | 8.54e-5 / 3.5e-4 = **0.24** | 1.65e-4 / 1.0e-4 = 1.65 | 7.54e-5 / 2.1e-4 = **0.36** |

- **D3's factor 2:** 15 of 20 within it; the other 5 (bold) are better than Fig. 2's by more
  than a factor 2, none worse. All 5 are Fig. 2 curves at k ≥ 10 that end above their k = 0;
  ours end below our k = 0 for four of them, and LS-GN at k = 80 1.20× above it (theirs
  3.75×).
- **The plateau:** none at k ≥ 1, in theirs (every k ≥ 1 curve starts below 0.02 and falls)
  and ours. At k = 0 ours are CP1.1's and CP1.4's 2–6 steps.

## Fig. 2's shape

Best test metric relative to the same solver's k = 0, ours and theirs; CP2.2's rerun noise
on a best metric is about ±10 %, and there is one seed per (solver, k).

| Solver | k = 1 | k = 10 | k = 20 | k = 80 |
| --- | --- | --- | --- | --- |
| TR-GN, ours | 0.95 | 0.92 | 0.99 | 0.85 |
| TR-GN, theirs | 1.19 | 1.25 | 1.97 | 2.09 |
| LS-GN, ours | 0.81 | 0.89 | 0.89 | 1.20 |
| LS-GN, theirs | 0.90 | 2.08 | 1.54 | 3.75 |
| L-BFGS, ours | 1.21 | 1.11 | 1.13 | 1.20 |
| L-BFGS, theirs | 0.89 | 0.89 | 0.89 | 1.22 |
| LS-H, ours | 0.54 | 0.65 | 1.25 | 0.57 |
| LS-H, theirs | 0.62 | 2.92 | 0.83 | 1.75 |

- **A short warm start (k = 1) helps LS-GN and LS-H: reproduced.** LS-GN 0.81 (theirs 0.90),
  LS-H 0.54 (theirs 0.62), both beyond the noise. For TR-GN ours is within the noise (0.95;
  theirs 1.19), for L-BFGS ours is worse by 21 % (theirs 0.89 better); their text claims the
  gain for LS and LS-GN only.
- **A long warm start (k = 80) hurts: not reproduced, except mildly for LS-GN.** Their k = 80
  curves end 1.2–3.8× above k = 0 for every solver; ours are 0.85 (TR-GN), 1.20 (LS-GN, the
  worst LS-GN), 1.20 (L-BFGS, the same as their 1.22) and 0.57 (LS-H). From our REF, every
  start the GN solvers get reaches 3.0–6.0e-5.
- **Non-monotone in k:** theirs for LS (k = 10 the worst) and LS-GN (k = 10 worse than 20);
  ours for LS-H (k = 20 the worst, 1.65e-4, the one LS-H run at k ≥ 1 that never reaches 1e-4). With
  one seed per k, a single bad (solver, k) of LS-H is within what the method's own variation
  could give; not tested.

Epochs on Fig. 2's axis (k + solver steps) to first reach a test metric of 1e-3 / 1e-4:

| Solver | k = 0 | k = 1 | k = 10 | k = 20 | k = 80 |
| --- | --- | --- | --- | --- | --- |
| TR-GN | 37 / 137 | 34 / 126 | 37 / 115 | 46 / 133 | 101 / 184 |
| LS-GN | 51 / 142 | 38 / 115 | 30 / 100 | 43 / 110 | 96 / 151 |
| L-BFGS | 1,129 / 5,756 | 1,060 / 6,194 | 833 / 5,755 | 846 / 5,241 | 927 / 4,824 |
| LS-H | 188 / – | 102 / 304 | 85 / 287 | 89 / – | 148 / 321 |

On this axis k = 1 to 20 saves the GN solvers 4–42 epochs to 1e-4 and k = 80 costs them
(REF's 80 epochs are spent where the GN solver would have reached 1e-3 in 37–51); LS-H gains
the most, as in their figure.

## What this gives CP2.3

From starts past the zero-output level by construction (REF's, test metric 5.97e-2 to
7.03e-3), TR-GN, LS-GN and LS-H reach the same or better best metric than from `haiku`, and
none shows a stall. With CP2.1's and CP2.5's results (no plateau from `haiku`, `he`, or `fc2`
scaled to 1e-4), the hybrid does not separate H7 from the alternatives: at k = 0 there is no
plateau for it to remove (the author's sign-off of 2026-12-09). What Fig. 2 shows and ours does
not, the long warm start hurting, is a property of their runs from their start; CP2.3 weighs it.

## D3 for CP1.2

Signed off by the author 2026-12-09, as recommended: **accuracy reproduced at every (solver, k) (none worse than a factor 2,
5 better by more than 2); plateau not applicable at k ≥ 1 (none in either); Fig. 2's shape
reproduced for the short warm start (LS-GN, LS-H), not for the long one (k = 80 hurts only
LS-GN, by 20 %).** (The alternative, counting the 5 better-than-2 cells as misses under a
two-sided reading of "within a factor 2", was not taken.)

## Reproduce

```sh
cargo run --release --example replication_plots -- <table.md> \
  REF=runs/1d_burgers_petscml_hybrid/runs/burgers_petscml_ref_seed42_1796817518 \
  tr-gn-k1=runs/1d_burgers_petscml_hybrid/runs/burgers_petscml_tr-gn_from-ref-epoch1_seed42_1796818105 \
  ... (the 16 hybrid runs in runs/1d_burgers_petscml_hybrid/runs/, labelled <solver>-k<K>) \
  tr-gn-k0=runs/1d_burgers_petscml_four_solvers/burgers_petscml_tr-gn_seed42_1796378185 \
  ls-gn-k0=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ls-gn_seed42_1796379624 \
  l-bfgs-k0=runs/1d_burgers_petscml_four_solvers/burgers_petscml_l-bfgs_seed42_1796638685 \
  ls-h-k0=runs/1d_burgers_petscml_ls_exact_hessian/runs/burgers_petscml_ls-h_seed42_1796639330
```

(the main checkout's `runs/`). The ratios, the k = 0-relative table and the epochs to
1e-3 / 1e-4 come from each run's `train_cfg.json` (`initial`) and `metrics.csv` (`test_metric`,
row i after i + 1 steps).
