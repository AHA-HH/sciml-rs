# CP2.4 Ours beside theirs (H4): results

CP2.4b, 2026-12-08, on the Mac, from runs already recorded (the author, 2026-12-08: no new
VM runs). Plan: `docs/replication/tasks/CP2.4b.md`. Our oracle calls are counted by
PETScML's whole rule since CP2.4a (`RunDir::curve`'s docs).

## The runs

| Code base | Runs | Where (main checkout's `runs/`) |
| --- | --- | --- |
| ours (Burn, cuda, f32, A100) | G0 6T, seeds 42/43/44: Gauss–Newton (Levenberg–Marquardt), full batch, μ = 0, CG cap 100, Hutchinson diagonal, stopped at 6T = 7,193 s (CO1.3) | `co1-3/runs/burgers_fno_gn_1796240931`, `burgers_fno_seed43_gn_1796241077`, `burgers_fno_seed44_gn_1796255388` |
| ours | A1 6T, seeds 42/43/44: AdamW, batch 20, 3,000 epochs (our REF counterpart, CO1.3) | `co1-3/runs/burgers_fno_1796220508`, `burgers_fno_seed43_1796220552`, `burgers_fno_seed44_1796255537` |
| theirs (`tools/petscml/`, JAX and PETSc, f64, A100) | TR-GN, LS-GN, L-BFGS (the rerun), REF, seed 42, CP1.1's shared initialisation | `vm-cp1-1/` |
| theirs | TR-GN, LS-GN, L-BFGS from CP1.3's `he` start (test metric 2.97) | `vm-cp1-3/runs/` |
| theirs | LS-H (CP1.4) | `vm-cp1-4/runs/` |
| theirs | TR-GN, LS-GN, L-BFGS at seeds 42/43/44, from the default (`haiku`) and the `he` start (CP2.1, 18 runs, logs beside them: `EXIT 0` twice and `ALL DONE` in each) | `vm-cp2-1/runs/` |

CP2.1's runs (draft PR #231) reached the Mac on 2026-12-08 during this task's review; their
seeds are in "Their seeds 42–44 (CP2.1)" below; the ranges in the H4 section and the
verdict include them.

## The table

`cargo run --release --example replication_plots -- <table.md> <label>=<dir> …` over the 14
runs above (plots `<stem>_test.png`, `<stem>_loss.png` beside the table, not committed):

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0-6T s42 | 3 | 3.6 | 1.294e-4 | 1.294e-4 | 939 | 939 | 131039 | 193552 / 65144 | 7194.0 | 9350 MiB |
| G0-6T s43 | 5 | 6.6 | 1.168e-4 | 1.168e-4 | 967 | 967 | 131399 | 193999 / 65313 | 7194.6 | 4533 MiB |
| G0-6T s44 | 5 | 8.3 | 1.558e-4 | 1.558e-4 | 926 | 926 | 129264 | 190926 / 64262 | 7195.9 | 18127 MiB |
| A1-6T s42 | 0 | 0.0 | 4.767e-4 | 7.172e-4 | 3000 | 150000 | 6000 | 150000 / 150000 | 6969.7 | 7642 MiB |
| A1-6T s43 | 0 | 0.0 | 4.751e-4 | 5.973e-4 | 3000 | 150000 | 6000 | 150000 / 150000 | 6989.4 | 3811 MiB |
| A1-6T s44 | 0 | 0.0 | 4.274e-4 | 6.942e-4 | 3000 | 150000 | 6000 | 150000 / 150000 | 6775.3 | 11057 MiB |
| TR-GN | 3 | 2.4 | 3.577e-5 | 3.589e-5 | 500 | 500 | 88636 | 88134 / 43817 | 1411.2 | 1299 MiB |
| LS-GN | 2 | 2.3 | 5.034e-5 | 5.035e-5 | 500 | 500 | 79877 | 79376 / 39429 | 1346.6 | 1300 MiB |
| L-BFGS | 4 | 1.3 | 7.109e-5 | 7.123e-5 | 10000 | 10000 | 40394 | 30393 / 10001 | 623.4 | 1127 MiB |
| REF | 50 | 2.4 | 8.320e-4 | 8.994e-4 | 500 | 25000 | 1500 | 50002 / 25001 | 781.9 | 698 MiB |
| TR-GN he | 1 | 0.5 | 9.842e-5 | 9.938e-5 | 498 | 498 | 86859 | 86356 / 42929 | 1302.7 | 1304 MiB |
| LS-GN he | 1 | 0.2 | 1.821e-4 | 1.822e-4 | 349 | 349 | 56645 | 56295 / 27968 | 952.7 | 1299 MiB |
| L-BFGS he | 3 | 0.2 | 2.466e-4 | 2.466e-4 | 10000 | 10000 | 40395 | 30394 / 10001 | 873.6 | 1126 MiB |
| LS-H | 6 | 4.3 | 1.319e-4 | 1.322e-4 | 650 | 650 | 166171 | 84016 / 82155 | 1812.1 | 2183 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp2-4_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_optimisers_adam_vs_gn/plots/`. Wall clock across the two code bases is each
code's time to a result, not a controlled comparison of the methods: libraries, precision and
solver internals differ (proposal §4).

Read with three caveats:

- **Our runs have no initial point.** CO1.3's runs predate CP0.4b's `initial.json`, so our
  curves start after the first epoch: G0's plateau is counted from step 1 (test metric
  0.996, 1.000, 0.998), a lower bound by at most one step and, in seconds, by the first
  step's 10.4–10.9 s (`metrics.csv`'s first row), and A1's first point (after 50
  steps, 0.075–0.083) is already below 0.5, hence 0. Theirs start at the initial point.
- **Our memory column is not a measure of our runs.** CO1.3 sampled the whole device every
  second, and 12 of its 15 6T runs show 3.7–17.7 GiB, most likely another process (CO1.3,
  "The long budget"). At equal time the same G0 cell measured 641–1,400 MiB but for seed
  42 (2,657–3,298 MiB among CO1.3's exceptions), about theirs (1,126–2,183 MiB as their
  driver records it).
- **Precision differs.** Ours are f32 with TF32 off, theirs f64.

## H4: steps, seconds and epochs

In both code bases a full-batch epoch is one optimiser step: ours by the trainer (the table's
epochs equal its steps for every G0 run), theirs by PETScML's `epochsize = 1` for a full
batch (CP1.1, from their source). So for every second-order solver the plateau in epochs is
the plateau in steps. REF's and A1's epoch is 50 steps.

Where each run's best-so-far test metric first falls below a threshold (epoch, steps,
oracle calls, seconds; from `RunDir::curve`, whose final oracle counts equal the table's):

| run | < 1e-2 | < 1e-3 | < 2e-4 | < 1e-4 |
| --- | --- | --- | --- | --- |
| G0 s42 | 21, 21, 1,657, 99 s | 42, 42, 5,920, 336 s | 152, 152, 25,432, 1,420 s | – |
| G0 s43 | 21, 21, 1,589, 95 s | 41, 41, 5,637, 321 s | 112, 112, 20,280, 1,136 s | – |
| G0 s44 | 21, 21, 1,551, 95 s | 41, 41, 5,625, 333 s | 205, 205, 32,893, 1,877 s | – |
| A1 s42 | 8, 400, 16, 29 s | 957, 47,850, 1,914, 2,200 s | – | – |
| A1 s43 | 8, 400, 16, 29 s | 852, 42,600, 1,704, 1,968 s | – | – |
| A1 s44 | 9, 450, 18, 31 s | 764, 38,200, 1,528, 1,740 s | – | – |
| TR-GN | 13, 13, 553, 10 s | 37, 37, 2,942, 41 s | 83, 83, 9,532, 129 s | 137, 137, 18,912, 252 s |
| LS-GN | 21, 21, 734, 14 s | 51, 51, 2,923, 52 s | 95, 95, 9,121, 159 s | 142, 142, 15,967, 276 s |
| L-BFGS | 145, 145, 589, 10 s | 1,129, 1,129, 4,594, 71 s | 3,616, 3,616, 14,730, 224 s | 5,756, 5,756, 23,373, 357 s |
| REF | 14, 700, 42, 23 s | 314, 15,700, 942, 489 s | – | – |
| TR-GN he | 15, 15, 1,063, 16 s | 52, 52, 5,239, 71 s | 161, 161, 23,551, 315 s | 378, 378, 63,509, 907 s |
| LS-GN he | 14, 14, 1,015, 19 s | 50, 50, 4,595, 79 s | 222, 222, 32,001, 541 s | – |
| L-BFGS he | 283, 283, 1,151, 24 s | 1,740, 1,740, 7,115, 147 s | – | – |
| LS-H | 68, 68, 3,466, 34 s | 188, 188, 14,630, 154 s | 330, 330, 42,191, 458 s | – |

What the axes say:

- **Epochs and steps.** Our G0 tracks their Gauss–Newton solvers step for step to 1e-3: 21
  steps to 1e-2 at every seed (TR-GN 13, LS-GN 21), 41–42 to 1e-3 (37, 51). Below that it
  falls behind: 112–205 steps to 2e-4 against 83–95, and it never reaches 1e-4 in 926–967
  steps, where TR-GN and LS-GN do by step 142. Its best, 1.17–1.56e-4, is 3.3–4.4× TR-GN's
  3.58e-5 (f32 against f64 is the first suspect; not tested here, precision is CP2.3's).
- **Oracle calls.** G0 spends about twice their calls per step on the way (5,600–5,900 to
  1e-3, 137–141 a step, against TR-GN's 2,942, 80 a step); not analysed here.
- **Seconds.** G0 takes 7.6 s a step on average (7.44–7.77) against TR-GN's 2.8 s on the same kind of
  GPU (f32 Burn against f64 JAX), so it is 8× slower to 1e-3 in wall clock (321–336 s
  against 41 s), and still 1.5× faster there than their REF (489 s) and 5–7× faster than
  our A1 (1,740–2,200 s).
- **REF against the full-batch solvers.** This is where the accounting matters. On the
  epoch axis REF and A1 lead at once (after epoch 1 their test metric is 0.06–0.08, every
  second-order run's still 0.53–1.0, or 0.25–1.6 from the `he` start, CP2.1's seeds included) and reach 1e-2 in
  8–14 epochs; on the step axis that is 400–700 steps against 12–21. In oracle calls they stay ahead to 1e-3 (942–1,914
  against 2,554–14,630 with CP2.1's seeds); in seconds they reach 1e-2 in 23–31 s, beside
  the second-order runs' 9–99 s, and are behind from 1e-3 on (489 s and 1,740–2,200 s
  against 36–336 s).

## Their seeds 42–44 (CP2.1)

The same commands over CP2.1's 18 runs (seed 42 at the default start reruns CP1.1's
initialisation, test metric 1.026; the `he` start's initial test metric is 2.97, 4.47 and
1.42 at seeds 42, 43 and 44):

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN s42 | 3 | 2.3 | 3.215e-5 | 3.226e-5 | 500 | 500 | 89733 | 89230 / 44365 | 1207.3 | 1299 MiB |
| TR-GN s43 | 3 | 2.5 | 3.383e-5 | 3.442e-5 | 500 | 500 | 86555 | 86048 / 42774 | 1162.5 | 1299 MiB |
| TR-GN s44 | 3 | 2.3 | 3.786e-5 | 3.799e-5 | 500 | 500 | 88581 | 88078 / 43789 | 1185.1 | 1299 MiB |
| TR-GN he s42 | 1 | 0.5 | 1.034e-4 | 1.034e-4 | 471 | 471 | 82782 | 82309 / 40919 | 1132.0 | 1299 MiB |
| TR-GN he s43 | 1 | 0.4 | 1.638e-4 | 1.638e-4 | 475 | 475 | 79807 | 79327 / 39426 | 1082.3 | 1299 MiB |
| TR-GN he s44 | 0 | 0.0 | 1.082e-4 | 1.087e-4 | 500 | 500 | 91202 | 90700 / 45100 | 1223.9 | 1299 MiB |
| LS-GN s42 | 2 | 2.1 | 4.517e-5 | 4.596e-5 | 500 | 500 | 80657 | 80156 / 39821 | 1068.6 | 1299 MiB |
| LS-GN s43 | 2 | 2.2 | 5.174e-5 | 5.375e-5 | 500 | 500 | 77480 | 76979 / 38236 | 1072.4 | 1299 MiB |
| LS-GN s44 | 2 | 2.2 | 4.277e-5 | 4.297e-5 | 500 | 500 | 79928 | 79427 / 39460 | 1075.6 | 1295 MiB |
| LS-GN he s42 | 1 | 0.1 | 1.986e-4 | 1.986e-4 | 305 | 305 | 45919 | 45613 / 22647 | 619.6 | 1299 MiB |
| LS-GN he s43 | 1 | 0.2 | 2.332e-4 | 2.332e-4 | 313 | 313 | 43823 | 43509 / 21593 | 592.9 | 1299 MiB |
| LS-GN he s44 | 2 | 0.4 | 1.351e-4 | 1.384e-4 | 500 | 500 | 80877 | 80376 / 39933 | 1078.4 | 1299 MiB |
| L-BFGS s42 | 4 | 1.3 | 7.282e-5 | 7.311e-5 | 10000 | 10000 | 40384 | 30383 / 10001 | 622.6 | 1127 MiB |
| L-BFGS s43 | 5 | 1.4 | 8.117e-5 | 8.124e-5 | 10000 | 10000 | 40427 | 30426 / 10001 | 647.9 | 1127 MiB |
| L-BFGS s44 | 4 | 1.3 | 7.913e-5 | 7.926e-5 | 10000 | 10000 | 40417 | 30416 / 10001 | 636.8 | 1127 MiB |
| L-BFGS he s42 | 3 | 0.2 | 2.351e-4 | 2.351e-4 | 10000 | 10000 | 40370 | 30369 / 10001 | 641.3 | 1126 MiB |
| L-BFGS he s43 | 2 | 0.1 | 3.238e-4 | 3.238e-4 | 10000 | 10000 | 40318 | 30317 / 10001 | 633.5 | 1126 MiB |
| L-BFGS he s44 | 4 | 0.2 | 3.200e-4 | 3.200e-4 | 10000 | 10000 | 40418 | 30417 / 10001 | 622.2 | 1126 MiB |

Where each best-so-far test metric first falls below a threshold (epoch, steps, oracle calls,
seconds), as above:

| run | < 1e-2 | < 1e-3 | < 2e-4 | < 1e-4 |
| --- | --- | --- | --- | --- |
| TR-GN s42 | 13, 13, 606, 10 s | 37, 37, 3,081, 43 s | 85, 85, 10,083, 137 s | 135, 135, 18,807, 254 s |
| TR-GN s43 | 12, 12, 655, 11 s | 44, 44, 3,903, 56 s | 97, 97, 11,263, 157 s | 146, 146, 19,203, 266 s |
| TR-GN s44 | 12, 12, 759, 12 s | 36, 36, 2,933, 41 s | 78, 78, 9,213, 126 s | 135, 135, 18,047, 244 s |
| TR-GN he s42 | 16, 16, 936, 14 s | 53, 53, 4,618, 65 s | 173, 173, 25,876, 355 s | – |
| TR-GN he s43 | 16, 16, 1,301, 20 s | 62, 62, 5,549, 77 s | 215, 215, 31,947, 434 s | – |
| TR-GN he s44 | 14, 14, 1,054, 16 s | 49, 49, 4,676, 64 s | 106, 106, 14,756, 200 s | – |
| LS-GN s42 | 21, 21, 616, 10 s | 42, 42, 2,856, 40 s | 85, 85, 8,828, 120 s | 141, 141, 15,692, 211 s |
| LS-GN s43 | 16, 16, 500, 9 s | 53, 53, 3,008, 43 s | 109, 109, 9,520, 134 s | 154, 154, 15,068, 216 s |
| LS-GN s44 | 12, 12, 566, 10 s | 44, 44, 2,554, 36 s | 96, 96, 8,938, 121 s | 146, 146, 15,470, 209 s |
| LS-GN he s42 | 14, 14, 971, 15 s | 59, 59, 4,435, 61 s | 242, 242, 32,941, 444 s | – |
| LS-GN he s43 | 19, 19, 1,058, 16 s | 61, 61, 5,235, 72 s | – | – |
| LS-GN he s44 | 15, 15, 1,010, 15 s | 61, 61, 4,975, 70 s | 137, 137, 14,947, 207 s | – |
| L-BFGS s42 | 145, 145, 589, 10 s | 1,132, 1,132, 4,613, 72 s | 3,619, 3,619, 14,729, 229 s | 5,855, 5,855, 23,758, 370 s |
| L-BFGS s43 | 145, 145, 590, 10 s | 1,212, 1,212, 4,952, 79 s | 3,996, 3,996, 16,280, 259 s | 6,232, 6,232, 25,328, 404 s |
| L-BFGS s44 | 142, 142, 580, 10 s | 1,225, 1,225, 5,016, 83 s | 3,966, 3,966, 16,155, 259 s | 6,092, 6,092, 24,742, 391 s |
| L-BFGS he s42 | 281, 281, 1,146, 19 s | 1,642, 1,642, 6,703, 107 s | – | – |
| L-BFGS he s43 | 332, 332, 1,350, 22 s | 1,879, 1,879, 7,644, 122 s | – | – |
| L-BFGS he s44 | 307, 307, 1,261, 21 s | 1,895, 1,895, 7,759, 120 s | – | – |

- **No plateau at any seed.** D5's plateau is 2–3 steps for TR-GN and LS-GN, 4–5 for
  L-BFGS; from the `he` start 0–2 for TR-GN and LS-GN, 2–4 for L-BFGS; at most 2.5 s. The
  seeds change it by two steps at most.
  CP1.1's seed-42 runs and CP2.1's rerun agree on the plateau and differ by up to 11 % in
  the best test metric (TR-GN 3.58e-5 against 3.22e-5), as CP1.1 found for its L-BFGS
  rerun on the GPU.
- **G0 against their seeds.** To 1e-2: G0 21 steps at every seed, theirs 12–21; to 1e-3:
  G0 41–42, TR-GN 36–44, LS-GN 42–53. G0's best (mean 1.34e-4 over seeds 42–44) is 3.9×
  TR-GN's mean (3.46e-5) and 2.9× LS-GN's (4.66e-5); every G0 seed is behind every one of
  their Gauss–Newton runs at the default start from 2e-4 on (G0 112–205 steps to 2e-4, theirs 78–109).

## The ramps: our λ against their radius

The first steps of G0 (each seed) and of TR-GN (CP1.1, seed 42), from `gn_steps.csv` and
`steps.csv`:

| step | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 s42: λ | 1 | 0.667 | 0.444 | 0.296 | 0.198 | 0.132 | 0.088 | 0.017 |
| G0 s42: ‖s‖ | 0.065 | 0.102 | 0.215 | 0.644 | 0.295 | 0.288 | 0.254 | 0.243 |
| G0 s42: test after | 0.996 | 0.988 | 0.953 | 0.453 | 0.280 | 0.214 | 0.167 | 0.074 |
| G0 s43: ‖s‖ | 0.078 | 0.055 | 0.090 | 0.199 | 0.664 | 0.420 | 0.375 | 0.263 |
| G0 s43: test after | 1.000 | 0.997 | 0.993 | 0.973 | 0.573 | 0.307 | 0.203 | 0.077 |
| G0 s44: ‖s‖ | 0.066 | 0.084 | 0.165 | 0.494 | 0.484 | 0.292 | 0.238 | 0.237 |
| G0 s44: test after | 0.998 | 0.993 | 0.974 | 0.728 | 0.601 | 0.253 | 0.195 | 0.087 |
| TR-GN: ‖s‖ (δ where on the boundary) | 0.2 (δ₀) | **0.4** | 0.112 | **0.8** | **1.6** | 0.724 | 0.472 | **0.4** |
| TR-GN: test after | 0.922 | 0.527 | 0.442 | 0.194 | 0.167 | 0.051 | 0.028 | 0.012 |

Bold: CG stopped on the trust region's boundary (`CONVERGED_STEP_LENGTH`), so ‖s‖ = δ (step 0:
no CG iteration, `ITERATING`, the step δ₀ long);
their radius is not logged (petsc4py 3.25.6 has no getter, CP2.2), so it shows only there.

- **Our ramp is λ shrinking, theirs δ growing.** G0's λ starts at 1 and falls by 2/3 per
  step (ρ > 0.75 at every early step but one, seed 44's step 4 at ρ = 0.34, which holds λ
  for a step); no step is rejected. It reaches its floor 1e-8 at step 72, 54 and 54. TR-GN's
  δ doubles from δ₀ = 0.2 on each boundary step, to 1.6 by step 4.
- **Both hold the first steps short and both release within a few steps.** G0's first three
  steps are 0.055–0.22 long, the size of δ₀, and leave the test metric at 0.95–0.99; its
  step grows to 0.5–0.66 at step 3 or 4 (λ ≈ 0.2–0.3, CG converging in 8–12 iterations),
  and the metric drops below 0.5 at that step (seed 42), one step later (seed 43) or two
  (seed 44). TR-GN's δ ramp releases one to three steps sooner (below 0.5 after step 2). The
  plateau of each, 3–5 steps for G0 (4–6 counted from the initial point) and 2–3 for TR-GN
  and LS-GN, is this ramp: H1's mechanism in both forms, as proposal §5 expected, and a few
  steps long in both code bases.

## H4's verdict

**Ruled out as the cause of Fig. 1's plateau.** A full-batch epoch is one step in both code
bases, so Fig. 1's plateaus of about 5 (LS-GN), 10 (TR-GN), 20 (L-BFGS) and 60 (LS-H)
epochs are as many steps, and no accounting shortens them. On the steps and seconds axes
neither code base shows a plateau that its epoch axis hides: every full-batch run here,
ours (seeds 42–44) and theirs (seeds 42–44 at two starts, and LS-H), leaves the zero
predictor's level within 0–6 steps and 0–8.3 s (ours about 10 s more with the first step, still 14–19 s). What H4
does describe is the comparison with REF: on the epoch axis
REF's 50 steps an epoch put it ahead at once, on the step axis it needs 19–58× the steps of
a Gauss–Newton solver to reach 1e-2, and in seconds the second-order solvers lead from 1e-3
on. That is a fact about Fig. 1's axes, not a cause of the stall.

For the P2 gate: H4 ruled out; H1's ramp (and our λ ramp) contributes a 2–6-step plateau
in both code bases, its ablation CP2.2's; the stall Fig. 1 shows remains unreproduced from
either start at any of seeds 42–44 (CP1.1, CP1.3, CP2.1), so H7 (CP2.5) carries it; H6's
verdict is CP2.1's.
