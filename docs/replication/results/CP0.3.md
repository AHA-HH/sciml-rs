# CP0.3: the plateau table and four-axis plots for CO1.3's seed-42 runs

Replication CP0.3, 2026-12-03. Optimisers CO1.3's A1 (AdamW, PETScML's REF setting) and G0
(our Gauss–Newton, full batch, μ = 0) on Burgers, seed 42, at the equal-time budget T
(`burgers_fno_1795787750`, `burgers_fno_gn_1795800440`) and at 6T
(`burgers_fno_1796220508`, `burgers_fno_gn_1796240931`); the VM, one A100, cuda, f32
(CO1.3's report). Made on the Mac from the run directories in `runs/1d_burgers_optimisers_adam_vs_gn/runs/` with:

```sh
cargo run --release --example replication_plots -- docs/replication/results/CP0.3.md \
  A1=runs/1d_burgers_optimisers_adam_vs_gn/runs/burgers_fno_1795787750 G0=runs/1d_burgers_optimisers_adam_vs_gn/runs/burgers_fno_gn_1795800440 \
  A1-6T=runs/1d_burgers_optimisers_adam_vs_gn/runs/burgers_fno_1796220508 G0-6T=runs/1d_burgers_optimisers_adam_vs_gn/runs/burgers_fno_gn_1796240931
```

(the command writes the table, and the plots `CP0.3_test.png`, `CP0.3_loss.png` and, since
CP5.10, `CP0.3_time.png` beside it, which are not committed (the author, 2026-12-03); this text was added around
the table).

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 0.0 | 7.066e-4 | 8.650e-4 | 500 | 25000 | 1000 | 25000 / 25000 | 1248.9 | 2804 MiB |
| G0 | 3 | 3.6 | 2.352e-4 | 2.352e-4 | 114 | 114 | 20322 | 30279 / 10173 | 1206.6 | 3298 MiB |
| A1-6T | 0 | 0.0 | 4.767e-4 | 7.172e-4 | 3000 | 150000 | 6000 | 150000 / 150000 | 6969.7 | 7642 MiB |
| G0-6T | 3 | 3.6 | 1.294e-4 | 1.294e-4 | 939 | 939 | 130100 | 193552 / 65144 | 7194.0 | 9350 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp0-3_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_optimisers_adam_vs_gn/plots/`. Wall clock across the two code bases is each
code's time to a result, not a controlled comparison of the methods: libraries, precision and
solver internals differ (proposal §4).

- **Plateau** (D5): steps and seconds from the first epoch with test metric ≤ 1.1 to the
  first below 0.5. G0 enters at its first step (0.996) and leaves at its fourth (0.453):
  **3 steps, 3.6 s**, as proposal §2.4 read from the log. A1 starts below 0.5 (0.083 after
  its first epoch of 50 updates): no plateau.
- **Oracle calls** by PETScML's rule as CO1.3 counted them (gradient and Gauss–Newton
  product 2, scaled by the batch fraction; objective evaluations not counted; CP2.4 adds them, the author,
  2026-12-03): A1 2 per epoch, 1,000 in 500 epochs as CO1.3; G0 seed 42 20,322 (CO1.3's mean over five seeds
  21,355).
- Best and final test metric agree with CO1.3's per-seed table (A1 8.65e-4 final, G0
  2.35e-4; at 6T 7.17e-4 and 1.29e-4).
- G0 and G0-6T take the same steps (same seed, same data): their curves coincide against
  epochs, steps and oracle calls, and differ against wall clock only by the first epoch
  (71 s against 11 s, the GPU's warm-up, which counts in the wall clock here as in
  `training_time_s`).
- Peak memory is CO1.3's whole-device sample, which CO1.3 found unreliable for the first
  runs of each GPU's stage; it is shown as recorded.
- The loss panel has only the G0 runs: our `metrics.csv` holds the MSE, not eq. 6, so an
  Adam run has no eq. 6 loss to draw; G0's is 2 Φ after each step.
