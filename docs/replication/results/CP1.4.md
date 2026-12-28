# CP1.4 LS with the exact Hessian (LS-H): results

Runs of 2026-12-07 on the VM (A100 80GB PCIe, GPU 0, f64), at the author's go, from
`replication/cp1-4` at `f55f134`: `tools/petscml/burgers_fno.py --solver ls-h` through
PETScML `a253a8bf` and PETSc 3.25.6, seed 42, CP1.1's initialisation (SHA-256 `ee364c50…`,
initial test metric 1.026). `train_cfg.json`: `pasc.py`'s `ls` options (as LS-GN's),
`gauss_newton: false`, oracle rule "objective 1, gradient 2, exact Hessian product 4, x
B/N"; PETSc reported no unused options. GPU 1 ran CP1.3's jobs on the same host meanwhile,
so the seconds may be slightly perturbed. Run directories and logs in the main checkout's
`runs/1d_burgers_petscml_ls_exact_hessian/`. Plan: `docs/replication/tasks/CP1.4.md`.

- **Smoke** (5 steps): EXIT 0, 0.28 s a step after the first, 2,178 MiB.
- **Run** (650 steps, D5's cap): SNES −5 (the cap), EXIT 0; 1,812 s, 2.78 s a step,
  166,171 oracle calls (1,861 objective, 651 gradient, 40,752 exact products), peak
  2,183 MiB.

## The table

Made by `replication_plots` (reproduce below; plots beside the table, not committed), with
CP1.1's runs (L-BFGS: the 10⁴-step rerun). Plateau and seconds as in CP1.1: from the initial
point as step 0, the first step's JIT compilation included.

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| REF | 50 | 2.4 | 8.320e-4 | 8.994e-4 | 500 | 25000 | 1500 | 50002 / 25001 | 781.9 | 698 MiB |
| TR-GN | 3 | 2.4 | 3.577e-5 | 3.589e-5 | 500 | 500 | 88636 | 88134 / 43817 | 1411.2 | 1299 MiB |
| LS-GN | 2 | 2.3 | 5.034e-5 | 5.035e-5 | 500 | 500 | 79877 | 79376 / 39429 | 1346.6 | 1300 MiB |
| L-BFGS | 4 | 1.3 | 7.109e-5 | 7.123e-5 | 10000 | 10000 | 40394 | 30393 / 10001 | 623.4 | 1127 MiB |
| LS-H | 6 | 4.3 | 1.319e-4 | 1.322e-4 | 650 | 650 | 166171 | 84016 / 82155 | 1812.1 | 2183 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp1-4_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_ls_exact_hessian/plots/`. Wall clock across the two code bases is each
code's time to a result, not a controlled comparison of the methods: libraries, precision and
solver internals differ (proposal §4).

## D3's verdict

Theirs (Fig. 1's legend, the plan): LS test metric 1.2e-4, loss 2.8e-10; the curve flat at
about 1.0 from epoch ~3 to ~40–50.

| Solver | Best test, ours / theirs | Within a factor 2 | Loss, ours / theirs | Plateau visible | D3 |
| --- | --- | --- | --- | --- | --- |
| LS-H | 1.319e-4 / 1.2e-4 = 1.10 | yes (≤ 2.4e-4 from epoch 295) | 4.1e-11 / 2.8e-10 | **no** (a 4-epoch stall at 0.82, below) | best metric met; plateau missed |

**D3, signed off 2026-12-07 (the author):** accuracy reproduced; plateau not reproduced
from our initialisation (best 1.32e-4 against 1.2e-4; plateau 6 steps against ~40–50), as
CP1.1's four. The best test metric is at step 620 (of 650), the final 1.322e-4; the
train loss ends 7× below theirs.

## The curve

Test metric after each epoch (an epoch is one SNES iteration, CP1.1), beside LS-GN's:

| Epoch | 0 (initial) | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 20 | 50 | 100 | 200 | 400 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LS-H | 1.026 | 0.819 | 0.819 | 0.819 | 0.819 | 0.588 | 0.364 | 0.191 | 0.051 | 0.017 | 4.8e-3 | 7.7e-4 | 1.5e-4 |
| LS-GN | 1.026 | 0.654 | 0.479 | 0.419 | 0.241 | 0.129 | 0.084 | 0.039 | 0.010 | 1.0e-3 | 1.8e-4 | 6.8e-5 | 5.0e-5 |

Where the best test metric first falls below 1e-2, 1e-3 and D3's 2.4e-4 (epoch, oracle
calls, seconds): LS-H 68, 3,466, 34 s; 188, 14,630, 154 s; 295, 34,112, 369 s (LS-GN: 21,
734, 14 s; 51, 2,923, 52 s; 1e-4 at 142). With the exact product LS is slower per epoch
than with Gauss–Newton's, as in Fig. 1 (cyan ends later than LS-GN), and costs about 2× the
oracle calls per epoch late in the run (385 against 198 over the last 100: CG at its cap of
100 in most steps, 94 iterations on average, and a product weighing 4 against 2).

**The stall at epochs 1–4 is the line search's, not a plateau.** After the first step
(test 0.819, ‖ŷ‖ / ‖y‖ 0.28) three iterations change nothing: CG stops after one iteration
(`CONVERGED_RTOL`, relative residual 0.61 against Eisenstat–Walker's loose ν of 0.72 and
0.8), and the backtracking line search halves the step about 40 times (42 objective
evaluations each) to α ≈ 9e-13, step norm 1.8e-12, with the loss up by 1.7e-12 each time
(rounding); the gradient norm stays 2.078. SNES accepts these steps instead of stopping. At
epoch 4 ν is down to 0.4, CG takes two iterations and stops on negative curvature, and the
line search accepts α = 0.25: the metric falls to 0.59, below 0.5 at epoch 6. So D5's
statistic is 6 steps (4.3 s), longer than LS-GN's 2 and still far from Fig. 1's ~40–50
epochs at 1.0. Why that one-iteration direction is not a descent direction was not checked
(the LMVM preconditioner's update after a first step through an indefinite Hessian is one
candidate; CP2.2, H2's ablations, has a line for it).

**Oracle calls against Fig. 1.** The plan read the cyan curve's end at about 7 × 10⁴ oracle
calls (panel D) and 600–630 epochs; ours has 1.46 × 10⁵ at epoch 600. CP1.1's LS-GN shows a
similar excess (79,877 at 500 against about 5 × 10⁴ read from panel C). Our CG runs to its cap
of 100 in most late steps; theirs may stop earlier (PETSc 3.21 against 3.25.6, or the
reading of a log axis). Recorded, not pursued here.

## Reproduce

```sh
cargo run --release --example replication_plots -- target/cp1-4.md \
  REF=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ref_seed42_1796381174 \
  TR-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_tr-gn_seed42_1796378185 \
  LS-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ls-gn_seed42_1796379624 \
  L-BFGS=runs/1d_burgers_petscml_four_solvers/burgers_petscml_l-bfgs_seed42_1796638685 \
  LS-H=runs/1d_burgers_petscml_ls_exact_hessian/runs/burgers_petscml_ls-h_seed42_1796639330
```
(the main checkout's `runs/`; the logs `cp1-4.log` and `cp1-4-smoke.log` in `runs/1d_burgers_petscml_ls_exact_hessian/`,
the smoke's run directory in `runs-smoke/`).
