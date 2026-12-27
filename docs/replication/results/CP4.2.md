# CP4.2 Navier–Stokes in their code: results

*All four solvers in, 2026-12-14. REF to 500 epochs and L-BFGS to 24 h were cancelled
2026-12-11 by the author, so REF and L-BFGS rest on CP4.2a's runs. Every verdict signed off
by the author (LS-GN 2026-12-11; TR-GN, REF and L-BFGS 2026-12-14).*

Runs on the VM (2× A100 80GB PCIe, f64), by the orchestrator, from `replication/cp4-1` at
`ca6bd40` (CP4.1's driver, `tools/petscml/navier_stokes_fno.py` through
`vm_navier_stokes_probe.sh`; PETScML `a253a8bf`, `pasc.py`'s options), seed 42, PyTorch's
default initialisation (initial test metric 0.5666 in every run), the N1200 file. Run
directories and logs on the Mac in `~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/`
(`runs-cp4-2/`). Plan: `docs/replication/tasks/CP4.2b.md`; the first runs and their cost:
`results/CP4.2a.md`. Fig. 3's values are from its vector paths (the plan's "Fig. 3, re-read",
and the script below). Steps are counted from 1 (`steps.csv`'s `step` column counts from 0);
a step is compared with an epoch (H4).

## The runs

| Run | Steps | Time | Test metric: last (best) | Fig. 3 at the same epoch | Legend | State |
|---|---|---|---|---|---|---|
| REF, batch 10 | 50 epochs | 2,192 s | 0.0284 (best, still falling) | 0.0228 | 9.9e-3 (epoch 500) | CP4.2a's run; to 500 epochs cancelled |
| L-BFGS, chunk 50 | 60 | 2,078 s | 0.1973 (best) | 0.2997 | 5.5e-3 (epoch 5,000) | CP4.2a's run; to 24 h cancelled |
| LS-GN, chunk 20 | 11, stopped at D5's 24 h in step 12 | 56,375 s (15.7 h, `costs.json`; the steps' own 56,315 s) | 0.2466 (best) | 0.2711 | 6.9e-3 (best, epoch 143; 7.6e-3 at the curve's end, epoch 190) | done (the cap) |
| TR-GN δ₀ 0.2, chunk 20 | 25 (19 within 24 h) | 187,877 s (52.2 h, `costs.json`; past D5's 24 h by the author's choice) | 0.0567 (best); 0.1309 at step 19, the last within 24 h | 0.2445; 0.4139 at epoch 19 | 4.5e-3 (epoch 145) | done (25 steps, `EXIT 0`) |

LS-GN was stopped by the orchestrator at the cap, on the author's word (Friday 10:10, during
step 12); its log's `FAILED ls-gn`, `EXIT 1` and PETSc's signal 15 come from that stop. Its
peak device memory was 73,970 MiB (`nvidia-smi`, GPU 0). TR-GN ran all 25 steps on GPU 1
(the author, 2026-12-10), ending Saturday 00:03, peak 65,553 MiB (`nvidia-smi`, GPU 1).

## Against Fig. 3, epoch by epoch

| Solver | Epoch | Ours | Fig. 3 | Ours / Fig. 3 |
|---|---|---|---|---|
| REF | 10 | 0.0609 | 0.0546 | 1.12 |
| REF | 25 | 0.0396 | 0.0330 | 1.20 |
| REF | 50 | 0.0284 | 0.0228 | 1.25 |
| L-BFGS | 16 | 0.4861 | 0.5582 | 0.87 |
| L-BFGS | 30 | 0.2996 | 0.4960 | 0.60 |
| L-BFGS | 60 | 0.1973 | 0.2997 | 0.66 |
| LS-GN | 6 | 0.4683 | 0.4317 | 1.08 |
| LS-GN | 7 | 0.4611 | 0.3464 | 1.33 |
| LS-GN | 8 | 0.3914 | 0.3293 | 1.19 |
| LS-GN | 10 | 0.2715 | 0.3002 | 0.90 |
| LS-GN | 11 | 0.2466 | 0.2711 | 0.91 |
| TR-GN | 6 | 0.4852 | 0.5625 | 0.86 |
| TR-GN | 14 | 0.2191 | 0.4942 | 0.44 |
| TR-GN | 19 | 0.1309 | 0.4139 | 0.32 |
| TR-GN | 25 | 0.0567 | 0.2445 | 0.23 |

REF is ahead of Fig. 3 at epochs 1–3 (0.96–0.99) and behind from epoch 4, by 5–24 % (37 % at epoch 38 alone); 1.24 at epoch 50 (ratios at every epoch from the script below with our `steps.csv`). L-BFGS is ahead from its
plateau's end: our step 30 (0.2996) is Fig. 3's epoch 60 (0.2997), the 14 epochs its longer
plateau costs, kept. LS-GN tracks Fig. 3 within 20 % at every step but step 7 (1.33), where its stall at 0.46 (steps 6–7) lasts a step longer. TR-GN matches Fig. 3 for three
steps (1.00), then pulls ahead: 0.86 at step 6, 0.44 at 14, 0.23 at 25, the gap growing
from step 4 at every step but step 20 (0.32 to 0.33) (ratios at every step from the same script).

## The plateau statistic (D5)

Every curve starts at 0.567–0.568, below D5's 1.1, so D5's plateau runs from the start to
the first step below 0.5; "at the top" counts the steps at or above 0.56.

| Solver | Ours: at the top | Fig. 3 | Ours: first below 0.5 (D5) | Fig. 3 |
|---|---|---|---|---|
| REF | 0 epochs | 0 | epoch 1 | 1 |
| L-BFGS | 8 | 15 | step 16 | 30 |
| LS-GN | 4 (0.5661, 0.5628, 0.5615, 0.5602) | 4 | step 6 (0.4683; step 5 0.5334) | 6 (epoch 5 0.504) |
| TR-GN δ₀ 0.2 | 3 (0.5657, 0.5652, 0.5627) | 7 | step 6 (0.4852; step 5 0.5181) | 14 |

LS-GN's plateau is Fig. 3's exactly: four steps at the top, below 0.5 at step 6. L-BFGS's is
half of Fig. 3's (CP4.2a's run, one seed), and so is TR-GN's (3 and 6 against 7 and 14).

H1 in TR-GN's `petsc_info.log.0`: the first four steps end on the trust region's boundary
(the step's norm equals δ: 0.2, 0.4, 0.8, 1.6, δ doubling after each, ρ 0.96–1.87), and the
fifth's first try at δ 3.2 is rejected (ρ −35.5) and retried at 0.8. So the steps at the top
are the radius's ramp from δ₀ 0.2, as on Burgers (P2's H1); δ₀ 10 (CP4.2a) shortened the
plateau by one step only.

## D3

Every row is signed off (the author: LS-GN 2026-12-11, the others 2026-12-14). "Not
reproduced" for a plateau means shorter than Fig. 3's, though one is visible (D3 asks for a
visible plateau; Fig. 3's length is the measure here, as on Burgers).

| Solver | Best | Legend | Ratio | Accuracy | Plateau |
|---|---|---|---|---|---|
| REF | 0.0284 at epoch 50 | 9.9e-3 | 2.9× | open, not judged (stopped at epoch 50 of 500, by choice) | none, as Fig. 3 |
| L-BFGS | 0.1973 at step 60 | 5.5e-3 | 36× | open, not judged (stopped at step 60 of about 2,900 in 24 h, by choice; Fig. 3 at epoch 2,900: 0.0072) | not reproduced: 16 steps, Fig. 3's 30 |
| LS-GN | 0.2466 at step 11 | 6.9e-3 | 36× | not reached within the cap (Fig. 3 at epoch 11: 0.2711) | reproduced: 6 steps, as Fig. 3 |
| TR-GN | 0.1309 at step 19 (24 h); 0.0567 at step 25 (52 h) | 4.5e-3 | 29×; 12.6× | not reached within the cap (Fig. 3 at epoch 19: 0.4139) | not reproduced: 6 steps, Fig. 3's 14 |

LS-GN's verdict, signed off 2026-12-11 (the author): "accuracy not reached within the cap
(0.2466 at step 11, Fig. 3 0.2711 at epoch 11); plateau reproduced (4 steps at the top and
below 0.5 at step 6, as Fig. 3)". REF's and L-BFGS's accuracy is left open: their longer runs were cancelled (the author,
2026-12-11), and CP4.2a's runs stopped by choice far short of Fig. 3's ends and of D5's cap,
so neither "reproduced" nor "not reached within the cap" applies. Their curves against Fig. 3
(above) are the evidence there is. TR-GN's, REF's and L-BFGS's verdicts, signed off 2026-12-14
(the author) as worded in the plan's answered Q5–Q6 and in the roadmap's D3 row.

## LS-GN's cost

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CG iterations | 1 | 2 | 2 | 3 | 4 | 2 | 2 | 36 | 7 | 5 | 100 (`ksp_max_it`) |
| Line-search α | 1 | 0.5 | 1 | 0.25 | 1 | 1 | 1 | 0.5 | 1 | 1 | 0.5 |
| Seconds | 701 | 1,036 | 1,011 | 1,323 | 1,653 | 1,010 | 1,008 | 11,486 | 2,609 | 1,968 | 32,510 |
| Test metric | 0.5661 | 0.5628 | 0.5615 | 0.5602 | 0.5334 | 0.4683 | 0.4611 | 0.3914 | 0.2982 | 0.2715 | 0.2466 |

A step costs 344 s plus 320 s a CG iteration (least squares over the 11 steps; TR-GN δ₀ 10's
was 612 + 282). CG stopped at its relative tolerance until step 11, which hit `ksp_max_it`
100 (`CONVERGED_ITS`) and took 9.0 h; step 12 had run about 8 h when the cap stopped it. So
D5's cap binds LS-GN at step 11 of Fig. 3's 190, as CP4.2a's cost projected for TR-GN.

## TR-GN's cost

A step costs 1,122 s plus 346 s a CG iteration (least squares over the 25 steps; the
intercept is raised by step 24, whose rejected try at δ 10 (80 CG iterations, ρ −1.07) and
its retry at δ 2.5 cost 221 oracle calls together). CG grew from
1–2 iterations at the top (1–4 over D5's plateau) to 33–71 in steps 18–22 (13–34 in
steps 23–25); the seconds per oracle call from 75 (step 1)
to 147–160 (steps 16–25). Step 25 (Friday 20:47 to Saturday 00:03) ran after the 3D run on
GPU 0 had ended (about 16:30, by the orchestrator's times), at 155 s a call: so a TR-GN oracle
call does not return to CP4.1's 80 s when alone; its cost grows with the step, not with the
sharing.

## The plots

`replication_plots` on the five runs (test metric on PETScML's four axes: epochs, steps,
oracle calls, seconds; and the training loss). The PNGs are not committed (`*.png` is
ignored); they are beside the runs, in `~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/plots/`
(`cp4-2_test.png`, `cp4-2_loss.png`, and the table `cp4-2.md`, copied there from `target/`
after the command below). Its table:

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| REF | 100 | 44.7 | 2.838e-2 | 2.838e-2 | 50 | 5000 | 150 | 10002 / 5001 | 2191.6 | 24014 MiB |
| TR-GN | 6 | 9006.5 | 5.674e-2 | 5.674e-2 | 25 | 25 | 1305 | 1277 / 626 | 187876.7 | 32138 MiB |
| LS-GN | 6 | 6767.5 | 2.466e-1 | 2.466e-1 | 11 | 11 | 401 | 389 / 187 | 56375.2 | – |
| L-BFGS | 16 | 589.2 | 1.973e-1 | 1.973e-1 | 60 | 60 | 262 | 201 / 61 | 2078.4 | 39985 MiB |
| TR-GN-delta0-10 | 5 | 5957.7 | 1.264e-1 | 1.264e-1 | 14 | 14 | 420 | 404 / 195 | 50427.7 | – |

Its plateau counts optimiser steps (REF's 100 is its first epoch of 100 steps); its peak
memory is the driver's own record (`costs.json`), not `nvidia-smi`'s device total quoted
above. On the epoch axis, TR-GN and LS-GN fall together and TR-GN δ₀ 10 earlier; L-BFGS
falls last; REF is below all from its first epoch. On the seconds axis L-BFGS reaches 0.2 in about
a twenty-eighth of TR-GN's time (1,777 s against 49,241 s), and REF any metric the Gauss–Newton runs reach in under a hundredth.

**Runtime figure** (CP5.10, 2026-12-27): `cp4-2_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/2d_ns_petscml_four_solvers/plots/`. Wall clock across the two code bases is each code's
time to a result, not a controlled comparison of the methods: libraries, precision and solver
internals differ (proposal §4).

```sh
R=~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/runs-cp4-2
cargo run --release --example replication_plots -- target/cp4-2.md \
  REF=$R/navier_stokes_petscml_ref_seed42_1796837303 \
  TR-GN=$R/navier_stokes_petscml_tr-gn_chunk20_seed42_1796846080 \
  LS-GN=$R/navier_stokes_petscml_ls-gn_chunk20_seed42_1796896930 \
  L-BFGS=$R/navier_stokes_petscml_l-bfgs_seed42_1796835061 \
  TR-GN-delta0-10=$R/navier_stokes_petscml_tr-gn_snes_tr_delta0-10_chunk20_seed42_1796839540
```

## The script

`fig3_at.py`, beside `fig3_read.py` (quoted in the plan), run with `uv run --with pymupdf
python fig3_at.py <the paper's PDF>`:

```python
"""Fig. 3 panel B's value at given epochs, from fig3_read.py's curves() and at()."""
import sys
sys.argv, pdf = sys.argv[:1], sys.argv[1]
src = open(__file__.replace("fig3_at.py", "fig3_read.py")).read().split("\nfor name, pts")[0]
exec(src)
EP = {"REF": [10, 25, 50], "L-BFGS": [16, 30, 60, 2900], "LS-GN": [6, 7, 8, 10, 11], "TR-GN": [6, 14, 19, 25]}
for name, pts in sorted(curves(pdf)):
    print(name, {k: round(at(pts, k), 4) for k in EP[name]})
```

Its output (2026-12-14):

```
L-BFGS {16: 0.5582, 30: 0.496, 60: 0.2997, 2900: 0.0072}
LS-GN {6: 0.4317, 7: 0.3464, 8: 0.3293, 10: 0.3002, 11: 0.2711}
REF {10: 0.0546, 25: 0.033, 50: 0.0228}
TR-GN {6: 0.5625, 14: 0.4942, 19: 0.4139, 25: 0.2445}
```

Our values are `steps.csv`'s `test_metric` (REF: the rows that end an epoch).
