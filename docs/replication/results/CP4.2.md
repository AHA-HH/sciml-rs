# CP4.2 Navier–Stokes in their code: results

*Draft, 2026-12-11: REF, L-BFGS and LS-GN written up; TR-GN at δ₀ 0.2 pending (running to
its 25 steps); REF to 500 epochs and L-BFGS to 24 h cancelled 2026-12-11 by the author.*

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
| TR-GN δ₀ 0.2, chunk 20 | 25 (running) | | | | 4.5e-3 (epoch 145) | pending |

LS-GN was stopped by the orchestrator at the cap, on the author's word (Friday 10:10, during
step 12); its log's `FAILED ls-gn`, `EXIT 1` and PETSc's signal 15 come from that stop. Its
peak device memory was 73,970 MiB (`nvidia-smi`, GPU 0).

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

REF is ahead of Fig. 3 at epochs 1–3 (0.96–0.99) and behind from epoch 4, by 5–24 % (37 % at epoch 38 alone); 1.24 at epoch 50 (ratios at every epoch from the script below with our `steps.csv`). L-BFGS is ahead from its
plateau's end: our step 30 (0.2996) is Fig. 3's epoch 60 (0.2997), the 14 epochs its longer
plateau costs, kept. LS-GN tracks Fig. 3 within 20 % at every step but step 7 (1.33), where its stall at 0.46 (steps 6–7) lasts a step longer.

## The plateau statistic (D5)

Every curve starts at 0.567–0.568, below D5's 1.1, so D5's plateau runs from the start to
the first step below 0.5; "at the top" counts the steps at or above 0.56.

| Solver | Ours: at the top | Fig. 3 | Ours: first below 0.5 (D5) | Fig. 3 |
|---|---|---|---|---|
| REF | 0 epochs | 0 | epoch 1 | 1 |
| L-BFGS | 8 | 15 | step 16 | 30 |
| LS-GN | 4 (0.5661, 0.5628, 0.5615, 0.5602) | 4 | step 6 (0.4683; step 5 0.5334) | 6 (epoch 5 0.504) |
| TR-GN δ₀ 0.2 | pending (3 in the partial copy) | 7 | pending (step 6 in the partial copy) | 14 |

LS-GN's plateau is Fig. 3's exactly: four steps at the top, below 0.5 at step 6. L-BFGS's is
half of Fig. 3's (CP4.2a's run, one seed).

## D3

| Solver | Best | Legend | Ratio | Accuracy | Plateau |
|---|---|---|---|---|---|
| REF | 0.0284 at epoch 50 | 9.9e-3 | 2.9× | open, not judged (stopped at epoch 50 of 500, by choice) | none, as Fig. 3 |
| L-BFGS | 0.1973 at step 60 | 5.5e-3 | 36× | open, not judged (stopped at step 60 of about 2,900 in 24 h, by choice; Fig. 3 at epoch 2,900: 0.0072) | 16 steps, Fig. 3's 30 |
| LS-GN | 0.2466 at step 11 | 6.9e-3 | 36× | not reached within the cap (Fig. 3 at epoch 11: 0.2711) | reproduced: 6 steps, as Fig. 3 |
| TR-GN | pending | 4.5e-3 | | not reached within the cap (expected, signed off) | pending |

LS-GN's verdict, signed off 2026-12-11 (the author): "accuracy not reached within the cap
(0.2466 at step 11, Fig. 3 0.2711 at epoch 11); plateau reproduced (4 steps at the top and
below 0.5 at step 6, as Fig. 3)". REF's and L-BFGS's accuracy is left open: their longer runs were cancelled (the author,
2026-12-11), and CP4.2a's runs stopped by choice far short of Fig. 3's ends and of D5's cap,
so neither "reproduced" nor "not reached within the cap" applies. Their curves against Fig. 3
(above) are the evidence there is. TR-GN's waits for its run.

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

## The script

`fig3_at.py`, beside `fig3_read.py` (quoted in the plan), run with `uv run --with pymupdf
python fig3_at.py <the paper's PDF>`:

```python
"""Fig. 3 panel B's value at given epochs, from fig3_read.py's curves() and at()."""
import sys
sys.argv, pdf = sys.argv[:1], sys.argv[1]
src = open(__file__.replace("fig3_at.py", "fig3_read.py")).read().split("\nfor name, pts")[0]
exec(src)
EP = {"REF": [10, 25, 50], "L-BFGS": [16, 30, 60, 2900], "LS-GN": [6, 7, 8, 10, 11], "TR-GN": [14, 22]}
for name, pts in sorted(curves(pdf)):
    print(name, {k: round(at(pts, k), 4) for k in EP[name]})
```

Its output (2026-12-11):

```
L-BFGS {16: 0.5582, 30: 0.496, 60: 0.2997, 2900: 0.0072}
LS-GN {6: 0.4317, 7: 0.3464, 8: 0.3293, 10: 0.3002, 11: 0.2711}
REF {10: 0.0546, 25: 0.033, 50: 0.0228}
TR-GN {14: 0.4942, 22: 0.2771}
```

Our values are `steps.csv`'s `test_metric` (REF: the rows that end an epoch).
