# CP4.2a The first Navier–Stokes runs: results

Runs of 2026-12-09 and 2026-12-10 on the VM (2× A100 80GB PCIe, f64), at the author's go, by
the orchestrator, from `replication/cp4-1` at `ca6bd40` (CP4.1's driver,
`tools/petscml/navier_stokes_fno.py` through `vm_navier_stokes_probe.sh`; PETScML `a253a8bf`,
`pasc.py`'s options), seed 42, PyTorch's default initialisation (the same start in every run:
initial test metric 0.5666, `train_cfg.json`'s `initial`), the N1200 file (CP4.1). Logs and run directories
on the Mac in `~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/`. Plan: `docs/replication/tasks/CP4.2.md`.
Both GPUs ran at once, so the seconds share the host.

TR-GN at δ₀ 0.2 (25 steps, GPU 1) and LS-GN (20 steps, GPU 0), still running, belong to
CP4.2b (the author, 2026-12-10): their rows below say so, and the TR-GN δ₀ 0.2 figures quoted
come from the orchestrator's message of 2026-12-10, not from the run files.

## The runs

| Run | GPU | Steps | Time | s a step | Oracle calls | Peak (`nvidia-smi`) | Test metric: initial → last (best) |
|---|---|---|---|---|---|---|---|
| REF, batch 10 | 0 | 50 epochs (5,000 steps) | 2,192 s | 0.37 (44 s an epoch) | 150 | 33,785 MiB | 0.2296 after epoch 1 → 0.0284 (best, epoch 50, still falling) |
| L-BFGS, chunk 50 | 0 | 60 (the cap set) | 2,078 s (steps 1,807 s, the rest evaluation) | 30.1 | 262 | 53,237 MiB | 0.5666 → 0.1973 (best, step 60) |
| TR-GN δ₀ 10, chunk 20 | 0 | 14 (stopped) | 50,428 s (14.0 h) | 3,767 | 420 | 71,600 MiB | 0.5666 → 0.1264 (best, step 14) |
| TR-GN δ₀ 0.2, chunk 20 | 1 | 25 (running; CP4.2b) | | | | | 0.1848 at step 16 (orchestrator) |
| LS-GN, chunk 20 | 0 | 20 (running; CP4.2b) | | | | | |

The δ₀ 10 run was stopped by the orchestrator after 14 steps, on the author's go, to free GPU
0 for LS-GN; its log's `FAILED tr-gn`, `EXIT 1` and PETSc error 101 come from that stop.

## The plateau statistic (D5) and Fig. 3

*Corrected 2026-12-10 (CP4.2b's plan, "Fig. 3, re-read"): this section first used CP4.1's
reading of Fig. 3 (at the top 1, 5, 1, 6 epochs for REF, TR-GN, LS-GN, L-BFGS; below 0.5 at
2, 15, 6, 30), which took x for the epoch (it is epoch + 1) and 0.56 for a clipped top edge
(the curves start inside the panel, at 0.568). Its conclusion that L-BFGS's time at the top
agrees with Fig. 3 was wrong; the numbers below are the re-read ones.*

Every run starts at test metric 0.5666, below D5's 1.1, so D5's plateau runs from step 0 to the
first step below 0.5. Fig. 3's curves start at 0.568, also below 1.1, so its plateau is read
the same way; "at the top" counts the steps (epochs) at or above 0.56.

| Solver | Ours: first below 0.5 (D5 plateau) | Ours: steps at the top (≥ 0.56) | Fig. 3: first below 0.5 | Fig. 3: epochs at the top |
|---|---|---|---|---|
| REF | epoch 1 (< 1 epoch) | 0 epochs | 1 | 0 |
| L-BFGS | step 16 (15 steps), 0.4861 | 8 | 30 | 15 |
| TR-GN δ₀ 0.2 | step 6 (5 steps; orchestrator) | CP4.2b | 14 | 7 |
| TR-GN δ₀ 10 | step 5 (4 steps), 0.4853 | 2 (0.56023, 0.56000) | – | – |
| LS-GN | CP4.2b | CP4.2b | 6 | 4 |

So on Navier–Stokes, unlike Burgers, L-BFGS sits at the top, but for 8 steps against Fig. 3's
15 epochs. TR-GN's time at the top is measured only at δ₀ 10 (2 steps, against Fig. 3's 7 at
δ₀ 0.2); δ₀ 0.2's is CP4.2b's, from its files. Ours fall below 0.5 about twice as soon as
Fig. 3's curves: L-BFGS at step 16 against epoch 30, TR-GN at step 5 (δ₀ 10; 6 at δ₀ 0.2 by
the orchestrator's figure) against 14.

## H4: epoch accounting

H4 (proposal §5): a full-batch step is one epoch, so a plateau of N epochs is N steps. Fig. 3's
x-axis is epochs. Two readings of a full-batch solver's epoch, compared like with like:
- **A step is an epoch** (H4). Time at the top: L-BFGS 8 steps against 15 epochs; TR-GN not
  yet comparable (δ₀ 10's 2 steps against Fig. 3's δ₀ 0.2 at 7; δ₀ 0.2's count is CP4.2b's).
  First below 0.5: L-BFGS step 16 against epoch 30; TR-GN step 5 at δ₀ 10 (6 at δ₀ 0.2, the
  orchestrator's figure) against 14. So under H4 L-BFGS stays at the top about half as long
  as in Fig. 3, and both solvers fall below 0.5 about 2–3× sooner.
- **An oracle call is an epoch** (each call one full pass over the 1,000 samples). First below
  0.5: L-BFGS after 84 calls against 30; TR-GN after 68 calls at δ₀ 10 (δ₀ 0.2's in CP4.2b)
  against 14. Further from Fig. 3 than the step reading, not closer.

So H4 does not explain the gap: with a step as an epoch Fig. 3's plateau is about twice ours
(L-BFGS 15 against 8 at the top); counting oracle calls overshoots it. TR-GN's comparison is
CP4.2b's (δ₀ 0.2's files).

## H1: the trust region's initial radius (TR-GN δ₀ 10)

H1 (proposal §5): δ₀ = 0.2 caps ‖s‖ and δ only doubles after very good steps, so the plateau
lasts about log₂(δ needed / 0.2) steps. `pasc.py`'s `snes_tr_deltaM` is 10, so δ₀ 10 starts at
the cap. From `petsc_info.log.0`:

| Step | δ tried | ‖s‖ | ρ | Outcome | Test after |
|---|---|---|---|---|---|
| 1 | 10 | 10 (boundary) | 0.624 | accepted, δ kept | 0.5602 |
| 2 | 10 | 5.67 (inside) | −4.72 | rejected, δ → 2.5 | |
| 2 | 2.5 | 2.5 | 0.163 | accepted, δ → 0.625 | 0.5600 |
| 3 | 0.625 | 0.625 | 0.875 | accepted, δ → 1.25 | 0.5374 |
| 4 | 1.25 | 1.25 | 1.23 | accepted, δ → 2.5 | 0.5220 |
| 5 | 2.5 | 0.795 | 1.03 | accepted | 0.4853 |

Against δ₀ 0.2 (below 0.5 at step 6, the orchestrator's figure; its `petsc_info` in CP4.2b),
δ₀ 10 shortens D5's plateau by one step (4 against 5). The first step at δ = 10, 50× longer
than δ₀ 0.2's, barely moves the test metric (0.5666 → 0.5602); the next trial, CG's solve
inside the region (‖s‖ 5.67), raises φ (ρ −4.72), and the retry at δ 2.5 is poor (ρ 0.16),
so δ falls to 0.625 by step 3. From there steps 3–4 show H1's own signature (proposal §5:
‖s‖ = δ, ρ > 0.75, δ doubling: 0.625 and 1.25, ρ 0.875 and 1.23).

What this shows: long steps from the start are bad (ρ −4.72 at ‖s‖ 5.67, 0.16 at 2.5), so a
large δ₀ cannot skip the ramp, and the ramp from 0.625 then runs as H1 describes. It does not
show whether the Gauss–Newton model is poor at small radii as well (H5): the steps at δ ≤ 1.25
have ρ near 1. CP4.2b's curvature measurement (H5 on Navier–Stokes) is the test. Whether δ₀
0.2's ramp is the same as this one's from step 3 is CP4.2b's, from its `petsc_info`.
(The orchestrator's summary "ρ 0.16 at δ 10" is corrected here: ρ 0.16 is at δ 2.5, after the
rejection at 10.)

## Cost

Measured per step (TR-GN δ₀ 10, GPU 0, both GPUs busy):

| Step | 1 | 3 | 5 | 6 | 7 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CG iterations | 3 | 1 | 2 | 7 | 9 | 9 | 14 | 18 | 18 | 29 | 34 |
| Seconds | 1,395 | 858 | 1,130 | 2,496 | 3,042 | 3,042 | 4,408 | 5,501 | 5,501 | 8,506 | 10,804 |

A least-squares line through the 14 steps gives 612 s + 282 s a CG iteration (a step makes
about 8 + 2 × CG oracle calls). CG grew from 1–3 iterations to 34 in 14 steps, and a step from
15 min to 3.0 h. The line hides a second growth: the time per oracle call rose from 82–89 s
(steps 1–4) to 142 s (step 14), as Gauss–Newton products, dearer than objective calls, make a
larger share of a step.
CP4.1's projection (52 h for TR-GN's 150 steps, no growth) is far too low: at step 14's cost
alone 150 steps take 19 days. D5's 24 h ends a TR-GN run near step 16–17 (the δ₀ 10 run spent
14.0 h on 14 steps; three more at step 14's 3.0 h reach 23.0 h, fewer as CG grows), and LS-GN's likewise if its CG grows the same way. L-BFGS (no CG) stays at
30 s a step: 24 h is about 2,900 steps of Fig. 3's 5,000. REF's 500 epochs take 6.1 h.

CP4.1's open check, whether a TR-GN oracle call stays near 80 s alone: not settled, since GPU
1's TR-GN ran throughout this run; the cheapest steps here (CG 1, 10 calls, 858 s) match the
probe's 86 s a call, and the rise to 142 s a call above comes from the mix of calls, so a
call's cost alone is not the measure: a Gauss–Newton product's is.

## D3

Not judged here (CP4.2b, at D5's 24 h cap, signed off 2026-12-10): no run reaches its legend's metric (REF 9.9e-3, TR-GN 4.5e-3,
LS-GN 6.9e-3, L-BFGS 5.5e-3) yet. The plateau half of D3 is above: visible for L-BFGS at the top
edge (8 steps against Fig. 3's 15, corrected 2026-12-10); TR-GN's (δ₀ 0.2) and LS-GN's are CP4.2b's.

## How the numbers were computed

The trust-region table from `petsc_info.log.0`; Fig. 3's numbers from CP4.2b's plan (re-read 2026-12-10; CP4.1's plan at first); the rest
from each run directory by this script (`python3 cp4_2a_numbers.py ~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/runs-cp4-2`;
REF's rows are its epoch ends, so its calls and seconds there are not REF's totals, which are
`costs.json`'s):

```python
import csv, json, sys
from pathlib import Path

for d in sorted(Path(sys.argv[1]).glob('navier_stokes_petscml_*')):
    cfg = json.loads((d / 'train_cfg.json').read_text())
    rows = [r for r in csv.DictReader(open(d / 'steps.csv')) if r['test_metric']]  # REF: epoch ends
    test = [float(r['test_metric']) for r in rows]
    calls = [float(r['oracle_calls']) for r in rows]
    secs = [float(r['wall_time_s']) for r in rows]
    first = next((i for i, t in enumerate(test) if t < 0.5), None)
    print(d.name, 'initial', round(cfg['initial']['test_metric'], 5), 'rows', len(rows),
          'first<0.5 step', None if first is None else first + 1,
          'calls to it', None if first is None else sum(calls[: first + 1]),
          'steps>=0.56', sum(t >= 0.56 for t in test), 'calls', sum(calls),
          's', round(sum(secs)), 'last', round(test[-1], 4))
    if rows[0]['cg_iterations']:  # least squares: seconds = a + b * CG iterations
        x = [float(r['cg_iterations']) for r in rows]
        n, mx, my = len(x), sum(x) / len(x), sum(secs) / len(secs)
        b = sum((u - mx) * (v - my) for u, v in zip(x, secs)) / sum((u - mx) ** 2 for u in x)
        print('  fit: s = %.0f + %.0f * CG;  s per call: %s' % (my - b * mx, b,
              [round(s / c) for s, c in zip(secs, calls)]))
```

Its output, 2026-12-10:

```
navier_stokes_petscml_l-bfgs_seed42_1796835061 initial 0.56655 rows 60 first<0.5 step 16 calls to it 84.0 steps>=0.56 8 calls 262.0 s 1807 last 0.1973
navier_stokes_petscml_ref_seed42_1796837303 initial 0.56655 rows 50 first<0.5 step 1 calls to it 0.03 steps>=0.56 0 calls 1.5 s 18 last 0.0284
navier_stokes_petscml_tr-gn_snes_tr_delta0-10_chunk20_seed42_1796839540 initial 0.56655 rows 14 first<0.5 step 5 calls to it 68.0 steps>=0.56 2 calls 420.0 s 50362 last 0.1264
  fit: s = 612 + 282 * CG;  s per call: [82, 89, 86, 86, 94, 113, 117, 94, 117, 122, 125, 125, 129, 142]
```
