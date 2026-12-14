# CP4.2b Navier–Stokes in their code: to the caps

Started 2026-12-10 on `replication/cp4-2b`. Roadmap: "CP4.2b Navier–Stokes in their code: to
the caps" (P4). Proposal: §10; §2.1 (the Navier–Stokes column), §5 (H1–H7), §7 (P4), §12 (D3,
D5).

## Goal
Run PETScML's four solvers on Li et al.'s ν = 1e-3 Navier–Stokes case at the published
setting to D5's caps, and judge them by D3 and D5's plateau statistic against Fig. 3, with
P2's ablations that mattered and H5's curvature evidence.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
Roadmap: "The four solvers at the published setting, to the end of their curves in Fig. 3
(REF about 500 epochs, TR-GN about 150, LS-GN about 200, L-BFGS about 5 × 10³) or D5's 24 h,
and P2's ablations that mattered. *Done when:* `docs/replication/results/CP4.2.md` with D3's
verdicts and the plateau statistic." Caps signed off 2026-12-10 (the author): D5's 24 h for
every run; TR-GN's and LS-GN's D3 accuracy reads "not reached within the cap" with the metric
reached, the plateau judged in full. Also H5's evidence on Navier–Stokes (`curvature.py`
through PETScML's `Mat`, iterations 0–8 of TR-GN and LS-GN) and whether TR-GN's oracle call
stays near 80 s alone.

## Read first
`results/CP4.2a.md` (the first runs, the cost, H1 and H4); `tasks/CP4.1.md` (the driver, the
probe); `gates/P2.md` (which ablations mattered: H5, H1, H6); the section below, which
replaces CP4.1's reading of Fig. 3.

## Fig. 3, re-read (2026-12-10)
The orchestrator measured Fig. 3 panel B's pixels (2026-12-10) and found CP4.1's "epochs at
the top" too short. Re-read here from the PDF's vector paths (p. 14, panel B, PyMuPDF), which
give the curves' vertices exactly:

- **Axes.** x: the tick marks of 10⁰ and 10⁵ at 341.524 and 527.333 pt (one decade alone drifts
  by 1 epoch near 500 and 8 near 5,000); y: 10⁻² and 10⁻¹ at
  333.967 and 271.856 pt. Checked by the legends: the curves' last points read 9.9e-3 (REF),
  5.5e-3 (L-BFGS), 4.5e-3 (TR-GN), and LS-GN's minimum 6.9e-3, each its legend.
- **The epoch.** Every curve's vertices sit at x = 1, 2, 3, …, and all four share the first,
  0.5681 at x = 1: the initial metric. So x = epoch + 1 (a log axis cannot show epoch 0).
  CP4.1 read x as the epoch, which put REF's first value below 0.5 at "epoch 2" where it is
  REF's first epoch.
- **No clipping.** The panel's top edge is 0.724 (218.47 pt), and every curve starts inside
  it at 0.568. CP4.1 took 0.56 for a clipped top edge; it is the curves' starting level. Our
  runs start at 0.5666 (seed 42, PyTorch's default initialisation), 0.3 % from Fig. 3's.
- Between vertices (Matplotlib drops collinear ones) values are interpolated linearly in the
  plot's log-log coordinates, as drawn.

| Solver (legend) | Initial | Epochs at the top (≥ 0.56) | First < 0.5 | First < 0.1 | First < 0.02 | Last epoch |
| --- | --- | --- | --- | --- | --- | --- |
| REF (9.9e-3) | 0.568 | 0 | 1 (0.239) | 4 | 70 | 500 |
| TR-GN (4.5e-3) | 0.568 | 7 (1–7) | 14 (0.494) | 35 | 50 | 145 |
| LS-GN (6.9e-3) | 0.568 | 4 (1–4) | 6 (0.432; epoch 5 0.504) | 24 | 40 | 190 |
| L-BFGS (5.5e-3) | 0.568 | 15 (1–15) | 30 (0.496) | 212 | about 880 (no vertex from 855 to 894) | 5,000 |

Against CP4.1's table (at the top 1, 5, 1, 6; first < 0.5 at 2, 15, 6, 30), the time at the
top is longer for every second-order solver. The orchestrator's pixel reading (leaving the
starting level at about 4, 7 and 17 epochs for LS-GN, TR-GN and L-BFGS; below 0.5 at about
6, 14 and 29) agrees for LS-GN and TR-GN; for L-BFGS the vectors give 15 and 30 (epochs 15–16
at 0.561 and 0.558, 29–30 at 0.503 and 0.496).

So, against our first runs (CP4.2a; a step as an epoch, H4; steps counted from 1, where
`steps.csv`'s `step` column counts from 0):

| Solver | Ours: steps at the top | Fig. 3 | Ours: first < 0.5 | Fig. 3 |
| --- | --- | --- | --- | --- |
| REF | 0 epochs | 0 | epoch 1 | 1 |
| L-BFGS | 8 | 15 | step 16 | 30 |
| TR-GN δ₀ 0.2 (partial copy, 17 steps) | 3 | 7 | step 6 | 14 |
| TR-GN δ₀ 10 | 2 | – | step 5 | – |
| LS-GN (partial copy, 5 steps) | 4 | 4 | not yet (0.5334) | 6 |

Fig. 3's second-order curves stay at the top about twice as long as ours and fall below 0.5
about twice as late (L-BFGS 15 and 30 against 8 and 16; TR-GN 7 and 14 against 3 and 6); REF
agrees. LS-GN's time at the top agrees so far. CP4.2a's "L-BFGS's time at the top agrees with
Fig. 3 (8 against 6)" is therefore wrong: corrected in `results/CP4.2a.md`, with CP4.1's table.

The script (`fig3_read.py`, run with `uv run --with pymupdf python fig3_read.py <the paper's
PDF>`):

```python
"""Fig. 3 panel B (PETScML, p. 14) from the PDF's vector paths: test metric by epoch."""
import math, sys
import pymupdf

X0, X5, Y2, Y1 = 341.5239, 527.3332, 333.9669, 271.8557  # 10^0, 10^5 (x); 10^-2, 10^-1 (y), pt
NAMES = {(1.0, 0.0, 0.0): "REF", (0.0, 0.5, 0.0): "L-BFGS", (0.0, 0.0, 1.0): "LS-GN"}

def curves(pdf):
    for d in pymupdf.open(pdf)[13].get_drawings():
        r = d["rect"]
        if r.x0 > 330 and r.y0 > 200 and r.y1 < 370 and sum(len(i) - 1 for i in d["items"]) >= 40:
            pts = []
            for it in d["items"]:
                for p in it[1:]:
                    if hasattr(p, "x"):
                        u = (5 * (p.x - X0) / (X5 - X0), -2 + (Y2 - p.y) / (Y2 - Y1))  # log10 x, log10 y
                        if not pts or u != pts[-1]:
                            pts.append(u)
            yield NAMES.get(d["color"], "TR-GN"), pts

def at(pts, epoch):  # x = epoch + 1; linear between vertices in log-log
    lx = math.log10(epoch + 1)
    for (a, b), (c, e) in zip(pts, pts[1:]):
        if a - 1e-3 <= lx <= c + 1e-3:
            return 10 ** (b + (e - b) * (lx - a) / (c - a) if c > a else e)

for name, pts in sorted(curves(sys.argv[1])):
    last = round(10 ** pts[-1][0]) - 1
    v = {k: at(pts, k) for k in range(1, last + 1)}
    v[0] = 10 ** pts[0][1]  # the first vertex, x = 1
    run = next(k for k in range(1, last + 1) if v[k] < 0.56) - 1
    below = lambda t: next(k for k in range(last + 1) if v[k] < t)
    print(f"{name:6} initial {v[0]:.4f}  at the top {run}  first < 0.5 {below(0.5)}"
          f" ({v[below(0.5)]:.4f}; before {v[below(0.5)-1]:.4f})  < 0.1 {below(0.1)}"
          f"  < 0.02 {below(0.02)}  last epoch {last} ({10**pts[-1][1]:.5f})"
          f"  best {min(10**p[1] for p in pts):.5f}")
```

Its output (2026-12-10, the Zotero copy of the arXiv PDF):

```
L-BFGS initial 0.5681  at the top 15  first < 0.5 30 (0.4960; before 0.5031)  < 0.1 212  < 0.02 878  last epoch 5000 (0.00553)  best 0.00553
LS-GN  initial 0.5681  at the top 4  first < 0.5 6 (0.4317; before 0.5037)  < 0.1 24  < 0.02 40  last epoch 190 (0.00764)  best 0.00689
REF    initial 0.5681  at the top 0  first < 0.5 1 (0.2388; before 0.5681)  < 0.1 4  < 0.02 70  last epoch 500 (0.00994)  best 0.00988
TR-GN  initial 0.5681  at the top 7  first < 0.5 14 (0.4942; before 0.5153)  < 0.1 35  < 0.02 50  last epoch 145 (0.00450)  best 0.00450
```

## Changes
Docs, and the runs. This pass: this plan, Fig. 3's correction in `results/CP4.2a.md` and
`tasks/CP4.1.md`, the roadmap's status line, progress. Then `results/CP4.2.md` from the runs.
Code only if an ablation or the curvature measurement needs a driver option (CP4.5 owns the
harness refactor, so nothing of it here).

## Tests that prove it
None new for the docs. Every number from the run files or the PDF by a quoted script, checked
by an independent agent. A driver option, if one is needed, gets a test in
`tools/petscml/test_navier_stokes_fno.py`.

## Checks
`/verify`: the link check for Markdown; `pytest tools/petscml/` and ruff if a driver changes.

## VM runs
By the orchestrator (no ssh from here), copied to the Mac's
`~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/`:

| Run | Command (`vm_navier_stokes_probe.sh` settings) | State, 2026-12-11 |
|---|---|---|
| TR-GN δ₀ 0.2 | `SOLVERS=tr-gn CHUNK=20 STEPS=25`, GPU 1 | done: all 25 steps (52.2 h, `EXIT 0`, Saturday 00:03), 0.0567; 0.1309 at step 19, the last within 24 h; copied |
| LS-GN | `SOLVERS=ls-gn CHUNK=20 STEPS=20`, GPU 0 | done: stopped at D5's 24 h (2026-12-11 10:10, in step 12), 11 steps, 0.2466; copied (`results/CP4.2.md`) |
| REF to 500 epochs | `SOLVERS=ref EPOCHS=500`, GPU 0 | cancelled 2026-12-11 by the author; it had just started, no epoch to use |
| L-BFGS to 24 h | `SOLVERS=l-bfgs STEPS=2900`, GPU 1 | cancelled 2026-12-11 by the author; never started |
| TR-GN, LS-GN to 24 h | as above | LS-GN: the run above; TR-GN: the δ₀ 0.2 run above |
| P2's ablations (H1, H6) and H5's curvature | proposed once the four runs are in | – |

## Constraints and risks
- Constraint 1: nothing in the crate or the Burgers driver changes.
- Both GPUs are shared, so seconds are recorded with what ran beside them.
- The cap (24 h) ends TR-GN near step 16–17 and LS-GN likely near the same, far from Fig. 3's
  ends: D3's accuracy reads "not reached within the cap" (signed off).

## Pending runs
None. TR-GN δ₀ 0.2 done 2026-12-12; REF to 500 epochs and L-BFGS to 24 h cancelled (the author, 2026-12-11);
P2's ablations and H5's curvature not run (Q7).

## Open questions
5. **TR-GN's D3 verdict**, proposed: "accuracy not reached within the cap (0.1309 at step 19,
   the last within 24 h, Fig. 3 0.4139 at epoch 19; 0.0567 after all 25 steps, 52 h, 12.6× the
   legend); plateau not reproduced (3 steps at the top and below 0.5 at step 6, against Fig.
   3's 7 and 14)". "Not reproduced": a plateau is visible, but half Fig. 3's length.
6. **REF's and L-BFGS's D3 verdicts**, proposed: REF "accuracy not judged (CP4.2a's 50 epochs
   of 500; 1.24× Fig. 3 at epoch 50); no plateau, as Fig. 3"; L-BFGS "accuracy not judged
   (CP4.2a's 60 steps; ahead of Fig. 3 after its plateau); plateau not reproduced (8 steps at
   the top and below 0.5 at step 16, against Fig. 3's 15 and 30)".
7. **P2's ablations (H1, H6) and H5's curvature on Navier–Stokes**, in the roadmap's line but
   not run here. Recommended: a follow-up task, CP4.2c (*Needs:* CP4.2b; the VM; about 3–4 h
   for TR-GN's first 8 steps a run, the plateau's whole length), so that CP4.2b closes with the
   four solvers' verdicts. Alternatives: run them on this branch first; or drop them (TR-GN's
   log already shows H1's ramp, `results/CP4.2.md`).

Answered 2026-12-11 by the author, through the orchestrator:
3. **REF to 500 epochs and L-BFGS to 24 h**: approved, then cancelled the same day (the
   author): only TR-GN runs on. So REF's and L-BFGS's D3 accuracy stays open, not judged:
   CP4.2a's runs stopped by choice at 50 epochs and 60 steps, far short of Fig. 3's ends and of
   D5's cap, so "not reached within the cap" would misstate them; their plateaus are judged in
   full, and their curves are compared with Fig. 3 epoch by epoch.
4. **LS-GN's D3 verdict**: signed off as worded: "accuracy not reached within the cap (0.2466
   at step 11, Fig. 3 0.2711 at epoch 11); plateau reproduced (4 steps at the top and below
   0.5 at step 6, as Fig. 3)".

Answered 2026-12-10 by the author, through the orchestrator:
1. **The proposal's §2.1 on Navier–Stokes**: yes, corrected in the proposal's next draft. It
   reads Fig. 3 as "test metric at epoch 1 about 1" and the plateau "flat at about 1.0 from
   the start: LS-GN about 5 epochs, TR-GN about 15–20, L-BFGS about 30". The vectors give a
   start at 0.568 and the top at 0.56–0.568 for 4, 7 and 15 epochs, below 0.5 at 6, 14 and
   30: the Navier–Stokes stall is just below the initial metric, not at the zero predictor's
   level 1. Recorded on the roadmap's CP4.2b line for the next draft.
2. **P2's gate report**: yes, a dated erratum under lines 160–161 (done on this branch).
