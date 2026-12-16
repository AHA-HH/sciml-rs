# CP4.2 Navier–Stokes in their code

Started 2026-12-10 on `replication/cp4-2`. Roadmap: "CP4.2 Navier–Stokes in their code" (P4).
Proposal: §10; §2.1 (the Navier–Stokes column), §5 (H1–H7), §7 (P4), §12 (D3, D5).

## Goal
Run PETScML's four solvers on Li et al.'s ν = 1e-3 Navier–Stokes case at the published
setting, as far as D5's caps allow, and judge them by D3 (accuracy within a factor 2 of the
legend, a visible initial plateau) and D5's plateau statistic.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
Roadmap: "The four solvers at the published setting, to the end of their curves in Fig. 3
(REF about 500 epochs, TR-GN about 150, LS-GN about 200, L-BFGS about 5 × 10³) or 24 h, and
P2's ablations that mattered. *Done when:* `docs/replication/results/CP4.2.md` with D3's
verdicts and the plateau statistic." With CP4.1's notes on the same line (paraphrased): TR-GN and LS-GN at
`--chunk 20`; the caps stated against what D3 needs; whether TR-GN's oracle call stays near
80 s alone; first (CP4.1's F2, CP2.3's F1–F2) the PETScML harness moved into a module without
JAX imports; also H5's evidence on Navier–Stokes (`curvature.py` through PETScML's `Mat`, at
iterations 0–8 of TR-GN and LS-GN).

D3 (signed off 2026-12-03): each solver's best test metric within a factor 2 of the legend
(REF 9.9e-3, TR-GN 4.5e-3, LS-GN 6.9e-3, L-BFGS 5.5e-3); a visible initial plateau for the
second-order solvers. D5: the plateau from the first step with test metric ≤ 1.1 to the first
below 0.5; each run capped where its curve ends in the figure, or 24 h.

## The split (question 1, signed off 2026-12-10)
The line holds tasks of different kinds: a refactor (code, Burgers' outputs to keep bit for
bit), runs on the VM measured in days, and a new measurement (H5's curvature on
Navier–Stokes). The first runs went ahead on CP4.1's code at the author's go (2026-12-09,
through the orchestrator), before the refactor the line puts first. Signed off by the author
(through the orchestrator), in the roadmap:

- **CP4.2a The first Navier–Stokes runs** (this task). REF 50 epochs, L-BFGS 60 steps, TR-GN
  δ₀ 10 (14 steps, stopped); the plateau statistic, H4's check, H1's reading, the cost per step
  and its growth. No code. *Done when:* `docs/replication/results/CP4.2a.md` with those, and
  the caps proposed for CP4.2b. *Needs:* CP4.1.
- **CP4.2b Navier–Stokes to the caps.** The four solvers to D5's 24 h, D3's verdicts and the
  plateau statistic, P2's ablations that mattered, and H5's evidence (`curvature.py` on
  Navier–Stokes). TR-GN δ₀ 0.2 (25 steps) and LS-GN (20 steps), still running, are its first
  runs. *Done when:* `docs/replication/results/CP4.2.md`. *Needs:* CP4.2a.
- The shared harness (CP4.1's F2, CP2.3's F1–F2), proposed here as a third part, is not one:
  it goes into CP4.5 (P1's gate, the driver's harness), which runs after CP4.2b.

## Read first
CP4.1's plan (`docs/replication/tasks/CP4.1.md`: Fig. 3's table, the probe, the projection);
proposal §5's H1 and H4; the run directories (below).

## Changes
Docs only: this plan, `docs/replication/results/CP4.2a.md`, the roadmap (the split, CP4.5's
scope, D5's row, the status line), progress. No change to `tools/` or the crate.

## Tests that prove it
None new (no code). Every number in the results is computed from the run files (the script
and its output quoted in the results' last section; the trust-region table from `petsc_info`), and checked by an independent agent against those files.

## Checks
`/verify`: Markdown only, so the link check. The numbers check above.

## VM runs
Run by the orchestrator from `replication/cp4-1` at `ca6bd40` (CP4.1's code), GPU 0 and 1;
copied to the Mac's `~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/`:

| Run | GPU | Command (`vm_navier_stokes_probe.sh` settings) | State, 2026-12-10 |
|---|---|---|---|
| REF | 0 | `SOLVERS=ref EPOCHS=50` | done, on the Mac |
| L-BFGS | 0 | `SOLVERS=l-bfgs STEPS=60`, chunk 50 | done, on the Mac |
| TR-GN δ₀ 10 | 0 | `SOLVERS=tr-gn CHUNK=20 STEPS=25 SET='snes_tr_delta0=10'` | stopped after 14 steps (the author's go, to free GPU 0); on the Mac; its log ends `FAILED tr-gn`, `EXIT 1` from the stop only |
| TR-GN δ₀ 0.2 | 1 | `SOLVERS=tr-gn CHUNK=20 STEPS=25` | running (step 16 at the orchestrator's message); CP4.2b's |
| LS-GN | 0 | `SOLVERS=ls-gn CHUNK=20 STEPS=20` | running (started 10:03); CP4.2b's |

## Constraints and risks
- Constraint 1: nothing in the crate or the Burgers driver changes (docs only).
- The runs share the host (both GPUs busy), so seconds are recorded as measured, with the
  GPU and what ran beside them.

## Pending runs
None for CP4.2a. TR-GN δ₀ 0.2 (25 steps, GPU 1) and LS-GN (20 steps, GPU 0) are CP4.2b's
(the author, 2026-12-10): the orchestrator copies them to `~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/`.

## Open questions
None. Answered 2026-12-10 by the author, through the orchestrator:
1. **The split**: CP4.2a (these runs, docs only) and CP4.2b (the runs to the caps, D3's
   verdicts, P2's ablations and H5 on Navier–Stokes); the harness into CP4.5, not a third part.
2. **The caps for CP4.2b**: D5's 24 h kept for each run. A TR-GN step took 3.0 h at step 14
   (34 CG iterations; 612 s + 282 s an iteration) and CG is still growing, so 24 h ends TR-GN
   near step 16–17, far from Fig. 3's best values (TR-GN 146 epochs). TR-GN's and LS-GN's D3
   accuracy reads "not reached within the cap" with the metric reached; the plateau (the
   objective's question) is judged in full. Not taken: one long TR-GN run (150 steps at ≥ 3 h
   a step: ≥ 19 days of one GPU); a CG cap (`-ksp_max_it`), which departs from `pasc.py`'s
   settings.
