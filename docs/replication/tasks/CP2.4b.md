# CP2.4b The comparison and H4's verdict

Started 2026-12-08 on `replication/cp2-4b`. Roadmap: P2, CP2.4b. Proposal: §5 (H4, and H1
beside our damping), §4 (the plateau, D5), §2.2 (Fig. 1's plateaus).

## Goal
Our Gauss–Newton G0 (CO1.3) beside PETScML's solvers on the four axes, our λ ramp beside
their radius ramp, and H4's verdict, from runs already on the Mac.

## Acceptance (roadmap *Done when*, verbatim)
"the comparison table (plateau, best test metric, steps, time, memory, both code bases) and
H4's verdict, in `docs/replication/results/CP2.4.md`." With the line's scope: our G0
re-plotted with theirs on the four axes, our λ ramp against their radius ramp, seeds
42–44, from CO1.3's existing 6T G0 runs (signed off 2026-12-08: no new VM runs).
Proposal §5, H4: "the plateau in steps and seconds against epochs … none: a re-plot of P1,
with our CO1.3 runs on the same axes".

## Read first
`docs/replication/results/CP1.1.md` (H4 section), `CP1.3.md`, `CP1.4.md`;
`docs/optimisers/results/CO1.3.md` (the 6T section, the memory caveat);
`examples/predict/replication_plots.rs`; `RunDir::curve`'s docs (CP2.4a's counting).

## Runs (main checkout's `runs/`)
- Ours, CO1.3 6T, f32 cuda, A100: G0 seeds 42/43/44 `co1-3/runs/burgers_fno_gn_1796240931`,
  `burgers_fno_seed43_gn_1796241077`, `burgers_fno_seed44_gn_1796255388` (939/967/926
  steps); A1 6T (our REF counterpart) `burgers_fno_1796220508`,
  `burgers_fno_seed43_1796220552`, `burgers_fno_seed44_1796255537`.
- Theirs, f64 JAX/PETSc, A100: CP1.1 `vm-cp1-1/` (TR-GN, LS-GN, L-BFGS rerun, REF);
  CP1.3 `vm-cp1-3/runs/` (`he` starts); CP1.4 `vm-cp1-4/runs/` (LS-H).
- CP2.1's seeds 42–44 (draft PR #231), default and `he` starts, 18 runs: on the VM when
  this plan was written; copied to `runs/1d_burgers_petscml_seeds/runs/` on 2026-12-08 and added to
  CP2.4's results then (the orchestrator, in place of a follow-up).

## Changes
Docs only: `docs/replication/results/CP2.4.md`, this plan, roadmap and progress. No code:
`replication_plots` already reads both layouts; the ramps and threshold crossings are read
from `gn_steps.csv` / `steps.csv` and `RunDir::curve` by a scratch program (not committed).

## Tests that prove it
None new (no code). The table is `replication_plots`' output verbatim; the crossing points
come from `RunDir::curve` and their final oracle counts are checked equal to the table's.

## Checks
`replication_plots` (release, `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-4b`). `/verify` for a
docs-only branch.

## VM runs
None (the author, 2026-12-08).

## Constraints and risks
Constraint 1: no code or output touched. Our G0 runs predate CP0.4b, so they have no
initial point: their plateau starts at step 1 (a lower bound by at most one step). Our peak
memory is whole-device sampling (CO1.3), not a measure of the run. Our runs are f32, theirs
f64: the accuracy gap is reported, not explained (precision is CP2.3's).

## Pending runs
None.

## Open questions
None.
