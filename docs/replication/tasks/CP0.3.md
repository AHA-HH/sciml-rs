# CP0.3 Plots and the plateau statistic

Started 2026-12-03 on `replication/cp0-3`. Roadmap: P0, CP0.3. Proposal: §10 (P0); §2.1
(oracle-call rule), §2.2 (the zero predictor's level), §4 (measurement, the plateau), §8
(software), §12 D5.

## Goal
One example, `replication_plots`, that reads run directories from both code bases and
draws PETScML's four axes and tabulates the plateau statistic per run.

## Acceptance (roadmap *Done when*, verbatim)
"unit tests of the plateau statistic (a curve that never reaches 1.1, one that never falls
below 0.5, one that starts below 0.5) and of the layout reader on a fixture directory; the
table and plots for CO1.3's G0 and A1 runs on seed 42 in the PR."

Proposal §4: "Plateau, defined: the steps (and seconds) from the first step at which the
test metric is at most 1.1 … to the first at which it falls below 0.5." D5 signed off as
recommended.

## Read first
`src/neural_operators/runs/{mod,csv,gn_steps,costs}.rs`; `examples/predict/poisson_matrix.rs`
(the pattern: an example with `test = true`, a Markdown table, gnuplot plots beside it);
`docs/optimisers/results/CO1.3.md` (the cost table and its oracle-call rule).

## Changes
- `src/neural_operators/runs/curve.rs` (new, additive): `RunCurve` and `CurvePoint`, read
  by `RunDir::curve()` from either layout. File names stay in `runs/mod.rs` (`steps.csv`
  added). Nothing existing changes.
  - **Shared layout** (a run with `steps.csv`), the exact columns, recorded in the
    roadmap for CP0.2:
    - `metrics.csv`: `epoch,train_loss,train_metric,test_metric,epoch_time_s`, one row per
      epoch (a full-batch solver's step is an epoch); loss eq. 6, metrics eq. 7.
    - `steps.csv`: one row per optimiser step, read by column name; the reader needs
      `epoch` and `oracle_calls` (that step's, by PETScML's rule); the other columns are
      the roadmap's list, empty where a solver has none.
    - `costs.json`: `training_time_s`, `peak_gpu_memory` (`"<n> MiB"`, as ours),
      `oracle_calls`, `forward_passes`, `backward_passes`, `optimisation_steps`.
  - **Our runs** (`metrics.csv`, optional `gn_steps.csv`, `costs.json`): per epoch, steps
    = the epoch's `gn_steps.csv` rows, or for Adam epochs the rest of
    `optimisation_steps` spread evenly; oracle calls by PETScML's rule as CO1.3 counted them:
    Adam 2 per epoch (a gradient on every sample once), Gauss–Newton
    2 × (backward passes − the adjoint check's one) × B/N per step, B/N = 1 / the epoch's
    rows; objective evaluations not counted (CO1.3's rule). Loss: 2 Φ after the epoch's last
    Gauss–Newton step (eq. 6 at μ = 0; Φ includes ½μ‖θ‖² otherwise), none for Adam epochs
    (our `metrics.csv` holds the MSE, not eq. 6). L-BFGS runs (`lbfgs_steps.csv`) are
    refused: their oracle count is not defined yet, and CP0.3 needs none.
- `examples/predict/replication_plots.rs` (new, `test = true`):
  `replication_plots -- <out.md> [<label>=]runs/<dir> ...`. The plateau statistic
  (`Plateau`: none / open, a lower bound / closed), the table per run (plateau steps and
  seconds, best and final test metric, steps, oracle calls, passes, time, peak memory), and
  two gnuplot figures beside `out.md`, four panels each (epochs, steps, oracle calls, wall
  clock; log–log): best-so-far test metric, `<stem>_test.png`, and the loss,
  `<stem>_loss.png`.
- `docs/replication/results/CP0.3.md`: the table for CO1.3's G0 and A1, seed 42 (the T
  stage, `burgers_fno_gn_1795800440`, `burgers_fno_1795787750`), and the two plots.
- `.gitignore`: `!tests/fixtures/replication/**` so the fixture CSVs are tracked (the plots
  are not committed, question 1).
- Conventions: none.

## Tests that prove it
- Plateau (example's tests): never ≤ 1.1 → none; reaches 1.1, never below 0.5 → open,
  lower bound to the last point; starts below 0.5 → closed, 0 steps and 0 s; a typical
  curve (2.5, 1.0, 0.99, 0.98, 0.45) → closed, 3 steps, its seconds.
- Reader (`runs/curve.rs` tests) on fixture directories `tests/fixtures/replication/`:
  `shared/` (3 epochs, REF-like with 2 steps per epoch, and a full-batch one) and `ours_gn/`
  (`metrics.csv`, `gn_steps.csv` with an adjoint-check row, `costs.json`) and `ours_adam/`:
  cumulative steps, oracle calls, time, loss and test metric against hand-computed values.
- Cross-check on CO1.3's seed-42 runs: our oracle calls for A1 = 1,000 and G0 near
  CO1.3's per-run count; G0's plateau = 3 steps (proposal §2.4).

## Checks
`/verify` (fmt, clippy all targets, `cargo test`, doc). Constraint 1: no existing code path
changes (only new files, one new `mod`, one new method and one constant in `runs/mod.rs`);
bit identity follows from the diff.

## VM runs
None.

## Constraints and risks
Constraint 1 (proposal §1.5): additive only; `training/` untouched (CM1.8a holds it). Risk:
CP0.2 writes the shared layout to a different spelling; the exact columns are recorded in
the roadmap so CP0.2 follows them.

## Pending runs
None.

## Open questions
1. The two plots committed as PNGs, or only the table? Signed off 2026-12-03: commit only
   the table, no PNGs.
2. Our oracle calls leave out objective evaluations (CO1.3's rule); PETScML's count them.
   Signed off 2026-12-03: our oracle calls counted by PETScML's rule, objective evaluations
   included, folded into CP2.4 (noted in its roadmap line).
