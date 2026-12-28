# CP5.10 The runtime figure

Started 2026-12-25 on `replication/cp5-10`. Roadmap: P5, CP5.10. Proposal: §4 (wall clock
across the two code bases), §7.1, §8 (plots). The author, 2026-12-23: before P5's reports
(#337 waits for this).

## Goal
`replication_plots` draws a third figure, each run against wall clock in hours on a linear axis,
and every run set already reported has it.

## Acceptance (roadmap *Done when*, verbatim)
the unit test; the existing table and the two existing PNGs byte for byte against `main`'s on
every regenerated run set (constraint 1 for this example's outputs); the twelve results files
(eleven if CP4.4b has not merged, CP4.4's then added by CP4.4b's or the next P5 task) updated.

CP4.4b has merged (#319), so twelve.

## Read first
`examples/predict/replication_plots.rs`; `RunCurve`'s docs (`runs/curve.rs`); the "Reproduce"
section of each results file; `gnuplot` 0.0.46's `options.rs`.

## Changes
`examples/predict/replication_plots.rs` only (no crate change):
- `plateau_span`, the first and last point of D5's plateau and whether it closed, taken out of
  `plateau`, so the table and the figure's marks share one definition; `plateau`'s values
  unchanged.
- `plateau_marks`: the two marks, in hours and best-so-far test metric.
- `time_figure`, `<stem>_time.png`: the best-so-far test metric (log) and, below it when any run
  records it, the training loss (log), against hours (linear), from the initial point. Start of
  the plateau an open circle, its end a filled one, a plateau never left an open triangle at the
  run's last point. The marks are on the test metric's panel, which D5 is defined on.
- A closed plateau of 0 steps is not marked. `@` in a label is escaped in this figure only (the
  two older ones garble CP2.5's labels, and stay byte for byte).
- One hue per solver (roadmap, the request from CP4.4b), a shade per run within it, our runs
  solid and PETScML's dashed, in the new figure only: the two existing ones stay byte for byte.
  The solver is `training_config()`'s optimiser for ours and the name after `_petscml_` in the
  directory for theirs (`tools/petscml/`'s run names); anything else is grey.

Docs: a line in each of the twelve results files (`CP0.3`, `CP1.1`–`CP1.4`, `CP2.1`, `CP2.2`,
`CP2.4`, `CP2.5`, `CP2.7`, `CP4.2`, `CP4.4`) naming the figure, with proposal §4's note.

## Tests that prove it
- `plateau_marks` on a curve with an hour-scale clock: start and end in hours, closed, open, and
  from the initial point at 0 h; `None` when there is no plateau. The existing tests unedited.
- The solver's name read from a PETScML directory name.
- Every run set of the twelve files through `main`'s build and this branch's: `cmp` of the
  table, `_test.png` and `_loss.png`; the new figures looked at.

## Checks
`/verify` (an example only: no `datagen`, metal or VM); the comparison above.

## VM runs
None.

## Constraints and risks
Constraint 1: the comparison above. On a linear axis a plateau of seconds in a run of minutes to
hours puts both marks at the left edge; that is what the axis is for (the roadmap).

## Pending runs
None.

## Open questions
None.
