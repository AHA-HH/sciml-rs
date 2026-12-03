# PETScML replication progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- Existing outputs: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-12-03: Proposal and roadmap
- Done: `docs/design/petscml-replication.md` draft 0.1 (#209) and this roadmap; D0–D8
  signed off by the author 2026-12-03, as recommended.
- Decisions: D0–D8 signed off.
- Follow-ups: D6, the authors asked for their FNO drivers (the author's action).

## 2026-12-03: CP0.3 Plots and the plateau statistic
- Done: `RunDir::curve` (`runs/curve.rs`: `RunCurve`, `CurvePoint`), one reader for our run
  directories and the shared layout, whose exact columns are now recorded in the roadmap
  for CP0.2; the example `replication_plots` (D5's plateau statistic, the per-run table,
  best-so-far test metric and eq. 6 loss on PETScML's four axes); the table and plots for
  CO1.3's A1 and G0, seed 42, at T and 6T in `docs/replication/results/CP0.3.md`: G0's
  plateau 3 steps (3.6 s), A1 none; oracle calls A1 1,000, G0 20,322.
- Tests: the plateau statistic (never ≤ 1.1, never < 0.5, starting < 0.5, a stall of
  three steps); the reader on fixture directories `tests/fixtures/replication/` (shared,
  ours Gauss–Newton, ours Adam), a missing column, and epochs that differ between
  `steps.csv` and `metrics.csv` or are not whole numbers.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test`; no
  datagen, metal or VM check needed (no tensor code).
- Decisions: signed off 2026-12-03 on the PR: commit only the table, no PNGs (the plots
  are made beside it by the command); our oracle calls counted by PETScML's rule,
  objective evaluations included, folded into CP2.4 (its roadmap line).
- Review: plan review PASS (four advisories: the oracle rule, a question; the roadmap
  columns, done here; the rest below); code quality APPROVE, no blockers (findings 1 and 3,
  silent epoch mismatches and fractional epochs, fixed; the rest follow-ups in the PR).
- Existing outputs: not touched (new module, method and constant only; no existing code
  path changed; `training/` untouched).
- Follow-ups: our L-BFGS runs are refused by the reader until their oracle count is
  defined, and our oracle calls leave out objective evaluations until CP2.4 adds them
  (both CP2.4 sentences in the roadmap).
