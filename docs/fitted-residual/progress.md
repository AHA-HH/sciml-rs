# Fitted residual preconditioner progress log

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

## 2026-12-14: Proposal and roadmap
- Done: `docs/design/fitted-residual-preconditioner.md` draft 0.1 (#285, 2026-12-11), now
  draft 0.2 with the sign-offs and D9's change; this roadmap. D0, D1, D4 and D7 signed off
  by the author 2026-12-14, as recommended; D9 changed from the draft: F0 runs right after
  the main line's CK0.2, and the track pauses after F0.
- Tests: none.
- Checks: none (docs).
- Decisions: D0, D1, D4, D7 signed off; D9 signed off as changed; D10 (where a data-fitted
  map is used) added, open until after F0's gate and the main line's CK0.3; D2, D3, D5, D6
  and D8 open (F1, F2).
- Existing outputs: not touched.
- Follow-ups: CF0.2's two open questions (the author, 2026-12-14), for D10.

## 2026-12-15: CF0.1 `hmatrix::fit`
- Done: `src/neural_operators/hmatrix/fit.rs`: `fit_then_compress` (the dense ridge fit to the
  pairs, each block compressed from its factors; no n × n matrix formed) and `fit_in_structure`
  (alternating least squares over the blocks from zero, finest first, each block's exact
  minimiser in closed form); `LowRank::recompress`. Cost at n = 129 with 250 pairs, rank 20:
  10 s compressed, 5 s a sweep in structure (M2 Pro), in place of the 20–35 minutes that
  `from_dense` was extrapolated to.
- Found: a block is determined only by as many independent inputs as it has columns, so the
  root's blocks by n/2 pairs, whatever the rank; the labels of CF0.2 determine only the finest
  levels. The compressed fit is not zero off the pairs' span. At ridge 0 the in-structure error
  peaks where the pairs number a level's columns.
- Tests: 11 new in `hmatrix/tests.rs` (27 in the module): recovery and growth for both routes,
  the compressed fit against a dense LU ridge fit, a stationary point and monotone descent,
  which blocks the pairs determine, `recompress`, edges and panics.
- Checks: ran fmt, clippy (default, examples, all targets, datagen all targets), `cargo test`
  (848 passed), `cargo test --features datagen` (984 passed), `cargo doc` (default and
  datagen); metal not applicable (host only).
- Decisions: none; one question for sign-off, two corrections to proposal §5.2 (the plan's Open
  question 1).
- Review: plan review FAIL (growth tested on the ridge-0 peak; "zero off the span" false of the
  compressed fit) → fixed → FAIL (`pinv`'s refactor changed `peel`'s last bits) → fixed → PASS;
  code quality APPROVE (one block walk, shared SVD helpers, a two-SVD `recompress`, `max_rank`
  in place of a `Truncation`: done; the leaves' inputs factorised twice: left).
- Existing outputs: unchanged bit for bit (nothing outside `hmatrix/` imports it; `peel` and
  `from_dense` compared with `main`'s in six cases, on the Mac).
- Follow-ups: CF0.2's roadmap line (the error per level, the sweeps needed, a ridge above 0).
