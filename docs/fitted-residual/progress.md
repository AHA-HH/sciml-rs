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

## 2026-12-16: CF0.2 The fitting study
- Done: the example `fit_study` (`examples/predict/fit_study/`) and
  `docs/fitted-residual/results/CF0.2.md`: both routes at n = 65 and 129 from 25, 100 and 250
  labels, with errors on and off the span and per level, the sweeps, and κ(P L) for P0, P3a,
  P3b and P4 beside controls.
- Found: **HB1 fails.** At n = 129 P3a is singular and the best P3b has κ = 1.2e7, against
  5.2e6 for the raw residual and 8.5e3 for Jacobi. With the tail off the labels' own span it
  reaches 3.2e3, which U F⁺ with the same tail equals without a hierarchical matrix. The
  format is not at fault (G's own rank-20 form: 4.3); the fitted fine blocks do most of the
  damage. The in-structure fit has not converged after 100 sweeps.
- Tests: 10 new, in the example (run by `cargo test --features datagen`).
- Checks: ran fmt, clippy (default, examples, all targets, datagen all targets), `cargo test`
  (871 passed), `cargo test --features datagen` (1,017 passed), `cargo doc`; metal not
  applicable (host only).
- Decisions: five questions for sign-off, answered in the next entry: the route (D4,
  proposed `fit_then_compress`), HB1's verdict and the gate, D10 (i) and (ii), §5.2.
- Review: plan review FAIL (two statements on CF0.1 and §5.2 too strong, a test looser than the
  plan) → fixed → PASS; code quality BLOCKED (a large LU on a test thread's 2 MB stack) →
  fixed → APPROVE (left: the table rows' assembly, the excited directions' repeated "leaves"
  column, two helpers that repeat private ones in `src/`).
- Existing outputs: not touched (a new example and docs; `src/` unchanged).
- Follow-ups: none.

## 2026-12-16: F0 gate and the track's close
- Done: the author signed off CF0.2's five questions and closed the track at F0, with a
  negative result. Gate report `docs/fitted-residual/gates/F0.md` (not met); the proposal at
  draft 0.3 (§5.2 corrected, a closing note); the roadmap, root `CLAUDE.md` and
  `docs/README.md` updated. In CF0.2's PR.
- Tests: none (docs).
- Checks: the link check on the changed documents.
- Decisions: D4's route and D10 signed off 2026-12-16, as recommended. D2, D3, D5, D6 and D8 not
  needed, open.
- Review: code quality across the milestone APPROVE, eight Low findings; the whole-repository
  review not run.
- Existing outputs: not touched. `hmatrix/`, with `fit`, stays.
- Follow-ups: four small ones for `hmatrix/`, in the gate report's Section 4.

## 2026-12-21: The reopening (the metric form)
- Done: the author reopened the track, reversing D10 (i): the main form is a fitted map as a
  change of metric on the data loss. The proposal is at draft 0.4 (Section 15: the four
  questions answered, the arms, HM1–HM3, F0b and the redefined F1–F3, the shared code); this
  roadmap (F0b with CF0.3 and CF0.4; the residual form's F1–F3 withdrawn); root `CLAUDE.md` and
  `docs/README.md`.
- Found (analysis, no runs): on the map itself the data loss is already optimal on the output
  side; a metric from the map helps only by flattening the FNO kernel's output-side decay,
  which Phase 10 T6 puts at a power 2.1–3.4 of the inverse Laplacian on the Adam run (steeper
  on the Gauss–Newton runs), so power 2 (‖Ĝ⁻¹e‖²) or more rather than 1. Such a metric is
  block diagonal like the NTK objective's C1, which CK0.3 found limited by the cross-sample
  blocks; F0b measures that first.
- Tests: none (docs).
- Checks: none (docs; CI's changes job skips the Rust checks).
- Decisions: D10 (i) reversed by the author 2026-12-21; D11–D19 open, with recommendations;
  D2, D3, D5 and D6 moot with the residual form; D8 open for F2's budget and seeds.
- Review: fact check of every quoted number and reference: 9 mismatches (T6's p range is the
  Adam run's; CK0.3's kernels already decoded; citations) → fixed. Review against the proposal:
  3 blocking (Mfit equal to Mspan by construction; HM1 compared different damped systems; M_α
  on the wrong side) and 10 should-fix → fixed → 5 should-fix (the fast-solve check, the
  per-sample scaling, the s = 64 system, the gate's bar arms, τ) → fixed.
- Existing outputs: not touched.
- Follow-ups: D11–D19 for the author's sign-off before CF0.3.

## 2026-12-21: Sign-offs of the reopening
- Done: D11–D16, D18 and D19 signed off by the author 2026-12-21, as recommended; the proposal
  at draft 0.5; this roadmap's table. D17 stays open: the author is weighing whether designed
  probes, the linear-complexity sampling the reopening names first, are an F0b arm from the
  start; D17's row now gives that cost (304 and 424 solver-labelled products at s = 32 and 64
  with rank 20, minutes of Mac time on the dense G; a symmetrised `peel` needs no `src/` code,
  a nonsymmetric one or an HSS construction does).
- Tests: none (docs).
- Checks: none (docs).
- Decisions: D11–D16, D18, D19 signed off; D17 open.
- Existing outputs: not touched.
- Follow-ups: D17, then CF0.3.

## 2026-12-21: D17
- Done: D17 signed off by the author 2026-12-21, changed from the recommendation: designed
  probes are an F0b arm from the start (Mprobe in CF0.3), built by the existing symmetric `peel`
  on (G + Gᵀ)/2 with no `src/` change, G's measured asymmetry its error bound. CF0.4 is the
  symmetric fit only; a nonsymmetric `peel` or HSS construction is a later task of its own
  (D18). The proposal at draft 0.6; the roadmap's F0b tasks and gate updated.
- Tests: none (docs).
- Checks: none (docs).
- Decisions: D17 signed off as changed; every decision of the reopening is now signed off.
- Existing outputs: not touched.
- Follow-ups: CF0.3, after this PR merges.

## 2026-12-22: CF0.3a The metric study's program
- Done: CF0.3 split into CF0.3a (the program) and CF0.3b (the study); its plan, with every
  definition and the verdict rules fixed before measuring
  (`docs/fitted-residual/tasks/CF0.3.md`). `examples/predict/metric_study/`: `measure` puts
  every metric in its own eigenbasis, where all powers, tolerances, shifts and right-hand sides
  of a family share one matrix product per CG iteration; `tables` applies the rules.
- Tests: 17 in the example: block CG against CK0.3's recursion on a dense eigendecomposition and
  against dense CG with the unpreconditioned stop; κ, the metric loss's step and gradient descent
  against dense formulas; G against the solver with the transfers; the labels' span of enough
  pairs against the exact metric; every arm's scaling; the shifted hierarchical solve on several
  leaves; each row's counts against its system solved alone; the verdict rules, their bounds
  included, on made-up counts.
- M0 against CK0.3 (Adam run, s = 32, four samples, Accelerate on the M2 Pro): 6, 108 and 3,685
  iterations at λ = 1e-2, 1e-5 and 1e-8, against 6, 107 and 3,469 with another white right-hand
  side. Counts carry a few per cent of rounding: the same system gave 114 and 3,732 when other
  columns shared its products.
- Checks: ran fmt, clippy (default, examples, all targets, `datagen` all targets), `cargo doc`,
  `cargo test` (980 passed), `cargo test --features datagen` (1,155 passed); after the last fixes,
  which touch only this example, fmt, clippy on all targets with and without `datagen` and the
  example's tests again.
- Decisions: none.
- Review: plan review (blocking: M0's count as every arm's cap, a one-leaf solve test; both
  fixed, the ridge moved to the run's own pairs); code quality BLOCKED → APPROVE (2 rounds: one
  type for fixed and shifted metrics, one list of conditions; round 2's plan check found that a
  capped bar arm could pass as good as the maps, fixed with a test).
- Existing outputs: not touched (nothing in `src/`; the diff against `main` there is empty).
- Follow-ups: CF0.3b (running).

## 2026-12-22: CF0.3b The metric study
- Done: the four runs at s = 32 and 64 (11 h 42 min on the Mac beside other work), the report
  `docs/fitted-residual/results/CF0.3.md`. **HM1 fails** ((a) 1 of 12 cases, (b) 0 of 6, (c)
  holds) and **HM2 fails** (0 of 6). The gate's branch: the metric form fails on Poisson and the
  track closes again. At λ = 1e-5 a fitted metric halves the CG count, only 4–18% below the
  labels' span alone; at 1e-8 the measured sine diagonal C1 is better.
- Scope (the report's "Scope"): ruled out is M_α as a metric on the data loss, on 2D Poisson. The
  hierarchical fit fails by adding only 4–18% over the labels alone at λ = 1e-5; the metric fails
  even with the exact map (0.61–0.78 of M0 at s = 64). Not shown: that hierarchical matrices, or
  preconditioning the data loss, do not help. Open: a labels-only preconditioner at τ = 1e-4, an
  idea and not a task, and other problems.
- `tables` judges at one α per arm, HM2 at its own, and shows each case's best beside it.
- Tests: 18 in the example, one new: the one α on made-up counts.
- Checks: fmt, clippy (default, examples, all targets, `datagen` all targets), `cargo doc`,
  `cargo test` (988 passed), `cargo test --features datagen` (1,166 passed). Metal not run (no
  backend code changed).
- Decisions (the author, 2026-12-22): the verdict at a single α for all runs, grids and λ; it is
  one per arm, and HM2 has its own; the two controls (Mex as a sine-transform power law, D14's
  Jacobi tail for Mspan) left out, the verdict judged without them.
- Review: plan review PASS (it recomputed the verdicts from the raw rows; six wording findings, the
  main one that the counts' spread over right-hand sides exceeds the rounding noise, all fixed in
  the report); code quality APPROVE (1 round; its findings fixed, the tables unchanged but for one
  heading).
- Existing outputs: not touched (nothing in `src/`; the diff against `main` there is empty).
- Follow-ups: the author's sign-off of the verdicts, D13 and D15; then F0b's gate, with the
  corrections to the proposal's wording that the report lists.
