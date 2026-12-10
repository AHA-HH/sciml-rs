# CP4.6 Our oracle rule and `CgStop` in one place

Started 2026-12-10 on `replication/cp4-6`. Roadmap: CP4.6 (P2's gate, Q5; D13). Proposal:
none of its sections change; the finding is `gates/P2.md` §4, F1–F3.

## Goal
Put the rule that counts our Gauss–Newton steps' oracle calls in one place, beside the pass
costs it depends on, give `CgStop` a `FromStr`, and name the two `cg_stop` vocabularies, with
no output changed.

## Acceptance (roadmap *Done when*, verbatim)
CP0.3's table and `replication_plots` on every run directory unchanged byte for byte, and
the `fno_bit_identity` dumps.

## Read first
`gates/P2.md` §4 (F1–F3); `src/neural_operators/runs/curve.rs` (`RunCurve`'s docs,
`our_curve`); `optim/gauss_newton/step.rs` (the pass constants, `ObjectiveEvaluations`);
`runs/gn_steps.rs` (`read_rows`); `optim/gauss_newton/cg.rs` (`CgStop`);
`tools/petscml/burgers_fno.py`'s `ORACLE_WEIGHTS`.

## Changes
- **F1** `optim/gauss_newton/step.rs`: `ObjectiveEvaluations::next` returns
  `StepOracleCalls { objective, gradient }`, the step's Φ evaluations and its gradient-like
  calls (the gradient, the Hutchinson probes and CG's products, one backward pass each; the
  adjoint check left out), in place of the evaluations alone. A const-assert pins every pass
  kind's backward cost (1, the objective's 0), which the gradient-like count relies on.
  `runs/curve.rs` keeps only the weights, as Python's `ORACLE_WEIGHTS` (objective 1,
  gradient and product 2): `calls = 2 · gradient + 1 · objective`, the same f64 as before
  (small integers, exact).
- **F3** `optim/gauss_newton/cg.rs`: `impl FromStr for CgStop`, the inverse of its `Debug`
  names as `gn_steps.csv` prints them; `read_rows` parses `cg_stop` through `req` like every
  other column, so its error takes `bad_row`'s `line N: could not parse cg_stop` form (the
  old `step N: …` text and its assert in `curve.rs` change).
- **F2** `RunCurve`'s docs, and the roadmap's shared-layout text: `cg_stop` holds `CgStop`
  names in our `gn_steps.csv`, and PETSc's KSP reasons or `cauchy` in the shared
  `steps.csv`; the reader of each accepts only its own.
- No convention, no dependency, no public API removed (`next`'s return type changes; its
  only callers are `curve.rs` and the step's tests).

## Tests that prove it
- `step/tests.rs`: the real-step check (`check_objective_evaluations`) also checks the
  gradient-like count against the step's backward passes less the adjoint check's; the hand
  cases check both counts.
- `cg.rs`: `CgStop`'s `FromStr` round-trips every variant's `Debug` name and refuses others.
- `curve.rs`: every existing test's values unchanged; the unknown-`cg_stop` assert takes the
  new text.
- `replication_plots` per run directory (all 383 with `metrics.csv` under the main
  checkout's `runs/`, errors included), `main` (`4e00413`, detached worktree, its own target
  directory) against the branch: `cmp` of every table, stdout, stderr, exit code and plot;
  CP0.3's command likewise.
- `fno_bit_identity` dumps, `main` against the branch, `cmp`.

## Checks
`/verify`; the two comparisons above.

## VM runs
None.

## Constraints and risks
- Constraint 1: no output changes; the only changed texts are two error messages: an
  unknown `cg_stop` (`line N: could not parse cg_stop`) and a record the rule cannot explain
  (`step N: passes below the rule's`, was `forward passes …`, since a record with fewer
  backward passes than the adjoint check's is now refused too; the old code returned a
  count for it, but no writer makes one: the gradient always costs a backward pass).
- Other lanes: none in `runs/` or `optim/gauss_newton/` open.

## Record (2026-12-10)
- `replication_plots` once per run directory, all 383 with `metrics.csv` under the main
  checkout's `runs/` (278 tables and 437 plots; 105 refused on both sides with the same
  message, e.g. no `optimisation_steps`; 57 with `gn_steps.csv`): `main` 4e00413 twice
  (identical, so the plots are deterministic) and the branch at its final code, `diff -r`
  identical but for the thread ids in panic lines. CP0.3's command: identical.
- `fno_bit_identity` (release, `--ignored`) on `main` and the branch: the 7 dumps `cmp`
  equal (before the review fixes, which touch no FNO code).
- Reviews: plan review PASS (advisories: the backward-pass edge case and the second error
  text, now above; the real-step gradient count uses the implementation's formula, so the
  const-assert is the guard; the vocabulary sentence's wording, fixed). Code quality
  APPROVE with findings: the Adam epoch's bare `2.0` (fixed: `ORACLE_WEIGHTS.gradient`);
  `ObjectiveEvaluations`' docs (fixed; the name kept); a long doc line (fixed);
  `OracleWeights` as a struct (kept, Python's mirror); the real-step test's gradient count
  not independent (as the plan review, kept: an independent count needs a backward counter
  by pass kind in the step, beyond this task).

## Pending runs
None.

## Open questions
None.
