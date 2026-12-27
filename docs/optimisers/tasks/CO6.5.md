# CO6.5 The sharded step on the shared step parts

Started 2026-12-27 on `optimisers/co6-5` (the author's go, 2026-12-27). Roadmap: "CO6.5 The
sharded step on the shared step parts. From CO6.1 (2026-12-21): `step/sharded.rs` repeats
`step_chunked`'s tail (ρ, λ's next value, the report, the state) and its preconditioner's
staleness rule, as `step_chunked` stayed unchanged; preconditioning CK1.1 splits that tail
out of `step_chunked` (merged 2026-12-21, #328; `step_sharded` takes its `Outcome` since the
merge, and refuses `Solve::Dual`). Move `step_sharded` onto those parts, the output-space
solve sharded too or its refusal kept by the author's choice. *Done when:* no repeated tail;
CO6.1's tests unedited and passing; constraint 1 shown (the dumps). *Needs:* CO6.1,
preconditioning CK1.1." Proposal: §14.2, §14.5, §14.6; D17.

## Goal
One step body for one device and for several: `step_chunked_with` and `step_sharded` differ
only in the products they pass it.

## Acceptance (roadmap *Done when*, verbatim)
"No repeated tail; CO6.1's tests unedited and passing; constraint 1 shown (the dumps)."

## Read first
`optim/gauss_newton/step.rs` (`step_chunked_with`, `Point`, `Solved`, `Outcome`,
`solve_primal`, `preconditioner`), `step/sharded.rs`, `dual.rs` (`solve_dual` on `Point`),
`output.rs` (`OutputState::prepare`).

## Changes
- `step.rs`: a crate-private trait `StepProducts<M>` (associated `Residual`): the residual
  and Jᵀr, ‖r‖², JᵀJ v (counted as a J v and a VJP), ‖r(θ′)‖² without autodiff, the
  Hutchinson diag(JᵀJ) at r's length, the adjoint check with u = r. Implemented by `Chunks`
  (one device's problem, model and chunks: today's calls, unchanged) and by `Replicas`
  (CO6.1's per-replica threads).
- One body, `GaussNewton::step_on`, generic over the products: the gradient and Φ(θ), the
  solve given as a closure (`step_chunked_with` passes the primal or the dual solve as today;
  `step_sharded` the primal), then the shared tail. It returns the new θ (or `None`) with the
  report; each public step applies it to its model. `solve_primal` and `preconditioner` take
  the products in place of the chunks.
- `step/sharded.rs`: `step_sharded` keeps its signature, asserts and the one-device
  delegation, builds `Replicas` and calls `step_on`; its repeated body and
  `sharded_preconditioner` go. `Replicas` implements `StepProducts`.
- **The output-space solve stays refused** by `step_sharded` (`Solve::Dual`, so the output
  preconditioners too, which need it): its vectors y and r and the preconditioners' are
  output-sized; sharding it would move output-sized vectors between devices (D17: parameter-
  sized only) or split CG's vectors across devices (§14.6, out of scope). Recorded in the
  roadmap as the author's to reopen.
- Public API unchanged. Conventions: none.

## Tests that prove it
- CO6.1's tests in `step/tests.rs` and `tests/gauss_newton_fno.rs` unedited and passing
  (the sharded step bit for bit against `step_chunked`, the refusal).
- The existing suite unedited: `step_chunked`'s and the dual step's tests (CK1.1, CK1.2a,
  CK1.5a) pass unchanged.
- Constraint 1: `tests/fno_bit_identity.rs` in release on this branch and on `main`
  (`cf8a99f`, a second worktree), all dumps `cmp`-equal.

## Checks
`/verify`: fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc` (flex).
`datagen`: not needed (no `datagen` code). Metal: not needed (no new tensor operation, and
the same products in the same order; CO6.1's Metal run covered the threads).

## VM runs
None.

## Constraints and risks
Constraint 1: every one-device output bit for bit; the refactor moves `step_chunked_with`'s
operations into `step_on` in the same order, shown by the dumps and the unedited tests.

## Pending runs
None.

## Open questions
None.
