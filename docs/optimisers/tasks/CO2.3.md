# CO2.3 A deterministic L-BFGS resume test

Started 2026-12-02 on `optimisers/co2-3`. Roadmap: "CO2.3 A deterministic L-BFGS resume
test. `training::trainer::tests::lbfgs_smoke_run_resumes_exactly` (CO2.1) failed once in a
full `cargo test` … Find the cause first …; then make the test deterministic … *Done when:*
the cause is stated, and the test passes in 50 consecutive full `cargo test` runs (or the
reproduction no longer fails). *Needs:* CO2.1; `training/` free (serial with CO3.3).
*Machines:* the Mac." Proposal: §9 (the L-BFGS resume test, CO2.1).

## Goal
State why the L-BFGS resume test fails at random and make it deterministic, changing nothing
outside `#[cfg(test)]`.

## Acceptance (roadmap *Done when*, verbatim)
"the cause is stated, and the test passes in 50 consecutive full `cargo test` runs (or the
reproduction no longer fails)."

## Read first
- `src/neural_operators/training/trainer/tests.rs`: `lbfgs_smoke_run_resumes_exactly`,
  `gn_smoke_fixture`.
- `training/trainer.rs::build_components` (`device.seed(train_cfg.seed)`, then `M::init`).
- Burn: `burn-flex-0.23.0-pre.2/src/backend.rs` (`static SEED: Mutex<Option<FlexRng>>`, the
  process-wide RNG); `burn-core-0.23.0-pre.2/src/module/param/base.rs` (lazy `Param`
  initialisation, shared by clones).
- `tests/gauss_newton_common/mod.rs::tiny_fno` (deterministic weights by
  `params`/`with_params`).

## The cause
Burn's `Linear` and `Conv1d` initialise their parameters lazily, at first access (the first
forward), drawing from Flex's one process-wide RNG. `build_components` seeds that RNG with
`train_cfg.seed` before `M::init`, but in a full `cargo test` other tests reseed it and draw
from it between the seed and the first forward, so the test's model is a random init. The
clones of a lazy parameter share one initialisation, so the uninterrupted and the resumed
run still start from the same model, and the resume equality never failed. What fails is
the progress check `metrics[2].train_l2 < metrics[0].train_l2`: three L-BFGS epochs
(`max_iter` 3) do not lower the train L² for about one init in four.

Evidence (debug build, flex, this Mac):
- Forcing the RNG state by `device.seed(s)` between `build()` and the first forward, s = 0 to
  39, run alone: 9 of 40 fail at that assertion (s = 8, 9, 11, 12, 18, 22, 26, 30, 37), train
  L² rising from about 0.55 to 0.57.
- 9 full parallel runs of the unchanged lib test binary (`--test-threads=32`): one failure,
  at the same assertion (run 9).

## Changes
`training/trainer/tests.rs` only: a helper `deterministic_weights` gives the test's model the
weights 0.3 sin(0.37 i + 0.2) (as `tiny_fno`) through `optim::gauss_newton::{params,
with_params}`, inside the test's `build` closure (the code-quality review's F1), so both
runs start from the same weights without the clone. No public API, no conventions, no code
outside `#[cfg(test)]`.

## Tests that prove it
- The same forced-seed loop, s = 0 to 39, on the fixed test: 0 of 40 fail.
- 50 consecutive full `cargo test` runs with the fix: the acceptance.
- The test's own assertions are unchanged (none weakened).

## Checks
`/verify` (fmt, clippy all targets, `cargo test`, `cargo doc`); the 50 runs.

## VM runs
None.

## Constraints and risks
Constraint 1: no non-test code changes, so Adam, Gauss–Newton, L-BFGS and SOAP outputs are
unchanged by construction. Other tests that seed the shared RNG and assert on the init's
quality may share this cause: `models::fno::tests::grid::grid_controls_1d` (seeds 13, then a
lazily initialised model; its "wrong grid differs by ≥ 1e-3" check depends on the init),
seen failing once by the author. Not fixed here (the FNO is the library objective's); named
in the PR.

## Outcome (2026-12-02)
- Forced-seed loop on the fix: 0 of 40 fail (9 of 40 before).
- 50 consecutive full `cargo test` runs (debug, flex, this Mac, `df24659`): 50 of 50 passed,
  653 tests each, the L-BFGS test ok in every run.
- After F1 (`deterministic_weights` moved into `build`, the same weights): the test alone, 5
  further full `cargo test` runs (653 passed each), fmt and clippy all targets.

## Pending runs
None.

## Open questions
None.
