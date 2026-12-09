# CO2.4 A deterministic strong-Wolfe test

Started 2026-12-09 on `optimisers/co2-4`. Roadmap: "CO2.4 A deterministic strong-Wolfe test.
… `training::lbfgs::tests::strong_wolfe_converges_on_a_small_problem` (CO2.1) failed once
under parallel load … Fix as CO2.3: deterministic weights from one shared test helper (the
two copies, `trainer/tests/mod.rs` and `tests/gauss_newton_common/`, merged where the test
binaries allow), no `device.seed`, no assertion weakened. Confirm the cause first if it
reproduces (forced inits, as CO2.3). … *Done when:* the cause stated; 50 consecutive full
`cargo test` runs pass. *Needs:* `training/` free. *Machines:* the Mac." Proposal: §9 (the
L-BFGS tests, CO2.1).

## Goal
State why the strong-Wolfe test fails at random and make it deterministic, changing nothing
outside `#[cfg(test)]`.

## Acceptance (roadmap *Done when*, verbatim)
"the cause stated; 50 consecutive full `cargo test` runs pass."

## Read first
- `src/neural_operators/training/lbfgs.rs`: the tests' `run` (`device.seed(7)`, then
  `tiny_model_cfg().init`) and `strong_wolfe_converges_on_a_small_problem`.
- `training/trainer/tests/mod.rs::deterministic_weights` (CO2.3), `training/fixtures.rs`.
- `tests/gauss_newton_common/mod.rs::tiny_fno`; `docs/optimisers/tasks/CO2.3.md` (the cause).

## Changes
`#[cfg(test)]` code only:
- `training/fixtures.rs` gets `deterministic_weights` (moved from `trainer/tests/mod.rs`,
  unchanged values `0.3 sin(0.37 i + 0.2)`); the trainer tests import it.
- `lbfgs.rs`'s `run` gives its model those weights and drops `device.seed(7)`.
- `tests/gauss_newton_common/` stays: it is compiled into separate test binaries, which see
  only the crate's public API, and the helper is `#[cfg(test)]`-only (making it public would
  add API for tests). So the two in-crate copies become one; the out-of-crate one is left,
  as the roadmap's "where the test binaries allow".

## Tests that prove it
- Forced inits (`device.seed(s)` between `init` and the first forward, s = 0..39), on the
  unchanged test: how many fail, and at which assertion (the cause). The fixed test's
  weights do not depend on the RNG, so the same loop cannot change it.
- 50 consecutive full `cargo test` runs: the acceptance.
- No assertion of the test changed.

## Checks
`/verify` (fmt, clippy all targets, `cargo test`, `cargo doc`); the 50 runs.

## VM runs
None.

## Constraints and risks
Constraint 1: no non-test code changes, so every output (Adam, Gauss–Newton, L-BFGS, SOAP)
is unchanged by construction; `tests/fno_bit_identity.rs`'s dumps compared to main's as the
author asked. The other L-BFGS tests in `lbfgs.rs` share `run`, so they get the same weights:
their assertions are on pass counts and the panic, not on the init.

## Pending runs
None.

## Open questions
None.
