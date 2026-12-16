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

## The cause (2026-12-09)
Not reproduced, and not CO2.3's "bad init" as such. Forcing the RNG state between `init` and
the first forward (`device.seed(s)`, s = 0..199, the unchanged test alone, debug, flex, this
Mac): 0 of 200 fail, with margins far from every threshold (worst per-step relative fall in Φ
6.4e-3; worst continuity 1.9e-7 against 1e-5; worst Φ last/first 0.048 against 0.1; at least
21 closure evaluations per step).

What does break the test is a run that reaches the tiny model's f32 floor (Φ ≈ 0.04, 1–2 %
of the start) inside its five steps: there no step can strictly lower Φ (strong Wolfe
returns with no decrease, or Burn's gradient-tolerance exit with one closure evaluation).
Shown on deterministic weights `scale · sin(0.37 i + phase)`, phases 0.2 + 0.3k, k = 0..9: at
scale 0.3 six of ten fail this way (CO2.3's own weights, phase 0.2, after two steps); at 0.1
one of ten; at 1.0 none, with 21–26 evaluations every step.

So the reading: the one failure (2026-12-04, under a parallel release build) was an init
that reached the floor within five steps. Under parallel tests the init is not a contiguous
stream from any seed (other tests reseed and draw from Flex's one RNG between this test's
draws), so the forced-seed probe does not cover it; the init is the only input that varies
with load (the tensors are far too small for a load-dependent reduction split, and Flex has
no other mutable global). Not proven; the fix removes the dependency either way.

## Changes
`#[cfg(test)]` code only:
- `training/fixtures.rs` gets `deterministic_weights` (moved from `trainer/tests/mod.rs`,
  unchanged values `0.3 sin(0.37 i + 0.2)`); the trainer tests import it.
- `lbfgs.rs`'s `run` gives its model those weights and drops `device.seed(7)`.
- The helper takes a `scale`: CO2.3's callers pass 0.3 (their weights unchanged, bit for
  bit), the strong-Wolfe test 1.0, since from 0.3 it reaches the floor (above) and fails
  every time. Burn's default `Linear` init is uniform within 1/√fan_in (`burn-nn`
  `linear.rs`, Kaiming, gain 1/√3), at least 0.5 here (fan-in at most 4), so 1.0 is the
  same order as an ordinary init. No assertion changed.
- `tests/gauss_newton_common/` stays: it is compiled into separate test binaries, which see
  only the crate's public API, and the helper is `#[cfg(test)]`-only (making it public would
  add API for tests). So the two in-crate copies become one; the out-of-crate one is left,
  as the roadmap's "where the test binaries allow".
- Two more in-crate copies, outside `training/` and not counted by the gate (the
  code-quality review's 2.1): `optim/gauss_newton/step/tests.rs::deterministic` (scale and
  phase as arguments) and the inline weights in `optim/gauss_newton/products.rs`'s tests.
  `optim/` may not import from `training/`, so the one helper belongs beside `params` /
  `with_params` with `training/fixtures` using it; left to CO2.5 (its roadmap line).

## Tests that prove it
- Forced inits (`device.seed(s)` between `init` and the first forward, s = 0..199), on the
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

## Outcome (2026-12-09)
- 50 consecutive full `cargo test` runs (debug, flex, this Mac, `6d889b6`): the five L-BFGS
  tests (`strong_wolfe_converges_on_a_small_problem` included) passed in all 50; 44 runs
  clean; 6 failed only `mixed_losses_track_f32` (runs 9, 22, 34; with
  `step_changes_layer_0_only` in run 3) or `step_changes_layer_0_only` (runs 28, 29), both
  pre-existing (`main`'s CI runs 48341992158, 47378672713). The acceptance amended by the
  author 2026-12-09 to the L-BFGS tests passing in all 50 (roadmap line).
- `fno_bit_identity` (release, `--ignored`): the four dumps `cmp`-equal to `main`'s
  (`427f0c3`), each built in its own target directory.
- fmt, clippy all targets, `cargo doc` pass.

## Pending runs
None.

## Open questions
None.
