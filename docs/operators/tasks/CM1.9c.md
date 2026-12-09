# CM1.9c Two flaky tests made deterministic

Started 2026-12-09 on `operators/cm1-9c` (the author's addition that day, priority).
Roadmap: "CM1.9c Two flaky tests made deterministic." Proposal: §10; §1.4, §2.

## Goal

Make `trainer::tests::mixed_precision::mixed_losses_track_f32` and
`incremental::tests::step_changes_layer_0_only` independent of Flex's process-wide RNG.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "each test passes in 50 consecutive runs of its binary under parallel load (`cargo test`,
  default threads)": the lib test binary, whole, 50 times, both tests passing every time.
- "`fno_bit_identity`'s dumps are unchanged": `/verify`'s constraint 1 check against
  `origin/main`.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical. Only test
  code changes.

## Read first

- CI logs: run 48341992158 attempt 1 (`mixed: … worst gap to f32 7.98e-3`, bound 6e-3);
  run 47378672713 (`incremental/tests.rs:59`, `left != right` failed).
- `training/trainer/tests/mod.rs`, `deterministic_weights` (optimisers CO2.3).

## Changes

- `training/trainer.rs`: the `#[cfg(test)] mod tests` visible to `training`
  (`pub(in crate::neural_operators::training)`), and so `deterministic_weights`, so
  `incremental::tests` reuses it rather than a copy (CO2.4's planned
  `training/fixtures` move is not on any branch; CM1.9b may move it).
- `trainer/tests/mixed_precision.rs`: `train_arms`' shared initial model through
  `deterministic_weights`.
- `incremental/tests.rs`: `step_changes_layer_0_only`'s model through it.
- No assertion, tolerance or `device.seed` changed or added. The tolerance comment's
  measured gaps are updated to the deterministic init's.

## Tests that prove it

The two tests themselves, 50 runs of the lib binary under `cargo test` default threads.

## Checks

`/verify` (fmt, clippy all targets, `cargo test`, doc, the bit-identity dumps); the 50-run
loop: `for i in $(seq 50); do cargo test --lib || break; done`, counting passes.

## VM runs

None.

## Constraints and risks

Test code only; no FNO path touched. The new init is a different (fixed) point than any of
the random ones, so the bounds are rechecked at it rather than assumed.

## Pending runs

None.

## Open questions

None.
