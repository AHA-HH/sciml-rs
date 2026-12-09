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

- `training/fixtures.rs` (test-only, shared by the training tests): `deterministic_weights`
  moved there from `trainer/tests/mod.rs`, so `incremental::tests` reuses it rather than a
  copy (CO2.4's planned home; the code-quality review's F1; the plan first widened
  `trainer`'s test module instead).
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

1. The mixed test's headroom. At the fixed init (amplitude 0.3) its gap is 5.60e-3 on
   Flex against the bound 6e-3 (CM1.7h set it at about 3× a random init's 1.9e-3), the same
   in all 50 runs; on Metal 6.52e-3, over the bound (CI runs Flex only). Options: (a, the
   recommendation) this test's init at amplitude 0.1, the same formula scaled, through a
   parameter of `deterministic_weights` or a local scale: gap 1.59e-3 on Flex (2^10:
   7.7e-4), about 3.8× headroom, and it still trains (train L² 1.08 → 0.19); (b) keep 0.3:
   CI passes deterministically, Metal fails; (c) another bound: excluded by the brief.

## Results

- 50 runs of `cargo test --lib -- --nocapture` (Flex, M2 Pro, default threads): both tests
  50 of 50; the gaps 5.60e-3 and 5.24e-3 in every run. `grid_controls_1d` failed 2 of 50
  (CM1.9d).
- `mixed_losses_track_f32 --features metal` (M2 Pro): gap 6.52e-3, failed (Q1).
- Amplitude 0.1 (a measurement only, not committed; Flex, release): 1.59e-3 and 7.7e-4.
- `fno_bit_identity` (release, Flex): `forward`, `phase5_epoch`, `gauss_newton_epoch`,
  `lbfgs_epoch` byte-identical to `main`'s (a detached `origin/main` worktree).
