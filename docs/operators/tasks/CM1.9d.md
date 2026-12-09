# CM1.9d `grid_controls_1d` made deterministic

Started 2026-12-09 on `operators/cm1-9d` (the author's addition that day, a follow-up beside
CM1.9a–c). Roadmap: "CM1.9d `grid_controls_1d` made deterministic." Proposal: §10; §1.4, §2.

## Goal

Make `models::fno::tests::grid::grid_controls_1d` (and the other `grid_controls_*`, which
share its helper) independent of Flex's process-wide RNG, after finding why it failed.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the test passes in 50 consecutive runs of the lib test binary under parallel load
  (default threads), printing the same errors in every run": determinism shown, not only a
  pass.
- "the root cause recorded (seed, tolerance or a genuine near-indistinguishable draw)
  before any threshold changes": no threshold changes.
- "`fno_bit_identity`'s dumps unchanged": test code only.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- `models/fno/tests/grid.rs` (`check_grid_controls`), `models/fno/tests/mod.rs`
  (`random_input`, `with_unit_lift_bias`, `rel_err`, `TOL`).
- burn-flex 0.23.0-pre.2 `backend.rs`: `seed` replaces one `static SEED: Mutex<Option<FlexRng>>`;
  burn-core `module/param/base.rs`: parameters are initialised lazily, at the first `val()`.
- `training::fixtures::deterministic_weights` (on `main` since #260, optimisers CO2.4:
  `scale · sin(0.37 i + 0.2)`); #259 (CM1.9c, open) uses the same formula for two trainer
  tests.

## Root cause (measured 2026-12-09, Flex, M2 Pro, debug)

1. **Seed.** `device.seed(13)` sets the one process-wide RNG; the lib binary's other tests
   draw from it and reseed it (nine `seed` calls in `src/`) on other threads, and the FNO's
   weights are drawn later still, at the first forward (lazy init). So under `cargo test`
   the test gets whatever draws the interleaving gives it. Alone it is deterministic:
   `--exact` ten times, the six printed errors identical every time.
2. **Tolerance.** The bound 1e-3 is not the problem in itself: over 400 seeds, each honoured
   (serial, `--test-threads=1`), the tightest control (`[0, 1)` grid) has min 1.28e-3, 1st
   percentile 1.6e-3, median 6–8e-3, and no seed fails.
3. **Near-indistinguishable draws.** The `[0, 1)` grid moves the coordinates by at most 1/6,
   so the control's margin has a thin tail near 1e-3; draws that are not independent push
   it under. Reseeding between the input draw and the lazy weight init with the same seed
   (the replayed random keys make weights and input correlated) fails 1 of 400 (min 9.98e-4).
   The exact interleaving behind CM1.9c's 2-of-50 is not observable after the fact.

Fix: the cause is 1; fixed weights and input remove it, and with them the margin is far
from the tail (3).

## Changes

`models/fno/tests/grid.rs` only: `check_grid_controls` builds the model with
`training::fixtures::deterministic_weights(…, 0.3, …)` (on `main` since #260, which merged
while this task started; the instruction not to depend on #259/#260 was about unmerged
code, so `main`'s helper is used rather than a copy) and the input `sin(1.3 i + 0.5)`
(another frequency, so not a copy of the weights); no `device.seed`. `with_unit_lift_bias`
still applies. No assertion or bound changes. The `SymmetricUniform` spectral init is
dropped from this helper, as the fixed weights replace it.

Relation to #259: independent. #259 touches `training/` and the operators docs, not
`models/fno/tests/`; both use the same fixed-weights formula. #259 also adds a CM1.9d line
to the roadmap (with *Needs:* CM1.9c); whichever merges second drops its copy of the line.

## Tests that prove it

- The four `grid_controls_*`: the right grid within `TOL` (1e-5), every wrong grid ≥ 1e-3,
  unchanged assertions. Margins with the fixed init: smallest 1.16e-2 (1D, `[0, 1)` grid).
- 50 consecutive runs of the lib test binary (default threads, `--nocapture`), every
  `grid_controls_*` line identical across runs.

## Checks

`/verify` (fmt, clippy ×4 with datagen's, `cargo test`, `cargo doc`, `fno_bit_identity`
against `origin/main`). Flex only: the change is test code on the default backend.

## VM runs

None.

## Constraints and risks

Constraint 1: no `src/` code outside a `#[cfg(test)]` module changes. Other margin tests
that init from Flex's RNG (`padding.rs` controls, `checkpoint.rs`, `activation.rs`,
`blocks.rs`): checked in the same 50-run loops; outcome under "Results".

## Pending runs

None.

## Open questions

None.
