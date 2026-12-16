# CM2.0f `ICLoss` at main

Started 2026-12-15 on `operators/cm2-0f`. Roadmap: "CM2.0f `ICLoss` at main". Proposal: §10;
§1.4, §2; D1 (amended 2026-12-11), D3. Spec: `tasks/CM2.0a.md` (the `losses/` table; question 2,
answered (a) by the author 2026-12-14).

## Goal

`ic_loss` gives main's `ICLoss` at `a6648ee` (#683): every channel at the first time, against
the label, on any number of spatial axes.

## Acceptance (roadmap *Done when*, verbatim)

"a multi-channel 2D fixture within D3; the one-channel fixture unchanged."

With the entry's terms: the second argument becomes the label and the doc ("against the input")
is rewritten; any number of spatial axes.

## Read first

`src/neural_operators/losses/equation_losses.rs` (`ic_loss`); `tools/parity/generate_losses.py`
(`equation_arrays`); `tests/parity_losses_common/mod.rs` (`run_equation`),
`tests/parity_losses{,_f64}.rs`; main's `neuralop/losses/equation_losses.py`, `ICLoss`.

## Changes

- `equation_losses.rs`: `ic_loss<const R: usize>(y_pred: Tensor<R>, y: Tensor<R>)`, the
  `mean_squared_error` of both at index 0 of axis 2. Public API: the rank becomes generic (a
  `Tensor<4>` call compiles unchanged), more than one channel changes value. No caller outside
  the tests.
- `generate_losses.py`: new `ic_loss2d_{f32,f64}`, `ICLoss()(y_pred, y)` on seeded
  (2, 3, 4, 6, 5), that is 3 channels, 4 times and a 6 × 5 grid. A file of its own, so
  `equation_losses_*` keep their bytes.
- Docs: the matrix (the equation-loss row, the main appendix's row), the parity README, roadmap,
  progress.
- Conventions: none.

## Tests that prove it

- `ic_loss2d_{f32,f64}_matches_main`: within D3 of main (f32 1e-5, f64 1e-12).
- `equation_losses_{f32,f64}_match_2_0_0`, unedited: the one-channel `ic` key.
- `ic_loss2d_first_channel_fails_parity`: 2.0.0's first-channel loss is off on the new fixture.

## Checks

`/verify`; `generate_losses.py --check` at main; no existing fixture file in the diff.

## VM runs

None.

## Constraints and risks

Constraint 1: no FNO path calls `ic_loss` (`layers/`, `models/`, `training/` and `runs/` are
untouched); `fno_bit_identity` against `origin/main`, as `/verify` asks for `losses/`. No 2D
objective code touched. CM2.0d and CM2.0e edit the same three docs: conflicts are resolved by
merging `origin/main`.

## Pending runs

None.

## Open questions

None.
