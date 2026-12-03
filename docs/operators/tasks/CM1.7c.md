# CM1.7c Incremental modes and resolution

Started 2026-12-03 on `operators/cm1-7c`. Roadmap: "**CM1.7c Incremental modes and
resolution.** `IncrementalFNOTrainer` (modes grown by the gradient criterion or the loss gap)
and `IncrementalDataProcessor` (resolution schedule), on `SpectralConv::with_modes`. *Done
when:* the mode and resolution schedules match 2.0.0's on a fixed sequence of losses and
gradients; default training unchanged bit for bit. *Needs:* CM0.3, CM1.2." Proposal: §10
(CM1.7, training features); §3 (the 2.0.0 reference), §1.4, §2.

## Split
Wiring the schedules into `training_loop` needs a `TrainingConfig` option, a per-epoch hook
that changes an FNO inside a loop generic over `GridOperator`, the processor on every
training batch, and the schedules' state in checkpoints and `--resume`: `training/`,
`runs`, `models/`, the examples, more than three modules. Split 2026-12-03:
- **CM1.7c** (this plan): the two schedules, bit for bit with 2.0.0 on fixed inputs, and the
  hook on the FNO they act through. Nothing calls them from the trainer yet.
- **CM1.7f** (new roadmap line): the trainer wiring. *Needs:* CM1.7c.

## Goal
2.0.0's `IncrementalFNOTrainer` mode schedule and `IncrementalDataProcessor` resolution
schedule as plain state machines in `training/incremental.rs`, applied to an `FNO<R>` by
`SpectralConv::with_modes`.

## Acceptance
The roadmap's *Done when*, as above. In this split: the schedules' outputs, 2.0.0's
`n_modes` of layer 0 after each epoch and the subsampling rate, resolution and subsampled
tensors after each epoch, equal a 2.0.0 fixture exactly; the explained-variance ratios
behind each gradient decision within D3 (f32). Default training: no trainer code changes;
`fno_bit_identity`'s dumps `cmp` equal to `main`'s.

## Read first
2.0.0's `neuralop/training/incremental.py` (`loss_gap`, `grad_explained`),
`neuralop/utils.py::compute_explained_variance`,
`neuralop/data/transforms/data_processors.py::IncrementalDataProcessor`,
`layers/spectral_convolution.py` (the `n_modes` setter: the last axis stored as `k // 2 +
1`); our `SpectralConv::with_modes`, `FNOConfig::max_modes`,
`tests/parity_common/centred_conv.rs` (2.0.0's modes in ours: `k − k/2` on a non-last axis,
the stored count on the last), `parity_common::centred_to_corners`.

## What 2.0.0 does (read from its source, 2026-12-03)
- `loss_gap(loss)`, every epoch: m = layer 0's stored `n_modes[0]`; if a previous loss
  exists and |Δloss| ≤ ε and m < `max_n_modes[0]`, m += 1; then layer 0's `n_modes = (m,) *
  d`, which stores the last axis as m // 2 + 1. Only `convs[0]` changes. In 1D the stored
  count is the halved one, so the modes shrink each epoch (16 → 9 → 5 → 3 → 2).
- `grad_explained()`: counts calls from 1; calls 1..=`max_iter` add layer 0's **weight**
  (not its gradient) to an accumulator; the next call decides and resets. Strengths: the
  Frobenius norm of `acc[:, j]` (the output-channel axis) for j < min(out, m); ratio =
  `compute_explained_variance(m − buffer, s)` (Python's negative slice when m < buffer;
  unbiased variance); if ratio < ε and m < max, m += 1; layer 0's `n_modes = (m,) * d`.
- `IncrementalDataProcessor`: `epoch_wise_res_increase(epoch)` advances the rate index at
  each epoch that is a non-zero multiple of `epoch_gap` (once per epoch); the rate is
  `subsampling_rates[min(index, len − 1)]`, the resolution `int(dataset_resolution / rate)`;
  `regularize_input_res` keeps indices `0, rate, 2·rate, …` on each axis of
  `dataset_indices`, in `x` and `y`. Training batches only.

## Changes
- `src/neural_operators/training/incremental.rs` (new; `training/mod.rs` one line):
  - `IncrementalAlgorithm::{LossGap { eps }, Grad { eps, buffer, max_iter }}`, 2.0.0's
    defaults as constructors.
  - `IncrementalModes`: `new(algorithm, n_modes, max_n_modes)` in 2.0.0's terms (the FNO's
    arguments), each algorithm's state in a private enum; `update(loss, weights) ->
    Option<f64>` (2.0.0's `incremental_update`: the loss gap reads the loss, the gradient
    criterion layer 0's `(re, im)` corners, returning the ratio when it decides),
    `n_modes()` (2.0.0's stored form), `modes()` (ours, for `with_modes`), `max_modes()`
    (ours, for `FNOConfig::max_modes`); `step_fno(model, loss)`: `update` on layer 0 and
    the FNO with layer 0's modes set.
  - `IncrementalResolution`: `new(subsampling_rates, dataset_resolution, axes, epoch_gap)`,
    `step(epoch)`, `rate()`, `resolution()`, `regularize(x, y)` (`select` with a stepped
    `arange` on each axis).
  - Reproduced as 2.0.0, each documented: layer 0 only; the weight, not the gradient; the
    1D halving. Departures: one schedule per algorithm (2.0.0 asserts the same);
    `with_modes` panics where 2.0.0 would index past its weight (last axis m // 2 + 1 above
    the stored count); `regularize` panics where y is shorter than x on an axis (2.0.0's
    `index_select` raises too); a separable layer panics in the gradient criterion (2.0.0's
    `weight[:, j]` is then a mode axis, layout-dependent); `epoch_gap = 0` panics.
- `src/neural_operators/models/fno/mod.rs`: `FNO::with_layer_modes(layer, modes)` (a
  `SpectralConv::with_modes` on one layer) and `pub(crate) FNO::layer(i)`. Away from
  `with_neuralop_defaults` (CM1.8c).
- `src/neural_operators/layers/spectral_convolution/mod.rs` (CM1.8c's module; a scoped
  exception agreed with the orchestrator 2026-12-03, getters only): `corner_weights()` no
  longer `#[cfg(test)]`, and `pub(crate) is_separable()`. From the code-quality review's
  F1–F2, replacing a read of the weights by record path names and a separable guess.
- `tools/parity/generate_incremental.py`, fixture `tests/fixtures/parity/incremental_f32.npz`
  (+ `.json`); `tests/parity_incremental.rs`.
- Conventions: none.

## Tests that prove it
- Parity (`tests/parity_incremental.rs`, against 2.0.0 driven on fixed inputs: a real
  `FNO` and `IncrementalFNOTrainer`, `incremental_update(loss)` per epoch, layer 0's weight
  set from a fixed draw each epoch):
  - `loss_gap_2d` (n_modes (4, 4), max (8, 8)) and `loss_gap_1d` (16, max 24): `n_modes`
    per epoch, exactly.
  - `grad_2d` (hidden 6, max_iter 2, buffer 2) and `grad_1d` (buffer above the modes:
    the negative slice): `n_modes` per epoch exactly, ratios within D3; the fixture's
    centred weights converted by `centred_to_corners`.
  - `resolution` (rates [4, 2, 1], resolution 17, gap 3, two batches per epoch): rate and
    resolution per epoch, and `x`, `y` after `preprocess` bit for bit.
  - Control: `grad_2d` with ε 0.5 instead of 0.1 changes the schedule (the fixture tells
    the threshold apart).
- Unit (in `incremental.rs`): `with_layer_modes` equals building with those modes (bit for
  bit forward); `step_fno` changes layer 0 only; `step_fno`'s gradient path reads every
  corner of layer 0 and decides as `grad_explained`; Python's slices in the explained
  variance; the resolution steps; the panics.

## Checks
`/verify` (fmt, clippy default/`--examples`/`--all-targets`, `cargo test`, `cargo doc`,
`fno_bit_identity` dumps against `main`); `uv run python generate_incremental.py --check`.

## VM runs
None.

## Constraints and risks
Constraint 1: no forward, trainer or default-config code changes; `with_layer_modes` is new
and unused by default paths. Python only in `tools/parity/`. No dependency changes.

## Pending runs
None.

## Open questions
1. 2.0.0 accumulates the weight, not its gradient, and changes layer 0 only (the paper's
   iFNO grows every layer by the gradient). Reproduced as 2.0.0 for parity; should CM1.7f
   offer the paper's form as an option?
