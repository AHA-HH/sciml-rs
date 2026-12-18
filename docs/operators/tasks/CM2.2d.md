# CM2.2d The UNO in the stack

Started 2026-12-18 on `operators/cm2-2d`. Roadmap: "CM2.2d The UNO in the stack". Proposal: §6.1,
§6.2, §6.4, §10. Decisions: `tasks/CM2.2a.md`'s questions 4 and 5, (a) each, signed off 2026-12-16
(the author).

## Goal
A UNO run is made, trained, resumed, reloaded and scored through the same run directory, registry
and examples as an FNO run.

## Acceptance (roadmap *Done when*)
A UNO run trains, resumes, reloads and is scored from its run directory, and an FNO run directory
still loads; FNO outputs unchanged bit for bit.

## Read first
`models/registry.rs`, `models/operator.rs`, `models/fno/spectral_layers.rs`, `runs/model.rs`,
`tracking/builder.rs` (`start_requests`), `examples/train/poisson.rs`, `examples/train/common/run.rs`,
`examples/predict/poisson.rs`; main's `examples/models/plot_UNO_darcy.py` at `a6648ee`.

## Changes
- `models/operator.rs`: `OperatorConfig for UNOConfig` (kind `"uno"`), `Operator for UNO<R>`
  (`spectral_layers_mut` the default `None`, question 5); the `SpectralLayers` trait moves here from
  `models/fno/spectral_layers.rs`, which keeps the FNO's implementation.
- `models/registry.rs`: `ModelConfig::Uno`, `KINDS` `["fno", "uno"]`, `from_json`'s arm. No model
  enum (question 4): each example dispatches on the kind to a generic function.
- `tracking/builder.rs`: the UNO's arm. Its tags: `padding` 0 (no cell padding; the UNO's
  `domain_padding` is in the params), group `uno_s{s}`.
- `examples/train/poisson.rs`: `MODEL=uno` builds a new run's model as main's UNO Darcy example
  (hidden 64, projection 64, layer widths 32, 64, 64, 64, 32, scalings 1, 0.5, 1, 2, 1, main's modes
  [8, 8], [8, 8], [4, 4], [8, 8], [8, 8], so [4, 5], [4, 5], [2, 3], [4, 5], [4, 5] here (K − K/2 on
  the first axis, K/2 + 1 on the last; main's model has 1,405,761 parameters), fixed, not capped
  by s: they fit from s = 16, and a smaller s panics at the first forward;
  the linear channel-MLP skip, `UNOConfig`'s default), run name `poisson_uno…`. Rejected with a
  UNO: a cell padding other than 0, `FNO_PRESET`, the incremental mode schedule (no spectral layers).
  `--resume` reads the kind from the run. `main` becomes one generic function over the model.
- `examples/predict/poisson.rs`: the run's kind picks the model.
- Conventions: none.

## Tests that prove it
- `models/registry.rs`: every kind round-trips (the UNO added); `kinds_lists_every_variant`;
  an unknown kind's message lists both.
- `models/operator.rs`: a UNO trains through `build_components` / `train_components`, checkpoints,
  resumes from the checkpoint for one more epoch, reloads from its run directory and predicts, the
  reloaded, checkpointed and trained parameters equal; a UNO's `spectral_layers_mut` is `None`.
- `runs`: an FNO run directory, with and without `kind`, still loads (the existing tests, unchanged).
- `tracking/builder.rs` (feature `mlflow`): a UNO run's start requests.
- A recorded run on the Mac (Flex, release, `datasets/poisson/`): `MODEL=uno EPOCHS=2
  train_poisson -- 0 65 64 42 50 0`, then `--resume` with `EPOCHS` raised via a third epoch
  (checkpoint after the last epoch), `predict_poisson` on the run: five errors written to
  `errors.json`.
- FNO outputs: `fno_bit_identity`, the eight dumps identical to `main`'s.

## Checks
`/verify` (fmt, clippy lib / examples / all-targets, `cargo test`, `cargo doc`, `fno_bit_identity`
against `main` in a separate target folder), `cargo clippy --features mlflow --all-targets` and
`cargo test --features mlflow tracking`. No metal or datagen build: nothing backend-specific changes.

## VM runs
None.

## Constraints and risks
- Constraint 1: the FNO paths change only by dispatch; `fno_bit_identity` guards it.
- The UNO's 2D resample trains on Flex only until CM2.2f (CM2.2c's finding); the recorded run is on
  Flex.
- Other examples that load an FNO (`poisson_plot`, `poisson_resolution`, `poisson_parity`,
  `poisson_conditioning`, `ntk_study`) refuse a UNO run with the kind error; not in this task.

## Pending runs
None.

## Open questions
None.
