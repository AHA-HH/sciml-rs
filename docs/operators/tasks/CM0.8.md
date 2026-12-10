# CM0.8 Connect the registry to the stack

Started 2026-12-10 on `operators/cm0-8`. Roadmap: "CM0.8 Connect the registry to the
stack" (M0 gate's review F2, F4, F1; M0 F5, the author at the M1 gate). Proposal: §10;
§1.4, §2; §6.1 (D4, the `Operator` trait), §6.2 (the registry). D6's M2 order places it
after CM1.9b and before CM2.2; CM2.1b keeps TFNO under kind `"fno"`, so no task before it
adds a second kind.

## Goal

One generic reader of `model_cfg.json` used by the whole stack (resume included), no
import cycle between `operator` and `registry`, no dead `Model<R>`, and the FNO's spectral
hooks off the generic `Operator` trait, every output unchanged.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the CM0.3 bit-identity check passes against `main`": `tests/fno_bit_identity.rs` dumps
  on a `main` worktree and on the branch, compared by `/verify`.
- "old run directories load unchanged": a pre-CM0.4 run (no `kind`) loads and predicts the
  same bits as on `main`.
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- The M0 gate's review, `docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M0-gate.md`
  (main checkout, local): F1, F2, F4, F5 and "Next steps" 1, 2, 4.
- `models/operator.rs`, `models/registry.rs`, `runs/model.rs`, `runs/checkpoint.rs:268`,
  `training/incremental.rs` (`step`, `start`, `with_modes`), `examples/train/common.rs`
  (`Session`, `session`, `reopen`), `tracking/builder.rs:123`.
- burn-derive 0.23.0-pre.2 `module/codegen_enum.rs` (`gen_visit`): see F1 below.

## Changes

- **F2, one reader.** `RunDir::model_config::<C: OperatorConfig>()` public (today's
  `pub(super) model_config_of`), reading the file once; the FNO-only `model_config()`
  retired. The kind check moves to `registry.rs` as one function (`config_of::<C>(json)`:
  the kind, the mismatch error, the parse); `RunDir::model_config` and
  `ModelConfig::from_json` both start from `kind_of`. Callers: `runs/checkpoint.rs`,
  `examples/predict/burgers_resolution.rs`, `examples/predict/poisson_matrix.rs`,
  `examples/train/common.rs`. `any_model_config` stays for `tracking/builder.rs`.
- **F2, resume generic.** `examples/train/common.rs`: `Session<M, C>`, `session::<M, C>`
  and `reopen::<M, C>` over `M: Operator` (`M::Config`, `OperatorCheckpoint<M>`); the five
  training examples call `session::<FNO<R>, C>` (one line each).
- **F4.** `OperatorConfig` and `impl OperatorConfig for FNOConfig` move into
  `models/operator.rs`; `registry.rs` imports `operator`, nothing the other way.
- **F1, `Model<R>` removed.** The roadmap's branch (b) needs the saved weights' paths
  unchanged. They are not: Burn's `#[derive(Module)]` on an enum enters the variant name as
  a module (`visitor.enter_module("Fno", …)`, `codegen_enum.rs` `gen_visit`), so every
  parameter of `Model::Fno` would save and load as `Fno.<path>`, and no
  `model_weights.bpk` or `checkpoint.bin` on disk would load. That reading of the derive is
  the spike; so branch (a): `Model<R>` and its test go; `ModelConfig`, `KINDS`, `Tagged`
  stay. A future second kind that needs dispatch by name brings it back with a key remap
  (Burnpack's `PathFilter`/remapping) or a hand-written `Module`.
- **M0 F5, `SpectralLayers`.** New `models/fno/spectral_layers.rs`: the trait
  `SpectralLayers` (`set_layer_modes(&mut self, layer, modes)`,
  `layer_spectral_weights(&self, layer) -> Option<Vec<ArrayD<f32>>>`), implemented by
  `FNO<R>` (the bodies now in `operator.rs`; `FNO::with_layer_modes` moved beside it and
  calling `set_layer_modes`, so one body). `Operator` loses `try_with_layer_modes` and
  `layer_spectral_weights` and gains one defaulted hook,
  `spectral_layers_mut(&mut self) -> Option<&mut dyn SpectralLayers>` (`None`; the FNO:
  `Some(self)`). `training/incremental.rs` goes through it, its panics unchanged but one: the gradient
  criterion on a model without spectral layers now panics with the no-spectral-layers
  message, not the separable one (a new `should_panic` test pins it; plan review A1).
- No convention changes. No dependency changes. CLAUDE.md's Layout entries for
  `operator.rs`, `registry.rs` and `incremental` updated.

## Tests that prove it

- `runs::tests`: the existing `a_run_*` tests through `model_config::<FNOConfig>()`, among
  them `a_run_without_kind_loads_as_the_fno_bit_identically` (no `kind` field: the FNO, its
  weights bit for bit) and the wrong-kind error test, its text unchanged.
- `registry::tests`: every existing test but `model_builds_by_name_and_forwards_as_the_fno`
  (its subject is removed); a new one for `config_of`: the right kind parses, another kind
  is the mismatch error, an unregistered kind is the mismatch error too.
- `operator::tests`: the hooks test rewritten for `spectral_layers_mut`: `None` on
  `Pointwise`; on the FNO, `set_layer_modes` then `forward` is `with_layer_modes` then
  `forward` bit for bit, and the weights are the corners, re then im; `None` on a separable
  layer.
- `training::incremental` and `trainer::tests::incremental` unchanged in substance (the one
  call of `layer_spectral_weights` imports the trait); their `should_panic` texts unchanged.
- Bit identity against `main`: `cargo test --release --test fno_bit_identity -- --ignored`
  on a `main` worktree and here, dumps compared (`/verify`).
- Old run directories against `main`: `burgers_resolution -- <pre-CM0.4 Burgers run>`
  (`load_model` and `model_config` on a `model_cfg.json` without `kind`) and
  `poisson_matrix` on 2D Poisson runs, each built on `main` and here, outputs `diff`ed.

## Checks

`/verify` (fmt, clippy all targets and examples, `cargo test`, `cargo doc`, the datagen
checks, the bit-identity dump against `main`), and the two old-run diffs above.

## VM runs

None.

## Constraints and risks

- Constraint 1: no numeric code changes; the moved `with_layer_modes` body is the same
  statements. The bit-identity dump and the old-run diffs show it.
- Breaking for callers outside the crate: `RunDir::model_config()` now needs `::<C>`;
  `Operator::try_with_layer_modes` / `layer_spectral_weights` become `SpectralLayers`
  methods; `registry::{OperatorConfig, Model}` gone from the registry. No user outside this
  repository.
- Open PRs: #249 (CM2.1b) also edits `models/fno/mod.rs` (its hunks at lines 29–425; this
  task removes `with_layer_modes` at 547–559 and adds `mod spectral_layers;`) and
  `examples/train/poisson.rs` (its hunks at 62–422; this task changes line 440). The
  shared docs (`roadmap.md`, `progress.md`, `CLAUDE.md`, `feature-matrix.md`) take the
  usual append conflicts. #252 and #259 touch none of this task's code files.

## Pending runs

None.

## Open questions

1. Touching `models/fno/mod.rs` and `examples/train/poisson.rs`, which #249 also edits,
   in hunks apart from its own. Answered 2026-12-10, the author: go ahead, as recommended;
   whichever of CM0.8 and #249 merges second resolves by merging `origin/main`. Branch (a)
   for F1 noted.
