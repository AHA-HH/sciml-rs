# Neural operator library progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- FNO: unchanged bit for bit (how shown), or not touched
- Matrix: rows set
- Follow-ups:
```

## 2026-11-11: Planning
- Done: the proposal, draft 0.1, in `docs/design/neural-operator-library.md`, with its
  development wireframes (§4); its Section 10 as `docs/operators/roadmap.md`; the feature
  matrix seeded from the 2.0.0 file tree in `docs/operators/feature-matrix.md`.
- Tests: none.
- Checks: none run; the 2.0.0 facts come from the tag's file tree and source read on
  2026-11-11.
- Decisions: D1 (`neuraloperator` 2.0.0) taken by the author 2026-11-11; D0 comes next.
- FNO: not touched.
- Matrix: seeded, unverified (CM0.1).
- Follow-ups: review the draft; D0; then CM0.1 and CM0.2.

## 2026-11-24: D0 and D2
- Done: D0 signed off by the author: draft 0.1 of `docs/design/neural-operator-library.md`
  as the plan of record. D2 signed off as recommended: the Python side in `tools/parity/`,
  outside CI, with a lock file; fixtures in `tests/fixtures/parity/`.
- Tests: none.
- Checks: none (docs).
- Decisions: D0 and D2 signed off 2026-11-24.
- FNO: not touched.
- Matrix: unchanged.
- Follow-ups: CM0.1 and CM0.2 (no Rust, can run beside the 3D tasks); CM0.3 before the
  optimisers tasks that change `training/`.

## 2026-11-24: CM0.1 Feature matrix at 2.0.0
- Done: `feature-matrix.md` read from the source of tag 2.0.0 (`b307030`): every public
  top-level class and function of `neuralop/` (tests excluded) in a table row with its
  source path, the sciml-rs counterpart, a status and a task; an appendix of 186
  signatures with defaults, extracted with `ast`. New against the seed: `data/transforms`,
  `mpu`, `utils.py`, `BatchNorm`, the equation-loss classes, the differentiation APIs, the
  registry's contents (UNO and CODANO are not in `get_model`). Corrected: 2.0.0's Burgers
  dataset is space-time, so not the crate's Burgers task (missing, not partial).
- Tests: an independent agent re-read its own clone of the tag and checked every row and
  signature: 183 of 185 signatures exact, one item missing from the appendix, an
  inconsistent "exported" rule, two wrong parentheticals and three thin sciml-rs cells;
  all fixed. A second pass found one more (`LocalNO` does need torch_harmonics: the DISCO
  module builds a dict from names it failed to import); fixed, and nothing else remained
  (the "exported" marks match all five `__init__.py` files; 186 signatures exact).
- Checks: ran the independent row check (twice); `/verify` not run: docs only, no Rust
  check applies and CI's `changes` filter skips its jobs. Pending none.
- Decisions: none taken; questions for sign-off in the PR (scope of the not-planned rows,
  owners for the rows without a task, proposal §3 and CM1.3 corrections).
- Review: plan review PASS, no blocker; its findings fixed (this entry's evidence, the
  normaliser's eps, the legend's qualified statuses) or put to the author (owners of the
  "–" rows); code-quality review skipped (docs only).
- FNO: not touched.
- Matrix: every row set.
- Follow-ups: owners for the "–" rows (datasets, transforms, utilities): no roadmap line
  until the author answers the PR's question 2.

## 2026-11-24: CM0.2 Pinned Python environment and fixture generator
- Done: `tools/parity/`, a uv project (Python 3.12, `uv.lock`) pinning `neuraloperator`
  2.0.0 (PyPI wheel, its Python code identical to the tag's), torch 2.9.0, tensorly 0.9.0,
  tensorly-torch 0.5.0, torch-harmonics 0.7.4 (the tag's `doc` pin), numpy 2.3.4;
  `generate.py` writes 2.0.0's `FNO` (defaults but sizes) as `.npz` (input, output,
  `param.<name>`, complex as a trailing (re, im) axis) with a `.json` sidecar:
  `fno1d` (P = 3,529) and `fno2d` (P = 7,129), each in f32 and f64, 28–103 kB.
- Tests: the generator asserts P ≤ 10⁴, size ≤ 1 MB and f32/f64-only arrays, and reloads
  each file into a zeroed fresh model, reproducing the output bit for bit; `--check`
  regenerates and compares arrays and sidecars bit for bit (passes).
- Checks: ran `uv sync --locked`, `generate.py`, `generate.py --check`, the wheel-against-tag
  diff; the reviewer ran `cargo fmt --check`, clippy (default, `--all-targets`,
  `datagen`), `cargo test`, `cargo test --features datagen`, `cargo doc` (all pass); metal
  not run (no Rust changed).
- Decisions: D8 (fixture size) signed off 2026-11-24 as recommended (P ≲ 10⁴, under about
  1 MB per fixture).
- Review: plan review PASS (advisories fixed: round trip from zeroed weights, strict load,
  sidecars in `--check`); code quality APPROVE with findings (F1–F3 fixed; F4, F5 left in
  the PR text).
- FNO: not touched (no Rust changed).
- Matrix: no rows (environment only).
- Follow-ups: CM0.5 reads these fixtures (the CM0.5 line).

## 2026-11-24: CM0.3 The operator trait and a generic stack
- Done: D4 signed off by the author (option A: a generic trait with associated config and
  input types, static dispatch, no trait objects). `models/operator.rs`: `Operator`
  (`Config`, `Input`, `Output`, `NAME`, `init`, `forward`) and `GridOperator<R>` (rank-R
  tensors in and out, a blanket impl); `FNO<R>` implements it. Generic over the operator:
  `train_epoch`, `training_loop`, `train_components`, the new `train` and
  `build_components`, the data-parallel epoch, `train_epoch_gn` and `FnoResidual`'s
  `LeastSquares` impl, `evaluate`, `predict_host`, `RunDir::save_weights`,
  `save_checkpoint(_gn)`, the new `load_model` and `checkpoint_of`, `OperatorCheckpoint<M>`;
  `EpochObserver` and `TrainingComponents` take `M = FNO<R>`. The FNO-named functions stay
  as wrappers, so every existing caller compiles unchanged; file formats unchanged.
- Tests: `tests/fno_bit_identity.rs` (ignored by default; release): a fixed Phase 5 FNO
  forward, one Phase 5-shaped Adam epoch (two batches, checkpoint, reload, `predict_host`)
  and one Gauss–Newton epoch (with its checkpointed state), dumped as bytes; the same file
  run on an export of `main` and on the branch gives byte-identical dumps (65,536,
  28,481,592 and 22,476 bytes). Files are compared by content: Burnpack and
  `GaussNewtonState::to_bytes` record random `ParamId`s, so even `main` never writes the
  same bytes twice. `models/operator.rs`: the trait's forward is the FNO's; a test-only
  second operator trains, checkpoints, reloads and predicts through the generic stack.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test` (305 lib + integration, all pass),
  `cargo test --features datagen` (379 lib, all pass), `cargo doc --no-deps` (no
  warnings), `cargo test --features metal --test gpu_parity` (9 pass) and `--features metal --lib`
  (305 pass; built at 851b6e4, later commits change only tests and docs); the main-against-
  branch `cmp` (twice, and independently by the plan reviewer). No hunk inside any
  existing test module; `tests/` only gains the new file.
- Decisions: D4 signed off 2026-11-24. Question for the author in the PR: does moving a
  test module's imports count as editing a test (CM0.6)?
- Review: plan review PASS (one blocker, a test comparing two seeded inits under Flex's
  process-wide RNG, fixed; advisories taken: two batches, the GN state, comment fixes, the
  CM0.4 sentence); code quality APPROVE with 7 findings, no blockers (F6 fixed; F7 and the
  checkpoint naming in the plan; F1–F5 to CM0.6).
- FNO: unchanged bit for bit (the dumps above against `main`).
- Matrix: `BaseModel`, `Trainer`, training state set (partial; CM0.3's part done).
- Follow-ups: CM0.4 (also the MLflow export's model config); CM0.6 (the review's F1–F5).

## 2026-11-25: CM0.4 The registry
- Done: `models/registry.rs`: `OperatorConfig` (`KIND`; `FNOConfig` is `"fno"`), which
  `Operator::Config` now requires (`Operator::NAME` defaults to it); `DEFAULT_KIND`,
  `KINDS`; `ModelConfig` (`from_json`, `load`: by `kind`, a missing `kind` reading as the
  FNO, an unknown one an error naming the registered kinds) and `Model<R>` (`init`,
  `forward`): the constructor by name, one enum variant per kind (D4, static dispatch).
  `RunDir::save_configs` writes `kind` first in `model_cfg.json` (callers unchanged);
  `model_config`, `load_model` and `checkpoint_of` check the file's kind against the
  config type; new `RunDir::any_model_config`. The MLflow export reads the model config
  through the registry; its requests are unchanged.
- Tests: a pre-CM0.4 `model_cfg.json` (no `kind`) loads through `model_config`,
  `any_model_config` and `load_model`, the loaded model predicting bit for bit as the
  saved one; a new file starts with `"kind": "fno"` and still parses as a plain
  `FNOConfig` (what a reader built from `main` does); wrong and unknown kinds fail with
  messages naming them; every kind round-trips through `from_json`; a config older than
  `spectral_init`/`padding` parses (at the parse level, not through `RunDir`); `Model::<4>`
  built by name forwards bit for bit as the FNO with the same weights; the MLflow
  `start_requests` of a directory with and without `kind` are equal.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features mlflow --all-targets`, `--features datagen --all-targets`), `cargo test`,
  `cargo test --features datagen`, `cargo test --features mlflow --lib`, `cargo doc
  --no-deps` (all pass); `cargo test --features metal --lib` (326 pass, at 2a01cf2, before
  the JSON-only review fixes); `tests/fno_bit_identity.rs` on the branch and on `main`,
  dumps identical (65,536, 22,476 and 28,481,592 bytes).
- Decisions: none. Question for the author in the PR: keep `Operator::NAME` (now always its
  config's `KIND`) or retire it (CM0.6).
- Review: plan review PASS (advisories: `DEFAULT_KIND` from `FNOConfig::KIND` and one
  reader, fixed; the older-format test is parse-level, stated above); code quality APPROVE
  with findings (F1, F2 fixed; F3 a question in the PR; F4 to CM2.1).
- FNO: unchanged bit for bit (the dumps above against `main`); only new runs'
  `model_cfg.json` gains the `kind` key.
- Matrix: `BaseModel`, `get_model`/`available_models` set to have (infrastructure).
- Follow-ups: CM2.1 (the second kind: its variants, the export's arm, `Model<R>` as a
  `Module` if needed; review F4); CM0.6 (`Operator::NAME`, on the author's answer).

## 2026-11-25: D3 and the CM0.3 test-import question
- Done: D3 signed off by the author as recommended: parity holds when the relative max
  error is ≤ 1e-5 in f32 and ≤ 1e-12 in f64, on the CPU. The author's answer to CM0.3's
  question: moving a test module's `use` lines into that module is not editing a test, so
  CM0.6 moves the four `#[cfg(test)]` imports.
- Tests: none.
- Checks: none (docs).
- Decisions: D3 signed off 2026-11-25.
- FNO: not touched.
- Matrix: unchanged.
- Follow-ups: CM0.5 (the parity harness) and CM0.6 (the tidy-up) are runnable.

## 2026-11-25: CM0.5 The parity harness
- Done: `tests/parity_common/mod.rs`, the harness: `Fixture` (a CM0.2 `.npz`, its precision
  from the name), `Take` (`Whole`, or the `Re`/`Im` half of a complex tensor's trailing
  axis), `load_into` (a hand-written map of 2.0.0 names to Burn paths, applied with
  `ModuleSnapshot::apply`; panics unless every fixture parameter is mapped, complex ones by
  both halves, every entry applies and no module parameter is left out), `rel_max_error`
  (max |a − e| / max |e|; panics on a NaN or infinity) and `assert_parity`, with D3's
  bounds. `tests/parity_common/fno1d.rs`: `Fno1dRef`, 2.0.0's 1D `FNO` at its defaults in
  test code (Burn `Conv1d` and `gelu`, the crate's `SpectralConv`), and its 44-entry map
  of the fixture's 40 arrays.
- Tests: `fno1d_f32_matches_2_0_0` (3.514e-7 ≤ 1e-5, Flex); `fno1d_f64_matches_2_0_0` in
  its own binary, `#[ignore]`d (1.211e-8 > 1e-12: Flex's f64 `rfft` twiddles are f32); a
  1e-3 weight shift fails parity; the load rejects an unmapped array, an unknown path and
  half a complex tensor; the re/im split; `rel_max_error` on a hand-computed pair and on NaN.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test`, `cargo doc --no-deps` (all pass);
  `cargo test --features datagen` (pass, run by the plan review before its NaN fix, which
  changes only `tests/`). Not run: `--features metal` (no backend-sensitive change), the
  bit-identity dumps (nothing under `src/` changes).
- Decisions: none. Questions for the author in the PR: D3's f64 bound on the CPU while the
  Flex bug stands; the reading of "relative max error".
- Review: plan review FAIL on one blocker (`rel_max_error` let NaN through), fixed with a
  test; its advisories (blanket `allow`, unused `d3`, plan text, grid dtype) fixed. Code
  quality APPROVE with findings (F2, F4, F6, F7 and a nit fixed; F1, F3, F5, F8 in the
  roadmap line).
- FNO: not touched (tests only).
- Matrix: unchanged (the mirror is test code; no row reaches **have**).
- Follow-ups: in CM0.5's roadmap line (for CM0.6, CM1.1 and CM1.5).

## 2026-11-25: D3 amended (CM0.5's questions)
- Done: the author's answers to CM0.5's two questions (#148), as the coordinating session
  recommended. "Relative max error" is max |a − e| / max |e| over the tensor, so elements
  near zero do not dominate. f32 parity on the CPU is enough for M1 while Flex's f64 `rfft`
  uses f32 twiddles (`upstream/burn/flex-f64-fft-f32-twiddles`): each f64 parity test is
  `#[ignore]`d with its measured error recorded, as CM0.5 does (1.211e-8 for the 1D FNO).
- Tests: none.
- Checks: none (docs).
- Decisions: D3 amended 2026-11-25.
- FNO: not touched.
- Matrix: unchanged.
- Follow-ups: CM1.1 runs to D3 as amended; the f64 bound returns when the upstream fix lands.

## 2026-11-25: CM1.1 Legacy spectral convolution parity
- Done: three configurations of 2.0.0's generic legacy `SpectralConv`
  (`layers/legacy_spectral_convolution.py`, defaults, bias on) in `tools/parity/generate.py`,
  in ≠ out and odd and non-power-of-two extents; fixtures
  `legacy_spectral_conv{1,2,3}d_{f32,f64}`. `tests/parity_common/legacy_conv.rs`:
  `LegacyConv<R>` (the crate's `SpectralConv<R>` plus a test-only bias) and the hand-written
  maps; 2.0.0's corners run axis 0 most significant, so in 3D its `weight.1` and `weight.2`
  are the crate's corners 2 and 1. The reference models (`fno1d.rs`, `legacy_conv.rs`) are no
  longer modules of `parity_common/mod.rs`: each binary includes its own with `#[path]`, so
  none compiles dead code (CM0.5's test files change only in `mod`/`use` lines).
- Tests: `legacy_spectral_conv{1,2,3}d_f32_matches_2_0_0` (2.116e-7, 4.722e-7, 3.053e-7 ≤
  1e-5, Flex, M2 Pro); `legacy_3d_corner_order_matters` (2.0.0's corner order unpermuted:
  4.853e-1, fails D3); the f64 three `#[ignore]`d (1.588e-7, 2.907e-7, 2.498e-7): 2.0.0's
  legacy `forward` builds its spectrum as `cfloat`, so its f64 output is f32-accurate
  (7.8e-8 against numpy in f64, measured), whatever Burn does.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test`, `cargo test --features datagen`,
  `cargo doc --no-deps` (all pass); `generate.py --check` (all ten fixtures the same, CM0.2's
  four unchanged). Not run: `--features metal` and the bit-identity dumps (nothing under
  `src/` changes).
- Decisions: none. The author's answer on the review's F2 (2026-11-25): keep the legacy f64
  tests `#[ignore]`d, as D3 as amended asks.
- Review: plan review PASS (advisories fixed: the negative control prints its error, the bias
  doc; the docs committed); code quality APPROVE with findings (F3, F4 fixed; F1, one
  `flex_f64` for the f64 binaries, left to CM1.5 as CM0.5's line has it; F2 answered; F5
  informational).
- FNO: not touched (tests, fixtures and the generator only).
- Matrix: the legacy `SpectralConv` row stays partial, its note naming what is at parity
  and what is missing.
- Follow-ups: CM0.5's sidecar and grid items pass to CM1.2 and CM1.5 (CM1.1's roadmap line);
  `flex_f64` shared (CM1.5, now easy with `#[path]`).

## 2026-11-25: D5
- Done: D5 signed off by the author: A, as recommended. The spectral weights stay in the
  corner layout internally (CONVENTIONS §5 unchanged); 2.0.0's centred weights are
  converted when fixtures are loaded, the FFT normalisation and the mode counts included
  (CM1.2). A centred layout may come later only as an opt-in option, off by default, in a
  task of its own, if a need (checkpoint interchange with PyTorch) or a measured gain
  appears. The outputs are the same either way: the layouts store the same coefficients.
- Tests: none.
- Checks: none (docs).
- Decisions: D5 signed off 2026-11-25.
- FNO: not touched.
- Matrix: unchanged.
- Follow-ups: CM1.2 runnable.

## 2026-11-25: CM1.6a Finite differences and the data losses
- Done: CM1.6 split into CM1.6a–c (roadmap). `losses/differentiation.rs`: `FiniteDiff<D>`,
  one rank-generic stencil (`partial`, orders 1 and 2, periodic by `roll_dim` or one-sided
  with 2.0.0's coefficients) for 2.0.0's eighteen per-dimension methods; `dx`/`dy`/`dz`,
  `partial_sum`, `laplacian`, `gradient`, `divergence`, `curl_2d`, `curl_3d`.
  `losses/sobolev.rs`: `SobolevLoss<D>` (H1, Hdiv; 2.0.0's quadrature measure / s, which
  is also the step, and eps in `rel`; zero subgradient at an exact match).
  `losses/pointwise.rs`: `PointwiseQuantileLoss`, `mse_loss`. Fixtures
  `losses{1,2,3}d_{f32,f64}` from `tools/parity/generate_losses.py` (beside CM1.1's
  `generate.py`).
- Tests: parity on every `FiniteDiff` operator, H1 and Hdiv (rel, abs; periodic, one-sided,
  mixed; sum, mean), the quantile loss and MSE: f32 ≤ 1.7e-7 (D3 1e-5), f64 ≤ 6e-16 (D3
  1e-12, its own binary as Flex's dtype is process-wide; no FFT, so not `#[ignore]`d).
  `LpLoss::rel` against 2.0.0's: 9e-8 in f32, 6e-10 to 1.9e-9 in f64, 2.0.0's eps of 1e-8
  in the denominator (the crate's has none, CONVENTIONS §11), bounded by 1e-8. A swapped
  axis fails parity. Unit tests: sin within truncation error, one-sided ends exact on
  polynomials, curl ∘ gradient ≈ 0, panics, hand-computed H1, MSE and quantile values,
  exact matches with zero (MSE, Sobolev) or finite (quantile) gradients.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test` (381 passed), `cargo test --features
  datagen` (462 passed), `cargo doc --no-deps`, `generate_losses.py --check` (six fixtures
  the same): all pass. Not run: `--features metal` (no backend-sensitive change).
- Decisions: none. Question for the author in the PR: should CONVENTIONS §11 record the
  2.0.0 losses' quadrature and eps (outside §1–§6, no version bump)?
- Review: plan review PASS (advisories: the lp.rel exception now on the roadmap line, an
  exact-match test for `pointwise.rs`, CM2.5 needs CM1.6a, Panics docs; all done; the two
  harness `allow`s stay until the follow-up below). Code quality APPROVE with findings: F1,
  F2, F5, F8, F9 fixed; F3, F4, F6, F7 to CM1.6b's line.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` bb96d0e and on the
  branch: `forward`, `phase5_epoch`, `gauss_newton_epoch` byte-identical); no existing
  source file changed but `losses/mod.rs`.
- Matrix: `H1Loss`/`HdivLoss`/`PointwiseQuantileLoss`/`MSELoss` and `FiniteDiff` set to
  **have** (the first rows); `LpLoss` stays partial (rel parity up to eps); the
  aggregator and Fourier rows point at CM1.6b and CM1.6c.
- Follow-ups: CM1.6b's line (the review's F3, F4, F6, F7); CM1.6c (`FourierDiff`,
  `non_uniform_fd`); the §11 question.

## 2026-11-25: CM1.3a The parts
- Done: CM1.3 split into CM1.3a (the parts) and CM1.3b (the FNO's block options); CM1.4 now
  needs CM1.3a, CM1.5 also CM1.3b. `layers/channel_mlp.rs` (`ChannelMlpConfig`,
  `ChannelMlp`: 2.0.0's `ChannelMLP`, any rank, the activation a Burn `ActivationConfig`,
  default GELU; `conv1x1`, a kernel-1 `Conv1d` as one matmul), `layers/skip.rs` (`SkipKind`,
  `Skip<R>`: identity, bias-free linear, soft gating), `layers/norm.rs` (`AdaInConfig`,
  `AdaIn`, the embedding a `forward` argument). Instance and group norm are Burn's, tested.
  Seven 2.0.0 fixtures (`channel_mlp{1,3}d`, `linear_skip3d`, `soft_gating2d`,
  `instance_norm1d`, `group_norm3d`, `ada_in2d`), constant initialisations redrawn; the
  harness gains `Take::Transposed` (torch `Linear` weights).
- Tests: the seven parts in f32 (`tests/parity_block_parts.rs`, ≤ 1.9e-7) and f64
  (`tests/parity_block_parts_f64.rs`, ≤ 7.1e-16; none ignored: no FFT); unit tests of each
  module (a channel MLP by hand, soft gating per channel, AdaIN's scale and shift, widths,
  the panics).
- Checks: see the PR (fmt, clippy ×5, `cargo test`, `cargo test --features datagen`,
  `cargo doc`, the bit-identity dumps against `main`, `generate.py --check`).
- Decisions: none.
- Review: plan review PASS (advisories: the plan's `mod` count, the identity skip's
  missing fixture and the 1D–3D reading, now in the plan). Code quality APPROVE with findings:
  F1 `conv1x1` moved to `layers/pointwise.rs` (the FNO's copy goes in CM1.3b); F2 one function
  per case; F4 the width assert in the match, `split_last`; F5 one `FCS` map; F6 docs; F3
  (`flex_f64`, `Precision::suffix`) left to CM1.6b's harness tidy, as the suffix would be
  dead code in some binaries.
- FNO: not touched (new modules only).
- Matrix: `ChannelMLP` partial, skips have, norms partial (no `BatchNorm`), `FNOBlocks` to
  CM1.3b.
- Follow-ups: CM1.3b's line: the FNO's pointwise matmul replaced by
  `layers::pointwise::conv1x1`. One `flex_f64` in `parity_common`: CM1.6b's line (this branch
  adds a fourth copy, `tests/parity_block_parts_f64.rs`).

## 2026-11-25: CM1.6b Aggregators
- Done: `losses/meta_losses.rs`: `WeightedSumLoss`, `FieldwiseAggregatorLoss` (a field is a
  channel range on one axis, prediction and target sliced alike; 2.0.0 reshapes only the
  prediction, the two agree on its one-channel `(N, C)` use), `SoftAdapt`, `Relobralo` (ρ
  from a seeded `ChaCha8Rng`, or replayed by `forward_with_rho`), over `LossFn<R>`
  closures; adaptive weights on the host in f64, constants in the aggregate as under
  2.0.0's `no_grad`. CM1.6a's follow-ups: `Reduction::apply` and `root_zero_safe` in
  `data_losses.rs`, shared by `LpLoss`, `SobolevLoss` and `PointwiseQuantileLoss`; one
  `tests/flex_f64/` for the five f64 binaries (CM1.3a's, merged from `main`, included); `Fixture::tensor(key, device)` public.
  Fixtures `meta_losses_{f32,f64}` from `generate_losses.py`.
- Tests: per step, the aggregate, the weights and d aggregate / d loss of SoftAdapt and
  ReLoBRaLo (with and without weights; ReLoBRaLo also at α 0.9, β 0.5, τ 2, replaying
  torch's draws, both branches of ρ), the weighted sum (default and given weights) and the
  fieldwise loss: f32 ≤ 2.0e-7, f64 ≤ 2.0e-16 (D3 1e-5, 1e-12). Unit tests: the seeded
  draw exact at β = 0 and 1 and reproducible, a hand-computed SoftAdapt step, panics.
- Checks: on the branch merged with `main` (CM1.3a, CO0.2): ran `cargo fmt --check`,
  clippy (default, `--examples`, `--all-targets`, `--features datagen --all-targets`),
  `cargo test` (433 passed), `cargo test --features datagen` (514 passed), `cargo doc
  --no-deps`, all pass; `generate_losses.py --check` (8 fixtures the same) after the
  review fixes. Not run: `--features metal` (nothing backend-sensitive), a
  build without `flex`.
- Decisions: none.
- Review: plan review PASS (advisories: the `#[allow(dead_code)]` on `mod parity_common`
  in the loss binaries kept, as the plan says; `parity_losses_common` behind `flex` in the
  f64 binary, done; weights checked once, done). Code quality APPROVE with findings: F1,
  F2, F3 (weights only), F4–F8, F10 fixed; F9 (one device read per loss per step) left as
  a note, harmless on the CPU.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` 99edf66 and the merged
  branch, each in its own build directory: `forward`, `phase5_epoch`, `gauss_newton_epoch`
  byte-identical). CM1.6a's comparison shared one build directory between `main` and the
  branch, so it did not show this; CM1.6a changed no FNO code.
- Matrix: the aggregator row set to **have**.
- Follow-ups: CM1.6c; the CONVENTIONS §11 question of CM1.6a (#154) stands.

## 2026-11-25: CM1.2 Centred layout, separable, `max_n_modes`
- Done: `SpectralConv::new_separable` (weights `[1, C, modes..]`, an element-wise complex
  product) and `with_modes` (modes below the stored ones: low `0..m`, high the last `m` rows,
  last axis `0..m`), both off by default; the converter `centred_to_corners` of 2.0.0's
  centred weights to corners at fixture load, with `Fixture::replace` (D5), in
  `tests/parity_common/centred_conv.rs`; seven centred fixtures `spectral_conv*_{f32,f64}`.
  `fft_norm="forward"` needs no conversion (one forward and one inverse at the same N).
  2.0.0's centred layer applies `fftshift` twice, so on an odd extent of a non-last axis its
  output spectrum moves by one bin: not representable in corners (numpy check in the plan).
- Tests: six f32 parity tests within D3 (2.6e-7 to 4.0e-7, Flex, M2 Pro), including an odd
  count (7; 5 in 3D), `fft_norm="backward"`, separable and stored (10, 8) used (6, 4); the
  odd extent fails as expected (1.771); unconverted halves fail (1.029); the converter's
  exact values; six layer unit tests; the f64 six `#[ignore]`d (1.5e-7 to 2.7e-7).
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test`, `cargo test --features datagen`,
  `cargo doc --no-deps`, the layer tests and `gpu_parity` under `--features metal` (pass,
  27 and 9; the separable truncation test compares to 1e-6, since Metal rounds the strided
  slice a few ulps apart), `generate.py` (the ten earlier fixtures unchanged); all in the
  task's own build directory. `cargo test --features datagen` failed once on
  `fno::tests::grid::grid_controls_1d` and passed alone (twice) and on a full rerun: it seeds
  Flex's process-wide RNG while other tests draw from it (pre-existing).
- Decisions: D5 signed off 2026-11-25 (#153), applied as signed off.
- Review: plan review PASS (advisories fixed: doc wording, a separable truncation test);
  code quality APPROVE with findings (one presumptive blocker, the file over 1,000 lines with
  its tests, waived; L1, D2 and the doc slip fixed; M1, B1 and the split are follow-ups).
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` and the branch, `cmp`
  same for the forward, the Phase 5-shaped epoch and the Gauss–Newton epoch).
- Matrix: the centred `SpectralConv` row set to partial.
- Follow-ups: in CM1.2's roadmap line (for CM1.5 and CM1.8).

## 2026-11-25: CM1.3b The FNO's block options
- Done: `FNOConfig` gains `activation`, `fno_skip`, `channel_mlp` (`BlockMlpConfig`:
  expansion 0.5, rounded half to even as Python's `round`; skip, default soft gating),
  `norm` (`layers::norm::NormKind`: instance, group, AdaIN) and `preactivation`, each `None`
  the original block. `FNO::fourier_layers` runs 2.0.0's `FNOBlocks` per layer (`post_block`,
  `pre_block`); `FNO::forward_with_embedding` conditions AdaIN. 2.0.0 applies the activation
  twice without MLP or norm; for ReLU the repeat is skipped (`relu ∘ relu = relu`), so the
  original block's ops are unchanged. The FNO's pointwise matmul is `layers::pointwise`'s
  (`conv1x1`, `linear_cf`). Nine `FNOBlocks` fixtures (`generate.py`: the legacy layer with
  `bias=False`; f32 only; AdaIN at one layer and 2 channels for D8); the harness gains
  `load_into_part` (a `PathFilter` to the block's paths).
- Tests: `tests/parity_fno_blocks.rs`, post- and pre-activation for no norm, instance, group
  and AdaIN, plus the repeated tanh, 1D–3D: ≤ 2.3e-6 (D3 1e-5). Unit tests: absent options
  build no new parameters, the options build 2.0.0's layers, half-to-even width, the skipped
  ReLU repeat equals ReLU twice bit for bit, AdaIN needs and uses its embedding,
  `linear_cf` against `Linear::forward`.
- Checks: see the PR (fmt, clippy ×4, `cargo test`, `cargo test --features datagen`,
  `cargo doc`, the bit-identity dumps against `main`, `--features metal` block parity, FNO
  unit tests and `gpu_parity`, `generate.py --check`).
- Decisions: none.
- Review: plan review FAIL → fixed: the channel MLP's width rounded half away from zero, not
  half to even as 2.0.0 (width 5: 3 against 2); advisories (plan text, the ReLU test) done.
  Code quality APPROVE with findings: F1 (post/pre split), F2 (repeat decided at `init`), F3
  (one `fno_skip` helper, `w` documented), F4 (the test map follows the config), F5 (a
  `shortcut:` note on the redraw rule), F6 (plan), F7 (doc) fixed; F8 (struct literals) to
  CM1.5's line.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` 99edf66 and on the branch:
  `forward`, `phase5_epoch`, `gauss_newton_epoch` byte-identical); existing tests edited
  only to complete `FNOConfig` literals with `None` and to call the moved pointwise helpers.
- Matrix: `FNOBlocks` partial (CM1.3b; missing `batch_norm`, `stabilizer`, precision,
  complex data, `fno_skip=None`, the convolution's bias).
- Merge with optimisers CO1.1: its `FNOConfig::activation` (ReLU or GELU, layers and
  projection) is the one activation option; this task's `ActivationConfig` field is dropped,
  2.0.0's repeated activation keys on the block options (so CO1.1's GELU FNO is unchanged),
  and, at the author's request, CO1.1's enum widened: `Tanh`, `Sigmoid`, `Silu`, `LeakyRelu`,
  `Selu`, `Mish`, `HardSwish`, `Softsign`, each against torch (`activations1d`, ≤ 9.4e-8).
- Follow-ups: CM1.5's line (the convolution's bias in the block; the `FNOConfig` literals).

## 2026-11-26: CM2.5 Equation losses (PINO)
- Done: `losses/equation_losses.rs`: `BurgersEqnLoss` (2.0.0's `fdm`, or any `GridDiff`),
  `ic_loss`, `nonlinear_poisson_lhs`, `poisson_interior_loss`, `poisson_boundary_loss`,
  `PoissonEqnLoss` (`points`, 2.0.0's point-list form with the interior derivatives
  supplied; `grid`, the interior residual and the boundary MSE on a grid, which 2.0.0
  lacks). In `differentiation.rs`, `GridDiff` (implemented by `FiniteDiff`) and
  `MatrixDiff`, a differentiation matrix per axis; `MatrixDiff::chebyshev` (behind
  `datagen`) is the crate's Chebyshev path on the CGL grid (CONVENTIONS §12). In
  `pointwise.rs`, `mean_squared_error`, 2.0.0's base loss `F.mse_loss` (the mean over every
  entry, not `MSELoss`). Fixtures `equation_losses_{f32,f64}` from `generate_losses.py`.
- Tests: parity of Burgers (defaults; visc 0.05, domain (2, 3)), IC and the three Poisson
  losses (the left-hand side formed from 2.0.0's autograd derivatives stored in the
  fixture): f32 ≤ 6.9e-8, f64 ≤ 5.3e-16 (D3 1e-5, 1e-12); swapped Burgers axes fail (> 0.1).
  Unit tests (f32, Flex, M2 Pro): `MatrixDiff` with periodic central-difference matrices
  equals `FiniteDiff` (≤ 9.8e-8); second-order convergence of the grid Poisson loss (MSE
  ratio 17.1 for h halved); Chebyshev at 17 nodes 5.6e-11 against finite differences at
  65 points 5.4e-5; exact on a cubic; gradients through Burgers, the grid loss and
  `MatrixDiff`; panics.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test` (474 passed), `cargo test --features
  datagen` (561 passed), `cargo doc --no-deps`, `generate_losses.py --check` (the ten
  fixtures the same); all pass, in the task's own build directory. Not run: `--features
  metal` (nothing backend-specific beyond matmul and slicing).
- Decisions: none.
- Review: plan review FAIL on one blocker (a `clippy::type_complexity` error under
  `datagen`), fixed; advisories (panics documented, shape assert) fixed. Code quality
  BLOCKED (the same clippy error) → APPROVE with findings (r2): F1–F5, F7 and the nits
  fixed; r2's R2 and R4 fixed, R1 mostly (one Laplacian fold for `GridDiff`; `FiniteDiff`
  keeps its own `partial_sum`); left: `generate.py`'s own provenance block, the argument
  order of `PoissonEqnLoss::points`.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` 6ea636b and the branch,
  each in its own build directory: `forward`, `phase5_epoch`, `gauss_newton_epoch` `cmp`
  same).
- Matrix: the equation-loss row set to partial (the `autograd` method with CM3.4).
- Follow-ups: CM3.4's line (2.0.0's `autograd` method on point clouds).

## 2026-11-26: CM1.4 Lifting, projection and embeddings
- Done: `layers::embedding`: 2.0.0's `GridEmbeddingNd` (any rank and boundaries, `j / s`
  without the endpoint, axis order), `SinusoidalEmbedding` (`transformer`, `nerf`; sin and
  cos interleaved), `RotaryEmbedding2d` with `rotate_half`, `apply_rotary_pos_emb`,
  `apply_2d_rotary_pos_emb`; each parameter-free, so its own `Config`. `FNOConfig` gains
  `lifting_channel_ratio` (`fc0` `(C + D) → L`, the activation, `lifting_out` `L → W`,
  `L = int(r · W)`; 0 keeps one layer), `projection_channel_ratio` (`fc1`'s width instead of
  128) and `positional_embedding` (`GridNd`, or `Disabled` for 2.0.0's `None`), each `None`
  today's model. Sinusoidal and rotary stay standalone: 2.0.0's FNO does not use them.
- Tests: `tests/parity_embeddings.rs`, eight f32 fixtures (the four `FNO`s with
  `n_layers=0`: 1D defaults, 2D ratio 0 and 1.5 with tanh, 3D without a grid, 2D with
  boundaries; the grid alone; both sinusoidal kinds; rotary): ≤ 7.8e-7 (D3 1e-5).
  `_f64.rs`: the FNO without a grid at 1.7e-16; seven `#[ignore]`d with their errors
  (1.6e-6 to 5.0e-10), as 2.0.0 builds its grid and frequencies in f32. Unit tests: the
  widths truncate as Python's `int`, `Disabled` lifts C channels, absent options build
  today's layers, the zero-width and wrong-rank panics, `rotate_half` and the grid by hand.
- Checks: see the PR (fmt, clippy ×4, `cargo test`, `cargo test --features datagen`,
  `cargo doc`, `generate.py --check`, the bit-identity dumps, `--features metal`).
- Decisions: none. Question for sign-off: a sentence in CONVENTIONS §2 naming the opt-in
  `GridNd` grid.
- Review: plan review PASS (advisories: the plan's departures noted, a doc index made
  clear; the f64 fixture idea to CM1.5's line). Code quality APPROVE with findings: F2 (one
  coordinate-channel count) and F3 (`lifting_out`, before it became a checkpoint path)
  fixed; F1 (one grid builder) and F4 (shared parity helpers) to CM1.5's line.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` cb7265d and the branch:
  `forward`, `phase5_epoch`, `gauss_newton_epoch` byte-identical); existing tests edited only
  to complete `FNOConfig` literals with `None`.
- Matrix: `GridEmbeddingND` and `SinusoidalEmbedding`/`RotaryEmbedding2D` rows have; `FNO`
  partial, noting the new options.
- Follow-ups: CM1.5's line (F1, F4, f64 fixtures with f64 constants).

## 2026-11-26: CM1.6c Fourier and non-uniform derivatives
- Done: `losses/differentiation.rs`: `FourierDiff<D>` (`l`, 2.0.0's `L`), any order by a
  per-axis `rfft`/`irfft` with (i k)ᵖ, k = 2π m / L, the odd-order Nyquist multiplier 0
  (equal to 2.0.0's `fftn` and real part for a one-axis derivative). `GridDiff` now carries
  `dx`/`dy`/`dz`, `partial_sum`, `laplacian`, `gradient`, `divergence`, `curl_2d`, `curl_3d`
  for every grid operator (moved from `FiniteDiff`, bodies unchanged). New
  `losses/non_uniform_fd.rs`: `NonUniformFd` (2.0.0's arguments and defaults), `stencils`
  on the host in f64 (k nearest points; minimum-norm weights by QR of Aᵀ as gelsy, or 2.0.0's
  ridge system by Cholesky), `Stencils::apply` on any device with gradients to the values.
  Fixtures `derivatives_{f32,f64}` from `generate_losses.py` (now writing every array
  C-contiguous; the existing fixtures unchanged).
- Tests: parity of `FourierDiff` 1D–3D (orders 1–3 per axis, Laplacian, gradient, divergence,
  curl; grids 32, 16 × 15, 8 × 6 × 5): f32 ≤ 4.9e-7; f64 `#[ignore]`d, 4.0e-7 (Flex's f32
  twiddles, D3 as amended). `non_uniform_fd` (2D default, radius 0.2, ridge; 3D 7
  neighbours): f32 ≤ 6.3e-7, f64 ≤ 1.2e-15; the ridge case (condition ≈ 5e6, 2.0.0's own f32
  result 4.0e-2 from its f64) f32 against the f64 reference 7.3e-8, f64 6.4e-11 ≤ 1e-9. A
  swapped-axis control fails (> 0.1). Unit tests: Fourier exact on a trigonometric
  polynomial (n = 15, 16), the Nyquist mode, panics; stencils exact on affine functions (both
  solvers), the minimum-norm weights against Aᵀ(AAᵀ)⁻¹b, the radius mask, the gradient to the
  values against the weights, panics.
- Checks: see the PR (fmt, clippy ×4, `cargo test`, `cargo test --features datagen`,
  `cargo doc`, `generate_losses.py --check`, the bit-identity dumps against `main`). Not run:
  `--features metal` (nothing backend-specific beyond Burn's `rfft`/`irfft`, `select`).
- Decisions: the ridge case's bounds (f32 against 2.0.0's f64 reference within D3; f64
  within 1e-9, not 1e-12) signed off 2026-11-26 by the author: accept.
- Review: plan review PASS (advisories fixed: plan text, the gradient test, the tie note).
  Code quality APPROVE with findings: F1 (`partial_sum` on `GridDiff`), F2 (one
  vector-calculus check), F3 (the ridge reference explicit), F4, F5 (`Stencils`), F8
  (`FourierDiff`'s `partial` in its trait impl), F10, F11 fixed; F6 (one factorisation per
  point), F7 (an enum for the solver), F9 (the ridge solve by QR) left, optional, in the PR.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` and the branch, `cmp`).
- Matrix: `FourierDiff` partial, `non_uniform_fd` have.
- Follow-ups: CM2.4's line (`use_fc`, `low_pass_filter_ratio`, the mixed derivative).

## 2026-11-26: CM1.5a Whole-FNO parity: defaults and block sweeps
- Done: CM1.5 split into CM1.5a–d (roadmap). `FNOConfig` gains `conv_bias` (2.0.0's
  `SpectralConv` bias, `[W]` per layer in `FNO::conv_biases`, added before the norm, drawn
  as 2.0.0's), `separable`, `max_modes` (2.0.0's `max_n_modes`, per corner) and
  `tanh_stabilizer` (2.0.0's `stabilizer="tanh"`, on the convolution's input only), each
  `None` today's model; one `FNO::spectral` helper used by both block forms. Six sweep
  fixtures from `generate.py` (`SWEEPS`, f32; its redraw now skips complex weights, the
  existing fixtures unchanged). Test harness: `tests/parity_common/fno.rs` (the whole-FNO
  map, centred weights converted per layer, D5) and `fno_map.rs` (2.0.0's defaults, the
  lifting/projection and block-part maps, the permutes) shared by the FNO-family binaries;
  `Fixture::open_as`, `check_d3`, `centred_to_corners` and `Fixture::replace` in `mod.rs`
  (CM1.4's F4).
- Tests: `tests/parity_fno.rs`: 2.0.0's defaults `fno1d` (Burgers-shaped) 3.5e-7, `fno2d`
  (Darcy-shaped) 4.1e-7; sweeps `fno3d` 4.5e-7, `fno2d_instance_pre` 6.3e-7,
  `fno1d_group_skips` 2.6e-7, `fno2d_separable` 8.1e-7, `fno2d_odd_stabilizer` 1.8e-6,
  `fno1d_pre_no_mlp` 3.4e-7 (D3 1e-5, f32, Flex, M2 Pro); the stabiliser left off fails at
  1.4e-3; swapped corners fail (control). `_f64.rs` `#[ignore]`d: 1.2e-8, 3.8e-9. Unit tests
  (`models/fno/tests/spectral.rs`): options off build today's parameters, the bias's shape,
  separable and `max_modes` storage, the two `max_modes` panics.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test` (546 passed), `cargo test --features
  datagen` (633 passed), `cargo doc --no-deps`, `generate.py --check` (every fixture the
  same), the bit-identity dumps, `cargo test --features metal --test gpu_parity` (see the
  PR).
- Decisions: none. Question for sign-off: 2.0.0's `fno_skip=None` (no FNO skip) is not
  representable, since `FNOConfig::fno_skip: None` is the original 1×1 convolution; add it?
- Review: plan review PASS (advisories: the off value of `max_modes` and its wrong-rank panic
  tested). Code quality APPROVE with findings: F1, F2, F3, F5, F9, F10, F12 fixed; F4, F6, F7
  to CM1.5d's line; F8 (the struct literals) already there; F11 accepted (integration tests
  cannot see the crate's `pub(crate)` permutes).
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` 73afdd3 and the branch,
  before and after the review fixes: `forward`, `phase5_epoch`, `gauss_newton_epoch` `cmp`
  same); existing tests edited only to complete `FNOConfig` literals with `None`.
- Matrix: `FNO` (CM1.5a–c), centred `SpectralConv`, `FNOBlocks` rows updated.
- Follow-ups: CM1.5b (padding, resampling), CM1.5c (batch norm; `fno_skip=None` on the
  author's answer), CM1.5d's line (F4, F6, F7 with the earlier tidies).

## 2026-11-27: CM3.6a Tensor GaLore projector, real tensors
- Done: CM3.6 split 2026-11-27 into CM3.6a (real tensors) and CM3.6b (complex tensors: 2.0.0
  decomposes the centred `cfloat` spectral weight with a complex SVD; Burn has none, and the
  crate's corners are real `weights_re`/`weights_im`). New `optim/galore.rs` (imports nothing
  from `models/` or `training/`): `GaLoreRank` (`Fraction`, `Uniform`, `PerMode`; tensorly's
  `validate_tucker_rank`, bisection for brentq, round half to even), `TensorGaLoreConfig`
  (`update_proj_gap` 200, `scale` 1.0), `TensorGaLoreProjector<D>` (`project`,
  `project_back`, `factors`), `tucker_factors` (tensorly's HOOI with SVD initialisation, 100
  sweeps, tol 1e-4, `svd_flip` signs, Burn's host `svd`). As 2.0.0 the factors are computed
  once, on the first `project`, and never refreshed (so `update_proj_gap` gates only the
  first call, and `warm_restart`/`tucker_n_iter_max` never act; not offered). `SVD_SWEEPS`
  moved to `optim/mod.rs`, shared with SOAP (value unchanged). Fixtures `galore_{f32,f64}`
  from the new `tools/parity/generate_galore.py` (the existing fixtures unchanged by
  `--check`). Not wired into training: what wiring needs is in the plan ("Wiring later").
- Tests: parity (`tests/parity_galore{,_f64}.rs`) of the ranks, factors, `project`,
  `project_back` and the second call at the gap with the first factors: f32 matrix 3.6e-7,
  tensor4 6.9e-7, fraction 5.0e-6 (half of D3: the fraction case's fifth mode-0 vector is the
  least separated); f64 ≤ 3.3e-15, running (no FFT). Control: another gradient's factors fail
  (> 0.1). 13 unit tests: ranks, orthonormal factors and the sign rule, full-rank round trip,
  an exact Tucker tensor reproduced, no refresh, the panics (gap, rank bounds incl.
  rₖ > ∏_{j≠k} rⱼ, `project_back` first, a zero gap).
- Checks: see the PR (fmt, clippy ×4 incl. datagen, `cargo test`, `cargo test --features
  datagen`, `cargo doc`, `generate_galore.py --check`, `generate.py`/`generate_losses.py
  --check`). Not run: `--features metal` (no backend-specific op; the SVDs run on the host).
- Decisions: none. Question for sign-off: add 2.0.0's evidently intended periodic refresh
  (new factors every `update_proj_gap` steps, `warm_restart` seeding the HOOI) as an option,
  off by default?
- Review: plan review PASS with advisories (rank bound rₖ ≤ ∏ rⱼ checked up front, zero gap
  rejected, matrix figure, plan text, soap scope noted: all fixed). Code quality APPROVE with
  findings: F1 (fixed-size ranks and factors), F2/F3 (named directions, private), F4 (zero
  gradient documented), F5 (shared `SVD_SWEEPS`), F9 (named bisection count) fixed; F6 (one
  test RNG for `optim/`), F7 (generator helpers into `generate.py`), F8 (parity cases from
  the sidecar) left, in the PR.
- FNO: not touched (new module; `optim/soap` only imports the moved constant).
- Matrix: `TensorGaLoreProjector` partial (real tensors; CM3.6b).
- Follow-ups: CM3.6b (roadmap line); the refresh question; the wiring (an AdamW arm, after
  CO1.5).

## 2026-11-27: CM0.6 Tidy after the generic stack
- Done: the CM0.3 review's F1–F4. The FNO wrappers are retired and the generic names are
  the API: `train_fno` → `train::<FNO<R>, R, RM1, _>`, `build_training_components` →
  `build_components::<FNO<R>, …>`, `RunDir::load_fno` → `load_model::<FNO<R>>`,
  `RunDir::checkpoint::<R>` → `checkpoint_of::<FNO<R>>`, `Checkpoint<R>` →
  `OperatorCheckpoint<FNO<R>>` (retired, not deprecated: clippy's `-D warnings` would make
  every deprecated call an error anyway). `EpochObserver<'a, M>` (no dead `R`);
  `FnoResidual` → `GridResidual`; the four `#[cfg(test)]` import shims moved into their test
  modules (the author's answer of 2026-11-25). `NpzFileReader::names()`, and the parity
  harness reads the names from it (CM0.5's F1). Callers moved in `src/`, `examples/`,
  `tests/`, `spikes/fno3d_cost` and `spikes/linalg`; root `CLAUDE.md`'s Layout updated. F5
  (the trainer's test module) was done by optimisers CO1.5 (#176); its review findings on
  that file are optional task CO1.6.
- Tests: `tests/fno_bit_identity.rs` on the generic names (all on `main` since CO2.1) and a
  fourth case, `lbfgs_epoch` (one L-BFGS epoch of a tiny FNO, checkpoint, reload, predict).
  Existing tests changed only in renamed calls, moved imports and comments.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo check -p fno3d-cost-spike -p linalg-spike
  --all-targets`, `cargo test` (556 passed), `cargo test --features datagen` (643 passed),
  `cargo doc --no-deps` (no warnings); `fno_bit_identity` in release on an export of `main`
  b2aa523 and on the branch: `forward` (65,536 bytes), `phase5_epoch` (28,481,592),
  `gauss_newton_epoch` (22,476), `lbfgs_epoch` (17,112) `cmp` identical. Not run:
  `--features metal` (names only, nothing backend-specific).
- Decisions: none taken in the task. The PR's two questions, answered by the author
  2026-11-27: retire `Operator::NAME` in favour of `OperatorConfig::KIND` as a follow-up
  (CM0.7); drop `TrainingComponents`' `M = FNO<R>` default together with CO1.6's move of
  `train_built` (CO1.6's line).
- Review: plan review PASS (advisories: the historical `spikes/linalg/REPORT.md` and two test names keep `train_fno`/`load_fno`, left); code quality APPROVE with findings: F3 (doc wraps) and
  F5 (one import) fixed; F1 a question; F2 (the session tuple spelt three times in
  `examples/train`, pre-existing) and F4 (two test names keep the old names; `super::train`
  where a local shadows it) left, in the PR.
- FNO: unchanged bit for bit (the four dumps above against `main`).
- Matrix: `Trainer` row names `train`.
- Follow-ups: CM0.7 (retire `Operator::NAME`); CO1.6 (optional; its line in `docs/optimisers/roadmap.md`) also takes the
  old F6 in `trainer/tests.rs` (the training config passed as the data config at four
  sites), the test name `train_fno_none_matches_identity_path`, and the dropped `M = FNO<R>`
  default.

## 2026-11-27: CM1.5c Batch norm, and no FNO skip
- Done: `NormKind::Batch` (Burn's `BatchNorm`: torch's eps, momentum and initial values;
  the running statistics without autodiff, as torch's eval) and, on the author's answer to
  CM1.5a's question 1, `SkipKind::Disabled` (2.0.0's `fno_skip=None`): `SkipKind::init`
  returns an `Option`, and `FNOConfig::fno_skip: Some(Disabled)` builds neither a skip nor
  `w` (`fno_skip: None` is still the 1×1 convolution with bias). Two f32 fixtures from
  `generate.py` (`BATCH_NORM`, the running statistics redrawn, the variance positive;
  integer `num_batches_tracked` left out of the fixture). The author's M1-gate rule for
  boolean options recorded on CM1.5d's line.
- Tests: `tests/parity_fno.rs`: `fno2d_batch_norm` 1.5e-6, `fno1d_pre_no_skip` (batch norm,
  pre-activation) 3.0e-7 (D3 1e-5, f32, Flex, M2 Pro); the first two norms' running
  variances swapped fail (control). Unit tests: the batch norm's initial values and its eval
  closed form; `Disabled` builds nothing; an `FNO` with it has no `w` and runs.
- Checks: ran `cargo fmt --check`, clippy (default, `--examples`, `--all-targets`,
  `--features datagen --all-targets`), `cargo test` (562 passed), `cargo test --features
  datagen` (653 passed), `cargo doc --no-deps`, `cargo test --features metal --test
  gpu_parity` (9) and `--test parity_fno` (12), `generate.py --check` (72 fixtures the same).
  One `cargo test` run failed `training::trainer::tests::lbfgs_smoke_run_resumes_exactly`
  (CO2.1's; train L² rose over three epochs); it passed alone three times and in the next
  full run: flaky under parallel tests, outside this task (`training/`), reported in the PR.
- Decisions: the author's of 2026-11-27 (CM1.5a's questions 1 and 2), recorded on CM1.5c's
  and CM1.5d's lines.
- Review: plan review PASS (advisories fixed: the control's wording, the initial running
  statistics asserted, the frozen-layer wording). Code quality APPROVE with findings: F2
  (indexing keeps a mismatch a panic), F3 (training hazards in `Norm::Batch`'s rustdoc and
  the roadmap), F4 (one remap helper), F5 (`named_buffers`, `SWEEPS` defined once), F6
  fixed; F1 (`SkipKind::init`'s `Option` and the `.unwrap()`s in tests) kept, with
  `Some(Disabled)` documented on the channel MLP's skip.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` f7e769a and the branch,
  separate target directories, `forward`, `phase5_epoch`, `gauss_newton_epoch` `cmp` same).
- Matrix: `FNO`, `FNOBlocks`, `skip_connection`, the norms rows.
- Follow-ups: training with batch norm (CM1.5c's line: Burn's biased running variance,
  Gauss–Newton, L-BFGS, data parallel), a task only if a batch-norm model is trained.

## 2026-11-27: CM1.5b Domain padding and resampling
- Done: `FNOConfig::domain_padding` (2.0.0's `DomainPadding`: a fraction per axis,
  `round(f · s)` zeros on both ends after the lifting, cropped by `round(p · r)` per side;
  all-zero fractions are none, as 2.0.0), `FNOConfig::resolution_scaling_factor` (per layer,
  per axis), `FNO::forward_with_output_shape` (2.0.0's tuple `output_shape`, the last layer);
  `SpectralConv::forward_to` (the output size: the spectrum trimmed or zero-padded at the end
  of each axis, torch's `irfftn(s=…)`, scaled by `N_out / N_in` to 2.0.0's forward-norm
  amplitude; at the input's size the same operations as `forward`); `layers::resample`
  (2.0.0's `resample`: linear 1D and bicubic 2D through Burn's `interpolate` with
  `AlignCorners`, a Fourier resize for three or more axes). CONVENTIONS §3's `padding` is
  rejected with scaling or an output shape, and domain padding with scaling in an FNO of
  more than one layer (2.0.0 runs padding with scaling only in a one-layer FNO).
- Tests: `tests/parity_fno.rs`, eight new f32 fixtures from `generate.py` (`SWEEPS`):
  `fno1d_padding` 1.5e-7, `fno2d_padding` 3.6e-7, `fno3d_padding` 3.7e-7, `fno1d_scaling`
  1.5e-7, `fno2d_scaling` 4.6e-7, `fno3d_scaling` 6.1e-7, `fno2d_padding_scaling` 1.1e-6,
  `fno2d_output_shape` 6.0e-7 (D3 1e-5, Flex, M2 Pro; also within D3 on Metal). Controls:
  the padding fixture without its padding fails (test); by hand, once, a symmetric spectrum
  resize instead of torch's end trim fails `fno2d_scaling` 7.2e-3, `fno3d_scaling` 8.4e-3,
  `fno2d_padding_scaling` 2.7e-2 (1D unaffected: the rfft axis only). Unit tests:
  `resample` (identity, exact on a line, a band-limited 3D signal kept, the panic),
  `forward_to` at the input size bit for bit `forward`, the FNO's shapes and every new panic
  (`models/fno/tests/resolution.rs`).
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`,
  `--features metal` for `parity_fno`, the new unit tests and `gpu_parity`, `generate.py
  --check` (every fixture the same), the bit-identity dumps: all passed (see the PR).
- Decisions: answered 2026-11-27 by the author (#183): (1) yes, CONVENTIONS §4's
  verification gains `fno3d_scaling_matches_2_0_0` for the DC and Nyquist imaginary parts
  (no convention change, no `CONVENTION_VERSION` bump); (2) reject scaling with domain
  padding beyond a one-layer FNO, as 2.0.0 effectively does (`init` panics; tests
  `domain_padding_with_{two_scaled_layers,one_scaled_layer_of_two}_panics`).
- Review: plan review PASS with advisories (the F1 fix committed; CONVENTIONS §4 cited for the
  amplitude; "as in 2.0.0" reworded; the hand control recorded here; the §4 entry asked).
  Code quality BLOCKED (F1: §3's `padding` with scaling or an output shape cropped to the
  wrong size), fixed; r2 APPROVE with findings: R2-4 (all-zero padding), R2-5 (matrix text)
  fixed; F2, F3, F6, R2-1 to CM1.5d's line; R2-3 goes with R2-1.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` f7e769a and the branch:
  `forward`, `phase5_epoch`, `gauss_newton_epoch` `cmp` same); existing tests edited only to
  complete `FNOConfig` literals with `None`.
- Matrix: `FNO`, centred `SpectralConv`, `DomainPadding` (have), `resample` (partial),
  `validate_scaling_factor` rows updated.
- Follow-ups: CM1.5d's line (F2, F3, F6, R2-1).

## 2026-11-27: CM3.6b Tensor GaLore projector, complex tensors
- Done: `optim/galore.rs` takes complex gradients: `ComplexTensor<D>` (`re`, `im`), and the
  projector and `tucker_factors` generic over a sealed `GaLoreTensor<D>` (real `Tensor<D>`,
  factors `Tensor<2>`; `ComplexTensor<D>`, factors `ComplexTensor<2>`), so the HOOI exists
  once; `TensorGaLoreConfig::init::<D, T>()`. Complex: conjugate-transpose mode products,
  √Σ|x|² norms, a host one-sided Jacobi SVD in f64 on `num_complex::Complex64` (Burn's QR `svd` of the real embedding
  stalls in f64 on the paired singular values), each column turned to LAPACK `gesdd`'s phase
  (first entry of v real when m ≥ n, of u when m < n), then tensorly's `svd_flip` with
  `torch.sgn` (which doubles the phase rather than removing it). 2.0.0 fails on `cdouble`;
  here f64 complex works. Fixtures `galore_complex_{f32,f64}` (f64 from tensorly's `tucker`
  with 2.0.0's transforms); the real fixtures unchanged.
- Found: where a sweep's unfolding is tall, 2.0.0's complex factors are ill-conditioned (the
  phase turns every sweep; a 1e-7 change of the gradient moves them by O(1), in complex128
  too). The `matrix` case is compared up to phase (subspaces, `back`, `low2` taken back).
- Tests: parity f32 against 2.0.0: `tensor4` 1.3e-6, `fraction` 7.0e-6, `matrix` (up to
  phase) 4.4e-7; f64 against tensorly: 7.0e-15, 1.5e-14, 2.7e-15 (D3). Control: another
  gradient's factors fail. 8 new unit tests: the Jacobi SVD (orthonormal, spans, repeated
  singular values), the phase invariant phase(u_max) = 2 phase(w), orthonormal factors, round
  trip, an exact complex Tucker tensor, a real tensor taken as complex gives the real factors.
  CM3.6a's real parity unchanged (3.6e-7, 6.9e-7, 5.0e-6; f64 ≤ 3.3e-15).
- Checks: see the PR (fmt, clippy ×4 incl. datagen, `cargo test`, `cargo test --features
  datagen`, `cargo doc`, `generate_galore.py --check`, `generate.py`/`generate_losses.py
  --check`). Not run: `--features metal` (the SVD and phases run on the host).
- Decisions: the author, 2026-11-27: parity up to phase where 2.0.0's complex factors are
  ill-conditioned (tall unfoldings) accepted, the factors being defined only up to phase;
  `num-complex` added as a direct dependency, pinned to the locked 0.4.6 (the lock gains
  only the edge).
- Review: plan review FAIL → fixed (the harness's `complex_tensor` lacked its dead_code
  allow, so clippy `--all-targets` failed; advisories: a zero phase reference now panics,
  stale comments fixed, `init::<D, T>()` accepted, the thin f32 margin on `fraction` noted).
  Code quality APPROVE with findings: F1, F2, F4, F7, F10 fixed (one generic mode-product
  loop over a sealed `GaLoreMatrix`, the complex SVD in `galore/complex_svd.rs`, named
  `to_low_rank` / `to_full_rank`); F3 (`num-complex` for `Cx`) done on the author's yes; F5, F6, F8, F9 left, in the PR.
- FNO: not touched (`optim/galore*` and tests only).
- Matrix: `TensorGaLoreProjector` have.
- Follow-ups: CM3.6c (the refresh, #178); the wiring (an AdamW arm) may warn on tall
  unfoldings.

## 2026-11-27: CM0.7 Retire `Operator::NAME`
- Done: `Operator` has no `NAME`; the operator's registry name is its config's
  `OperatorConfig::KIND` only. `NAME` had no reader outside two test asserts: the trait test
  reads `<<FNO<3> as Operator>::Config as OperatorConfig>::KIND`; the registry's assert,
  always true once `type Config = FNOConfig` compiles, is dropped (review F1). Root
  `CLAUDE.md` and the `BaseModel` row of `feature-matrix.md` updated.
- Tests: `fno_through_the_trait_is_the_fno` (the kind through the trait is `"fno"`),
  `kinds_lists_every_variant`; `grep -rnw NAME src examples tests spikes`: no reader.
- Checks: fmt, clippy ×4 (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo doc --no-deps`, `cargo test` (624 passed), `cargo test --features
  datagen` (712 passed): all passed. Not run: `--features metal` (no backend-sensitive code).
- Decisions: none (the author's decision of 2026-11-27 on #180 carried out).
- Review: plan review PASS, no findings. Code quality APPROVE with findings: F1 (a
  tautological assert) fixed.
- FNO: unchanged bit for bit (`fno_bit_identity --ignored`, release, on `main` 9b0337d and
  the branch: `forward`, `phase5_epoch`, `gauss_newton_epoch`, `lbfgs_epoch` `cmp` same);
  `model_cfg.json` writing and reading untouched (by `KIND`, as before).
- Matrix: `BaseModel` row (CM0.7 added).
- Follow-ups: none.

## 2026-11-27: CM3.6c Periodic factor refresh (opt-in)
- Done: `TensorGaLoreProjector::with_refresh(bool)`: on, `project` recomputes the Tucker
  factors from its gradient (a fresh `tucker_factors`) at every `iter` that is a multiple of
  `update_proj_gap`, GaLore's intended schedule; off (the default), 2.0.0's behaviour, the
  factors made once. The option sits on the projector, not as a `TensorGaLoreConfig` field,
  so the parity harness's config literals stay unedited. 2.0.0's `warm_restart` and
  `tucker_n_iter_max` are still not offered (no reference for their values).
- Tests: `check_refresh_schedule` (gap 2, a new gradient at `iter` 0..=4): on, the factors
  change at 0, 2, 4 (bit for bit `tucker_factors` of that step's gradient) and stay bit for
  bit at 1, 3; off (`init()` alone), never change. Real and complex
  (`factors_refresh_every_gap_when_on`, `complex_…`, `factors_are_not_refreshed`,
  `complex_…`). The "on" tests fail with the refresh disabled. `tests/parity_galore*.rs`
  and `parity_galore_common/` unedited, passing.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`: all
  passed. Not run: `--features metal` (no device code changed).
- Decisions: none (the refresh, off by default, is the author's of 2026-11-27).
- Review: plan review PASS with two advisories (the plan's wording of the failing assertion;
  `update_proj_gap`'s doc now names the refresh period), both fixed. Code quality APPROVE with
  findings: F1 (the helper's projector and its flag could disagree), F2 (repeated test
  set-up), F3 (the gap comment) fixed; F4 (the option on the projector, not the config) to
  CM1.7's line.
- FNO: not touched (`optim/galore*` only).
- Matrix: `TensorGaLoreProjector` row notes the refresh.
- Follow-ups: CM1.7's line (the refresh moves into AdamW's config when GaLore is wired;
  code-quality F4).

## 2026-11-27: CM1.5d The FNO's config, padding and grid
- Done: CM1.5d split into CM1.5d–f (the FNO; the spectral layer and FFTs; the parity
  harness). `FNOConfig`'s rustdoc states the author's M1-gate rule (every later option an
  `Option`, a boolean one `Option<bool>` with `None` meaning `false`; all four already were).
  One padding in `FNO`: `pads` gives `(lo, hi)` per axis, CONVENTIONS §3's `(0, p)` plus
  2.0.0's `(round(f · s), round(f · s))`, one `pad`, one `slice` (`crop_ranges`: `round(d · r)`
  per side for domain padding, as 2.0.0, and §3's `p` changing no extent under scaling); the
  asserts "domain_padding and padding are exclusive" and "padding with
  resolution_scaling_factor" gone; kept: domain padding with scaling in a one-layer FNO
  (#183), no padding with an output shape. `layers::embedding::coordinate_channels`, shared
  by `FNO::grid_cl` and `GridEmbeddingNd::grid`. The `FNOConfig { .. }` literals of `src/`
  (outside `training/`), the tests and the examples now `FNOConfig::new(..).with_*`; every
  example states its width and layers and keeps its commented options.
- Tests: `models/fno/tests/config.rs` (a Phase 5 `model_cfg.json` verbatim: every newer
  option `None`, the forward bit for bit `FNOConfig::new`'s); `padding.rs`
  `padding_with_domain_padding_pads_both` (the `cat`/`narrow` reference `Both(2, 5)`,
  controls `End(3)`, `Both(2, 2)`); `resolution.rs` `padding_with_scaling_crops_the_scaled_padding`,
  `padding_with_scaling_keeps_the_unpadded_extents` (5 at 1.5, 7 at 1.5 twice: the
  review's F1 cases); the two exclusivity panic tests replaced by these.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`, `--features mlflow --all-targets`), `cargo test`, `cargo test --features
  mlflow --lib tracking`, `cargo doc --no-deps`, the bit-identity dumps; `--features metal`
  for `parity_fno`, `parity_embeddings`, `gpu_parity` and the FNO unit tests (see the PR).
  `cargo test --features datagen` ran in the plan review (before the F1 fix; no datagen
  code changed).
- Decisions: none.
- Review: plan review PASS (advisories: a stale reason in `forward_with_output_shape`'s doc,
  fixed; the extents with rounding, fixed as F1). Code quality APPROVE with findings: F1
  (padding with scaling one cell off the unpadded extents) fixed, F2 (pads as one array, no
  per-forward `Vec`) fixed, F5, F6 (examples' rule) fixed; F3 left (the output-shape assert
  reads as before), F4 not possible (`modes` is a required field, no `with_modes`). The
  `mlflow` test module on `main` had a stale literal (`tracking/builder.rs`), fixed here.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` 9b0337d and the branch:
  `forward`, `phase5_epoch`, `gauss_newton_epoch`, `lbfgs_epoch` `cmp` same).
- Matrix: `FNO`, `DomainPadding` rows.
- Follow-ups: CM1.5e, CM1.5f (roadmap lines).

## 2026-11-27: CM1.5f The parity harness
- Done: test code only. `tests/parity_common/biased_conv.rs`: `BiasedConv` (a
  `SpectralConv` and a bias, 2.0.0's layer shape) and `run`, shared by `legacy_conv.rs` and
  `centred_conv.rs` (CM1.2 M1), each `check` now `check_d3`. `load_into` and
  `load_into_part` take the fixture's `Conversion`s for that load; `Fixture::replace` and its
  map gone, `Fixture`'s fields private (CM1.2 B1); new checks: a map name the fixture lacks
  after conversion, a conversion of a missing parameter, a part shadowing a parameter.
  `fno::output`'s hook replaced by `fno::load` → `Load { map, converted }` and `Load::run`,
  which a control edits (CM1.5a F6). `Fno1dRef` (`parity_common/fno1d.rs`,
  `tests/parity_fno1d{,_f64}.rs`) deleted, its checks ported to the library `FNO` in
  `tests/parity_fno.rs` (CM1.5a F4); the perturbed weight is now a converted bias + 1e-3.
- Tests: every parity binary with `--include-ignored --nocapture` on `main` and the branch,
  the printed errors diffed: identical but for the two deleted `Fno1dRef` lines, whose
  fixtures give the same errors through `parity_fno` (3.514e-7) and `parity_fno_f64`
  (1.211e-8). Every control still fails D3 with `main`'s error; `parity_fno` 21 → 31 tests
  (7 ported, 3 new rejections).
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`: all
  passed (the plan review re-ran them in release on the final commit). Not run:
  `--features metal`, `gpu_parity` (no `src/` change).
- Decisions: none.
- Review: plan review PASS (advisories: the plan's M1 label and its record of the review
  fixes, fixed). Code quality APPROVE with findings: F1 (one biased pipeline), F2
  (`Conversion` a struct), F3 (a part shadowing a parameter), F5 (doc line widths) fixed; F5's
  path `conv_biases.0` is the library `FNO`'s, kept; F4 (the harness's own unit tests in
  `parity_fno`) accepted as is.
- FNO: not touched; `fno_bit_identity`'s four dumps (`forward`, `phase5_epoch`,
  `gauss_newton_epoch`, `lbfgs_epoch`) `cmp` equal to `main`'s.
- Matrix: no rows (test harness).
- Follow-ups: none.

## 2026-11-27: CM1.5e The spectral layer and the FFTs
- Done: `layers/spectral_convolution.rs` (1,157 lines) split as `optim/soap/` is:
  `spectral_convolution/mod.rs` (536) and `tests.rs` (CM1.5b F6). `fft_ctensor` and
  `ifft_ctensor` free `pub(crate)` functions in `utils/fft.rs`, bodies unchanged; `resample`
  no longer calls into `SpectralConv` (F2). `ifft_ctensor_to(re, im, in_dims, out_dims)`: the
  inverse to `out_dims` scaled by `N_out / N_in`, called by `SpectralConv::forward_to` and
  `resample`'s Fourier resize, each keeping its own spectrum resize and same-size early
  return (F3). No public API change.
- Tests: the spectral layer's tests moved unchanged in body; the FFT round trips and the host
  DFT at Bluestein sizes moved to `utils/fft.rs` (one helper renamed
  `fftn_round_trip_check`); new `ifft_ctensor_to_keeps_a_constant_and_is_the_inverse_at_the_same_size`.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`, the
  bit-identity dumps; `--features metal` for `gpu_parity`, `parity_fno`,
  `parity_spectral_conv`, `parity_legacy_spectral_conv` and the spectral layer, FFT and
  `resample` unit tests: all passed.
- Decisions: none.
- Review: plan review PASS (advisories: CLAUDE.md and the review fixes uncommitted at the
  time, committed). Code quality APPROVE with findings: T2 (`ifft_ctensor_to`'s doc names
  its callers), T3 (two round-trip helpers one underscore apart), T4 (an article) fixed; T1
  (CONVENTIONS §4 names `SpectralConv::fft_ctensor`) a question in the PR.
- FNO: unchanged bit for bit (`fno_bit_identity` dumps on `main` a9f0cde and the branch:
  `forward`, `phase5_epoch`, `gauss_newton_epoch`, `lbfgs_epoch` `cmp` same).
- Matrix: no row changes (no behaviour added).
- Follow-ups: CM1.5e's line (CONVENTIONS §4's reference, T1).

## 2026-12-02: CM2.4a The continuation layer
- Done: CM2.4's *Needs: M1* waived by the author 2026-12-02 (no code dependency on CM1.7 or
  CM1.8; D6's order otherwise kept for the M1 gate); CM2.4 split into CM2.4a (this layer)
  and CM2.4b (`FourierDiff`'s options). `layers/fourier_continuation.rs`:
  `FourierContinuation` (`legendre`, `gram`, `gram_from_matrices`, `extension_matrix`,
  `extend` along listed axes, `restrict`), 2.0.0's slice assignments in its order.
  `FCLegendre`'s boundary map in closed form (the Lagrange basis of the fitting nodes),
  exact where 2.0.0's `Q pinv(X)` carries cond(X) · ε; `rcond` not offered (no effect below
  cond 1e15; 8.2e6 at d = 8). 2.0.0's FC-Gram matrices (d = 2–8, c = 25; git blob hashes
  equal to tag 2.0.0's) vendored in `layers/fcgram_matrices/` with its MIT notice, read by
  `include_bytes!` and `ndarray-npy`.
- Tests: unit (a polynomial of degree 2d − 1 reproduced, 1e-10; `restrict ∘ extend` bit for
  bit; the vendored matrices load; each Gram end reads its own values; the gradient through
  `extend`; four panics). Parity `fourier_continuation_{f32,f64}` (`generate_losses.py`):
  f32 ≤ 3.3e-7; f64 Gram ≤ 1.5e-16, Legendre 3.2e-12 against 2.0.0 and 5.9e-16 against the
  exact matrix (`ext_mat_exact`, rational arithmetic). Control: d = 4 against d = 5 fails.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo doc --no-deps`, the generator's `--check`, the
  bit-identity dumps; `--features metal` for the layer's unit tests and `parity_losses`'
  continuation tests: passed. `cargo test --features datagen` run by the plan review: passed.
  `gpu_parity` with `--features metal`: passed (9 tests).
- Decisions: the f64 bound on Legendre, signed off 2026-12-02: in f64, FCLegendre outputs
  against 2.0.0 within 1e-11 (cond(X)·ε at d = 5), plus an exact-arithmetic matrix key in
  the fixture checked within D3 (1e-12); FCGram stays at D3.
- Review: plan review PASS (advisories: the bound's scope d ≤ 5 and the shapes in
  `extend`/`restrict`'s docs, fixed; the plan's control text, fixed). Code quality APPROVE
  with findings: F2 (Gram ends stored `[c, d]`), F3, F4 (one check path), F5 (a test that
  each Gram end reads its own values), F7, F8 and the fixture size (629 kB) fixed; F1 (one
  axis-contraction helper with `MatrixDiff`) and F6 (upload the matrix once) moved to CM2.4b.
- FNO: not touched; `fno_bit_identity`'s four dumps (`forward`, `phase5_epoch`,
  `gauss_newton_epoch`, `lbfgs_epoch`) `cmp` equal to `main`'s (e7735b6).
- Matrix: `FourierContinuation` row.
- Follow-ups: CM2.4b (roadmap line, with F1 and F6).

## 2026-12-02: CM2.4b `FourierDiff` options
- Done: `FourierDiff` gains `fc` (a `FourierContinuation`: 2.0.0's `use_fc`, `fc_degree`,
  `fc_n_additional_pts`), `low_pass_filter_ratio`, `derivative` (mixed orders) and
  `derivatives` (2.0.0's `compute_multiple_derivatives`), on 2.0.0's paths: 1D `rfft`/`irfft`;
  2D and 3D the complex transform over the spatial axes and the real part of the inverse;
  with continuation every axis extended, each length scaled by (n + added) / n, restricted
  after; the filter as 2.0.0 writes it (x and y cutoffs exchanged, negative frequencies
  included). `partial` keeps CM1.6c's code when no option is set. `FourierDiff::new`; no
  longer `Copy`. CM2.4a's F1 (`utils/axis.rs`: `contract_axis`, `upload_transposed`, used by
  `extend` and `MatrixDiff`) and F6 (uploads cached per length and device); `utils/fft.rs`:
  `cfft_axes`, `icfft_axes`. Departure: `FCGram` with an odd count scales the domain by the
  points added (2.0.0: the requested count).
- Tests: parity `fourier_diff_options_{f32,f64}` (smooth non-periodic inputs on 32,
  24 × 19, 10 × 9 × 8: on random inputs the continuation extrapolates noise and 2.0.0's own
  f32 and f64 differ by O(1)): f32 without continuation ≤ 1.0e-6, with it ≤ 9.5e-4 (2.0.0's
  own f32 against f64: 2e-5 to 1.2e-3); f64 `#[ignore]`d, 1.5e-7 (Flex's f32 twiddles).
  Control: a domain one point too long fails the bound. Unit: one-axis `derivative` against
  `partial`; `derivatives` against `derivative`; the 1D filter on two modes; continuation on
  t² (2.2e-3, the periodic path > 1); one upload per length. A bug found by the fixtures and
  fixed: the filter's exchanged cutoff applied with no filter set.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`, the
  generator's `--check`, the bit-identity dumps; `--features metal` for the touched unit
  and parity tests and `gpu_parity` (9 passed, before the review fixes, which touch no FNO
  code): passed.
- Decisions: the f32 bound, signed off 2026-12-02: in f32, the use_fc configurations against
  2.0.0's f32 fixture within 2e-3, with the control test showing a one-point domain-scaling
  error fails it; every configuration without continuation stays at D3; the f64 test
  `#[ignore]`d as in CM1.6c with its error recorded.
- Review: plan review PASS (advisories: the f64 test's record and the cache's growth
  documented, the plan's grids fixed; it confirmed by recomputation that the fixture fails
  without the exchanged cutoffs, 4.2e-1, and that the cache serves an autodiff device and its
  inner one correctly). Code quality APPROVE with findings: 2 (`cfft_axes`,
  `icfft_axes`), 3 (one wavenumber table), 4 (axis helpers in `utils/`), 7, 8, 9 fixed; 5
  (the cache in a value type) accepted; 1 (one 1D kernel, which replaces CM1.6c's code) and
  6 (split the file) are CM2.4c. My `derivatives` test asserted bit equality, which Metal's
  fusion breaks: now within 1e-6, bit for bit on Flex.
- FNO: not touched; `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (61129a5).
  `MatrixDiff` bit for bit: the same op sequence, its tests unedited.
- Matrix: `FourierDiff` row.
- Follow-ups: CM2.4c (roadmap line).

## 2026-12-02: CM1.7a AdamW as 2.0.0's
- Done: CM1.7 split into CM1.7a–e (AdamW; its GaLore options; incremental modes and
  resolution; multigrid patching; mixed precision, a spike first). `optim/adamw.rs`:
  `NeuralopAdamWConfig` (2.0.0's defaults: β 0.9/0.999, ε 1e-6, decay 0, `correct_bias`),
  `NeuralopAdamW` as Burn's per-parameter `Optimizer` in 2.0.0's order (ε on the uncorrected
  √v, the decay after the update on the updated weights), `NeuralopAdamWState` with
  `RecordState` by hand; `OptimizerConfig::NeuralopAdamW`, built by `build_components` on
  Adam's path. Burn's `AdamWConfig` differs in ε's placement, the decay's order and has no
  `correct_bias`, so it stays as optimisers CO1.1's arm. Generator
  `tools/parity/generate_adamw.py`, fixtures `adamw_{f32,f64}`.
- Tests: parity over 5 steps, `correct_bias` on and off, decay 0.1, cases matrix, bias,
  small (|g| ≈ ε), rank-4 weight, complex as (re, im): f32 ≤ 5.1e-8, f64 ≤ 8.8e-17. Control:
  2.0.0 on the complex weight (shared |g|²) misses by 5.6e-2. Unit: first steps against
  closed forms, a `RecordState` round trip bit for bit. Trainer: the variant trains as the
  optimiser installed by hand (bit for bit on flex) and not as Adam; the config round-trips.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, `--features datagen
  --all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`, the
  generator's `--check`, `parity_adamw` with `--features metal`; passed.
- Decisions: question 1, signed off 2026-12-02: (A), per-part second moments for `weights_re` and `weights_im`, as implemented (2.0.0's shared |g|² differs by rel. max 0.4 % after 1 step, 1.3 % after 5, 5.7 % without `correct_bias`); flagged for CM1.8: if training parity misses, (B) becomes its own task.
- Review: plan review FAIL on two plan items: the feature-matrix row (written) and a
  weight-decay-0 unit test (dropped from the plan: it restated the same ops); a wrong figure
  in a test comment fixed. Code quality APPROVE with findings: F2, F6 (this file), F7 fixed;
  F1 (one Adam core for `NeuralopAdamW` and SOAP) in CM1.7b's line; F3 (SOAP and
  NeuralopAdamW ignore `TrainingConfig::weight_decay` silently), F5 (`trainer/tests.rs` over
  1,000 lines) and F6 for the other `parity_*_f64.rs` files in the PR text.
- FNO: no FNO code touched; `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (683a248).
- Matrix: `AdamW` row.
- Follow-ups: CM1.7b (F1 in its line).

## 2026-12-03: CM1.7b AdamW's GaLore options
- Done: 2.0.0's GaLore options inside `NeuralopAdamW`: `NeuralopAdamWConfig::galore`, an
  `Option<AdamWGaLoreConfig>` (`params`, Burn path substrings, a `with_group` of
  `build_galore`'s optimiser; `rank`, `update_proj_gap` 50, `scale`, `refresh`); the gradient
  projected at the step count, the moments in the low-rank space, `project_back` of
  m / (√v + ε), then the update and the decay; the factors in the state's record. CM3.6c F4:
  `TensorGaLoreConfig` is a Burn `Config` with `refresh` (the projector's `with_refresh`
  retired), plus `init_with` and `into_factors`. F1: `optim::{ema, bias_corrections}`, shared
  with SOAP where the bits agree; the step size, g² and the decay stay each optimiser's own.
  Generator: `adamw_galore_{f32,f64}`.
- Tests: parity over 5 steps, f32 tensor4 3.6e-8 and fraction 1.2e-7, matrix 8.3e-6 (metal 1.3e-5)
  against 2.0.0's f64 run, bounded by 2.0.0's own f32 run's 1.4e-5 (question 2: the step-1 core is diagonal up to
  round-off, which Adam's normalisation amplifies near ε); f64 ≤ 2.5e-14. Complex weight by
  parts within D3 of 2.0.0 on the parts; 1.6e-2 from 2.0.0's complex projector (control).
  Unit: a GaLore step against project → Adam → project_back by hand (bit for bit); selection
  by path (`b` bit for bit as without GaLore); the refresh; a record round trip; a CM1.7a
  config loads.
- Found and fixed: Burn's `Config` gives a missing non-`Option` field no default, so the
  first form (five flat `galore_*` fields) broke loading a CM1.7a config; now one `Option`.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, datagen `--all-targets`),
  `cargo test`, `cargo test --features datagen`, `cargo doc`, the generator's `--check`,
  `--features metal` for the AdamW parity and unit tests (the matrix f32 case 1.3e-5, over D3: question 2); the FNO dumps and a throwaway
  probe of SOAP's and `NeuralopAdamW`'s trajectories, identical bytes to `main`.
- Decisions (the author, 2026-12-03): question 1 signed off, (A) each part projected
  separately, 2.0.0's complex projector its own task; question 2 signed off, the
  implemented bound accepted, as CM1.6c's ridge case. `NeuralopAdamW`'s step size switched
  to 2.0.0's order, (lr · √c₂) / c₁, in this PR: the f64 step size differs by one rounding on ~6 % of steps, so CM1.7a's f64
  bits can change by an ulp; the probe's f32 bytes (SOAP, `correct_bias` on and off) and
  the CM1.7a parity errors are unchanged; no stored run or dump used it.
- Review: plan review FAIL on the plan's by-hand step test (written) and the matrix case
  (question 2); a wrong comment on 2.0.0's step-size order corrected (a follow-up in
  CM1.7b's line). Code quality APPROVE with findings: F2 (one GaLore source), F3
  (`bias_corrections`' order), F4 (`map_while`), F5 in part fixed; F1 (flat options) kept,
  2.0.0's names and gap default; F6 the harness's pattern; F1's bits are guarded by a probe,
  not CI (no golden bits).
- FNO: no FNO code touched; `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (aeee481).
- Matrix: `AdamW`, `TensorGaLoreProjector` rows.
- Follow-ups: none (the step-size order done in this PR).

## 2026-12-03: CM1.8a The parity harness for training
- Done: `FNOConfig::with_neuralop_defaults` (2.0.0's `FNO` defaults for every option its
  forward depends on; the parity fixtures' `defaults` now call it). `train_poisson`:
  `OPTIMIZER=neuralop-adamw` (`NeuralopAdamW` at 2.0.0's defaults, `WEIGHT_DECAY` its decay,
  run name `_nadamw`) and `FNO_PRESET=neuralop` (`_neuralop`). `poisson_parity` (`export`,
  `predict`, `score`), `score` and `predict_poisson` on one scoring function
  (`examples/predict/poisson_score.rs`). `generate.py`'s `CrateFNO` (the crate's default FNO
  from 2.0.0's legacy convolution and torch layers) and its fixture `fno2d_crate_f32`.
  `tools/parity/train/`: a uv project (torch 2.9.0+cu128 on Linux aarch64, PyPI's on macOS,
  everything else at `tools/parity/uv.lock`'s versions), `train_poisson.py` (arms a and b),
  `summarise.py` (the report's table and verdict). Plan corrections in the plan's
  "Implementation notes" (the loss is the batch sum; arm A's 2.0.0 side is `CrateFNO`).
- Tests: `fno2d_crate_matches_crate_fno` (2.7e-7, D3) and its control (swapped corners);
  `neuralop_preset_is_the_helpers_defaults`; the whole `parity_fno` family through the
  preset. Smoke (Mac, 2 epochs, all four runs): `current_lr` columns identical; `score`
  equals `predict_poisson`'s `errors.json` but for `device` and `backend_features`;
  `predict_poisson`'s own `errors.json` unchanged by the refactor.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, datagen `--all-targets`),
  `cargo test` and `--features datagen` (1,487 passed), `cargo doc`, `generate.py --check`
  (every fixture "same"), `uv lock --check` in `tools/parity/train`; `--features metal` not
  run (no backend code touched); the Linux CUDA install untested (CM1.8b's setup step).
- Decisions: questions for sign-off: 1, the batch-sum loss (the crate's objective) for both
  libraries; 2, arm B's initialisation differs by library (crate initialisers in the crate,
  2.0.0's in 2.0.0). Answered by the author 2026-12-03 (after #214's merge): 1, the batch
  sum (`LpLoss` `Reduction::Sum`) signed off, CM1.8b to confirm 2.0.0's `LpLoss` reduction
  from its source; 2, option (B): 2.0.0's initialisation as a `SpectralInit` variant in a
  small task before CM1.8b (CM1.8c).
- Review: plan review PASS (advisories A1–A4, A6 fixed; A5, the string search for the
  device, kept). Code quality APPROVE with findings: F1 (one scoring path), F2, F3 (summarise
  rejects runs that are neither arm), F5 (a test pins the preset to the helpers), F6, F7
  fixed; F4 (the `_nadamw` tag by `matches!`) left.
- FNO: no FNO forward or trainer code changed; `fno_bit_identity`'s four dumps `cmp` equal
  to `main`'s (d80a750).
- Matrix: unchanged (the `FNO` row's training-parity column is CM1.8b's).
- Follow-ups: CM1.8c (its line), then CM1.8b (its line).

## 2026-12-03: CM1.7d Multigrid patching
- Done: `data/transforms/patching.rs`: 2.0.0's `make_patches`, `MultigridPatching2D`
  (`patch`, `unpatch`, `stitch`; levels, padding fraction with Python's ties-to-even
  rounding, stitching) and `MGPatchingDataProcessor` (`preprocess`, `postprocess`, `forward`
  with the model as a closure; 2.0.0's `training` flag as `evaluation`), channels-last
  (CONVENTIONS §1). One primitive, a periodic `select`, does torch's circular pad and
  `unfold`, the two-step pad included. Departures: one device; no normalisers in the
  processor; `levels = 0` the identity (2.0.0's `unpatch` raises); each axis unpadded by its
  own margin (2.0.0 returns an empty tensor); a bad window count, `unpatch` before `patch`,
  a negative or non-finite fraction panic; a margin wider than the extent wraps. Generator
  `tools/parity/generate_patching.py`, fixtures `patching_{f32,f64}` (476 kB, 949 kB; the
  first draw, 1.66 MB, was over D8).
- Tests: parity bit for bit (tolerance 0) in f32 and f64: `make_patches` with n (2, 4), p
  (1, 3); `l1_pad`, `l2` (no stitching, train and eval), `l2_wrap` (2.0.0's two-step pad);
  a control (`ceil` for the rounding) fails. Unit: stitch inverts patch, levels 0, a
  one-axis margin, the tie (40 · 0.0625 → 2), the panics, `forward` as its parts.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, datagen `--all-targets`),
  `cargo test`, `cargo doc`, the generator's `--check`, the patching tests with `--features
  metal`; passed. `cargo test --features datagen` not run (no datagen code touched; CI runs it).
- Decisions: question 1, signed off 2026-12-03: accepted, the patching step has no normalisers, since the crate normalises at load (CONVENTIONS §10).
- Review: plan review PASS (advisories: the folding wording, the tie test, the fraction's
  checks, the wrap, the plan's processor line; all fixed). Code quality APPROVE with
  findings: 2 (the margin as an `Option`, `unpatch` before `patch` panics), 3, 4, 5, 6 fixed;
  1 (the processor a thin wrapper) kept for 2.0.0's names, its field made private.
- FNO: no FNO code touched; `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (d80a750).
- Matrix: `MultigridPatching2D`, `MGPatchingDataProcessor` rows.
- Follow-ups: wiring the processor into the trainer, in CM1.7d's line.

## 2026-12-03: CM1.8c 2.0.0's spectral initialisation
- Done: `SpectralInit::NeuralopAuto`, 2.0.0's `init_std="auto"` (each part N(0, 1/(I+O)):
  torch's complex `normal_(0, √(2/(I+O)))` halves the variance per part, measured in 2.0.0);
  `FNOConfig::with_neuralop_defaults` sets it; the default (Li's) unchanged. Every other
  parameter under the preset checked against 2.0.0's source (the plan's table): the conv bias
  (CM1.5a), lifting, projection, linear skip and channel MLP (Burn's `KaimingUniform` gain 1/√3
  is torch's U(±1/√fan_in), bias included) and soft gating (ones) already match; the spectral
  weight was the only difference.
- Tests: `tests/spectral_init.rs` (moments at (4,4), (2,8), (8,2), Gaussian shape,
  independence; expected values from 2.0.0's formula); `parity_fno`'s preset test now
  includes the initialisation; `models/fno/tests/checkpoint.rs` (reaches every layer, config
  round trip).
- Checks: fmt, clippy (default, `--examples`, `--all-targets`), `cargo test`, `cargo doc`;
  `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (69ac489); `spectral_init` with
  `--features metal`. datagen not run (no datagen code touched; CI runs it).
- Decisions: none.
- Review: plan review PASS (advisories: the example's doc, fixed; a separable draw of the
  variant untested, left: `new_separable` uses the same `distribution`). Code quality APPROVE
  with findings: F1 (checkpoint lists), F2 (plan's test line), F4 (CLAUDE.md wrap) fixed; F3
  (a rustdoc link to the plan, as `galore.rs`) and F5 (the name) kept.
- FNO: the default draws unchanged; only `FNO_PRESET=neuralop` runs change (CM1.8a's smoke of
  arm B used Li's initialisation).
- Matrix: the `FNO` and `SpectralConv` rows.
- Follow-ups: CM1.8b (its line).

## 2026-12-03: CM1.7c Incremental modes and resolution
- Split: the trainer wiring (config option, per-epoch hook, batches, checkpoints) is CM1.7f.
- Done: `training/incremental.rs`: `IncrementalModes` (2.0.0's `IncrementalFNOTrainer`
  schedule: `update(loss, weights)`, loss gap and gradient criterion in a private enum,
  `step_fno` through the new `FNO::with_layer_modes`; 2.0.0's `n_modes` and ours, `k −
  k/2` on a non-last axis) and `IncrementalResolution` (2.0.0's `IncrementalDataProcessor`
  schedule, `regularize` by a stepped `select`). Reproduced as 2.0.0: layer 0 only, the
  weight (not its gradient) accumulated, the 1D halving (16 → 9 → 5 → 3 → 2), Python's
  negative slice in the explained variance. Departures: a separable layer, `epoch_gap` 0,
  a halved last axis above the stored count panic; no normalisers. Generator
  `tools/parity/generate_incremental.py`, fixture `incremental_f32` (287 kB). Scoped
  exception (agreed with the orchestrator): `SpectralConv::corner_weights` un-gated and
  `is_separable` added, getters only, in CM1.8c's module.
- Tests: parity: loss gap 2D and 1D, gradient 2D and 1D (n_modes exact; ratios ≤ 1.1e-6,
  D3), resolution (rate, resolution exact; tensors bit for bit), a control (ε 0.5 differs).
  Unit: `with_layer_modes` as building with the modes, layer 0 only, `step_fno` reads layer
  0's corners, Python's slices, NaN with nothing accumulated, resolution steps, panics.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, datagen `--all-targets`),
  `cargo test`, `cargo doc`, the generator's `--check`; passed. `cargo test --features
  datagen` and metal not run (no datagen code; host-side schedules).
- Decisions: question 1 answered by the author 2026-12-03: CM1.7f wires 2.0.0's schedules
  only; the iFNO paper's form is not offered (no 2.0.0 fixture), a later task if ever needed.
- Review: plan review FAIL at 70b5fd9 on a clippy lint and a doc link, both fixed;
  advisories (D3's ratio measure, the odd-row note, `preprocess`'s panics, y's indices
  from x) fixed. Code quality round 1 BLOCKED on F1 (weights read by record path), fixed
  with F2–F9 in 2159cd6; round 2 APPROVE with findings: N1 (`update`'s panics) fixed, N2
  (`update`'s unused argument per criterion) left for CM1.7f.
- FNO: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (69ac489).
- Matrix: `IncrementalFNOTrainer`, `IncrementalDataProcessor` rows (partial).
- Follow-ups: CM1.7f (its line).

## 2026-12-04: CM1.7f Incremental training
- Done: `TrainingConfig::incremental` (`IncrementalConfig`: `IncrementalModesConfig` in
  2.0.0's terms, `IncrementalResolutionConfig`; `None`, and every saved config, is today's
  training). `training_loop` steps the resolution schedule per epoch (2.0.0 per batch, once
  per epoch), subsamples each training batch and the pointwise decoder's points
  (`FlatDecoder::select_points`, `kept_points`), then after the epoch steps the mode
  schedule on `train_l2` (2.0.0's `avg_loss`) and layer 0's weight, before the evaluation,
  as 2.0.0. The FNO is reached through two provided methods on `Operator`
  (`try_with_layer_modes`, `layer_spectral_weights`; `None` by default, plain data, so
  `models/` imports nothing from `training/`). `build_components` validates before training
  (no hook, a separable layer 0 under the gradient criterion, Gauss–Newton or L-BFGS
  panic); `data_parallel::replicas` refuses replicas. Checkpoints: an optional sixth blob,
  `IncrementalState` (the gradient criterion's accumulator kept), after empty fourth and
  fifth; every other run's file unchanged. The four training examples take `INCREMENTAL`,
  `INCREMENTAL_N_MODES`, `INCREMENTAL_MAX_N_MODES`, `INCREMENTAL_RATES`,
  `INCREMENTAL_EPOCH_GAP` (run name `_incr`).
- Tests: the modes after each epoch equal a hand-driven schedule on the run's losses and
  weights (loss gap, gradient); a constant rate 2 trains bit for bit as the data subsampled
  by hand with the normaliser's points, and `[2, 1]` switches after epoch 0; a run resumed
  inside a gradient round and after the rate change equals the uninterrupted one bit for
  bit; the panics; the hooks' `None` defaults on `Pointwise`; the state's bytes and the
  checkpoint (alone, after an L-BFGS record); the config round trip. Each of the three
  behaviour tests fails with its wiring removed.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`), `cargo test`, `cargo doc`;
  `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (95cb6cb); the new tests with
  `--features metal` (21 passed; the exact checks flex only, as the existing resume tests).
  datagen not run (no datagen code touched; CI runs it).
- Decisions: question 1 (how the loop reaches the FNO) answered by the orchestrator
  2026-12-04, relayed to the author: `Operator` hooks, not an `Any` downcast. Questions 2–4
  (the decoder's points, the plain optimiser path on one device, `train_l2`) accepted.
- Review: plan review PASS (advisories fixed or answered). Code quality round 1 BLOCKED on
  B1 (`runs/mod.rs` over 1,000 lines) and B2 (incremental logic inlined in the trainer):
  fixed by the lifecycle on `IncrementalState`, one checkpoint tail rule with
  `CheckpointExtras` and `RunDir::save_checkpoint_with` (replacing `save_checkpoint_gn` and
  `save_checkpoint_lbfgs`), `IncrementalModes::step` (replacing `step_fno`), the tests in
  their own files. Round 2 APPROVE with findings: N1 (tests of `start`'s checks) and N2 (an
  assert for a state without a grid) fixed; N3 (the tensor `update`'s own host conversion)
  left as a follow-up line in the PR.
- FNO: `fno_bit_identity`'s four dumps unchanged, before and after the review's refactor.
- Matrix: `IncrementalFNOTrainer` have; `IncrementalDataProcessor` partial (no normalisers).
- Follow-ups: none.

## 2026-12-04: CM2.4c Tidy `losses/differentiation.rs`
- Done: `losses/differentiation.rs` split by type into `losses/differentiation/{mod,finite,fourier,matrix}.rs`
  (`mod.rs`: `GridDiff` and the re-exports, so every public path is unchanged); one 1D
  spectral kernel, `spectral_1d` (rfft along one axis, the 1D filter, the odd-order Nyquist
  rule, (i k)ᵖ, irfft; one forward transform for several orders), behind
  `GridDiff::partial` without options (CM1.6c's inline code) and the 1D path of
  `FourierDiff::derivatives` (CM2.4b's `derivatives_1d`, retired). The author's go on
  replacing CM1.6c's path given 2026-12-04.
- Tests: `tests/fourier_diff_bit_identity.rs`, written and run on `main`'s code first: 16
  dumps of `FourierDiff`'s outputs (`partial` without options in 1D–3D, every axis, orders
  1–4, even and odd n; `derivatives`, `derivative`, `partial` in 1D and 2D plain, filtered,
  Legendre, Gram with the filter) `cmp` equal to `main`'s, here and in the plan review's own
  `main` worktree. The 19 unit tests moved unchanged; `tests/parity_losses*` unedited.
- Checks: fmt, clippy (default, `--examples`, `--all-targets`, datagen `--all-targets`),
  `cargo test`, `cargo doc`; `--features datagen` the `losses::` tests and `parity_losses`;
  `--features metal` the differentiation tests, `parity_losses` and the dump test; passed.
  `cargo test --features datagen` over the whole crate not run (no datagen code touched; CI
  runs it).
- Decisions: none.
- Review: plan review PASS (advisories: the dumps land in the checkout's `target/`, as
  `fno_bit_identity`'s). Code quality APPROVE with findings: F1 (the 1D filter's bin count
  computed by caller and kernel) fixed, the kernel taking the ratio; F2 (`partial` wraps one
  order) and F3 (the dump test runs in every `cargo test`) left as they are, by the review's advice.
- FNO: not touched.
- Matrix: no rows (no feature change).
- Follow-ups: none.

## 2026-12-07: Follow-up from replication's P0 gate (flaky test)
- `training::incremental::tests::step_changes_layer_0_only` (CM1.7f) failed `main`'s CI
  `run-tests` on `076ab07` (run 47378672713, after replication CP1.1's #220, which changed
  no Rust; `src/neural_operators/training/incremental/tests.rs:59`); the next push
  (`1fced52`) passed. Cause not checked. Passed to this objective by the author's sign-off
  of replication's P0 gate (D10, Q3, 2026-12-07), for the next task that touches
  `training/incremental`.

## 2026-12-07: CM1.7e Mixed precision: the spike (Mac 2026-12-07, cuda 2026-12-08)
- Done: `spikes/half/` (a non-default workspace member): Burn 0.23.0-pre.2's f16 and bf16
  against f32 on matmul, `rfft`/`irfft`/`cfft`, the crate's `SpectralConv` and `FNO`, 2.0.0's
  spectral layer in 1D written out (`half`, `mixed`, FFTs in f32), the whole FNO in a child
  process configured to half (forward, gradients per parameter, one SGD step in three arms);
  `tools/parity/probe_precision.py`, 2.0.0's own `half`, `mixed` and autocast against its
  f32; `spikes/half/vm.sh`, the cuda run of both. Report `spikes/half/REPORT.md`: half works
  on Flex and Metal with the FFTs in f32 (Burn's GPU FFT kernels take f32/f64 only); the
  crate's FNO needs its spectrum's zeros in the spectrum's dtype; f16 loses the spectral
  weights' gradients without a loss scale; torch runs 2.0.0's `half` only on cuda and
  `mixed` on cuda and MPS. The plan of the blocks and the trainer option is in the task's
  plan ("After the spike").
- Tests: none in the crate (a spike); the harness's f32 control rows (0, or explained
  rounding), and an assert that the autocast arms' master weights equal f32's.
- Checks: ran fmt, clippy (default, `--examples`, `--all-targets`), `cargo test` (755
  passed, 26 ignored), `cargo doc`; the spike's clippy (flex and `--features metal`) and its
  runs on Flex and Metal; the cuda run (`vm.sh` at `23e81f7`, 2026-12-08, by the
  orchestrator; the first attempt failed to link, `ld.lld` not on `env -i`'s PATH, fixed):
  cuda as Metal row for row (half FFTs panic, no device poisoning), 2.0.0's own half on
  cuda 3–5e-5 (FNO) and 6–10e-4 (layer) from its f32. datagen and metal crate tests not
  run (no crate code touched).
- Decisions: signed off 2026-12-07 (the author, via the orchestrator), all as recommended:
  D3 ≤ 2e-3 in f16 for the layer and the whole FNO (1); the split into CM1.7e, CM1.7g,
  CM1.7h (2); an optional static loss scale, `None` by default (3); f16 now, bf16 later
  (4); the crate's `half` as f16 rounding around an f32 FFT (5).
- Review: plan review FAIL on the autocast arms' master weights (created in the child's
  half default dtype) and on `vm.sh`'s PATH without `cargo`; both fixed, advisories taken.
  Code quality round 1 BLOCKED on the same master-weight bug (B1): fixed and guarded, the
  step scored with SGD (F1) and F2–F10 fixed; round 2 APPROVE with findings: N1 (the
  all-half step from its own θ₀), N2 (per-parameter gradient evidence) and the nits fixed.
- FNO: not touched.
- Matrix: the mixed-precision row notes the spike (still missing).
- Follow-ups: the roadmap's CM1.7g and CM1.7h (question 2).

## 2026-12-08: CM1.8b The runs and the report
- Done: the plan's 12 runs (2 arms × 2 libraries × 3 seeds, 500 epochs, stage 3 at s = 64)
  on the VM's GPU 1 in one queue, 2026-12-04 (the author's go; the replication objective on
  GPU 0), scored 2026-12-07 by `predict_poisson` and `poisson_parity score`; report
  `docs/operators/results/cm1-8.md`. Plan updates: the commands for CM1.8c and GPU 1, the
  queue as a script (tmux does not inherit exports), `uv run --no-sync`, the cost
  re-estimated from the VM smoke. 2.0.0's `LpLoss` reduction confirmed from its source: the
  batch sum by default, with `eps` 1e-8 on ‖y‖ (below f32 resolution here).
- Tests: none (no code). The scoring cross-checks, 12 of 12 (mean error 3 against the last
  `test_l2`); the VM smoke's four `current_lr` columns equal.
- Checks: ran none of `/verify`'s Rust checks (docs only); the runs above.
- Decisions: decision 6 (both GPUs) superseded for CM1.8b by the author's GPU 1 only; the
  per-process memory sampler approved 2026-12-04, not started (the queue had ended).
  Parity (decision 2) met on both arms: crate − 2.0.0 seed-mean error 4 +1.9 % (arm A),
  −3.4 % (arm B).
- Review: plan review of the report against the run files (below, in the PR); no code
  quality review (docs only).
- FNO: not touched.
- Matrix: the `FNO` row's training parity (CM1.8).
- Follow-ups: per-process memory for both libraries, a short rerun with the sampler, only
  on the author's go (the roadmap's CM1.8b line); the crate's 7–8× slower epoch is
  Burn 0.23's cost, with optimisers CO0.3's candidate fixes. 2.0.0's shared |g|² does not
  become a task.

## 2026-12-08: CM1.7g `fno_block_precision` (`half`, `mixed`)
- Done: `BlockPrecision::{Half, Mixed}` (f16) on the spectral layer
  (`SpectralConv::with_precision`, a `#[module(skip)]` field) and
  `FNOConfig::fno_block_precision`, 2.0.0's half blocks: the FFTs in f32 around f16
  rounding (`half` rounds the input, both modes the spectrum after 2.0.0's forward norm,
  ÷ N, and the inverse's output), the contraction in f16 by 2.0.0's four real products,
  f32 master weights and output; the output spectrum's zeros in the spectrum's dtype.
  Fixtures `tools/parity/generate_precision.py`, run on the VM (A100, `c571922`, by the
  orchestrator at the author's go).
- Tests: `tests/parity_precision.rs` against 2.0.0's cuda output, bounds 2e-3 (layer) and
  2e-4 (FNO): layer 9.6e-4 /
  7.2e-4, FNO 5.7e-5 / 3.8e-5 (`half` / `mixed`, Flex); Metal 7.2e-4 / 6.6e-4, 5.3e-5 /
  2.9e-5; 2.0.0's own from its f32 8.3e-4 and 4.5–4.8e-5. Unit: each mode within 2e-3 of
  f32 and not equal to it (1D, 2D, separable), finite on a 256² grid, the f16 product
  exact on representable values, f32 gradients for every weight in both modes, the FNO
  option reaching its layers.
- Checks: ran fmt, clippy (default, `--examples`, `--all-targets`, datagen
  `--all-targets`), `cargo test` and `cargo test --features datagen` (38 binaries each, all
  ok), `cargo doc`; `--features metal`: `parity_precision`, the spectral and FNO unit tests,
  `gpu_parity`, `parity_spectral_conv`, `parity_fno`; passed.
- Decisions: the whole FNO's bound tightened to 2e-4, the layer's kept at 2e-3 (signed off
  2026-12-08, the author via the orchestrator; the PR's question 1).
- Review: plan review FAIL on the f16 spectrum overflowing from N = 2^16 (unnormalised,
  CONVENTIONS §4; 2.0.0 rounds after its ÷ N): fixed by the forward norm on the f16 path
  and a 256² test; re-review PASS. Code quality APPROVE with findings: 1 (one spectrum
  dtype in `forward_to`), 2 (the contraction's form from its dtype), 5–6 (the parity test
  through `rel_max_error`, `CONV1D`'s channels) fixed; 3–4 (the fixture script's sidecar
  versions, `fno2d`'s kwargs from `generate.py`) a sentence in CM1.7h, whose VM step
  reruns the script.
- FNO: unchanged bit for bit: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s
  (separate target dirs), after the review's refactor and after the fix.
- Matrix: `FNO`, `SpectralConv`, `einsum_complexhalf`, `FNOBlocks`, mixed precision.
- Follow-ups: CM1.7h's sentence (findings 3–4).

## 2026-12-08: CM2.1a The factorised layer
- Done: 2.0.0's factorised spectral weights in `SpectralConv`: `FactorizedWeight` (Tucker,
  CP, TT; complex parts as real parameters; mode-factor rows in corner order, 2.0.0's centred
  rows rolled at load, D5), tensorly 0.9.0's rank rules for a float `rank`, tltorch's draw,
  `reconstruct`; `SpectralConv::new_factorized` (2.0.0's `init_std="auto"`) and
  `from_factorized` (given factors, checked by `FactorizedWeight::validate`); the forward
  reconstructs, then runs the dense corner contraction unchanged. The task split into
  CM2.1a–b; its *Needs: M1* waived by the author.
- Tests: `tests/parity_factorized.rs` against 2.0.0 fixtures (Mac CPU,
  `tools/parity/generate_factorized.py`): 2D Tucker, CP, TT under both `implementation`s,
  an odd count, `n_modes` below `max_n_modes`, 3D Tucker; outputs ≤ 6.6e-7 and every
  parameter's gradient ≤ 1.1e-6 (D3 1e-5); tensorly's ranks on 36 shapes and fractions; the
  f64 binary `#[ignore]`d (2.0e-7, CM1.2's causes). Unit: each reconstruction against a direct
  sum (relative 1e-6), Tucker with identity factors is its core bit for bit, the draw's scale
  per factorisation, `validate`, the corners as the reconstruction's halves, the panics.
- Checks: see the PR (fmt, clippy default/`--examples`/`--all-targets`/datagen, `cargo
  test`, `cargo test --features datagen`, `cargo doc`; `--features metal`: `gpu_parity`,
  `parity_spectral_conv`, `parity_fno`, `parity_factorized`, the layer's unit tests).
- Decisions: one contraction for both `implementation`s, and no second registry kind for
  TFNO (`FNOConfig::with_tfno_defaults` under `"fno"`, for CM2.1b), both signed off
  2026-12-08 by the author via the orchestrator.
- Review: plan review FAIL on the plan's test list (the reconstruction bound, the identity
  Tucker test, integer ranks unrecorded): fixed (a relative 1e-6, the test added, the plan's
  "As built"). Code quality APPROVE with findings: F1 (one corner rule), F3 (`Option` field),
  F4 (`validate`), F5 (panics docs), F7 (plan drift), F8 fixed; F2 (one complex tensor type)
  and F6 (the parity helper through the shared harness) a sentence in CM2.1b.
- FNO: unchanged bit for bit: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s
  (separate target dirs), before and after the review's changes.
- Matrix: `SpectralConv` (factorised weights).
- Found: tltorch's TT draw gives a reconstructed std `σ / √(Π r_k)`, not `σ`; kept as 2.0.0's.
- Follow-ups: CM2.1b (and its F2/F6 sentence).

## 2026-12-08: CM1.7h `Trainer(mixed_precision=True)` (VM run done 2026-12-09)
- Done: `TrainingConfig::mixed_precision` (`MixedPrecisionConfig { loss_scale }`, `None`
  by default): each training batch through `half_forward_model`, a copy of the model whose
  parameters are cast to f16 inside the autodiff graph (Burn has no autocast), the inputs
  in f16, the output cast back so the loss is f32 (`forward_loss` casts to the targets'
  dtype), the optimiser on the f32 master weights; an optional static loss scale
  (`gradients`, `unscale`); evaluation in f32 as 2.0.0's `eval_one_batch`. The spectral
  layer runs a half input's FFTs in f32 around the f16 spectrum (÷ N guard). Plain
  optimiser path, one device; Gauss–Newton, L-BFGS, replicas and batch norm rejected
  before the first epoch. `MIXED_PRECISION=1`, `LOSS_SCALE` in the four training examples
  (run name `_mixed`). `generate_precision.py` writes `generate.py`'s sidecar fields and
  takes `fno2d` from its `CONFIGS`; `tools/parity/vm_cm1_7h.sh`, the VM step.
- Tests: `trainer/tests/mixed_precision.rs`: per-epoch losses within 6e-3 of f32's
  (measured 1.4e-3 / 1.9e-3 on Flex, no scale / 2^10), falling, master weights f32; every
  master weight gets a finite f32 gradient through the f16 copy; `unscale` exact for a
  power of two; Gauss–Newton and batch norm rejected; the config round trip. Spectral:
  an f16 input gives f16, finite at 256², within 1e-2 (5.5e-4, 7.3e-4). A Mac Poisson run
  (Metal, 5 epochs): mixed within 3.6e-3 of f32 per epoch, 2.8e-3 with 2^10; no speed-up
  on Metal (60.8 against 60.9 s/epoch).
- Checks: ran fmt, clippy (default, `--examples`, `--all-targets`, datagen
  `--all-targets`), `cargo test`, `cargo test --features datagen`, `cargo doc`;
  `--features metal`: the new and spectral unit tests, `parity_precision`, `gpu_parity`;
  `generate.py --check` (every fixture and sidecar unchanged); all passed. VM (A100,
  2026-12-09; f32 arm at a6bcd4b, mixed arms at 43c0f65, a script-only fix after the first
  run stopped on its run lookup): Poisson, 5 epochs, mixed within 3.5e-3 of f32 per epoch,
  4.4e-3 with 2^10; median s/epoch (epochs 2–5) 38.96 f32, 41.17 mixed, 38.81 mixed 2^10:
  no speed-up at s = 64. `generate_precision.py`: the four `.npz` unchanged, the sidecars
  with `generate.py`'s fields (committed).
- Decisions: none new (the option and the `None` scale signed off 2026-12-07).
- Review: plan review PASS (advisories: the Mac record, the tolerance in the plan,
  CLAUDE.md's commands, the matrix row `partial` until the timing: all done). Code quality
  APPROVE with findings: 1 (the f16 batch in `mixed_precision`, `BatchObjective`) and 2
  (uncastable models rejected up front; FFTs outside the spectral layer documented) fixed;
  3 (the layer test imports `half_forward_model`), 5 (a task-specific VM script) and 6
  (the tests' small visitors) left as they are.
- FNO: unchanged bit for bit: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s
  (separate target dirs), before and after the review's fixes.
- Matrix: `Trainer` (CM1.7h), mixed precision `have`.
- Follow-ups: batch norm under mixed precision (its buffers kept in f32 inside an f16
  forward); a dynamic loss scaler (signed off for later); bf16 (the roadmap's CM1.7h line).
  Next: M1's gate.

## 2026-12-09: M0 gate
- Done: `docs/operators/gates/M0.md`. The three gate conditions met: the stack generic over
  `Operator` (a second, test-only operator through it), the FNO unchanged (the CM0.3
  bit-identity dumps in every M0 task that changed `src/`); the CM0.2 → CM0.5 fixture round
  trip (`parity_fno1d`, 3.5e-7 ≤ 1e-5); the feature matrix checked twice by an independent
  agent. Every M0 merge and `main`'s latest five CI runs green; no pending runs.
- Tests: none (docs).
- Checks: none ran (docs only; CI's `changes` filter skips its jobs).
- Decisions: the author's answers of 2026-12-09, all four recommendations: Q1 the "not
  planned" rows stay so; Q2 datasets with the first operator that needs each, the base
  transforms, `spectrum_2d` and the rank utilities not planned (the matrix says so); Q3
  proposal draft 0.2 (§3, §6.1, §7, §8 R4; Appendix A); Q4 CM0.8 and the optional CM0.9
  added, M0's F5, F10 and F3/F11 to the M1 gate's tidy.
- Review: thermo-nuclear review of M0's whole diff, APPROVE with findings, grade B, no
  blockers (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M0-gate.md`,
  local): the registry and the generic stack never meet (F1, F2).
- FNO: not touched.
- Matrix: the "–" rows' answers (Q2) and the legend.
- Follow-ups: CM0.8 before the first second-kind task; CM0.9 (optional); the M1 gate's tidy
  (F5, F10, F3/F11).

## 2026-12-09: M1 gate
- Done: `docs/operators/gates/M1.md`. The gate met: 2.0.0's `FNO` at its defaults and every
  option within D3 but three (`forward`'s per-layer `output_shape`, `complex_data`,
  `channel_mlp_dropout`; the factorisations are CM2.1a–b); H1 and the aggregators (CM1.6a–b);
  training parity on the 2D Poisson baseline (CM1.8b, +1.9 % and −3.4 %). Every M1 merge and
  `main`'s latest five CI runs green; no pending runs (peak memory an optional rerun).
- Tests: none (docs).
- Checks: none ran (docs only; CI's `changes` filter skips its jobs). The report's facts
  checked against their sources by an independent agent; five mismatches fixed.
- Decisions: the author's answers of 2026-12-09, all four recommendations: Q1 the three
  options do not block; Q2 D6 signed off, M2 first, CM3.1's spike alongside on a waiver;
  Q3 proposal §5 and §7 (draft 0.2, Appendix A), the gate line and the matrix's rows; Q4
  CM1.9a, CM1.9b and the optional CM2.8 added, M0's F5 into CM0.8.
- Review: thermo-nuclear review of M1's whole diff, APPROVE with findings, grade B−, no
  blockers (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M1-gate.md`,
  local): `fno_bit_identity` covers none of M1's options (F1).
- FNO: not touched.
- Matrix: the `FNO` row's missing options with their tasks; `ComplexValued` to CM2.8; the
  Darcy and Burgers dataset rows to the M0 gate's rule.
- Follow-ups: CM1.9a before CM2.1b; CM1.9b after it; CM0.8 before CM2.2; CM2.8 optional.

## 2026-12-09: CM1.9c Two flaky tests made deterministic
- Done: `mixed_losses_track_f32` (CM1.7h) and `step_changes_layer_0_only` (CM1.7c/f) start
  from `deterministic_weights` (optimisers CO2.3's `0.3 sin(0.37 i + 0.2)`), moved from
  `trainer/tests/mod.rs` into `training/fixtures.rs` so both modules share it (CO2.4's
  planned home). No `device.seed`, no assertion or bound changed; test code only.
- Tests: the two, unedited but for the init; 50 consecutive runs of the lib binary under
  `cargo test --lib` (default threads), each passing 50 of 50; the mixed gap 5.60e-3 (no
  scale) and 5.24e-3 (2^10) in every run, against the bound 6e-3.
- Checks: ran `/verify` (fmt, the four clippy runs with datagen's, `cargo test`, `cargo doc`)
  and `fno_bit_identity` against `main` (the four dumps identical); the mixed test on Metal
  (failed, Q1). Not run: `cargo test --features datagen` (no datagen code touched; CI).
- Decisions: none; Q1 for sign-off: the mixed test's headroom (5.60e-3 against 6e-3 on
  Flex; 6.52e-3 on Metal, over it); recommended this test's init at amplitude 0.1 (1.59e-3).
- Review: plan review PASS; code quality APPROVE with findings, grade A−, no blockers (F1
  the helper into `fixtures.rs`, done; F3 the caller list in its doc, dropped; F2 the
  headroom, the PR's Q1)
  (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-cm1-9c.md`, local).
- FNO: not touched (test code only; `fno_bit_identity`'s dumps equal `main`'s).
- Matrix: the mixed-precision row's measured gap.
- Follow-ups: CM1.9d (`grid_controls_1d`, 2 of 50 failed in the loop).

## 2026-12-09: CM1.9d `grid_controls_1d` made deterministic
- Done: `models/fno/tests/grid.rs`'s `check_grid_controls` (all four `grid_controls_*`) on
  `training::fixtures::deterministic_weights` (0.3, on `main` since #260) and a fixed input
  `sin(1.3 i + 0.5)`; no `device.seed`, no assertion or bound changed; test code only.
  Root cause (`tasks/CM1.9d.md`): Flex's one process-wide RNG, reseeded and drawn from by
  other tests in parallel, with Burn's lazy init drawing the weights at the first forward;
  the bound itself holds for honoured seeds (0 of 400 fail, min 1.28e-3), but the `[0, 1)`
  control's margin has a thin tail that interleaved, correlated draws push under 1e-3.
- Tests: the four controls unedited but for the init; 50 runs of the lib binary before (47
  distinct error sets, margin down to 1.19e-3) and after (50 of 50, the 22 errors identical
  in every run, margin 1.16e-2).
- Checks: ran `cargo fmt -- --check`, the four clippy runs (datagen's included),
  `cargo test` (807 passed), `cargo doc --no-deps`, `fno_bit_identity` against `origin/main`
  (the four dumps identical). Not run: `cargo test --features datagen` (no datagen code
  touched; CI), Metal (test code on Flex).
- Decisions: none.
- Review: plan review FAIL on pending evidence only (now recorded; the `seed` count
  corrected); code quality APPROVE with findings, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-cm1-9d.md`, local): F4 the
  Results section, done; F1 and F3 to CM1.9b; F2 advisory; F5 the duplicate roadmap line
  with #259, whichever merges second drops its copy.
- FNO: not touched (test code only; `fno_bit_identity`'s dumps equal `main`'s).
- Matrix: no row (test code only).
- Follow-ups: in CM1.9b's line: `precision_spectrum_is_normalised_on_large_grids` (failed
  once in the loop), a `wave_input` helper, the remaining draw-independent `device.seed`
  calls.

## 2026-12-09: CM1.9a The bit-identity guard for M1's FNO
- Done: `tests/fno_bit_identity.rs` dumps M1's FNO: `neuralop_forward` (the
  `with_neuralop_defaults` FNO), `sweep_forward` (1D with group norm, pre-activation, the
  soft-gating skip, a linear channel-MLP skip, no lifting MLP, no grid, SiLU, the tanh
  stabiliser, domain padding; 2D separable under `max_modes`, instance norm, half precision;
  2D with the identity skip, per-layer resolution scaling, mixed precision; 3D; batch norm,
  no FNO skip, the MLP without its skip, projection 1.5; no channel MLP; 2D domain padding
  with scaling; `forward_with_output_shape`; each of M1's other activations) and
  `neuralop_epoch` (one epoch of the preset with `NeuralopAdamW`, saved, reloaded,
  checkpointed, predicted). The M1 gate's F1, before CM2.1b (the author's order, Q4).
- Tests: the file's own (each case runs, deterministic in the process).
- Checks: fmt, clippy `--all-targets`, `cargo test` (the binary builds); the release run
  on the branch and, the same file, on a `main` worktree: seven dumps `cmp` equal.
- FNO: no source change.
- Matrix: none.
- Review: plan review PASS (its option gaps closed in the sweep); code quality APPROVE with
  findings, A− (1–4 fixed; 5, the `/verify` skill's wording of the guard, left for a docs
  change).
- Follow-ups: none; CM2.1b (#249) resumes on these dumps.

## 2026-12-10: CM2.1b TFNO in the FNO
- Done: `FNOConfig::factorization` and `rank` (`None`: today's FNO; an unset rank is 1),
  `FNOConfig::with_tfno_defaults` (the neuralop preset, Tucker, rank 0.1), saved under kind
  `"fno"` (no second kind, the author's decision of 2026-12-08); `train_poisson`'s
  `FNO_PRESET=tfno`. `init` panics on a rank without a factorisation, and on factorised
  separable weights. CM2.1a's F2 first: `ComplexTensor` in `utils::complex` for the
  factorised layer and GaLore; F6: the factorised parity helpers through the shared harness.
  Paused 2026-12-09 for CM1.9a (the author's order), resumed on its dumps.
- Tests: `tests/parity_tfno.rs`, 2.0.0's 2D `TFNO` (fixture `tfno2d`,
  `tools/parity/generate_factorized.py`), output 2.9e-7, every parameter's gradient ≤ 1.1e-6
  (D3 1e-5); f64 `#[ignore]`d (4.3e-9). Unit: the preset, tensorly's Tucker ranks in the
  model, an unset rank, the saved `"kind": "fno"` and the round trip, the panics; f16 input
  through each factorised layer (Tucker 5.6e-4, CP 6.9e-4, TT 6.7e-4 from f32).
- Checks: see the PR (fmt, clippy default/`--examples`/`--all-targets`, `cargo test`,
  `cargo doc`; `--features metal`: `gpu_parity`, `parity_factorized`, `parity_tfno`,
  `parity_spectral_conv`, `parity_fno`); `fno_bit_identity`'s seven dumps equal `main`'s.
- FNO: unchanged bit for bit with `factorization` unset.
- Matrix: `TFNO` done; the `FNO` row's `factorization` and `rank`.
- Review: plan review PASS (3, 4, 6, 8 fixed; 5 kept; 7 to CM1.9b); code quality APPROVE
  with findings, B+ (F1–F4, F6 fixed; F5 kept, the harness's pattern).
- Follow-ups: CM1.9b's line (a second `TFNO` fixture, odd counts under `max_n_modes`).

## 2026-12-10: CM0.8 Connect the registry to the stack
- Done: (F2) one public reader, `RunDir::model_config::<C>()`, the FNO-only one and
  `model_config_of` retired, the kind check once in `registry::config_of` and the
  path-prefixed read once in `registry::read_model_cfg`; `examples/train/common.rs`'s
  `Session<M, C>`, `session::<M, C>`, `reopen::<M, C>` over `M: Operator`. (F4)
  `OperatorConfig` in `models/operator.rs`; `registry` imports `operator`, not the other way.
  (F1) branch (a): `Model<R>` removed. Burn's derived enum `Module` enters the variant name
  as a module (burn-derive 0.23.0-pre.2 `codegen_enum.rs`, `gen_visit` and `gen_map`), so
  every parameter would be `Fno.<path>` and no saved run would load; read in the source in
  place of a spike. (M0 F5) `models/fno/spectral_layers.rs`: `SpectralLayers`
  (`set_layer_modes`, `layer_spectral_weights`) with `FNO::with_layer_modes` beside it, behind
  one defaulted hook, `Operator::spectral_layers_mut`.
- Tests: `registry::tests::config_of_checks_the_kind_once` (new);
  `operator::tests::spectral_layers_default_to_none_and_reach_the_fno` (the hooks test on the
  new hook); `trainer::tests::incremental::incremental_grad_criterion_on_a_model_without_spectral_layers_panics`
  (new: that case now names the missing layers, not a separable layer); the `runs::tests`
  `a_run_*` tests through `model_config::<FNOConfig>()`, error texts unchanged;
  `registry`'s `model_builds_by_name_and_forwards_as_the_fno` removed with its subject.
- Checks: ran `cargo fmt -- --check`; clippy (lib, examples, all targets, `datagen`,
  `mlflow`); `cargo test --no-fail-fast` (807 passed, 41 binaries; an earlier run hit the
  known flake `mixed_losses_track_f32`, #259's); `cargo test --features datagen` (all
  passed); `cargo test --features mlflow --lib` (620 passed); `cargo doc --no-deps` (no
  warnings); `fno_bit_identity` against the base commit 5323068 (the four dumps identical);
  old runs against 5323068: `burgers_resolution` on a pre-CM0.4 Burgers run (rates 8, 2) and
  `poisson_matrix` on 8 pre-CM0.4 2D runs, outputs identical. Metal: the touched lib tests (`models`, `runs`, incremental; 146 passed)
  and `gpu_parity` (9 passed) with `--features metal`.
- Decisions: Q1 (touching `fno/mod.rs` and `train/poisson.rs`, also in #249) answered
  2026-12-10: go ahead; whichever merges second merges `origin/main`.
- Review: plan review PASS, no blockers (A1 fixed by the new test; A2, a missing
  `model_cfg.json`'s error text now the io error as `any_model_config`'s, in the PR; A3 these
  runs recorded here). Code quality APPROVE with findings, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm0-8.md`, local): F-B and
  F-C (`read_model_cfg`) fixed; F-A (the trait in `models/fno/`, which generic code imports)
  left to the author, the roadmap asking for an FNO-side trait; F-D left to keep clear of
  #249's hunks; F-E pre-existing.
- FNO: unchanged bit for bit (`fno_bit_identity`, the old-run diffs).
- Matrix: `BaseModel` and `get_model` rows (CM0.8 added; `Model<R>` gone).
- Follow-ups: CM2.2's line, a model built by name for the second kind needs its parameter
  paths remapped or a hand-written `Module`; F-C's `any_model_config` revisited there.

## 2026-12-10: CM0.9 Parity test tooling
- Done: (F7) every parity test binary declares its shared helpers `pub mod`, and every
  `#[allow(dead_code)]` in `tests/` is gone (41), in place of the roadmap's test-support crate
  (the author's answer, 2026-12-10: no workspace member, no `Cargo.toml` change); the reason
  in `tests/parity_common/mod.rs`. (F8) `tools/parity/fixtures.py`, the one writer: the
  format's constants, sidecar text, provenance, `finish`; each generator yields
  `(name, data, meta)` and `fixtures.main` writes them all or, with `--check`, compares them
  all (CM0.2's F1). `generate_factorized.py` and `generate_precision.py` gain `--check`.
- Tests: the parity binaries, bodies unchanged; every CPU generator's `--check` (129
  fixtures) same bit for bit, and a write run leaves `tests/fixtures/parity/` unchanged.
- Checks: see the PR (fmt, clippy default/`--examples`/`--all-targets`/`datagen`/Metal,
  `cargo test`, `--features datagen`, `cargo doc`). Pending: `generate_precision.py --check`
  on cuda (VM).
- FNO: no source change.
- Matrix: none.
- Review: plan review PASS; code quality APPROVE with findings (F2, F3, F5–F7 fixed; F1, F4
  left, below).
- Follow-ups: in the PR text: the format checks (dtype, D8's P bound) and the parameter count
  still per generator (F1); `tests/gauss_newton_f64.rs` keeps `mod flex_f64` (F4).

## 2026-12-10: CM1.9b1 The trainer tidy
- Done: CM1.9b split into b1–b4 (the author's answers Q1–Q4). (M0 F10) `step::forward_flat`,
  the one forward, cast, flatten and decode of `forward_loss` and `GridResidual::residual`
  (the GN residual gains CM1.7h's cast, f32 to f32). (M0 F3) `StepSinks::none()` / `::gn(f)`,
  the `run_loop` wrapper gone, `run_loop_with` renamed `run_loop`. (M0 F11) every function and
  struct of `training/` generic in `<M, R, RM1>`; no call site changed. (F2, library side)
  `TrainingConfig::validate` (adam_epochs, incremental and mixed precision off GN/L-BFGS,
  `every_epochs ≥ 1`, and new, `loss_scale` positive and finite), called by `build_components`
  and the loop; `one_device_only` in place of the loop's six asserts and `replicas`' one.
  (F10) the incremental schedules as Burn `Config` JSON, every float as its bit pattern; no
  `SCIMLIN1` decoder (Q4: none of the Mac's 371 runs has an incremental config, the VM's runs
  are not incremental); one `runs::paired` for the three resume mismatch panics, reworded.
- Tests: `config::tests::validate_accepts_every_arm_and_names_each_rule`,
  `one_device_only_names_the_option`, `incremental::tests::state_bytes_keep_nans`,
  `state_bytes_keep_f64s_exact` (failed on the first serde version by one ulp),
  `checkpoint::tests::paired_needs_both_or_neither` (new); every moved `#[should_panic]` and
  the codec round-trip tests unedited; trainer tests: call sites only.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `datagen
  --all-targets`); `cargo doc --no-deps` (no warnings); `cargo test` (824 passed); `cargo test
  --features datagen` (933 passed); `cargo test --features metal --lib
  neural_operators::training` (84 passed); `fno_bit_identity` against the base fee93a8: the
  eight dumps identical.
- Decisions: Q1–Q4 (the split, b4 after CO1.7, library side only, no `SCIMLIN1` decoder) and
  Q5–Q6 (no `weight_decay` rejection, the budget's arm rule stays in `common.rs`), the
  author's, 2026-12-10, as recommended.
- Review: plan review BLOCKED on one finding, the loss gap's f64s moved by an ulp through
  serde_json (built without `float_roundtrip`): fixed by bit patterns and a test; its findings
  2–6 fixed or recorded in the plan. Code quality APPROVE with findings, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm1-9b1.md`, local): F2–F4,
  F6–F8 fixed; F1 into CM1.9b4's line; F5 goes with F1.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: none.
- Follow-ups: CM1.9b4's line (`TrainingComponents` carrying its config, F1; `common.rs`'s
  asserts to `validate` and its decay written 0 under SOAP and `NeuralopAdamW`, Q5).

## 2026-12-10: CM1.9b4 One Poisson stage config
- Done: (F3) `PoissonConfig::for_stage(base, s, file, train, test)` in `data/loaders/poisson`,
  n and K from the sidecars (which must agree), d `TRANSFER_DEGREE`, each split's commit its
  sidecar's; `poisson_parity`, `train_poisson` and `train_poisson3d` build their configs with
  it. (F2, examples side) `TrainingConfig::validate` in `common::create_run`, on the final
  config before the run directory exists, in place of `common.rs`'s duplicate `LOSS_SCALE`
  assert; incremental with Gauss–Newton or L-BFGS now fails before the directory is made.
  (Q5) `train_cfg.json`'s `weight_decay` 0 under SOAP and `NeuralopAdamW`, from the arm match;
  their optimiser configs keep `WEIGHT_DECAY`. (F1, F5) `TrainingComponents` carries its
  config (private `cfg`, set by `build_components` after `validate`); `training_loop`,
  `run_loop` and `train_components` drop `train_cfg` (the last loses its
  `too_many_arguments` allow); the loop's second `validate` goes, its one-device check stays,
  against `components.cfg`.
- Tests: `data::loaders::poisson::tests::for_stage_reads_the_sidecars`,
  `for_stage_rejects_sidecars_of_two_sets`, `trainer::tests::replicas::
  replicas_of_another_config_are_refused` (fails with the guard removed); every other test
  edited at its call only. Examples on the Mac (Flex, release), against `main`'s build: the
  saved data, model and train configs of seven invocations (2D default, 2D subset N 500,
  SOAP, neuralop-adamw, mixed precision, 3D Poisson, 3D Laplace) identical but
  `weight_decay` 1e-4 → 0 under SOAP and neuralop-adamw; `poisson_parity export` the same
  bytes; `LOSS_SCALE=-1` and `INCREMENTAL` with `gauss-newton` panic with `validate`'s
  messages and leave no run directory.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `datagen
  --all-targets`); `cargo test` (827 passed); `cargo test --features datagen` (936 passed);
  `cargo doc --no-deps`; `fno_bit_identity` (release) against `main`'s 5d20f32: the eight
  dumps identical. Not run: `--features metal` (no tensor op changed).
- Decisions: none new (Q5 and Q6 of 2026-12-10 applied).
- Review: plan review PASS (two advisories, in the PR text). Code quality BLOCKED, grade B
  (F1: the one-device check dropped while `replicas` is a public field) → APPROVE with
  findings, grade A− (r2): F1–F5, F7 fixed in round 1; r2's N1 (a test for the guard) and
  N2 (a closure name) fixed; F6 (`common.rs` at 921 lines) left.
- FNO: unchanged bit for bit (`fno_bit_identity`, the dumps against `main`'s).
- Matrix: none.
- Follow-ups: in the PR text: `TrainingConfig::weight_decay` is unused under Gauss–Newton
  and L-BFGS too; `NeuralopAdamW`'s decay still goes through f32 (1.0000000475e-4);
  `TrainingComponents::with_replicas` once a second caller attaches replicas; split
  `common.rs`'s argument parsing if it grows (F6).

## 2026-12-10: CM1.9b2 The FNO's config and activation
- Done: (F12) `BlockMlpConfig`, `FNOConfig`, `PositionalEmbedding`, `impl FNOConfig` and
  `coord_channels` moved unchanged into `models/fno/config.rs` (`mod.rs` 858 → 446 lines),
  re-exported, so no path changes. (F13) `Activation` moved unchanged to `layers/activation.rs`
  (re-exported as `models::fno::Activation`); `ChannelMlpConfig::activation` takes it in place
  of Burn's `ActivationConfig` (default `Gelu`), the field `#[module(skip)]`: Burn's `Gelu`,
  `Tanh` and `Relu` call the same `burn::tensor::activation` functions, and held no tensors, so
  weights and checkpoints (Burnpack, by path) are unchanged; Burn's PReLU and other slopes are
  no longer choosable. CM1.9d's follow-ups: `precision_spectrum_is_normalised_on_large_grids`'s
  cause (unseeded draws; over 200 honoured seeds 1 over the 2e-3 bound, 2.45e-3 at seed 13, the
  draws with a small f32 peak, f16's absolute error ~9e-4 in all) and its fix (fixed weights,
  a mean-1 wave input, the bound unchanged); `wave_input` beside `random_input`; `device.seed`
  removed from `check_batch_rows_identical`, `check_forward` and `gradients_match_reference`.
- Tests: the precision test, Half 5.72e-4 and Mixed 5.58e-4, the same in 50 of 50 runs of the
  lib binary under parallel load (622 passed in each); every other test unedited but
  `tests/parity_common/block_parts.rs`'s call site (`Activation::Tanh`).
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `datagen
  --all-targets`, `metal --all-targets`); `cargo doc --no-deps` (no warnings); `cargo test`
  (824 passed); `cargo test --features datagen` (933 passed); `--features metal` the fno (81)
  and layers (79) lib tests and `gpu_parity` (9); `fno_bit_identity` against `origin/main`
  (5d20f32): the eight dumps identical.
- Review: plan review PASS (two advisory notes, no change). Code quality APPROVE with findings,
  grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm1-9b2.md`, local): F1 (the
  feature matrix's `ActivationConfig`) and F4 (a comment) fixed; F2 (the wave formula in two
  test modules, mean 0 and mean 1) and F3 (`coord_channels` beside `PositionalEmbedding`) left,
  in the PR text.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `ChannelMLP` row's activation.
- Follow-ups: none.

## 2026-12-10: CM1.9b3 The M1 gate's Q1 options
- Done: `FNO::forward_with_layer_output_shapes` (2.0.0's `output_shape` list, one shape or
  `None` per layer; `forward_with_output_shape` now the list `[None, …, Some(shape)]`);
  `ChannelMlpConfig::dropout` and `BlockMlpConfig::dropout` (2.0.0's `channel_mlp_dropout`:
  Burn's dropout after every layer, the last included, as 2.0.0's code, on only on an autodiff
  device; `None` is 0, so saved configs load). Fixtures `fno2d_layer_shapes`, `fno2d_dropout`,
  `channel_mlp_dropout1d` (a seeded 2.0.0 training step), `tfno2d_max_modes` (f32, f64) and
  `tfno2d_odd` (f32).
- Tests: `fno2d_layer_shapes` and `fno2d_dropout` within D3 (f32); the list's edge cases bit for
  bit; `dropout_is_on_in_training` (the eval test not vacuous); the mask statistics against
  2.0.0's step (kept entries × 2 within D3 on both sides, dropped fraction 0.481 against the
  crate's 0.504, σ 0.011); `tfno2d_max_modes` output 6.3e-7, gradients ≤ 1.2e-6 (f64 ignored,
  1.095e-9); `tfno2d_odd_under_max_modes_is_not_representable` (8.5e-4).
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `datagen
  --all-targets`); `cargo doc --no-deps`; `cargo test` (841 passed); `cargo test --features
  datagen` (950 passed); `fno_bit_identity` against `main`'s 433cb77: the eight dumps
  identical; `generate.py --check`, `generate_factorized.py --check`. Not run: `--features
  metal` (no op on a default path changed).
- Decisions: question 1 for sign-off: an odd centred count under a larger `max_n_modes` is not
  representable in the corners (2.0.0 keeps `m − 1` negative frequencies, the corners `m`):
  (a, recommended) a recorded limit; (b) a CONVENTIONS §5 change.
- Review: plan review PASS (advisories fixed or in the PR). Code quality APPROVE with findings,
  grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm1-9b3.md`, local): F1–F6
  fixed.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `FNO`, `TFNO` and `SpectralConv` rows.
- Follow-ups: none: question 1 answered (a) on 2026-12-11, plus the incremental check below.
  CM1.9b ticked (all four parts).
- 2026-12-11, the author's answer: (a), the limit recorded. Addition: the incremental mode
  schedule can reach an odd count below the maximum (2D and above, every growth of two steps
  or more), so `TrainingConfig::validate` now rejects it (`IncrementalModes::check_representable`,
  two tests); the two 2D trainer tests' axis-0 maximum is 3 (one growth step). The `IncrementalFNOTrainer` row.

## 2026-12-14: CM2.0a The 2.0.0 → main review
- Done: D1 amended (the author, 2026-12-11: the reference is `neuraloperator` main at
  `a6648ee`, 2.0.0 the earlier pin); CM2.0 added ahead of CM2.2. The diff 2.0.0 → `a6648ee`
  (70 commits, 38 touching `neuralop/`; 63 files) read module by module and classified in `tasks/CM2.0a.md`. On the
  paths the crate matches, main's defaults give 2.0.0's outputs except: the spectral layer on
  odd grid extents (#688, a fix), on a resized output whose kept modes fill the last axis
  (`enforce_hermitian_symmetry`'s default zeroes an ordinary bin there, #702, apparently a bug
  of main's), `ICLoss`'s target (the label in place of the input, every channel; #683), the GaLore projector (refresh every
  gap, warm start, at most 10 sweeps; #730) and the linear lifting (removed). Existing fixtures
  that change: `spectral_conv2d_odd_extent`, `fno3d_scaling` (`generate_galore.py`'s would,
  frozen at 2.0.0 by the author's decision B). The other
  new FNO options (`conv_bias_kernel`, `norm_groups`) default to 2.0.0's behaviour. New items: ConditionalFNO,
  RNO, OTNO, TensorGRaD. CM2.0 split into CM2.0a–g; CM2.9, CM2.10, CM3.7, CM3.8 added.
- Tests: none (docs). Checked in `tools/parity`'s environment (torch 2.9.0, CPU): main's
  Hermitian inverse is bit for bit 2.0.0's `irfftn` (f32, f64, 1D–3D, odd and even extents)
  when the output keeps the input's extents, 0.50 off on an upsampled last axis;
  `lifting_channel_ratio=0` fails in main's forward.
- Checks: none (docs only; CI's changes job skips the three jobs).
- Decisions: the preset, the author 2026-12-14: option (a), `with_neuralop_defaults` follows
  main's default FNO; decision A2 (2026-12-14): no exception to constraint 1, the preset
  changing no output today; decision B: `generate_galore.py`'s fixtures frozen at 2.0.0.
  Questions 1–6, answered by the author 2026-12-14 (`tasks/CM2.0a.md`, Decisions): GaLore's
  main behaviour as options, the defaults 2.0.0's; `ic_loss` follows main; the linear-lifting
  pair frozen as 2.0.0 fixtures; yes to the pin (a git dependency on `a6648ee`), fixtures
  regenerated in place; the new items after M2's existing 2.0.0 tasks; the crate keeps its
  inverse on resized outputs, a known difference against main's default, not reported upstream.
- Review: plan review FAIL, five blocking items, all fixed: the Hermitian default changes
  resized outputs (`fno3d_scaling`); `generate_galore.py`'s fixtures change at main;
  `spectral_conv2d_odd_extent` changes; CM3.7 and CM3.8 lacked *Done when*; `ICLoss`'s change
  misdescribed. Advisories fixed. After the author's decisions A2 and B, an independent check's
  fixes, re-review FAIL (two blocking: `generate_adamw.py` imports the frozen generator;
  question 2's kept text), fixed; third review PASS. No code-quality review (docs-only task).
- FNO: not touched.
- Matrix: the reference note; "Appendix: neuraloperator main at `a6648ee`" (changes to
  existing rows, new items).
- Follow-ups: CM2.0b–g, CM2.9, CM2.10, CM3.7, CM3.8 (roadmap).

## 2026-12-14: CM2.0b Fixtures at main
- Done: `tools/parity` on `neuraloperator` main at `a6648ee` (a git dependency, `setuptools<80`
  from main's `doc` extra; relocked); every sidecar's version names the commit (from
  `direct_url.json`); `structured` moved to `fixtures.py`, so `generate_adamw.py` runs at main;
  `fixtures.FROZEN`, the 2.0.0-only list (the linear-lifting pair, `generate_galore.py`'s four),
  skipped and named at main. Six CPU generators rerun at main, 128 files regenerated in place:
  123 bit for bit, `spectral_conv2d_backward_f32` within D3, `spectral_conv2d_odd_extent` (#688),
  `fno3d_scaling_f32` (#702) and `spectral_conv2d_backward_f64` (#702) changed, each traced
  by switching the change off (`results/cm2-0b.md`). Of those, `spectral_conv2d_odd_extent` and
  `fno3d_scaling_f32` are committed at 2.0.0 until CM2.0c (on `fixtures.FROZEN`, question 1 (c)).
- Tests: the changed scripts' `--check` at 2.0.0 (a scratch environment from main's lock): all
  135 CPU files the same; at main each generator's `--check` after writing: exit 0. Parity
  binaries, unedited: 159 passed, 2 failed (`odd_extent_is_not_representable`: the crate now
  within D3 of main, 3.6e-7; `fno3d_scaling_matches_2_0_0`: 5.6e-3, question 6 (b)), 23
  ignored; the ignored ones fail alike on both fixture sets. With the committed files: 161
  passed, 0 failed, 23 ignored.
- Checks: `cargo fmt -- --check`; `cargo clippy --no-deps --all-targets -- -D warnings`;
  `cargo test` (844 passed, 0 failed); `cargo doc --no-deps`; links. Not run:
  datagen and metal (no Rust changed), `generate_precision.py` (cuda; CM2.0b2).
- Decisions: question 1 (merging with the two failing tests) answered by the author 2026-12-14:
  (c), their three files kept at 2.0.0 until CM2.0c, which regenerates them and edits the two
  tests (its roadmap line). Question 2 (the cuda run) answered by the author 2026-12-15: no VM
  run in this task, the cuda fixtures a follow-up task, CM2.0b2.
- Review: plan review PASS (advisories fixed). Code quality APPROVE with findings, grade A−, no
  blockers (`docs/code-quality/thermo-nuclear-review-2026-12-14-operators-cm2-0b.md`, local):
  F1–F5 fixed; F6 (the README's 2.0.0 text) is CM2.0g's.
- FNO: not touched (no Rust).
- Matrix: the main appendix's Hermitian row (finding 1) and `AdamW` row (unchanged at main).
- Follow-ups: the three kept files and two tests for CM2.0c (its roadmap line); finding 1 for CM2.0c (its roadmap line: the backward-norm rounding recorded with
  question 6); the cuda fixtures at main in CM2.0b2; the README's rewrite in CM2.0g.

## 2026-12-15: CM2.0c The spectral layer at main
- Done: no file in `src/`: the crate's corners never had 2.0.0's one-bin shift, which main fixed
  (#688), and the crate keeps its inverse (CM2.0a question 6 (b)). The three files CM2.0b kept at
  2.0.0 regenerated at main (`spectral_conv2d_odd_extent_{f32,f64}`; `fno3d_scaling_f32` with
  `enforce_hermitian_symmetry=False`, its arrays bit for bit 2.0.0's) and off
  `fixtures.FROZEN`, now a plain set of names. New fixtures `spectral_conv3d_odd_extent_{f32,f64}`,
  `factorized_tucker2d_odd_extent_f32`, `fno2d_odd_extent_f32` (the preset) and
  `fno3d_scaling_hermitian_f32` (main's default).
- Tests: `odd_extent_is_not_representable` became `spectral_conv2d_odd_extent_f32_matches_main`.
  Within D3 in f32: the 2D, 3D and Tucker layers and the preset FNO on odd extents (3.6e-7,
  3.3e-7, 2.8e-7 with gradients ≤ 6.5e-7, 3.2e-7), `fno3d_scaling` (6.1e-7). The known
  difference against main's default, 5.6e-3, asserted between D3 and 1e-2. The two f64 twins
  `#[ignore]`d (2.5e-7, 2.0e-7), as their family.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`); `cargo doc
  --no-deps`; `cargo test` (848 passed, 0 failed, 32 ignored); `--check` of the six CPU
  generators at main. Not run: datagen and metal (no file in `src/` changed).
- Decisions: none; no questions.
- Review: plan review PASS (two advisories, fixed). Code quality APPROVE with findings, grade A−,
  no blockers (`docs/code-quality/thermo-nuclear-review-2026-12-15-operators-cm2-0c.md`, local):
  all nine fixed.
- FNO: unchanged bit for bit (`src/` is `main`'s tree).
- Matrix: the `FNO` and `SpectralConv` rows (the odd-extent limit removed; CM1.9b3's stays), the
  main appendix's spectral, Hermitian and preset rows.
- Follow-ups: none.

## 2026-12-15: CM2.0f `ICLoss` at main
- Done: `equation_losses::ic_loss` follows main's `ICLoss` at `a6648ee` (#683; CM2.0a question
  2 (a)): every channel at the first time, against the label, on a tensor of any rank from 3
  (2.0.0, and the crate until now, took the first channel, against the input). New fixture
  `ic_loss2d_{f32,f64}` (3 channels, 4 times, a 6 × 5 grid) from `generate_losses.py`.
- Tests: `ic_loss2d_{f32,f64}_matches_main`, equal to main in f32 and 4.3e-16 in f64 (1.3e-1
  off with the first channel only, kept as `ic_loss2d_first_channel_fails_parity`); the
  one-channel `ic` key of `equation_losses_{f32,f64}` by its unedited tests.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`); `cargo doc
  --no-deps` (no warnings); `cargo test` (851 passed, 0 failed, 32 ignored);
  `generate_losses.py --check` at main (18 files the same, no existing one changed);
  `fno_bit_identity` against `origin/main` (7359a49): the eight dumps identical. Not run locally:
  datagen and metal (one ungated loss function changed, no caller outside the tests).
- Decisions: none; no questions.
- Review: plan review PASS (four advisories: three texts fixed, the fourth the bit-identity run
  above). Code quality APPROVE with findings, grade A, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-15-operators-cm2-0f.md`, local): all five
  fixed.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the equation-loss row and the main appendix's `ICLoss` row.
- Follow-ups: none.

## 2026-12-15: CM2.0e GaLore at main
- Done: main's GaLore schedule as option values on `TensorGaLoreConfig` and
  `AdamWGaLoreConfig`: with `refresh` the first `project` may have any `iter`,
  `warm_restart: Some(true)` starts each refresh from the previous factors,
  `tucker_n_iter_max: Some(10)` caps the sweeps. The defaults (`None`) are 2.0.0's; a config
  saved before loads with them. Both configs' rules in `TensorGaLoreConfig::validate`, run when
  the optimiser is built (a gap of 0; `warm_restart` without `refresh`).
  `tools/parity/generate_galore_main.py` writes six fixtures at main.
- Tests: `tests/parity_galore_main*.rs`. The projector at a first call off the gap, a kept step
  and two refreshes, warm and fresh, every factor and both products: f32 ≤ 4.5e-6, f64 ≤
  1.2e-14, complex f32 ≤ 6.9e-6, complex f64 ≤ 7.4e-14 (main's `cfloat` cast lifted). Without
  the cap or the warm start every case misses by ≥ 1.4e-2. `NeuralopAdamW` over three gaps: f32
  ≤ 1.2e-7, f64 ≤ 1.5e-13. 2.0.0's fixtures and tests: as before.
- Finding: in f32 the factors of noise are often ill-conditioned, so the seeds are chosen by a
  rule that does not involve the crate (the generator's docstring). The complex f32 cases cannot
  be guaranteed within D3 at any seed or rank tried (1.5e-5 at worst); the f64 fixture is their
  strict check.
- Checks (after merging `origin/main` at 49ec7ca): `cargo fmt -- --check`; clippy (lib,
  `--examples`, `--all-targets`, datagen); `cargo doc --no-deps`; `cargo test` (871 passed, 0
  failed, 32 ignored); `cargo test --features datagen` (996 passed, 0 failed, 34 ignored);
  `generate_galore_main.py --check` and `generate_adamw.py --check` at main (all the same); the
  GaLore f32 binaries with `--features metal`: 20 passed, 1 failed (the follow-up below).
- Decisions: the author 2026-12-15, question 1 (a): the options are config fields, and
  `tests/parity_galore_common/mod.rs`'s struct literal gains two `None` fields, the parity
  tests' only edit.
- Review: plan review PASS, advisories fixed. Code quality APPROVE, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-15-operators-cm2-0e.md`, local): F1, F2 and
  F4–F7 fixed; F3: the docstring says the seed search is not kept.
- FNO: not touched (`optim/` only).
- Matrix: `AdamW`, `TensorGaLoreProjector`; the main appendix's two rows.
- Follow-ups: on metal `parity_adamw_galore`'s `matrix_galore_f32_matches_2_0_0_f64` fails at
  1.604e-5 against its bound 1.395e-5, the same on `main` at 4c27558 (1.3e-5 when CM1.7b
  measured it); its roadmap line is in CM2.0g.

## 2026-12-15: CM2.0d The FNO block options of main
- Done: `FNOConfig::conv_bias_kernel` (main's, #722: with the linear skip, a bias-free `"same"`
  convolution of kernel k, 1D–3D; `Skip::Local`, `Skip::local`) and `FNOConfig::norm_groups`
  (#715; `NormKind::init_grouped`), each `None` today's. `init` panics on a kernel above 1
  without the linear skip, as main, and on groups without a group norm, which main ignores.
  Burn's `Conv3d` module rejects `"same"` with an even kernel (Burn #2676), so the skip calls
  Burn's convolution functions, which take asymmetric padding. Six f32 fixtures at main.
- Tests: `tests/parity_fno.rs` against main, relative max error: `fno1d_conv_bias_k3` 1.9e-7,
  `fno1d_conv_bias_k4` 9.4e-8, `fno2d_conv_bias_k4` 1.1e-7, `fno3d_conv_bias_k2` 1.0e-7,
  `fno3d_conv_bias_k3` 3.3e-6 (torch's f32 output there is 2.6e-6 from its f64 one),
  `fno2d_norm_groups` 4.5e-7; one group in place of three breaks D3. An even kernel's side and
  its gradients in closed form, 1D–3D; the rejected options; an old `model_cfg.json`.
- Checks: after merging `main` (79f0b0e): `cargo fmt -- --check`; clippy (lib, `--examples`,
  `--all-targets`, `datagen --all-targets`); `cargo doc --no-deps`; `cargo test` (889 passed);
  `cargo test --features datagen` (1014 passed); `generate.py --check`; `fno_bit_identity` against
  79f0b0e: the eight dumps identical. Before the merges, which changed no file in `layers/` or
  `models/`: `--features metal` `parity_fno` (47), the fno (88) and layers (84) lib tests and
  `gpu_parity` (9). Not run: cuda.
- Decisions: none.
- Review: plan review PASS (advisories fixed, or in the PR text). Code quality APPROVE with
  findings, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-15-operators-cm2-0d.md`, local): F1 (one
  skip variant, not one per rank), F2 (`init_grouped`), F4 (the gradient tests) and F5 (docs)
  fixed; F3 in CM2.2.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `FNO`, `FNOBlocks`, `skip_connection` and norm rows; the main appendix's option rows.
- Follow-ups: `FNOConfig::init`'s option checks into one `validate` (CM2.2).

## 2026-12-16: CM2.2a The FNO config's checks in one `validate`
- Done: the ten option checks of `FNOConfig::init` in one private `validate`, run before any
  weight is drawn, the messages unchanged; the layers keep the checks on their own arguments.
  CM2.2 split into CM2.2a–e (proposed), with seven questions for the author (`tasks/CM2.2a.md`).
- Finding: main's `UNO` raises `ValueError` with its own default `channel_mlp_skip`,
  `"soft-gating"`, under its default horizontal skips, even at a constant width (run at `a6648ee`).
- Tests: the panic tests, unedited (each check has one).
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`); `cargo doc
  --no-deps`; `cargo test` (889 passed, 0 failed, 32 ignored); `fno_bit_identity` against 0e1eea3:
  the eight dumps identical. Not run: datagen and metal (no tensor operation changed).
- Decisions: none; seven questions open, for CM2.2b–e.
- Review: plan review PASS, three advisories, fixed or in CM2.2b's line. Code quality APPROVE,
  grade A, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-16-operators-cm2-2a.md`, local): F1–F3 fixed.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: no row changes.
- Follow-ups: CM2.2b–e (roadmap).

## 2026-12-16: CM3.1 Spike: spherical harmonic transforms
- Done: `spikes/sht/` (a non-default workspace member): the equiangular and Gauss–Legendre grids,
  the Legendre tables, `RealSht` and `InverseRealSht` on Burn's `rfft`, `irfft` and batched matmul;
  `tools/parity/probe_sht.py` writes the references from `torch_harmonics` 0.7.4 (main's `doc`
  extra) in the existing locked environment. Report `spikes/sht/REPORT.md`.
- Tests: eight in the spike, without a reference (closed forms, a round trip, the rejected
  shapes), on Flex and Metal. Against torch_harmonics in f64, six cases: nodes and weights
  ≤ 7.8e-15, tables ≤ 4.3e-14; f32 transforms and gradient ≤ 6.4e-7 on Flex, ≤ 1.9e-6 on Metal.
  Cost: on Metal about 0.4 to 0.7 of the 2D FFT pair; on Flex 1.3 to 3.4 times torch's CPU time.
  Found: the equiangular grid is exact only for lmax ≤ (nlat + 1) / 2; the recurrence, torch_harmonics'
  too, fails above degree about 1,900.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`; the spike on Flex and
  Metal); `cargo doc --no-deps`; `cargo test` (889 passed); `cargo test -p sht-spike` on Flex and
  Metal (8 each). Not run: cuda; `datagen` (no file in `src/` changed).
- Decisions: none.
- Review: plan review FAIL → PASS, code quality BLOCKED → APPROVE, grade A−, two rounds each
  (`docs/code-quality/thermo-nuclear-review-2026-12-16-operators-cm3-1.md`, `-r2.md`, local). The
  blocker of both, a copy of the crate's `clencurt`, removed; every other finding fixed.
- FNO: not touched.
- Matrix: the `SphericalConv` row.
- Follow-ups: cuda timings, the CONVENTIONS section and the degree limit, all in CM3.2's entry.

## 2026-12-16: CM2.0g The re-pin's close
- Done: the feature matrix read against `neuraloperator` main at `a6648ee`: its title and header,
  every row, the main appendix folded into the rows (its new items in their tables), the options
  appendix regenerated with `ast`; a list of the evidence still from 2.0.0 (the four cuda
  precision fixtures until CM2.0b2, the linear lifting, GaLore without a refresh, CM1.8).
  `tools/parity/README.md` and root `CLAUDE.md`'s 2.0.0 lines. Stale cells corrected:
  `TFNO` "done" to partial (the `FNO` row's missing options apply), `ChannelMLP`'s dropout (done in
  CM1.9b3), the patching transforms' task (left out by CM1.7d), `validate_scaling_factor`'s status
  ("not planned (internal)"), where main uses the sinusoidal and rotary embeddings (not in
  CODANO), and CM1.9b3 and CM1.7g among the tasks of `FNO` and `SpectralConv`.
- Tests: one edited, on the author's answer: `matrix_galore_f32_matches_2_0_0_f64`'s bound on a GPU
  backend. For the docs, mechanical, against a clone: the `ast` script on tag 2.0.0 reproduces the
  replaced appendix; each of the 201 public items at main is in a row, the 13 `mpu` functions by
  description; every source path exists at main; every item whose code differs between the two
  versions (docstrings stripped) is described in its row or changes no output; the 11 fixtures
  whose sidecar says 2.0.0 are the ones the header lists.
- Checks: every relative link in the changed files resolves. `cargo fmt -- --check`; clippy (lib,
  `--examples`, `--all-targets`); `cargo doc --no-deps`; `cargo test` (889 passed, 0 failed, 32
  ignored). The edited test, with its file's other four: Flex 8.279e-6 (bound 1.395e-5); metal
  (bound 2.79e-5) 1.604e-5 in 3 of 3 runs with the autotune cache kept, and with it deleted before
  each run 1.604e-5 in 4 of 6 and 1.316e-5 in 2; all passed. Not run: datagen locally (CI runs
  it), the other metal tests, the VM.
- Finding: on Metal `matrix_galore_f32_matches_2_0_0_f64` is at 1.316e-5 or 1.604e-5 (old bound
  1.395e-5), by the kernels CubeCL's autotuner picks and keeps in `target/environment/`: CM2.0e's
  failure and CM1.7b's pass are both right.
- Decisions: the author, 2026-12-16: CM2.0g does not wait for CM2.0b2. The two questions
  (`tasks/CM2.0g.md`), the author 2026-12-16: "yes go with (a) for both". 1: on a GPU backend the
  case is bounded by twice the reference's own f32 error (2.79e-5), Flex's bound unchanged
  (`tests/parity_adamw_galore.rs`, the only test edited). 2: the proposal's draft 0.3, with
  `docs/README.md`'s row and the roadmap's M4 heading.
- Review: plan review PASS, its five advisories fixed; after the author's answers FAIL on this
  entry, which predated the test edit, fixed. Code quality APPROVE, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-16-operators-cm2-0g.md`, local): F1 (this
  entry) and F4 (the parity README's opening) fixed; F2 needs nothing (the test compiles without
  the `flex` feature); F3 (a shorter test comment) not taken, the measurements being asked for.
- FNO: not touched (no file in `src/` or `examples/`).
- Matrix: every row.
- Follow-ups: CM2.0b2 updates the half-precision rows (its roadmap line).

## 2026-12-16: CM2.0b2 The cuda fixtures at main
- Done: `generate_precision.py`'s four files regenerated on the VM at main (`a6648ee`), in a
  cuda environment from `tools/parity/uv.lock` with torch's cu128 build (the docstring's recipe;
  pins in `tasks/CM2.0b2.md`); `tools/parity/train` stays at 2.0.0. Against 2.0.0's files:
  `spectral_conv1d_{half,mixed}` bit for bit; `fno2d_{half,mixed}` within D3, `output` alone,
  2.7e-5 and 2.2e-5. With `enforce_hermitian_symmetry=False` all four are 2.0.0's bit for bit:
  #702's split inverse is the whole difference, likely f16 rounding between its stages
  (`results/cm2-0b.md`, "The cuda fixtures"). `vm_cm1_7h.sh`'s fixture step removed: it would
  write 2.0.0's files over main's.
- Tests: the 2.0.0 environment's `--check` on the same GPU: the four committed files the same;
  main's `--check` after writing: the same. The first is also CM0.9's open `--check` on cuda.
  `tests/parity_precision.rs`, unedited: 4 passed on Flex (layer ≤ 9.6e-4, FNO ≤ 5.3e-5), Metal (7.2e-4, 5.4e-5) and cuda (7.9e-4, 5.4e-5).
- Checks: after merging `main` (9d376c7) and the test's wording: `cargo fmt -- --check`; clippy (lib,
  `--examples`, `--all-targets`); `cargo doc --no-deps`; `cargo test` (889 passed, 0 failed, 32
  ignored); `parity_precision` on Flex and Metal, the same errors; links. Not run: datagen
  locally (CI runs it); cuda after the wording edit (comments and a printed label).
- Decisions: the VM run, the author's go of 2026-12-16. Question 1 (`tasks/CM2.0b2.md`), the
  author 2026-12-16: "yes to the wording", (a): the test's comments and printed text name main; no
  assertion, bound or test name changed.
- Review: plan review PASS, its advisories fixed. Code quality APPROVE with findings, grade A−, no
  blockers (`docs/code-quality/thermo-nuclear-review-2026-12-16-operators-cm2-0b2.md`, local): F1,
  F2, F5–F7 fixed; F4 (what CM2.0g's text says of these files) with the merge of #301; F3 (the
  2.0.0 wording in `tests/parity_precision.rs`) on the author's answer.
- FNO: not touched (no file in `src/`).
- Matrix: the five half-precision rows and the header's list of evidence from 2.0.0.
- Follow-ups: none.

## 2026-12-16: CM2.2b One block for both models
- Done: the FNO's block forward moved to `models/fno/block.rs`, on a borrowed view of one layer's
  parts (`BlockRef`); the FNO keeps its flat lists, so its parameter paths. `FNOBlock`, one block
  that owns its parts, with its own widths in and out, built by `FNOConfig::init_block` (main's
  `FNOBlocks(in, out, n_layers=1)`), run onto given extents by `forward_to`. `init` and
  `init_block` share one builder per part and run `validate` first. An AdaIN block is rejected:
  `forward_to` takes no embedding, as main's `UNO` gives none. Three f32 fixtures at main.
- Finding: in a pre-activation block main builds the first norm on the output's width and runs it on
  the input, so its group and batch norms fail when the widths differ (run at `a6648ee`); here that
  norm has the input's width.
- Tests: `tests/parity_fno_blocks.rs` against main, relative max error on Flex:
  `fno_block_widths_post1d` 5.4e-7, `_pre2d` 5.6e-7, `_group3d` 3.2e-7. In
  `models/fno/tests/blocks.rs`: the original block with different widths, the first norm's width,
  and the rejected options. No existing test's assertion edited.
- Checks: after merging `main` (9d376c7): `cargo fmt -- --check`; clippy (lib, `--examples`,
  `--all-targets`, `datagen --all-targets`); `cargo doc --no-deps`; `cargo test` (897 passed, 0
  failed, 32 ignored); `cargo test --features datagen` (1041 passed, 0 failed, 34 ignored);
  `generate.py --check`; `fno_bit_identity` against 3e4d50c: the eight dumps identical;
  `--features metal`: `parity_fno_blocks` (13), `parity_fno` (49), `gpu_parity` (9), the fno lib
  tests (93). After merging `main` again (a401efc; no file in `src/`): `cargo fmt -- --check`,
  clippy (`--all-targets`) and `cargo test`, the same counts. Not run: cuda.
- Decisions: CM2.2's split and its questions 2–7, (a) each, signed off 2026-12-16 (the author).
- Review: plan review PASS, its four advisories fixed. Code quality APPROVE, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-16-operators-cm2-2b.md`, local): F1–F6 fixed.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `FNOBlocks` and `resample` rows.
- Follow-ups: CM2.2c–e (roadmap).

## 2026-12-18: CM2.3a The two convolutions
- Done: main's `FiniteDifferenceConvolution` as `layers/differential_conv.rs` (`FiniteDiffConvConfig`,
  `FiniteDiffConv<R>`, 1D–3D, `ConvPadding` periodic, replicate, reflect, zeros; groups) and its
  `EquidistantDiscreteContinuousConv2d` with torch_harmonics 0.7.4's piecewise-linear basis as
  `layers/disco.rs` (`EquidistantDiscoConv2dConfig`, `EquidistantDiscoConv2d`: isotropic and
  anisotropic kernels, groups, bias, stride; `filter`, main's `get_local_filter_matrix`). The
  rank-dispatched convolution and torch's `Conv` initialisation moved from `layers/skip.rs` to
  `layers/pointwise.rs` (`conv_nd`, `torch_conv_weight`), shared by the local skip and the new layer.
  Fixtures `diff_conv*`, `disco_conv*` from `tools/parity/generate_local_conv.py`.
- Finding: main builds the DISCO filter in f32, and at its default cutoff (`max(L_i / n_i)`, one grid
  spacing) the support's edge lies on grid points (`r = rc`): the values there are f32 rounding
  residue (down to 1e-7) that the normalisation divides by their own sum plus 1e-9, so they become
  O(1–60). The crate computes the filter in the layer's precision with torch's operations in order;
  torch's vectorised f32 `arctan2` is correctly rounded where libm's `atan2f` is one ulp low at
  `(0, −x)`, which moves a point across the edge, so the crate's f32 `atan2` rounds from f64.
- Finding: with a non-square local grid and a stride, main's output extents are `conv2d`'s, not
  `out_shape` (`(16, 20)` to `(8, 10)` with a 5 × 3 local grid gives 9 × 9); the crate is the same.
- Tests: `tests/parity_local_conv{,_f64}.rs`, nine cases each, relative max error on Flex: f32 ≤ 2.3e-7
  (DISCO filters ≤ 3.1e-8, three of four exact), f64 ≤ 3.5e-16. Unit tests: a linear field's
  directional derivative, periodic padding, the filter rows' integrals, the panics.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `datagen
  --all-targets`); `cargo doc --no-deps`; `cargo test` (905 passed, 0 failed, 32 ignored); `cargo
  test --features datagen` (1059 passed, 0 failed, 34 ignored); `generate_local_conv.py --check` (18
  same); `fno_bit_identity` against 2a50ef9: the eight dumps identical. After the review's last
  edits: clippy `--all-targets`, `cargo doc`, the layer tests, `parity_local_conv{,_f64}`,
  `parity_block_parts`. `--features metal` on the last commit: `parity_local_conv` (f32 ≤ 3.1e-7,
  the filters as on Flex), `parity_fno` (49), `gpu_parity` (9). Not run: cuda.
- Decisions: CM2.3's split and its five questions, (a) each, signed off 2026-12-18 (the author).
- Review: plan review FAIL on seven clippy lines, fixed, its advisory (a zero `kernel_shape` entry)
  fixed. Code quality round 1 BLOCKED, grade B: F1 (a second rank-dispatched convolution) fixed by
  `conv_nd`; F2, F3, F5–F9 fixed; F4 (`num_traits::Float`) left, it would add a direct dependency.
  Round 2 APPROVE, grade A−: R2-1–R2-3 and the generator nit fixed
  (`docs/code-quality/thermo-nuclear-review-2026-12-18-operators-cm2-3a{,-r2}.md`, local).
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `FiniteDifferenceConvolution` row, `EquidistantDiscreteContinuousConv2d` split from the
  other DISCO rows (CM2.3d).
- Follow-ups: CM2.3b–d (roadmap); F4 in CM2.3a's roadmap entry.

## 2026-12-18: CM2.2c The `UNO` model
- Done: `models/uno/`: `UNOConfig`, flat, each layer a one-layer `FNOConfig` built by
  `init_block`, and `UNO<R>`, main's `UNO` channels-last as the `FNO`: coordinates, lifting MLP,
  domain padding cropped by the end-to-end scaling, the blocks with horizontal skips (one optional
  source per layer), projection MLP. The FNO's coordinate channels and scaled extents as shared
  functions (`append_coordinates`, `scaled`, `scaled_extents`). Five f32 fixtures at main.
- Finding: Burn's GPU backends have no backward for bicubic interpolation (`cubek-interpolate`
  0.4.0-pre.2: nearest and bilinear only), so a 2D UNO or FNO whose layers change the resolution
  trains on Flex only; the forward runs everywhere. CM2.2e needs CM2.2f (question 1).
- Tests: `tests/parity_uno.rs` against main, relative max error on Flex: `uno1d` 9.0e-7,
  `uno2d_skips` 8.4e-7, `uno2d_pre` 1.2e-6, `uno3d` 5.8e-7, `uno2d_tucker` output 2.2e-7 and every
  gradient ≤ 5.7e-6 (ignored under a GPU feature, for the finding). `models/uno/tests.rs`: the
  default skips, a skip at a later source, the end-to-end extent, the default grid, the JSON round
  trip, the rejected configs. No existing test's assertion edited.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `datagen
  --all-targets`); `cargo doc --no-deps`; `cargo test` (913 passed, 0 failed, 32 ignored); `cargo
  test --features datagen` (1067 passed, 0 failed, 34 ignored); `generate.py --check`,
  `generate_factorized.py --check`; `fno_bit_identity` against 3e4d50c (whose `src/` differs from
  the base only by CM2.2b): the eight dumps identical; `--features metal`: `parity_uno` (4, one
  ignored), `parity_fno_blocks` (13), `parity_fno` (49), `gpu_parity` (9), the models' lib tests
  (117). Not run: cuda.
- Decisions: questions 3 and 6 of `tasks/CM2.2a.md`, (a) each, signed off 2026-12-16 (the author).
  `tasks/CM2.2c.md`'s questions, the author 2026-12-18: 1 (b), CM2.2f, a resize with a GPU backward
  for the UNO only, the FNO's bits kept (`sweep_forward` holds 2D scaled FNOs; the question's "none
  is in the dumps" was wrong); 2 (a), the shared-code step first in CM2.3b.
- Review: plan review FAIL (the GPU limit unrecorded and its Metal test failing; a bitwise test
  failing on Metal), fixed; second review PASS, its advisories fixed or in question 2. Code quality
  APPROVE, grade A−, no blockers
  (`docs/code-quality/thermo-nuclear-review-2026-12-16-operators-cm2-2c.md`, local): F2, F3, F4, F6
  fixed; F1 and F5 proposed as CM2.3's first step.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `UNO`, `FNO`, `DomainPadding` and `resample` rows.
- Follow-ups: CM2.2d; CM2.2f, then CM2.2e; CM2.3b's first step (roadmap).

## 2026-12-18: CM2.3b1 The shared code
- Done: CM2.3b split in two, the author's go 2026-12-18 for the shared-code step as its own PR.
  `layers/layout.rs` (`to_channels_first`, `to_channels_last`) and `layers/domain_padding.rs`
  (`domain_pads`, `total_scaling`, `crop_ranges`: the pad, the factor product and the crop both
  models had written out); `PositionalEmbedding`, `coord_channels`, `append_coordinates` and
  CONVENTIONS §2's grid `grid_cl` moved to `layers/embedding.rs`, bodies unchanged,
  `models::fno::PositionalEmbedding` kept as a re-export. The FNO and the UNO call them.
- Behaviour: the FNO's crop panics ("domain_padding crops all of axis {i}") where it would have
  underflowed or sliced nothing; the UNO's crop no longer rejects an empty batch.
- Tests: `layers/domain_padding.rs`'s four (the pads, the factor product, the crop, the panic). Test
  files changed in imports and paths only; no assertion edited.
- Checks (own target dir): `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`);
  `cargo doc --no-deps` (no warnings); `cargo test` (925 passed, 0 failed, 32 ignored);
  `fno_bit_identity` on the branch and on `origin/main` (76fcaf4, whose `src/` differs from the
  base ddacb06 only in `training/gn.rs`), each in its own target dir, dumps in each checkout: the
  eight identical. Not run: metal (no tensor op changed), datagen (no datagen code touched), cuda.
- Review: plan review FAIL (a public module doc linking a `pub(crate)` item), fixed; second review
  PASS, its advisories fixed (a stale `FNO::grid_cl` in CLAUDE.md, the empty-batch note). Code
  quality BLOCKED, grade B (F1: the crop still written in each model), fixed with F2, F6, F7; F3
  kept (CONVENTIONS §3's `p` is spatial only); second round APPROVE, grade A−, R2 fixed (the FNO's
  method `crop_ranges` renamed `crop`)
  (`docs/code-quality/thermo-nuclear-review-2026-12-18-operators-cm2-3b1{,-r2}.md`, local).
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `DomainPadding` row.
- Follow-ups: in CM2.3b2's roadmap line, F4, F5, F8 and R1 (one coordinate option resolved at
  `init`, `grid_cl`'s tests beside it, `pad_spatial` inlined, one "no domain padding").
- Decision: CONVENTIONS.md §2 and §8 name `layers::embedding::grid_cl` for `FNO::grid_cl`, a
  reference rename, not a convention change, so `CONVENTION_VERSION` stays 4 (the author's answer
  (b), 2026-12-18, an exception to the bump rule's wording).

## 2026-12-18: CM2.2d The UNO in the stack
- Done: kind `"uno"` (`OperatorConfig for UNOConfig`, `ModelConfig::Uno`, `KINDS`), `Operator for
  UNO<R>` with no spectral layers, the `SpectralLayers` trait moved to `models/operator.rs` (the
  FNO's impl stays), the MLflow export's UNO arm (padding 0, group `uno_s{s}`). `train_poisson`'s
  `MODEL=uno`: main's `plot_UNO_darcy.py` at `a6648ee` (hidden 64, projection 64, widths 32, 64, 64,
  64, 32, scalings 1, 0.5, 1, 2, 1, modes [4, 5], [4, 5], [2, 3], [4, 5], [4, 5]: 1,405,761
  parameters, main's count); no cell padding, `FNO_PRESET` or incremental schedule; `--resume`
  reads the kind. `predict_poisson` dispatches on the kind. No model enum (question 4).
- Tests: `models/operator.rs::a_uno_trains_resumes_and_reloads` (a 1D UNO with a resolution change,
  killed in epoch 1 and resumed: within a relative 1e-5 of the uninterrupted run, the reloaded and
  checkpointed weights the trained ones); the registry's round trip and kind list with the UNO;
  `tracking::builder::a_uno_run_has_its_group_and_params`. One assertion's expected text changed:
  the unknown-kind message now lists `fno, uno`.
- Run (Mac, Flex, release): `MODEL=uno EPOCHS=27 train_poisson -- 0 65 64 42 50 0`, killed after
  26 epochs, resumed from epoch 25 (epoch 25's metrics the same), `predict_poisson`: error 3 mean
  2.716e-1, error 2 2.03e-5, both cross-checks ok, `errors.json` written; 1,405,761 parameters.
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`, `--all-targets
  --features mlflow`); `cargo doc --no-deps`; `cargo test` (922 passed, 0 failed, 32 ignored);
  `cargo test --features mlflow` tracking (14); `fno_bit_identity` against `main` (ddacb06, its own
  worktree and target folder): the eight dumps identical. Not run: datagen, metal (no
  backend-specific change), cuda.
- Decisions: `tasks/CM2.2a.md`'s questions 4 and 5, (a) each, signed off 2026-12-16 (the author).
- Review: plan review FAIL (the UNO preset's modes wrong on the last axis, 1,127,233 parameters
  against main's 1,405,761), fixed and the run redone; second review PASS. Code quality APPROVE,
  grade B, no blockers (`docs/code-quality/thermo-nuclear-review-2026-12-18-operators-cm2-2d.md`,
  local): F1, F2, F4, F5, F7 fixed; F3 (the model hook's unnamed tuple) and F6 (a `kind` tag in the
  MLflow export) left, in the PR text.
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `UNO` and `get_model` rows.
- Follow-ups: the resume of a finished run (roadmap, CM2.2d's line); CM2.2f, then CM2.2e.

## 2026-12-18: CM2.2f A 2D resize with a GPU backward for the UNO's skips
- Done: `layers::resample::resample_separable`, the 2D bicubic resize as two products with torch's
  weight matrices (`align_corners=True`, `a = −0.75`, clamped taps; built in f64 on the host,
  contracted by `utils::axis`), `resample` itself in 1D and 3D. `BlockRef` takes the skips' resize
  as a field: the FNO's layers pass `resample` (Burn's bicubic, its bits), `FNOBlock` passes
  `resample_separable`; the UNO's horizontal skips use it too. A 2D UNO that changes the resolution
  now trains on every backend; a 2D `FNO` that does still trains on Flex only (recorded limit).
- Finding: a first version multiplied by `[1, 1, n, s]` matrices broadcast over batch and
  channels; on Metal it failed its 1e-6 test against Burn's bicubic, while the same products as 2D
  matmuls (`contract_axis`) pass.
- Tests: `resample_separable` within 1e-6 of Burn's bicubic (up, down, mixed, extents of 1, taps
  past the edge; Flex and Metal), rows summing to 1, 1D and 3D bit for bit `resample`;
  `parity_uno` 5/5 within D3 on Flex and Metal, `uno2d_tucker`'s gradients no longer ignored on GPU
  features; `parity_fno_blocks` 13/13 (the `fno_block_widths_*` fixtures with the new resize).
  `the_original_block_with_different_widths_is_conv_plus_skip` takes its expected skip from
  `resample_separable` (question 1 (a)).
- Checks: `cargo fmt -- --check`; clippy (lib, `--examples`, `--all-targets`); `cargo doc
  --no-deps`; `cargo test`; `fno_bit_identity` (release) on an `origin/main` worktree and on the
  branch, each with its own `CARGO_TARGET_DIR`, each side's dumps in its own checkout: the eight
  identical; `--features metal`: `parity_uno` (5), `parity_fno_blocks` (13), the resample (7) and
  models' (117) lib tests. Not run: `datagen` (untouched), cuda.
- Decisions: question 1 (a), the author 2026-12-18: the resize a field of `BlockRef`; `FNOBlock`'s
  2D resized outputs move by rounding, a deliberate change.
- Review: plan review PASS (advisories fixed). Code quality round 1 BLOCKED, grade B (the axis
  helpers re-implemented, f32-rounded weights), fixed; round 2 APPROVE, grade A−, its three doc
  findings fixed (`docs/code-quality/thermo-nuclear-review-2026-12-18-operators-cm2-2f{,-r2}.md`,
  local). Kept: the name `resample_separable`; the matrices rebuilt per call (CM2.2e measures).
- FNO: unchanged bit for bit (`fno_bit_identity`).
- Matrix: the `UNO`, `FNO` and `resample` rows.
- Follow-ups: CM2.2e (VM benchmark), which may cache the matrices as `FourierContinuation` does.

## 2026-12-21: Planning M5 (other stacks and an application)
- Done: proposal draft 0.4 (`docs/design/neural-operator-library.md` §10.1–10.2, §7, §8 R6–R8,
  §12, §13, Appendix A) and the roadmap's M5, CM5.1–CM5.8, at the author's request of
  2026-12-21: comparisons with `neuraloperator` on PyTorch, MLX and NeuralOperators.jl, and one
  application of the library. The stacks read 2026-12-21 through the GitHub API:
  NeuralOperators.jl v0.7.5 (GPU through Reactant.jl), MLX v0.33.0, no MLX neural-operator
  library to compare against.
- Tests: none (docs only).
- Checks: none (docs only; CI's `changes` job skips the Rust jobs).
- Decisions: D9–D15 open, each with a recommendation; D15 recommends application A (the FNO
  as the initial guess of the crate's Q1 CG solver).
- Review: an independent fact-check of every number and reference (10 mismatches fixed, among
  them NeuralOperators.jl's FNO not being the crate's: other kept modes, last activation,
  unbiased skip); review against the proposal round 1 FAIL (3 blockers: the torch side's pin,
  the timing rules' gaps, application A's residual estimate), fixed; round 2 PASS, its D13
  advisory applied.
- FNO: not touched.
- Matrix: none (CM5.1 adds the "Other stacks" section).
- Follow-ups: CM5.1 once D9–D12 are signed off.

## 2026-12-21: M5 decisions D9–D14 signed off
- Done: D9–D14 signed off 2026-12-21 (the author), as recommended: M5 beside M2 and M3 (VM runs
  after CM2.2e), its configurations, the nine fair-comparison rules, `tools/bench/` and
  `spikes/ops_bench`, cross-stack parity, the per-process memory sampler. Recorded in the
  roadmap's decisions table and the proposal's draft 0.4 entry. D15 (the application) open.
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: D9–D14 signed off; D15 open.
- Review: none (records the author's decisions).
- FNO: not touched.
- Matrix: none.
- Follow-ups: CM5.1 is runnable; D15 before CM5.8.

## 2026-12-21: M5's optional AMD GPU task
- Done: CM5.9a–b (optional) and D16 added at the author's request of 2026-12-21: enable and
  check the crate's `rocm` backend, then M5's comparison on an AMD GPU, waiting on access to
  one; proposal §10.1 "AMD GPUs", R9, D16 and the draft 0.4 entry. Read from Burn's sources at
  the pin (`burn-rocm`, `cubecl-hip` and `cubecl-hip-sys` 7.14.6085001: HIP loaded at run time,
  ROCm 6.4.0 to 7.14, Linux) and by plain HTTP (torch 2.9.0's ROCm 6.3 and 6.4 wheels, x86_64;
  Reactant.jl's ROCm backend; MLX without AMD support).
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: D16 open; D15 open.
- Review: an independent fact-check of every quoted fact against Burn's sources and the
  projects' pages; one mismatch (CLAUDE.md's decision range) fixed.
- FNO: not touched.
- Matrix: none.
- Follow-ups: CM5.9a once D16 is signed off and an AMD GPU is accessible.

## 2026-12-21: M5's D15 and D16 signed off; precision as a cost
- Done: D15 signed off 2026-12-21 (the author): application B first (one binary, no Python),
  then A (CM5.8a–c); D16 signed off (ROCm 6.4). f16 and TF32 moved into M5 from the
  replication objective's D20 (the author, 2026-12-21): proposal §10.3 and CM5.10, AdamW on
  Navier–Stokes and 2D Poisson in three arms per stack against PyTorch, a two-epoch probe
  before any full run, TF32 switched per run by a `cubek.toml` in `runs/tf32/`, a git-ignored
  directory inside the checkout (read from CubeK's sources at the pin), `Arm::AdamW` added to
  `train_poisson` by CM5.10, Gauss–Newton in f16 a known limit; D17 open.
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: D15, D16 signed off; D17 open.
- Review: an independent fact-check, round 1 four mismatches (`train_poisson` without AdamW,
  the autotune cache outside the checkout, `fourier_3d.py`'s own optimiser and loss, missing
  *Machines*) and three smaller points, fixed; round 2 one (this entry), fixed.
- FNO: not touched.
- Matrix: none.
- Follow-ups: CM5.10 after D17, CM5.2 and CM5.3.

## 2026-12-21: CM2.2e The UNO's benchmark run
- Done: main's UNO (`MODEL=uno`, CM2.2d's preset) and the FNO trained one after the other on 2D
  Poisson at the Phase 5 baseline (`train_poisson -- 0 129 64 42`, 500 epochs) on one A100 (GPU 0,
  cuda, commit `2744b98`), each scored by `predict_poisson`; script `docs/operators/cm2_2e_runs.sh`;
  report `docs/operators/results/cm2-2e.md`; runs in `runs/2d_poisson_uno_benchmark/` (Mac). The
  FNO was rerun at this commit, not quoted from Phase 5, whose 1.7 s/epoch is the Burn fork's
  (the plan's decision).
- Result: mean error 4 UNO 4.658e-3, FNO 9.761e-3 (2.10× lower); parameters 1,405,761 against
  2,368,001; s/epoch 10.09 against 5.34 (1.89×); training 5123 s against 2738 s. The UNO passes the
  FNO's final error at epoch 245 (2523 s). Error 2 2.455e-5 for both; error 5 below the 0.1
  boundary threshold for both. The FNO matches CM1.8's arm A seed 42 (9.858e-3, 5.97 s/epoch).
- Tests: none (no code change); both runs' `predict_poisson` cross-checks passed.
- Checks: `bash -n` on the script; the report's numbers checked against the run files by an
  independent agent. CI's `changes` job skips (docs and a script only).
- Decisions: none.
- Review: plan review; code quality not run (docs and a run script only).
- FNO: not touched (no code change).
- Matrix: the `UNO` row (the benchmark).
- Follow-ups: the UNO's spread over seeds and the cost of its host-built resize matrices (the
  roadmap's CM2.2e line), neither a task until the author asks.

## 2026-12-21: M5's D17 signed off
- Done: D17 signed off 2026-12-21 (the author), as recommended: `Arm::AdamW` added to
  `train_poisson` by CM5.10 (AdamW's step schedule); PyTorch's Navier–Stokes arm on Li et al.'s
  `fourier_3d.py` at `fd7b0ded5370` adapted in `tools/bench/torch/`; PyTorch's AMP with its
  dynamic `GradScaler`, the crate's f16 without a loss scale (a `LOSS_SCALE=1024` probe only on
  a non-finite loss); full runs at seed 42 (Poisson 500 epochs, Navier–Stokes the replication's
  24 h AdamW budget). Every M5 decision, D9–D17, is now signed off.
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: D17 signed off.
- Review: none (records the author's decision).
- FNO: not touched.
- Matrix: none.
- Follow-ups: CM5.1 runnable; CM5.10 after CM5.2 and CM5.3.

## 2026-12-21: CM2.3b2 The LocalNO
- Done: main's `LocalNO` (`a6648ee`: `models/local_no.py`, `layers/local_no_block.py`) as
  `models/local_no/`: `LocalNOConfig` (flat, each block a one-layer `FNOConfig`), `LocalNO<R>` and
  `LocalNOBlock<R>`. A block runs the FNO's `BlockRef` with an optional local term (`LocalTerms`: a
  finite-difference and a DISCO convolution), which the FNO, `FNOBlock` and the UNO leave `None`;
  `BlockRef`'s norms are `[Option<&Norm>; 2]`. `init` panics on AdaIN, on DISCO outside 2D, on a
  differential layer above 3D or with pre-activation (LA32), and on lists of the wrong length.
  Domain padding with scaled blocks runs, cropped as the UNO's, where main fails (MO34). Fixtures
  `localno*` from `tools/parity/generate.py` and `generate_factorized.py`; `localno2d_tucker`'s
  gradients from main's f64 evaluation of the f32 model (the author's answer (a), 2026-12-18).
  Paused 2026-12-18 at `416bab8`; resumed 2026-12-21: `origin/main` `877ba10` merged, the checks
  rerun, code-quality round 2 and its fixes.
- Tests: `tests/parity_local_no.rs` (6, f32, D3): `localno2d` 1.1e-6, `localno2d_mixed` 6.0e-7,
  `localno2d_scaled` 5.1e-7, `localno1d` 5.6e-7, `localno3d` 1.2e-6, `localno2d_tucker` output
  1.5e-6 and every gradient within 6.1e-6 of main's f64 evaluation; `models/local_no/tests.rs`
  (8): the norm count, the layer flags, the extents under domain padding and scaling, the four
  rejections, the activations.
- Checks: ran at `01217dc`: `cargo fmt -- --check`, clippy (lib, `--examples`, `--all-targets`),
  `cargo test` (every binary passed), `cargo doc --no-deps`, `fno_bit_identity` (release) on the
  branch and on `origin/main` `877ba10`, each its own target directory: the eight dumps identical
  (also at `c8f15a6`, before the round-2 fixes). Metal: `cargo test --features metal --test parity_local_no` 6/6 and `--test gpu_parity` 9/9. The generators' `--check`s ran at
  `5903aaa` (every fixture `same`); neither generator nor fixture changed since but a comment
  (N6), so not rerun (the parity environment is gone). No datagen code touched.
- Decisions: CM2.3a's questions 2–4 (the author, 2026-12-18, (a) each) and this task's question 1
  (a) (2026-12-18) applied. CM2.3b1's review follow-ups F4, F5, F8 and R1's rest, and this
  task's F2 (with F8), F3 and F4, moved to CM2.3c: signed off 2026-12-21 (the author), yes.
- Review: plan review PASS (advisories: the activation and AdaIN tests, added; the generators'
  `--check`s, run). Code quality round 1 BLOCKED (B−): blockers 1 (the `BlockRef` copied) and 2 (a
  third "no domain padding" contract) fixed at `47c7a6b` with F5–F7, F10, F11. Round 2 APPROVE with
  findings (B+): N1–N6 fixed at `01217dc` (N2 but `FnoSkip`, which `BlockRef`'s struct update from
  `local_no/` needs visible); N7 left (the f32 backward computed and dropped with
  `F64_GRADIENTS`, harmless).
- FNO: unchanged bit for bit (`fno_bit_identity` against `origin/main`; the FNO, UNO and block
  parity tests unedited).
- Matrix: the `LocalNO` and `LocalNOBlocks` rows; `differences.md` MO27, MO30, MO32, MO34–MO36,
  LA29, LA31, LA32 and one line of upstream behaviour copied.
- Follow-ups: CM2.3c's roadmap line (CM2.3b1's F4, F5, F8, R1's rest; this task's F2 with F8, F3,
  F4).

## 2026-12-22: CM5.1 The comparison's inventory and protocol
- Done: the stacks' pinned versions and what each runs on the Mac and the A100
  (`docs/operators/results/cm5-1.md`), the feature matrix's "Other stacks", and
  `tools/bench/README.md` with D11's nine rules and the record schema. Found: torch 2.9.0 has the
  FFTs and their backward on MPS; MLX's reduced-precision matmuls are on by default (not reached
  on the M2 Pro, reached on an A100), against the proposal's rule 1; MLX has no wheel for the
  VM's glibc; Reactant has no working Apple GPU backend; NeuralOperators.jl keeps 144 of the
  crate's 288 modes.
- Tests: none (docs only). Nothing was installed or benchmarked: support on MPS, MLX and Julia
  is read from sources and upstream tests, and CM5.3–CM5.6 run it.
- Checks: ran: every relative link in the changed files, every external link of the report, the
  schema's example against its table. CI skips the three jobs (docs only).
- Decisions: none; questions for sign-off: MLX on the A100, the stacks' column per machine, the
  corrections to the proposal's §10.1 and to CM5.3's wording.
- Review: plan review FAIL, its three blockers fixed (no parity record in the schema, a pending
  correction shown as decided, rule 6's recorded checkout dropped); round 2 PASS, its advisories fixed
  but two left to CM5.9b and CM5.10 (below). Fact
  check by a second independent agent, about 115 claims: two mismatches and seven overstated,
  all fixed (Julia's pin moved from 1.12 to 1.10). Code quality skipped (no code).
- FNO: not touched.
- Matrix: the section "Other stacks" added.
- Follow-ups: notes in CM5.3, CM5.4, CM5.5 and CM5.6b's roadmap lines. The schema gains a `rocm` backend and
  machine in CM5.9b; CM5.10 needs Poisson's error 4 at equal wall clock, which `metrics.csv` (test
  L² per epoch) does not hold.
