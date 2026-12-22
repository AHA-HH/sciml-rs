# CM2.3b2 The LocalNO (CM2.3b LocalNO, split)

Started 2026-12-18 on `operators/cm2-3b2`. Roadmap: "CM2.3b2 The LocalNO. `models/local_no/`: the
config, the block forward through `BlockRef`'s local term, the model." The author's go 2026-12-18
(after CM2.3b1, #314). Proposal: §10; §1.4, §2; §3 (the layer and model table). The author's
answers to `tasks/CM2.3a.md`'s questions 2–4 (2026-12-18, (a) each) bind: `BlockRef` gains an
optional local term that the FNO, `FNOBlock` and the UNO leave `None`; a `LocalNO<R>` of its own
with a flat `LocalNOConfig` that builds each layer as an `FNOConfig`; pre-activation with a
differential layer rejected with a panic (main fails there on `default_grid_res`).

## Goal

Main's `LocalNO` (`neuraloperator` at `a6648ee`, `models/local_no.py`, `layers/local_no_block.py`)
within D3 of main.

## Acceptance (roadmap *Done when*, verbatim)

Main's `LocalNO` in 2D (DISCO and differential layers, a layer of each off, a group norm, a channel
MLP, a factorised weight) and in 1D and 3D (differential layers only) within D3 in f32, and the
gradients of one; its feature-matrix rows set; FNO outputs unchanged bit for bit. Also from
CM2.3b1's reviews, if the LocalNO would otherwise repeat them: F4, F5, F8, R1 (roadmap).

## Main's LocalNO, as read

- Model: coordinates (main's default `"grid"`, `GridEmbeddingND` on the unit box), a lifting
  `ChannelMLP` (hidden `int(ratio · hidden)`, two layers; one layer if that is 0), domain padding,
  `n_layers` blocks, the crop, a projection `ChannelMLP` (two layers, the model's nonlinearity),
  as the UNO.
- Block `i` (`LocalNOBlocks`): the spectral convolution (with main's bias), a skip
  (`local_no_skip`, default linear), a `FiniteDifferenceConvolution` on layers with
  `diff_layers[i]` (groups 1 if `mix_derivatives` else the width; grid width
  `1 / (x.shape[-1] / default_in_shape[0])`), an `EquidistantDiscreteContinuousConv2d` on layers
  with `disco_layers[i]` (in and out shape `default_in_shape`; 2D only), an optional channel MLP
  with its skip (default soft gating), and a norm: one per layer without a channel MLP, two with.
- Post-activation: skip and MLP skip of `x`; `tanh` if stabilised, and the convolution, the
  differential and the DISCO term all take the stabilised `x`; `(conv + diff) + disco`, each
  local term resampled to the layer's output; norm 0; plus the skip; activation unless it is the
  last layer without a channel MLP; MLP plus its skip, norm 1, activation unless last.
- Pre-activation: activation, norm 0; the local terms of that `x` (unstabilised) are added to the
  skip before it is resampled, `(skip + diff) + disco`; without a skip main drops them; the
  convolution of the (stabilised) `x` plus that; with a channel MLP: activation unless last, norm
  1, MLP plus its skip. Without a channel MLP nothing follows.

## Changes

- `models/fno/block.rs`: `BlockRef` gains `local: Option<LocalTerms<'a, R>>` (a differential and
  a DISCO convolution, either optional, and `default_in_shape[0]`), added as above in each
  forward; its `norms` become `[Option<&Norm>; 2]`. The FNO and `FNOBlock` pass `None` and both
  norms or none, so their forwards run the same operations in the same order. `BlockRef`,
  `FnoSkip` and `FNOBlock`'s fields widen from `pub(super)` to the `models` module.
- The LocalNO builds its norms with `NormKind::init_grouped` (public), so `FNOConfig` is
  unchanged.
- New `models/local_no/`:
  - `config.rs`: `LocalNOConfig`, flat as `UNOConfig`: `data_channels`, `out_channels`,
    `hidden_channels`, `modes`, `default_in_shape`, `n_layers` (4), `disco_layers` and
    `diff_layers` (`Option<Vec<bool>>`, `None` every layer, main's `True`), `disco_kernel_shape`
    ([2, 4]), `radius_cutoff`, `domain_length` ([2, 2]), `disco_groups` (1), `disco_bias` (true),
    `conv_padding` (`ConvPadding::Periodic`), `fin_diff_kernel_size` (3), `mix_derivatives` (true),
    `lifting_channel_ratio` and `projection_channel_ratio` (2), `positional_embedding` (`None` is
    CONVENTIONS §2's grid, as the UNO; main's `"grid"` is `GridNd(unit)`), `activation` (GELU),
    `norm`, `norm_groups`, `channel_mlp` (`Option<BlockMlpConfig>`, `None` main's
    `use_channel_mlp=False`), `local_no_skip` (linear), `resolution_scaling_factor`,
    `domain_padding`, `tanh_stabilizer`, `max_modes`, `factorization`, `rank`, `separable`,
    `preactivation`. `init` panics on AdaIN, on a DISCO layer outside 2D, on a differential layer
    above 3D or with pre-activation, and on lists of the wrong length.
  - `mod.rs`: `LocalNO<R>` (`lifting`, `blocks: Vec<LocalNOBlock<R>>`, `projection`) and
    `LocalNOBlock<R>` (an `FNOBlock` without norms, its norms, the optional differential and DISCO
    convolutions); `forward` as the UNO's, through `layers/`'s shared code.
  - `tests.rs`: config rejections, the norm count, the last layer's activation.
- Not here: complex data, `output_shape` in `forward`, AdaIN, `local_no_block_precision` (unused
  by main), the registry kind (CM2.3c).

## Tests that prove it

- `tests/parity_local_no.rs` on `localno*` fixtures from `tools/parity/generate.py`, f32, D3:
  - `localno2d`: main's defaults (DISCO and differential layers everywhere, periodic).
  - `localno2d_mixed`: a layer without DISCO, a layer without differential, unmixed derivatives,
    zero padding, a group norm, a channel MLP, `radius_cutoff` and `disco_kernel_shape` set, domain
    padding, an input off `default_in_shape`.
  - `localno2d_scaled`: a block that halves the grid and one that doubles it. Apart from the
    mixed case because main's `LocalNO` cannot run domain padding with scaled blocks: it hands the
    per-block factors to `DomainPadding` unconverted, which fails on `round` of a list (found
    2026-12-18). The crate's runs it, cropped as the `UNO`'s (a unit test of the extents).
  - `localno1d`, `localno3d`: differential layers only (replicate padding; group norm, no grid).
  - `localno2d_tucker` (`generate_factorized.py`): Tucker weights, pre-activation with DISCO only,
    instance norm, `tanh`; the output against main's f32, every parameter's gradient against main's
    f64 evaluation of the same model (question 1).
- `models/local_no/tests.rs`: the rejected configs; one norm per layer without an MLP.
- FNO bit for bit: `fno_bit_identity` against `origin/main`, own target dirs; the FNO, UNO and
  block parity tests unedited.

## Checks

`/verify`: fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc --no-deps`,
`generate.py --check` and `generate_factorized.py --check`, `fno_bit_identity`. Metal: the
`parity_local_no` forward cases and `gpu_parity` (new tensor paths in a model), if disk allows
(25 GB free, the orchestrator's note). No datagen code touched.

## VM runs

None.

## Constraints and risks

Constraint 1 binds: `block.rs` is the FNO's forward; its change adds a branch the FNO never takes
and changes the norms' type only, checked by `fno_bit_identity`. CM2.2f edits `block.rs` too (a
resize field); whichever merges second merges `origin/main`. The gradient case is 2D with a
scaled layer only if it passes on Flex (no bicubic backward on Burn's GPU backends, CM2.2c).

## Pending runs

None.

## Open questions

1. `localno2d_tucker`'s gradient of `lifting.fcs.1.bias` differs from main's f32 gradient by
   1.39e-5, over D3's 1e-5; the output (1.5e-6) and every other gradient are within. It is f32
   rounding: main's own f32 gradient is 7.8e-6 from its f64 evaluation of the same model, its
   worst parameter, and the crate's f32 gradients are all within 6.1e-6 of that f64 evaluation
   (measured on a temporary fixture). Options: (a) gradient fixtures reference main's f64
   evaluation of the f32 model (recommended); (b) a documented exception for this parameter; (c)
   change the case. Asked 2026-12-18. **Answered (a), the author, 2026-12-18:** gradient
   fixtures from now on (`localno2d_tucker` first) store main's gradients from its f64
   evaluation of the f32 model (`model.double()` after init, the f32 weights and DISCO filters
   kept), in f32; the crate's f32 gradients must be within D3 of those; outputs stay compared with
   main's f32 output; existing fixtures unchanged. `generate_factorized.py`'s `F64_GRADIENTS`, the
   sidecar's `gradient` note; no Rust tolerance changed. Result: every gradient within 6.1e-6.

## Paused 2026-12-18 (the author's request, 18:10)

Head at the pause: `47c7a6b`, the merge of `origin/main` (CM2.2d, CM2.2f) with the round-1
code-review fixes (`FNOBlock::block_ref`, the LocalNO's domain padding unfiltered as the UNO's,
`BlockRef::stabilised`, the local terms inside the skip's closure, `ratio_width(ratio, w)`,
`activations` and its test, the AdaIN rejection test, the roadmap sentence). The local terms go
through CM2.2f's `resize`, `resample_separable` in a LocalNO block.

Reviews so far:
- Plan review PASS, advisories: batch norm (not applicable: `NormKind` has no batch variant);
  the activation and AdaIN tests (added); the CM2.3b1 follow-ups moved to CM2.3c without a
  recorded sign-off (a question for the PR text); the generator `--check`s (both run before the
  merge, every fixture `same`; the parity venv of the `cm2-2` worktree is gone since).
- Code quality round 1 BLOCKED, grade B− (`thermo-nuclear-review-2026-12-18-operators-cm2-3b2.md`,
  local): blockers 1 (the `BlockRef` copied) and 2 (a third "no domain padding" contract) fixed
  at `47c7a6b`, with F5, F6, F7, F10, F11; F2 (the local terms' code in the FNO's block), F3 (a
  model shell shared with the UNO) and F4 (one home for a block's norms) left as follow-ups.
  Round 2 was started and stopped by the pause, no report. The check run at `47c7a6b` was
  stopped too, in `cargo test`, before `cargo doc` and `fno_bit_identity`; the author's correction
  (pause at a clean point) came after both were stopped, so they stay stopped and rerun on resume.

Checks at `47c7a6b`: `cargo fmt -- --check`, clippy (lib, `--examples`, `--all-targets`) clean;
`parity_local_no` 6/6 (scaled 5.1e-7, the rest unchanged); the LocalNO unit tests 8/8. Before the
merge, at `5903aaa`: `cargo test` all passed but the old Tucker gradient fixture (since
regenerated, answer (a)), `cargo doc` clean, `fno_bit_identity` the eight dumps identical against
`origin/main` 09659b4.

Next, on resume:
1. `cargo test` and `cargo doc --no-deps` at the head.
2. `fno_bit_identity` on the branch and on an `origin/main` worktree, each its own target dir.
3. Metal: `cargo test --features metal --test parity_local_no` and `--test gpu_parity`.
4. The code-quality review round 2 (`-r2`).
5. The progress entry, then the PR (`target/pr-cm2-3b2.md`): the merge commit carries the review
   fixes; question: the CM2.3b1 follow-ups F4, F5, F8 and R1's rest moved to CM2.3c.

## Resumed 2026-12-21

From the pushed `416bab8`, in a new worktree (the original one was removed). `origin/main` `877ba10` merged (#304, #309, #317, #318, #320–#325):
conflicts in the roadmap's status lines and the feature matrix's `UNO` and `LocalNO` rows only,
resolved by keeping both sides. With #304 the task also updates `differences.md` (LA32 and the
other `LocalNO` rows) and, with #324, `experiments.md`'s Queue (CM2.3c's line); CM2.3b2 runs no
experiment.

Code-quality round 2 (`thermo-nuclear-review-2026-12-21-operators-cm2-3b2-r2.md`, local): APPROVE
with findings, grade B+; round 1's blockers and F5–F7, F10, F11 hold. Fixed at `01217dc`: N1 (the
`domain_padding` doc), N2 (`FNOBlock`'s nine fields back to `pub(super)`, the LocalNO reading its
options through `block_ref`; `FnoSkip` stays visible to `models`, since `BlockRef`'s struct
update from `local_no/` needs every field visible: narrowed, it fails `private_interfaces`),
N3 (the grid and the padding checked by `init_block`, as the UNO's), N4 (one
`BlockRef::local_terms`), N5 (`BlockRef::local`'s doc), N6 (a comment in `generate.py`). Left: N7
(with `F64_GRADIENTS` the f32 backward still runs and is dropped; harmless). Round 1's F2 (with
F8), F3 and F4 are in CM2.3c's roadmap line.

Question 2 (the PR's question 1): the CM2.3b1 follow-ups F4, F5, F8 and R1's rest moved to
CM2.3c, with this task's F2 (with F8), F3 and F4. **Answered yes, the author, 2026-12-21:** CM2.3b1's review follow-ups F4, F5, F8 and R1's rest, and CM2.3b2's F2 (with F8), F3 and F4, move to CM2.3c, as its roadmap line records.
