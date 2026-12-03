# CM1.7d Multigrid patching

Started 2026-12-03 on `operators/cm1-7d`. Roadmap: "**CM1.7d Multigrid patching.**
`MultigridPatching2D` (`make_patches`, stitching, levels, padding fraction) and
`MGPatchingDataProcessor`. *Done when:* patching and stitching match 2.0.0 fixtures within
D3. *Needs:* CM0.5." Proposal: §10 (CM1.7, training features); §3 (the 2.0.0 reference),
§1.4, §2.

## Goal
2.0.0's multigrid patching (`neuralop/training/patching.py`) and its data processor
(`MGPatchingDataProcessor`, `data/transforms/data_processors.py`) on Burn tensors, outside
`training/`.

## Acceptance
Patching and stitching match 2.0.0 fixtures within D3. Patching is index selection only (no
arithmetic), so the tests assert more: bit for bit (tolerance 0) in f32 and f64.

## Read first
2.0.0's `patching.py` (`make_patches`, `MultigridPatching2D.{patch, unpatch, _stitch,
_make_mg_patches, _unpad}`) and `MGPatchingDataProcessor`; `tests/parity_common/mod.rs`;
`tools/parity/generate_adamw.py` (the generator pattern); CONVENTIONS §1 (channels-last at
the model boundary).

## Changes
- `src/neural_operators/data/transforms/patching.rs` (new), re-exported from `transforms`:
  - `make_patches(x, n: [usize; 2], p: [usize; 2])`: circular padding by `p`, then `n[0] ×
    n[1]` equal patches stacked on the batch axis, batch-major `(b, i, j)` as 2.0.0's.
  - `MultigridPatching2D { levels, padding_fraction: [f64; 2], stitching }` with `patch(x,
    y)` and `unpatch(out, y, evaluation)`; `stitch`, the inverse of `make_patches` without
    padding. Each level L ≥ 1 adds the input subsampled by 2^L, periodically extended and
    cut into windows centred on the patches, as channels.
  - `MGPatchingDataProcessor` (a private `patcher`): `preprocess(x, y)`, `postprocess(out, y,
    evaluation)` and `forward(x, y, evaluation, model)`, the model a closure.
- Tensors are channels-last `[B, H, W, C]` (CONVENTIONS §1, what the loaders and
  `GridOperator`s take); the tests permute the fixtures' channels-first arrays. One
  primitive serves every cut: a periodic window by `select` with indices
  `(start + k − offset) mod len`, which equals torch's circular `pad` and `unfold`,
  including 2.0.0's two-step pad when the pad exceeds the extent (both are the periodic
  extension).
- Departures, each documented in the rustdoc:
  1. No `use_distributed` (one device: the scatter, gather and gradient hooks are
     multi-process; Phase 9's multi-GPU is data-parallel by Burn).
  2. No normalisers in the processor: the crate normalises at load and decodes in the
     trainer (CONVENTIONS §10). Question 1, signed off 2026-12-03.
  3. 2.0.0 fails or misbehaves where this does not: `levels = 0` then `unpatch` raises
     (`padding_height` unset), so here it is the identity; `_unpad` with one padding 0 and the
     other not returns an empty tensor (`x[..., 0:-0]`), here each axis is unpadded by its
     own padding; a level whose window count is not 2^levels (stride 1 and an odd overhang, where
     torch's `reshape(..., -1)` raises, or folds the extra windows into the channels when the
     sizes divide) or whose stride is 0 panics here; a margin wider than the extent wraps
     periodically (torch's circular `pad` raises); a negative or non-finite padding fraction
     panics.
  4. `make_patches` is rank 4 (2D) only; 2.0.0's 1D form is used by nothing in 2.0.0.
- Not in scope: `MGPatchingTransform`, `RandomMGPatch`, `MGPTensorDataset`
  (`patching_transforms.py`, matrix rows left "missing"); 2.0.0's `MGPatchingTransform`
  cannot be built (`super.__init__()`).
- No change to `training/`, models, or any existing output. Conventions: none changed.

## Tests that prove it
- Generator `tools/parity/generate_patching.py`, fixtures `patching_{f32,f64}`: x and y
  `(2, 1, 32, 40)`, seeded; for each case, 2.0.0's processor with `model = nn.Identity()`:
  `preprocess`'s x (and y without stitching), then `postprocess` of the patched x in
  evaluation (`.eval()`) and, without stitching, training (`.train()`) mode (with stitching
  the generator asserts training equals evaluation and y is untouched, to stay under D8's
  1 MB). Cases: `l1_pad` (levels 1, 0.1, stitching), `l2` (levels 2, padding 0, no
  stitching: y patched, stitched back only in evaluation), `l2_wrap` (levels 2, 0.2,
  stitching: the pad exceeds the subsampled extent, 2.0.0's two-step branch). Plus
  `make_patches(x, n=(2, 4), p=(1, 3))` on its own. (First drawn at `(2, 2, 32, 48)` with
  four cases: 1.66 MB, over D8.)
- `tests/parity_patching.rs` and `tests/parity_patching_f64.rs`: each array within
  tolerance 0 on Flex.
- Unit tests in `patching.rs`: `stitch(make_patches(x, n, 0)) == x`; levels 0 is the
  identity both ways; a one-axis margin; the margin's tie rounded to even (40 · 0.0625);
  the panics (indivisible extent, a bad window count, `unpatch` before `patch`).
- `forward` against `postprocess(model(preprocess))` by hand, bit for bit.

## Checks
`/verify` (fmt, clippy default, `--examples`, `--all-targets`, datagen `--all-targets`;
`cargo test`; `cargo test --features datagen`; `cargo doc --no-deps`); the generator's
`--check`; the parity tests with `--features metal`; `fno_bit_identity`'s dumps against
`main`'s. `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7d`.

## VM runs
None.

## Constraints and risks
Constraint 1: new code only, nothing existing calls it; the FNO dumps are compared anyway.
Not in `training/` (CM1.8a holds it): wiring the processor into the trainer is left to a
later task. Risk: none to the 2D objective.

## Pending runs
None.

## Open questions
1. The processor without normalisers (departure 2): accept, or add device normalisers?
   Signed off 2026-12-03: accepted; the patching step has no normalisers, since the crate
   normalises at load (CONVENTIONS §10).
