# CP4.4a The chunked Gauss–Newton residual

Started 2026-12-18 on `replication/cp4-4a`. Roadmap: CP4.4a (the CP4.4 split of 2026-12-18;
the line lands with #308). Proposal: §7, R6, D7 (signed off 2026-12-18, the author: "A, the
full batch accumulated over chunks of 50").

## Goal
Take a Gauss–Newton step on the full batch of 1,000 Navier–Stokes samples while holding only
one chunk's autodiff graph at a time, so a step fits on one A100 (`results/CP4.4.md`: batch 50
peaks at 51,494 MiB; the full batch cannot fit in one pass).

## Acceptance (the roadmap's *Done when*, the plan's under the author's split)
"tests that a chunked step equals the unchunked one on one batch (to f32 summation order) and
that the unchunked path is unchanged (the Gauss–Newton tests unedited, the `fno_bit_identity`
dumps); a short Navier–Stokes smoke at `GN_CHUNK=2` on the Mac."

## Read first
`optim/gauss_newton/{step,products}.rs`, `training/gn.rs`, `training/step.rs`
(`batch_metrics`), `examples/train/common/config.rs`; `tests/fno_bit_identity.rs`
(`gauss_newton_epoch`).

## Changes
- **`optim/gauss_newton/products.rs`:** chunked forms of the products over `&[P::Batch]`
  (`pub(super)`): the residual is the chunks' residuals concatenated in order; Jᵀu the sum over
  chunks of one forward and one backward each, u split at the chunks' residual lengths; J v the
  chunks' finite differences concatenated (the step ε from θ and v, the same for every chunk);
  the adjoint check from those. `vjp`, `jvp` and `adjoint_error` delegate with one chunk, which
  takes no split, sum or concatenation, so their operations are today's.
- **`optim/gauss_newton/step.rs`:** `GaussNewton::step_chunked(model, problem, chunks)`, the
  step over the chunks, Φ the sum of the chunks' ½‖r‖²; `step` is `step_chunked` with one
  chunk. `hutchinson_diagonal` delegates the same way (z drawn at the full length, split as u).
  `GaussNewtonConfig::chunk_size: Option<usize>` (`None` by default; old configs load): the
  samples per chunk the trainer splits each step's batch into; the optimiser takes whatever
  chunks it is given. `GaussNewton::new` rejects `Some(0)`.
- **`training/gn.rs`:** `GridResidual::with_samples(n)`: the weights 1/(‖uᵢ‖ √B) take B = the
  step's batch (the sum of its chunks), not the chunk's, so the chunked Φ is the full batch's.
  `train_epoch_gn` splits each loader batch into chunks of `chunk_size` along the sample axis
  when it is smaller than the batch (the last chunk shorter if it does not divide), and its
  metrics forward (`batch_metrics`, without autodiff, which at 1,000 samples would not fit
  either) is taken per chunk and summed (the MSE weighted by the chunks' sizes). An unchunked
  batch takes today's calls.
- **`examples/train/common/`:** `GN_CHUNK` sets `chunk_size` (positive), for every training
  example; documented in the module docs.
- Conventions: none (CONVENTIONS §11's residual unchanged: the chunked one is the same vector).
  Dependencies: none.

## Tests that prove it
1. `optim/gauss_newton/step/tests.rs` (new tests; the existing ones unedited):
   `a_chunked_step_equals_the_whole_batch_step`: the 1 → 8 → 1 tanh fit on 16 points, two
   steps (the second from the warm start) with the Hutchinson preconditioner and the adjoint
   check, whole against three unequal chunks (7, 5, 4): the counts (accepted, the accepted
   iteration, CG iterations and stop, passes) and λ's next value equal; Φ before and after,
   ‖g‖ and ‖p‖ to 1e-4 relative (absolute below 1); ρ, a ratio of differences of nearly
   equal f32 Φ, to 1e-3; the parameters to 1e-4 of their largest (f32 summation order;
   measured first at 1e-5, which ‖g‖ missed by 1.7e-5 at step 1).
   `a_config_without_chunk_size_loads` (a saved config with the field renamed away),
   `new_rejects_a_chunk_size_of_zero`.
   `tests/gauss_newton_chunked_f64.rs` (new binary, flex in f64): the same two steps on the
   same architecture and data (its own seeded weights), every value to 1e-9 relative and the
   parameters to 1e-9 of their largest: the chunked step is the whole one to round-off. Not
   the FNO: flex's f64 FFT is f32-accurate.
2. `training/gn.rs` tests: `chunked_residual_is_the_whole_batch_residual`: the residuals of
   chunks of 2, 2, 1 with `with_samples(5)` concatenated equal the batch of 5's to 1e-6 of
   their largest (2D FNO, with a decoder). `a_chunked_epoch_equals_the_unchunked_one`:
   `train_epoch_gn` on one batch of 5, `chunk_size` 2 against `None`, Hutchinson and the
   adjoint check: the parameters to 1e-5 of their largest, the step's counts equal, Φ and ‖g‖
   and the epoch's means to 1e-4 relative, ρ to 1e-3, λ equal.
3. Constraint 1: `tests/fno_bit_identity.rs` (its `gauss_newton_epoch` is the unchunked path) on
   a `main` worktree and on the branch, the dumps `cmp`'d; every Gauss–Newton test unedited
   (`step/tests.rs`, `products.rs`, `gn.rs`, `tests/gauss_newton_fno.rs`).

## Checks
`/verify` (fmt, clippy lib, examples, all targets, datagen all targets; `cargo test`, `cargo
test --features datagen`, `cargo doc`); the bit-identity dumps; the smoke: `OPTIMIZER=gauss-newton
N_TRAIN=4 N_TEST=2 GN_BATCH_SIZE=4 GN_CHUNK=2 GN_CG_MAX_ITERS=3 EPOCHS=1 train_navier_stokes`
(Flex), beside the same without `GN_CHUNK` (CP4.4's smoke at batch 2 is not the same batch).
Metal: not needed (no tensor operation changes, only how many samples each call sees).

## VM runs
None (CP4.4b's runs, at a new go after this merges).

## Constraints and risks
- Constraint 1: the unchunked path makes today's calls in today's order; shown by the dumps and
  the unedited tests.
- Memory: the step keeps the full residual r (1,000 · 163,840 f32, 655 MB) and the Hutchinson
  probe z at full length on the device: small beside a chunk's graph. The loader still gathers
  the full batch's inputs (6.6 GB, as today's full batch would); the chunks are slices of it.

## Pending runs
None.

## Open questions
None.
