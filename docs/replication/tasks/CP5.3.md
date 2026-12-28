# CP5.3 The fixed damping and the warm start (code)

Started 2026-12-21 on `replication/cp5-3`. Roadmap: CP5.3 (P5). Proposal (draft 0.5): §5.1
(H9, H10), §7.1 (CP5.3's row, CP5.6, CP5.7), §1.4, §1.5; D17, D18.

## Goal
Give P5's GN-fixed (CP5.6) and hybrid (CP5.7) runs their code: a fixed Levenberg–Marquardt
damping, a run's weights saved at named epochs, a run started from saved weights, and κ of
G + μI on Navier–Stokes by unpreconditioned Lanczos; every run that sets none of it unchanged.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"tests of each variable; the `fno_bit_identity` dumps and a short run's `metrics.csv` against
`main`'s; a Navier–Stokes smoke of each on the Mac (`GN_CHUNK=2`, as CP4.4a's)."

Roadmap line: "`GN_LAMBDA_FIXED=<λ>` sets the Gauss–Newton config's λ₀, λ_min and λ_max to λ
(D17: 1e-8; `GaussNewton` asserts 0 < λ_min, so no crate change), a rejected step as D17
defines it; `SAVE_EPOCHS=<k,...>` saves a run's weights after each named epoch, and
`INIT_WEIGHTS=<file>` starts a run from saved weights in place of its seed's draw (D18 …); a
Navier–Stokes mode of unpreconditioned `lanczos` (Phase 10 T6's) on G + μI at saved weights on
a 200-sample batch, for H10's κ. Unset, every run unchanged (constraint 1)."

Proposal §7.1: "Rust, examples only". §5.1 H10: "a rejected step keeps θ and the next step
takes a new batch"; κ "by unpreconditioned `lanczos` (Phase 10 T6's, full reorthogonalisation)
on a 200-sample batch at saved weights"; "after m iterations its extremes bound κ from below";
CP5.6 "about 2 h each at 30 iterations".

## Read first
`examples/train/common/{mod,config,run}.rs`, `examples/train/navier_stokes.rs`;
`training/trainer.rs` (`build_components`, `train_components`, `EpochObserver`);
`training/gn.rs` (`GridResidual::with_samples`); `optim/gauss_newton/step.rs` (`next_lambda`,
the rejected step); `runs/{mod,model}.rs`; `examples/predict/poisson_conditioning.rs`
(Phase 10 T6's Lanczos); Burn's `BurnpackStore::apply_to` (a missing tensor is an error).

## Changes
- **`examples/train/common/config.rs`:** `GN_LAMBDA_FIXED=<λ>` (finite, > 0) sets
  `lambda_init`, `lambda_min` and `lambda_max` to λ, for `gauss-newton` and `hybrid`. ρ is
  still computed and logged; `next_lambda` clamps λ·factor to [λ, λ], so λ never moves. The
  rejected step needs no code: `GaussNewton::step` already returns the model unchanged
  (θ kept) and the next step takes the loader's next batch; `gn_steps.csv`'s `accepted`
  records it, so CP5.6 reads "five in a row" from it. No run-name tag, as the other `GN_*`
  overrides: `train_cfg.json` records the three λ fields.
- **`examples/train/common/run.rs`:** `SAVE_EPOCHS=<k,...>` (each k ≥ 1 and ≤ the run's
  epochs; k counts epochs trained, so k is `metrics.csv`'s row `epoch = k − 1`), read with
  `INIT_WEIGHTS` by `create_run` (before the run directory is made, so a bad value leaves none)
  and by `reopen`, kept in `Session::save_epochs`: an observer in `train_and_save` beside
  `also` writes the weights after each named epoch and prints "weights after epoch k written
  to <path>" once the file is complete (CP5.7's script waits for that line). A failed write
  warns, as a failed `metrics.csv` append does: the run goes on. A resumed run re-trains the
  epochs after its checkpoint, so an epoch's file is replaced (Burn's write is atomic).
  `INIT_WEIGHTS=<file>`: read by `create_run` (the file must exist), kept in
  `Session::init_weights`, recorded in the run's `init_weights.json`, loaded by
  `train_and_save` into the freshly built model before `train_components` (so `initial.json`
  is the loaded model's); a load that misses a tensor, holds one the model lacks or differs
  in a shape panics. The run name gains `_init` after the options' tags, so a warm-started
  run is never named like a run from its seed's draw. `--resume` ignores it (the checkpoint
  holds the model).
- **`runs/` (crate, additive):** `RunDir::save_epoch_weights(k, model)` writes
  `model_weights_epoch<k>.bpk`, `RunDir::save_init_weights` and `init_weights` write and read
  `init_weights.json`, and `runs::load_weights` reads any weights file into a model, refusing
  a partial load; the file names kept in `runs/` with the others (root `CLAUDE.md`: run-file
  names appear nowhere else), the module docs list them. The proposal's "examples only" read
  with that rule: no existing behaviour changes, and no file is added to a run that sets none
  of the variables.
- **`examples/predict/navier_stokes_conditioning.rs` (new example, `test = true`):**
  `navier_stokes_conditioning -- <out.md> <run_dir> <weights.bpk> ...`: for each weights file
  (at least one; the run's `model_weights.bpk` is named like any other), the run's model and data config, the first
  `SAMPLES` (200) training samples, `GridResidual` with the run's target normaliser, G + μI
  applied chunk by chunk (`GN_CHUNK`, default 50, the baseline's; each chunk weighted for the
  whole batch by `with_samples`), `lanczos` with `LANCZOS_ITERS` (30) steps from a seeded
  Rademacher start; a table of θ_max, θ_min, θ_max / θ_min (κ's lower bound) and every Ritz
  value. μ = 1e-4, the baseline's and GN-fixed's (D17 keeps it).
- **`Cargo.toml`:** the example registered; `train_navier_stokes` gains `test = true`, so the
  common module's tests run under `cargo test`.
- **Docs:** `common/mod.rs`'s variable list, `navier_stokes.rs`'s docs, root `CLAUDE.md`'s
  layout and commands lines.
- **Conventions:** none.

## Tests that prove it
1. `common/config.rs`: `GN_LAMBDA_FIXED`'s helper pins λ₀ = λ_min = λ_max = λ and leaves every
   other field the literal's; unset, the config equals today's; `GaussNewton::new` accepts it
   and `lambda()` is λ; a non-positive or non-finite λ panics.
2. `common/run.rs`: `SAVE_EPOCHS`' parser (a list with spaces; 0, more than the epochs, an
   empty entry and a non-number panic); the observer saves exactly the named epochs;
   `INIT_WEIGHTS` takes a file and refuses a missing path or a directory.
3. `runs/`: `save_epoch_weights` writes `model_weights_epoch<k>.bpk`, which `load_weights`
   reads back bit for bit into a model drawn apart; a file with a layer more or one fewer is
   refused; saving the same epoch again replaces the file; `init_weights.json` round-trips and
   is absent for a run from its seed's draw.
4. `navier_stokes_conditioning`: G + μI over two chunks equals it over the whole batch (f32
   summation order), and μ v is added once, not per chunk. (A check that the Ritz values are
   ≥ μ was dropped: with μ = 1e-4 the finite-difference J v's f32 noise can exceed μ.)
5. Constraint 1: the `fno_bit_identity` dumps on a `main` worktree (`877ba10`) and on the branch,
   `cmp`'d; a short `train_navier_stokes` run of each arm with none of the variables set
   (AdamW 5 epochs, Gauss–Newton 1 epoch at `GN_CHUNK=2`; `N_TRAIN=4 N_TEST=2`, Flex) on both,
   `metrics.csv`, `gn_steps.csv`, `initial.json` and the configs equal but for wall times.

## Checks
`/verify` (fmt, clippy lib, examples, all targets; `cargo test`; `cargo doc`). No `datagen`
or `metal` build: no `datagen` code, no backend-sensitive code. The Mac smokes (Flex,
`N_TRAIN=4 N_TEST=2`, `GN_CHUNK=2`, the N1200 file):
- GN-fixed: `OPTIMIZER=gauss-newton GN_LAMBDA_FIXED=1e-8 GN_BATCH_SIZE=2 EPOCHS=2`:
  `gn_steps.csv`'s `lambda` and `lambda_next` 1e-8 at every step.
- Warm start: `OPTIMIZER=adamw EPOCHS=5 SAVE_EPOCHS=1,5`, then
  `OPTIMIZER=gauss-newton INIT_WEIGHTS=<run>/model_weights_epoch1.bpk EPOCHS=1`: the files
  exist, epoch 5's holds the same tensors as `model_weights.bpk`, and the second run's
  `initial.json` test metric equals the first run's epoch-0 `test_l2`.
- κ: `navier_stokes_conditioning` on those weights, `SAMPLES=4 LANCZOS_ITERS=3`, at
  `GN_CHUNK=2` and unset: the Ritz values agree to f32 summation order.

## Checks run (2026-12-21, M2 Pro, Flex, release; runs in `runs/2d_ns_fixed_damping_warm_start_smoke/`, `branch/` and `main/`, checkpoints left out)
- `/verify` on the final commit: `cargo fmt -- --check`, `cargo clippy --no-deps -- -D
  warnings`, `cargo clippy --no-deps --examples -- -D warnings`, `cargo clippy --all-targets
  -- -D warnings`, `cargo doc --no-deps`, `cargo test`: all pass (the new tests: 2 in
  `runs/`, 5 in `train_navier_stokes`'s test target, 1 in `navier_stokes_conditioning`'s).
  No `datagen` or `metal` build.
- Constraint 1: `cargo test --release --test fno_bit_identity -- --ignored` on a `main`
  worktree (`877ba10`) and on the branch: the 8 dumps identical (`cmp`). `train_navier_stokes`
  (`N_TRAIN=4 N_TEST=2`, seed 42) with the variables unset, `main` against the branch: AdamW 5
  epochs and Gauss–Newton 1 epoch (`GN_BATCH_SIZE=4 GN_CHUNK=2 GN_CG_MAX_ITERS=3`) each with
  the three configs byte for byte, `metrics.csv`, `gn_steps.csv`, `initial.json` and
  `costs.json` equal but for wall times and the commit, and the same files.
- GN-fixed (`GN_LAMBDA_FIXED=1e-8`, the Gauss–Newton smoke's settings, 2 epochs):
  `train_cfg.json`'s `lambda_init`, `lambda_min`, `lambda_max` 1e-8; `gn_steps.csv`'s `lambda`
  and `lambda_next` 1e-8 at both steps, though step 1's ρ of 0.80 (> `rho_high` 0.75) asked
  for a lowering. No step was rejected in so short a run.
- `SAVE_EPOCHS=1,5` (AdamW 5 epochs): both files written and announced; every other file
  equal to the unset AdamW run's but for wall times. The weights after epoch 5 and
  `model_weights.bpk` give the same Ritz values to every printed digit below.
- `INIT_WEIGHTS` (Gauss–Newton 1 epoch from that run's epoch 1): run name `…_gn_init_…`,
  `init_weights.json` names the file; `initial.json`'s test metric 0.737217128276825 is the
  source run's epoch-0 `test_l2` (0.7372171 in f32) exactly.
- `navier_stokes_conditioning` (`SAMPLES=4 LANCZOS_ITERS=3`) on those weights: chunks of 2 and
  the whole batch give the same values (epoch 1: θ_max 7.2106e-1, θ_min 1.0000e-4, θ_max /
  θ_min 7.2104e3); epoch 5 and the final weights both θ_max 7.2681e-1. θ_min at μ after 3
  steps: a random start lies mostly in G's null space at 4 samples.
- A first smoke round on the pre-review binary ran AdamW and Gauss–Newton unset (equal to
  `main`'s as above) before the review's fixes; every result here is from the final code.

## VM runs
None. CP5.6 and CP5.7 use this code on the VM.

## Constraints and risks
- Constraint 1: every variable unset leaves today's path: `gauss_newton()` unchanged, the
  observer does nothing but call `also`, no load, the run name unchanged. Shown by the dumps
  and the short runs (test 5). The new `runs/` method adds no file to an existing run.
- `CP4.4b merged` is in CP5.3's *Needs* (its `common/` changes: AdamW under `TIME_BUDGET_S`,
  `CHECKPOINT_EVERY`). Taken before it, at the orchestrator's request (CP5.6 and CP5.7 start
  when CP4.4b frees the GPUs): the PR stays a draft until #319 merges, then merges
  `origin/main` and reruns `/verify`. The overlap is a few lines in `config.rs`, `mod.rs` and
  `run.rs`.
- CP5.7's prefix ("stopped there", D18): no code here. The AdamW run is stopped after the
  "weights after epoch 10 written" line (or by CP4.4b's `TIME_BUDGET_S` for AdamW); a killed
  run has no `costs.json`, so CP5.7 counts the prefix from `metrics.csv`. Its plan decides.
- Memory: the Lanczos vectors are 30 × 6.56 M f32 (0.8 GB); one chunk's graph at a time.
- Lanes beside this one touch `optim/gauss_newton/` (CK1.1, CO6.1): not touched here.

## Pending runs
None.

## Open questions
None.
