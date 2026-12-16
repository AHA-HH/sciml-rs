# CO3.3 The SOAP arm and pilot

Started 2026-11-27 on `optimisers/co3-3`. Roadmap: "`OptimizerConfig::Soap`,
`OPTIMIZER=soap`; resume exact; then the pilot of D6 on seed 42 at the equal-time budget."
Proposal: §10 (O3); §1.4, §2 (constraints), §3 (protocol, passes), §5.3 (D6), §5.5 (code),
§6, §9 (SOAP); decisions D6 (open, this task proposes it), D7, D13 (signed off).

## Goal
Train the FNO with SOAP (`optim/soap/`, CO3.2) as an arm of `train_poisson` that
checkpoints, resumes exactly and counts its passes, then pilot D6's grid on the VM.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"a flex smoke run and its resume, constraint 1 shown, the pilot table, D6 proposed." From
CO3.2's questions (the author, 2026-11-25): the resume bit for bit on flex; on the GPU the
drift of a resumed run recorded, not asserted zero; the pilot logs each factor's eigenvalue
ratio at the first refresh for one seed (ratios near 1e7–1e8 go back to the author as an
amendment of D9). Proposal §9: "the state's record round trip and a resumed run bit for bit
equal to an uninterrupted one"; constraint 1: "the existing suite unedited, … an Adam and a
Gauss–Newton run on flex bit for bit equal before and after each change". §5.5: "an
`OptimizerConfig::Soap(SoapConfig)` variant builds `Soap` where Adam's `ModuleOptimizer` is
built; nothing else in the Adam path changes. `OPTIMIZER=soap` and the `_soap` run name in
`train_poisson`."

## Read first
`training/{config,trainer}.rs`, `training/trainer/tests.rs` (`resumed_run_matches_uninterrupted_run`,
`lbfgs_with_replicas_panics`), `optim/soap/mod.rs`, `examples/train/{common,poisson}.rs`,
`docs/optimisers/co0_1_runs.sh`, `docs/optimisers/results/CO0.1.md` (B = 2,952 s, pairing).

## Changes
- `training/config.rs`: `OptimizerConfig::Soap(SoapConfig)` (a new variant: old configs load
  unchanged); `TrainingConfig::soap()`. SOAP's weight decay is the `SoapConfig`'s own
  (decoupled, D13); `TrainingConfig`'s learning rate and schedule drive it as Adam's.
- `training/trainer.rs`: `build_components` builds `soap.init()` in place of Adam's
  `ModuleOptimizer`; everything after is Adam's path (`train_epoch`, the checkpoint's
  optimiser record, resume). One assertion: SOAP with replicas panics (data-parallel SOAP is
  untested; one device, as L-BFGS). Adam's, AdamW's, Gauss–Newton's and L-BFGS's branches
  untouched.
- `optim/soap/mod.rs`: `SoapConfig::log_first_refresh` (default false): at a parameter's
  first refresh, print each factor's dimension, size, and extreme eigenvalues and their
  ratio (f64 Jacobi on a host copy of Lₖ), and how many lie above f32's floor. The author's pilot
  log; it changes no arithmetic.
- `examples/train/common.rs`: `OPTIMIZER=soap` (where the example allows it); `SOAP_FREQUENCY`
  (f, literal 10), `SOAP_LOG_FIRST_REFRESH=1`, `LEARNING_RATE` (any Adam-path arm; the pilot's
  lr); `WEIGHT_DECAY` is SOAP's decay; `TIME_BUDGET_S` allowed for SOAP (equal time);
  `run_costs`: SOAP's steps are the epochs `metrics.csv` holds × steps per epoch (a budget may
  stop it), one forward and one backward each (D7; its first step, which updates nothing,
  included).
- `examples/train/poisson.rs`: `soap` allowed, run name `_soap`, one device; literals: D6's
  start (lr 1e-3 cosine, weight decay 1e-4, β (0.95, 0.95), f 10).
- `examples/train/{burgers,darcy}.rs`: unchanged (their `allowed` lists stay).
- `docs/optimisers/co0_1_runs.sh`: a `soap:<seed>:<lr>:<f>:<budget_s>` spec, clearing the
  new variables before each run.
- Conventions: none. Dependencies: none.

## Tests that prove it
- Config: a `Soap` arm round-trips through `train_cfg.json`; old configs load as Adam
  (existing tests unedited).
- Trainer: a SOAP run of the tiny fixture (`resumed_run_matches_uninterrupted_run`'s, f = 2 so
  refreshes fall inside and across epochs) killed in epoch 2 and resumed from epoch 1's
  checkpoint equals the uninterrupted run (metrics and weights bit for bit on flex), and its
  trajectory differs from Adam's (the arm is really SOAP); SOAP with replicas panics.
- `optim/soap`: the Jacobi eigenvalues of a known symmetric matrix against its closed form
  (1e-12).
- Examples: `run_costs` is example code; the smoke run's `costs.json` is checked by hand
  (steps = epochs × ⌈N/20⌉, passes equal).
- Constraint 1: the existing suite unedited; `tests/fno_bit_identity.rs`'s four dumps
  (forward, Adam, Gauss–Newton, L-BFGS) equal on `origin/main` and the branch (`/verify`).

## Checks
`/verify` (fmt, the clippy runs, `cargo test`, `cargo doc`, datagen clippy and tests, the
bit-identity dumps); the trainer tests with `--features metal`. Flex smoke run
`OPTIMIZER=soap EPOCHS=3 train_poisson -- 4 65 16 42 20 0` and a resume:
`OPTIMIZER=soap EPOCHS=27`, the same arguments, `kill -9` after the epoch-25 checkpoint,
`--resume`, against the uninterrupted run.

## VM runs (the orchestrator runs them; this session never ssh-es)
The pilot (D6): seed 42, stage 3 (`0 129 64 42`: p 0, n 129, s 64, N 1,000), equal time
B = 2,952 s (CO0.1), weight decay 1e-4, EPOCHS 500 as cap (the cosine spans 500 epochs, so a
budget that stops SOAP early leaves its schedule unfinished, as with any timed arm); the grid
lr ∈ {1e-3, 3e-3} × f ∈ {10, 50}, four cells, two per GPU side by side (pairing accepted
2026-11-26, CO0.1), about 2 × 52 min. Every cell logs the first refresh's eigenvalue ratios
(seed 42 is the one seed). After the VM is free (booked to ~14:30 UTC 2026-11-28 for CL4.2):

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/co3-3 origin/optimisers/co3-3
cd ~/sciml-rs-wt/co3-3
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
mkdir -p ~/sciml-rs/logs/co3-3
tmux new -d -s co33-g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3; \
  LOGDIR=~/sciml-rs/logs/co3-3 GPU=0 bash docs/optimisers/co0_1_runs.sh \
  soap:42:1e-3:10:2952 soap:42:1e-3:50:2952 2>&1 | tee ~/sciml-rs/logs/co3-3/g0.log"
sleep 120   # the first instance builds; the second then finds the binaries up to date
tmux new -d -s co33-g1 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3; \
  LOGDIR=~/sciml-rs/logs/co3-3 GPU=1 bash docs/optimisers/co0_1_runs.sh \
  soap:42:3e-3:10:2952 soap:42:3e-3:50:2952 2>&1 | tee ~/sciml-rs/logs/co3-3/g1.log"
```

The script passes `--no-default-features --features cuda`. Run directories land in the
worktree's `runs/` (`poisson_fno_n129_s64_p0_soap_<secs>`, two started in one second get
CO0.4's suffix); `~/sciml-rs/logs/co3-3/progress.txt` gets one `done` line per cell. Then per
run directory, on GPU 0:

```sh
cd ~/sciml-rs-wt/co3-3 && source ~/sciml-gpu.sh && export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3
for d in $(sed -n 's/^done soap[^ ]* \([^ ]*\) .*/\1/p' ~/sciml-rs/logs/co3-3/progress.txt); do
  CUDA_VISIBLE_DEVICES=0 cargo run --release --no-default-features --features cuda \
    --example predict_poisson -- "$d" 2>&1 | tee -a ~/sciml-rs/logs/co3-3/predict.log
done
grep -h "first refresh" ~/sciml-rs/logs/co3-3/soap_42_1e-3_10_2952.log | sort -u > ~/sciml-rs/logs/co3-3/spectra.txt
```

What comes back: each run's `metrics.csv`, `costs.json`, `errors.json`, the logs and
`spectra.txt`. The pilot table: per cell, epochs reached, training time, final train and test
L², error 4, steps and passes, median epoch time against Adam's 5.97 s; the largest
eigenvalue ratio per factor shape. D6 proposed from it (the cell with the lowest error 4;
ties to the cheaper f). A GPU resume drift check (recorded, not asserted): none planned
beyond the flex resume unless the author asks; the pilot does not resume.

## Constraints and risks
- Constraint 1 (§1.4): a new variant and its arm; Adam's construction and loop are reached
  unchanged when `optimizer` is anything but `Soap`. Shown by the existing suite and the
  bit-identity dumps.
- `LEARNING_RATE` is new for every arm of the three examples' `common.rs`; unset, the literal.
- SOAP's per-step host refresh (every f steps, every factor to the host and back) may make
  its epoch slower than Adam's 5.97 s; at equal time it then trains fewer epochs and its cosine
  ends unfinished. Recorded in the table; if large, a question for the author (an `EPOCHS`
  matched to the budget instead).
- R3 (§8): the host refresh is f64 and the factors f32 (D9); the eigenvalue log is the check.
- `poisson_matrix --by-optimizer` labels a SOAP run as Adam until CO4.1 extends it; the pilot
  table is built from the run files, not from it.

## Outcome on the Mac (2026-11-27)

M2 Pro, flex, release builds; scratch run directories, not kept.

- **Tests:** `training::config::tests::soap_arm_round_trips`,
  `training::trainer::tests::{soap_run_resumes_exactly, soap_with_replicas_panics}`,
  `optim::soap::tests::{symmetric_eigenvalues_of_a_known_spectrum,
  spectrum_summary_counts_the_resolved_eigenvalues}`; all pass.
- **Smoke run:** `OPTIMIZER=soap EPOCHS=3 SOAP_LOG_FIRST_REFRESH=1 train_poisson -- 4 65 16
  42 20 0`: trains (epoch 0's single step is SOAP's first, which updates nothing: train L²
  1.0074 at epochs 0 and 1, 1.0059 at 2); `costs.json` 3 steps, 3 forward, 3 backward
  passes; `train_cfg.json` holds the `Soap` arm. `WEIGHT_DECAY=0` reaches `SoapConfig`.
- **Resume:** `OPTIMIZER=soap EPOCHS=27 SOAP_FREQUENCY=2 SOAP_LOG_FIRST_REFRESH=1`, the same
  arguments, uninterrupted against killed (`kill -9`) after its epoch-25 checkpoint and
  resumed with `--resume` and no variable set: `metrics.csv` equal but `epoch_time_s`,
  configs equal, `costs.json` equal but times, commit and `resumes` (1), the weights' bytes
  equal outside 100–2408 (Burn's random `param_id` header). The two runs started in one
  second and got CO0.4's `_1` suffix.
- **First-refresh log (smoke, s = 16, f = 2):** the factors are rank-deficient at their
  first refresh: λ_min is 0 or ±1e-9 round-off in almost every factor (a factor after 3
  steps is a sum of few outer products; `[128, 1]` dim 0 has rank ≤ 3), so λ_max/λ_min is
  `inf` by construction. The log also prints how many eigenvalues lie above f32's floor
  n·ε·λ_max and the ratio over those (question 1).
- **Constraint 1:** `tests/fno_bit_identity.rs`'s four dumps (forward, Adam epoch,
  Gauss–Newton epoch, L-BFGS epoch) byte-identical on `origin/main` (`9b0337d`) and the
  branch (`4d1a1bc`); the existing suite unedited (only new tests).
- **Checks (`/verify`, at `4d1a1bc`):** fmt, clippy (lib, examples, all targets, datagen all
  targets), `cargo test` (629 passed), `cargo test --features datagen` (717 passed),
  `cargo doc`; after the review fixes (`dadcad4`, example code and a doc comment) fmt,
  clippy (examples, all targets) and `cargo doc` again. Not run: `--features metal`
  (no tensor op changed; SOAP's arithmetic is CO3.2's, checked on metal there).

## Pilot on the VM (2026-11-28, commit `3773f50`)

2× A100, cuda, n = 129, s = 64, seed 42, N = 1000, batch 20 (50 steps an epoch), cosine
over 500 epochs, weight decay 1e-4, budget B = 2,952 s; two cells per GPU, one after the
other. Logs and run directories: the Mac's `runs/2d_poisson_soap_pilot/` in the main checkout.

| cell (lr, f) | GPU | training time (s) | epochs | steps | median epoch (s) | lr at the end | final train L² | final test L² | error 4 mean / max | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 1e-3, 10 | 0 | failed in epoch 0 | – | – | – | – | – | – | – | – |
| 1e-3, 50 | 0 | failed in epoch 0 | – | – | – | – | – | – | – | – |
| 3e-3, 10 | 1 | 2,956.5 | 261 | 13,050 | 10.74 | 1.40e-3 | 5.207e-3 | 8.649e-3 | 8.650e-3 / 3.007e-2 | 2,903 MiB |
| 3e-3, 50 | 1 | 2,954.5 | 275 | 13,750 | 10.70 | 1.27e-3 | 3.855e-3 | 8.369e-3 | **8.370e-3** / 2.791e-2 | 985 MiB |
| Adam (CO0.1, seed 42) | 0 | 3,064.9 | 500 | 25,000 | 5.97 | 0 | 3.108e-3 | 9.633e-3 | 9.637e-3 / 3.489e-2 | 3,048 MiB |

Passes: one forward and one backward per step (D7), so 13,050 and 13,750 of each.

- **SOAP at lr 3e-3 beats Adam at equal time on seed 42**: error 4 −10 % (f = 10) and −13 %
  (f = 50), and below Adam's 915-epoch stage 2 (8.585e-3, 1.8× the time). One seed only.
- **An epoch costs 1.8× Adam's** (10.7 s against 5.97 s), the same at f = 10 and f = 50: the
  per-step projections cost, not the refreshes. So the budget cut the cosine at 52–55 % of
  the schedule (lr still 1.3–1.4e-3 at the end), which is question 2.
- f = 10's first epoch took 159.5 s (f = 50's 25.2 s), costing it about 14 epochs; it
  started while the other GPU's cell was building and starting. Not explained further.
- **The first-refresh spectra** (`spectra.txt`, 164 lines, both cells): over the
  eigenvalues above f32's floor the largest λ_max/λ ratio is 6.9e5 (a size-12 mode factor),
  everywhere below CO3.2's 1e7 threshold. With question 1's criterion, f32 factors and the
  host f64 refresh (D9) stand; no f64 eigenbasis is needed.

### The two failures (lr 1e-3)

Both panicked in their first epoch, before any refresh, in Burn's host SVD:
`SVD QR iteration did not converge for batch element 0 after 3840 iterations (30 sweeps per
singular value)`. The only `svd` call is the first basis in `Soap::first_state`, and 3,840 =
30 × 128 makes it a 128×128 factor: `[128, 1]` dim 0 or `[32, 128]` dim 1, the projection's
128 hidden units.

- **Why**: Burn 0.23.0-pre.2's bidiagonal QR (`burn-linalg` `svd_host.rs`, `dbdsqr`)
  deflates only on a relative test, |e_k| ≤ 10ε·max(|d_k|, |d_{k+1}|), without LAPACK's
  absolute threshold. A first factor is (1 − β) G Gᵀ of one gradient: rank-deficient, and a
  hidden unit inactive over the whole batch gives G an exact zero row. Reproduced on the Mac
  (Flex, 200 random Grams per shape, a random share of exact zero rows): `[128, 1]` fails
  66/200, `[128, 32]` 56/200, `[32, 3]` 5/200, `[32, 128]` 2/200; without zero rows 0/200.
- **Not the learning rate**: the first basis is built from the first gradient, before any
  step, so it is the same at every lr (seed 42 fixes the initialisation and the shuffle).
  Both 3e-3 cells passed the same call, so the input is borderline and something outside
  the configuration decides it: cuda's run-to-run rounding or the GPU (unconfirmed). The
  failures line up with lr only because both 1e-3 cells ran on GPU 0.
- **Fixes, probed on the same inputs**: the same SVD on the f64 Gram still fails 1/200
  (`[128, 32]`); the Gram shifted by n·ε·λ_max·I fails 0/800; a cyclic Jacobi
  eigendecomposition in f64 (the method `log_spectra` already uses for eigenvalues)
  converges quadratically and keeps an orthogonal basis even if stopped early. Question 3.

## After the pilot (the author's answers, 2026-12-02)

Questions 1–3 below, answered by the author on 2026-12-02 (through the coordinating session):
1. Yes: the criterion is the ratio over the eigenvalues above f32's floor (n·ε·λ_max), with
   the count below it; f32 factors with the f64 refresh stand.
2. Yes: SOAP's `EPOCHS` matched to the budget, so its cosine completes at B.
3. Yes: the first basis by a host f64 cyclic Jacobi eigendecomposition, sorted descending,
   in place of Burn's `svd` (D9 amended); a test with exact zero rows that the old path
   failed; then all four cells rerun at the fixed commit.

Changes:
- `optim/soap`: `host::symmetric_eigen` (the Jacobi of `log_spectra`, now accumulating the
  eigenvectors), `host::eigenbasis` (columns by descending eigenvalue) and `host::write`
  (row-major whatever the layout: `select` along columns returned a column-major array,
  which `refresh_against_f64` caught); `first_state` uses them, and SOAP no longer calls
  `svd` (`SVD_SWEEPS` is GaLore's alone).
- Tests: `eigenbasis_of_rank_deficient_factors_with_zero_rows`, the probe's cases 7, 8, 9
  and 14 at 128 × 1 and 128 × 32, on each of which Burn's `svd` failed (checked once on the
  Mac before the change; the test does not call Burn's `svd`, so a Burn fix cannot break it);
  and `eigen_of_a_known_spectrum` (the eigenvalues, and the basis putting them on the
  diagonal; the earlier `symmetric_eigenvalues_of_a_known_spectrum` folded in). QᵀQ = I and
  QᵀLQ diagonal and descending, to 1e-10 relative (1e-12 on the known spectrum).
- **EPOCHS for the rerun: 269** = ⌊0.98 · B / 10.74 s⌋, the pilot's slower median epoch
  (f = 10) with 2 % for the start-up epoch (25 s) and checkpoints; f does not change the
  epoch time (10.74 s against 10.70 s). `TIME_BUDGET_S` stays B as the stop, so a slow start
  (the pilot's 159 s first epoch) cuts the last few epochs, at lr near 0.
- `co0_1_runs.sh`: `soap:<seed>:<lr>:<f>:<budget_s>[:<epochs>]`.

### The rerun (VM)

Commit: the head of `origin/optimisers/co3-3` named in the report to the coordinating
session. A new log folder keeps the pilot's logs and `progress.txt` apart. Both queues
start after one build, so no cell starts while the other GPU's instance is building (the
pilot's 159 s first epoch).

```sh
cd ~/sciml-rs && git fetch origin
COMMIT=<the reported commit>
if [ -d ~/sciml-rs-wt/co3-3 ]; then git -C ~/sciml-rs-wt/co3-3 checkout --detach "$COMMIT"
else git worktree add --detach ~/sciml-rs-wt/co3-3 "$COMMIT"
  find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} ~/sciml-rs-wt/co3-3/datasets/ \;
fi
cd ~/sciml-rs-wt/co3-3 && git rev-parse HEAD
mkdir -p ~/sciml-rs/logs/co3-3/rerun
tmux new -d -s co33-build "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3; \
  cd ~/sciml-rs-wt/co3-3 && cargo build --release --no-default-features --features cuda \
  --example train_poisson --example predict_poisson 2>&1 | tee ~/sciml-rs/logs/co3-3/rerun/build.log"
# when co33-build has exited without errors:
tmux new -d -s co33-g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3; \
  cd ~/sciml-rs-wt/co3-3; LOGDIR=~/sciml-rs/logs/co3-3/rerun GPU=0 bash docs/optimisers/co0_1_runs.sh \
  soap:42:1e-3:10:2952:269 soap:42:1e-3:50:2952:269 2>&1 | tee ~/sciml-rs/logs/co3-3/rerun/g0.log"
tmux new -d -s co33-g1 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3; \
  cd ~/sciml-rs-wt/co3-3; LOGDIR=~/sciml-rs/logs/co3-3/rerun GPU=1 bash docs/optimisers/co0_1_runs.sh \
  soap:42:3e-3:10:2952:269 soap:42:3e-3:50:2952:269 2>&1 | tee ~/sciml-rs/logs/co3-3/rerun/g1.log"
# when both queues have exited:
tmux new -d -s co33-predict "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co3-3; \
  cd ~/sciml-rs-wt/co3-3; \
  for d in \$(sed -n 's/^done soap[^ ]* \\([^ ]*\\) .*/\\1/p' ~/sciml-rs/logs/co3-3/rerun/progress.txt); do \
    CUDA_VISIBLE_DEVICES=0 cargo run --release --no-default-features --features cuda \
      --example predict_poisson -- \"\$d\"; \
  done 2>&1 | tee -a ~/sciml-rs/logs/co3-3/rerun/predict.log; \
  grep -h 'first refresh' ~/sciml-rs/logs/co3-3/rerun/soap_*.log | sort -u > ~/sciml-rs/logs/co3-3/rerun/spectra.txt"
```

About 2 × 50 min (two cells a GPU, side by side). What comes back: as the pilot (run
directories, logs, `progress.txt`, `predict.log`, `spectra.txt`); then the pilot table at
the fixed commit, D6 proposed, CO3.3 ticked.

## The rerun's outcome (2026-12-02, commit `23c787f`)

All four cells finished their 269 epochs inside B, none failed; results, spectra and D6's
proposal in `docs/optimisers/results/CO3.3.md`. Error 4 mean: 5.364e-3 (1e-3, f = 10),
6.048e-3 (3e-3, 10), 6.868e-3 (1e-3, 50), 7.863e-3 (3e-3, 50), against Adam's 9.637e-3 at
equal time (seed 42). The largest ratio above f32's floor, 6.99e5, below 1e7. **D6 proposed:
lr 1e-3 cosine, f = 10** (the lowest error 4), weight decay 1e-4, β (0.95, 0.95), `EPOCHS`
matched to the budget; for the author's sign-off.

## Pending runs
None.

## Open questions (answered 2026-12-02, above)
1. The first-refresh criterion (CO3.2's questions: "ratios near 1e7–1e8 bring an f64
   eigenbasis back"): early factors are rank-deficient, so λ_max/λ_min is infinite whatever
   the precision. Proposed: judge by the ratio over the eigenvalues above f32's floor
   (n·ε·λ_max), which the log prints, and by how many fall below it; a null direction's
   basis vector is arbitrary in any precision and harmless (V and the projected gradient
   are ~0 there).
2. If SOAP's epoch is much slower than Adam's 5.97 s, its cosine is cut short at equal time;
   the pilot table shows the epochs reached. Keep the protocol (EPOCHS 500 under the budget)
   or match `EPOCHS` to the budget for the matrix?
3. **The first basis fails on rank-deficient factors** (the pilot's lr 1e-3 cells, above).
   Proposed: compute it by a host f64 cyclic Jacobi eigendecomposition, sorted descending
   (`host::symmetric_eigenvalues` extended to the vectors), instead of Burn's `svd`. It
   always converges, it is the same host f64 path as the refreshes (D9), and the reference
   uses `eigh` here. Alternatives: Burn's `svd` on L + n·ε·λ_max·I (one line, 0/800 in the
   probe, but no convergence guarantee); the f64 SVD (still 1/200: rejected). Constraint 1:
   no effect (SOAP is on no existing output's path; `tests/fno_bit_identity.rs` does not
   run it). SOAP's own runs change at round-off level (the basis of null directions), so
   the proposal reruns all four cells at the fixed commit, including the two that finished.
