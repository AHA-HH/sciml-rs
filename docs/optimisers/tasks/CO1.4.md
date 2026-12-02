# CO1.4 The Darcy 2 × 2

Started 2026-12-02 on `optimisers/co1-4`, **plan only**: the author waived CO1.4's *Needs*
CO1.3 for planning on 2026-12-02 (CO1.3's stages 1–2 are written up on draft PR #169,
`docs/optimisers/results/CO1.3.md` on `optimisers/co1-3`; stage 3 runs on the VM until about
06:30 UTC 2026-12-03). Nothing runs before CO1.3's stage 3 has left the VM and the author
gives the go. Roadmap: "CO1.4 The Darcy 2 × 2. The same four cells on Darcy at
`train_darcy`'s setting, seeds 42–46, equal time only." Proposal: §3.1 ("Darcy"), §7 (O1:
"Darcy adds 20 at equal time"), §10; decisions D2, D11, D12 (signed off).

## Goal
Run A0, A1, G0 and G1 on Li et al.'s Darcy data at `train_darcy`'s setting, seeds 42–46, at
equal time on the VM, write `docs/optimisers/results/CO1.4.md`, and, once CO1.3 is done,
say whether the Burgers verdict carries over.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"`docs/optimisers/results/CO1.4.md` and whether the Burgers verdict carries over." And from
the roadmap's line: "G0 and G1 at D12's full batch (1,000 samples at 85², padded to 94²)
need the whole batch's autodiff graph for each VJP; check it fits one A100 before the
cells, and if not, the batch is a question for the author (a departure from D12)."

Proposal §3.1: "The same 2 × 2 on Li et al.'s 2D Darcy data at `train_darcy`'s resolution
and model, seeds 42–46, at equal time only. Its role: a second elliptic problem whose
solution depends nonlinearly on the input, to see whether the Burgers and Poisson findings
carry over."

**The carry-over verdict waits for CO1.3** (its long budget, stage 3). This plan fixes
only the Darcy side; the comparison is written after CO1.3 is merged.

## Read first
- Proposal §3.1 (the 2 × 2, D11's AdamW recipe, D12's arm), §7.
- `docs/optimisers/results/CO1.3.md` and `docs/optimisers/tasks/CO1.3.md` on
  `optimisers/co1-3` (the Burgers tables this report mirrors; the run script this task's
  copies).
- `examples/train/darcy.rs`, `examples/train/common.rs` (the variables, CO1.2).
- `docs/optimisers/results/CO0.3.md` (Adam on Burn 0.23 is host-bound, 3.6× the fork).

## Setting
`train_darcy` with nothing changed but the cell's variables: `piececonst_r421_N1024_smooth1`,
the first 1,000 train and 100 test samples, subsample 5 (s = 85), padding 9 (94², not a power
of two, so every FFT is Bluestein), `FNOConfig` modes [12, 12], width 32, 4 layers, ReLU, Li
et al.'s spectral init, target normaliser decoded in the loss. The Adam path trains on
`LpLoss` (the unsquared relative L², Li et al.'s): Darcy has no `RECIPE`, unlike Burgers,
where the A cells trained on the squared loss (D10). Gauss–Newton minimises Φ, the squared
one, as on Burgers and Poisson (open question 2).

| cell | variables (besides `SEED=<seed>`) |
| --- | --- |
| A1 | `OPTIMIZER=adamw WEIGHT_DECAY=1e-4` (lr 1e-3 halved every 100 of 500 epochs, batch 20; D11) |
| A0 | `OPTIMIZER=adamw WEIGHT_DECAY=0` |
| G1 | `OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=1e-4 TIME_BUDGET_S=<T> EPOCHS=100000` (full batch, CG cap 100, Hutchinson, λ₀ 1; D12) |
| G0 | `OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=0 TIME_BUDGET_S=<T> EPOCHS=100000` |
| G0-200 (if added, question 1) | G0 and `GN_BATCH_SIZE=200` |

T = A1's mean `training_time_s` over seeds 42–46 (`costs.json`), as in CO1.3.

## Changes
- `docs/optimisers/co1_4_runs.sh` (new): CO1.3's script adapted to `train_darcy` (cells
  `a1|a0:<seed>[:<epochs>]`, `g1|g0|g0b200:<seed>:<budget_s>`; no `RECIPE`, which it now
  clears with the rest; its collision check dropped, since CO0.4 made run directories
  unique; a failed run's line gives its peak memory, so an out-of-memory shows).
- `docs/optimisers/results/CO1.4.md` (after the runs).
- **No library or example code**, and nothing in `training/` (CO3.3 holds it): every cell
  runs from `train_darcy` since CO1.2. If the memory probe fails, the only code-free
  fallback is a smaller `GN_BATCH_SIZE`; accumulating a full-batch VJP over chunks would
  be `training/` code, so that is not planned. Conventions: none.

## Tests that prove it
- No Rust code, so no new tests. The script: `bash -n`, and a dry run on the Mac
  (2026-12-02) with a stub `cargo`, `nvidia-smi` and binary: each cell's variables reach
  the binary (`EPOCHS` only when given for A, `EPOCHS=100000` and `TIME_BUDGET_S` for G,
  `GN_BATCH_SIZE=200` for G0-200, `CUDA_VISIBLE_DEVICES` = `GPU`); `WEIGHT_DECAY`,
  `GN_CG_MAX_ITERS` and `RECIPE` set in the caller's environment do not; an unknown cell
  and a G spec without a budget are marked FAILED; a done spec is skipped on rerun.
- The results: every run's `train_cfg.json` checked against its cell (optimizer, weight
  decay or μ, batch size, epochs or budget, seed, CG cap 100, Hutchinson) and its
  `data_cfg.json` (n_train 1,000, subsample 5) before it enters a table, since run names
  (`darcy_fno[_seed<n>][_gn]_<secs>`) do not tell A1 from A0 or G1 from G0.

## Checks
`/verify` (a docs and script change: the CI path filter skips the jobs; fmt and clippy have
nothing to check); `bash -n docs/optimisers/co1_4_runs.sh`.

## VM runs
The orchestrator runs these; this session does not ssh. All on the VM (2× A100 80 GB PCIe),
cuda, f32, TF32 off (`cubek.toml`), one run per GPU, from the worktree `~/sciml-rs-wt/co1-4`
at this branch's head, building into `~/sciml-rs-target/co1-4`. **Timed runs never share
the VM with another task's jobs: nothing starts while CO1.3's stage 3 (tmux `co13-s3g0`,
`co13-s3g1`) or any other task's run is on the VM, and nothing starts without the author's
go.**

Setup (once):
```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/co1-4 origin/optimisers/co1-4
cd ~/sciml-rs-wt/co1-4
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
ls -l datasets/piececonst_r421_N1024_smooth1.mat datasets/piececonst_r421_N1024_smooth2.mat
mkdir -p ~/sciml-rs/logs
```
The script builds `train_darcy` into `~/sciml-rs-target/co1-4` and runs a copy from
`~/sciml-rs/logs/co1-4/bin-<commit>/`; per-run logs, memory samples and `progress.txt` go to
`~/sciml-rs/logs/co1-4/`; each tmux command sources the Spack environment itself.

**Stage 0: the probe** (GPU 0 alone, the VM otherwise idle; about 15–40 min). One full-batch
G0 step at CG cap 100 (`TIME_BUDGET_S=1` stops after the first epoch, one step) and five A1
epochs:
```sh
tmux new -d -s co14-s0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=0 bash docs/optimisers/co1_4_runs.sh g0:42:1 a1:42:5 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s0.log"
```
It decides three things, reported to the author before stage 1:
1. **Memory (the roadmap's check):** `g0:42:1`'s line in `progress.txt` gives its peak
   (whole device). Done with a peak under about 75,000 MiB: D12's full batch fits, go on.
   FAILED (out of memory; the peak near 81,920 MiB, the log says so): stop; the batch is
   a question for the author (e.g. G0/G1 at `GN_BATCH_SIZE=500`, or G0-200 as the
   Gauss–Newton cell), a departure from D12. Rough estimate: 30–60 GB (each activation
   of the batch at 32 × 94² is 1.1 GB in f32, five to ten kept per Fourier layer, the
   128-channel projection 3.7 GB each).
2. **The GN step time** (the run's `training_time_s`, less about 70 s of kernel compilation
   as on Burgers): how far a G run overshoots T (one step past it), and roughly how many
   steps G0 gets in T.
3. **T's estimate:** 500 × the median `epoch_time_s` of `a1:42:5`'s epochs 2–5. The cost
   below is recomputed from it.

The probe's run directories are not results (`EPOCHS=5`, `TIME_BUDGET_S=1` in their
`train_cfg.json`); they are left out of every table.

**Stage 1: the A cells** (10 runs; GPU 0 seeds 42–43 and A1 44, GPU 1 seeds 45–46 and A0 44):
```sh
tmux new -d -s co14-s1g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=0 bash docs/optimisers/co1_4_runs.sh a1:42 a0:42 a1:43 a0:43 a1:44 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s1-g0.log"
sleep 60
tmux new -d -s co14-s1g1 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=1 bash docs/optimisers/co1_4_runs.sh a1:45 a0:45 a1:46 a0:46 a0:44 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s1-g1.log"
```
Then T = mean `training_time_s` of the five A1 runs, rounded to 0.1 s. Side-by-side check
(as CO1.3's): the median `epoch_time_s` of the A1 runs on GPU 1 within 3 % of those on
GPU 0; if it fails, the author decides whether the G runs go one at a time.

**Stage 2: the G cells at T** (10 runs; each ends after the first step at or over T):
```sh
tmux new -d -s co14-s2g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=0 bash docs/optimisers/co1_4_runs.sh g0:42:<T> g1:42:<T> g0:43:<T> g1:43:<T> g0:44:<T> 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s2-g0.log"
sleep 60
tmux new -d -s co14-s2g1 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=1 bash docs/optimisers/co1_4_runs.sh g0:45:<T> g1:45:<T> g0:46:<T> g1:46:<T> g1:44:<T> 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s2-g1.log"
```
If G0-200 is added (question 1), five more specs, `g0b200:<seed>:<T>` for seeds 42–46,
appended: GPU 0 takes 42–44, GPU 1 45–46 (one session ends about T later than the other).

A stage's session on a GPU starts only after that GPU's previous session has ended (never
two runs on one GPU). Runs checkpoint every 25 epochs; rerunning a stage's command skips the
specs already done (a run cut off starts again from scratch; `--resume runs/<dir>` by hand
continues it).

**Fetch.** After each stage: copy `~/sciml-rs-wt/co1-4/runs/darcy_fno*` to
`~/sciml-rs/runs/co1-4/`, and that and `~/sciml-rs/logs/co1-4/` to the Mac's `runs/co1-4/`
(git-ignored). Then remove the VM worktree (`git -C ~/sciml-rs worktree remove
~/sciml-rs-wt/co1-4`).

### Run matrix and cost

| stage | runs | GPU time | wall (two A100s) |
| --- | --- | --- | --- |
| 0 probe | 2 (not results) | ~0.01T + one GN step | same |
| 1 A1, A0 × 42–46 | 10 | ≈ 9.3T (A0 ran at 0.86 × A1's time on Burgers) | ≈ 5T |
| 2 G0, G1 × 42–46 | 10 | 10 (T + one step) | ≈ 5T |
| (G0-200 × 42–46, question 1) | (5) | (5T) | (+3T) |
| **total** | **20** (25) | **≈ 20T** (25T) | **≈ 10T** (13T) |

T is unknown for Darcy on Burn 0.23: CO0.3's Poisson Adam epoch (64², 50 steps of batch
20, width 32) is 6.05 s on the A100, host-bound; Darcy has the same steps and width at 94²
through Bluestein, which on the fork cost about 20× at p > 0 (Phase 3–4), and has not been
timed since #5757 and #119. At 6–30 s an epoch, T ≈ 3,000–15,000 s: **about 17–83 GPU-h,
8–42 h of wall time** for the 20 runs (central guess 12 s an epoch: T ≈ 6,000 s, 33 GPU-h,
17 h of wall time). The probe pins it before stage 1.

## The results (after the runs)
`docs/optimisers/results/CO1.4.md`, as CO1.3's: final test L² (`metrics.csv`'s `test_l2`,
the mean relative L² over the 100 test samples) and best so far per cell, mean and
[min, max] over seeds, and per seed; final train L²; time, epochs, steps, forward and
backward passes, PETScML's oracle calls (2 × backward passes × B / N, less the adjoint
check's backward); median epoch time; peak memory; the mean test L² at 0.1, 0.25, 0.5, 0.75
and 1 × T; time and oracle calls to reach A1's final mean; `gn_steps.csv` diagnostics
(rejections, NaNs, CG iterations, λ's range); the side-by-side check. Verdicts at equal
time: A1 → A0 (weight decay), A0 → G0 (the optimiser), G1 against G0 (Phase 10's trap),
and G0-200 against G0 if run. **Then, after CO1.3**: whether each of the Burgers verdicts
(CO1.3's equal-time and long-budget ones) holds on Darcy.

## Constraints and risks
- Constraint 1: no library or example code changes, so every output is unchanged.
- The 2D objective: untouched. `training/`: untouched.
- Risks: (1) the full batch may not fit (stage 0 checks; a departure from D12 then needs the
  author). (2) T is unknown and could be several hours (Bluestein at 94²); the probe gives
  it before stage 1. (3) A full-batch GN step at 94² may be long, so G0 may get few steps
  in T, and the overshoot past T one step's worth; the probe measures the step. (4) The A
  cells train on `LpLoss`, the G cells on Φ (squared): the same split as Phase 10, unlike
  CO1.3's (question 2). (5) Two runs side by side may slow each other (host-bound steps);
  stage 1's check covers the A1 runs.

## Pending runs
All (stages 0–2), after CO1.3's stage 3 and the author's go.

## Open questions
1. **G0-200 on Darcy?** The roadmap names "the same four cells"; CO1.3 ran G0-200 too
   (equal to G0 there at a fifth of the oracle calls, because a Burgers step is overhead-
   bound). On Darcy at 94² a step is likely compute-bound, so batch 200 would take about
   5× the steps of G0 in T, and it is the natural fallback if the full batch does not fit.
   Recommendation: add it (5 runs, about 5T GPU time); the verdict on the gap still uses G0.
2. **The A cells' loss.** `train_darcy` trains Adam on `LpLoss` (unsquared, Li et al.'s);
   CO1.3's A cells used the squared loss (`RECIPE=petscml`). Recommendation: keep
   `LpLoss` ("at `train_darcy`'s setting"), and say so beside the carry-over verdict; the
   squared loss on Darcy would be a change to `examples/train/darcy.rs` (not `training/`),
   a separate small task.
