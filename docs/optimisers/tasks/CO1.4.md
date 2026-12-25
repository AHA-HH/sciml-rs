# CO1.4 The Darcy 2 × 2

Started 2026-12-02 on `optimisers/co1-4` (draft #195). CO1.3, its *Needs*, is done (#169,
2026-12-03). **Where it stands, 2026-12-18:** stage 0 ran on 2026-12-03 (the full batch
fits; recorded below on 2026-12-16); the timing probe, approved by the author on 2026-12-16
in place of a repeat of stage 0, ran on 2026-12-18 (recorded below); stages 1 and 2 wait
for the author's go on the corrected cost (the question in #195). Roadmap: "CO1.4 The Darcy 2 × 2. The same four cells on Darcy at
`train_darcy`'s setting, seeds 42–46, equal time only." Proposal: §3.1 ("Darcy"), §7 (O1:
"Darcy adds 20 at equal time"), §10; decisions D2, D11, D12 (signed off).

## Goal
Run A0, A1, G0, G1 and G0-200 (added by the author, 2026-12-02) on Li et al.'s Darcy data at `train_darcy`'s setting, seeds 42–46, at
equal time on the VM, write `docs/optimisers/results/CO1.4.md`, and say whether the Burgers verdict carries over.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"`docs/optimisers/results/CO1.4.md` and whether the Burgers verdict carries over." And from
the roadmap's line: "G0 and G1 at D12's full batch (1,000 samples at 85², padded to 94²)
need the whole batch's autodiff graph for each VJP; check it fits one A100 before the
cells, and if not, the batch is a question for the author (a departure from D12)."

Proposal §3.1: "The same 2 × 2 on Li et al.'s 2D Darcy data at `train_darcy`'s resolution
and model, seeds 42–46, at equal time only. Its role: a second elliptic problem whose
solution depends nonlinearly on the input, to see whether the Burgers and Poisson findings
carry over."

The carry-over verdict compares with `docs/optimisers/results/CO1.3.md`.

## Read first
- Proposal §3.1 (the 2 × 2, D11's AdamW recipe, D12's arm), §7.
- `docs/optimisers/results/CO1.3.md` and `docs/optimisers/tasks/CO1.3.md` (the Burgers tables this report mirrors; the run script this task's
  copies).
- `examples/train/darcy.rs`, `examples/train/common/` (the variables, CO1.2).
- `docs/optimisers/results/CO0.3.md` (Adam on Burn 0.23 is host-bound, 3.6× the fork).

## Setting
`train_darcy` with nothing changed but the cell's variables: `piececonst_r421_N1024_smooth1`,
the first 1,000 train and 100 test samples, subsample 5 (s = 85), padding 9 (94², not a power
of two, so every FFT is Bluestein), `FNOConfig` modes [12, 12], width 32, 4 layers, ReLU, Li
et al.'s spectral init, target normaliser decoded in the loss. The Adam path trains on
`LpLoss` (the unsquared relative L², Li et al.'s): Darcy has no `RECIPE`, unlike Burgers,
where the A cells trained on the squared loss (D10). Gauss–Newton minimises Φ, the squared
one, as on Burgers and Poisson (kept by the author, 2026-12-02: question 2).

| cell | variables (besides `SEED=<seed>`) |
| --- | --- |
| A1 | `OPTIMIZER=adamw WEIGHT_DECAY=1e-4` (lr 1e-3 halved every 100 of 500 epochs, batch 20; D11) |
| A0 | `OPTIMIZER=adamw WEIGHT_DECAY=0` |
| G1 | `OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=1e-4 TIME_BUDGET_S=<T> EPOCHS=100000` (full batch, CG cap 100, Hutchinson, λ₀ 1; D12) |
| G0 | `OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=0 TIME_BUDGET_S=<T> EPOCHS=100000` |
| G0-200 | G0 and `GN_BATCH_SIZE=200` (added by the author, 2026-12-02: question 1) |

T = A1's mean `training_time_s` over seeds 42–46 (`costs.json`), as in CO1.3.

## Changes
- `docs/optimisers/co1_4_runs.sh` (new): CO1.3's script adapted to `train_darcy` (cells
  `a1|a0:<seed>[:<epochs>]`, `g1|g0|g0b200|g1b200:<seed>:<budget_s>[:<epochs>]`, `g1b200`
  being the out-of-memory fallback's G1; no `RECIPE`; no collision check, since CO0.4 made
  run directories unique). Brought up to date with `main` on 2026-12-16: the variables to
  clear come from `train_vars.sh` (CO1.7), the peak memory is the run's own process's
  (`nvidia-smi --query-compute-apps`, the roadmap's line from CO1.3) with the whole device's
  beside it, and `RUN_LIMIT` bounds a probe's wall time.
- `docs/optimisers/co1_4_timing_probe.sh` (new): the timing probe, start to finish.
- `docs/optimisers/results/CO1.4.md` (after the runs).
- **No library or example code**, and nothing in `training/` (CO3.3 holds it): every cell
  runs from `train_darcy` since CO1.2. If the memory probe fails, the only code-free
  fallback is a smaller `GN_BATCH_SIZE`; accumulating a full-batch VJP over chunks would
  be `training/` code, so that is not planned. Conventions: none.

## Tests that prove it
- No Rust code, so no new tests. The scripts: `bash -n`, and a dry run on the Mac
  (2026-12-16, after merging `main`) with a stub `cargo`, `nvidia-smi` and binary: each
  cell's variables reach the binary and nothing set by the caller does (`WEIGHT_DECAY`,
  `GN_CG_MAX_ITERS`, `RECIPE`, `MIXED_PRECISION`, `LEARNING_RATE`, `INCREMENTAL`,
  `BURN_DEVICE`); the peak is the run's, not another process's; an unknown cell and a G spec
  without a budget are marked FAILED; a done spec is skipped on rerun. Then the same cells
  with `main`'s real `train_darcy` (flex), stopped after it saves its configs: each
  `train_cfg.json` is its cell's, `data_cfg.json` n_train 1,000 and subsample 5. Rerun on
  2026-12-18 with the binary built in this worktree's own target folder (the first build had
  used a folder shared between worktrees), the caller's variables set as above: the same
  result, and `model_cfg.json` identical to the timing probe's.
- The results: every run's `train_cfg.json` checked against its cell (optimizer, weight
  decay or μ, batch size, epochs or budget, seed, CG cap 100, Hutchinson) and its
  `data_cfg.json` (n_train 1,000, subsample 5) before it enters a table, since run names
  (`darcy_fno[_seed<n>]{_adamw|_gn}_<secs>`) do not tell A1 from A0 or G1 from G0. A Gauss–Newton
  run records `weight_decay` 0 since CO1.8; its μ is the optimiser config's.

## Checks
`/verify` (a docs and script change: the CI path filter skips the jobs; fmt and clippy have
nothing to check); `bash -n` on both scripts.

## VM runs
The orchestrator runs these; this session does not ssh. All on the VM (2× A100 80 GB PCIe),
cuda, f32, TF32 off (`cubek.toml`), one run per GPU, from the worktree `~/sciml-rs-wt/co1-4`
at this branch's head, building into `~/sciml-rs-target/co1-4`. **Timed runs never share
the VM with another task's jobs: no cell starts while another task's run is on the VM, and
nothing starts without the author's go.** The timing probe is the exception: it runs on GPU 1
beside a 3D run on GPU 0, so its times may be slightly high.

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

**Stage 0: the probe (done 2026-12-03).** `g0:42:1 a1:42:5` on GPU 0, the VM otherwise
idle, at `652d5de`: one full-batch G0 step and five A1 epochs. Logs
`runs/vm_logs_2026-12-03/co1-4/`, runs `runs/2d_darcy_optimisers_adam_vs_gn/runs/` (on the
Mac; not results: left out of every table).

| | measured |
| --- | --- |
| **Memory**, G0 at the full batch | done, peak **55,528 MiB** of 81,920 (whole device, nothing else on it): D12's batch fits, so the batch-200 fallback (question 3) is not needed |
| A1's epochs 1–5 | 186.8 (with the kernel compilation), 46.9, 44.9, 44.3, 45.0 s; median of 2–5 **44.9 s**; peak 4,448 MiB |
| **T** = 500 × 44.9 s | **about 22,500 s (6.2 h)** |
| G0's one step | 850 s with the kernel compilation, 3 CG iterations, 24 forward and 15 backward passes |

The step does not give the warm step time: compilation is in it, and 3 CG iterations are far
from the cap of 100, where a step takes about 306 forward and 103 backward passes (the mean of
CO1.3's capped steps).

**The timing probe (approved by the author, 2026-12-16; GPU 1).**
`docs/optimisers/co1_4_timing_probe.sh`: G0 at the full batch, seed 42, at today's `main`, up
to 5 steps. It stops at the first of 5 steps (`EPOCHS=5`, one step per epoch), the step that
ends at or over 2,400 s of training (`TIME_BUDGET_S`), and 50 min of wall time (a kill; the
finished steps are kept). With the build, at most about 1 h. No G1 steps: μ adds a multiple of
the vector to each product, not a pass, so its step costs what G0's does. It gives the time and
CG iterations of each step, the warm seconds per pass (steps 2–5), from which a capped step and
the steps G0 gets in T follow, and the process's peak memory at today's `main`. To the Mac:
the run directory and `~/sciml-rs/logs/co1-4/timing-<commit>/` (without `bin-*/`), into
`runs/2d_darcy_gn_timing_probe/`.

**The timing probe's result (2026-12-18, at `6a512dd`, GPU 1, a 3D run on GPU 0).** It
stopped at the 50 min limit (exit 124, the bound working as planned) during step 3, with
three steps recorded. Run `runs/2d_darcy_gn_timing_probe/darcy_fno_gn_1797605275/`, logs
beside it.

| step | time | CG iterations | forward + backward passes | s per pass | λ |
| --- | --- | --- | --- | --- | --- |
| 0 | 1,148.8 s (with the kernel compilation and the adjoint check) | 3 | 24 + 15 | 29.5 | 1 |
| 1 | 666.7 s | 3 | 14 + 5 | 35.1 | 0.67 |
| 2 | 503.0 s | 2 | 11 + 4 | 33.5 | 0.44 |

- **Warm step:** 500–670 s at 2–3 CG iterations; **34.4 s a pass** (steps 1–2). A step at
  the cap (306 + 103 passes, CO1.3's mean) would take about 14,100 s (3.9 h).
- **Memory:** peak **70,980 MiB** for the process (device 70,989) of 81,920, against
  55,528 MiB for one step at `652d5de`; it grew in cubecl's 3,564 MiB pages during the run
  (59,190 for most samples), so 10.9 GB is left.
- Step 0 matches stage 0's step 0 bit for bit (train MSE 2.9775051e-6); it took 1,149 s
  against 850 s then, with GPU 0 busy, so the times here may be somewhat high.
- Every step was accepted (ρ ≥ 0.987), and λ fell by 2/3 a step. The preconditioned Ritz
  values are 0.82–1.11: the damping dominates, so each step is close to a gradient step of
  length 1/λ. Φ fell 1.7 % in three steps (test L² 0.2544 → 0.2526, 39 min); A1 had reached
  0.076 after five epochs (4 min) in stage 0. CG iterations should rise as λ falls; the probe
  is too short to show when.

**Stage 1: the A cells** (10 runs; GPU 0 seeds 42–43 and A1 44, GPU 1 seeds 45–46 and A0 44):
```sh
tmux new -d -s co14-s1g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=0 bash docs/optimisers/co1_4_runs.sh a1:42 a0:42 a1:43 a0:43 a1:44 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s1-g0.log"
sleep 60
tmux new -d -s co14-s1g1 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=1 bash docs/optimisers/co1_4_runs.sh a1:45 a0:45 a1:46 a0:46 a0:44 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s1-g1.log"
```
Then T = mean `training_time_s` of the five A1 runs, rounded to 0.1 s. Side-by-side check
(as CO1.3's): the median `epoch_time_s` of the A1 runs on GPU 1 within 3 % of those on
GPU 0; if it fails, the author decides whether the G runs go one at a time.

**Stage 2: the G cells at T** (15 runs, G0, G1 and G0-200; each ends after the first step
at or over T; GPU 0 takes 8, GPU 1 7):
```sh
tmux new -d -s co14-s2g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=0 bash docs/optimisers/co1_4_runs.sh g0:42:<T> g1:42:<T> g0b200:42:<T> g0:43:<T> g1:43:<T> g0b200:43:<T> g0:44:<T> g0b200:44:<T> 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s2-g0.log"
sleep 60
tmux new -d -s co14-s2g1 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; cd ~/sciml-rs-wt/co1-4; GPU=1 bash docs/optimisers/co1_4_runs.sh g0:45:<T> g1:45:<T> g0b200:45:<T> g0:46:<T> g1:46:<T> g0b200:46:<T> g1:44:<T> 2>&1 | tee -a ~/sciml-rs/logs/co1-4-s2-g1.log"
```
A stage's session on a GPU starts only after that GPU's previous session has ended (never
two runs on one GPU). Runs checkpoint every 25 epochs; rerunning a stage's command skips the
specs already done (a run cut off starts again from scratch; `--resume runs/<dir>` by hand
continues it).

**Fetch.** After each stage: copy `~/sciml-rs-wt/co1-4/runs/darcy_fno*` to
`~/sciml-rs/runs/co1-4/`, and that and `~/sciml-rs/logs/co1-4/` to the Mac's
`runs/2d_darcy_optimisers_adam_vs_gn/` (git-ignored), without `checkpoint.bin` and `bin-*/`.
Then remove the VM worktree (`git -C ~/sciml-rs worktree remove ~/sciml-rs-wt/co1-4`).

### Run matrix and cost

From stage 0's T ≈ 22,500 s (6.25 h) and the timing probe's step (2026-12-18). Each G run
ends after the first step at or over T, so it costs T plus up to one step: about 0.2 h at
today's 2–3 CG iterations, about 3.9 h at the cap for G0 and G1, and about a fifth of that
for G0-200 (if the step scales with the batch; not measured). The range below runs from
small steps to capped ones.

| stage | runs | GPU time | wall (two A100s) |
| --- | --- | --- | --- |
| 1 A1, A0 × 42–46 | 10 | ≈ 9.3T = 58 GPU-h (A0 ran at 0.86 × A1's time on Burgers) | ≈ 31 h |
| 2 G0, G1, G0-200 × 42–46 | 15 | 97–137 GPU-h | 52–72 h (GPU 0's 8 runs) |
| **total** | **25** | **155–195 GPU-h** | **83–103 h (3.5–4.3 days)** |

This replaces the plan's guess of 2026-12-02 (12 s an epoch, 42 GPU-h, 22 h of wall time),
which was 3.7–4.6× too low.

## The results (after the runs)
`docs/optimisers/results/CO1.4.md`, as CO1.3's: final test L² (`metrics.csv`'s `test_l2`,
the mean relative L² over the 100 test samples) and best so far per cell, mean and
[min, max] over seeds, and per seed; final train L²; time, epochs, steps, forward and
backward passes, PETScML's oracle calls (2 × backward passes × B / N, less the adjoint
check's backward); median epoch time; peak memory; the mean test L² at 0.1, 0.25, 0.5, 0.75
and 1 × T; time and oracle calls to reach A1's final mean; `gn_steps.csv` diagnostics
(rejections, NaNs, CG iterations, λ's range); the side-by-side check. Verdicts at equal
time: A1 → A0 (weight decay), A0 → G0 (the optimiser), G1 against G0 (Phase 10's trap),
and G0-200 against G0. Then whether each of the Burgers verdicts
(CO1.3's equal-time and long-budget ones) holds on Darcy.

## Constraints and risks
- Constraint 1: no library or example code changes, so every output is unchanged.
- The 2D objective: untouched. `training/`: untouched.
- Risks: (1) T is 6.2 h a run, so the cells take days of the VM. (2) A full-batch GN step
  takes 500–670 s at 2–3 CG iterations and about 3.9 h at the cap, so G0 gets between about
  38 steps and 2 in T, and the overshoot past T is up to one such step. (3) The peak memory
  at today's `main` is 70,980 MiB after three steps and was still growing by pages: 10.9 GB
  is left for 6 h runs. (4) The A cells train on `LpLoss`, the G cells on Φ (squared): the same split as Phase 10, unlike
  CO1.3's (question 2). (5) Two runs side by side may slow each other (host-bound steps);
  stage 1's check covers the A1 runs.

## Pending runs
Stages 1–2: wait for the author's go on the corrected cost (the timing probe ran
2026-12-18, above).

## Open questions
Answered by the author, 2026-12-02 (relayed by the coordinating session):
1. G0-200 on Darcy: **added** (5 runs, about 5T); the verdict on the gap still uses G0.
2. The A cells' loss: **`LpLoss` kept** (`train_darcy`'s setting), noted beside the
   carry-over verdict.
3. If the probe runs out of memory at the full batch: **Gauss–Newton at batch 200**,
   recorded as a departure from D12.
