# CM1.8 Training parity on the 2D Poisson baseline

Started 2026-12-03 on `operators/cm1-8` (plan only, the author's request of 2026-12-03);
CM1.8b on `operators/cm1-8b`, 2026-12-03 (the VM commands updated for CM1.8c and GPU 1).
Roadmap: "CM1.8 Training parity on the 2D Poisson baseline. The protocol of proposal §5,
2.0.0 configured to this crate's FNO and at its own defaults. *Needs:* CM1.5, D7."
Proposal: §5 (training parity), §1.4, §2, §8 (R5), §12 (D7). D3, D5, D7. Baseline:
`docs/poisson2d/phase5/README.md` (T7's row), design §12 decision 30.

**Split (signed off 2026-12-03, decision 5).** New code plus VM measurements is over
`/next-task`'s size rule, so the roadmap line is split:
- **CM1.8a The parity harness for training.** Everything below under "Changes"; no VM.
- **CM1.8b The runs and the report.** "VM runs" below; the report
  `docs/operators/results/cm1-8.md`.

## Goal

Train the 2D Poisson Phase 5 baseline with this crate and with `neuraloperator` 2.0.0 on
the same data, architecture, optimiser, schedule, epochs and seeds on one A100 each, score
both libraries' predictions with this crate's `poisson_errors`, and compare error, seconds
per epoch, peak memory, time to a target error and the spread over seeds.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- Roadmap: "The protocol of proposal §5, 2.0.0 configured to this crate's FNO and at its own
  defaults." (no numeric *Done when*: the criterion below is decision 2.)
- Proposal §5: "**Training parity** (after each model, on its benchmark): the same data,
  architecture, optimiser, schedule, epochs and seeds, on the A100; both libraries'
  predictions scored by this crate's evaluator (for Poisson, `poisson_errors`); compared:
  error, seconds per epoch, peak memory, time to a target error, spread over seeds."
- D7: one A100 on the VM per run.
- Roadmap note (CM1.7a, signed off 2026-12-02): this crate's AdamW keeps a complex weight's
  second moment per part; "if training parity misses, 2.0.0's shared |g|² becomes its own
  task".
- Criterion (signed off 2026-12-03, decision 2): per arm, the crate's mean error 4 over the three seeds is
  within 10 % of 2.0.0's (the 10 % rule of Phase 5 T7). Seconds per epoch, memory and time
  to target are reported, not gated.

## The protocol

**Data** (both libraries, identical bytes). Stage 3, `poisson_n129_K64_{train,test}`
(1000 train, 200 test), learning grid s = 64, R = `cheb_to_uniform(129, 64)`, P =
Floater–Hormann d = 2, p = 0. A new example, `poisson_parity export`, writes what the
crate's trainer sees, from `load_poisson_uniform` with the baseline's `PoissonConfig`: the
encoded inputs `x_train` `[1000, 64, 64]` and `x_test` `[200, 64, 64]`, the physical
targets `y_train` and `y_test`, and the target normaliser's mean and std (CONVENTIONS §10),
f32. Python trains on that file and reads nothing else, so the data, the transfer and
the normalisers are the same by construction.

**Two arms.** Each is trained by both libraries with seeds 42, 43, 44.

| | Arm A: this crate's FNO | Arm B: 2.0.0's defaults |
| --- | --- | --- |
| Model | the Phase 5 baseline: modes [12, 12] (corners), width 32, 4 layers, linear lift, ReLU, 1×1 skip with bias, projection 128, the crate's grid (linspace 0 to 1, endpoints included) | 2.0.0's `FNO(n_modes=(24, 22), in_channels=1, out_channels=1, hidden_channels=32)`, every other argument at its default (GELU, channel MLP 0.5 with soft-gating skip, linear FNO skip, lifting and projection ratio 2, the spectral bias, `GridEmbeddingND` on the unit square); the same frequency set as arm A (CM1.5a's map: 24 − 12 = 12 rows per corner, 22 // 2 + 1 = 12) |
| Crate side | `train_poisson` as on `main` | `FNOConfig::with_neuralop_defaults` (new, below), `FNO_PRESET=neuralop`; since CM1.8c its spectral weights drawn as 2.0.0's (`SpectralInit::NeuralopAuto`, each part N(0, 1/(I+O))), every other initial distribution already 2.0.0's (CM1.8c's table) |
| 2.0.0 side | 2.0.0's parts: `FNOBlocks` with the legacy (corner) convolution, `use_channel_mlp=False`, `fno_skip="linear"`, ReLU, as `generate.py`'s `FNOBlocksRun`, plus the crate's lift, grid and projection (as built: `CrateFNO`, 2.0.0's legacy convolution with torch layers, implementation note 2); initialised from the crate's distributions (spectral U(0, 1/(I·O)), Linear and 1×1 U(±1/√fan_in)) | `neuralop.models.FNO` as written, its own initialisation |
| Optimiser | Adam, lr 1e-3, coupled L2 decay 1e-4 (Burn's `Adam`; `torch.optim.Adam(weight_decay=1e-4)`, which also treats a complex weight per part) | 2.0.0's AdamW, lr 1e-3, decay 1e-4 (decoupled), ε 1e-6, `correct_bias` (crate: `OPTIMIZER=neuralop-adamw`, CM1.7a's `NeuralopAdamW`; 2.0.0: `neuralop.training.AdamW`) (decision 1) |

Shared by both arms: the relative L² loss, mean over the batch, on decoded outputs in
physical units (the crate's `LpLoss`; 2.0.0's `LpLoss` sums by default, so the script uses
the mean: with coupled decay the scale is not neutral) (as built: the batch sum, the crate's
actual objective, implementation note 1); batch 20, shuffled each epoch by
the seed, 50 steps per epoch; cosine annealing per step from 1e-3 to 1e-5 over 25,000
steps, the script's rate sequence checked against Burn's `CosineAnnealingLrScheduler`
values (the `lr` column of the crate's `metrics.csv`); 500 epochs; each epoch ends with the
200-sample test pass; f32; one A100 per run.

**What a run writes.** The crate: its run directory as today (`metrics.csv`, `costs.json`,
weights), then `predict_poisson` adds `errors.json`. 2.0.0: `runs/neuralop_<arm>_s<seed>/`
with the same `metrics.csv` columns (`epoch`, `train_loss`, `test_loss`, `lr`,
`epoch_time_s`), `predictions.npz` (the decoded test predictions, `[200, 64, 64]`, f64),
`costs.json` (training time, `torch.cuda.max_memory_allocated`) and `config.json` (the
versions of torch, CUDA and neuralop, the arm and the seed); then `poisson_parity score`
scores the predictions with `poisson_errors` and writes `errors.json` in the same format.

**Compared** (the report's table, per arm and library, mean [min–max] over seeds): errors
2, 3 and 4 (`poisson_errors`); final test L²; seconds per epoch (median over epochs 2–500,
after `torch.cuda.synchronize`); peak memory (`nvidia-smi dmon`'s framebuffer per GPU for
both libraries, the method of Phase 9 T3; also torch's own figure); time to target, the
first epoch's cumulative `epoch_time_s` at which the test L² reaches 2e-2 (the 2D
objective's D7 bound, decision 3); the per-seed error 4 for the spread. A check on the
host: arm A's crate s/epoch against CO0.1's 5.93 on the Burn pin (Phase 5's 1.69 was the
fork; Phase 9 T3 found the step host-bound).

## Read first

- `examples/train/poisson.rs`, `examples/train/common.rs` (`training_config`),
  `examples/predict/poisson.rs` (the scoring path to reuse).
- `src/neural_operators/training/trainer.rs` (the cosine per step, the decoded loss),
  `training/config.rs` (`OptimizerConfig::NeuralopAdamW`), read only.
- `tests/parity_common/{fno,fno_map}.rs` (`defaults`, `block_defaults`, `lift_defaults`),
  `tools/parity/generate.py` (`legacy_conv`, `FNOBlocksRun`).
- 2.0.0: `neuralop/models/fno.py`, `training/adamw.py`, `losses/data_losses.py` (`LpLoss`).

## Changes (CM1.8a)

None in `training/`: `OptimizerConfig::NeuralopAdamW` and the trainer's paths are as
CM1.7a left them.

- `models/fno/mod.rs`: `FNOConfig::with_neuralop_defaults(self) -> Self`, 2.0.0's `FNO`
  defaults (the body of the test helpers `block_defaults`, `lift_defaults` and the spectral
  bias); `tests/parity_common/fno.rs::defaults` calls it, so the parity fixtures check the
  preset itself. Nothing existing calls it: today's outputs unchanged.
- `examples/train/common.rs`: `OPTIMIZER=neuralop-adamw`, `NeuralopAdamWConfig` at 2.0.0's
  defaults with `WEIGHT_DECAY` as its decay; allowed by `train_poisson` only.
- `examples/train/poisson.rs`: `FNO_PRESET=neuralop` applies the preset; the run name gains
  `_neuralop` (and `_nadamw` for the optimiser).
- `examples/poisson_parity.rs` (new, registered in `Cargo.toml`): `export <out.npz>`
  (above) and `score <run_dir>` (`predictions.npz` → `poisson_errors` → `errors.json`,
  the same code path as `predict_poisson` from the decode on).
- `tools/parity/generate.py`: one fixture, `fno2d_crate_f32` (arm A's 2.0.0 model at a
  small size, input (2, 1, 32, 32), D8), and a test in `tests/parity_fno.rs` that the
  crate's default FNO loaded from it gives its output within D3: the proof that arm A's
  Python model is the crate's FNO.
- `tools/parity/train/` (new, decision 4): its own `pyproject.toml` and `uv.lock` (torch
  2.9.0 with CUDA for linux-aarch64 from PyTorch's index, `neuraloperator==2.0.0` and the
  other pins of `tools/parity/`), `train_poisson.py` (both arms, importing arm A's model
  from `generate.py`), `summarise.py` (the report's table from the run directories).
- `docs/operators/feature-matrix.md`: the training-parity column of the `FNO` row (CM1.8b).

## Tests that prove it

- `fno2d_crate_f32` within D3 (trusted path: 2.0.0's forward in the fixture), and a control
  (one corner shifted) that fails it.
- `parity_fno`'s existing fixtures pass through `with_neuralop_defaults` unchanged (the
  helper's body moved, not changed).
- `poisson_parity score` on predictions written from a crate run gives that run's
  `errors.json` bit for bit (`score` and `predict_poisson` share the decode-and-score path).
- Smoke on the Mac CPU (CM1.8a): `EPOCHS=2` for each arm and library; the script's `lr`
  column equal to the crate's to f32 rounding.
- Constraint 1: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s.

## Checks

`/verify` (fmt, clippy default, `--examples`, `--all-targets`, `--features datagen
--all-targets`, `cargo test`, `cargo test --features datagen`, `cargo doc --no-deps`, the
dumps against `main`), `uv run python generate.py --check` in `tools/parity`.
`CARGO_TARGET_DIR=~/sciml-rs-target/cm1-8`.

## VM runs (CM1.8b)

**Matrix.** 2 arms × 2 libraries × 3 seeds = 12 runs of 500 epochs, one per A100.

**Cost.** From Phase 5 and Phase 9 T3 (the crate, arm A: 1.69 s/epoch, 970 MiB); the rest
are estimates, to be replaced by the first epochs' figures:

| Runs | s/epoch | per run | GPU time |
| --- | --- | --- | --- |
| crate, arm A × 3 | ~~1.7~~ 5.97 (smoke, epoch 1) | 50 min | 2.5 GPU-h |
| crate, arm B × 3 | ~~~3~~ 6.94 (smoke, epoch 1) | 58 min | 2.9 GPU-h |
| 2.0.0, arm A × 3 | ~~~1~~ 0.70 (smoke, epoch 1) | 6 min | 0.3 GPU-h |
| 2.0.0, arm B × 3 | ~~~1.3~~ 0.99 (smoke, epoch 1) | 8 min | 0.4 GPU-h |
| total | | | **~6.2 GPU-h** (was ~3.2) |

The smoke of 2026-12-03 (step 1 below, the VM, GPU 1) replaced the estimates. Each run
also has an epoch 0 of 60–80 s (crate: cuda autotune) or 3–5 s (2.0.0). The crate's
5.97 s is not new: 1.69 was measured on the Burn fork; on `=0.23.0-pre.2` (#119) the same
setting takes 5.93 s (optimisers CO0.1's bisect, `docs/optimisers/results/CO0.1.md`), 3.56×
the fork in CO0.3's profile (`docs/optimisers/results/CO0.3.md`: every phase that issues
kernels slower by 3–4×, the step host-bound). The report quotes the crate's s/epoch as
measured on the pin, with the fork's 1.69 and CO0.1/CO0.3 beside it; the parity verdict is
on error 4 only (decision 2), so the speed gap is reported, not gated.

**Scheduling (CM1.8b, 2026-12-03).** GPU 1 only (`CUDA_VISIBLE_DEVICES=1`): the
replication objective holds GPU 0. This replaces decision 6's two queues by one queue of
twelve runs in sequence, so none of this task's runs share the host with another and arm
A's crate s/epoch can be held against CO0.1's 5.93 on the pin (the replication runs on GPU 0 may
still share it: "Constraints and risks"). Wall time after the smoke: about **6 h 15 min**
for the queue and 10 min of scoring (setup and smoke done).

**Commands** (the author runs them on the VM; nothing here was run). The worktree is at
`origin/operators/cm1-8b`: this plan's commit on `main` at `606ed7d` (CM1.7b, CM1.8a and
CM1.8c merged), code unchanged. Every command runs from the worktree, so Burn finds its `cubek.toml` (TF32 off).
Each tmux session sources the environment itself: a running tmux server does not inherit
the calling shell's exports.

```sh
ssh cricket
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cm1-8b origin/operators/cm1-8b
cd ~/sciml-rs-wt/cm1-8b
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
mkdir -p ~/sciml-rs/logs runs
cat > runs/env.sh <<'SH'
cd ~/sciml-rs-wt/cm1-8b
source ~/sciml-gpu.sh
export PATH=~/.local/bin:$PATH     # uv (added at step 1, 2026-12-03)
export CARGO_TARGET_DIR=~/sciml-rs-target/cm1-8b CUDA_VISIBLE_DEVICES=1
F="--release --no-default-features --features cuda"
PY="uv run --no-sync --project tools/parity/train python"   # the env as step 1 synced it, unchanged during the queue
SH
source ~/sciml-rs-wt/cm1-8b/runs/env.sh

# 1. setup (~30 min): uv, the build, the Python environment, a CUDA check, the data file
uv --version                       # absent: stop and ask (no install without the author)
nvidia-smi -i 1 --query-gpu=name,memory.used --format=csv   # GPU 1 idle
cargo build $F --example train_poisson --example predict_poisson --example poisson_parity
(cd tools/parity/train && uv sync --locked)
$PY -c "import torch, neuralop; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, neuralop.__version__, torch.cuda.get_device_name(0))"
cargo run $F --example poisson_parity -- export runs/cm1-8_data.npz

# 2. smoke (~5 min): 2 epochs of each arm and library, then delete them
EPOCHS=2 cargo run $F --example train_poisson -- 0 129 64 42
EPOCHS=2 FNO_PRESET=neuralop OPTIMIZER=neuralop-adamw cargo run $F --example train_poisson -- 0 129 64 42
for arm in a b; do $PY tools/parity/train/train_poisson.py --arm $arm --seed 42 --epochs 2 \
  --data runs/cm1-8_data.npz --out runs/smoke_$arm; done
tail -n 1 runs/poisson_fno_*/metrics.csv runs/smoke_*/metrics.csv   # the four lr columns equal (CM1.8a smoke)
rm -rf runs/poisson_fno_* runs/smoke_*

# 3. memory log and the queue (~6 h 15 min): 12 runs in sequence on GPU 1
tmux new -d -s cm1-8b-dmon "nvidia-smi dmon -i 1 -s um -o DT > ~/sciml-rs/logs/cm1-8b-dmon.log"
cat > runs/queue.sh <<'SH'
source ~/sciml-rs-wt/cm1-8b/runs/env.sh
nvidia-smi   # what else runs on the VM, at the start
for s in 42 43 44; do cargo run $F --example train_poisson -- 0 129 64 $s; done
for s in 42 43 44; do FNO_PRESET=neuralop OPTIMIZER=neuralop-adamw cargo run $F --example train_poisson -- 0 129 64 $s; done
for arm in a b; do for s in 42 43 44; do
  $PY tools/parity/train/train_poisson.py --arm $arm --seed $s --epochs 500 \
    --data runs/cm1-8_data.npz --out runs/neuralop_${arm}_s$s
done; done
nvidia-smi   # and at the end
echo CM1.8B-QUEUE-DONE
SH
tmux new -d -s cm1-8b "bash ~/sciml-rs-wt/cm1-8b/runs/queue.sh 2>&1 | tee ~/sciml-rs/logs/cm1-8b.log"
# progress: tail -n 5 ~/sciml-rs/logs/cm1-8b.log

# 4. when the log ends with CM1.8B-QUEUE-DONE (~10 min): score, stop dmon, summarise
source ~/sciml-rs-wt/cm1-8b/runs/env.sh
for d in runs/poisson_fno_*; do cargo run $F --example predict_poisson -- $d; done 2>&1 | tee ~/sciml-rs/logs/cm1-8b-score.log
for d in runs/neuralop_*; do cargo run $F --example poisson_parity -- score $d; done 2>&1 | tee -a ~/sciml-rs/logs/cm1-8b-score.log
tmux kill-session -t cm1-8b-dmon
$PY tools/parity/train/summarise.py --dmon ~/sciml-rs/logs/cm1-8b-dmon.log \
  --gpu1 runs/poisson_fno_n129_s64_p0_* runs/neuralop_* > ~/sciml-rs/logs/cm1-8b-table.md
```

`summarise.py --gpu1`: every run's memory window is read from GPU 1's rows of the dmon log
(`dmon -i 1` keeps the physical index 1).

**Files to return** (to this checkout, by `scp` from `cricket`):
- `~/sciml-rs/logs/cm1-8b-table.md` (the report's table), `cm1-8b.log`, `cm1-8b-score.log`,
  `cm1-8b-dmon.log`, `cm1-8b-apps.log`;
- from each of the 12 run directories, `runs/poisson_fno_n129_s64_p0_*/` and
  `runs/neuralop_{a,b}_s{42,43,44}/`: `metrics.csv`, `costs.json`, `errors.json`, and
  `config.json` (2.0.0) or `model_cfg.json`, `train_cfg.json`, `data_cfg.json` (crate);
  weights and `predictions.npz` stay on the VM.

Then (step 1 of `/next-task`): copy `runs/poisson_fno_n129_s64_p0_*` and `runs/neuralop_*`
to `~/sciml-rs/runs/`, and remove the worktree
(`git -C ~/sciml-rs worktree remove --force ~/sciml-rs-wt/cm1-8b`; `--force` for the
untracked `runs/` and dataset links).

**What it decides.** Per arm, parity met or missed (decision 2). If arm A meets and arm B
misses, the likely cause is the optimiser's complex second moment, in which case 2.0.0's
shared |g|² becomes its own task (roadmap note); arm B's initial distributions are 2.0.0's
since CM1.8c (implementation note 5's difference closed), only the draws differ; if arm A misses, the cause is in the loop or the data,
not the optimiser, and a same-initial-weights run (the crate's initial weights loaded into
2.0.0) is the next step.

## Constraints and risks

- Constraint 1: the preset and the optimiser arm are new and opt-in; nothing on the
  default path changes. The four dumps decide.
- 2D objective: no training, loader or default-FNO change. `train_poisson`'s outputs on
  existing settings are unchanged.
- Python on the VM (decision 4): the VM is aarch64 (Neoverse-N1). `tools/parity/uv.lock`
  resolves torch 2.9.0 there to PyPI's `manylinux_2_28_aarch64` wheel, whose `nvidia-*`
  dependencies are marked `x86_64` only: a CPU build. A CUDA torch needs PyTorch's own index
  (`cu128` or `cu126`; the driver, 610.57.04, supports CUDA ≤ 13.3). `torch-harmonics` 0.7.4
  is an sdist only, built on install; with CUDA 12.6 on `PATH` it may try its CUDA
  extension (to be tried in the smoke step). A new lock is a new dependency set: signed off (decision 4).
- Host contention: the crate's step is host-bound. CM1.8b's runs go one at a time on GPU 1,
  but the replication objective's runs on GPU 0 may share the host; arm A's s/epoch against
  CO0.1's 5.93 on the pin (Phase 5's 1.69 was the fork) measures it, and the report names whatever ran on GPU 0 in the window (`nvidia-smi`
  at the start and end of the queue).
- R5 (environment drift): the training environment pins what `tools/parity/` pins, plus
  the CUDA build of torch.
- Initialisation: the seeds give each library its own draws; the arms compare
  distributions over seeds, not trajectories.

## Implementation notes (CM1.8a, 2026-12-03)

Where the code departs from the plan above, and why:

1. **The loss is the batch sum, not the mean.** The crate's trainer back-propagates
   `LpLoss::new(2, Reduction::Sum)`, the relative L² summed over the batch
   (`training/step.rs::forward_loss`), not the mean the protocol states. The script follows
   the crate (2.0.0's `LpLoss` default is also the sum). Question 1 of the PR.
   Confirmed from 2.0.0's source in CM1.8b (`neuralop/losses/data_losses.py`, 2.0.0):
   `LpLoss.__init__(d=1, p=2, measure=1.0, reduction="sum", eps=1e-8)`; `__call__` is `rel`,
   the per-sample ‖x − y‖₂ / (‖y‖₂ + eps) over the last `d` axes, then `reduce_all`,
   `torch.sum` over the batch for `"sum"`. The script's `rel_l2(...).sum()` and the crate's
   `LpLoss::new(2, Reduction::Sum)` are that sum without `eps`; ‖y‖₂ of a stage 3 target
   is many orders above 1e-8, so the `eps` is below f32 resolution here.
2. **Arm A's 2.0.0 side is not `FNOBlocks`.** 2.0.0's linear FNO skip has no bias and the
   crate's 1×1 skip has one, so `CrateFNO` (`generate.py`) is 2.0.0's legacy corner
   `SpectralConv` with torch's `Linear` and `Conv1d`; `fno2d_crate_f32` proves it equal to the
   crate's default FNO (2.7e-7, D3).
3. **`poisson_parity predict <run_dir>`**, a third command: a crate run's decoded test
   predictions as `predictions.npz`, so `score` can be checked against `predict_poisson`
   on the same run. `score` and `predict_poisson` call one scoring function,
   `examples/predict/poisson_score.rs` (code review F1), and both exit 1 on a failed
   cross-check; `predict_poisson`'s `errors.json` is unchanged by the move (`cmp` after
   `jq -S`, the smoke run).
4. **Memory by GPU and time window.** `summarise.py` attributes `nvidia-smi dmon`'s
   framebuffer to a run by the GPU its queue ran on (`--gpu0`, `--gpu1`) and its time window
   (the crate's run-name timestamp plus load and training time; the script's
   `started_unix` plus training time), so dmon runs with `-o DT` (date and time).
5. **Arm B's initialisation differs by library.** `FNO_PRESET=neuralop` sets what the
   forward depends on; the crate's arm B keeps the crate's initialisers (Li's spectral
   U(0, 1/(I·O)), Burn's Linear), 2.0.0's arm B its own. Question 2 of the PR.
6. `WEIGHT_DECAY` is an f32 literal, so the crate's decays are 1.0000000475e-4 (arm A's
   Adam as before; `NeuralopAdamW` takes it as f64); the script uses 1e-4. A relative
   difference of 5e-8, left as is.

## Smoke (Mac, flex and torch CPU, 2026-12-03)

`EPOCHS=2` / `--epochs 2`, seed 42, stage 3 at s = 64, padding 0: the crate's arm A test L²
0.338 → 0.258, arm B 0.506 → 0.346; 2.0.0's arm a 0.293 → 0.241, arm b 0.508 → 0.288. The
`current_lr` columns of all four are identical (5.205483257436735e-4, then
1.0244252618962858e-5). `poisson_parity predict` then `score` on the crate's arm A run gives
`predict_poisson`'s `errors.json` with identical values (`jq -S` after deleting `device` and
`backend_features`: `score` takes the device from a 2.0.0 run's `config.json`, else
`unrecorded`, and leaves the features empty); both
2.0.0 runs score with their cross-checks passed.

## Smoke (the VM, cuda and torch cu128, GPU 1, 2026-12-03)

Step 1 of "VM runs", run by the orchestrator: exit 0. torch 2.9.0+cu128, neuralop 2.0.0, A100;
`uv` from `~/.local/bin`, now on `env.sh`'s `PATH`. The four `current_lr` columns are equal
(5.205483257436735e-4, then 1.0244252618962858e-5). Test L² after 2 epochs: crate arm A
0.338 → 0.247, arm B 0.505 → 0.301; 2.0.0 arm a 0.293 → 0.241, arm b 0.508 → 0.288. Epoch 1:
5.97, 6.94, 0.70, 0.99 s (above, "Cost"). Each `uv run` re-installed one package (a few ms),
so the queue's `PY` is `uv run --no-sync`: the environment stays as step 1's `uv sync --locked`
left it. Log and the four runs: `~/Code/sciml-rs/runs/vm-cm1-8b/` on the Mac.

## Pending runs

CM1.8b: step 1 (setup and smoke) done 2026-12-03; step 3, the queue, on the author's go of
2026-12-04, started by the orchestrator at 09:31 (VM time; crate arm A seed 42, epochs 2–5:
5.94, 5.93, 6.01, 6.06 s); step 4 (scoring) waits for its own go.
From about 11:17 (VM time) another user's job shares both GPUs (11.9 GB and 34 % load on
GPU 1 at 11:46, beside crate arm A seed 44; its epoch time unchanged at 6.05 s). `dmon -i 1`
reports the whole GPU, so for the runs from then on: memory from a process-level figure
(2.0.0: `torch.cuda.max_memory_allocated` in `costs.json`; the crate has none in its run
directory, so per-process `nvidia-smi --query-compute-apps` samples every 5 s (the author's go,
the tmux session `cm1-8b-apps`, `~/sciml-rs/logs/cm1-8b-apps.log`, from its start on), before it its dmon peak minus the other job's level, marked), dmon only for runs with GPU 1
to themselves; the report flags every overlapping run, beside its s/epoch too (the dmon
log's memory jump and the queue's `nvidia-smi` snapshots decide which).
VM worktree `~/sciml-rs-wt/cm1-8b`, tmux sessions `cm1-8b` (the queue) and `cm1-8b-dmon`,
logs `~/sciml-rs/logs/cm1-8b{,-dmon,-score}.log`, table `~/sciml-rs/logs/cm1-8b-table.md`.
They decide the parity verdict per arm (decision 2).

## Decisions

The author's answers of 2026-12-03 (through the orchestrator), each as recommended:

1. Arm B's optimiser, signed off 2026-12-03: 2.0.0's AdamW. CM1.7b (#208) moves
   `NeuralopAdamW`'s step size to 2.0.0's order, lr·√c₂ / c₁, before CM1.8b runs, so CM1.8b
   needs CM1.7b.
2. The parity criterion, signed off 2026-12-03: per arm, the crate's seed-mean error 4
   within 10 % of 2.0.0's.
3. Time to target, signed off 2026-12-03: also reported, at test L² ≤ 2e-2.
4. Python on the VM, signed off 2026-12-03: a separate lock in `tools/parity/train/` with
   torch 2.9.0 from PyTorch's cu128 aarch64 index.
5. The split, signed off 2026-12-03: CM1.8a and CM1.8b, approved.
6. Scheduling, signed off 2026-12-03: both GPUs at once. Superseded 2026-12-03 for CM1.8b by
   the author's instruction (through the orchestrator): GPU 1 only, `CUDA_VISIBLE_DEVICES=1`,
   the replication objective holding GPU 0; one queue in sequence ("VM runs").

## Open questions

- Whether `uv` and Python 3.12 are on the VM, and its core count: not answered; the setup
  step of CM1.8b finds out (uv can fetch Python 3.12 itself). No VM step without a separate go.
