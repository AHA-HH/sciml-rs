# CM1.7h `Trainer(mixed_precision=True)`

Started 2026-12-08 on `operators/cm1-7h`. Roadmap: CM1.7h (split from CM1.7e, signed off
2026-12-07). Proposal: §10 (CM1.7); the spike `spikes/half/REPORT.md` (findings 2–4) and
CM1.7g's plan. M1's last task.

## Goal
2.0.0's `Trainer(mixed_precision=True)` as `TrainingConfig::mixed_precision`: the training
forward in f16 on f32 master weights, the loss and the optimiser in f32, an optional static
loss scale; `None`, the default, today's training bit for bit.

## Acceptance (roadmap *Done when*, verbatim)
A run trains, its per-epoch losses within a measured tolerance of f32's, the default
unchanged bit for bit; one Poisson epoch timed on cuda, f32 against mixed.

The roadmap line also: "the forward in f16 on f32 master weights (Burn has no autocast),
loss and optimiser in f32, an optional static loss scale, `None` by default (signed off
2026-12-07; a dynamic scaler later if needed). Its VM step also reruns CM1.7g's
`tools/parity/generate_precision.py` with the sidecar fields of `generate.py`
(neuraloperator, numpy, Python, platform) and `fno2d`'s kwargs from `generate.py`'s
`CONFIGS` (CM1.7g's code-quality findings 3–4)."

## Read first
- 2.0.0 `training/trainer.py` (read 2026-12-08): `train_one_batch` runs `self.model(**sample)`
  and the training loss under `torch.autocast(device_type)`; no `GradScaler`;
  `eval_one_batch` runs without autocast (evaluation in f32).
- `spikes/half/REPORT.md`: finding 2 (Burn's GPU FFTs take f32/f64 only), 3 (dtype of
  created tensors), 4 (f16 loses the spectral weights' gradients; a static scale 2^10
  recovers them; autocast's update 1.0e-2 → 1.1e-3 of f32's).
- `training/trainer.rs` (`train_epoch_with_loss`, `run_loop_with`'s asserts),
  `training/step.rs` (`forward_loss`), `training/config.rs`,
  `layers/spectral_convolution/mod.rs` (`forward_to`), `examples/train/common.rs`,
  Burn's `Param::map`, `RunningState::map` (burn-core 0.23.0-pre.2).

## Changes
- `training/mixed_precision.rs` (new): `MixedPrecisionConfig { loss_scale: Option<f64> }`
  (a Burn `Config`), `half_forward_model(&M) -> M` (a clone whose trainable float
  parameters are cast to f16 by a `ModuleMapper`; `Param::map` keeps the cast in the
  autodiff graph, so the backward reaches the f32 master weights; buffers that do not
  require a gradient, e.g. batch norm's running statistics, are left as they are, since
  `RunningState::map` writes through to the shared buffer) and `unscale(grads, &model,
  scale)` (each parameter's f32 gradient ÷ the scale, by a `ModuleVisitor`).
- `training/config.rs`: `TrainingConfig::mixed_precision: Option<MixedPrecisionConfig>`,
  `None` by default (an `Option` so saved configs load).
- `training/trainer.rs`, `train_epoch_with_loss`: under mixed precision each batch's
  inputs are cast to f16 and run through `half_forward_model`; the output is cast to f32
  before decoding (in `forward_loss`, a cast to the targets' dtype: a no-op on today's
  path); the objective × scale is back-propagated and the gradients unscaled. Metrics,
  evaluation (`evaluate`, f32 as 2.0.0's `eval_one_batch`) and the optimiser unchanged.
  `run_loop_with` rejects mixed precision with Gauss–Newton, L-BFGS and replicas (asserts,
  as SOAP's and the incremental schedules'): the plain optimiser path on one device.
- `layers/spectral_convolution/mod.rs`, `forward_to`: an f16 input (the whole model in
  f16) runs its FFTs in f32 (finding 2: Burn's GPU FFTs panic on f16) with the spectrum
  ÷ N before its f16 rounding and × N after (CM1.7g's overflow guard), and its output
  back in f16. The FFT dtype is the input's unless the input is f16: on f32 every cast is
  to the tensor's own dtype, a no-op, so today's path does the same work.
- `examples/train/common.rs`: `MIXED_PRECISION=1` and `LOSS_SCALE=<s>`; the run name
  gains `_mixed` in the four training examples (`incremental_tag` becomes `option_tags`);
  documented in the module comment and in `CLAUDE.md`'s commands.
- After the code-quality review (findings 1–2): the batch's f16 forward and the loss
  scale live in `mixed_precision::{forward_loss, gradients}`, the epoch takes a
  `BatchObjective` (squared loss, mixed precision) instead of the whole config, and
  `run_loop_with` rejects an uncastable model (batch norm) before the first epoch; the
  FFTs outside the spectral layer are documented on `MixedPrecisionConfig`; a bf16 input
  also runs the spectral layer's FFTs in f32.
- `tools/parity/vm_cm1_7h.sh` (new): the VM step.
- `tools/parity/generate.py`: its sidecar's `versions` and `platform` as functions
  (`versions()`, `platform_name()`), its output unchanged (`generate.py --check`); `tools/parity/generate_precision.py`: the sidecar
  with those fields (plus `cuda`), and `fno2d`'s kwargs from `generate.py`'s `CONFIGS`.
- `CLAUDE.md` "Layout" (`training/mixed_precision`), the feature matrix's row.
- No convention, dependency or pin change.

Not offered: a dynamic loss scaler (signed off for later), bf16 (f16 only, as CM1.7g),
mixed precision with Gauss–Newton, L-BFGS or data parallelism, and on GPUs the FNO
options whose FFTs are outside the spectral layer (`resolution_scaling_factor`'s
`resample`, Fourier continuation): their FFTs would see f16.

## Tests that prove it
1. **Losses within a measured tolerance** (`training/trainer/tests/mixed_precision.rs`):
   a small 2D FNO on synthetic data, several epochs with Adam, f32 against mixed (no scale
   and 2^10): every epoch's train and test L² within a tolerance measured on Flex (set at
   about 3× the measured gap and recorded here), the mixed run's losses falling, and not
   equal to f32's (the option reaches the forward).
   *Measured 2026-12-08 (Flex, M2 Pro, 10 epochs, train L² 0.80 → 0.081): worst relative
   gap 1.4e-3 without a scale, 1.9e-3 with 2^10; bound 6e-3.*
2. **Master weights and gradients**: after a mixed step the model's parameters are f32;
   `half_forward_model`'s parameters are f16 and its backward gives every master weight
   a finite f32 gradient; `unscale` divides each by the scale (against the unscaled run on
   the same batch, close to rounding).
3. **Spectral layer on an f16 input**: output f16, within 1e-2 of the f32 layer (CM1.7g's
   whole-model bound in the spike, 4.3e-3), finite on a 256² grid (the ÷ N guard).
4. **Constraint 1**: `fno_bit_identity`'s dumps `cmp` equal to `main`'s (separate target
   dirs `~/sciml-rs-target/cm1-7h` and `~/sciml-rs-target/cm1-7h-main`); every existing
   trainer, parity and precision test unedited and green; config round trip without the
   field (`None`).
5. **A Poisson run trains** (record, not a test): `train_poisson` with
   `MIXED_PRECISION=1` for a few epochs on the Mac (Flex or Metal), its curve beside an f32
   run's at the same seed.

## Checks
`/verify` (fmt, clippy default / `--examples` / `--all-targets`, `cargo test`, `cargo doc`,
datagen clippy and tests); `fno_bit_identity` both sides and `cmp`; `--features metal`:
the new tests, the spectral and precision tests (`parity_precision`) and
`cargo test --features metal --test gpu_parity`. `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7h`
for every command (`-main` for `main`'s side).

## VM runs
One tmux session on the orchestrator's go (no session here ssh-es), about 20 minutes:
`tools/parity/vm_cm1_7h.sh` (in the branch). It takes the login PATH for `ld.lld` as
`spikes/half/vm.sh` does, sources `~/sciml-gpu.sh`, sets
`CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7h`, and runs:

1. **The timing**: `train_poisson` at its defaults (n = 65, s = 64, padding 4, seed 42),
   `EPOCHS=5`, in three arms: f32, `MIXED_PRECISION=1`, and `MIXED_PRECISION=1
   LOSS_SCALE=1024`, printing each run's `metrics.csv`. Epoch 1 includes the kernels'
   autotune, so epochs 2–5 are the timing (median `epoch_time_s`). Decides the timing half
   of the acceptance and gives the cuda column of the curves.
2. **The fixtures**: `generate_precision.py` again (no cargo build), now with
   `generate.py`'s sidecar fields and `fno2d` from its `CONFIGS`. Expected: the four
   `.npz` bit for bit as committed (`git status` shows only the `.json` sidecars).

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cm1-7h origin/operators/cm1-7h
cd ~/sciml-rs-wt/cm1-7h
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
tmux new -d -s cm1-7h "env -i HOME=$HOME USER=$USER PATH=/usr/local/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES=N bash ~/sciml-rs-wt/cm1-7h/tools/parity/vm_cm1_7h.sh \
  2>&1 | tee ~/sciml-rs/logs/cm1-7h.log"
```

`N` the free GPU. Afterwards: copy the three run directories
(`~/sciml-rs-wt/cm1-7h/runs/poisson_fno_p4_*`) to `~/sciml-rs/runs/`, fetch them, the log
and the four sidecars (`tests/fixtures/parity/*_{half,mixed}_f32.json`) into this branch,
then `git -C ~/sciml-rs worktree remove --force ~/sciml-rs-wt/cm1-7h`.

**Rerun (2026-12-09).** The first run (2026-12-09, 10:26) stopped after the f32 arm: the
script's run lookup, an `ls` of a glob that matched nothing yet under `pipefail`, exited
silently. f32 arm: 83.6 s epoch 1, then 38.7–39.2 s; test L² 0.0918 (copied to the Mac's
`runs/2d_poisson_neuralop_mixed_precision/poisson_fno_p4_1796812266`). The script now finds the newest run directory
by a glob loop and takes `ARMS` (default all three), so the rerun does only the mixed arms
and the fixtures, in the same worktree:

```sh
cd ~/sciml-rs && git fetch origin
git -C ~/sciml-rs-wt/cm1-7h switch --detach origin/operators/cm1-7h
tmux new -d -s cm1-7h "env -i HOME=$HOME USER=$USER PATH=/usr/local/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES=N ARMS='mixed mixed-1024' bash ~/sciml-rs-wt/cm1-7h/tools/parity/vm_cm1_7h.sh \
  2>&1 | tee ~/sciml-rs/logs/cm1-7h-rerun.log"
```

## Constraints and risks
- Constraint 1: on today's path the trainer's new branch is not taken; `forward_loss`'s
  cast and the spectral layer's FFT-dtype casts are to the tensor's own dtype (no-ops);
  the dumps and the existing tests decide.
- Without a loss scale f16 loses the spectral weights' small gradients (finding 4); the
  default is still `None` (signed off). The tests and the VM run show both.
- A static scale can overflow f16 (an inf gradient); there is no skip-and-shrink (a dynamic
  scaler later, signed off). Documented on the option.
- Batch norm under mixed precision: checked 2026-12-08, Flex panics on the f32 running
  statistics meeting the f16 batch (`binary_op: dtype mismatch`), and casting the buffer
  would write f16 into the master model's shared `RunningState`. So `half_forward_model`
  rejects any float tensor without a gradient with a message (test
  `mixed_precision_rejects_batch_norm`); batch norm under mixed precision is a follow-up.
- 2D effect: none (no 2D run sets the option).

## Pending runs
None. The VM run is done (2026-12-09; results below): the f32 arm at a6bcd4b, the mixed
arms and the fixtures at 43c0f65 (a change to the script only). Run directories, logs and
sidecars copied to the Mac's `runs/2d_poisson_neuralop_mixed_precision/`; the VM worktree and its target dir removed.

## Results (2026-12-08, M2 Pro)
**Unit test** (`mixed_losses_track_f32`, Flex, 10 epochs, train L² 0.80 → 0.081): worst
per-epoch relative gap to f32 in train or test L² 1.4e-3 (no scale), 1.9e-3 (2^10); bound
6e-3. It passes on Metal too.

**A Poisson run trains** (item 5; `train_poisson` at its defaults, n = 65, s = 64,
padding 4, seed 42, `EPOCHS=5`, `--features metal`; run directories in this worktree's
`runs/`, not committed):

| arm | test L² by epoch | worst gap to f32 (train, test L²) | median s/epoch, epochs 2–5 |
|---|---|---|---|
| f32 (`poisson_fno_p4_1796754516`) | 0.2797, 0.1730, 0.1176, 0.0966, 0.0918 | – | 60.9 |
| mixed (`poisson_fno_p4_mixed_1796754859`) | 0.2800, 0.1732, 0.1180, 0.0966, 0.0918 | 3.6e-3 | 60.8 |
| mixed, 2^10 (`poisson_fno_p4_mixed_1796755226`) | 0.2795, 0.1731, 0.1178, 0.0967, 0.0920 | 2.8e-3 | 60.0 |

Mixed precision tracks f32 on the real problem within the unit test's bound; on Metal it
buys no time (the step is not arithmetic-bound at this size, Phase 9 T3). The cuda timing
is the VM run's.

## Results (2026-12-09, A100, cuda)
**The timing** (`tools/parity/vm_cm1_7h.sh`, GPU 0; `train_poisson` at its defaults,
`EPOCHS=5`; run directories in the Mac's `runs/2d_poisson_neuralop_mixed_precision/`, not committed). The f32 arm ran
at a6bcd4b, the two mixed arms at 43c0f65 (the rerun after the script's run lookup stopped
the first run; a change to the script only):

| arm | test L² by epoch | worst gap to f32 (train, test L²) | s/epoch, epochs 2–5 | median | epoch 1 |
|---|---|---|---|---|---|
| f32 (`poisson_fno_p4_1796812266`) | 0.2797, 0.1730, 0.1176, 0.0966, 0.0918 | – | 38.96, 38.97, 39.23, 38.67 | 38.96 | 83.6 |
| mixed (`poisson_fno_p4_mixed_1796817393`) | 0.2798, 0.1732, 0.1180, 0.0965, 0.0916 | 3.5e-3 | 40.13, 40.10, 43.27, 42.20 | 41.17 | 267.8 |
| mixed, 2^10 (`poisson_fno_p4_mixed_1796817835`) | 0.2795, 0.1732, 0.1181, 0.0965, 0.0917 | 4.4e-3 | 39.24, 38.71, 38.91, 38.67 | 38.81 | 47.0 |

Mixed precision tracks f32 on cuda within the unit test's bound (6e-3), as on Metal. It buys
no time at this size: +5.7 % per epoch without a scale, −0.4 % with 2^10, within the run to
run spread of the two mixed arms (the same work). The step is not arithmetic-bound here
(Phase 9 T3: host-bound at s = 64), so halving the arithmetic does not show. Epoch 1 of the
first mixed arm (267.8 s) includes the autotune of the f16 kernels, which the second reused.

**The fixtures** (`generate_precision.py`, neuraloperator 2.0.0 on cuda): the four `.npz`
unchanged bit for bit (`git status`); the four `*_{half,mixed}_f32.json` sidecars now carry
`generate.py`'s fields (Python, neuraloperator, tensorly, tensorly-torch, torch-harmonics,
numpy, `platform`), committed.

## Open questions
None yet.
