# CM1.7e Mixed precision

Started 2026-12-07 on `operators/cm1-7e`. Roadmap: "**CM1.7e Mixed precision.**
`Trainer(mixed_precision=True)` and `fno_block_precision` (`half`, `mixed`). First a spike on
Burn's f16/bf16 on Flex, metal and cuda. *Done when:* the spike's report, and if half
precision works, the FNO's `half` and `mixed` blocks against 2.0.0 within a tolerance the
spike sets. *Needs:* CM1.5. *Machines:* the VM (cuda)." Proposal: §10 (CM1.7); §1.4, §2.

Scope of this run (the orchestrator's brief, 2026-12-07): the spike on the Mac (Flex and
Metal) with its report, the cuda part written as a VM script for later; and, if half
precision works on the Mac, the plan for the FNO's `half` and `mixed` blocks against 2.0.0
within the spike's tolerance. The cuda runs stay pending (draft PR). The blocks themselves
are a later sub-task (see "After the spike").

## Goal
Measure whether Burn 0.23.0-pre.2's f16 and bf16 work, op by op and on the whole FNO, on
Flex and Metal (cuda scripted), and how far they are from f32, so that the `half` and
`mixed` blocks get a tolerance and a plan.

## Acceptance
1. A spike in `spikes/half/` (a non-default workspace member, as `spikes/linalg`), never
   built by CI, that runs on Flex, Metal and cuda (features), for f16 and bf16:
   - op probes, each against the same op in f32 on the same inputs: matmul, `rfft` /
     `irfft`, `cfft` (the forward complex FFT the crate's `icfft_full_spectrum` builds on),
     the crate's `SpectralConv` forward, and one backward (autodiff) through them;
   - the FNO (`FNO<4>`, 2D, the Poisson shape at a small s) forward with f32's weights cast,
     against f32;
   - one training step (loss, backward, one optimiser step: plain SGD, linear in the
     gradient, after the review: Adam's first step is close to lr·sign(g)) against f32's;
   - 2.0.0's `mixed` in the spectral layer emulated (rfft in f32, the contraction and
     irfft in half) against f32;
   each recorded as works / panics (message) / wrong, with the D3 error
   max |a − e| / max |e|.
2. `spikes/half/REPORT.md`: the tables for Flex and Metal on this Mac (M2 Pro), the verdict,
   and the tolerance the blocks will be held to; the cuda column pending.
3. `spikes/half/vm.sh`: the cuda run, ready for the orchestrator.
4. If half precision works on the Mac: "After the spike" below filled in (the plan of the
   blocks and the trainer option, its tests and tolerance, the split into sub-tasks).
5. Constraint 1: nothing in `src/` changes; the spike is outside the default build.

## What 2.0.0 does (read from its source, 2026-12-07)
- `SpectralConv.forward`: `half`: `x.half()` before `rfftn` (the FFT itself in half;
  cuFFT, power-of-two sizes only); `mixed`: `rfftn` in full precision, then
  `x.chalf()`. Both: the output spectrum `chalf`, the contraction by
  `einsum_complexhalf` (view-as-real, `.half()`, real einsum, recombined), `irfftn` in half;
  the bias added after (f32 + half promotes to f32). `FNO(..., stabilizer="tanh")` is
  documented as helping `mixed`.
- `Trainer(mixed_precision=True)`: the forward and the loss under
  `torch.autocast(device_type)` (fp16 on cuda, bf16 on the CPU), no `GradScaler`; the
  backward and the optimiser outside autocast, master weights f32.

## Read first
- Burn: `burn-tensor-0.23.0-pre.2/src/tensor/api/cast.rs` (`Tensor::cast(FloatDType)`),
  `burn-tensor .../device.rs` (`Device::configure`, once per process),
  `burn-flex .../ops/fft.rs` (`rfft_f16`, `rfft_bf16`: upcast to f32 internally),
  `burn-signal .../backends/cubecl.rs`.
- Crate: `layers/spectral_convolution/mod.rs` (`forward_to`: `Tensor::zeros` in the
  device's default dtype), `utils/fft.rs`, `models/fno/mod.rs`, `spikes/linalg/`.

## Changes
- `spikes/half/` (`Cargo.toml`, `src/main.rs`, `REPORT.md`, `vm.sh`); root `Cargo.toml`'s
  workspace `members` gains `spikes/half`; `Cargo.lock` gains its package entry.
- `tools/parity/probe_precision.py`: 2.0.0's own `half`, `mixed` and autocast against its
  f32 on cuda (torch runs them nowhere else), run by `vm.sh` with `tools/parity/train`'s
  environment; no fixture, no dependency change.
- `CLAUDE.md` "Layout" (`spikes/`) names it.
- No change in `src/`, `tests/`, `examples/`, conventions, dependencies or the Burn pin.

## Tests that prove it
A spike: the probes are the measurement, each against f32 on the same inputs. The f32 path
against itself (the spike's harness with F32 as the "half" dtype) must give error 0, the
check that the harness compares what it means to.

## Checks
- `cargo fmt -- --check`; `cargo clippy -p half-spike --all-targets -- -D warnings`
  (flex, and `--features metal`).
- `cargo run -p half-spike --release` and `--features metal`, every dtype; output in the
  report.
- Constraint 1: root `cargo build` unchanged (the member is non-default); `cargo test`
  and `cargo clippy --all-targets -- -D warnings` on the root as usual (`/verify`).
- `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7e` for every command.

## VM runs
One run, about 5 minutes with the build: the spike on cuda (f16, bf16), on the
orchestrator's go (see `spikes/half/vm.sh` and "Pending runs"). It decides the cuda column
of the report and whether the cuda half path is usable for CM1.8-style training.

## Constraints and risks
- Constraint 1: no `src/` change; nothing existing can move.
- Risk: Burn may reject mixed-dtype operands (a tensor created by `zeros` in f32 meeting an
  f16 one) or panic in an op without an f16 kernel; each is a finding, caught per probe.
- Risk: `Device::configure` works once per process. The op probes cast tensors and
  parameters on an f32 device (as the blocks would); the whole-model probes run in a child
  process whose device is configured to half (every tensor the crate creates then follows
  it), against the f32 parent's reference. There every tensor meant to stay f32 must be
  created with explicit `(&device, DType::F32)` options: `from_data` and `zeros` take the
  device's default otherwise (the reviews' B1, fixed, guarded by an assert).

## Pending runs
None: the run below finished 2026-12-08 (`vm.sh` at `23e81f7`, GPU 0 of the A100s; the log
in `spikes/half/REPORT.md`'s cuda section). As planned, run by the orchestrator at the
author's go (no session here ssh-es):

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cm1-7e origin/operators/cm1-7e
tmux new -d -s cm1-7e "env -i HOME=$HOME USER=$USER PATH=/usr/local/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES=N bash ~/sciml-rs-wt/cm1-7e/spikes/half/vm.sh 2>&1 \
  | tee ~/sciml-rs/logs/cm1-7e.log"
```

`N` the free GPU. About 5 minutes (the build first; the probes take seconds; `uv sync
--locked` of `tools/parity/train` if its environment is not there yet). `vm.sh` sources
`~/sciml-gpu.sh`, sets `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7e`, runs the Rust spike
with `--no-default-features --features cuda`, then `tools/parity/probe_precision.py`
(2.0.0's own `half`, `mixed` and autocast against its f32, which torch runs only on cuda).
It decides the report's cuda column (expected: Burn's cuda FFTs in half panic as Metal's,
the same cubecl kernel) and 2.0.0's own half error, the yardstick of the tolerance below.
First attempt 2026-12-07 failed at the build: `.cargo/config.toml` links with
`-fuse-ld=lld` on aarch64 Linux and `env -i`'s PATH has no `ld.lld`. `vm.sh` now appends
the login shell's PATH, then `/usr/lib/llvm-*/bin`, and stops with a message if `ld.lld`
is still missing. To rerun in the existing worktree: `git -C ~/sciml-rs-wt/cm1-7e fetch
origin && git -C ~/sciml-rs-wt/cm1-7e checkout --detach origin/operators/cm1-7e`, then the
`tmux` line above. No run directories; the worktree is removed afterwards (`git -C ~/sciml-rs worktree remove
~/sciml-rs-wt/cm1-7e`). The log's two tables go into `spikes/half/REPORT.md`'s cuda
section.

## Result of the spike (Mac 2026-12-07, cuda 2026-12-08)
`spikes/half/REPORT.md`. Half precision works on Flex and Metal for what 2.0.0's two block
modes need, with the FFTs in f32: Burn's GPU FFT kernels take f32 and f64 only (half
panics on Metal; cuda shares the kernel), Flex takes half but computes in f32; matmul,
elementwise ops and autodiff through `cast` work in f16 and bf16 on both. The crate's FNO
cannot run in half today: `SpectralConv::forward_to`'s output spectrum is created in the
device's default dtype. In f16, 11 of the FNO's 30 parameters' gradients are at least
50 % wrong (spectral weights 100 %: the cotangents into the layers underflow); a static
loss scale 2^10 recovers every one (worst 2.2e-2) and one autocast SGD step's update goes
from 1.0e-2 to 1.1e-3 of f32's; bf16 needs no scale (none ≥ 50 % wrong, 4.6e-3).
2.0.0's `mixed` FNO is 2–3e-5 from its f32 on MPS (only the spectral path half); its CPU
autocast (bf16) 7.6e-3 / 9.8e-3, the crate's whole-model bf16 2.1e-2 / 2.6e-2.
cuda (2026-12-08) reproduces Metal row for row: half FFTs panic, the cast FNO hits
`DTypeMismatch`, the 1D layer with f32 FFTs and an f16 contraction is 4.0e-4 forward,
5.9e-4 gradients; the FFT panics do not poison the device (later probes run). 2.0.0 on
cuda: whole FNO `half` / `mixed` 3–5e-5 from its f32, 1D layer 9.8e-4 / 6.1e-4, fp16
autocast forward 1.3–1.4e-3, one autocast SGD step's loss decrease 3.0e-4. The signed-off
≤ 2e-3 holds the layer with room (two half layers differ by ≤ ~1.4e-3).

## After the spike: the plan of the blocks and the trainer option
Split (question 2, signed off 2026-12-07): this task closes with the spike and its cuda column; two new
tasks follow it.

**CM1.7g `fno_block_precision` (`half`, `mixed`).** *Done when:* the FNO's `half` and
`mixed` blocks match 2.0.0 fixtures (1D layer, 2D FNO; generated on cuda) within D3's
metric ≤ 2e-3 in f16 on Flex (and metal where it runs), and `fno_bit_identity`'s dumps
equal `main`'s. *Needs:* CM1.7e. *Machines:* the VM (the fixtures: torch runs neither
mode on the CPU).
- `FNOConfig::fno_block_precision: Option<BlockPrecision>` (`Half`, `Mixed`; `None` today's
  full precision, as 2.0.0's `"full"`), passed to each layer's `SpectralConv`
  (`with_precision`, a constant field like `separable`). f16 only, as 2.0.0 (question 4).
- `SpectralConv::forward_to`, when set: `Half`: the input rounded to f16, the transform in
  f32 (`fft_ctensor`), the spectrum rounded to f16; `Mixed`: the transform in f32, the
  spectrum rounded to f16. Then the weights cast to f16 and the contraction in f16; the
  output spectrum created in the spectrum's dtype (`Tensor::zeros(shape, (&device,
  dtype))`: the same zeros in f32); the inverse in f32 on the f16 spectrum, its output
  rounded to f16 (2.0.0's half irfft), then cast to f32 where the bias (`conv_bias`) and
  the skip join (2.0.0's promotion). The weights stay f32 (master); autodiff reaches them
  through the casts (the spike's 1D gradients, Flex and Metal).
- Fixtures: `tools/parity/generate_precision.py` (2.0.0 `SpectralConv` 1D and `FNO` 2D,
  `half` and `mixed`, f32 weights), run on the VM; `.npz` under `tests/fixtures/parity/`
  (D8 sizes); `tests/parity_precision.rs` through the existing harness (`load_into`).
- Tests: parity within 2e-3 (f16); `None` bit for bit as today (the dumps); the spectrum's
  zeros in f32 bit for bit (the dumps cover it); a backward through a `half` block gives
  f32 gradients for every weight; metal where the f32 FFTs run (the spike's evidence).
- Constraint 1: the only change on today's path is the zeros' creation options, same
  values in f32.

**CM1.7h `Trainer(mixed_precision=True)`.** *Done when:* a training run with
`TrainingConfig::mixed_precision` trains (tiny 2D dataset), its per-epoch losses within a
tolerance of the same run in f32 set from a measured spread, the default unchanged bit for
bit; and the cuda timing of one Poisson epoch, f32 against mixed, recorded. *Needs:*
CM1.7g. *Machines:* the VM (cuda timing).
- Burn has no autocast. Per step: the parameters cast to f16 (tracked: gradients reach
  the f32 master weights through `cast`), the input cast to f16, the forward in f16, the
  output cast to f32 for the loss, the backward and the optimiser in f32. Needs every
  tensor the forward creates to follow the input's dtype (CM1.7g's zeros; `resample`'s
  zeros; the grid already does) and the spectral layer's FFTs in f32 around f16 whenever
  its input is f16 (the GPU kernels).
- `loss_scale: Option<f64>` (question 3): `None` 2.0.0's (no `GradScaler`), a static scale
  if set.
- Tests: the default path bit for bit (the trainer tests unedited, the dumps); a run
  trains, losses within the tolerance of f32's; the panics. The `Operator` hook, if one is
  needed, `None` by default as CM1.7f's.

## Open questions (all signed off 2026-12-07)
1. **Tolerance.** The blocks against 2.0.0's fixtures within D3's metric ≤ 2e-3 in f16
   for the layer alone; for the whole FNO ≤ 2e-3 too, or tighter (≤ 2e-4) since 2.0.0's
   `mixed` FNO is only 2–3e-5 from its f32 (MPS; the cuda run will say); D3's 1e-5
   unchanged for everything in f32 (`spikes/half/REPORT.md`, "Tolerance"). Sign off, or
   another value?
   *Signed off 2026-12-07 (the author, via the orchestrator): ≤ 2e-3 for the layer and
   ≤ 2e-3 for the whole FNO (f16 against 2.0.0, D3's metric), tightened later if the VM
   fixtures show it can be.*
2. **Split.** CM1.7e closes with the spike (and its cuda column); CM1.7g (the blocks,
   with a VM step for the fixtures) and CM1.7h (the trainer option, with a VM timing)
   follow, as above. Approve?
   *Signed off 2026-12-07: split approved: CM1.7e the spike only; CM1.7g
   `fno_block_precision` (VM fixtures); CM1.7h `Trainer(mixed_precision)` (VM timing);
   both added to the roadmap.*
3. **Loss scaling in CM1.7h.** 2.0.0 has none. In the spike's f16 autocast 11 of 30
   parameters' gradients are at least 50 % wrong without one (spectral weights 100 %);
   with a static 2^10 none are (worst 2.2e-2), and one SGD step's update goes from 1.0e-2
   to 1.1e-3 of f32's (bf16: none wrong, 4.6e-3, no scale needed). Recommended: an
   option, `None` (2.0.0's) by default. Or none at all, or a dynamic scaler as torch's
   `GradScaler`?
   *Signed off 2026-12-07: an optional static loss scale, `None` by default; a dynamic
   scaler later if needed.*
4. **bf16.** 2.0.0's blocks are fp16 only (its CPU autocast is bf16). Recommended: f16
   only now; bf16 a later option if a run needs it.
   *Signed off 2026-12-07: f16 now, bf16 later.*
5. **2.0.0's `half` on GPUs.** Burn's GPU FFTs cannot take half, so the crate's `half`
   matches 2.0.0's arithmetic (input and spectrum rounded to f16 around an f32 FFT), not
   cuFFT's half kernel; the fixture tolerance absorbs the difference. Accept?
   *Signed off 2026-12-07: accepted; our `half` is f16 rounding around an f32 FFT, the
   gap to cuFFT's half covered by question 1's tolerance.*
