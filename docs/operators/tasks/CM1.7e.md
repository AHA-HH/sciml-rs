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
   - one training step (loss, backward, one Adam step) against f32's;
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
- Risk: `Device::configure` works once per process, so the spike casts tensors and
  parameters explicitly on an f32 device (as the blocks would) rather than configuring the
  device to half.

## Pending runs
(filled in step 6)

## After the spike
(filled when the report is in)

## Open questions
(none yet)
