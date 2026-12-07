# Library CM1.7e: Burn's f16 and bf16 for the FNO (spike)

Spike for `docs/operators/tasks/CM1.7e.md`. Burn `=0.23.0-pre.2`; release builds; Flex and
Metal on the author's M2 Pro Mac (2026-12-07); cuda pending (`vm.sh`). Not part of
`sciml-rs`: a non-default workspace member, never built by CI.

## What is measured (`src/main.rs`)

Every probe runs the same computation in f32 and in the half dtype on the same inputs and
weights, and reports D3's error max |a − e| / max |e| against f32 (a panic is a finding).
F32 as the "half" dtype is the harness's control: every error must be 0 (the 1D blocks'
~2e-7 is the written-out layer against the crate's `SpectralConv`, f32 rounding).

1. **Operations, cast on an f32 device** (`Tensor::cast` of inputs and parameters, as a
   precision option of the blocks would do): matmul; `rfft`, `irfft`, `cfft` at n = 64 and
   n = 65 (Bluestein); the crate's `SpectralConv` (2D) and `FNO` forward with their
   parameters cast.
2. **2.0.0's spectral layer in 1D, written out** (8 → 8 channels, 16 modes, n = 64), the
   weights f32 and cast inside (autocast's master weights), in three variants: 2.0.0's
   `half` (rfft, contraction and irfft in half), its `mixed` (rfft in f32, the rest in
   half), and both FFTs in f32 with only the contraction in half. Forward against the
   crate's f32 `SpectralConv` with the same weights; the weights' gradients of Σ out²
   against the same layer in f32.
3. **The whole FNO in half**, in a child process whose device's default float dtype is
   configured to the half one (`Device::configure`, once per process), so the tensors the
   crate creates are in it too: `FNO<4>` (16 channels, 4 layers, 8 × 8 modes) forward at
   32² and 64², every gradient of the MSE loss, and one Adam step (lr 1e-3) in three
   arms: all half (weights and Adam's moments in half), autocast (half forward and
   backward, the gradients applied in f32 to f32 master weights, as 2.0.0's
   `Trainer(mixed_precision=True)`, which has no `GradScaler`), and autocast with a
   static loss scale 2^10. A step is scored by its loss decrease, both losses evaluated in
   f32 by the parent, against f32's own step: |Δ − Δ_f32| / |Δ_f32|.

One seed, random normal data and targets: the errors are orders of magnitude, not
statistics (between edits of the harness, with other draws, the same rows moved by up to 2×).

## Results

### Summary

| | Flex (CPU) | Metal | cuda |
|---|---|---|---|
| matmul f16 / bf16 | 1.9e-3 / 2.9e-3 | 5.4e-4 / 2.7e-3 | pending |
| `rfft`, `irfft`, `cfft` in f16 / bf16 | work (≤ 1.1e-3 / ≤ 8.3e-3; computed in f32 inside, Burn's `rfft_f16`) | **panic** ("an error happened during execution": the cubecl FFT kernels take F32 and F64 only, `burn-cubecl/src/kernel/fft/base.rs:39`) | pending (same cubecl kernels: expected to panic) |
| crate `SpectralConv` / `FNO` with cast parameters | **panic**: dtype mismatch | **panic**: `DTypeMismatch` | pending |
| 1D layer, 2.0.0 `half` / `mixed`, f16 | 7.7e-4 / 6.1e-4 fwd, 9.2e-4 grads | panic (FFTs in half) | pending |
| 1D layer, FFTs f32 + contraction half, f16 | 5.5e-4 fwd, 9.2e-4 grads | **4.2e-4 fwd, 5.8e-4 grads** | pending |
| 1D layer, FFTs f32 + contraction half, bf16 | 3.4e-3 fwd, 5.0e-3 grads | 3.4e-3 fwd, 4.5e-3 grads | pending |
| whole FNO in f16: forward 32² / 64² | 4.3e-3 / 4.7e-3 | panic (FFTs in half) | pending |
| whole FNO in bf16: forward 32² / 64² | 2.1e-2 / 2.6e-2 | panic | pending |
| whole FNO f16: every gradient / worst parameter | 1.0e-2 / 1.0 (a spectral weight) | panic | pending |
| one Adam step f16: all half / autocast / autocast + 2^10 | 2.2e3 (diverges) / 1.9e-2 / 1.1e-3 | panic | pending |
| one Adam step bf16: all half / autocast / autocast + 2^10 | 2.4e-2 / 1.1e-2 / 1.1e-2 | panic | pending |

2.0.0 itself (torch 2.9.0, `tools/parity/probe_precision.py`): on the CPU neither `half`
nor `mixed` runs ("Unsupported dtype Half"; irfft of ComplexHalf); on MPS `half` and
autocast fail the same way and `mixed` runs: its FNO forward is 2.8e-5 (32²) and 2.0e-5
(64²) from its f32, its 1D `SpectralConv` `mixed` 4.8e-4. cuda pending.

### Findings

1. **Half arithmetic works on both Mac backends**: matmul and the elementwise ops in f16
   and bf16 on Flex and Metal, and autodiff through `cast` (the 1D layer's f32 master
   weights get their gradients through the half contraction on both).
2. **Burn's GPU FFTs are f32/f64 only.** On Metal (and, by the same cubecl kernel, cuda)
   `rfft`/`irfft` of an f16 or bf16 tensor fails at execution. Flex accepts them but
   computes in f32 and rounds. So 2.0.0's `half` (an FFT in half: cuFFT, cuda only, powers
   of two) cannot be reproduced on Burn's GPU backends; its arithmetic can be emulated by
   rounding to half around an f32 FFT, which is what Flex does anyway.
3. **The crate's FNO cannot run in half as it stands**: `SpectralConv::forward_to` creates
   its output spectrum with `Tensor::zeros(shape, &device)`, in the device's default float
   dtype, and a half spectrum assigned into it panics. Creating it in the spectrum's dtype
   (`(&device, dtype)` creation options) is the one change the blocks need there; for f32
   it creates the same zeros, so FNO outputs stay bit for bit (to be shown by
   `fno_bit_identity`). `FNO::grid_cl` already follows the input's dtype.
4. **f16 gradients underflow.** With the whole FNO in f16 the worst parameter's gradient
   (a 16 × 16 × 8 × 8 spectral weight: f32 max |g| 9.2e-4 in this draw, 1.9e-5 in an
   earlier one, against f16's smallest normal 6.1e-5) is wrong by 100 %; one autocast
   step's loss decrease is off by 2–4 %, and by 0.1 % with a static loss scale 2^10. bf16
   (f32's exponent) needs no scale but carries 8 bits: 1–2 % per step either way.
5. **Pure-half training diverges in f16** (weights and Adam's moments in f16: the loss
   rises), as expected; neither 2.0.0 mode does that (its weights stay f32).

### Verdict

Half precision works on the Mac for what 2.0.0's two block modes need, **with the FFTs
in f32**: the contraction (and on Flex the FFT's output rounding) in f16, the master
weights f32, autodiff through the casts. 2.0.0's `mixed` is reproducible on every backend
up to the irfft, which runs in f32 and is rounded to half after; its `half` is
reproducible in its arithmetic (input rounded to half, f32 FFT, spectrum rounded to half)
but not in the cuFFT half kernel itself. Whole-model half (autocast for
`Trainer(mixed_precision=True)`) runs on Flex after finding 3's change; on GPUs it needs
the FFTs wrapped the same way.

### Tolerance for the blocks against 2.0.0 (proposed, for sign-off)

The 1D layer in f16 is 4–9e-4 from f32 in the spike and 4.8e-4 in 2.0.0's `mixed` on MPS;
two independent half computations differ by at most about their sum. Proposed: the crate's
`half` and `mixed` blocks match 2.0.0's (same weights and inputs, 2.0.0's fixture from
cuda) within **D3's metric ≤ 2e-3**, the layer alone and the whole FNO, in f16; f32 parity
of everything else unchanged (D3, 1e-5). bf16 is not a 2.0.0 block mode (its CPU autocast
is bf16, but its blocks are fp16): if offered, against the crate's own f32 within 1e-2
(layer) and 5e-2 (FNO). The training option is held to a training curve, not a fixture.

## Raw output

### Flex (`cargo run -p half-spike --release`)

```
device: Device<Flex(Cpu)>

Operations, inputs and parameters cast on an f32 device:

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| matmul 64×96·96×48 | F32 | 0.00e0 | F32 |
| rfft n=64 | F32 | 0.00e0 | F32 |
| irfft n=64 | F32 | 0.00e0 | F32 |
| cfft n=64 | F32 | 0.00e0 | F32 |
| rfft n=65 | F32 | 0.00e0 | F32 |
| irfft n=65 | F32 | 0.00e0 | F32 |
| cfft n=65 | F32 | 0.00e0 | F32 |
| SpectralConv 2D 8→8, modes 6×6, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²) | F32 | 0.00e0 | F32 |
| FNO 2D forward at 64² (n=65: s=64) | F32 | 0.00e0 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D forward | F32 | 1.69e-7 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | F32 | 1.69e-7 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| FFTs f32, contraction half: SpectralConv 1D forward | F32 | 1.69e-7 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| matmul 64×96·96×48 | F16 | 1.94e-3 | F16 |
| rfft n=64 | F16 | 4.34e-4 | F16 |
| irfft n=64 | F16 | 3.81e-4 | F16 |
| cfft n=64 | F16 | 6.18e-4 | F16 |
| rfft n=65 | F16 | 8.12e-4 | F16 |
| irfft n=65 | F16 | 7.42e-4 | F16 |
| cfft n=65 | F16 | 1.08e-3 | F16 |
| SpectralConv 2D 8→8, modes 6×6, 32² | F16 | panic: storage: dtype mismatch (expected F16, got F32) | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²) | F16 | panic: storage: dtype mismatch (expected F16, got F32) | – |
| FNO 2D forward at 64² (n=65: s=64) | F16 | panic: storage: dtype mismatch (expected F16, got F32) | – |
| 2.0.0 `half` (all half): SpectralConv 1D forward | F16 | 7.70e-4 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | F16 | 9.22e-4 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | F16 | 6.14e-4 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | F16 | 9.22e-4 | F32 |
| FFTs f32, contraction half: SpectralConv 1D forward | F16 | 5.50e-4 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | F16 | 9.22e-4 | F32 |
| matmul 64×96·96×48 | BF16 | 2.93e-3 | BF16 |
| rfft n=64 | BF16 | 3.21e-3 | BF16 |
| irfft n=64 | BF16 | 3.28e-3 | BF16 |
| cfft n=64 | BF16 | 4.03e-3 | BF16 |
| rfft n=65 | BF16 | 4.99e-3 | BF16 |
| irfft n=65 | BF16 | 7.05e-3 | BF16 |
| cfft n=65 | BF16 | 8.27e-3 | BF16 |
| SpectralConv 2D 8→8, modes 6×6, 32² | BF16 | panic: storage: dtype mismatch (expected BF16, got F32) | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²) | BF16 | panic: storage: dtype mismatch (expected BF16, got F32) | – |
| FNO 2D forward at 64² (n=65: s=64) | BF16 | panic: storage: dtype mismatch (expected BF16, got F32) | – |
| 2.0.0 `half` (all half): SpectralConv 1D forward | BF16 | 4.58e-3 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | BF16 | 5.54e-3 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | BF16 | 4.11e-3 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | BF16 | 4.96e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D forward | BF16 | 3.37e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | BF16 | 4.96e-3 | F32 |

The whole FNO on a device whose default float dtype is the half one
(f32's one-step loss decrease: 2.657e-3 from 0.9892; a "runs" row's
value is the count of non-finite parameters after the step):

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| FNO 2D forward, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward, 64² | F32 | 0.00e0 | F32 |
| FNO backward: every gradient | F32 | 0.00e0 | F32 |
| FNO backward: worst parameter | F32 | 0.00e0 | F32 |
| (its index 0 of 30, 48 values, f32 max abs gradient 3.0e-4) | F32 | – | – |
| one Adam step, all half (weights and moments half): runs | F32 | 0.00e0 | F32 |
| one Adam step, autocast (half fwd/bwd, f32 master): runs | F32 | 0.00e0 | F32 |
| one Adam step, autocast, loss scale 2^10: runs | F32 | 0.00e0 | F32 |
| one Adam step, all half (weights and moments half): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one Adam step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one Adam step, autocast, loss scale 2^10: loss decrease (f32 eval) | f32 | 0.00e0 | – |
| FNO 2D forward, 32² | F16 | 4.28e-3 | F16 |
| FNO 2D forward, 64² | F16 | 4.74e-3 | F16 |
| FNO backward: every gradient | F16 | 1.03e-2 | F16 |
| FNO backward: worst parameter | F16 | 1.00e0 | F16 |
| (its index 2 of 30, 16384 values, f32 max abs gradient 9.2e-4) | F16 | – | – |
| one Adam step, all half (weights and moments half): runs | F16 | 0.00e0 | F16 |
| one Adam step, autocast (half fwd/bwd, f32 master): runs | F16 | 0.00e0 | F32 |
| one Adam step, autocast, loss scale 2^10: runs | F16 | 0.00e0 | F32 |
| one Adam step, all half (weights and moments half): loss decrease (f32 eval) | f16 | 2.24e3 | – |
| one Adam step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f16 | 1.92e-2 | – |
| one Adam step, autocast, loss scale 2^10: loss decrease (f32 eval) | f16 | 1.12e-3 | – |
| FNO 2D forward, 32² | BF16 | 2.13e-2 | BF16 |
| FNO 2D forward, 64² | BF16 | 2.60e-2 | BF16 |
| FNO backward: every gradient | BF16 | 4.62e-3 | BF16 |
| FNO backward: worst parameter | BF16 | 8.47e-2 | BF16 |
| (its index 7 of 30, 16384 values, f32 max abs gradient 2.7e-5) | BF16 | – | – |
| one Adam step, all half (weights and moments half): runs | BF16 | 0.00e0 | BF16 |
| one Adam step, autocast (half fwd/bwd, f32 master): runs | BF16 | 0.00e0 | F32 |
| one Adam step, autocast, loss scale 2^10: runs | BF16 | 0.00e0 | F32 |
| one Adam step, all half (weights and moments half): loss decrease (f32 eval) | bf16 | 2.40e-2 | – |
| one Adam step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | bf16 | 1.14e-2 | – |
| one Adam step, autocast, loss scale 2^10: loss decrease (f32 eval) | bf16 | 1.14e-2 | – |
```

### Metal (`cargo run -p half-spike --release --features metal`)

```
device: Device<Cube(Metal(DefaultDevice))>

Operations, inputs and parameters cast on an f32 device:

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| matmul 64×96·96×48 | F32 | 0.00e0 | F32 |
| rfft n=64 | F32 | 0.00e0 | F32 |
| irfft n=64 | F32 | 0.00e0 | F32 |
| cfft n=64 | F32 | 0.00e0 | F32 |
| rfft n=65 | F32 | 0.00e0 | F32 |
| irfft n=65 | F32 | 0.00e0 | F32 |
| cfft n=65 | F32 | 1.88e-7 | F32 |
| SpectralConv 2D 8→8, modes 6×6, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²) | F32 | 0.00e0 | F32 |
| FNO 2D forward at 64² (n=65: s=64) | F32 | 0.00e0 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D forward | F32 | 1.96e-7 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | F32 | 1.96e-7 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| FFTs f32, contraction half: SpectralConv 1D forward | F32 | 1.96e-7 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| matmul 64×96·96×48 | F16 | 5.39e-4 | F16 |
| rfft n=64 | F16 | panic: Error while reading data: An error happened during execution | – |
| irfft n=64 | F16 | panic: Error while reading data: An error happened during execution | – |
| cfft n=64 | F16 | panic: Error while reading data: An error happened during execution | – |
| rfft n=65 | F16 | panic: Error while reading data: An error happened during execution | – |
| irfft n=65 | F16 | panic: Error while reading data: An error happened during execution | – |
| cfft n=65 | F16 | panic: Error while reading data: An error happened during execution | – |
| SpectralConv 2D 8→8, modes 6×6, 32² | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²) | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward at 64² (n=65: s=64) | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| 2.0.0 `half` (all half): SpectralConv 1D forward | F16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | F16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | F16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | F16 | panic: Error while reading data: An error happened during execution | – |
| FFTs f32, contraction half: SpectralConv 1D forward | F16 | 4.20e-4 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | F16 | 5.84e-4 | F32 |
| matmul 64×96·96×48 | BF16 | 2.65e-3 | BF16 |
| rfft n=64 | BF16 | panic: Error while reading data: An error happened during execution | – |
| irfft n=64 | BF16 | panic: Error while reading data: An error happened during execution | – |
| cfft n=64 | BF16 | panic: Error while reading data: An error happened during execution | – |
| rfft n=65 | BF16 | panic: Error while reading data: An error happened during execution | – |
| irfft n=65 | BF16 | panic: Error while reading data: An error happened during execution | – |
| cfft n=65 | BF16 | panic: Error while reading data: An error happened during execution | – |
| SpectralConv 2D 8→8, modes 6×6, 32² | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²) | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward at 64² (n=65: s=64) | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| 2.0.0 `half` (all half): SpectralConv 1D forward | BF16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | BF16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | BF16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | BF16 | panic: Error while reading data: An error happened during execution | – |
| FFTs f32, contraction half: SpectralConv 1D forward | BF16 | 3.38e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | BF16 | 4.50e-3 | F32 |

The whole FNO on a device whose default float dtype is the half one
(f32's one-step loss decrease: 3.421e-4 from 1.0062; a "runs" row's
value is the count of non-finite parameters after the step):

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| FNO 2D forward, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward, 64² | F32 | 0.00e0 | F32 |
| FNO backward: every gradient | F32 | 0.00e0 | F32 |
| FNO backward: worst parameter | F32 | 0.00e0 | F32 |
| (its index 0 of 30, 48 values, f32 max abs gradient 1.2e-4) | F32 | – | – |
| one Adam step, all half (weights and moments half): runs | F32 | 0.00e0 | F32 |
| one Adam step, autocast (half fwd/bwd, f32 master): runs | F32 | 0.00e0 | F32 |
| one Adam step, autocast, loss scale 2^10: runs | F32 | 0.00e0 | F32 |
| one Adam step, all half (weights and moments half): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one Adam step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one Adam step, autocast, loss scale 2^10: loss decrease (f32 eval) | f32 | 0.00e0 | – |
| FNO 2D forward, 32² | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO 2D forward, 64² | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO backward: every gradient | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO backward: worst parameter | F16 | panic: Error while reading data: An error happened during execution | – |
| one Adam step, all half (weights and moments half): runs | F16 | panic: Error while reading data: An error happened during execution | – |
| one Adam step, autocast (half fwd/bwd, f32 master): runs | F16 | panic: Error while reading data: An error happened during execution | – |
| one Adam step, autocast, loss scale 2^10: runs | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO 2D forward, 32² | BF16 | panic: Error while reading data: An error happened during execution | – |
| FNO 2D forward, 64² | BF16 | panic: Error while reading data: An error happened during execution | – |
| FNO backward: every gradient | BF16 | panic: Error while reading data: An error happened during execution | – |
| FNO backward: worst parameter | BF16 | panic: Error while reading data: An error happened during execution | – |
| one Adam step, all half (weights and moments half): runs | BF16 | panic: Error while reading data: An error happened during execution | – |
| one Adam step, autocast (half fwd/bwd, f32 master): runs | BF16 | panic: Error while reading data: An error happened during execution | – |
| one Adam step, autocast, loss scale 2^10: runs | BF16 | panic: Error while reading data: An error happened during execution | – |
```

### cuda (`vm.sh`)

Pending: the orchestrator runs `vm.sh` on the VM at the author's go.
