# Library CM1.7e: Burn's f16 and bf16 for the FNO (spike)

Spike for `docs/operators/tasks/CM1.7e.md`. Burn `=0.23.0-pre.2`; release builds; Flex and
Metal on the author's M2 Pro Mac (2026-12-07); cuda on the VM's A100 80GB (2026-12-08,
`vm.sh` at `23e81f7`, GPU 0). Not part of
`sciml-rs`: a non-default workspace member, never built by CI. 2.0.0's side:
`tools/parity/probe_precision.py` (torch 2.9.0; 2.9.0+cu128 on cuda).

## What is measured (`src/main.rs`)

Every probe runs the same computation in f32 and in the half dtype on the same inputs and
weights, and reports D3's error max |a − e| / max |e| against f32 (a panic is a finding).
F32 as the "half" dtype is the harness's control. Its rows are 0, except: the 1D blocks'
~2e-7 (the written-out layer against the crate's `SpectralConv`, f32 rounding); Metal's
`cfft n=65` at 1.9e-7 and cuda's at 1.3e-7 (the same op twice on a GPU is not bit for bit,
a different kernel path or fusion between the two calls); cuda's whole-FNO gradients at
5.6e-8 (the same); and the SGD rows' 1.9e-6 (Flex) and 7.5e-6 (Metal and cuda),
θ₁ − θ₀ formed from f32 weights against the exact −lr·g.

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
   32² and 64², every gradient of the MSE loss (and per parameter: how many are at least
   50 % wrong, and the worst), and one plain
   SGD step (lr 0.1) in three arms: all half (the weights in half), autocast (half forward
   and backward, the gradients applied in f32 to f32 master weights, as 2.0.0's
   `Trainer(mixed_precision=True)`, which has no `GradScaler`), and autocast with a static
   loss scale 2^10. SGD because its step is linear in the gradient (Adam's first step is
   close to lr·sign(g) and hides the gradient's error). Each step is scored twice: its
   θ₁ − θ₀ (from the arm's own θ₀) against f32's −lr·g, with the per-parameter count of its
   gradients, and its loss decrease, both losses evaluated in f32 by the
   parent, against f32's own step: |Δ − Δ_f32| / |Δ_f32|. The child asserts that the
   autocast arms' master weights equal f32's.

One seed, random normal data and targets: the errors are orders of magnitude, not
statistics (another draw moved the same rows by up to 2×).

## Results

### Summary

| | Flex (CPU) | Metal | cuda |
|---|---|---|---|
| matmul f16 / bf16 | 1.9e-3 / 2.9e-3 | 5.4e-4 / 2.7e-3 | 5.4e-4 / 2.7e-3 |
| `rfft`, `irfft`, `cfft` in f16 / bf16 | work (≤ 1.1e-3 / ≤ 8.3e-3; computed in f32 inside, Burn's `rfft_f16`) | **panic** ("an error happened during execution": the cubecl FFT kernels take F32 and F64 only, `burn-cubecl/src/kernel/fft/base.rs:42`) | **panic**, as Metal ("Unsupported type F16" / "BF16" at `base.rs:42`) |
| crate `SpectralConv` / `FNO` with cast parameters | **panic**: dtype mismatch | **panic**: `DTypeMismatch` | **panic**: `DTypeMismatch` |
| 1D layer, 2.0.0 `half` / `mixed`, f16 | 7.7e-4 / 6.1e-4 fwd, 9.2e-4 grads | panic (FFTs in half) | panic (FFTs in half; `mixed`'s irfft) |
| 1D layer, FFTs f32 + contraction half, f16 | 5.5e-4 fwd, 9.2e-4 grads | **4.2e-4 fwd, 5.8e-4 grads** | **4.0e-4 fwd, 5.9e-4 grads** |
| 1D layer, FFTs f32 + contraction half, bf16 | 3.4e-3 fwd, 5.0e-3 grads | 3.4e-3 fwd, 4.5e-3 grads | 3.6e-3 fwd, 4.5e-3 grads |
| whole FNO in f16: forward 32² / 64² | 4.3e-3 / 4.7e-3 | panic (FFTs in half) | panic (FFTs in half) |
| whole FNO in bf16: forward 32² / 64² | 2.1e-2 / 2.6e-2 | panic | panic (FFTs in half) |
| whole FNO f16: every gradient / worst parameter / parameters ≥ 50 % wrong | 1.0e-2 / 1.0 (a spectral weight) / 11 of 30 | panic | panic (FFTs in half) |
| whole FNO bf16: every gradient / worst parameter / parameters ≥ 50 % wrong | 4.6e-3 / 8.5e-2 / 0 | panic | panic (FFTs in half) |
| f16 autocast + 2^10: worst parameter / parameters ≥ 50 % wrong | 2.2e-2 / 0 | panic | panic (FFTs in half) |
| one SGD step f16, θ₁ − θ₀: all half / autocast / autocast + 2^10 | 1.0e-2 / 1.0e-2 / 1.1e-3 | panic | panic (FFTs in half) |
| one SGD step bf16, θ₁ − θ₀: all half / autocast / autocast + 2^10 | 3.6e-2 / 4.6e-3 / 4.6e-3 | panic | panic (FFTs in half) |
| one SGD step, loss decrease, f16: same arms | 1.4e-4 / 5.5e-4 / 3.4e-4 | panic | panic (FFTs in half) |
| one SGD step, loss decrease, bf16: same arms | 1.4e-2 / 8.1e-4 / 8.1e-4 | panic | panic (FFTs in half) |

2.0.0 itself (`probe_precision.py`, its own f32 as the reference):

| | CPU | MPS | cuda |
|---|---|---|---|
| FNO `half`, 32² / 64² | "Unsupported dtype Half" | "Unsupported dtype Half" | 4.2e-5 / 3.3e-5 |
| FNO `mixed`, 32² / 64² | irfft of ComplexHalf unsupported | 2.8e-5 / 2.0e-5 | 3.4e-5 / 4.5e-5 |
| 1D `SpectralConv` `half` / `mixed` | unsupported / unsupported | unsupported / 4.8e-4 | 9.8e-4 / 6.1e-4 |
| FNO under autocast, 32² / 64² | bf16: 7.6e-3 / 9.8e-3 | fp16: unsupported | fp16: 1.3e-3 / 1.4e-3 |
| one SGD step under autocast, loss decrease | bf16: 1.5e-3 | unsupported | fp16: 3.0e-4 |

### Findings

1. **Half arithmetic works on both Mac backends**: matmul and the elementwise ops in f16
   and bf16 on Flex and Metal, and autodiff through `cast` (the 1D layer's f32 master
   weights get their gradients through the half contraction on both).
2. **Burn's GPU FFTs are f32/f64 only.** On Metal and cuda (the same cubecl kernel; on
   cuda its stream thread reports "Unsupported type F16" at `base.rs:42`)
   `rfft`/`irfft` of an f16 or bf16 tensor fails at execution. Flex accepts them but
   computes in f32 and rounds. So 2.0.0's `half` (an FFT in half: cuFFT, cuda only, powers
   of two) cannot be reproduced on Burn's GPU backends; its arithmetic can be emulated by
   rounding to half around an f32 FFT, which is what Flex does anyway.
3. **The crate's FNO cannot run in half as it stands**: `SpectralConv::forward_to` creates
   its output spectrum with `Tensor::zeros(shape, &device)`, in the device's default float
   dtype, and a half spectrum assigned into it panics. Creating it in the spectrum's dtype
   (`(&device, dtype)` creation options) is the one change the blocks need there; for f32
   it creates the same zeros, so FNO outputs stay bit for bit (to be shown by
   `fno_bit_identity`). `FNO::grid_cl` already follows the input's dtype. (The same trap
   caught this spike's first version: `Tensor::from_data(data, &device)` takes the
   device's default dtype too, which rounded its "f32" master weights to half in the
   child; both reviews found it.)
4. **f16 loses whole gradients.** With the whole FNO in f16, 11 of its 30 parameters'
   gradients are at least 50 % wrong (the code review, per parameter on the same draw: 7
   of the 8 spectral weights 100 % wrong), the worst a 16 × 16 × 8 × 8 spectral weight. In
   this draw its f32 gradients are all below f16's smallest normal (max 3.4e-5 < 6.1e-5);
   in the review's earlier draw another spectral weight's f16 gradient was identically zero
   although its f32 max (9.2e-4) is a normal f16 number, so the precision is lost upstream,
   in the cotangents flowing into the layer, not only in the gradient itself. A static loss
   scale 2^10 recovers every parameter (none ≥ 50 % wrong, the worst 2.2e-2), and one
   autocast step's update goes from 1.0e-2 to 1.1e-3 of f32's (that row is scaled by the
   largest gradient, 1.3e-1, so it shows the small weights' loss only through the
   per-parameter count). bf16 (f32's exponent) needs no scale: no parameter ≥ 50 % wrong,
   the update 4.6e-3 either way, from its 8 bits.
5. **The loss decrease of one step barely tells the arms apart** (≤ 1.4e-2 everywhere,
   ≤ 8e-4 for autocast): it is dominated by the large gradients, which half keeps; the
   update and gradient rows are the discriminating ones.
6. **Whole-model half is coarser than 2.0.0's autocast**: the whole FNO in bf16 is
   2.1e-2 / 2.6e-2 from f32, 2.0.0 under CPU autocast (bf16) 7.6e-3 / 9.8e-3, since torch
   keeps some operations in f32 under autocast; 2.0.0's `mixed` (only the spectral
   contraction and irfft in half) is 2–3e-5.
7. **cuda reproduces Metal row for row.** matmul in half (5.4e-4 / 2.7e-3), every half FFT
   panics, the crate's cast `SpectralConv`/`FNO` hit `DTypeMismatch`, and the layer with
   its FFTs in f32 and the contraction in f16 is 4.0e-4 forward, 5.9e-4 gradients. The FFT
   panics do not poison the device: probes after them on the same device and process
   (the "FFTs f32" layer, bf16's matmul) run and agree with Metal, so every panic is the
   op's own. 2.0.0's own half on cuda: its whole FNO in `half` or `mixed` is 3–5e-5 from
   its f32, its 1D layer 9.8e-4 (`half`) and 6.1e-4 (`mixed`), its fp16 autocast forward
   1.3–1.4e-3.

### Verdict

Half precision works on the Mac for what 2.0.0's two block modes need, **with the FFTs
in f32**: the contraction (and on Flex the FFT's output rounding) in f16, the master
weights f32, autodiff through the casts. 2.0.0's `mixed` is reproducible on every backend
up to the irfft, which runs in f32 and is rounded to half after; its `half` is
reproducible in its arithmetic (input rounded to half, f32 FFT, spectrum rounded to half)
but not in the cuFFT half kernel itself (accepted 2026-12-07, the plan's question 5). Whole-model half (an autocast for
`Trainer(mixed_precision=True)`) runs on Flex after finding 3's change; on GPUs it needs
the FFTs wrapped the same way (cuda as Metal); f16 needs a loss scale to keep the spectral
gradients.

### Tolerance for the blocks against 2.0.0 (signed off 2026-12-07)

The 1D layer in f16 is 4–9e-4 from f32 in the spike (4.0e-4 on cuda) and 9.8e-4 / 6.1e-4 in
2.0.0's `half` / `mixed` on cuda; two independent half computations of it differ by at
most about their sum, ≤ 1.4e-3. 2.0.0's whole FNO in `half` or `mixed` is far closer to
f32 (3–5e-5 on cuda), since only the spectral path is half. Against 2.0.0's output (same
weights and inputs, 2.0.0's fixture from cuda), in f16, D3's metric:
- the layer alone (`half` and `mixed`): **≤ 2e-3**;
- the whole FNO with the blocks: **≤ 2e-3**, tightened later if CM1.7g's fixtures show the
  crate as close to 2.0.0 as 2.0.0 is to its own f32;
- everything in f32 unchanged (D3, 1e-5).

bf16 is not a 2.0.0 block mode (its CPU autocast is bf16, but its blocks are fp16): if
offered, against the crate's own f32 within 1e-2 (layer) and 5e-2 (FNO). The training
option is held to a training curve, not a fixture.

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
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | F32 | 0.00e0 | F32 |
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
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | F16 | panic: storage: dtype mismatch (expected F16, got F32) | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | F16 | panic: storage: dtype mismatch (expected F16, got F32) | – |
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
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | BF16 | panic: storage: dtype mismatch (expected BF16, got F32) | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | BF16 | panic: storage: dtype mismatch (expected BF16, got F32) | – |
| 2.0.0 `half` (all half): SpectralConv 1D forward | BF16 | 4.58e-3 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | BF16 | 5.54e-3 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | BF16 | 4.11e-3 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | BF16 | 4.96e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D forward | BF16 | 3.37e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | BF16 | 4.96e-3 | F32 |

The whole FNO on a device whose default float dtype is the half one
(f32's one-step loss decrease: 3.892e-3 from 0.9892, SGD lr 0.1):

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| FNO 2D forward, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward, 64² | F32 | 0.00e0 | F32 |
| FNO backward: every gradient; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 1.3e-1, half 1.3e-1): 0.00e0 | F32 | 0.00e0 | F32 |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 1.3e-1, half 1.3e-1): 0.00e0 | F32 | 1.91e-6 | F32 |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 1.3e-1, half 1.3e-1): 0.00e0 | F32 | 1.91e-6 | F32 |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 1.3e-1, half 1.3e-1): 0.00e0 | F32 | 1.91e-6 | F32 |
| one SGD step, all half (weights half): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one SGD step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one SGD step, autocast, loss scale 2^10: loss decrease (f32 eval) | f32 | 0.00e0 | – |
| FNO 2D forward, 32² | F16 | 4.28e-3 | F16 |
| FNO 2D forward, 64² | F16 | 4.74e-3 | F16 |
| FNO backward: every gradient; 11 of 30 parameters ≥ 50 % wrong; worst 9 (16384 values, max abs gradient f32 3.4e-5, half 4.4e-5): 1.00e0 | F16 | 1.03e-2 | F16 |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's; 11 of 30 parameters ≥ 50 % wrong; worst 9 (16384 values, max abs gradient f32 3.4e-5, half 4.4e-5): 1.00e0 | F16 | 1.03e-2 | F16 |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's; 11 of 30 parameters ≥ 50 % wrong; worst 9 (16384 values, max abs gradient f32 3.4e-5, half 4.4e-5): 1.00e0 | F16 | 1.03e-2 | F32 |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 7 (16384 values, max abs gradient f32 2.7e-5, half 2.7e-5): 2.19e-2 | F16 | 1.09e-3 | F32 |
| one SGD step, all half (weights half): loss decrease (f32 eval) | f16 | 1.38e-4 | – |
| one SGD step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f16 | 5.51e-4 | – |
| one SGD step, autocast, loss scale 2^10: loss decrease (f32 eval) | f16 | 3.37e-4 | – |
| FNO 2D forward, 32² | BF16 | 2.13e-2 | BF16 |
| FNO 2D forward, 64² | BF16 | 2.60e-2 | BF16 |
| FNO backward: every gradient; 0 of 30 parameters ≥ 50 % wrong; worst 7 (16384 values, max abs gradient f32 2.7e-5, half 2.7e-5): 8.47e-2 | BF16 | 4.62e-3 | BF16 |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 7 (16384 values, max abs gradient f32 2.7e-5, half 2.7e-5): 8.47e-2 | BF16 | 3.59e-2 | BF16 |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 7 (16384 values, max abs gradient f32 2.7e-5, half 2.7e-5): 8.47e-2 | BF16 | 4.62e-3 | F32 |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 7 (16384 values, max abs gradient f32 2.7e-5, half 2.7e-5): 8.47e-2 | BF16 | 4.62e-3 | F32 |
| one SGD step, all half (weights half): loss decrease (f32 eval) | bf16 | 1.39e-2 | – |
| one SGD step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | bf16 | 8.12e-4 | – |
| one SGD step, autocast, loss scale 2^10: loss decrease (f32 eval) | bf16 | 8.12e-4 | – |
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
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | F32 | 0.00e0 | F32 |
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
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |

thread 'DSU-64-0' (82587452) panicked at /Users/aneeshussain/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/burn-cubecl-0.23.0-pre.2/src/kernel/fft/base.rs:42:14:
Unsupported type F16
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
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
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |

thread 'DSU-64-0' (82587452) panicked at /Users/aneeshussain/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/burn-cubecl-0.23.0-pre.2/src/kernel/fft/base.rs:42:14:
Unsupported type BF16
| 2.0.0 `half` (all half): SpectralConv 1D forward | BF16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | BF16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | BF16 | panic: Error while reading data: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | BF16 | panic: Error while reading data: An error happened during execution | – |
| FFTs f32, contraction half: SpectralConv 1D forward | BF16 | 3.38e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | BF16 | 4.50e-3 | F32 |

The whole FNO on a device whose default float dtype is the half one
(f32's one-step loss decrease: 2.407e-4 from 1.0062, SGD lr 0.1):

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| FNO 2D forward, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward, 64² | F32 | 0.00e0 | F32 |
| FNO backward: every gradient; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 3.4e-2, half 3.4e-2): 0.00e0 | F32 | 0.00e0 | F32 |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 3.4e-2, half 3.4e-2): 0.00e0 | F32 | 7.54e-6 | F32 |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 3.4e-2, half 3.4e-2): 0.00e0 | F32 | 7.54e-6 | F32 |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 29 (1 values, max abs gradient f32 3.4e-2, half 3.4e-2): 0.00e0 | F32 | 7.54e-6 | F32 |
| one SGD step, all half (weights half): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one SGD step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one SGD step, autocast, loss scale 2^10: loss decrease (f32 eval) | f32 | 0.00e0 | – |
| FNO 2D forward, 32² | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO 2D forward, 64² | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO backward: every gradient | F16 | panic: Error while reading data: An error happened during execution | – |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's | F16 | panic: Error while reading data: An error happened during execution | – |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's | F16 | panic: Error while reading data: An error happened during execution | – |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's | F16 | panic: Error while reading data: An error happened during execution | – |
| FNO 2D forward, 32² | BF16 | panic: Error while reading data: An error happened during execution | – |
| FNO 2D forward, 64² | BF16 | panic: Error while reading data: An error happened during execution | – |
| FNO backward: every gradient | BF16 | panic: Error while reading data: An error happened during execution | – |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's | BF16 | panic: Error while reading data: An error happened during execution | – |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's | BF16 | panic: Error while reading data: An error happened during execution | – |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's | BF16 | panic: Error while reading data: An error happened during execution | – |
```

### 2.0.0, CPU (`DEVICE=cpu uv run --project tools/parity/train python -W ignore tools/parity/probe_precision.py`)

```
torch 2.9.0, cpu

| probe | D3 error vs f32 |
|---|---|
| FNO 2D forward `half`, 32^2 | error: Unsupported dtype Half |
| FNO 2D forward `mixed`, 32^2 | error: expected scalar type ComplexDouble but found ComplexHalf |
| FNO 2D forward under autocast (bf16), 32^2 | 7.63e-03 |
| FNO 2D forward `half`, 64^2 | error: Unsupported dtype Half |
| FNO 2D forward `mixed`, 64^2 | error: expected scalar type ComplexDouble but found ComplexHalf |
| FNO 2D forward under autocast (bf16), 64^2 | 9.82e-03 |
| SpectralConv 1D `half` | error: Unsupported dtype Half |
| SpectralConv 1D `mixed` | error: expected scalar type ComplexDouble but found ComplexHalf |

f32's one-step loss decrease: 3.416e-03

| one SGD step under autocast (bf16): loss decrease | 1.54e-03 |
```

### 2.0.0, MPS (`DEVICE=mps …`)

```
torch 2.9.0, mps

| probe | D3 error vs f32 |
|---|---|
| FNO 2D forward `half`, 32^2 | error: Unsupported dtype Half |
| FNO 2D forward `mixed`, 32^2 | 2.76e-05 |
| FNO 2D forward under autocast (fp16), 32^2 | error: Unsupported dtype Half |
| FNO 2D forward `half`, 64^2 | error: Unsupported dtype Half |
| FNO 2D forward `mixed`, 64^2 | 1.97e-05 |
| FNO 2D forward under autocast (fp16), 64^2 | error: Unsupported dtype Half |
| SpectralConv 1D `half` | error: Unsupported dtype Half |
| SpectralConv 1D `mixed` | 4.84e-04 |

f32's one-step loss decrease: 2.826e-03

| one SGD step under autocast (fp16): loss decrease | error: Unsupported dtype Half |
```

### cuda (`vm.sh`)

Run 2026-12-08 by the orchestrator at the author's go (`~/sciml-rs/logs/cm1-7e.log`; the
first attempt failed to link, `ld.lld` not on `env -i`'s PATH, fixed in `23e81f7`).

```
== ld.lld: /home/ucaba82/.rustup/toolchains/stable-aarch64-unknown-linux-gnu/lib/rustlib/aarch64-unknown-linux-gnu/bin/gcc-ld/ld.lld
== 23e81f7, CUDA_VISIBLE_DEVICES=0
0, NVIDIA A100 80GB PCIe
1, NVIDIA A100 80GB PCIe
== Rust spike, cuda
device: Device<Cube(Cuda(Cuda(0)))>

Operations, inputs and parameters cast on an f32 device:

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| matmul 64×96·96×48 | F32 | 0.00e0 | F32 |
| rfft n=64 | F32 | 0.00e0 | F32 |
| irfft n=64 | F32 | 0.00e0 | F32 |
| cfft n=64 | F32 | 0.00e0 | F32 |
| rfft n=65 | F32 | 0.00e0 | F32 |
| irfft n=65 | F32 | 0.00e0 | F32 |
| cfft n=65 | F32 | 1.25e-7 | F32 |
| SpectralConv 2D 8→8, modes 6×6, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | F32 | 0.00e0 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D forward | F32 | 1.96e-7 | F32 |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | F32 | 1.96e-7 | F32 |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| FFTs f32, contraction half: SpectralConv 1D forward | F32 | 1.96e-7 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | F32 | 0.00e0 | F32 |
| matmul 64×96·96×48 | F16 | 5.39e-4 | F16 |
| rfft n=64 | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| irfft n=64 | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| cfft n=64 | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| rfft n=65 | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| irfft n=65 | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| cfft n=65 | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| SpectralConv 2D 8→8, modes 6×6, 32² | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | F16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |

thread 'DSU-0-0' (2086879) panicked at /home/ucaba82/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/burn-cubecl-0.23.0-pre.2/src/kernel/fft/base.rs:42:14:
Unsupported type F16
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
| 2.0.0 `half` (all half): SpectralConv 1D forward | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FFTs f32, contraction half: SpectralConv 1D forward | F16 | 3.97e-4 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | F16 | 5.85e-4 | F32 |
| matmul 64×96·96×48 | BF16 | 2.65e-3 | BF16 |
| rfft n=64 | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| irfft n=64 | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| cfft n=64 | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| rfft n=65 | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| irfft n=65 | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| cfft n=65 | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| SpectralConv 2D 8→8, modes 6×6, 32² | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 32² | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |
| FNO 2D forward (16 ch, 4 layers, 8×8 modes), 64² | BF16 | panic: called `Result::unwrap()` on an `Err` value: DTypeMismatch | – |

thread 'DSU-0-0' (2086879) panicked at /home/ucaba82/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/burn-cubecl-0.23.0-pre.2/src/kernel/fft/base.rs:42:14:
Unsupported type BF16
| 2.0.0 `half` (all half): SpectralConv 1D forward | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| 2.0.0 `half` (all half): SpectralConv 1D weight gradients | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D forward | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| 2.0.0 `mixed` (rfft f32, rest half): SpectralConv 1D weight gradients | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FFTs f32, contraction half: SpectralConv 1D forward | BF16 | 3.55e-3 | F32 |
| FFTs f32, contraction half: SpectralConv 1D weight gradients | BF16 | 4.50e-3 | F32 |

The whole FNO on a device whose default float dtype is the half one
(f32's one-step loss decrease: 2.404e-4 from 1.0062, SGD lr 0.1):

| probe | dtype | D3 error vs f32 | result dtype |
|---|---|---|---|
| FNO 2D forward, 32² | F32 | 0.00e0 | F32 |
| FNO 2D forward, 64² | F32 | 0.00e0 | F32 |
| FNO backward: every gradient; 0 of 30 parameters ≥ 50 % wrong; worst 28 (128 values, max abs gradient f32 1.1e-2, half 1.1e-2): 1.63e-7 | F32 | 5.56e-8 | F32 |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 28 (128 values, max abs gradient f32 1.1e-2, half 1.1e-2): 1.63e-7 | F32 | 7.54e-6 | F32 |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 24 (256 values, max abs gradient f32 1.6e-3, half 1.6e-3): 1.43e-7 | F32 | 7.54e-6 | F32 |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's; 0 of 30 parameters ≥ 50 % wrong; worst 28 (128 values, max abs gradient f32 1.1e-2, half 1.1e-2): 1.63e-7 | F32 | 7.54e-6 | F32 |
| one SGD step, all half (weights half): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one SGD step, autocast (half fwd/bwd, f32 master): loss decrease (f32 eval) | f32 | 0.00e0 | – |
| one SGD step, autocast, loss scale 2^10: loss decrease (f32 eval) | f32 | 0.00e0 | – |
| FNO 2D forward, 32² | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FNO 2D forward, 64² | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FNO backward: every gradient | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's | F16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FNO 2D forward, 32² | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FNO 2D forward, 64² | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| FNO backward: every gradient | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| one SGD step, all half (weights half): θ₁ − θ₀ vs f32's | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| one SGD step, autocast (half fwd/bwd, f32 master): θ₁ − θ₀ vs f32's | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
| one SGD step, autocast, loss scale 2^10: θ₁ − θ₀ vs f32's | BF16 | panic: Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution | – |
== neuraloperator 2.0.0, cuda
uv 0.12.21 (aarch64-unknown-linux-gnu)
Using CPython 3.12.9 interpreter at: /usr/bin/python3.12
Creating virtual environment at: .venv
Resolved 81 packages in 1ms
Installed 79 packages in 963ms
[79 "+ package==version" lines of `uv sync` elided]
/home/ucaba82/sciml-rs-wt/cm1-7e/tools/parity/train/.venv/lib64/python3.12/site-packages/neuralop/layers/spectral_convolution.py:428: UserWarning: ComplexHalf support is experimental and many operators don't support it yet. (Triggered internally at /pytorch/aten/src/ATen/EmptyTensor.cpp:57.)
  x = torch.fft.rfftn(x, norm=self.fft_norm, dim=fft_dims)
torch 2.9.0+cu128, NVIDIA A100 80GB PCIe

| probe | D3 error vs f32 |
|---|---|
| FNO 2D forward `half`, 32^2 | 4.19e-05 |
| FNO 2D forward `mixed`, 32^2 | 3.43e-05 |
| FNO 2D forward under autocast (fp16), 32^2 | 1.33e-03 |
| FNO 2D forward `half`, 64^2 | 3.31e-05 |
| FNO 2D forward `mixed`, 64^2 | 4.46e-05 |
| FNO 2D forward under autocast (fp16), 64^2 | 1.38e-03 |
| SpectralConv 1D `half` | 9.81e-04 |
| SpectralConv 1D `mixed` | 6.10e-04 |

f32's one-step loss decrease: 2.011e-03

| one SGD step under autocast (fp16): loss decrease | 2.96e-04 |
== done
```
