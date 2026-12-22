# The comparison with other stacks: protocol

The crate against `neuraloperator` on torch, MLX and NeuralOperators.jl (library milestone M5,
`docs/operators/roadmap.md`). The rules are D11 (signed off 2026-12-21, the proposal
`docs/design/neural-operator-library.md` §10.1); the versions, what runs on which machine and
the evidence are in `docs/operators/results/cm5-1.md`; each stack's FNO against the crate's is
in `docs/operators/feature-matrix.md`, "Other stacks". Everything here is outside the crate and
CI (D12).

| Folder | Stack | Task |
| --- | --- | --- |
| `spikes/ops_bench/` | the crate (Burn) and the memory sampler | CM5.2 |
| `tools/bench/torch/` | `neuraloperator` at `a6648ee` on torch 2.9.0 | CM5.3 |
| `tools/bench/mlx/` | an MLX port of the crate's FNO | CM5.4 |
| `tools/bench/julia/` | NeuralOperators.jl on Lux, Reactant | CM5.5 |
| `tools/bench/summarise.py` | the tables, from every stack's records | CM5.7 |

None exists yet; each arrives with its task.

What CM5.1 adds to D11, waiting on the author's sign-off (question 3 of the inventory):
`MLX_ENABLE_TF32=0` in rule 1, where D11 expected MLX to have no reduced-precision mode. The
other settings below (Adam's in rule 2, what `mx.eval` covers in rule 5, MLX's CPU rows in
rule 8, Reactant's CPU row in rule 9) apply the signed rules to each stack.

## The nine rules

1. **f32, full precision.** No TF32 or reduced-precision matmul or convolution.

   | Stack | Setting |
   | --- | --- |
   | Burn (cuda) | `cubek.toml`'s `allow_tf32 = false`; run from the repository |
   | torch | `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`, `torch.set_float32_matmul_precision("highest")` |
   | MLX | `MLX_ENABLE_TF32=0` in the environment before the process starts: it is **on** by default (proposed, above) |
   | Reactant | `Reactant.with_config(; dot_general_precision=PrecisionConfig.HIGHEST, convolution_precision=PrecisionConfig.HIGHEST)` around every compilation |

2. **Same data and hyperparameters.** Every stack trains on the one file `poisson_parity export`
   writes, resident on the device, with the same N, s, batch, epochs, schedule and loss. Adam:
   β (0.9, 0.999), ε 1e-8, bias correction **on** (MLX's default is off), decay 1e-4 added to
   the gradient. MLX keeps a spectral weight as two real arrays, so its second moment is per
   part, as the crate's. Optimisers.jl's is per complex weight: a recorded difference.
3. **Same seeds, own RNGs.** Training: each stack's own initialisation and RNG, seeds 42, 43,
   44, reported per seed. Output parity: the crate's weights in every stack that can hold them.
4. **Warm-up apart.** The first epoch and the first 10 calls (compilation, JIT, autotuning,
   graph capture) are left out of the medians and reported as time to first result.
5. **Timing.** Wall-clock, the device synchronised at both ends: Burn's `sync`,
   `torch.cuda.synchronize` or `torch.mps.synchronize`, `mx.eval` on every result (for a
   training step the parameters and the optimiser's state), Reactant's result materialised.
   Medians with min–max. No host transfer inside a timed operation. A timed epoch is the
   training steps and the test evaluation; logging, files and checkpoints are outside it.
6. **Alone on the machine.** One stack at a time. VM: the GPU idle before and during
   (`nvidia-smi`); a run that shared it is marked and repeated. Mac: mains power, no other heavy
   process, seeds interleaved between stacks with a cool-down, the order recorded (`started`),
   one checkout, recorded (`checkout`): Burn's Metal autotune cache lives in its `target/` and
   can change results.
7. **Versions recorded**, with the driver, compiler, commit and machine, in every record.
8. **One CPU thread count**, recorded: `RAYON_NUM_THREADS`, `torch.set_num_threads`,
   `JULIA_NUM_THREADS` with `FFTW.set_num_threads` and `BLAS.set_num_threads` (Julia's BLAS has a
   pool of its own). MLX has no such setting: its CPU FFTs run on one thread and its BLAS is
   Accelerate, so its CPU rows record `"threads": null` and are
   marked in the tables.
9. **Execution mode named.** The main row is each stack's default: Burn as built, torch eager,
   MLX without `mx.compile`, Julia through Reactant's `@compile` on the GPU and plain Lux on the
   CPU. A compiled mode (`torch.compile`, `mx.compile`, Reactant on the CPU) is a second row.

Before a stack's timings are compared it passes D13: outputs on the crate's weights within D3 on
its f32 CPU path (torch and MLX), and a trained seed-mean error 4 within 10 % of the crate's. A
stack that misses keeps its timings, marked. Peak memory is
D14's one external sampler for every stack, at 10 Hz or faster: NVML's per-process memory on
cuda, the physical footprint on the Mac. It is a process's peak, so each training run and each
latency measurement has a process of its own; operations share one and record `null`.

## What is measured

The shapes are D10's. Arrays are named in row-major order, `[batch, channel, x, y]`; Julia holds
the same array with its axes reversed, so that the axis `rfft` halves is the same one.

| `name` | Operation | Shapes |
| --- | --- | --- |
| `rfft` | real FFT over the last 1, 2 or 3 axes, unnormalised | `[20, 32, …]`: 1,024; 8,192; 64²; 128²; 256²; 32³; 64³ |
| `irfft` | its inverse, scaled by 1/N, on that transform's output | the same |
| `contract` | `bixy,ioxy->boxy` over the kept modes, `params.form` `"pairs"` or `"complex"` | `[20, 32, 24, 12]` and `[32, 32, 24, 12]` |
| `contract_grad` | `contract`, then the gradient of the sum of the output's squared magnitudes in both arguments | the same |
| `matmul` | n × n | n = 512, 1,024, 2,048, 4,096 |
| `pointwise` | `[20·s², 32] × [32, 32]` | s = 64, 128, 256 |
| `latency` | a trained model's forward on the 200 test samples | batch 1 and 20 |
| `train_epoch` | one epoch of `params.config` | `poisson2d` (D10, required), `burgers1d` (D10, optional), `navier_stokes` (CM5.10) |
| `parity` | output on the crate's weights against the crate's (D13), one record per backend, the GPU's difference reported; not timed | one trained crate run's weights, the 200 test inputs |

Operations: at least 100 repetitions after 10 warm-up calls. Latency: 100 calls after 10.
Training at D10's configurations: 500 epochs, the first left out.

## The record

One JSON object per measurement, one per line, in
`runs/<dim>_<pde>_stack_comparison/records/<stack>_<machine>.jsonl` (`runs/` is git-ignored; the
reports quote the records). Every key is present in every record; a key that does not
apply is `null`, whatever its type below. Medians and ranges are not stored: `summarise.py` computes them from
`samples_s`, in one
place for every stack.

| Key | Type | Meaning |
| --- | --- | --- |
| `schema` | int | 1; raised when a key changes |
| `stack` | string | `burn`, `torch`, `mlx`, `julia` |
| `backend` | string | `flex`, `metal`, `cuda`, `wgpu`; `cpu`, `mps`, `cuda`; `cpu`, `metal`; `fftw`, `reactant-cpu`, `reactant-cuda` |
| `mode` | string | `default` or `compiled` (rule 9) |
| `machine` | string | `mac-m2pro` or `vm-a100` |
| `name` | string | the table above |
| `params` | object | what identifies the case: `shape`, `axes`, `form`, `n`, `batch`, `config`; for training also `optimizer` and `epochs` |
| `seed` | int or null | training only |
| `first_s` | number | time to first result (rule 4) |
| `warmup` | int | calls or epochs left out before `samples_s` |
| `samples_s` | array of numbers | seconds, every timed repetition in order |
| `peak_bytes` | int or null | D14's sampler, the process's peak |
| `library_peak_bytes` | int or null | the library's own figure, not compared |
| `result` | object or null | training: `error4`, `test_l2`, `n_params` (real numbers); parity: `max_rel_error`. Curves (error at equal wall clock, CM5.10) stay in `run_dir`'s `metrics.csv` |
| `precision` | object | rule 1's settings, as read back or set; in CM5.10 also `arm` (`f32`, `tf32`, `f16`, `amp`) and `loss_scale` |
| `threads` | int or null | rule 8 |
| `versions` | object | library, language, driver, compiler |
| `commit` | string | this repository's commit |
| `checkout` | string | the checkout's folder name, with no user or home path (rule 6) |
| `started` | string | UTC, ISO 8601 |
| `alone` | bool | rule 6 held for the whole measurement |
| `run_dir` | string or null | training, latency and parity: the run directory (parity: the run whose weights are used) |

An example (the numbers are made up, the samples cut short):

```json
{"schema": 1, "stack": "torch", "backend": "mps", "mode": "default", "machine": "mac-m2pro",
 "name": "rfft", "params": {"shape": [20, 32, 64, 64], "axes": 2}, "seed": null,
 "first_s": 0.05, "warmup": 10, "samples_s": [0.002, 0.0021, 0.002],
 "peak_bytes": null, "library_peak_bytes": null, "result": null,
 "precision": {"float32_matmul_precision": "highest"}, "threads": 10,
 "versions": {"torch": "2.9.0", "python": "3.12.9", "macos": "26.6.2"},
 "commit": "0000000", "checkout": "sciml-rs", "started": "2027-01-01T00:00:00Z", "alone": true, "run_dir": null}
```
