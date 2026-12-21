# A neural operator library in Rust: design proposal

Draft 0.4, 2026-12-21: adds milestone M5 (comparisons with other neural-operator stacks, and
one application of the single-language library; the author's request of 2026-12-21, §10.1–10.2),
its decisions D9–D14 and D16 signed off 2026-12-21 (the author), as recommended, D15 signed off
the same day (application B, then A); an optional AMD GPU task (D16) and precision as a cost
(§10.3, moved from the replication objective; D17 signed off the same day, as recommended)
added the same day. Draft 0.3, 2026-12-16: the reference is `neuraloperator` main (D1,
amended 2026-12-11). Draft 0.2, 2026-12-09, made the M0 gate's corrections; draft 0.1, 2026-11-11, is the plan of
record since D0, 2026-11-24 (Appendix A). Draft 0.1 was a proposal for review, not a plan: no
convention changes. It turns the discussion of 2026-11-11 (parity with the PyTorch
`neuraloperator` toolbox, release 2.0.0, and operators from the author's reading) into an
architecture, a development wireframe, a validation rule and a phased plan with gates.
Section 12 lists the decisions the proposal needs from the author. Appendix A keeps the
revision history.

> `docs/CONVENTIONS.md` takes precedence over this document. New operators add
> CONVENTIONS sections when they fix a layout or normalisation; nothing existing changes.

Recommendation in one paragraph: grow sciml-rs from one model (the FNO) into a library of
neural operators, in tiers. First make the training stack model-agnostic: today
`train_components`, `RunDir::save_weights`, `RunDir::load_fno`, checkpoints and the epoch
observer are typed on `FNO<R>`, so every new model would otherwise copy them. Then break
the FNO into the parts `neuraloperator` builds every model from (spectral convolution,
channel MLP, skip, normalisation, embedding, resampling), reach output parity with
`neuraloperator` main on the full FNO family, and add its other operators on those
parts, cheapest first. Every operator is checked against a reference: fixtures written by
a pinned Python environment for `neuraloperator`'s operators, published code or the paper's
numbers for the others. Operators from the author's reading list follow under the same
recipe.

## 1. Purpose, scope and non-goals

### 1.1 Purpose

A Rust-native neural operator library with the model range of `neuraloperator` main
(`github.com/neuraloperator/neuraloperator`, commit `a6648ee`, 2026-10-17; no release since
2.0.0, tag `2.0.0`, commit `b307030`, 2025-10-22, the earlier pin), each model checked against
it, plus operators beyond it. It serves the umbrella aim (Rust-native viability and HPC) and
the other objectives: the 3D objective needs factorised spectral weights (its D4 and R1), the
spectral-accuracy question needs Fourier continuation and Sobolev losses.

### 1.2 In scope

- The models at main: 2.0.0's nine (FNO, TFNO, UNO, LocalNO, UQNO, SFNO, GINO, FNOGNO, CODANO),
  and ConditionalFNO (CM2.9), RNO (CM2.10) and OTNO (CM3.7).
- Their building blocks: spectral convolutions (dense, separable, factorised), channel
  MLPs, skips, normalisations, embeddings, resampling, Fourier continuation, differential
  and DISCO convolutions, GNO blocks, attention.
- Losses (Lp, H1, Hdiv, quantile, MSE, weighted and adaptive aggregators, equation losses),
  training features (incremental, patching, AdamW, GaLore, TensorGRaD (CM3.8), mixed precision), building a
  model by name from a config (`get_model`).
- Training and performance parity: the same data and hardware, both libraries scored by
  this crate's evaluators.
- Operators from the literature not in `neuraloperator` (M4).
- Comparisons with the other neural-operator stacks (`neuraloperator` on PyTorch, Apple's MLX,
  Julia's NeuralOperators.jl) at matched configurations, and one application that uses the
  library inside a Rust program with no Python runtime (M5, §10.1–10.2).

### 1.3 Non-goals

- Bit-identical weights to PyTorch after training: RNGs differ; parity is of outputs for
  the same weights, and of trained accuracy and cost in distribution.
- Running PyTorch from Rust: the Python side writes fixtures and runs comparisons outside
  CI; the crate never depends on it. The same holds for M5's MLX and Julia code.
- Making the crate fastest (proposed with D9): M5 measures and reports; a speed gap found
  there is a finding, addressed (if at all) by its own task or by the optimisers objective's
  candidate fixes.
- Changing the existing FNO's behaviour (constraint 1).

### 1.4 Guiding principles

- **Constraint 1:** every existing FNO output stays bit for bit identical, the 2D Phase 5
  baseline above all. A part made configurable defaults to today's behaviour.
- **Conventions stay put:** the corner layout of spectral weights (CONVENTIONS §5) and
  `norm="backward"` (§4) remain the internal form. `neuraloperator`'s centred layout is
  converted when fixtures are loaded, not adopted.
- **One recipe per operator** (Section 6.4), so the twentieth operator costs no more than
  the third.

## 2. Constraints from the existing code

- **Rank-generic:** `FNO<R>`, `SpectralConv<R>`, `LpLoss`, the loaders, `device_loader`.
- **FNO-typed, to generalise in M0:** `training::trainer` (`train_components` returns
  `FNO<R>`; `EpochObserver<R>`; `print_epoch(&FNO<R>)`), `training::gn::FnoResidual`,
  `runs` (`save_weights(&FNO<R>)`, `load_fno`, `model_config() -> FNOConfig`,
  `Checkpoint<R>`), `models::predict::predict_host`, the MLflow export of the model config.
- **Already model-agnostic:** `optim::gauss_newton` (any Burn `Module`), the metrics, the
  run-file writers other than the weights.
- **Burn fork:** reverse-mode autodiff only; `rfft`, `irfft`, forward `cfft`, and the
  crate's `icfft_full_spectrum`; complex numbers are pairs of real tensors. Complex-valued
  data (`neuraloperator`'s `complex_data`) needs complex arithmetic written on that pairing.
- **Grid-bound inputs:** `Tensor<R>` on a grid fits FNO, TFNO, UNO, LocalNO, UQNO and SFNO
  (on a lat-lon grid). GINO and FNOGNO take point clouds and need a second input type.

## 3. The reference (main at `a6648ee`)

| Area | Main (files under `neuralop/`) | sciml-rs today |
| --- | --- | --- |
| Models | `models/`: `fno` (FNO, TFNO, ConditionalFNO), `uno`, `local_no`, `uqno`, `sfno`, `gino`, `fnogno`, `codano`, `rno`, `otno`, `base_model` (`get_model`) | FNO |
| Spectral layers | `spectral_convolution` (centred weights after `fftshift`, `fft_norm="forward"`, dense or Tucker / CP / TT, separable, `max_n_modes`, `enforce_hermitian_symmetry`; the conditional layer), `legacy_spectral_convolution` (corner weights, `fft_norm="backward"`), `spherical_convolution` | `SpectralConv` (corner weights, `backward`) |
| Block parts | `fno_block`, `channel_mlp`, `skip_connections`, `normalization_layers` (instance, group, batch, AdaIN), `embeddings` (`GridEmbedding2D`, `GridEmbeddingND`, `SinusoidalEmbedding`, `RotaryEmbedding2D`), `padding`, `resample`, `complex` | grid channels, domain padding |
| Other layers | `fourier_continuation` (`FCLegendre`, `FCGram`), `differential_conv`, `discrete_continuous_convolution`, `local_no_block`, `gno_block`, `neighbor_search`, `segment_csr`, `integral_transform`, `attention_kernel_integral`, `coda_layer`, `rno_block`, `spectral_projection` | – |
| Losses | `data_losses` (LpLoss, H1Loss, HdivLoss, PointwiseQuantileLoss, MSELoss), `meta_losses` (FieldwiseAggregatorLoss, WeightedSumLoss, SoftAdapt, Relobralo), `equation_losses`, `differentiation` | LpLoss |
| Training | `trainer`, `training_state`, `incremental`, `patching`, `adamw`, `tensorgrad`; `torch_setup` | trainer, checkpoint and resume, multi-GPU, MLflow, Gauss–Newton |
| Data transforms | `data/transforms/`: normalisers, data processors (`DefaultDataProcessor`, `MGPatchingDataProcessor`), base transforms | normalisers at load (CONVENTIONS §10) |
| Model parallelism | `mpu/` | – (not planned, §1.3) |
| Utilities | `utils.py`: parameter counts, `spectrum_2d`, rank utilities, W&B helpers | – |
| Data | `datasets/`: Burgers (`Burgers1dTimeDataset`, space-time: not the crate's Burgers task), Darcy, Navier–Stokes, nonlinear Poisson, spherical SWE, car CFD and its optimal-transport form, The Well; HDF5, Zarr, `.pt` readers | Burgers, Darcy, Chebyshev Poisson (`.mat`, `.npz`) |

The FNO defaults differ from this crate's (Li et al.'s) architecture: lifting and
projection are channel MLPs of ratio 2; each block has a channel MLP (expansion 0.5,
soft-gating skip) beside the linear skip; weights are complex normal, std
√(2 / (in + out)). SFNO and LocalNO import only when `torch_harmonics` is installed. `get_model` builds only
`BaseModel`'s subclasses: `UNO` and `CODANO` are not in it.
Every row is to be verified and completed by CM0.1 (`docs/operators/feature-matrix.md`).

## 4. Development wireframe

### 4.1 Architecture: today and target

```mermaid
flowchart TB
  subgraph Today["Today"]
    direction TB
    T_SC["SpectralConv"] --> T_FNO["FNO, rank R"]
    T_FNO --> T_TR["train_fno / train_components<br/>(typed on FNO)"]
    T_FNO --> T_RD["RunDir: save_weights, load_fno<br/>(typed on FNO)"]
    T_FNO --> T_GN["FnoResidual → GaussNewton"]
  end

  subgraph Target["Target"]
    direction TB
    subgraph Parts["layers/: building blocks (M1–M3)"]
      SC["spectral convs<br/>dense · separable · factorised · spherical"]
      MLP["channel MLP"]
      SK["skips<br/>linear · identity · soft-gating"]
      NM["norms<br/>instance · group · AdaIN"]
      EM["embeddings<br/>grid · sinusoidal · rotary"]
      RS["resample · padding ·<br/>Fourier continuation"]
      LC["local convs<br/>differential · DISCO"]
      GNO["GNO · neighbour search ·<br/>segment reductions"]
      AT["attention · CODA layer"]
    end
    subgraph Models["models/: operators"]
      FNOm["FNO · TFNO"]
      UNOm["UNO"]
      LNOm["LocalNO"]
      UQm["UQNO"]
      SFm["SFNO"]
      GIm["GINO · FNOGNO"]
      COm["CODANO"]
      NEW["M4: SNO, CNO, WNO, LNO, …"]
    end
    OP["Operator trait (M0)<br/>config · forward · save/load · name"]
    REG["registry: build by name<br/>from model_cfg.json (M0)"]
    subgraph Stack["model-agnostic stack (M0)"]
      TR["trainer · training_loop"]
      EV["evaluate · predict_host"]
      RD["RunDir · checkpoints"]
      GN["Gauss–Newton residual"]
      ML["MLflow"]
    end
    Parts --> Models
    Models --> OP
    REG --> OP
    OP --> Stack
  end

  subgraph Py["tools/parity/ (outside CI)"]
    PY["neuraloperator main<br/>pinned environment"]
    FX["fixture generator → .npz<br/>weights · inputs · outputs"]
    PY --> FX
  end
  FX -->|"tests/fixtures/parity/"| Models
```

### 4.2 Milestones and their links to the other objectives

```mermaid
flowchart LR
  M0["M0 foundations<br/>trait · registry · fixtures · matrix"] --> M1["M1 FNO family<br/>block parts · layouts · losses · training"]
  M1 --> M2["M2 new blocks<br/>TFNO · UNO · LocalNO · FC · PINO · UQNO"]
  M1 --> M3["M3 costly<br/>SFNO · GINO/FNOGNO · CODANO · GaLore"]
  M2 -.->|"order decided at the M1 gate (D6)"| M3
  M1 --> M4["M4 beyond neuraloperator<br/>the author's reading list"]
  M1 --> M5["M5 other stacks · application<br/>torch · MLX · Julia; one Rust program"]
  M1 --> TP["training parity per model<br/>(after each model lands)"]

  P5["2D Phase 5 baseline"] -->|"constraint 1; TP's first benchmark"| M1
  M2 -->|"CM2.1 factorised weights"| L3D["3D objective: D4, R1"]
  M2 -->|"CM2.4 Fourier continuation"| SA["spectral-accuracy question"]
```

### 4.3 The per-operator recipe

```mermaid
flowchart LR
  B["brief<br/>tasks/CMm.n.md"] --> P["reuse or add parts<br/>(layers/)"]
  P --> R{"reference?"}
  R -->|"in neuraloperator"| F["fixtures from tools/parity/"]
  R -->|"published code"| F2["fixtures from the authors' code"]
  R -->|"paper only"| F3["the paper's numbers on its benchmark"]
  F --> T["output parity test"]
  F2 --> T
  F3 --> T2["reproduction run"]
  T --> RG["registry entry · run dir · docs"]
  T2 --> RG
  RG --> BM["one benchmark run"]
  BM --> MX["feature-matrix row: have"]
```

### 4.4 Module layout, target

```
src/neural_operators/
  layers/          spectral_convolution (dense corners, as today), spectral_factorised,
                   spectral_separable, spherical, channel_mlp, skip, norm, embedding,
                   resample, fourier_continuation, local_conv, gno, attention
  models/          operator.rs (the trait), registry.rs, fno/ (block options), tfno/,
                   uno/, local_no/, uqno/, sfno/, gino/, codano/, …
  losses/          LpLoss, H1, Hdiv, quantile, aggregators, equation losses
  training/        generic over the operator trait
tools/parity/      pinned Python environment, fixture generator, comparison runs
tests/fixtures/parity/   small .npz fixtures, one per operator and configuration
```

## 5. Validation

- **Output parity:** for a fixture (weights, input, output written by main on the CPU in
  f32 and f64), the Rust operator loaded with the same weights gives the same output,
  within a tolerance relative to the reference (D3; CONVENTIONS §7's rule for fast paths).
- **Gradient parity** for the parts with custom backward work (factorised contractions,
  spherical transforms, segment reductions): the gradient of a fixed scalar loss against
  the fixture's.
- **Training parity** (after each model, on its benchmark): the same data, architecture,
  optimiser, schedule, epochs and seeds, on the A100; both libraries' predictions scored
  by this crate's evaluator (for Poisson, `poisson_errors`); compared: error, seconds per
  epoch, peak memory, time to a target error, spread over seeds. (CM1.8b, the first such
  run, is a result against 2.0.0 and has no comparable peak-memory figure: another user's job
  shared the GPU; M1 gate.)
- **Constraint 1:** every existing FNO test, plus bit-identity tests on a fixed FNO
  forward and on one Phase 5 training epoch with the default options.

## 6. Software architecture

### 6.1 The operator trait (M0)

A trait over Burn modules with an associated config type: build from config, forward on
the input type. The registry name is the config's (`OperatorConfig::KIND`, CM0.7), and the
run directory saves and loads any operator through Burn's `Module` record, so the trait
carries neither. The
trainer, `evaluate`, `predict_host`, checkpoints, the epoch observer and the Gauss–Newton
residual become generic over it. `FNO<R>` implements it first, unchanged.

### 6.2 The registry (M0)

`model_cfg.json` gains a `kind` field; a missing `kind` reads as the FNO, so every existing
run directory loads unchanged. The registry maps a kind to its config and constructor,
the analogue of `neuraloperator`'s `get_model`. Rank stays a compile-time parameter.

### 6.3 Weight conversion (M1)

A fixture loader maps main's parameter names and shapes onto this crate's modules: the
centred spectral tensor to the 2^(D−1) corners (and `n_modes` counted over both signs to
modes per corner), complex tensors to real and imaginary pairs. The legacy layer maps
corner to corner, so it is the first test (CM1.1).

### 6.4 Adding an operator

The recipe of Section 4.3: a brief; parts reused or added in `layers/`; a reference
(fixtures from main or the authors' code, else the paper's numbers); an output parity
test or a reproduction run; a registry entry; one benchmark run; its feature-matrix row.
A dataset loader is added with the first operator that needs it.

## 7. Cost and size (initial)

The 2.0.0 tree has 9 model files, 30 layer files, 4 loss files and 7 training files (main
adds two model files and one layer file). M0
and M1 are of the order of 2D Phases 9 and 10 together; each M2 operator about one task to
three; SFNO and GINO each a milestone's worth of their own. Estimates only, revised at
each gate. Measured at the M0 gate: M0 took 7 tasks in 4 days (2026-11-24 to 11-27), about
5,000 lines added, 2,300 of them the feature matrix and `tools/parity/`. Measured at the
M1 gate: M1 took 25 tasks (8 roadmap lines, 5 of them split) in 15 days (2026-11-25 to
12-09), about 27,800 lines added (`src/` 9,600, `tests/` 8,600, `tools/parity/` 3,000,
`docs/` 4,900); M0 and M1 together 32 tasks against 2D Phases 9 and 10's 10, so the
estimate was low by about the splits. M2 is estimated in tasks after splitting.
M5 (estimate, 2026-12-21): the comparison eight tasks (CM5.1–CM5.7, CM5.6 in two), the applications three
(CM5.8a–c), precision one (CM5.10), AMD two (CM5.9a–b, optional). Its A100 time is dominated by the crate: at CM1.8's
5.97 s per epoch (p = 0; `train_poisson`'s default p = 4 ran about 39 s an epoch in CM1.7h,
so M5 sets p = 0) a 500-epoch seed takes about 50 minutes, so the three seeds of the 2D
configuration about 2.5 hours, `neuraloperator` 2.0.0's (CM1.8, 0.71 s per epoch) about
18 minutes.

## 8. Risks

- **R1:** generalising the trainer changes an FNO output (constraint 1); caught by the
  bit-identity tests.
- **R2:** Burn's reverse-mode-only autodiff and its FFT set make some `neuraloperator` parts costly
  (complex data, spherical transforms); each such part gets a spike first.
- **R3:** main moves; the pin is the commit `a6648ee`, and a later commit or release is a new
  decision.
- **R4:** GINO's point-cloud inputs strain the grid-typed trait; CM3.3 may extend the trait
  with an input type parameter. Met by D4 (M0 gate): `Input` and `Output` are associated
  types and only `GridOperator<R>` is grid-typed; GINO needs a stack path for non-grid
  inputs, not a trait change.
- **R5:** Python environment drift (torch, tensorly, tltorch, torch_harmonics versions);
  pinned in `tools/parity/` with a lock file.
- **R6 (M5):** the stacks' FNOs are not the same model (layouts, initialisations, defaults),
  so a timing difference can be an architecture difference. Met by matching each stack to
  the crate's FNO and showing it (output parity on shared weights, D13) before timing it.
- **R7 (M5):** the comparison re-measures a known cost: the crate is 7–8× slower per epoch
  than 2.0.0 on cuda at s = 64 (CM1.8b, `docs/operators/results/cm1-8.md`), Burn 0.23's
  cost (optimisers CO0.1, CO0.3; the step looks host-bound, Nsight to confirm). M5 reports it per operation, which locates it;
  fixing it is not M5's work (§1.3).
- **R8 (M5):** a stack may not run the FNO on a device: torch's MPS FFTs and their backward,
  Reactant.jl on an Apple GPU, MLX's CUDA backend on the VM's aarch64 Linux. CM5.1 checks
  each; a stack that cannot run on a device is reported as such, on the CPU where it can.
- **R9 (M5, optional AMD task):** the crate's `rocm` backend has never been built or run here
  (no AMD GPU); Burn's HIP path may fail on the FFTs or the fusion kernels as Metal's once did
  (`tests/gpu_parity.rs`). Met by the parity and `gpu_parity` checks before any timing.

## 9. Relation to the other objectives

- **2D:** the FNO and its Phase 5 baseline are the fixed point (constraint 1) and the first
  training-parity benchmark.
- **3D:** CM2.1's factorised weights answer its D4 and R1 if modes 12³ do not fit.
- **Spectral accuracy:** CM2.4 (Fourier continuation) and CM1.6 (H1 loss) are the `neuraloperator`
  parts most relevant to it; M4's Spectral Neural Operator (Chebyshev basis) is the
  closest operator.
- **Optimisers:** M5's per-operation timings locate the crate's cuda gap (R7), whose
  candidate fixes are that objective's (its CO0.3).
- **2D, solver C:** application A (§10.2) would give the 2D objective's test-only Q1 solver
  (`pde/poisson/sparse.rs`) a warm-start entry behind `datagen`, its cold solve unchanged.

## 10. Phased plan

Milestones M0–M5, each ending at a gate (`docs/operators/gates/M<n>.md`). The tasks, their
*Done when* and *Needs* are in `docs/operators/roadmap.md`. The order of M2 and M3 is set
at the M1 gate (D6); M4 entries are added as the author names them. M5, added 2026-12-21 at
the author's request, has two parts: comparisons with the other neural-operator stacks
(§10.1) and one application of the library (§10.2). It needs only M1 (done), so it can run
beside M2 and M3 (D9).

### 10.1 M5: comparisons with the other neural-operator stacks

**Decided by the author, 2026-12-21:** compare the crate with `neuraloperator` on PyTorch
(CUDA on the A100, MPS on the Mac), Apple's MLX (Metal) and Julia's NeuralOperators.jl
(Lux); per stack, at matched configurations: accuracy parity where the models match,
training throughput (s/epoch), inference latency and peak memory, on the A100 and on the
Mac's Metal; and raw tensor-operation benchmarks (rfft and irfft, the spectral contraction,
matmul) of Burn's backends against torch and MLX. The Python and Julia code lives under
`tools/`, outside the crate and CI, as `tools/parity` does.

**The stacks** (read 2026-12-21 from their repositories through the GitHub API):

- **`neuraloperator`** main at `a6648ee` (D1) on torch 2.9.0, `tools/parity`'s pins, in a lock
  of its own (`tools/bench/torch/`, D12): `tools/parity/train/`, CM1.8's harness, pins 2.0.0
  and stays so, so CM1.8 stays reproducible. On the VM the `2.9.0+cu128` wheel (Linux
  aarch64, from PyTorch's cu128 index as `tools/parity/train/` takes it), on the Mac torch's
  arm64 wheel with MPS.
  Whether torch 2.9.0's MPS backend runs the FNO's `rfftn`, `irfftn` and their backward is
  checked in CM5.1 (R8): a third-party MLX port (`glacier-hic/glacier-ml-fno`,
  `docs/README_mlx.md`) gives MPS's missing FFTs as its reason to exist.
- **MLX** v0.33.0 (2026-12-18): `mlx.core.fft` has `rfft`, `irfft`, `rfftn`, `irfftn`;
  Metal on Apple silicon. No MLX neural-operator library to compare against was found: a
  GitHub search for MLX neural operators found `moatasim-KT/SciMLx` (3 stars, no licence,
  last push 2026-05-04) and `glacier-hic/glacier-ml-fno` (a 4D FNO port of `neuraloperator`
  2.0.0 inside a heavy-ion physics application, GPL-3.0). So the MLX side is a minimal MLX
  port of the crate's FNO written here (D12), the comparison's fixture, not a library.
- **NeuralOperators.jl** v0.7.5 (2026-12-20, MIT, SciML; Lux 1.x, FFTW): exports, among
  others, `FourierNeuralOperator`, `DeepONet`, `NOMAD`, `NORM` and the layers `SpectralConv`,
  `OperatorConv`, `SpectralKernel`, `OperatorKernel`, `GridEmbedding`, `SoftGating`,
  `LaplaceBeltramiTransform`. Its FNO has Li et al.'s outline (a pointwise lifting, Fourier
  kernels, a two-layer pointwise projection; default `chs = (2, 64, 64, 64, 64, 64, 128, 1)`,
  `modes = (16,)`, GELU) but is not the crate's FNO: it keeps the first `modes[d]`
  frequencies on every axis (12 × 12 in 2D, where the crate keeps two corners, 24 × 12,
  CONVENTIONS §5), applies the activation after the last Fourier layer too, has no bias on
  its skip and initialises the spectral weights by Glorot. So the Julia comparison is of
  NeuralOperators.jl's FNO at matched widths, mode count per axis and activation, not of the
  same model (D13). Its documentation trains
  on the GPU through Reactant.jl (`reactant_device()`, XLA; v0.2.318), whose README names
  CPU, GPU and TPU and no Apple GPU: on the Mac Julia is expected to run on the CPU (R8).

**Configurations** (D10). (1) Required: 2D Poisson at CM1.8's arm A (stage 3,
`poisson_n129_K64`, s = 64, p = 0, the crate's FNO: width 32, modes 12, 4 layers, projection
128, ReLU, a biased 1×1 skip; Adam with coupled L2 decay 1e-4, batch 20, 500 epochs, cosine per step 1e-3 → 1e-5, the batch-sum relative L²;
seeds 42, 43, 44), on every stack. It reuses CM1.8's route (`poisson_parity export`, a
training script after `tools/parity/train/train_poisson.py`, `poisson_parity score`), so
every stack is scored by `poisson_errors`; in Julia the nearest FNO is `chs = (3, 32, 32, 32, 32, 32, 128, 1)`,
`modes = (12, 12)`, `σ = relu`, its input the field and the two grid channels. (2) Optional:
1D Burgers at `train_burgers`'s default (Li et al.: ReLU, width 64, modes 16, 4 layers,
s = 256, 1,024 training samples), NeuralOperators.jl's 1D FNO at those settings with
`σ = relu` (its own default is GELU). (3) Operation
benchmarks: `rfft`/`irfft` over the last one, two and three axes at the FNO's shapes (batch
20, width 32; 1D 1,024 and 8,192, 2D 64², 128², 256², 3D 32³, 64³); the spectral contraction
(`bixy,ioxy->boxy` over the kept modes, as the crate's real pairs and as each stack's
complex type), forward and forward plus backward; f32 matmul, square 512 to 4,096 and the
FNO's pointwise layer as [B·s², 32]×[32, 32]. Backends: Burn's Flex, Metal, cuda and wgpu;
torch CPU, CUDA, MPS; MLX CPU and Metal; Julia's FFTW and, where it runs, Reactant on CUDA.

**Measures.** Output parity on shared weights (one trained crate run's weights loaded into
each stack's FNO, the 200 test inputs; the error as D3 defines it); trained accuracy (each
stack's seed-mean error 4, against the crate's); seconds per epoch (the median of epochs
2–500); inference latency (the 200 test samples at batch 1 and batch 20: the median of 100
calls after 10 warm-up calls, the input on the device); peak memory per process (D14); the
operation benchmarks (median and range of at least 100 repetitions after 10 warm-up).
CM5.6's A100 runs also give the comparable per-process memory figure CM1.8b lacked (§5).

**Fair-comparison rules** (D11):

1. **f32, full precision.** No TF32 or reduced-precision matmul or convolution anywhere:
   `cubek.toml`'s `allow_tf32 = false` for Burn on cuda; torch's
   `backends.cuda.matmul.allow_tf32 = False`, `backends.cudnn.allow_tf32 = False` and
   `set_float32_matmul_precision("highest")`; Reactant's `PrecisionConfig.HIGHEST` for
   `dot_general` and convolution (its documentation's examples use `HIGH`); MLX's default
   f32 (CM5.1 confirms it has no reduced-precision mode on Metal). Every record names the
   settings it ran with.
2. **Same data and hyperparameters.** The crate's split files, exported once by
   `poisson_parity export`; every stack reads the same normalised arrays, and the same N, s,
   batch, epochs, schedule, loss and optimiser hyperparameters (Adam's β and ε included,
   set explicitly where a stack's default differs). The training split is resident on the device in every stack (as `device_loader`
   does), so s/epoch measures compute and framework overhead, not host I/O.
3. **Same seeds, own RNGs.** Training uses each stack's own initialisation and RNG with
   seeds 42, 43, 44, reported per seed (§1.3: RNGs differ); output parity uses one set of
   weights, the crate's, for every stack.
4. **Warm-up apart.** Compilation, JIT, autotuning and graph capture (Burn's autotune and
   fusion caches, torch's first calls, MLX's lazy graph, Julia's JIT and Reactant's
   `@compile`) are excluded from the medians: the first epoch and the first 10 calls are
   warm-up, reported separately as time to first result.
5. **Timing.** Wall-clock with a device synchronisation at each boundary (Burn's `sync`,
   `torch.cuda.synchronize` / `torch.mps.synchronize`, `mx.eval`, Reactant's result
   materialised); medians with min–max; no host transfer inside a timed operation. A timed
   epoch is the training steps and the test evaluation, as CM1.8's; logging, metrics files
   and checkpoints are outside it in every stack.
6. **Alone on the machine.** One stack at a time. On the VM the GPU is idle before and
   during a run (`nvidia-smi`, the CM1.8 lesson); a run that shares its GPU is marked and
   repeated. On the Mac: mains power, no other heavy process, one run at a time, the
   stacks' seeds interleaved with a cool-down between runs and the order recorded. Burn's
   Metal autotune cache lives in each checkout's `target/` and can change results, so the
   Mac runs use one checkout and record it.
7. **Versions recorded.** Every record names its stack, library and backend versions,
   driver, compiler (rustc, Python, Julia), commit and machine.
8. **One CPU thread count.** CPU runs (Flex, torch's CPU, MLX's CPU, FFTW and Julia) use the
   same number of threads (`RAYON_NUM_THREADS`, `torch.set_num_threads`,
   `JULIA_NUM_THREADS` and `FFTW.set_num_threads`, MLX's own setting where it has one),
   recorded with the run.
9. **Execution mode named.** Each stack's main row is its default mode: Burn as built
   (fusion on the GPU backends), torch eager, MLX without `mx.compile`, Julia through
   Reactant's `@compile` on the GPU (its documented route) and plain Lux on the CPU. A
   compiled mode (`torch.compile`, `mx.compile`) is a second row, never mixed into the first.

**AMD GPUs (optional; the author's request of 2026-12-21, D16).** The same configurations and
operation benchmarks on an AMD GPU, once one is accessible; nothing else in M5 waits on it.
What it needs, read 2026-12-21 from Burn's sources at the pin and the projects' pages:

- **The crate.** `rocm` is not a feature today: `Cargo.toml` says "ROCm and Vulkan are not
  offered either: there is no hardware to test them on" (the feature was commented out on
  2026-10-01 and removed in 2D Phase 4s T1). Burn `0.23.0-pre.2` has a `rocm` feature
  (`burn-rocm`, on `cubecl` `=0.12.0-pre.2` with `hip`), passed to `burn-signal`, so the FFTs
  are offered on it. Enabling it means a `rocm = ["burn/rocm"]` feature, the backend in
  `lib.rs`'s no-backend `compile_error!` and in `utils::backend_features`, and CLAUDE.md's
  backend line; nothing changes for the other backends (constraint 1).
- **ROCm.** `cubecl-hip-sys` 7.14.6085001 loads the HIP libraries (`amdhip64`, `hiprtc`) at
  run time, so a build needs no ROCm; at run time it needs Linux and a ROCm whose HIP version
  it has bindings for: 6.4.0–6.4.3, 7.0.x, 7.1.1, 7.2.1–7.2.4 or 7.14 (older bindings
  deprecated; the version is read from `hipconfig` at build time, else the newest).
- **GPUs.** CubeCL's AMD architecture table (`cubecl-ir` `amd.rs`) knows GCN5 (`gfx900`…),
  CDNA (`gfx908`, `gfx90a`, `gfx94*`) and RDNA1–4 (`gfx101*`, `gfx103*`, `gfx11*`,
  `gfx120*`), with WMMA on RDNA3 and RDNA4.
- **The other stacks.** torch 2.9.0 has ROCm 6.3 and 6.4 wheels, x86_64 Linux only
  (`download.pytorch.org/whl/rocm6.4`), so ROCm 6.4 serves both torch and Burn; Reactant.jl
  documents AMD GPUs (`set_default_backend("rocm")`), so NeuralOperators.jl can run there;
  MLX has no AMD backend (Apple silicon, CUDA and CPU), so it has no AMD column.
- **Precision.** Rule 1 holds: whether CubeK's matmuls or torch's hipBLASLt use a reduced
  f32 mode on the GPU (CDNA3's `xf32`) is checked, and turned off, before any timing.

**Where the code lives** (D12). `tools/bench/`, outside the crate and CI: `torch/` (its own
uv lock at `a6648ee` with `tools/parity`'s pins; the operation benchmarks, and a training
script adapted from `tools/parity/train/train_poisson.py` with `torch.mps.synchronize` on the
Mac, whose `sync` is a no-op off CUDA today; `tools/parity/train/` unchanged), `mlx/` (the MLX FNO port and
its benchmarks; its own uv lock, macOS arm64 only), `julia/` (`Project.toml` and
`Manifest.toml`), a `README.md` with the rules above, and `summarise.py`, one table from
every stack's records (one JSON record schema). The Rust operation and latency benchmarks
are a non-default workspace member, `spikes/ops_bench`, as `spikes/half` (never built by CI;
it depends on the crate by path, so no crate code changes for part 1). Results go to
`docs/operators/results/cm5-*.md`; each stack's FNO is mapped against the crate's in a new
"Other stacks" section of `docs/operators/feature-matrix.md`.

### 10.2 M5: an application of the single-language library

**Decided by the author, 2026-12-21:** an application that shows why a single-language Rust
library is useful; the candidates below are for the author's choice (D15).

- **A. A trained operator inside the crate's own solver, in one process.** The FNO's
  prediction as the initial guess of the Q1 conjugate-gradient solver (solver C,
  `pde::poisson::sparse`, on the same CGL nodes as the labels, so the prediction moves there
  by T_uc as `predict_poisson` does, with no interpolation to the mesh). *Demonstrates:* a
  trained operator and a numerical solver sharing one program, one tensor-to-array path and
  one build, with no Python runtime or model export. It uses the operator as an initial
  guess, not as a preconditioner, so it stays apart from the preconditioning objectives:
  the fitted-residual objective's F0 measured that a HODLR matrix fitted to at most 250
  labels did not precondition the residual (`docs/fitted-residual/results/CF0.2.md`), and
  that track was reopened 2026-12-21 for the data-loss metric form; preconditioning of
  Gauss–Newton is the NTK objective's. *Cost:* two tasks, the Mac only: solver C is test-only today
  (`#[cfg(test)]`), so it gains a warm-start entry behind `datagen` (rlst's `CgIteration`
  already starts from the vector it is given), and an example that runs both solves.
  *Expected, unknown until measured:* `CG_TOL` = 1e-6 is on the relative residual
  ‖b − Ax‖ / ‖b‖, and the Q1 stiffness amplifies the high-frequency part of the FNO's error
  (about 1e-2 relative in error 4) by up to about h⁻², besides the Q1 and collocation
  solutions' own difference (design error 1); so the warm start's initial relative residual
  may be near 1 at n = 257, and the saving small. CM5.8a therefore measures it first (the
  initial relative residual and energy-norm error of the warm start on the test samples), a
  go or no-go for CM5.8b. Cold CG at n = 257 needed 2,998 iterations of 65,025 unknowns in
  Phase 0 T4. *Accepted when:* with one trained run per stage (each n has its own K), on the
  200 test samples at n = 65, 129 and 257, every warm solve meets `CG_TOL`; mean iterations
  at n = 257 fall by at least 25 % (a target, set before the measurement; a miss is reported
  with the measured residuals); the end-to-end time (the FNO's inference plus CG) at n = 257
  is below the cold solve's; the binary links no Python library (`otool -L`, `ldd`) and runs
  under `env -i`.
- **B. One binary on an HPC system with no Python environment.** `train_poisson` and
  `predict_poisson` built on the VM (`--no-default-features --features cuda`), copied to an
  empty directory (the binaries still read and write the checkout's `datasets/` and `runs/`,
  their paths fixed at compile time, so the data stays there) and run under `env -i` on one GPU with the binary, the data, the NVIDIA
  driver and the CUDA toolkit's NVRTC (Burn's cuda backend compiles its kernels at run time
  through cudarc's dynamically loaded `libnvrtc`; two GPUs would also need NCCL, which on the
  VM comes from the Spack environment), each library path named. Without `datagen` the
  training and inference path is pure Rust; `datagen` adds FFTW and LAPACK.
  *Demonstrates:* deployment without an environment; not coupling, and any compiled stack
  can claim part of it. *Cost:* one task, about an hour of the VM. *Accepted when:* the
  copied binaries reproduce CM1.8 arm A's seed-42 error 4 within 10 %, and the report gives
  binary size and time to the first epoch beside `tools/parity/train`'s environment (its
  installed size, its import time).
- **C. WebAssembly or edge inference.** A trained Poisson FNO predicting in a browser,
  through Burn's wgpu backend on WebGPU or Flex compiled to `wasm32`. *Demonstrates:* a
  deployment target Python cannot reach. *Cost:* a spike first (whether the crate without
  `datagen` and Burn's FFTs build and run on `wasm32` and WebGPU), then two tasks.
  *Accepted when:* the test split's predictions in the browser are within D3 of Flex's on
  the same weights, latency reported.
- **D. MPI multi-GPU training.** Phase 9 T2 trains on two GPUs of one node through Burn's
  `all_reduce` (NCCL through cubecl), and at s = 64 two GPUs ran at 0.44× one
  (`docs/poisson2d/phase9/results.md`, the step host-bound). MPI across nodes (an MPI crate
  such as `rsmpi`) runs two ranks on the VM's one node; multi-node needs a cluster the
  objective does not have. *Demonstrates:* HPC coupling. *Cost:* high (an MPI dependency, a
  second gradient-exchange path beside Phase 9's), and on one node it adds nothing Phase 9
  T2 did not show. *Accepted when:*
  two ranks' data-parallel epoch equals one rank's within f32 rounding, scaling reported.
- **E. Coupling with an external Rust boundary-element or FMM code.** `bempp-rs` (BSD-3, last
  push 2025-08-04) or `kifmm` (BSD-3, 2026-04-23): the 3D Laplace objective's operator (face
  data to the harmonic interior, laplace3d CL5) against or warm-starting a BEM solve.
  *Demonstrates:* coupling across Rust libraries. *Cost:* high (third-party APIs, 3D).
  *Accepted when:* the operator's interior field agrees with the BEM solution within the
  operator's test error, and the BEM solve's iterations with and without the warm start.

**Recommendation: A**, with B's no-Python condition in its acceptance. A is the only
candidate that shows what a single language gives beyond deployment (the operator called
inside a solver's loop, with no boundary between them), it is cheap (two tasks, the Mac),
and its criterion is a measurement. B is the cheap fallback; C, D and E are left for later.

**Decided by the author, 2026-12-21 (D15):** B first (one binary on an HPC system with no
Python environment), then A as the second application. C, D and E are not planned.

### 10.3 M5: precision as a cost

**Decided by the author, 2026-12-21:** f16 and TF32 move into M5 from the replication
objective (its D20, which planned AdamW in f16 on Navier–Stokes as CP5.8), as a cost
comparison on the A100 against PyTorch.

- **Problems.** AdamW on Navier–Stokes (`train_navier_stokes`, `OPTIMIZER=adamw`: Li et al.'s
  `fourier_3d.py` as `FNO<5>`, batch 10, lr 1e-3 halved every `EPOCHS / 5` epochs) and on 2D
  Poisson at M5's configuration (§10.1, CM1.8's arm A, p = 0) with AdamW in Adam's place:
  `train_poisson` does not offer `OPTIMIZER=adamw` today (its plain arms are Adam and
  `neuralop-adamw`), so CM5.10 adds `Arm::AdamW` to it, an examples-only change that leaves
  every existing output as it is; the arm brings AdamW's schedule (lr halved every
  `EPOCHS / 5`), as in the other training examples (D17).
- **The crate's three arms.** *f32:* TF32 off, the repository's `cubek.toml` as today.
  *TF32:* CubeK's automatic f32 matmuls in TF32, the spectral contraction and the pointwise
  layers included (both are matmuls); the FFTs stay f32 (they are not matmuls).
  *f16:* `MIXED_PRECISION=1` (library CM1.7h: each training forward in f16 on f32 master
  weights, the spectral layers' FFTs in f32), TF32 off, no loss scale (as replication D20).
- **PyTorch's arms, the same configurations.** *f32:* `allow_tf32` off for matmul and cuDNN;
  *TF32:* both on; *AMP:* `torch.autocast` in f16 with a `GradScaler`, TF32 off. Poisson on
  `neuraloperator`'s FNO configured as the crate's (CM5.3's script); Navier–Stokes on Li et
  al.'s `fourier_3d.py` (`FNO3d`, commit `fd7b0ded5370` of `neuraloperator/neuraloperator`,
  formerly `zongyi-li/fourier_neural_operator`, MIT), the model the crate's
  `examples/train/fourier_3d.rs` reproduces, adapted in `tools/bench/torch/` to the crate's
  arm (D17): decoupled AdamW and the squared relative L² in place of its coupled-L2 `Adam.py`
  and `LpLoss`. Under autocast its FFTs would run in f16, and cuFFT's half path takes only
  power-of-two lengths (the padded time axis is 46), so the AMP arm runs the FFTs in f32,
  as the crate does.
- **Probe first.** Two epochs in each arm of each stack; a full run only for an arm at least
  1.3× faster an epoch than its stack's f32 arm, with a finite loss. Library CM1.7h found
  no speed-up from f16 at s = 64 on cuda, so the Poisson arms may stop at the probe.
- **Reported:** seconds an epoch, peak memory (D14's sampler) and the error reached (Poisson's
  error 4; Navier–Stokes' test relative L²), at equal epochs and at equal wall clock.

**How TF32 is switched per run.** CubeK reads `cubek.toml` (or `burn.toml`'s `[cubek]`
section) by walking up from the working directory, and with no file its `allow_tf32`
defaults to true (`cubek-std` 0.4.0-pre.2, `config.rs`), and it takes the nearest file. So a
TF32 run is the release binary, built in the repository, started from `runs/tf32/`, a
git-ignored directory inside the checkout that holds its own `cubek.toml` with
`allow_tf32 = true`. Inside the checkout, CubeCL's autotune cache stays in the repository's
`target/environment` (it is placed by the outermost `Cargo.toml` above the working directory;
outside any, it would move to the user cache), and the matmul autotune key includes
`allow_tf32` (`cubek-matmul`, `tune_key.rs`), so the two arms never share a kernel choice.
The examples find `datasets/` and `runs/` through `CARGO_MANIFEST_DIR`, fixed at compile
time. The repository's file stays as it is, every other run keeps TF32 off, and
constraint 1 holds. The run name has no
precision tag for TF32, so the arm is recorded beside the run. Two limits: CubeK's
convolutions keep TF32 whatever the file says (`cubek-convolution`, `problem.rs`), and the
FNO's pointwise layers are matmuls (`layers/pointwise.rs`), so the task checks that the f32
arm runs no convolution kernel; and the setting is read once per process.

**Known limit: no Gauss–Newton in f16.** Burn has reverse mode only, so the crate's J v is a
central finite difference with step ∛ε (`gauss_newton::default_rel_step`), whose error is
about ε^(2/3) relative: about 2e-5 in f32, and about 1e-2 even with a step tuned to f16's ε
(2^-10), too coarse for CG's products and the ratio ρ. Today's step is f32's ∛ε (about
4.9e-3) for every dtype but f64, so in f16 the rounding term alone would be about 0.2. Mixed precision also runs on the plain optimiser path only
(`TrainingConfig::validate` refuses it with Gauss–Newton or L-BFGS, library CM1.7h).

## 11. Alternatives considered

- **Adopt `neuraloperator`'s centred weight layout internally:** one layout fewer to convert, but it
  changes CONVENTIONS §5 and every FNO weight file; rejected (Section 1.4).
- **Feature parity only, as a matrix:** cheaper, but names without checked outputs are not
  parity; rejected for the fixture rule.
- **Parity limited to the FNO family plus TFNO and UNO:** the first recommendation of
  2026-11-11; widened by the author the same day to every `neuraloperator` operator and beyond.

## 12. Decisions needed

| ID | Decision | Recommendation |
| --- | --- | --- |
| D0 | This proposal as the plan of record | after review |
| D1 | Reference version | `neuraloperator` main at `a6648ee` (the author, 2026-12-11); 2.0.0 the earlier pin (2026-11-11) |
| D2 | Where the Python side lives | `tools/parity/` in this repository, outside CI, with a lock file; fixtures in `tests/fixtures/parity/` |
| D3 | Output parity tolerance | relative max error ≤ 1e-5 in f32 and ≤ 1e-12 in f64 on the CPU, against the fixture |
| D4 | Shape of the operator trait | a trait with an associated config and input type, generic, no trait objects |
| D5 | Spectral weight layout | keep corners internally (CONVENTIONS §5); convert at fixture load |
| D6 | Order of M2 and M3 | at the M1 gate; default M2 first |
| D7 | Training-parity hardware | one A100 on the VM, as 2D Phase 10 |
| D8 | Fixture size | tiny models only (P ≲ 10⁴), so fixtures stay under about 1 MB each |
| D9 | M5's place | beside M2 and M3 (it needs only M1); CM5.1 at once, the VM runs (CM5.6b) after CM2.2e on the author's go; making the crate fastest is not M5's aim (§1.3) |
| D10 | M5's configurations | 2D Poisson at CM1.8's arm A on every stack (required); 1D Burgers at `train_burgers`'s default (optional); the operation benchmarks at §10.1's shapes |
| D11 | Fair-comparison rules | §10.1's nine rules (f32 without TF32; same data and hyperparameters; own RNGs at seeds 42–44; warm-up apart; synchronised wall-clock over a fixed epoch; alone on the machine; versions recorded; one CPU thread count; execution mode named) |
| D12 | Where M5's code lives | `tools/bench/` (`torch/` with its own lock at `a6648ee`, `tools/parity/train/` left at 2.0.0; `mlx/`, `julia/`, `summarise.py`), outside the crate and CI; the Rust benchmarks in `spikes/ops_bench`; the MLX FNO written here, not taken from a GPL port |
| D13 | Cross-stack parity | outputs on the crate's weights within D3 on each stack's f32 CPU path where the model is the crate's (torch, MLX; not NeuralOperators.jl, whose FNO differs, §10.1), the GPU difference reported; a stack's trained seed-mean error 4 within 10 % of the crate's (CM1.8's rule) before its timings are compared; a stack that misses it keeps its timings in the report, marked with the miss |
| D14 | Peak memory | one external per-process sampler per machine for every stack (NVML's per-process memory on cuda; the process's physical footprint on the Mac, which includes its Metal buffers), at ≥ 10 Hz; library-reported peaks recorded beside, not compared |
| D15 | M5's application | B first, then A (the author, 2026-12-21; recommended A, with B's condition) |
| D16 | The optional AMD GPU task | add it (CM5.9a–b), waiting on access to an AMD GPU; ROCm 6.4 (the version torch 2.9.0 and Burn's HIP bindings share); MLX without an AMD column |
| D17 | Precision as a cost (§10.3) | `Arm::AdamW` added to `train_poisson` (examples only, AdamW's step schedule); PyTorch's Navier–Stokes arm on Li et al.'s `fourier_3d.py` at `fd7b0ded5370` (MIT) adapted in `tools/bench/torch/` (AdamW, squared relative L², FFTs in f32 under AMP), not `tools/petscml/`'s GPL wrapper; PyTorch's AMP with its dynamic `GradScaler` (its standard), the crate's f16 without a loss scale, a `LOSS_SCALE=1024` probe added only if the crate's probe loss is not finite; full runs at seed 42: Poisson 500 epochs, Navier–Stokes to the replication's AdamW baseline budget (24 h) |

## 13. References

`neuraloperator` main at `a6648ee`, and 2.0.0 (tag `2.0.0`); Li et al. (2021), FNO; the 2D design and
`docs/CONVENTIONS.md`. Further operators for M4, verified 2026-11-11 against arXiv:
Fanaskov and Oseledets, Spectral Neural Operators, arXiv:2205.10573; Raonić et al.,
Convolutional Neural Operators, arXiv:2302.01178; Tripura and Chakraborty, Wavelet Neural
Operator, arXiv:2205.02191; Cao, Goswami and Karniadakis, Laplace Neural Operator,
arXiv:2303.10528; Du, Chalapathi and Krishnapriyan, Neural Spectral Methods,
arXiv:2312.05225. For M5, read 2026-12-21: NeuralOperators.jl v0.7.5
(`github.com/SciML/NeuralOperators.jl`), Reactant.jl v0.2.318
(`github.com/EnzymeAD/Reactant.jl`), MLX v0.33.0 (`github.com/ml-explore/mlx`), `bempp-rs`
(`github.com/bempp/bempp-rs`), `kifmm` (`github.com/bempp/kifmm`).

## Appendix A. Revision history

- **Draft 0.1 (2026-11-11).** First draft: scope (every 2.0.0 operator and operators
  beyond it, the author's choice of 2026-11-11), the wireframes of Section 4, milestones
  M0–M4, decisions D0–D8.
- **Draft 0.2 (2026-12-09).** The M0 gate's corrections, signed off by the author
  2026-12-09 (`docs/operators/gates/M0.md`, Q3): §3's table (batch norm; `data/transforms`,
  `mpu`, `utils.py`; 2.0.0's Burgers is space-time; `UNO` and `CODANO` not in `get_model`);
  §6.1 (no name and no save or load on the trait); §7 (M0 measured); §8 R4 (met by D4).
  The plan is unchanged.
- **Draft 0.2, amended 2026-12-09.** The M1 gate's corrections, signed off by the author
  2026-12-09 (`docs/operators/gates/M1.md`, Q3): §5 (CM1.8b without a comparable peak-memory
  figure); §7 (M1 measured). D6 signed off: M2 before M3. The plan is unchanged.
- **Draft 0.3 (2026-12-16).** The reference is `neuraloperator` main at `a6648ee` in place of 2.0.0
  (D1, amended by the author 2026-12-11); the correction signed off by the author 2026-12-16
  (`docs/operators/tasks/CM2.0g.md`, question 2): the recommendation, §1.1, §1.2 (main's new
  models and TensorGRaD), §2, §3 (the table at main), §4's diagram labels, §5 (CM1.8 a result
  against 2.0.0), §6.2–6.4, §7, §8 R2 and R3, §9, §11, D1 and §13. The milestones are unchanged.
- **Draft 0.4 (2026-12-21).** Milestone M5, the author's request of 2026-12-21: comparisons
  with `neuraloperator` on PyTorch, MLX and NeuralOperators.jl (§10.1), and one application of
  the library (§10.2, candidates A–E). Changed: the header, §1.2, §1.3, §4.2's diagram, §7
  (M5's estimate), §8 (R6–R9), §9 (optimisers; 2D solver C), §10, §12 (D9–D15, open) and
  §13. D9–D14 signed off 2026-12-21 (the author), as recommended; D15 open. Amended the same
  day: the optional AMD GPU task (§10.1, CM5.9a–b), R9 and D16, the author's request of
  2026-12-21. D15 (B, then A) and D16 (ROCm 6.4) signed off 2026-12-21 (the author). Then
  §10.3, precision as a cost on the A100 (CM5.10), moved from the replication objective's
  D20 at the author's decision of 2026-12-21, and D17, signed off 2026-12-21 (the author), as recommended. M0–M4 are unchanged.
