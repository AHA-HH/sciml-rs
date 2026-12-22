# Neural operator library roadmap

The tasks of `docs/design/neural-operator-library.md` (draft 0.4), Section 10, in the order
they are taken. The proposal is the full record: where a task's *Done when* and the
proposal differ, the proposal wins. Progress is logged in `docs/operators/progress.md`;
each task's plan is `docs/operators/tasks/<ID>.md`, written when it starts; each
milestone's gate report is `docs/operators/gates/<milestone>.md`; the feature matrix is
`docs/operators/feature-matrix.md`.

Status: **M0 runnable.** Draft 0.1 written 2026-11-11; D0 signed off 2026-11-24 (draft 0.1
as the plan of record); CM0.1 and CM0.2 done 2026-11-24; CM0.3 done 2026-11-24 (D4 signed
off): once it is merged the optimisers tasks that change `training/` may start. CM0.4 done
2026-11-25 (the registry). D3 signed off 2026-11-25, and the CM0.3 test-import question
answered (moving imports is not editing a test). CM0.5 done 2026-11-25 (the parity harness);
CM1.1 done 2026-11-25 (legacy spectral convolution parity, 1D to 3D). CM1.6 split 2026-11-25
into CM1.6a–c; CM1.6a done 2026-11-25 (finite differences, H1, Hdiv, quantile, MSE). CM1.3
split; CM1.3a done 2026-11-25 (the block parts). D5 signed off 2026-11-25. CM1.6b done
2026-11-25 (the aggregators). CM1.2 done 2026-11-25 (the centred layer, separable, modes
below the stored maximum). CM1.3b done 2026-11-25 (the FNO's block options; FNO outputs
unchanged bit for bit). CM2.5 done 2026-11-26 (the equation losses, PINO; independent of
D6). CM1.4 done 2026-11-26 (embeddings, lifting and projection ratios; FNO outputs
unchanged bit for bit). CM1.6c done 2026-11-26 (Fourier and point-cloud derivatives). CM1.5
split 2026-11-26 into CM1.5a–d; CM1.5a done 2026-11-26 (2.0.0's whole `FNO` within D3; FNO
outputs unchanged bit for bit). CM3.6 split 2026-11-27 into CM3.6a–b; CM3.6a done 2026-11-27
(the Tensor GaLore projector for real tensors, not wired into training). CM0.6 done
2026-11-27 (one name per concept: the FNO wrappers retired; FNO outputs, Adam, Gauss–Newton
and L-BFGS, unchanged bit for bit); CM0.7 added (retire `Operator::NAME`, the author's
decision of 2026-11-27). CM1.5c done 2026-11-27 (batch norm and 2.0.0's `fno_skip=None`;
FNO outputs unchanged bit for bit). CM1.5b done 2026-11-27 (domain padding, resolution
scaling, `resample`; FNO outputs unchanged bit for bit). CM3.6b done 2026-11-27 (complex
tensors: host Jacobi SVD, gesdd's phase and tensorly's rule; parity up to phase where
2.0.0's factors are ill-conditioned). CM0.7 done 2026-11-27 (`Operator::NAME` retired, the
name is `OperatorConfig::KIND`; FNO outputs unchanged bit for bit). CM3.6c done 2026-11-27
(the projector's periodic factor refresh, opt-in, off by default; 2.0.0's parity unchanged).
CM1.5d split 2026-11-27 into CM1.5d–f; CM1.5d done 2026-11-27 (the FNO's config rule, one
padding, one grid builder; FNO outputs unchanged bit for bit). CM1.5f done 2026-11-27 (the
parity harness: one biased layer, conversions passed to `load_into`, `Fno1dRef` retired, no
map hook; test code only). CM1.5e done 2026-11-27 (the spectral layer split, the FFTs in
`utils/fft.rs`; FNO outputs unchanged bit for bit). CM2.4's *Needs: M1* waived by the author
2026-12-02; CM2.4 split into CM2.4a–b; CM2.4a done 2026-12-02 (Fourier continuation,
`FCLegendre` and `FCGram`; FNO outputs unchanged bit for bit). CM2.4b done 2026-12-02
(`FourierDiff`'s Fourier continuation, low-pass filter and mixed derivatives; FNO outputs
unchanged bit for bit). CM1.7 split 2026-12-02 into CM1.7a–e; CM1.7a done 2026-12-02
(2.0.0's AdamW without GaLore; FNO outputs unchanged bit for bit). CM1.7b done 2026-12-03
(AdamW's GaLore options; FNO, SOAP and AdamW outputs unchanged bit for bit). CM1.8 split
2026-12-03 into CM1.8a–b; CM1.8a done 2026-12-03 (the training-parity harness; FNO outputs
unchanged bit for bit). CM1.8a's questions answered 2026-12-03: the batch-sum loss signed
off; arm B's initialisation by option (B), CM1.8c added before CM1.8b. CM1.7d done
2026-12-03 (multigrid patching, bit for bit as 2.0.0; new code only). CM1.8c done
2026-12-03 (2.0.0's spectral initialisation, set by the neuralop preset; the only parameter
whose initial distribution differed; FNO outputs unchanged bit for bit). CM1.7c split
2026-12-03 (CM1.7f the trainer wiring) and done 2026-12-03 (2.0.0's incremental mode and
resolution schedules; FNO outputs unchanged bit for bit). CM1.7f done 2026-12-04 (the
schedules in `training_loop`, checkpointed and resumed; FNO outputs unchanged bit for bit).
CM2.4c done 2026-12-04 (`losses/differentiation` split by type, one 1D spectral
kernel; `FourierDiff` outputs unchanged bit for bit). Next CM1.8b's VM runs on the author's
go; optimisers CO1.6 may take `training/`. CM1.7e done 2026-12-08: the half-precision
spike (PR #232; Flex, Metal and cuda: half works with the FFTs in f32);
the split into CM1.7e, CM1.7g and CM1.7h and its five questions signed off 2026-12-07.
CM1.8b done 2026-12-08 (the
12 runs of 2026-12-04: training parity met on both arms, crate − 2.0.0 error 4 +1.9 % and
−3.4 %; the crate 7–8× slower per epoch on cuda, Burn 0.23's known cost); with it CM1.8.
CM1.7g done 2026-12-08 (`fno_block_precision`: `BlockPrecision` on the spectral layer,
2.0.0's cuda `half` and `mixed`, layer ≤ 9.6e-4 within 2e-3, FNO ≤ 5.7e-5 within 2e-4 (tightened
2026-12-08); FNO outputs
unchanged bit for bit). CM2.1's *Needs: M1* waived by the author 2026-12-08;
CM2.1 split into CM2.1a–b; CM2.1a done 2026-12-08 (Tucker, CP and TT weights in
`SpectralConv`, output and gradients within D3 of 2.0.0; FNO outputs unchanged bit for bit;
one contraction and no second registry kind, both signed off 2026-12-08). M0's
gate closed 2026-12-09 (`gates/M0.md`; the author's answers to its four questions: proposal
draft 0.2, CM0.8 and the optional CM0.9 added, M0's F5, F10 and F3/F11 to the M1 gate's
tidy). CM1.7h done 2026-12-09 (`TrainingConfig::mixed_precision`: per-epoch losses within
6e-3 of f32's, 4.4e-3 on cuda; no speed-up at s = 64 on cuda or Metal; FNO outputs
unchanged bit for bit); with it CM1.7 and every task of M1. M1's gate closed 2026-12-09
(`gates/M1.md`; the author's answers to its four questions: the three missing `FNO` options
do not block, D6 signed off (M2 first, CM3.1's spike alongside on a waiver), the corrections
applied, CM1.9a, CM1.9b and the optional CM2.8 added, M0's F5 into CM0.8). CM1.9c done 2026-12-09 (two flaky tests on
fixed inits). CM1.9d done
2026-12-09 (`grid_controls_*` on fixed weights; test code only). CM1.9a done 2026-12-10
(`fno_bit_identity` dumps the neuralop preset, a sweep of M1's options and a `NeuralopAdamW`
epoch; test code only). CM2.1b done 2026-12-10 (`FNOConfig::factorization`, `rank`,
`with_tfno_defaults` under kind `"fno"`: 2.0.0's 2D `TFNO`, output 2.9e-7, gradients ≤ 1.1e-6;
`ComplexTensor` in `utils::complex`; FNO outputs unchanged bit for bit). CM0.8 done 2026-12-10 (one
generic model-config reader and resume, `OperatorConfig` beside `Operator`, `Model<R>` removed,
the FNO's spectral hooks behind `SpectralLayers`; FNO outputs unchanged bit for bit). CM0.9 done 2026-12-10
(test code and Python only: the parity helpers as `pub mod`, no `dead_code` allow, in place
of a test-support crate (the author's answer); one fixture writer, `tools/parity/fixtures.py`,
every CPU generator's `--check` bit for bit; `generate_precision.py --check` on cuda in CM2.0b2). CM1.9b split into b1–b4 2026-12-10 (the author's
answers). CM1.9b1 done 2026-12-10 (one `forward_flat`, one `run_loop`, one generic order,
`TrainingConfig::validate` and `one_device_only`, the incremental schedules through serde, every
float as its bits; FNO outputs unchanged bit for bit). CM1.9b4 done 2026-12-10 (one
`PoissonConfig::for_stage` for the three Poisson examples, the examples' configs checked by
`validate` in `create_run`, decay 0 under SOAP and `NeuralopAdamW`, `TrainingComponents`
carrying its config; FNO outputs unchanged bit for bit). CM1.9b2 done 2026-12-10 (`FNOConfig` in
`models/fno/config.rs`, one `Activation` in `layers/` for the FNO and `ChannelMlp`; the large-grid
precision test's flake a draw in its bound's tail, 1 in 200, now on fixed weights; FNO outputs
unchanged bit for bit). CM1.9b3 done 2026-12-10 (`FNO::forward_with_layer_output_shapes`,
`BlockMlpConfig::dropout`, each within D3 of 2.0.0 and the dropout's masks by their statistics;
`tfno2d_max_modes` under `max_n_modes`; an odd centred count under a larger `max_n_modes` found not
representable, recorded as a limit (the author, 2026-12-11), and an incremental schedule reaching
one rejected by `TrainingConfig::validate`; FNO outputs unchanged bit for bit).
CM1.9b done with it (all four parts). The author's decision of 2026-12-11: the
library's parity moves from the 2.0.0 tag to `neuraloperator` main at `a6648ee` (D1 amended);
CM2.0 added ahead of CM2.2. CM2.0a done 2026-12-14 (the 2.0.0 → main review; CM2.0 split into
CM2.0a–g; the preset decided by the author 2026-12-14; CM2.9, CM2.10, CM3.7 and CM3.8 added for
main's new items; its questions 1–6 answered by the author 2026-12-14, the pin approved).
CM2.0b done 2026-12-14 (the CPU fixtures at main, three kept at 2.0.0 until CM2.0c; the cuda
fixtures moved to CM2.0b2, the author 2026-12-15).
CM2.0c done 2026-12-15 (the spectral layer at main: odd grid extents within D3, the limit
removed; the Hermitian default a known difference; no file in `src/`).
CM2.0f done 2026-12-15 (`ic_loss` is main's `ICLoss`: every channel, against the label, any
spatial rank; FNO outputs unchanged bit for bit).
CM2.0e done 2026-12-15 (main's GaLore refresh, warm start and sweep cap as options, the defaults
2.0.0's; FNO outputs unchanged bit for bit).
CM2.0d done 2026-12-15 (main's `conv_bias_kernel` and `norm_groups` on `FNOConfig`, within D3
of main; FNO outputs unchanged bit for bit).
CM2.2 split 2026-12-16 into CM2.2a–e (signed off); CM2.2a done 2026-12-16 (#302; `FNOConfig::init`'s
option checks in one `validate`; FNO outputs unchanged bit for bit).
CM3.1 done 2026-12-16, beside M2 (the spherical harmonic transform spike, `spikes/sht/REPORT.md`:
f32 within D3 of torch_harmonics on Flex and Metal; no file in `src/`).
CM2.0g done 2026-12-16 (the matrix, the parity README, `CLAUDE.md` and the proposal, draft 0.3, at
main; not waiting for CM2.0b2, the author, 2026-12-16).
CM2.0b2 done 2026-12-16 (the cuda fixtures at main: 1D bit for bit 2.0.0's, 2D within D3, the
difference #702's inverse; no file in `src/`); with it CM2.0.
CM2.2b done 2026-12-16 (one block forward on borrowed parts, and `FNOBlock`, a block with its own
widths, within D3 of main; FNO outputs unchanged bit for bit). CM2.3 split 2026-12-18 into CM2.3a–d
(the author's answers to its five questions, (a) each); CM2.3a done 2026-12-18 (main's
finite-difference and equidistant DISCO convolutions within D3 in f32 and f64; FNO outputs unchanged
bit for bit).
CM2.2c done 2026-12-18 (main's `UNO` of `FNOBlock`s, 1D–3D within D3 of main; a 2D UNO trains on
Flex only, Burn's GPU backends having no bicubic backward; FNO outputs unchanged bit for bit). The
author's answers 2026-12-18 (`tasks/CM2.2c.md`): CM2.2f, a resize with a GPU backward for the UNO's
skips, before CM2.2e; CM2.3b starts with the shared-code step.
CM2.3b split 2026-12-18 into CM2.3b1 (the shared code) and CM2.3b2 (the LocalNO); CM2.3b1 done
2026-12-18 (the domain padding, the coordinate channels and the layout permutes in `layers/`; FNO
outputs unchanged bit for bit).
CM2.2d done 2026-12-18 (kind `"uno"` in the registry and the trainer, `train_poisson`'s `MODEL=uno`,
main's UNO Darcy example, and `predict_poisson`; a UNO run trains, resumes and is scored from its
run directory; FNO outputs unchanged bit for bit).
CM2.2f done 2026-12-18 (the UNO's 2D resizes as matrix products, so a 2D UNO trains on every
backend; FNO outputs unchanged bit for bit).
CM2.2e done 2026-12-21 (the UNO's benchmark run: on 2D Poisson at the Phase 5 baseline, mean
error 4 2.1× lower than the FNO's with 0.59× the parameters, at 1.89× the time per epoch; one seed).
With it CM2.2.
M5 added 2026-12-21 at the author's request (proposal draft 0.4, §10.1–10.3): comparisons
with `neuraloperator` on PyTorch, MLX and NeuralOperators.jl, and two applications of the
library; CM5.1–CM5.10 below. D9–D14 signed off 2026-12-21 (the author), as recommended; D15
(the application) signed off the same day (B first, then A), D16 (ROCm 6.4) too. The
optional AMD GPU task CM5.9a–b added 2026-12-21 at the author's request, and CM5.10
(precision as a cost, moved from the replication objective's D20); D17 signed off 2026-12-21 (the author), as recommended.
CM2.3b2 done 2026-12-21 (main's `LocalNO` 1D–3D within D3 of main, gradients against main's
f64 evaluation, the author's answer (a); FNO outputs unchanged bit for bit).
CM5.1 done 2026-12-22 (the stacks' versions and machines, the matrix's "Other stacks", the
protocol and record schema in `tools/bench/README.md`); its sign-off, the stacks' column per
machine, is asked in its PR.
Next: CM5.2–CM5.5, once CM5.1 is signed off and merged; CM2.3c and CM2.3d wait for the author.

## How to read this file

- `- [ ]` is open, `- [x]` done. The tick is part of the task's own pull request.
- A task is **runnable** when it is open, has no branch or open PR, and everything in its
  *Needs* is done: tasks ticked on `main`, decisions signed off below. Every task also
  needs **D0**.
- `/next-task` (`.claude/skills/next-task`) takes the first runnable task in the order of
  this file unless the author names one; `/milestone-gate` closes a milestone by writing
  its gate report and changing its `**Gate:**` line to `**Gate (closed <YYYY-MM-DD>):**`.
- A task too big for one reviewable PR is split here into lettered sub-tasks (CM1.3a,
  CM1.3b) before it starts.
- Task IDs are `CM<milestone>.<n>`; milestones are M0–M5. In prose elsewhere, name the
  objective with the number ("library CM1.2").
- *Machines* names what a task's runs need besides the Mac; *Sign-off* marks a task whose
  PR ends with questions for the author.
- **Constraint 1** applies to every task: every existing FNO output stays bit for bit
  identical (proposal §1.4), the neuralop preset included: it follows main and changes no
  output (D1's note of 2026-12-14).
- **Every operator task** follows the recipe of proposal §6.4 and ends by setting its
  feature-matrix row.

## Decisions

The proposal's Section 12. Recorded when the author takes them:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | Draft 0.1 of the proposal as the plan of record | after review | – | every task | signed off 2026-11-24: draft 0.1 as the plan of record |
| D1 | Reference version | `neuraloperator` 2.0.0 | – | CM0.1 | signed off 2026-11-11: "its neuraloperator and the major release 2.0.0"; amended 2026-12-11 by the author: the reference version is `neuraloperator` main at `a6648ee` (2026-10-17, "Conditioning Refactored (#739)"), 2.0.0 the earlier pin. Preset, the author 2026-12-14 (CM2.0a): `FNOConfig::with_neuralop_defaults` follows the new pin's default FNO; after CM2.0a's answer 6 (b) and the new options' defaults it changes no output today, so no exception to constraint 1 (the author 2026-12-14, decision A2; a later CM2.0 task that finds a preset output that would change asks the author then); CM1.8's training parity stands as a 2.0.0 result; the crate's own FNO unchanged. The pin, the author 2026-12-14 (CM2.0a Q4): `tools/parity` on a git dependency on `a6648ee` (with `setuptools<80`), in CM2.0b; CM2.0a's questions 1–6 answered the same day (`tasks/CM2.0a.md`) |
| D2 | Where the Python side lives | `tools/parity/`, outside CI, lock file; fixtures in `tests/fixtures/parity/` | – | CM0.2 | signed off 2026-11-24: as recommended (`tools/parity/`, outside CI, lock file; fixtures in `tests/fixtures/parity/`) |
| D3 | Output parity tolerance | rel. max error ≤ 1e-5 (f32), ≤ 1e-12 (f64), CPU | CM0.5 | CM1.1 | signed off 2026-11-25: as recommended (relative max error ≤ 1e-5 in f32, ≤ 1e-12 in f64, on the CPU); amended 2026-11-25 by the author (CM0.5, #148): the error is max |a − e| / max |e| over the tensor; f32 parity on the CPU suffices for M1 while Flex's f64 `rfft` uses f32 twiddles (`upstream/burn/flex-f64-fft-f32-twiddles`), each f64 test `#[ignore]`d with its measured error recorded |
| D4 | Shape of the operator trait | trait with associated config and input type, generic | CM0.3 | CM0.3 | signed off 2026-11-24: option A as recommended (a generic trait with associated config and input types, static dispatch, no trait objects; `docs/operators/tasks/CM0.3.md`) |
| D5 | Spectral weight layout | corners internally; convert at fixture load | – | CM1.2 | signed off 2026-11-25: A, as recommended (corners internally, CONVENTIONS §5 unchanged; 2.0.0's centred weights converted at fixture load, FFT norm and mode counts included). A centred layout may come later only as an opt-in option, off by default, in its own task, if a need (PyTorch checkpoint interchange) or a measured gain appears |
| D6 | Order of M2 and M3 | at the M1 gate; default M2 first | M1 gate | CM2.1, CM3.1 | signed off 2026-12-09 (M1 gate, Q2): M2 first, as recommended; CM3.1's spike may run beside M2 on a waiver; within M2 CM1.9a, CM2.1b, CM1.9b, CM0.8, CM2.2, CM2.6, CM2.7, then CM2.3 last |
| D7 | Training-parity hardware | one A100 on the VM | – | CM1.8 | signed off 2026-11-27: as recommended, one A100 on the VM |
| D8 | Fixture size | tiny models, under about 1 MB per fixture | CM0.2 | CM0.2 | signed off 2026-11-24: as recommended (tiny models, P ≲ 10⁴, under about 1 MB per fixture) |
| D9 | M5's place | beside M2 and M3 (needs only M1); CM5.1 at once, the VM runs after CM2.2e on the author's go; making the crate fastest not M5's aim | – | CM5.1 | signed off 2026-12-21 (the author), as recommended |
| D10 | M5's configurations | 2D Poisson at CM1.8's arm A on every stack (required); 1D Burgers at `train_burgers`'s default (optional); operation benchmarks at the proposal's §10.1 shapes | – | CM5.1 | signed off 2026-12-21 (the author), as recommended |
| D11 | Fair-comparison rules | the proposal's §10.1, nine rules | – | CM5.1 | signed off 2026-12-21 (the author), as recommended |
| D12 | Where M5's code lives | `tools/bench/` (`torch/` with its own lock at `a6648ee`, `tools/parity/train/` left at 2.0.0; `mlx/`, `julia/`, `summarise.py`), outside the crate and CI; Rust benchmarks in `spikes/ops_bench`; the MLX FNO written here | – | CM5.1 | signed off 2026-12-21 (the author), as recommended |
| D13 | Cross-stack parity | outputs on the crate's weights within D3 on each stack's f32 CPU path where the model is the crate's (torch, MLX; not NeuralOperators.jl), GPU differences reported; trained seed-mean error 4 within 10 % of the crate's before timings are compared; a miss keeps its timings, marked | CM5.1 | CM5.3 | signed off 2026-12-21 (the author), as recommended |
| D14 | Peak memory | one external per-process sampler per machine for every stack (NVML on cuda, physical footprint on the Mac), ≥ 10 Hz; library-reported peaks beside, not compared | CM5.1 | CM5.2 | signed off 2026-12-21 (the author), as recommended |
| D15 | M5's application | A: the FNO as the initial guess of the crate's Q1 CG solver, one binary, no Python (proposal §10.2) | – | CM5.8 | signed off 2026-12-21 (the author): B first (one binary on an HPC system with no Python environment), then A as the second application |
| D16 | The optional AMD GPU task | add it (CM5.9a–b), waiting on access to an AMD GPU; ROCm 6.4; MLX without an AMD column | – | CM5.9a | signed off 2026-12-21 (the author), as recommended (ROCm 6.4) |
| D17 | Precision as a cost | `Arm::AdamW` added to `train_poisson` (examples only, AdamW's step schedule); PyTorch's Navier–Stokes arm on Li et al.'s `fourier_3d.py` (`fd7b0ded5370`, MIT) adapted in `tools/bench/torch/` (AdamW, squared relative L², FFTs in f32 under AMP); PyTorch AMP with its dynamic `GradScaler`, the crate's f16 without a loss scale (`LOSS_SCALE=1024` probed only on a non-finite loss); full runs at seed 42 (Poisson 500 epochs, Navier–Stokes the replication's 24 h AdamW budget) | – | CM5.10 | signed off 2026-12-21 (the author), as recommended |

## M0: Foundations

**Gate (closed 2026-12-09):** the stack is model-agnostic with the FNO unchanged; a fixture
round trip works; the feature matrix is verified. Report `docs/operators/gates/M0.md`.
Signed off by the author 2026-12-09, all four recommendations accepted: Q1 the "not planned"
rows (`mpu`, `web_utils`, the W&B helpers, `partialclass`) stay so; Q2 (a) datasets with
the first operator that needs each, (b) the base transforms not planned, (c) `spectrum_2d`
and the rank utilities not planned; Q3 the four corrections applied as proposal draft 0.2
with an Appendix A line; Q4 CM0.8 "Connect the registry to the stack" (F2, F4, F1), placed
before the first task that adds a second model kind (CM2.1b if TFNO gets its own kind, else
CM2.2), F5, F10 and F3/F11 into the M1 gate's tidy, F7 and F8 as one optional test-only
task (CM0.9).

- [x] **CM0.1 Feature matrix at 2.0.0.** Fill `feature-matrix.md` from the tag's source
  (every public model, layer, loss, training feature and dataset, with its options and
  defaults). *Done when:* every row has a status and a source path, checked by an agent
  independent of the writer. *Needs:* D1. Done 2026-11-24: plan `docs/operators/tasks/CM0.1.md`.
- [x] **CM0.2 Pinned Python environment and fixture generator.** `tools/parity/`:
  `neuraloperator` 2.0.0 with torch, tensorly, tltorch and torch_harmonics pinned in a
  lock file; a generator writing weights, input and output of a named configuration to
  `.npz`. *Done when:* a 1D and a 2D FNO fixture written, sizes within D8. *Needs:* D2,
  D8. Plan `docs/operators/tasks/CM0.2.md`; environment and generator `tools/parity/`
  (README); fixtures `tests/fixtures/parity/fno{1d,2d}_{f32,f64}`. Done 2026-11-24.
- [x] **CM0.3 The operator trait and a generic stack.** Proposal §6.1: trainer, evaluate,
  `predict_host`, checkpoints, the epoch observer, the run directory's weights and the
  Gauss–Newton residual generic over the trait; `FNO<R>` implements it. *Done when:* every
  existing test passes unedited, and a fixed FNO forward and one Phase 5 epoch are bit for
  bit unchanged. *Needs:* D4. *Sign-off:* D4. Done 2026-11-24: plan
  `docs/operators/tasks/CM0.3.md`; `models/operator.rs`; bit identity
  `tests/fno_bit_identity.rs`, compared against `main` by `/verify`.
- [x] **CM0.4 The registry.** Proposal §6.2: `kind` in `model_cfg.json`, absent meaning
  the FNO. *Done when:* every existing run directory loads unchanged; a model builds by
  name. *Needs:* CM0.3. Also the MLflow export's
  model config (`tracking/builder` reads `model_cfg.json` as `FNOConfig`; CM0.3 left it).
  Done 2026-11-25: plan `docs/operators/tasks/CM0.4.md`; `models/registry.rs`.
- [x] **CM0.5 The parity harness.** A test helper that loads a fixture by parameter-name
  map into a module and compares outputs (and gradients) within D3. *Done when:* the
  CM0.2 1D fixture passes through a hand-written map. *Needs:* CM0.2, D3.
  *Sign-off:* D3. Done 2026-11-25: plan `docs/operators/tasks/CM0.5.md`;
  `tests/parity_common/` (harness, and `fno1d`: 2.0.0's 1D FNO mirrored in test code),
  `tests/parity_fno1d.rs` (f32, 3.5e-7), `tests/parity_fno1d_f64.rs` (`#[ignore]`d: Flex's
  f64 `rfft`, 1.2e-8). No fixture carries gradients yet; `assert_parity` takes any tensor.
  Follow-ups: `NpzFileReader::names()` so the harness opens a fixture once (CM0.6); read
  the sidecar `.json` (dtype, `complex_params`) once a JSON dev-dependency is agreed, and
  build the grid as 2.0.0 does (f32, then cast) before a non-power-of-two f64 fixture
  (CM1.1); a shared `flex_f64` helper with `tests/gauss_newton_f64.rs` and a generated map
  per block (CM1.5).
- [x] **CM0.6 Tidy after the generic stack.** The CM0.3 code-quality review's findings
  (`docs/operators/progress.md`, CM0.3): one name per concept for the FNO wrappers
  (`train_fno`, `build_training_components`, `load_fno`, `checkpoint`, `Checkpoint`) and
  their generic twins (keep, deprecate or retire); `FnoResidual` renamed for any operator;
  the `#[cfg(test)]` imports that keep the old test modules' `use super::*` compiling
  moved into those modules; `training/trainer.rs`'s test module split out. *Done when:*
  the same bit-identity check as CM0.3 passes against `main`. *Needs:* CM0.3, and the
  author's answer on whether moving a test module's imports edits a test (CM0.3 PR):
  answered 2026-11-25, it does not; moving the `#[cfg(test)]` imports into their test
  modules is allowed. Done 2026-11-27: plan `docs/operators/tasks/CM0.6.md`; the FNO
  wrappers retired for the generic names (`train`, `build_components`,
  `RunDir::load_model`, `RunDir::checkpoint_of`, `OperatorCheckpoint<M>`),
  `EpochObserver<'a, M>`, `GridResidual`, the four test imports in their modules,
  `NpzFileReader::names()` (CM0.5's follow-up); `tests/fno_bit_identity.rs` gains an
  L-BFGS epoch, its four dumps identical to `main`. The test module split was done by
  optimisers CO1.5 (#176, `training/trainer/tests.rs`); CO1.5's review findings on that
  file are the optional task CO1.6, not CM0.6's. The PR's two questions, answered by the
  author 2026-11-27: `Operator::NAME` (CM0.4's F3) is retired, in CM0.7;
  `TrainingComponents`' `M = FNO<R>` default (CM0.6's review F1) is dropped with CO1.6's
  move of `train_built` (`docs/optimisers/roadmap.md`).
- [x] **CM0.7 Retire `Operator::NAME`.** CM0.4's code-quality F3: `NAME` is always its
  config's `OperatorConfig::KIND`, a second name for one concept. The author's decision of
  2026-11-27 (CM0.6, #180): retire it in favour of `OperatorConfig::KIND`, as a follow-up.
  *Done when:* `Operator` has no `NAME`; its readers use `<M::Config as
  OperatorConfig>::KIND`; root `CLAUDE.md` and `feature-matrix.md` say so; the CM0.3
  bit-identity check passes against `main`. *Needs:* CM0.6. Done 2026-11-27: plan
  `docs/operators/tasks/CM0.7.md`; review
  `docs/code-quality/thermo-nuclear-review-2026-11-27-operators-cm0-7.md` (local).

## M1: The FNO family

**Gate (closed 2026-12-09):** 2.0.0's `FNO` with its defaults and every option passes output parity; H1 and
the aggregators exist; one training-parity run on the 2D Poisson baseline. Report
`docs/operators/gates/M1.md`. Signed off by the author 2026-12-09, all four recommendations
accepted: Q1 "every option" read as every option but `complex_data`, `forward`'s per-layer
`output_shape` list and `channel_mlp_dropout`, which do not block (the last two into CM1.9b,
`complex_data` the optional CM2.8 behind a spike); Q2 D6, M2 first, CM3.1's spike alongside
on a waiver; Q3 the corrections applied (proposal §5 and §7, this line, the feature matrix);
Q4 CM1.9a before CM2.1b, CM1.9b after it (M0's F10 and F3/F11, the review's F2, F10, F3,
F12, F13), M0's F5 as a `SpectralLayers` hook in CM0.8.

- [x] **CM1.1 Legacy spectral convolution parity.** 2.0.0's corner-layout layer against
  `SpectralConv`, 1D to 3D. *Needs:* CM0.5. Done 2026-11-25: plan
  `docs/operators/tasks/CM1.1.md`; fixtures `legacy_spectral_conv{1,2,3}d_{f32,f64}`;
  `tests/parity_legacy_spectral_conv.rs` (f32, ≤ 4.7e-7), `_f64.rs` (`#[ignore]`d: 2.0.0's
  legacy spectrum is `cfloat`, so its f64 reference is f32-accurate, ≤ 2.9e-7). CM0.5's
  sidecar and grid follow-ups did not arise (no complex parameters in the sidecar, no grid
  in a bare layer): they pass to CM1.2 and CM1.5.
- [x] **CM1.2 Centred layout, separable, `max_n_modes`.** The weight converter of proposal
  §6.3; separable weights; mode truncation below the stored maximum. *Needs:* CM1.1, D5.
  Done 2026-11-25: plan `docs/operators/tasks/CM1.2.md`; `SpectralConv::new_separable` and
  `with_modes`; the converter `centred_to_corners` at fixture load
  (`tests/parity_common/centred_conv.rs`); fixtures `spectral_conv*_{f32,f64}`;
  `tests/parity_spectral_conv.rs` (f32, ≤ 4.0e-7), `_f64.rs` (`#[ignore]`d, ≤ 2.8e-7). Not
  representable in corners: a grid of odd extent on a non-last axis (2.0.0 shifts its output
  spectrum by one bin there), and the cases the plan lists. For CM1.5: wire `separable` and
  `max_n_modes` into `FNOConfig` (off by default), and run FNO parity on even grids only.
  For CM1.8: an odd centred mode count's zero row is a trainable weight, so training parity
  at odd counts needs it masked (or even counts only). Code-quality follow-ups for CM1.5: one
  shared `#[path]` file for the biased test layer of
  `legacy_conv.rs` and `centred_conv.rs`; converted arrays passed to `load_into` so
  `Fixture`'s fields are private again; `layers/spectral_convolution.rs` (now over 1,000
  lines with its tests) split as `optim/soap/` is.
- **CM1.3 Block parts.** Channel MLP; linear, identity and soft-gating skips;
  instance, group and AdaIN norms; pre-activation; the activation choice. *Needs:* CM1.1.
  Split 2026-11-25 (parts in `layers/`, then the FNO's block options):
  - [x] **CM1.3a The parts.** `ChannelMlp` (2.0.0's `ChannelMLP`), the skips of
    `skip_connection` (identity, linear, soft-gating) and `AdaIn` in `layers/`; the
    activation choice as Burn's `ActivationConfig`; instance and group norm as Burn's
    `InstanceNorm` and `GroupNorm`. *Done when:* each part (Burn's norms and activations
    included) matches a 2.0.0 fixture of its own within D3, in f32 and f64, across 1D to 3D;
    nothing under `models/` or `training/` changes. *Needs:* CM1.1. Done 2026-11-25: plan
    `docs/operators/tasks/CM1.3a.md`; `tests/parity_block_parts{,_f64}.rs` (f32 ≤ 1.9e-7,
    f64 ≤ 7.1e-16).
  - [x] **CM1.3b The FNO's block options.** `FNOConfig` gains the activation, the FNO skip,
    the channel MLP (expansion, skip), the norm and pre-activation, each absent meaning
    today's block. *Done when:* the CM0.3 bit-identity check passes against `main`; a block
    built from the options matches 2.0.0's `FNOBlocks` (with the legacy convolution) within
    D3, post- and pre-activation, for each norm; the FNO's own pointwise matmul
    (`FNO::pointwise`, `conv1x1_cf`) replaced by `layers::pointwise::conv1x1` (CM1.3a review).
    *Needs:* CM1.3a. Done 2026-11-25: plan `docs/operators/tasks/CM1.3b.md`;
    `FNO::fourier_layers`, `layers::norm::{NormKind, Norm}`; `tests/parity_fno_blocks.rs`
    (nine `FNOBlocks` fixtures, f32 only as the legacy layer computes in `cfloat`, ≤ 2.3e-6);
    the CM0.3 dumps identical to `main`.
- [x] **CM1.4 Lifting, projection and embeddings.** Channel-MLP lifting and projection with
  their ratios; `GridEmbeddingND`, `SinusoidalEmbedding`, `RotaryEmbedding2D`. *Needs:*
  CM1.3a (the channel MLP). Done 2026-11-26: plan `docs/operators/tasks/CM1.4.md`;
  `layers::embedding`; `FNOConfig::{lifting_channel_ratio, projection_channel_ratio,
  positional_embedding}`; `tests/parity_embeddings.rs` (eight fixtures, `FNO` with
  `n_layers=0` for the lifting and projection, f32 ≤ 7.8e-7), `_f64.rs` (seven `#[ignore]`d:
  2.0.0's grid and frequencies are f32); the CM0.3 dumps identical to `main`.
- **CM1.5 Full FNO parity.** 2.0.0's `FNO` at its defaults and option sweeps, on
  Darcy- and Burgers-shaped inputs; resampling (`resolution_scaling_factor`) and domain
  padding. *Needs:* CM1.2, CM1.3b, CM1.4. Also from CM1.3b: the spectral convolution's bias
  inside the block (2.0.0 adds it before the norm; CM1.3b's fixtures turn it off), and the
  block options' `FNOConfig` struct literals in the examples and tests (five `None` lines
  each) replaced by `FNOConfig::new(..).with_*` where that keeps them readable. From CM1.4's
  code-quality review: one coordinate-channel builder for `FNO::grid_cl` and
  `GridEmbeddingNd::grid` (each keeps its own copy of the single-input `cat` workaround;
  the dumps and `gpu_parity` decide), and the parity helpers shared (`Fixture::open_as`,
  a D3 check that prints, the two permutes) across `parity_common/{block_parts,fno_blocks,
  embeddings}.rs`; from its plan review: the f64 fixtures of 2.0.0's grid and frequencies
  generated under `torch.set_default_dtype(torch.float64)`, so their seven f64 tests run
  (CM1.4's are `#[ignore]`d, f32-accurate), if CM1.5's own f64 FNO fixtures need it.
  Split 2026-11-26 (over 1,000 lines across the FNO, two new layers and the parity tests):
  - [x] **CM1.5a Whole-FNO parity, defaults and block sweeps.** 2.0.0's `FNO` end to end
    (grid, lifting, centred convolutions with their bias, blocks, projection) through one
    parameter map; `FNOConfig` gains the convolution's bias, `separable`, `max_n_modes` and
    the tanh stabiliser, each off by default; with it CM1.4's shared parity helpers (F4).
    *Done when:* `fno1d` and `fno2d` (2.0.0's defaults, Burgers- and Darcy-shaped) and the
    sweep fixtures (norms, pre-activation, skips, ratios, activations, no grid, separable,
    `max_n_modes`, an odd mode count, 3D, the stabiliser) pass through `FNO` within D3 in
    f32; the f64 tests `#[ignore]`d with their errors recorded; the FNO's bit-identity
    dumps equal `main`'s. *Needs:* CM1.2, CM1.3b, CM1.4. Done 2026-11-26: plan
    `docs/operators/tasks/CM1.5a.md`; `FNOConfig::{conv_bias, separable, max_modes,
    tanh_stabilizer}`; `tests/parity_fno.rs` (eight fixtures, f32 ≤ 1.8e-6), `_f64.rs`
    (two `#[ignore]`d, ≤ 1.2e-8: Flex's f32 twiddles, 2.0.0's f32 grid); shared map pieces
    `tests/parity_common/fno_map.rs`. The f64 fixtures with f64 constants (CM1.4's plan
    review) are not needed while Flex's f64 `rfft` uses f32 twiddles.
  - [x] **CM1.5b Domain padding and resampling.** 2.0.0's `DomainPadding` (symmetric, a
    fraction of the resolution, unpadded at the scaled size) as an FNO option beside
    CONVENTIONS §3's one-sided `padding`; `resample` (linear in 1D, bicubic in 2D, Fourier
    for three or more axes) and the convolution's output size (`resolution_scaling_factor`
    per layer, `forward`'s `output_shape`). *Done when:* fixtures with padding and with
    scaling factors, 1D–3D, pass through `FNO` within D3 in f32; the dumps equal `main`'s.
    *Needs:* CM1.5a. Done 2026-11-27: plan `docs/operators/tasks/CM1.5b.md`;
    `FNOConfig::{domain_padding, resolution_scaling_factor}`, `FNO::forward_with_output_shape`,
    `SpectralConv::forward_to`, `layers::resample`; `tests/parity_fno.rs` (eight fixtures,
    f32 ≤ 1.1e-6); CONVENTIONS §3's `padding` rejected with scaling or an output shape.
  - [x] **CM1.5c Batch norm.** `NormKind::Batch` as 2.0.0's `batch_norm` (eval mode: the
    running statistics), and 2.0.0's `fno_skip=None`: the author decided 2026-11-27 (CM1.5a
    PR question 1) yes, a block with no FNO skip at all, taken in this task, with
    `FNOConfig::fno_skip: None` still today's 1×1 convolution with bias so that old configs
    load unchanged. *Done when:* an `FNO` fixture with `norm="batch_norm"` passes within D3
    in f32; the dumps equal `main`'s. *Needs:* CM1.5a. Done 2026-11-27: plan
    `docs/operators/tasks/CM1.5c.md`; `NormKind::Batch` (Burn's `BatchNorm`), `SkipKind::Disabled`
    (`SkipKind::init` now returns an `Option`); `tests/parity_fno.rs` `fno2d_batch_norm` 1.5e-6
    and `fno1d_pre_no_skip` 3.0e-7 (f32, eval, the running statistics redrawn). Training with
    batch norm is not checked: Burn's running variance is biased (torch's unbiased), and
    Gauss–Newton (JVP without autodiff, VJP with), L-BFGS's repeated evaluations and the
    data-parallel trainer do not account for running statistics (rustdoc of `Norm::Batch`);
    a task of its own if a batch-norm model is ever trained.
  - **CM1.5d–f Tidy after full parity.** The CM1.3b, CM1.4 and CM1.2 follow-ups above
    not taken by CM1.5a, and those of CM1.5a's and CM1.5b's code-quality reviews. Split
    2026-11-27 (eleven follow-ups across `models/fno`, `layers`, `utils/fft` and the parity
    harness) into the FNO, the spectral layer, and the harness:
  - [x] **CM1.5d The FNO's config, padding and grid.** One rule for `FNOConfig`'s boolean
    options (F7): the author's M1-gate rule, decided 2026-11-27 (CM1.5a PR question 2), is
    `Option<bool>` with `None` meaning `false`, never `#[config(default = false)]`, because
    Burn's `Config` derive gives fields no serde default and a plain `bool` would fail to
    load older `model_cfg.json` files; every new option follows it, with a test loading an
    old `model_cfg.json`. The `FNOConfig` struct literals replaced by `FNOConfig::new(..)
    .with_*` (outside `training/`); one coordinate-channel builder for `FNO::grid_cl` and
    `GridEmbeddingNd::grid` (the dumps and `gpu_parity` decide); one per-axis `(lo, hi)`
    padding in `FNO` for CONVENTIONS §3's `padding` and `domain_padding`, one pad and one
    crop that knows the scale, so `padding` works with scaling and the exclusivity asserts
    go (CM1.5b R2-1, R2-3). *Done when:* the dumps equal `main`'s and `gpu_parity` passes on
    Metal. *Needs:* CM1.5a. Done 2026-11-27: plan `docs/operators/tasks/CM1.5d.md`;
    the rule in `FNOConfig`'s rustdoc and `models/fno/tests/config.rs` (a Phase 5
    `model_cfg.json`); `FNO::{pads, crop_ranges}` (`padding` with `domain_padding` and with
    scaling, `padding` changing no extent); `layers::embedding::coordinate_channels`; the
    literals outside `training/` (`training/fixtures.rs` keeps one, and `models/predict.rs`
    one struct update, `modes` having no `with_`); the dumps identical to `main`.
  - [x] **CM1.5e The spectral layer and the FFTs.** `layers/spectral_convolution.rs`
    (over 1,000 lines with its tests) split as `optim/soap/` is, its tests in a file of
    their own (CM1.2; CM1.5b F6); `fft_ctensor` and `ifft_ctensor` moved to `utils/fft.rs`,
    with one inverse that resizes and scales for `SpectralConv::forward_to` and `resample`
    (CM1.5b F2, F3). *Done when:* the dumps equal `main`'s and `gpu_parity` passes on Metal.
    *Needs:* CM1.5a. Done 2026-11-27: plan `docs/operators/tasks/CM1.5e.md`;
    `layers/spectral_convolution/{mod,tests}.rs`; `utils/fft.rs`'s `fft_ctensor`,
    `ifft_ctensor`, `ifft_ctensor_to` (the inverse and `N_out / N_in` scale, each caller
    keeping its own spectrum resize); the dumps identical to `main`. CONVENTIONS §4's
    reference to `fft_ctensor` follows it (no convention change; the author, the PR's
    question 1).
  - [x] **CM1.5f The parity harness.** One shared biased test layer for `legacy_conv.rs`
    and `centred_conv.rs`; converted arrays passed to `load_into` with `Fixture`'s fields
    private (CM1.2); CM0.5's test-only `Fno1dRef` (`tests/parity_common/fno1d.rs`,
    `tests/parity_fno1d*.rs`) retired, its harness self-checks ported to the library `FNO`
    (CM1.5a F4); `parity_common::fno::output`'s map hook replaced by a load step the control
    can corrupt (CM1.5a F6). *Done when:* every parity test passes at its recorded error,
    and the dumps equal `main`'s. *Needs:* CM1.5a. Done 2026-11-27: plan `docs/operators/tasks/CM1.5f.md`;
    `tests/parity_common/biased_conv.rs` (`BiasedConv`, `run`); `load_into(.., converted)`
    with `Conversion`, `Fixture`'s fields private; `fno::load` → `Load { map, converted }`,
    `run`; `Fno1dRef` and `tests/parity_fno1d*.rs` deleted, their checks in
    `tests/parity_fno.rs`; every printed error equal to `main`'s, the dumps identical.
- **CM1.6 Losses.** H1, Hdiv, quantile, MSE; `WeightedSumLoss`,
  `FieldwiseAggregatorLoss`, SoftAdapt, Relobralo; the grid derivatives of
  `differentiation`. *Done when:* each against fixtures. *Needs:* CM0.5. Split 2026-11-25
  (over 1,000 lines across three loss families):
  - [x] **CM1.6a Finite differences and the data losses.** `FiniteDiff` (first and second
    derivatives, periodic or one-sided boundaries, 1D–3D; gradient, Laplacian,
    divergence, curl), `H1Loss`, `HdivLoss`, `PointwiseQuantileLoss`, `MSELoss`; the
    relative `LpLoss` against 2.0.0's. *Done when:* each against 2.0.0 fixtures within D3
    (f32; f64 too, no FFT involved; `LpLoss::rel` within 1e-8 in f64, as 2.0.0 adds
    eps = 1e-8 to its denominator and the crate's, fixed by CONVENTIONS §11 and constraint 1,
    does not). *Needs:* CM0.5. Done 2026-11-25: plan
    `docs/operators/tasks/CM1.6a.md`; `losses/{differentiation,sobolev,pointwise}.rs`; parity
    `tests/parity_losses.rs` (f32, ≤ 1.7e-7), `tests/parity_losses_f64.rs` (≤ 6e-16);
    fixtures from `tools/parity/generate_losses.py`.
  - [x] **CM1.6b Aggregators.** `WeightedSumLoss`, `FieldwiseAggregatorLoss`, `SoftAdapt`,
    `Relobralo` (its Bernoulli draw taken from a seeded source). *Done when:* each against
    a fixture of a sequence of steps (the weights and the aggregated loss per step).
    *Needs:* CM0.5. Also CM1.6a's code-quality follow-ups: `Reduction::apply` for the three
    copies of the reduction match, and `sqrt_zero_safe` shared with `lp_norm` (both in
    `data_losses.rs`, so with the bit-identity check); in the parity harness one
    `flex_f64` in `parity_common` (four copies with CM1.3a's), `Fixture::tensor` public (the copy in
    `parity_losses_common`), and with them the two `#[allow(dead_code)]` on the loss
    binaries' harness modules gone (coordinate `parity_common` with CM1.1). Done
    2026-11-25: plan `docs/operators/tasks/CM1.6b.md`; `losses/meta_losses.rs`; parity per
    step in `tests/parity_losses{,_f64}.rs` (≤ 2.0e-7 f32, ≤ 2.0e-16 f64); the follow-ups
    done (`tests/flex_f64/` for the four f64 binaries), except the `#[allow(dead_code)]` on
    `mod parity_common` in the two loss binaries, which use no parameter map (kept, see
    the plan).
  - [x] **CM1.6c Fourier and non-uniform derivatives.** `FourierDiff` without Fourier
    continuation (that option with CM2.4), `non_uniform_fd`. *Done when:* each against
    fixtures. *Needs:* CM0.5. Done 2026-11-26: plan `docs/operators/tasks/CM1.6c.md`;
    `losses/differentiation.rs` (`FourierDiff`; the vector operators on `GridDiff`),
    `losses/non_uniform_fd.rs`; parity `tests/parity_losses.rs` (f32 ≤ 6.3e-7),
    `tests/parity_losses_f64.rs` (`non_uniform_fd` ≤ 1.2e-15; Fourier `#[ignore]`d at 4.0e-7,
    Flex's f32 twiddles; the ridge case within 1e-9, signed off 2026-11-26); fixtures
    `derivatives_{f32,f64}` from `tools/parity/generate_losses.py`.
- [x] **CM1.7 Training features.** Incremental modes and resolution, AdamW as 2.0.0's,
  mixed precision, multigrid patching. *Needs:* CM0.3, CM1.5. AdamW's GaLore options take
  CM3.6's projector, and its refresh (CM3.6c's `with_refresh`) moves into the config the
  optimiser holds (CM3.6c code-quality review, F4). Split 2026-12-02 into CM1.7a–e:
  - [x] **CM1.7a AdamW as 2.0.0's.** `neuralop/training/adamw.py` without GaLore: ε 1e-6,
    `correct_bias`, the decay applied after the update to the updated weights, as Burn's
    per-parameter `Optimizer`; offered to the trainer as an `OptimizerConfig` variant.
    *Done when:* several steps on fixed parameters and gradients match a 2.0.0 fixture
    within D3 (f32 and f64; `correct_bias` on and off; weight decay on); the trainer trains
    an epoch with it; the FNO dumps (Adam, Gauss–Newton, L-BFGS) unchanged bit for bit.
    *Needs:* CM0.3, CM0.5. Done 2026-12-02: plan `docs/operators/tasks/CM1.7a.md`;
    `optim/adamw.rs`, `OptimizerConfig::NeuralopAdamW`; parity `tests/parity_adamw{,_f64}.rs`
    (f32 ≤ 5.1e-8, f64 ≤ 8.8e-17). Complex weights per part, signed off 2026-12-02: (A), per-part second moments for `weights_re` and `weights_im`, as implemented (2.0.0's shared |g|² differs by rel. max 0.4 % after 1 step, 1.3 % after 5, 5.7 % without `correct_bias`); flagged for CM1.8: if training parity misses, (B) becomes its own task.
  - [x] **CM1.7b AdamW's GaLore options.** `galore_params`, `galore_rank`,
    `galore_update_proj_gap`, `galore_scale` on CM1.7a's AdamW with CM3.6's projector; its
    refresh (CM3.6c's `with_refresh`) moves into the config the optimiser holds (CM3.6c
    F4). First one Adam core shared by `NeuralopAdamW` and SOAP (moments, bias-corrected
    step, √v + ε, decay), each optimiser's outputs unchanged bit for bit (CM1.7a code-quality
    review, F1). *Done when:* steps with GaLore match a 2.0.0 fixture within D3. *Needs:* CM1.7a,
    CM3.6c. Done 2026-12-03: plan `docs/operators/tasks/CM1.7b.md`; `NeuralopAdamWConfig::galore`
    (`AdamWGaLoreConfig`), `TensorGaLoreConfig::refresh`, `optim::{ema, bias_corrections}`;
    parity `tests/parity_adamw_galore{,_f64}.rs` (f32 ≤ 1.2e-7, the matrix case 8.3e-6
    against 2.0.0's f64 run, bounded by 2.0.0's own f32 error, question 2; f64 ≤ 2.5e-14). Question 1 signed off 2026-12-03: (A) each part
    projected separately, 2.0.0's complex projector left as its own task; question 2 signed
    off 2026-12-03: the implemented bound accepted (ours no further from 2.0.0's f64 run
    than 2.0.0's own f32 run), as CM1.6c's ridge case. `NeuralopAdamW`'s step size now in
    2.0.0's order, (lr · √c₂) / c₁ (the author, 2026-12-03; was lr · (√c₂ / c₁), an f64
    rounding apart on ~6 % of steps): CM1.7a's f64 bits can change by an ulp, its f32
    probe bytes did not; no stored run or dump used it.
  - [x] **CM1.7c Incremental modes and resolution.** `IncrementalFNOTrainer` (modes grown
    by the gradient criterion or the loss gap) and `IncrementalDataProcessor` (resolution
    schedule), on `SpectralConv::with_modes`. *Done when:* the mode and resolution
    schedules match 2.0.0's on a fixed sequence of losses and gradients; default training
    unchanged bit for bit. *Needs:* CM0.3, CM1.2. Split 2026-12-03 (plan
    `docs/operators/tasks/CM1.7c.md`): this task the two schedules and
    `FNO::with_layer_modes`, the trainer wiring CM1.7f. Done 2026-12-03:
    `training::incremental` (`IncrementalModes`, `IncrementalResolution`); parity
    `tests/parity_incremental.rs` against fixture `incremental_f32`
    (`tools/parity/generate_incremental.py`): modes and resolutions exact, subsampled
    tensors bit for bit, ratios ≤ 1.1e-6. 2.0.0's quirks kept (layer 0 only, the weight
    not its gradient, the 1D halving): question 1 of its PR asks whether CM1.7f offers the
    paper's form.
  - [x] **CM1.7d Multigrid patching.** `MultigridPatching2D` (`make_patches`, stitching,
    levels, padding fraction) and `MGPatchingDataProcessor`. *Done when:* patching and
    stitching match 2.0.0 fixtures within D3. *Needs:* CM0.5. Done 2026-12-03: plan
    `docs/operators/tasks/CM1.7d.md`; `data::transforms::patching`, channels-last, bit for
    bit as 2.0.0 in f32 and f64 (`tests/parity_patching*.rs`, fixtures `patching_*`). The
    processor has no normalisers (question 1 of its PR) and is not wired into the trainer:
    wiring it, with 2.0.0's `patching_transforms.py`, waits for a task that may change
    `training/`.
  - [x] **CM1.7f Incremental training.** CM1.7c's schedules in `training_loop`: a
    `TrainingConfig` option (`None` today's training), the mode schedule after each epoch
    on an FNO, the resolution schedule on each training batch, both schedules' state in
    checkpoints and `--resume`, and the option in the training examples. *Done when:* an
    incremental run trains, its modes and resolutions per epoch those of CM1.7c's schedules
    on the run's losses and weights, a resumed run continues them; default training
    unchanged bit for bit. *Needs:* CM1.7c. 2.0.0's schedules only (the author,
    2026-12-03, CM1.7c question 1): the iFNO paper's form (every layer, the gradient) is not
    offered, having no 2.0.0 fixture to test against; a later task if ever needed. Done
    2026-12-04: plan `docs/operators/tasks/CM1.7f.md`; `TrainingConfig::incremental`, the
    FNO reached through `Operator`'s provided hooks (`None` by default), the decoder's points
    subsampled with the batch (`FlatDecoder::select_points`), an optional sixth checkpoint
    blob; plain optimiser path, one device; `INCREMENTAL*` in the four training examples.
  - [x] **CM1.7e Mixed precision.** `Trainer(mixed_precision=True)` and
    `fno_block_precision` (`half`, `mixed`). First a spike on Burn's f16/bf16 on Flex,
    metal and cuda. *Done when:* the spike's report, and if half precision works, the
    FNO's `half` and `mixed` blocks against 2.0.0 within a tolerance the spike sets.
    *Needs:* CM1.5. *Machines:* the VM (cuda). Plan `docs/operators/tasks/CM1.7e.md` (2026-12-07). The spike
    (`spikes/half/REPORT.md`) is in for Flex and Metal: half precision works with the FFTs
    in f32 (Burn's GPU FFT kernels take f32 and f64 only); its cuda column (2026-12-08,
    `spikes/half/vm.sh`) shows the same, and 2.0.0's own half 3–5e-5 (FNO) and
    6–10e-4 (layer) from its f32. Done 2026-12-08 (report `spikes/half/REPORT.md`). Split signed off 2026-12-07 (the PR's question 2):
    this task closes with the spike and its cuda column, then
  - [x] **CM1.7g `fno_block_precision` (`half`, `mixed`)**. `FNOConfig`'s option
    passed to each `SpectralConv`: the FFTs in f32 with the input and spectrum rounded to
    f16 as 2.0.0's `half` or `mixed`, the contraction in f16, f32 master weights, the output
    spectrum created in its dtype. *Done when:* the blocks match 2.0.0 fixtures (1D layer,
    2D FNO, generated on cuda) within D3's ≤ 2e-3 in f16 for the layer and for the whole FNO
    (signed off 2026-12-07; f16 only, bf16 later), and `fno_bit_identity`'s dumps equal `main`'s. *Needs:* CM1.7e. *Machines:* the VM
    (fixtures). Done 2026-12-08: plan `docs/operators/tasks/CM1.7g.md`; `BlockPrecision`
    (`SpectralConv::with_precision`, `FNOConfig::fno_block_precision`), the contraction in
    f16 by 2.0.0's four products; fixtures `tools/parity/generate_precision.py` (A100,
    2026-12-08), `tests/parity_precision.rs`: layer 9.6e-4 / 7.2e-4, FNO 5.7e-5 / 3.8e-5
    (`half` / `mixed`), 2.0.0's own from its f32 8.3e-4 and 4.5–4.8e-5. The whole FNO's
    bound tightened to 2e-4 on these fixtures, the layer's kept at 2e-3 (signed off
    2026-12-08, the PR's question 1).
  - [x] **CM1.7h `Trainer(mixed_precision=True)`**. `TrainingConfig`'s option:
    the forward in f16 on f32 master weights (Burn has no autocast), loss and optimiser in
    f32, an optional static loss scale, `None` by default (signed off 2026-12-07; a dynamic
    scaler later if needed). Its VM step also reruns CM1.7g's `tools/parity/generate_precision.py`
    with the sidecar fields of `generate.py` (neuraloperator, numpy, Python, platform) and
    `fno2d`'s kwargs from `generate.py`'s `CONFIGS` (CM1.7g's code-quality findings 3–4). *Done when:* a run trains, its
    per-epoch losses within a measured tolerance of f32's, the default unchanged bit for
    bit; one Poisson epoch timed on cuda, f32 against mixed. *Needs:* CM1.7g. *Machines:*
    the VM. Done 2026-12-09: plan and results `docs/operators/tasks/CM1.7h.md`;
    `training/mixed_precision.rs`; tests `trainer/tests/mixed_precision.rs` (Flex ≤ 1.9e-3
    within 6e-3); Poisson, 5 epochs: Metal ≤ 3.6e-3, cuda ≤ 4.4e-3, s/epoch on cuda 38.96
    (f32), 41.17 (mixed), 38.81 (mixed, 2^10): no speed-up at s = 64. Not offered, follow-ups
    if needed: batch norm under mixed precision (rejected: its running statistics are buffers
    the f16 copy cannot cast), a dynamic loss scaler (signed off for later), bf16.
- [x] **CM1.8 Training parity on the 2D Poisson baseline.** The protocol of proposal §5,
  2.0.0 configured to this crate's FNO and at its own defaults. *Needs:* CM1.5, D7.
  2.0.0's AdamW here keeps a complex weight's second moment per part (CM1.7a, signed off
  2026-12-02): if training parity misses, 2.0.0's shared |g|² becomes its own task.
  *Machines:* the VM.
  Plan `docs/operators/tasks/CM1.8.md` (2026-12-03); split signed off 2026-12-03: CM1.8a and CM1.8b, approved:
  - [x] **CM1.8a The parity harness for training.** Done 2026-12-03: plan's
    "Implementation notes" and "Smoke" in `docs/operators/tasks/CM1.8.md`. `FNOConfig::with_neuralop_defaults`,
    `OPTIMIZER=neuralop-adamw` and `FNO_PRESET=neuralop` in `train_poisson`, the
    `poisson_parity` example (`export`, `score`), the `fno2d_crate` fixture, and
    `tools/parity/train/` (a CUDA torch environment, the training script, the summary).
    *Done when:* `fno2d_crate_f32` within D3 with its control; `score` reproduces a crate
    run's `errors.json` (identical values; `device` and `backend_features` differ by design); a 2-epoch smoke of both arms and both libraries; the
    FNO's dumps equal `main`'s. *Needs:* CM1.5, CM1.7a.
    Signed off 2026-12-03 (the author): the loss is the batch sum of the relative L²
    (`LpLoss` `Reduction::Sum`) in both libraries, CM1.8b confirming 2.0.0's `LpLoss`
    reduction from its source; arm B's initialisation by option (B), CM1.8c.
  - [x] **CM1.8c 2.0.0's spectral initialisation.** Done 2026-12-03: plan and the table of
    2.0.0's initialisers in `docs/operators/tasks/CM1.8c.md`. Added 2026-12-03 (the author's option
    (B) for arm B; listed before CM1.8b, which needs it, as CM1.5f ran before CM1.5e). A
    `SpectralInit` variant for 2.0.0's `SpectralConv` (`init_std="auto"`: the complex weight
    `normal_(0, √(2/(I+O)))`, so each part N(0, 1/(I+O)); the bias `init_std · randn`), the
    `FNOConfig::with_neuralop_defaults` preset choosing it; the default unchanged.
    *Done when:* the variant's moments match 2.0.0's (a statistical test, as the existing
    `SpectralInit` tests), the preset sets it, any other parameter whose initial
    distribution differs from 2.0.0's under the preset is listed (and matched, or recorded in
    the plan), and the FNO's dumps equal `main`'s. *Needs:* CM1.8a.
  - [x] **CM1.8b The runs and the report.** The plan's 12 runs (2 arms × 2 libraries × 3
    seeds) on the VM, scored by `poisson_errors`; `docs/operators/results/cm1-8.md`.
    Done 2026-12-08: report `docs/operators/results/cm1-8.md`; parity met on both arms
    (crate − 2.0.0 seed-mean error 4: arm A +1.9 %, arm B −3.4 %), so 2.0.0's shared |g|²
    does not become a task. Follow-up: per-process peak memory was not measured (another
    user's job shared GPU 1); a short rerun of one seed per arm and library with
    `nvidia-smi --query-compute-apps` sampling gives it, only on the author's go.
    *Done when:* the report's table and the parity verdict per arm (signed off 2026-12-03: the
    crate's seed-mean error 4 within 10 % of 2.0.0's). *Needs:* CM1.8a, CM1.8c, CM1.7b (2.0.0's
    step-size order), D7.
    *Machines:* the VM.

## M2: New building blocks

M2 before M3 (D6, signed off at the M1 gate 2026-12-09); CM3.1's spike may run beside M2.

- [x] **CM1.9a The bit-identity guard for M1's FNO.** The M1 gate's code-quality review
  (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M1-gate.md`, local), F1:
  `tests/fno_bit_identity.rs` dumps only the Phase 5 FNO and default-config epochs, so none
  of M1's options is checked bit for bit. Dump cases for the `with_neuralop_defaults` FNO
  (forward and one epoch) and a sweep config (norms, channel MLP, `FNO<3>`, domain padding,
  scaling), with `/verify` comparing them as the existing four. *Done when:* the new dumps
  are byte-identical on two builds of `main` (two build directories) and the existing four
  unchanged. *Needs:* M1. Test code only. Before CM2.1b (the author, 2026-12-09). Done
  2026-12-10: `tasks/CM1.9a.md`.
- [x] **CM1.9b Tidy after M1.** The M1 gate's review and M0's carried items. Split
  2026-12-10 into CM1.9b1–b4, one PR each (the author's answers: b1 first, b2 and b3 after
  it, b4 after CO1.7 merges). Every part: *Done when* the dumps (CM1.9a's included) equal
  `main`'s and the parity tests pass unedited, besides its own. Done 2026-12-10 with CM1.9b3, the
  last of its four parts.
- [x] **CM1.9b1 The trainer tidy.** (M0 F10) one `step::forward_flat` for `training/gn.rs`
  and `step.rs` (the copies diverged in CM1.7h: the targets' dtype cast is in one only);
  (M0 F3/F11) `StepSinks::none()` / `::gn(f)` in place of `run_loop`, and one generic order
  `<M, R, RM1, ..>`; (F2, library side) one `TrainingConfig::validate` for the option
  rejections and one one-device rule; (F10) the incremental schedules' checkpoint codec
  through serde, no decoder for old incremental checkpoints (the author, 2026-12-10), one
  `paired` helper for the resume panics. *Needs:* CM1.9a, CM2.1b. Done 2026-12-10:
  `tasks/CM1.9b1.md`; review
  `docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm1-9b1.md` (local).
- [x] **CM1.9b2 The FNO's config and activation.** (F12) `FNOConfig` into
  `models/fno/config.rs`; (F13) one activation type for the FNO and `ChannelMlp`, moved to
  `layers/`. CM1.9d's follow-ups: `spectral_convolution::tests::
  precision_spectrum_is_normalised_on_large_grids` failed once in CM1.9d's 50-run loop
  (find the cause, as CM1.9d did); a `wave_input` helper beside `random_input` in
  `models/fno/tests/mod.rs`; the `device.seed` calls whose tests do not depend on the draw
  (`grid.rs` `check_batch_rows_identical`, `reference.rs`) removed or noted. *Needs:*
  CM1.9b1. Done 2026-12-10: `tasks/CM1.9b2.md`; review
  `docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm1-9b2.md` (local).
- [x] **CM1.9b3 The M1 gate's Q1 options.** `forward`'s per-layer `output_shape` list and
  `channel_mlp_dropout`, each against a 2.0.0 fixture (dropout: `p = 0` bit for bit, and a
  training step's mask statistics). CM2.1b's plan review, point 7: a second `TFNO` fixture
  with odd mode counts under `max_n_modes` (`tfno2d`'s counts are even, so odd counts and
  `with_modes` are shown only by CM2.1a's layer fixtures). Python in `tools/parity/` only.
  *Needs:* CM1.9b1. Done 2026-12-10: `tasks/CM1.9b3.md`; an odd centred count under a larger
  `max_n_modes` is not representable in the corners, a recorded limit (the author, 2026-12-11),
  and `TrainingConfig::validate` rejects an incremental mode schedule that can reach one.
- [x] **CM1.9b4 One Poisson stage config.** (F3) `poisson_parity` reusing `train_poisson`'s
  data config: one `PoissonConfig::for_stage` in `data/loaders/poisson`, called by
  `poisson_parity`, `train_poisson` and `train_poisson3d`; (F2, examples side)
  `common::training_config` calling `TrainingConfig::validate` in place of its own asserts;
  `common.rs` writing 0 to `TrainingConfig::weight_decay` under SOAP and `NeuralopAdamW`
  (the author's answer Q5, 2026-12-10: no library rejection, so old runs still resume; the
  time budget's arm rule stays in `common.rs`, Q6); `TrainingComponents` carrying its
  `TrainingConfig`, so `training_loop` drops its `train_cfg` argument and checks the config
  once (CM1.9b1's code-quality review, F1: today `validate` and the one-device rule run in
  `build_components` and again in the loop, on a config the caller passes twice).
  *Needs:* CM1.9b1, CO1.7 (it edits `examples/train/`). Done 2026-12-10: `tasks/CM1.9b4.md`;
  reviews `docs/code-quality/thermo-nuclear-review-2026-12-10-operators-cm1-9b4.md` and
  `-r2.md` (local).
- [x] **CM1.9c Two flaky tests made deterministic.** The author's addition, 2026-12-09,
  priority: `main`'s CI failed on `trainer::tests::mixed_precision::mixed_losses_track_f32`
  (CM1.7h; run 48341992158, the gap 7.98e-3 against its bound 6e-3) and on
  `incremental::tests::step_changes_layer_0_only` (CM1.7c/f; run 47378672713, the
  `assert_ne` saw equal outputs), both through Flex's process-wide RNG (Burn's lazy init draws
  from it, so the draws shift with test order and parallel load). Fixed as optimisers CO2.3
  did: the trainer tests' `deterministic_weights` (`0.3 sin(0.37 i + 0.2)`), no
  `device.seed`, no assertion loosened; test code only. *Done when:* each test passes in 50
  consecutive runs of its binary under parallel load (`cargo test`, default threads) and
  `fno_bit_identity`'s dumps are unchanged. *Needs:* M1. Done 2026-12-09 (`tasks/CM1.9c.md`):
  `deterministic_weights` moved to `training/fixtures.rs`; both tests 50 of 50, the gap
  5.6e-3 in every run.
- [x] **CM1.9d `grid_controls_1d` made deterministic.** The author's addition, 2026-12-09, a
  follow-up beside CM1.9a and CM1.9c (#259): `models::fno::tests::grid::grid_controls_1d`
  asserts that wrong grids move the output by ≥ 1e-3, with weights and input drawn from
  Flex's process-wide RNG after `device.seed(13)`, and fails occasionally (CM1.9c's 50-run
  loop: 2 of 50). Independent of #259; fixed weights from `main`'s `deterministic_weights`
  (#260). *Done when:* the root cause recorded (seed, tolerance or a genuine
  near-indistinguishable draw) before any threshold changes; the test passes in 50
  consecutive runs of the lib test binary under parallel load (default threads), printing
  the same errors in every run; and `fno_bit_identity`'s dumps unchanged. *Needs:* M1.
  Test code only. Done 2026-12-09 (`tasks/CM1.9d.md`): the cause Flex's process-wide RNG
  (47 distinct error sets in 50 runs before, margin down to 1.19e-3); the four
  `grid_controls_*` on `deterministic_weights` and a fixed input, 50 of 50 with identical
  errors, margin 1.16e-2. Follow-ups in CM1.9b.

- [x] **CM0.8 Connect the registry to the stack.** The M0 gate's code-quality review
  (`docs/code-quality/thermo-nuclear-review-2026-12-09-operators-M0-gate.md`, local): CM0.3's
  generic stack and CM0.4's registry never meet. (F2) one public generic reader,
  `RunDir::model_config::<C>()`, the FNO-only reader retired, the kind check written once
  (`registry.rs`), and resume (`examples/train/common.rs`) generic over the operator; (F4)
  `OperatorConfig` moved into `models/operator.rs`, so the two modules no longer import each
  other; (F1) `Model<R>` either implements `Operator`, after a spike shows the saved weights'
  paths unchanged, or is removed until the second kind brings it back; (M0 F5, the author at
  the M1 gate) the FNO's spectral hooks out of `Operator`: an FNO-side `SpectralLayers` trait
  (`set_layer_modes`, `layer_spectral_weights`) reached through one defaulted hook,
  `spectral_layers_mut() -> Option<&mut dyn SpectralLayers>`. *Done when:* the CM0.3
  bit-identity check passes against `main`; old run directories load unchanged. *Needs:* M0.
  Runs before the first task that adds a second model kind (CM2.1b if TFNO gets its own kind,
  else CM2.2), the author's placement of 2026-12-09. Done 2026-12-10: plan
  `docs/operators/tasks/CM0.8.md`; `RunDir::model_config::<C>()` (`registry::config_of`, the
  one kind check), `examples/train/common.rs`'s `session::<M, C>`, `OperatorConfig` in
  `models/operator.rs`; F1 branch (a), `Model<R>` removed (Burn's derived enum `Module` enters
  the variant, `Fno.`, into every parameter path, so no saved run would load); `SpectralLayers`
  (`models/fno/spectral_layers.rs`) behind `Operator::spectral_layers_mut`. FNO outputs
  unchanged bit for bit (`fno_bit_identity`'s four dumps); pre-CM0.4 runs load and predict
  unchanged (`burgers_resolution`, `poisson_matrix` on 8 runs, against the base commit).
- [x] **CM0.9 (optional) Parity test tooling.** The M0 gate's review: (F7) the helpers
  shared by `#[path]` includes (`tests/parity_common/` and its siblings, 32
  `#[allow(dead_code)]` over 14 test files) moved into a dev-only test-support crate; (F8)
  one fixture writer, `tools/parity/fixtures.py`, for `generate.py` and the other
  generators (which import helpers from `generate_losses.py` today), writing and `--check`
  separated (CM0.2's F1). *Done when:* the parity tests pass unedited in substance and
  `--check` regenerates every fixture bit for bit. *Needs:* M0. Test code and Python only.
  Done 2026-12-10: plan `docs/operators/tasks/CM0.9.md`. F7 by `pub mod` in `tests/`, not a
  crate (the author, 2026-12-10). `generate_precision.py --check` on cuda: the same, 2026-12-16
  (CM2.0b2's control).

- **CM2.1 TFNO.** Tucker, CP and tensor-train factorised spectral weights, factorised
  and reconstructed contractions, with gradient parity. *Needs:* M1, waived by the author
  2026-12-08 (no code dependency on CM1.7h; D6's order of M2 and M3 is otherwise kept for
  the M1 gate). One contraction for both of 2.0.0's `implementation`s (reconstruct, then
  the dense corner contraction; no `implementation` option; a direct factorised contraction
  only if a benchmark shows it matters): the author's decision of 2026-12-08. As the second
  registered kind: its `ModelConfig` and `Model` variants, the MLflow export's arm
  (`tracking/builder`), and, if a run must load by name, `Model<R>` as a Burn `Module`
  (CM0.4 review F4). Split 2026-12-08 (plan `docs/operators/tasks/CM2.1.md`):
  - [x] **CM2.1a The factorised layer.** Tucker, CP and TT weights in `SpectralConv`
    (`layers/spectral_convolution/factorized.rs`): tensorly's rank rule, tltorch's
    initialisation, the reconstruction in corner order (D5). *Done when:* the layer against
    2.0.0 fixtures (2D Tucker, CP, TT; 3D Tucker; `n_modes` below `max_n_modes`), output and
    the gradient of every factor, within D3 in f32 (f64 `#[ignore]`d, Flex's f32 twiddles);
    the ranks equal tensorly's on a table of shapes; `fno_bit_identity`'s dumps equal
    `main`'s. *Needs:* CM1.2, CM0.5, M1 waived as above.
    Done 2026-12-08: plan `docs/operators/tasks/CM2.1.md`;
    `layers/spectral_convolution/factorized.rs` (`Factorization`, `FactorizedWeight`,
    `tucker_ranks`, `cp_rank`, `tt_ranks`), `SpectralConv::new_factorized` /
    `from_factorized`; parity `tests/parity_factorized{,_f64}.rs` (f32 outputs ≤ 6.6e-7,
    gradients ≤ 1.1e-6; f64 `#[ignore]`d, 2.0e-7); fixtures `tools/parity/generate_factorized.py`.
  - [x] **CM2.1b TFNO in the FNO.** `FNOConfig::factorization` and `rank` (`None`: today's
    FNO), 2.0.0's `TFNO` defaults as `FNOConfig::with_tfno_defaults` under kind `"fno"`:
    no second registered kind, the author's decision of 2026-12-08 (the plan's question 2),
    departing from this line's "second registered kind" above. *Done when:*
    2.0.0's 2D `TFNO` against a fixture, output and gradients, within D3 in f32; FNO outputs
    unchanged bit for bit. *Needs:* CM2.1a. Also CM2.1a's code-quality finding F2: one complex
    tensor type for the layers and the optimisers (`optim::galore::ComplexTensor` moved to
    `utils/`, with the products and reshape `factorized.rs` writes as tuple helpers), first,
    in its own commit; and F6: the factorised parity helper's `tensor`, `rel_max` and
    `to_corners` through the shared harness (`Fixture::data`, a host-array core of
    `rel_max_error`, the per-axis roll of `centred_to_corners`). Done 2026-12-10: `tasks/CM2.1b.md`.
- **CM2.0 Re-pin to neuraloperator main.** The parity reference moves from 2.0.0 to main at
  `a6648ee` (D1 amended 2026-12-11). Constraint 1 holds for every existing FNO output, the
  neuralop preset's included (D1's 2026-12-14 note). Split 2026-12-14 by CM2.0a:
  - [x] **CM2.0a The 2.0.0 → main review.** Every change in the modules the crate matches,
    classified (output, option, item, internal, not planned). *Done when:* the review in
    `tasks/CM2.0a.md`, the matrix's main appendix, this split. Docs only. Done 2026-12-14:
    `tasks/CM2.0a.md` (questions 1–6 there, answered by the author 2026-12-14).
  - [x] **CM2.0b Fixtures at main.** `tools/parity` on `neuraloperator` at `a6648ee` (a git
    dependency; main adds only `setuptools<80`), every CPU generator rerun at main, and a report
    per fixture file: bit for bit, within D3, changed (each traced to a change in CM2.0a's
    review), not producible (the linear-lifting pair, CM2.0a question 3), or frozen at 2.0.0
    (`generate_galore.py`'s, the author's decision B of 2026-12-14); the metadata names
    the commit (main's `__version__` still reads 2.0.0); every parity test run against them.
    Expected to change: `spectral_conv2d_odd_extent` (#688), `fno3d_scaling` (the Hermitian
    zeroing on a resized output); nothing else
    (`generate_galore.py`'s would, its `low2` refreshed at `iter == gap`, but they are frozen).
    The cuda fixtures (`generate_precision.py`) are CM2.0b2's (the author, 2026-12-15).
    *Done when:* `docs/operators/results/cm2-0b.md`, the fixtures committed as
    CM2.0a question 4 says, the parity tests passing unedited or each failure traced. *Needs:*
    CM2.0a; the pin and CM2.0a questions 3 and 4 (signed off 2026-12-14: the git dependency on
    `a6648ee` with `setuptools<80`; fixtures regenerated in place, the linear-lifting pair
    frozen as 2.0.0 fixtures on a 2.0.0-only list that `--check` at main skips and names, with
    `generate_galore.py`'s fixtures, decision B).
    `generate_adamw.py` imports `structured` from the frozen `generate_galore.py` (which imports
    the module main deleted): the helper moves to `fixtures.py` so `generate_adamw.py` reruns at
    main, its fixtures expected unchanged.
    Python and fixtures only. *Machines:* the Mac. *Sign-off.*
    Done 2026-12-14: `results/cm2-0b.md` (123 files bit for bit, 1 within D3, 4 changed,
    7 frozen; the two parity tests expected to fail fail against main's files, traced, and their
    three files are kept at 2.0.0 until CM2.0c, the author's answer (c) of 2026-12-14; finding 1:
    `spectral_conv2d_backward` changes through #702 under `fft_norm="backward"`, f32 rounding).
  - [x] **CM2.0b2 The cuda fixtures at main.** Split from CM2.0b by the author 2026-12-15
    (CM2.0b question 2). `generate_precision.py` rerun on the VM at main (`a6648ee`): the four
    files `spectral_conv1d_{half,mixed}_f32` and `fno2d_{half,mixed}_f32`, still 2.0.0's, and
    whether #702's inverse changes them. The script's documented environment,
    `tools/parity/train`, stays pinned to 2.0.0 (CM1.8's result), so the run needs a cuda
    environment at `a6648ee`. *Done when:* each of the four classed against its 2.0.0 file in
    `results/cm2-0b.md` (bit for bit, within D3, or changed and traced), the files regenerated
    in place with the commit in their metadata, and `tests/parity_precision.rs` passing
    unedited or each failure traced, and the matrix's half-precision rows and "Evidence still from
    2.0.0" updated (CM2.0g). *Needs:* CM2.0b. *Machines:* the VM (cuda), at the author's go.
    Done 2026-12-16 (`tasks/CM2.0b2.md`; `results/cm2-0b.md`, "The cuda fixtures"): the two 1D
    files bit for bit 2.0.0's, the two 2D outputs within D3 (2.7e-5 and 2.2e-5), #702's inverse
    the whole difference; `tests/parity_precision.rs` passes unedited on Flex, Metal and cuda.
  - [x] **CM2.0c The spectral layer at main.** Main's `ifftshift` (#688) removes the one-bin
    shift of 2.0.0's output on an odd extent on a non-last axis (the `SpectralConv` row's "not
    representable"): the existing `spectral_conv2d_odd_extent` and its test
    `odd_extent_is_not_representable` (`tests/parity_spectral_conv.rs`, an error above D3)
    become a parity test, with odd-extent fixtures in 3D and factorised; the limit removed from
    the matrix if they pass (CM1.9b3's odd centred count under `max_n_modes` stays: the slicing
    is unchanged). And main's Hermitian zeroing on a resized output (`fno3d_scaling`), as CM2.0a
    question 6 decides. It regenerates at main the three files CM2.0b kept at 2.0.0
    (`spectral_conv2d_odd_extent_{f32,f64}`, `fno3d_scaling_f32`; off `fixtures.FROZEN`) and
    edits their two tests, `odd_extent_is_not_representable` and `fno3d_scaling_matches_2_0_0`
    (CM2.0b question 1 (c), the author 2026-12-14). *Done when:* the odd-extent fixtures within D3 in f32; `fno3d_scaling`
    against main per question 6; FNO outputs unchanged bit for bit, the neuralop preset's
    included (D1's note). Question 6 signed off 2026-12-14: (b), the crate
    keeps its inverse (main's `enforce_hermitian_symmetry=False`), the resized case a known
    difference against main's default, checked against main with the option off; not reported
    upstream (the author's call). CM2.0b's finding 1 (`results/cm2-0b.md`): under
    `fft_norm="backward"` main's default also differs from `False` by f32 rounding
    (`spectral_conv2d_backward`, 1.4e-7), to be recorded with it. *Needs:* CM2.0b.
    Done 2026-12-15 (`tasks/CM2.0c.md`; fixtures and tests only, no file in `src/`): odd extents
    within D3 of main in f32 (2D, 3D, Tucker with gradients, the preset FNO; outputs ≤ 3.7e-7),
    the limit gone from the matrix; `fno3d_scaling` within D3 of main with the option off
    (6.1e-7, its arrays bit for bit 2.0.0's), 5.6e-3 from main's default, recorded as a test.
  - [x] **CM2.0d The FNO block options of main.** `conv_bias_kernel` (with the linear skip, a
    bias-free `"same"` convolution of kernel k, 1D–3D; an even kernel's extra cell on the high
    side, as torch) and `norm_groups` (group norm with G groups), on `FNOConfig`, `None` today's.
    *Done when:* each within D3 of main in f32 (an even and an odd kernel, 1D and 3D; G > 1);
    FNO outputs unchanged bit for bit. *Needs:* CM2.0b.
    Done 2026-12-15 (`tasks/CM2.0d.md`): `FNOConfig::{conv_bias_kernel, norm_groups}`, six
    fixtures at main (kernels 3 and 4 in 1D, 4 in 2D, 2 and 3 in 3D; 3 groups in 2D), ≤ 3.3e-6.
  - [x] **CM2.0e GaLore at main.** Main's `TensorGRaDProjector`: factors recomputed every
    `update_proj_gap` steps, the first `project` at any step, `warm_restart` (the HOOI started
    from the previous factors; `AdamW`'s default on) and `tucker_n_iter_max` (10), as
    CM2.0a question 1 decides. *Done when:* `NeuralopAdamW` with GaLore over more steps than one
    gap within D3 of main's `AdamW`, f32 and f64 (real), f32 (complex); new fixtures at main for
    main's refresh (refresh, warm start and the 10-sweep cap on), within D3; the 2.0.0 behaviour
    (the default) still checked against the frozen 2.0.0 `generate_galore.py` fixtures (CM2.0b,
    decision B), the parity tests unchanged; FNO outputs unchanged bit for bit. Question 1 signed off 2026-12-14:
    (a), main's behaviour as option values, the defaults 2.0.0's, every saved config unchanged.
    *Needs:* CM2.0b. Done 2026-12-15: `tasks/CM2.0e.md` (`tests/parity_galore_main*.rs`; the
    parity tests' one edit, two `None` fields in a struct literal, by the author's answer of
    2026-12-15).
  - [x] **CM2.0f `ICLoss` at main.** Every channel at the first time, against the label `y` (#683;
    2.0.0 took the first channel against the input `x`, so through the `Trainer` the target
    changes even with one channel), as CM2.0a question 2 decides: `ic_loss`'s second argument
    becomes the label and its doc (`equation_losses.rs`, "against the input") is rewritten; any number of spatial axes (a gap
    the crate already had against 2.0.0). *Done when:* a multi-channel 2D fixture within D3;
    the one-channel fixture unchanged. Question 2 signed off 2026-12-14: (a), `ic_loss` follows
    main (every channel, against the label, any spatial rank). *Needs:* CM2.0b.
    Done 2026-12-15 (`tasks/CM2.0f.md`): `ic_loss2d` (3 channels, 2D) equal to main in f32,
    4.3e-16 in f64; `equation_losses_{f32,f64}` regenerate bit for bit.
  - [x] **CM2.0g The re-pin's close.** The feature matrix read against main (its title, every
    row's status, the options appendix regenerated with `ast` from `a6648ee`, the main appendix
    folded in), `tools/parity/README.md`, root `CLAUDE.md`'s 2.0.0 lines, and the proposal's 2.0.0 references as a correction for
    sign-off. *Done when:* the matrix names main throughout and no row cites a 2.0.0 behaviour
    main lacks without saying so. *Needs:* CM2.0b–f; signed off 2026-12-16 (the author): CM2.0g
    does not wait for CM2.0b2. Docs only. It also asks the author what to
    do with `matrix_galore_f32_matches_2_0_0_f64` on metal (CM2.0e: 1.604e-5 against its bound
    1.395e-5, on `main` too; CI runs Flex only, where it passes).
    Done 2026-12-16 (`tasks/CM2.0g.md`): the matrix, its options appendix, the parity README and
    `CLAUDE.md` at main; the half-precision rows said their cuda fixtures were 2.0.0's, until
    CM2.0b2. Its two questions signed off 2026-12-16 (the author): "yes go with (a) for both": on a
    GPU backend the metal case is bounded by twice the reference's own f32 error (2.79e-5; the
    error is 1.316e-5 or 1.604e-5 by the kernels CubeCL's autotuner picks), Flex's bound unchanged;
    the proposal's correction applied as draft 0.3.
- **CM2.2 UNO.** Resolution-changing blocks on `resample`. *Needs:* M1. UNO's blocks take the
  same options, so `FNOConfig::init`'s option checks move first into one private `validate`
  (CM2.0d's code-quality review, F3). As the second
  registered kind (CM0.8's follow-up): a model built by name needs a `Module` whose parameter
  paths match the kind's own saved weights (Burn's derived enum `Module` prefixes the
  variant, `Fno.`), by a path remap at load or a hand-written `Module`; or none, if every
  reader stays generic over `M: Operator`. Then also whether `any_model_config` (one caller,
  `tracking/builder`) still earns its place (CM0.8's code-quality F-C). And, as the second
  spectral model, `SpectralLayers` moved out of `models/fno/` into `models/operator.rs` or a
  `models/spectral.rs`, the FNO keeping its impl (CM0.8's code-quality F-A; the author,
  2026-12-10: kept FNO-side until then). At main (CM2.0a) UNO's `integral_operator` reaches its
  blocks (2.0.0 ignored it), and `norm_groups`, `enforce_hermitian_symmetry` are new. Split 2026-12-16
  into CM2.2a–e. Signed off 2026-12-16 (the author), `tasks/CM2.2a.md`'s questions: 1, the split,
  yes; 2–7, (a) for all six: 2 one block forward on a borrowed view, the FNO's parameter paths
  unchanged; 3 a flat `UNOConfig` whose layers derive one-layer `FNOConfig`s; 4 the readers stay
  generic, no `Module` enum, `any_model_config` kept; 5 the UNO returns `None` for its spectral
  layers, `SpectralLayers` moves to `models/operator.rs`; 6 a linear channel-MLP skip by default,
  the difference from main documented; 7 `iterative_resample` and `resample` on some axes only
  not planned.
  - [x] **CM2.2a `FNOConfig::validate`.** *Done when:* `FNOConfig::init` starts with one private
    `validate` holding every option check it made itself, the messages unchanged; the existing panic
    tests pass unedited; FNO outputs unchanged bit for bit. *Needs:* M1.
    Done 2026-12-16: plan `docs/operators/tasks/CM2.2a.md`; `models/fno/config.rs`.
  - [x] **CM2.2b One block for both models.** The FNO's block forward and the builders of its parts
    (convolution, skips, channel MLP, norms) take an input and an output width and no longer
    need an `FNO`; a caller of the convolution's builder runs `validate` first, as the builder no
    longer rejects a factorised separable weight (CM2.2a's plan review). *Done when:* a block with different widths in and out, at a changed resolution,
    within D3 of main's `FNOBlocks`; the FNO's parameter paths and outputs unchanged (bit for
    bit). *Needs:* CM2.2a.
    Done 2026-12-16: plan `docs/operators/tasks/CM2.2b.md`; `models/fno/block.rs`,
    `FNOConfig::init_block`. Main's Hermitian default differs where a layer's output is resized and
    its kept modes fill the last axis (CM2.0c): CM2.2c's fixtures and docs take it into account.
  - [x] **CM2.2c The `UNO` model.** `models/uno/`: the config, the horizontal skips, the domain
    padding cropped by the end-to-end scaling. *Done when:* 1D, 2D and 3D fixtures at main within
    D3 in f32, with a custom skip map, domain padding, a group norm and a factorised weight among
    them, and the gradients of one; its feature-matrix row set. *Needs:* CM2.2b.
    Done 2026-12-18: plan `docs/operators/tasks/CM2.2c.md`; `models/uno/`.
  - [x] **CM2.2d The UNO in the stack.** Kind `"uno"` in the registry, the MLflow export's arm,
    `SpectralLayers`' place, `train_poisson` and `predict_poisson` on a UNO. *Done when:* a
    UNO run trains, resumes, reloads and is scored from its run directory, and an FNO run directory
    still loads; FNO outputs unchanged bit for bit. *Needs:* CM2.2c.
    Done 2026-12-18: plan `docs/operators/tasks/CM2.2d.md`. Follow-up, from its Mac run: a
    `--resume` of a run that already finished panics in `train_and_save`'s `save_weights` (the
    weights file exists); `examples/train/common/run.rs`, every training example and model.
  - [x] **CM2.2e The UNO's benchmark run** (proposal §6.4). 2D Poisson at the Phase 5 baseline's
    data, epochs and seed, beside the FNO. *Done when:* the report gives both models' five errors,
    parameters and seconds per epoch. *Needs:* CM2.2d, CM2.2f. *Machines:* the A100 VM, on the
    author's go.
    Done 2026-12-21: plan `docs/operators/tasks/CM2.2e.md`; report `docs/operators/results/cm2-2e.md`
    (one seed, A100, cuda; the FNO rerun at the same commit): error 4 UNO 4.66e-3, FNO 9.76e-3;
    1,405,761 against 2,368,001 parameters; 10.09 against 5.34 s/epoch. Follow-up, not a task
    until the author asks: the UNO's spread over seeds, and the share of its epoch spent building
    the resize matrices on the host (CM2.2f's note on caching them).
  - [x] **CM2.2f A 2D resize with a GPU backward for the UNO's skips.** Answer (b) of
    `tasks/CM2.2c.md`'s question 1, the author 2026-12-18: Burn's GPU backends have no bicubic
    interpolation backward, so a 2D UNO that changes the resolution trains on Flex only. The 2D
    resample as two products with torch's bicubic interpolation matrices (separable), which every
    backend differentiates, used for the UNO's resizes only (its horizontal skips, and its blocks' skips, whose
    `FNOBlock` the FNO shares: how, CM2.2f's plan); the FNO
    keeps Burn's bicubic resize and its exact bits (`fno_bit_identity`'s `sweep_forward` holds 2D
    scaled FNOs), so a 2D `FNO` that changes the resolution still trains on Flex only, a recorded
    limit, and the two resize paths are a known difference. *Done when:* the UNO's 2D fixtures within
    D3 of main with the new resize, the gradients of one on Flex and Metal; FNO outputs unchanged bit
    for bit. *Needs:* CM2.2c.
    Done 2026-12-18: plan `docs/operators/tasks/CM2.2f.md`; `layers::resample::resample_separable`;
    `BlockRef`'s `resize` field (question 1 (a), the author 2026-12-18): the FNO's layers pass
    `resample`, `FNOBlock` `resample_separable`, so `FNOBlock`'s 2D resized outputs moved by rounding
    (a deliberate change, the author's, 2026-12-18); `uno2d_tucker`'s gradients on Flex and Metal.
- **CM2.3 LocalNO.** Differential and DISCO convolutions, `local_no_block`. *Needs:* M1.
  At main (CM2.0a) `norm_groups` and `enforce_hermitian_symmetry` are new. Split 2026-12-18 into
  CM2.3a–d (CM2.3d from question 5). Signed off 2026-12-18 (the author), `tasks/CM2.3a.md`'s
  questions: "(a) for all five":
  1 the split; 2 `BlockRef` gains an optional local term, the FNO, `FNOBlock` and the UNO passing
  `None`; 3 a `LocalNO<R>` of its own, a flat `LocalNOConfig` with main's names and defaults
  deriving an `FNOConfig`; 4 pre-activation with a differential layer rejected (main fails on it);
  5 only the equidistant 2D DISCO convolution with the piecewise-linear basis.
  - [x] **CM2.3a The two convolutions.** `FiniteDifferenceConvolution` and
    `EquidistantDiscreteContinuousConv2d` (piecewise-linear basis). *Done when:* the finite-difference
    convolution in 1D, 2D and 3D (each padding mode, grouped and mixed) and the DISCO convolution
    (isotropic and anisotropic kernels, odd and even radial counts, groups, a stride) within D3 of
    main in f32 and f64. *Needs:* M1.
    Done 2026-12-18: plan `docs/operators/tasks/CM2.3a.md`; `layers/differential_conv.rs`,
    `layers/disco.rs`, the shared `pointwise::{conv_nd, torch_conv_weight}`; parity
    `tests/parity_local_conv{,_f64}.rs` (f32 ≤ 2.3e-7, f64 ≤ 3.5e-16). Main computes the DISCO
    filter in f32, and at its default cutoff the support's edge lies on grid points, where f32
    rounding (and torch's vectorised `arctan2`) decides the values: the crate follows torch's
    arithmetic there. Left for later: `num_traits::Float` in place of the filter's own `Real`
    trait (code-quality F4; it would add a direct dependency).
  - [x] **CM2.3b1 The shared code.** From CM2.2c's code review (`tasks/CM2.2c.md`, question 2,
    signed off 2026-12-18, the author: (a)): the domain padding's pad and crop as functions of
    `layers/` that the FNO, the UNO and the LocalNO share, and the coordinate channels
    (`PositionalEmbedding`, `append_coordinates`) and the layout permutes moved out of
    `models/fno/` to `layers/`. *Done when:* the FNO and the UNO use them, no test's assertion
    edited; FNO outputs unchanged bit for bit. *Needs:* CM2.3a, CM2.2c. Split from CM2.3b
    2026-12-18 (the author's go for the step as its own PR). Done 2026-12-18
    (`tasks/CM2.3b1.md`).
  - [x] **CM2.3b2 The LocalNO.** `models/local_no/`: the config, the block forward through
    `BlockRef`'s local term, the model. *Done when:* main's `LocalNO` in 2D (DISCO and differential
    layers, a layer of each off, a group norm, a channel MLP, a factorised weight) and in 1D and 3D
    (differential layers only) within D3 in f32, and the gradients of one; its feature-matrix rows
    set; FNO outputs unchanged bit for bit. *Needs:* CM2.3b1. Also, from CM2.3b1's code review
    (F4, F5, F8): the coordinate option resolved once at `init` instead of three meanings of
    `Option<PositionalEmbedding>` at each forward, if the LocalNO would otherwise repeat them;
    `grid_cl`'s tests moved beside it in `layers/embedding.rs`; the FNO's `pad_spatial` inlined;
    and (its second round, R1) one representation of "no domain padding" for the FNO and the UNO
    (`Option<Vec<f64>>`, `Some` only when a fraction is non-zero) before the LocalNO adds a third.
    Done 2026-12-21 (`tasks/CM2.3b2.md`): 1D–3D within D3 of main in f32, the gradients
    against main's f64 evaluation (the author's answer (a), 2026-12-18, for gradient fixtures
    from then on). Of the review follow-ups above, R1 is half met: the LocalNO stores its
    domain padding as the UNO does (`Option<Vec<f64>>`, unfiltered: zero pads change nothing), so
    two contracts remain, the FNO's and the models'; the LocalNO takes the coordinate option as
    the UNO (F4) and needs neither F5 nor F8, so these move to CM2.3c (code review 2026-12-18).
  - [ ] **CM2.3c The LocalNO in the stack.** Kind `"localno"` in the registry, `train_poisson` and
    `predict_poisson` on a LocalNO, as CM2.2d for the UNO. *Done when:* a LocalNO run trains,
    resumes, reloads and is scored from its run directory; FNO outputs unchanged bit for bit.
    *Needs:* CM2.3b2. Not taken until the author asks. With it, CM2.3b1's review follow-ups
    F4, F5, F8 and R1 (the CM2.3b2 line above), and CM2.3b2's (code quality, 2026-12-18): F2,
    the local terms behind an opaque hook that `local_no/` implements, so `block.rs` only adds
    tensors (with F8, the DISCO term's rank cast); F3, one model shell for the UNO and the
    LocalNO (lifting, coordinates, domain padding, crop, projection); F4, one home for a
    block's norms (`FNOBlock`'s, so the LocalNO's own `norms` goes).
  - [ ] **CM2.3d The other DISCO convolutions.** Main's unstructured `DiscreteContinuousConv2d`,
    the two transposes and the Morlet and Zernike bases. *Done when:* each within D3 of main.
    *Needs:* CM2.3a. Not taken until the author asks.
- **CM2.4 Fourier continuation.** `FCLegendre`, `FCGram`. *Needs:* M1, waived by the
  author 2026-12-02 (no code dependency on CM1.7 or CM1.8; D6's order of M2 and M3 is
  otherwise kept for the M1 gate). With it, `FourierDiff`'s `use_fc`, and the two
  `FourierDiff` options CM1.6c left out: `low_pass_filter_ratio` and the mixed
  `derivative` / `compute_multiple_derivatives`. Split 2026-12-02:
  - [x] **CM2.4a The continuation layer.** `FCLegendre` and `FCGram` (2.0.0's precomputed
    matrices for d = 2–8, 50 points, vendored): the extension matrix, `extend` along any
    axes, `restrict`. *Done when:* the extension matrices and `extend`/`restrict` in 1D–3D
    against 2.0.0 fixtures within D3 (f32 and f64; no FFT involved). *Needs:* CM0.5, M1
    waived as above.
    Done 2026-12-02: plan `docs/operators/tasks/CM2.4a.md`;
    `layers/fourier_continuation.rs`, `layers/fcgram_matrices/`; parity
    `tests/parity_losses{,_f64}.rs` (f32 ≤ 3.3e-7; f64 Gram ≤ 1.5e-16, Legendre within 1e-11
    of 2.0.0's `pinv` and within D3 of exact arithmetic, signed off 2026-12-02: in f64,
    FCLegendre outputs against 2.0.0 within 1e-11 (cond(X)·ε at d = 5), plus an
    exact-arithmetic matrix key in the fixture checked within D3 (1e-12); FCGram stays at D3).
  - [x] **CM2.4b `FourierDiff` options.** `use_fc` (Legendre or Gram, `fc_degree`,
    `fc_n_additional_pts`), `low_pass_filter_ratio`, the mixed `derivative` and
    `compute_multiple_derivatives`. *Done when:* each against 2.0.0 fixtures within D3
    (f32; f64 `#[ignore]`d as CM1.6c's, Flex's f32 twiddles). *Needs:* CM2.4a. Also
    CM2.4a's code-quality findings: one helper for the contraction along an axis shared by
    `FourierContinuation::extend` and `MatrixDiff::partial` (F1, `MatrixDiff` bit for bit
    unchanged), and the extension matrix uploaded once per axis length rather than on every
    `extend` (F6), as `FourierDiff` will call it every step.
    Done 2026-12-02: plan `docs/operators/tasks/CM2.4b.md`; `losses/differentiation.rs`
    (`FourierDiff`'s `fc`, `low_pass_filter_ratio`, `derivative`, `derivatives`),
    `layers/fourier_continuation.rs` (F1, F6); parity `tests/parity_losses{,_f64}.rs` (f32
    ≤ 1.0e-6 without continuation; with it within 2e-3, signed off 2026-12-02: in f32, the
    use_fc configurations against 2.0.0's f32 fixture within 2e-3, with the control test
    showing a one-point domain-scaling error fails it; every configuration without
    continuation stays at D3; the f64 test `#[ignore]`d as in CM1.6c with its error
    recorded (1.5e-7)).
- [x] **CM2.4c (optional) Tidy `losses/differentiation.rs`.** CM2.4b's code-quality
  findings 1 and 6: one 1D spectral kernel for CM1.6c's `FourierDiff::partial` and
  CM2.4b's `derivatives_1d` (two copies of rfft, kᵖ, the Nyquist rule, iᵖ, irfft), and the
  file (925 lines, four types) split into `losses/differentiation/{mod,finite,fourier,matrix}.rs`.
  *Done when:* the existing `FourierDiff` outputs bit for bit unchanged (a bit-equality test
  written first) and the parity tests unedited. *Needs:* CM2.4b, and the author's go on
  replacing CM1.6c's code path (CM2.4b kept it verbatim).
  The author's go given 2026-12-04. Done 2026-12-04: plan `docs/operators/tasks/CM2.4c.md`;
  `losses/differentiation/{mod,finite,fourier,matrix}.rs` (`spectral_1d`, the one 1D kernel);
  bit identity `tests/fourier_diff_bit_identity.rs` (16 dumps `cmp` equal to `main`'s).
- [x] **CM2.5 Equation losses (PINO).** `equation_losses` on CM1.6's derivatives; the
  crate's Chebyshev differentiation as a second path. *Needs:* CM1.6a (2.0.0's
  `equation_losses` imports only `FiniteDiff`). Done 2026-11-26: plan
  `docs/operators/tasks/CM2.5.md`; `losses/equation_losses.rs` (`BurgersEqnLoss`,
  `ic_loss`, the nonlinear Poisson losses on a point list and on a grid), `GridDiff` and
  `MatrixDiff` in `losses/differentiation.rs` (`MatrixDiff::chebyshev` behind `datagen`);
  parity `tests/parity_losses{,_f64}.rs` (≤ 6.9e-8 f32, ≤ 5.3e-16 f64). 2.0.0's
  `autograd` method (derivatives with respect to point-cloud queries) moves to CM3.4.
- [ ] **CM2.6 UQNO.** *Needs:* M1, CM1.6a (quantile loss).
- [ ] **CM2.7 Divergence-free spectral projection.** *Needs:* M1.
- [ ] **CM2.8 (optional) Complex data.** 2.0.0's `complex_data`: complex lifting and
  projection, `ComplexValued`, `CGELU`, `ctanh`, the spectral layer on a complex input
  (a full `cfft`). First a spike on complex arithmetic over paired real tensors (R2).
  Taken only if an operator or dataset needs it (the author, M1 gate Q1, 2026-12-09).
  *Needs:* M1. Main adds `cselu` (CM2.0a).
- [ ] **CM2.9 ConditionalFNO.** Main's `ConditionalFNO`, `ConditionalFNOBlocks` and
  `ConditionalSpectralConv` (#739): FiLM after each norm site and per-mode spectral modulation
  (`real`, `complex`, `polar`; power or sinusoidal mode embedding), the conditioning embedding a
  `forward` argument. *Done when:* each within D3 of main in f32; FNO outputs unchanged bit for
  bit. *Needs:* CM2.0c. Added by CM2.0a; after M2's existing 2.0.0 tasks, its order chosen when
  reached (the author, 2026-12-14).
- [ ] **CM2.10 RNO.** Main's `RNOCell`, `RNOBlock`, `RNO` (a GRU whose products are FNO
  blocks). *Done when:* within D3 of main in f32 over a short sequence. *Needs:* CM2.0b. Added by
  CM2.0a; after M2's existing 2.0.0 tasks, its order chosen when reached (the author, 2026-12-14).

## M3: The costly operators

- [x] **CM3.1 Spike: spherical harmonic transforms.** Legendre quadrature and the
  transform in Rust against torch_harmonics. *Done when:* a spike report with accuracy
  and cost. *Needs:* M1. Done 2026-12-16: plan `docs/operators/tasks/CM3.1.md`, report
  `spikes/sht/REPORT.md` (on Burn's `rfft`, `irfft` and matmul; f32 within D3 of
  torch_harmonics 0.7.4 on Flex and Metal, gradient included).
- [ ] **CM3.2 SFNO.** *Needs:* CM3.1. From CM3.1's report ("For CM3.2"): start from
  `spikes/sht/src/lib.rs`, one pair of tables shared by the layers; propose a CONVENTIONS section
  for spherical grids; a guard or the scaled recurrence above degree 1,900; cuda timings of the
  transform (*Machines:* the VM).
- [ ] **CM3.3 Point-cloud inputs.** Neighbour search, segment reductions, the GNO block,
  the trait's input type (R4). *Needs:* M1.
- [ ] **CM3.4 GINO and FNOGNO.** *Needs:* CM3.3. With them 2.0.0's
  `PoissonInteriorLoss` `method="autograd"`: the output's first and second derivatives
  with respect to the query points, for `losses::equation_losses::PoissonEqnLoss::points`
  (CM2.5 takes them as arguments; Burn's autodiff is first order: `.grad()` returns a
  tensor with no autodiff association, so a derivative cannot be differentiated again).
  Routes, agreed with the author 2026-11-26 to be chosen when CM3.4 starts: first, finite
  differences in the query points (1 + 2D forward passes, one backward; O(h²), about 1e-4
  relative in f32, an estimate); if too inaccurate, the layers' derivatives with respect to
  the query points written by hand (exact). Finite differences would miss D3 (1e-5)
  against 2.0.0's autograd values, so that parity test needs a tolerance signed off by the
  author.
- [ ] **CM3.5 CODANO.** Attention kernel integral, CODA layer. *Needs:* M1.
- **CM3.6 GaLore.** `tensor_galore_projector`. *Needs:* CM0.3. Split 2026-11-27:
  - [x] **CM3.6a Real tensors.** The projector, tensorly's HOOI Tucker factors and rank
    rules. *Done when:* factors, `project` and `project_back` against fixtures. *Needs:*
    CM0.3. Done 2026-11-27: `docs/operators/tasks/CM3.6a.md`.
  - [x] **CM3.6b Complex tensors.** 2.0.0's complex Tucker (complex SVD, phase sign rule)
    for the spectral weights. *Done when:* against complex fixtures. *Needs:* CM3.6a. Done
    2026-11-27: `docs/operators/tasks/CM3.6b.md` (entry for entry where every unfolding is
    wide; up to phase where one is tall, 2.0.0's phases being ill-conditioned there).
  - [x] **CM3.6c Periodic factor refresh (opt-in).** 2.0.0 computes GaLore's Tucker
    factors once and never refreshes them, though its design intends a refresh every k
    steps; an option for that refresh, off by default, so the default stays 2.0.0's
    behaviour and its parity (the author, 2026-11-27, CM3.6a PR question). *Done when:*
    a test that the factors change every k steps when on and never when off, and the
    CM3.6a parity tests unchanged. *Needs:* CM3.6a. Done 2026-11-27:
    `docs/operators/tasks/CM3.6c.md` (`TensorGaLoreProjector::with_refresh`; 2.0.0's
    `warm_restart` and `tucker_n_iter_max` still not offered; both take effect at main, CM2.0e).
- [ ] **CM3.7 OTNO.** Main's `OTNO` and its data (`OTDataModule`, `CarOTDataset`: Sinkhorn by
  POT, meshes by open3d). First a spike on the optimal-transport encoding in Rust or as
  precomputed inputs. *Done when:* the spike's report, then `OTNO` within D3 of main in f32 on
  main's bundled OT sample. *Needs:* CM2.0b. Added by CM2.0a.
- [ ] **CM3.8 TensorGRaD.** Main's `TensorGRaD` optimiser (low-rank and sparse residual
  branches), `UnstructuredSparseProjector`, `fno_tensorgrad_param_groups`. *Done when:* a few
  steps of `TensorGRaD` on an FNO's parameter groups within D3 of main (f32; the sparse branch's
  random indices from the fixture); FNO outputs unchanged bit for bit. *Needs:* CM2.0e.
  Added by CM2.0a.

## M4: Beyond `neuraloperator`

Operators from the author's reading, one task each, under the recipe of proposal §6.4.
Candidates (not yet chosen): Spectral Neural Operator (Chebyshev basis), Convolutional
Neural Operator, Wavelet Neural Operator, Laplace Neural Operator, Neural Spectral
Methods.

## M5: Other stacks and an application

Added 2026-12-21 at the author's request (proposal draft 0.4, §10.1–10.3). Part 1 compares
the crate with `neuraloperator` on PyTorch, MLX and NeuralOperators.jl under the proposal's
fair-comparison rules (D11), on an AMD GPU too when one is accessible (CM5.9, optional);
part 2 is two applications of the library, B then A (D15); part 3 is precision as a cost on
the A100 (CM5.10, moved from the replication objective's D20). The Python and
Julia code stays in `tools/bench/`, outside the crate and CI (D12). M5 needs only M1 (D9).

**Gate:** the comparison report (CM5.7) gives every measure on both machines for each stack
that runs there, or says why not; each application meets its acceptance criterion
(proposal §10.2) or the report explains the miss; CM5.10's precision report is done; FNO outputs unchanged bit for bit.

- [x] **CM5.1 The comparison's inventory and protocol.** Each stack's pinned version and what
  it runs where (proposal R8: torch 2.9.0's MPS FFTs and their backward; Reactant.jl on the
  Mac; MLX's precision on Metal, and whether MLX's CUDA backend runs on the VM's aarch64
  Linux, from its documentation); the feature matrix's new "Other stacks" section (each
  stack's FNO mapped to the crate's, option by option); `tools/bench/README.md` with D11's
  rules and the one JSON record schema. *Done when:* the plan `tasks/CM5.1.md`, the matrix
  section and the README, checked by an agent independent of the writer. *Needs:* D9–D12.
  *Sign-off:* the stacks' column per machine. Report: `docs/operators/results/cm5-1.md`.
- [ ] **CM5.2 The Rust benchmarks.** `spikes/ops_bench`, a non-default workspace member:
  `rfft`/`irfft`, the spectral contraction (forward, and forward plus backward) and matmul at
  D10's shapes on Burn's backends, and the inference latency of a trained run directory; one
  record per measurement in CM5.1's schema; the D14 sampler. *Done when:* records on Flex and
  Metal on the Mac (cuda in CM5.6b). *Needs:* CM5.1, D14.
- [ ] **CM5.3 The torch side.** `tools/bench/torch/`, its own uv lock at `a6648ee` with
  `tools/parity`'s pins (`tools/parity/train/` stays at 2.0.0): the same operations and
  latency on CPU, MPS (where CM5.1 found it runs) and CUDA; a training script adapted from
  `tools/parity/train/train_poisson.py` with D11's settings, `torch.mps.synchronize` on the
  Mac, and the D14 sampler. *Done when:* `neuraloperator`'s FNO configured as the crate's gives the crate's
  outputs on the crate's weights within D3 on the CPU; records on the Mac. *Needs:* CM5.1,
  D13. From CM5.1: main's stock `FNO` cannot be configured as the crate's, so the model is
  `CrateFNO` (`tools/parity/generate.py`; its question 3); its forward and backward on MPS, supported by torch's
  sources and tests but not run here, come before any timing.
- [ ] **CM5.4 The MLX FNO.** `tools/bench/mlx/`: a minimal MLX port of the crate's FNO
  (CONVENTIONS' layouts, the crate's weights loaded), its training loop at D10's
  configuration, the operations and latency on MLX's CPU and Metal. *Done when:* outputs on
  the crate's weights within D3 on MLX's CPU, the Metal difference recorded; one short run
  trains. *Needs:* CM5.1, D13. From CM5.1: `MLX_ENABLE_TF32=0` in the environment (its question 3), Adam with
  `bias_correction=True`, spectral weights as two real arrays.
- [ ] **CM5.5 The Julia side.** `tools/bench/julia/` (`Project.toml`, `Manifest.toml`):
  NeuralOperators.jl 0.7.5's `FourierNeuralOperator` nearest the crate's FNO
  (`chs = (3, 32, 32, 32, 32, 32, 128, 1)`, `modes = (12, 12)`, `σ = relu`; its kept modes,
  last activation, unbiased skip and Glorot initialisation differ, proposal §10.1), a Lux
  training loop at D10's configuration, the operations on FFTW and, where it runs, Reactant.
  *Done when:* the model's differences from the crate's listed with its parameter count; its
  trained seed-mean error 4 against the crate's (D13); one short run trains. *Needs:* CM5.1, D13.
  From CM5.1: the differences are in the feature matrix's "Other stacks"; training on plain Lux
  needs a CPU gradient the package does not test (Zygote), so that comes first; Julia 1.10 (its question 2), the only
  version Reactant tests on macOS and aarch64 Linux.
- [ ] **CM5.6 The comparison runs.** Split by machine:
  - [ ] **CM5.6a On the Mac.** The crate on Metal and Flex, torch on MPS or the CPU, MLX on
    Metal, Julia on the CPU: D10's configurations, three seeds, the latency and operation
    benchmarks, under D11. *Done when:* `results/cm5-6a.md` with every record. *Needs:*
    CM5.2–CM5.5.
  - [ ] **CM5.6b On the A100.** The crate on cuda, torch on CUDA, Julia through Reactant on
    CUDA and MLX on CUDA where CM5.1 and CM5.5 found they run (MLX: no wheel for the VM, CM5.1's
    question 1); first Reactant's `HIGHEST` and `DEFAULT` matmuls against f64 (CM5.1); the GPU idle (D11 rule 6).
    Gives CM1.8b's missing per-process memory figure. *Done when:* `results/cm5-6b.md` with
    every record. *Needs:* CM5.2–CM5.5, CM2.2e (D9). *Machines:* the A100 VM, on the
    author's go.
- [ ] **CM5.7 The comparison report.** `results/cm5.md`: one table per measure across stacks
  and machines; output and trained-accuracy parity per stack (D13); the crate's gap located
  per operation (proposal R7); the feature matrix's "Other stacks" rows set. *Done when:*
  every number checked against the records by an agent independent of the writer. *Needs:*
  CM5.6a, CM5.6b. *Sign-off.*
- **CM5.8 The applications.** D15 (the author, 2026-12-21): B first, then A (proposal §10.2).
  - [ ] **CM5.8a One binary, no Python (B).** `train_poisson` and `predict_poisson` built on the
    VM with `--no-default-features --features cuda`, copied to an empty directory and run under
    `env -i` on one GPU with the driver and NVRTC named; the report against §10.2's criterion
    for B. *Needs:* D15. *Machines:* the A100 VM, on the author's go.
  - [ ] **CM5.8b Solver C's warm start (A, part 1).** A warm-start entry for solver C
    (`pde/poisson/sparse.rs`, behind `datagen`; its cold solve unchanged bit for bit) and the
    warm start's measured initial relative residual and energy-norm error on the test samples:
    a go or no-go for CM5.8c. *Needs:* CM5.8a. *Machines:* none (the Mac). *Sign-off.*
  - [ ] **CM5.8c The solver with the operator (A, part 2).** The example that solves the test
    splits at n = 65, 129 and 257 cold and from the FNO's prediction (one trained run per
    stage), and its report against §10.2's criterion for A. *Needs:* CM5.8b and its go.
    *Machines:* none (the Mac).
- **CM5.9 (optional) AMD GPUs.** The author's request of 2026-12-21 (D16, proposal §10.1
  "AMD GPUs"). *Needs:* access to an AMD GPU (Linux, ROCm with HIP bindings in
  `cubecl-hip-sys`), besides what each part lists. Split in two:
  - [ ] **CM5.9a The `rocm` backend.** The `rocm` feature (`burn/rocm`), the no-backend
    `compile_error!`, `backend_features`, CLAUDE.md's backend line; on the AMD GPU the parity
    tests and `tests/gpu_parity.rs` (its 2D replay check) with `--features rocm`, and the
    matmul precision checked (rule 1). *Done when:* clippy and the tests with the feature on
    the machine; the parity tests within their tolerances or each miss recorded; FNO outputs
    unchanged bit for bit on the other backends. *Needs:* D16, an AMD GPU. *Machines:* the AMD
    GPU.
  - [ ] **CM5.9b The comparison on the AMD GPU.** D10's configurations and the operation
    benchmarks under D11: the crate on `rocm`, torch 2.9.0's ROCm 6.4 build, NeuralOperators.jl
    through Reactant's ROCm backend where it runs; MLX has no AMD backend. *Done when:*
    `results/cm5-9b.md` with every record, and its table in CM5.7's report (or a follow-up if
    CM5.7 is done). *Needs:* CM5.9a, CM5.2–CM5.5. *Machines:* the AMD GPU.
    From CM5.1: add `rocm` and the machine to the record schema.
- [ ] **CM5.10 Precision as a cost on the A100.** Proposal §10.3, moved from the replication
  objective's D20 (its CP5.8) by the author, 2026-12-21. AdamW on Navier–Stokes
  (`train_navier_stokes`) and on 2D Poisson at M5's configuration, in the crate's three arms
  (f32 with TF32 off; TF32 matmuls, FFTs f32, switched by a `cubek.toml` in the working
  directory `runs/tf32/` inside the checkout; f16 by `MIXED_PRECISION=1`) and PyTorch's three
  (f32, TF32, AMP with the FFTs in f32) at the same configurations; `Arm::AdamW` added to
  `train_poisson` (examples only; FNO outputs unchanged bit for bit). A two-epoch probe of every arm; a full run only where an
  arm is at least 1.3× faster an epoch than its stack's f32 arm with a finite loss. *Done
  when:* `results/cm5-10.md` gives epoch time, peak memory (D14) and the error reached at
  equal epochs and equal wall clock for every arm run, the probes of the rest, which kernels
  ran in TF32 (no convolution in the f32 arm), and Gauss–Newton in f16 recorded as a known
  limit (no exact J v in Burn). *Needs:* D17, CM5.2 (the sampler), CM5.3 (the torch
  environment). *Machines:* the A100 VM, on the author's go. From CM5.1: `metrics.csv` holds the test L²
  per epoch, not error 4, so Poisson's error 4 at equal wall clock needs an evaluation of its own.
