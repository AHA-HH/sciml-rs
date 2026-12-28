# sciml-rs

Neural operators in Rust, on [Burn](https://burn.dev). One crate: package `sciml-rs`,
library `sciml_rs`. The Fourier Neural Operator (FNO) is the model implemented so far.
Tensor rank is a compile-time parameter, so the spatial dimension D is fixed by the type:
`FNO<3>` with `modes: vec![16]` is 1D, `FNO<4>` with `modes: vec![12, 12]` is 2D (R = D + 2).

## Source of truth
- `docs/CONVENTIONS.md` defines tensor layouts, coordinate grids, padding, FFT
  normalisation, mode truncation and initialisation. Never change a convention in code;
  propose the change in the PR description and bump `CONVENTION_VERSION` there.
- Cite conventions in doc comments as `CONVENTIONS §n`.
- `docs/experiments.md` (2026-12-21): every experiment of every objective, one table each
  in completion order, and the Queue of planned ones; `/next-task` and `/milestone-gate`
  keep it current in the same PR.
- Docs are organised by objective (`docs/README.md`, 2026-11-11): design documents in
  `docs/design/`, one folder per objective. Phase and milestone numbers restart per
  objective, so name the objective with the number ("2D Phase 10 T3", "3D CL2.1").
- Objective 3D (3D Poisson, then 3D Laplace): proposal
  docs/design/3d-chebyshev-laplace-fno.md (draft 0.2, 2026-11-11, nothing signed off);
  milestones L0–L5, tasks `CL<m>.<n>`, decisions D0–D8 in docs/laplace3d/roadmap.md; log
  docs/laplace3d/progress.md; each task's plan docs/laplace3d/tasks/<ID>.md. Constraint 1:
  every 2D output stays bit for bit identical.
- Objective library (neural operators: `neuraloperator` and beyond; the reference is its main at
  `a6648ee` since 2026-12-11, D1 amended, 2.0.0 the earlier pin): proposal
  docs/design/neural-operator-library.md (draft 0.4, 2026-12-21, M5 added; draft 0.3 the reference at main; D0, draft 0.1 as the
  plan, signed off 2026-11-24), development wireframes in its §4;
  milestones M0–M5 (M5, added 2026-12-21: comparisons with `neuraloperator` on PyTorch, MLX
  and NeuralOperators.jl, code in `tools/bench/` outside CI, and two applications (one binary, then the FNO in the Q1 CG solver), an optional AMD GPU task
  waiting on hardware, and f16/TF32 as a cost on the A100 (CM5.10, from replication D20);
  D9–D17 signed off 2026-12-21), tasks `CM<m>.<n>`, decisions D0–D17 in docs/operators/roadmap.md; feature matrix docs/operators/feature-matrix.md; log
  docs/operators/progress.md. Constraint 1: every existing FNO output stays bit for bit
  identical. Python (fixtures from main, a few still 2.0.0's:
  the feature matrix's header) stays outside CI. "Main's" `neuraloperator` items below are at `a6648ee`.
- Objective optimisers (L-BFGS and SOAP against Adam and Gauss–Newton, 2D then 3D):
  proposal docs/design/optimisers.md (draft 0.2, 2026-11-24, the plan of record; D0 and D2
  signed off; adds the Burgers replication of PETScML (Zampini et al. 2024) as O1; draft 0.3,
  2026-12-21, adds O6, Gauss–Newton (then L-BFGS) across the VM's two GPUs, §14, D15–D19
  signed off 2026-12-21);
  milestones O0–O6, tasks `CO<m>.<n>`, decisions D0–D19 in docs/optimisers/roadmap.md;
  log docs/optimisers/progress.md; reading notes docs/optimisers/references.md.
  Constraint 1: every existing output, Adam and Gauss–Newton included, stays bit for bit
  identical.
- Objective replication (PETScML's FNO results, Burgers 1D then Navier–Stokes, for REF,
  TR-GN, LS-GN and L-BFGS in their own library, and why their second-order solvers
  plateau): proposal docs/design/petscml-replication.md (draft 0.5, 2026-12-21; active: P0–P2
  closed, P4's runs done 2026-12-22 (CP4.4b, CP4.4c), its gate next, P5 added 2026-12-21, why the Navier–Stokes stall
  happens, D14–D22 signed off or decided 2026-12-21 (f16 to the library's M5); D0–D8 signed off 2026-12-03); milestones P0–P5, tasks `CP<m>.<n>`, decisions in
  docs/replication/roadmap.md; log docs/replication/progress.md. Python in
  `tools/petscml/` (GPL-3.0, outside the crate and CI). Constraint 1: every existing output
  stays bit for bit identical.
- Objective NTK preconditioning (a hierarchical-matrix preconditioner of Gauss–Newton's
  output-space solve, the FNO's empirical NTK, on 2D Poisson; main line): proposal
  docs/design/ntk-preconditioning.md (draft 0.4, 2026-12-23: a 1D Burgers stage in K1, CK1.5,
  D19–D23 signed off 2026-12-23; draft 0.3, 2026-12-21; D0, D1 and D6 signed off
  2026-12-14, D3 and D4 2026-12-16; stopped at K0 2026-12-18, reopened 2026-12-21 by the
  author, D8: C5, a hierarchical matrix of the whole batch kernel, in CK0.5; K1 beside it
  with C4, D9; D2–D12 signed off 2026-12-21; K3 planned on Navier–Stokes, the stall, D13,
  if K1's gate shows a speed-up, D14–D18 signed off 2026-12-21; K4 the optional successor); milestones K0–K4, tasks
  `CK<m>.<n>`, decisions D0–D23 in docs/preconditioning/roadmap.md; log docs/preconditioning/progress.md. Owns the shared
  `hmatrix/` (CK0.2). Constraint 1: every existing output stays bit for bit identical.
- Objective fitted residual preconditioner (a hierarchical map fitted from data pairs; side
  track to NTK preconditioning): proposal docs/design/fitted-residual-preconditioner.md
  (draft 0.6, 2026-12-21). Reopened 2026-12-21 (the author): the main form is now a fitted
  map as a change of metric on the data loss (§15; D10 (i) reversed). The residual form
  closed at F0 2026-12-16 with a negative result (docs/fitted-residual/results/CF0.2.md), its
  F1–F3 withdrawn. Next F0b (CF0.3b, the metric study with CF0.3a's program, Mac, no trainer code), with designed
  probes an arm (D17); D11–D19 signed off 2026-12-21; milestones F0, F0b, F1–F3, tasks
  `CF<m>.<n>`, decisions D0–D19 in docs/fitted-residual/roadmap.md; log
  docs/fitted-residual/progress.md. Builds on the shared `hmatrix/` (`fit.rs`). Constraint 1:
  every existing output stays bit for bit identical.
- Objective 2D (everything below; phases in docs/poisson2d/).
- Current phase: none planned after Phase 10. Candidates: an optimiser comparison
  (L-BFGS, SOAP; more GN seeds at μ = 0 and a long Adam run, post-Phase 10) and the 3D
  objective.
- Phase 10 (Gauss–Newton optimisation) is done 2026-11-24: docs/poisson2d/phase10/README.md,
  results docs/poisson2d/phase10/results.md (H10a) and conditioning.md (H10b), design
  §13.17, decision 31 (G1–G8). T1–T6 merged (#98, #102, #104–#107), follow-up overrides
  #118; T3's cuda f64 check blocked upstream, f64 not needed. A model-agnostic,
  matrix-free Levenberg–Marquardt Gauss–Newton (finite-difference JVPs: Burn has reverse
  mode only). At G5's μ = 1e-4 Adam wins at equal wall-clock; without weight decay GN is
  ahead on average (3 seeds, one not) and reaches 3.03e-3 in 6.3× the time. All its runs
  are on the Burn fork, before #119.
- The θ-map is an optional, unnumbered phase since 2026-11-09 (decision 30):
  docs/poisson2d/optional/README.md, design §13.18. T1, the θ-map model (brief
  docs/poisson2d/optional/T1-theta-map.md approved, decisions P8–P17 chosen 2026-11-09); T2, the
  comparison against the Phase 5 baseline. It runs on the Mac, at any time; nothing waits
  for it. It was Phase 9 T5–T6 for part of 2026-11-09.
- Phase 8 (experiment tracking) is done 2026-11-09: docs/poisson2d/phase8/README.md. T1 (#91):
  MLflow export of run directories to a self-hosted server and opt-in live logging
  (MLflow replaced the W&B task). Its θ-map tasks T2–T3 are now the optional phase. Open
  items (mlflow CI steps, review leftovers, D6, the aliasing row) are in its README.
- Phase 9 (HPC) is done 2026-11-10: docs/poisson2d/phase9/README.md. T1–T4, planned 2026-11-02, renumbered 2026-11-03
  and 2026-11-04: briefs T1–T4 (T1 checkpoint and resume, T2
  multi-GPU, T3 scaling, T4 flex run; three tasks closed at planning are in its "Closed
  at planning"). T1 done (#87); T2 done (code #88, VM acceptance 2026-11-09, criterion
  P18; the pause of 2026-11-06 is lifted); T3 done (results docs/poisson2d/phase9/results.md:
  the step is host-bound, 2 GPUs 0.44× at s = 64); T4 done (flex, test L² 1.021e-2 ≤
  2e-2; decision 21 closed). T2 and T3 run on a
  2× A100 VM: code here, cuda checks and GPU runs there. Phases 5–7, the research programme (design §13.16), are
  done. Phase 7 (training-set size and sample efficiency) is done 2026-10-30:
  docs/poisson2d/phase7/README.md, results docs/poisson2d/phase7/results.md; D7 (mean fine-grid error
  ≤ 2e-2) is met at N = 500 (decision 30, amendment of 2026-10-30). Phases 0–4 are done
  (docs/poisson2d/phase0/README.md to docs/poisson2d/phase4/README.md), and so is Phase 4s (side phase,
  repository health, docs/poisson2d/phase4s/README.md; design §10, decision 25), closed 2026-10-24
  with re-review grade B (docs/code-quality/thermo-nuclear-repo-review-2026-10-24.md).
  Phase 5 (grid-decoupled operator learning) is done 2026-10-29: docs/poisson2d/phase5/README.md,
  results docs/poisson2d/phase5/results.md. Phase 6 (SVD/POD information content, beside Phase 5) is
  done 2026-10-27: docs/poisson2d/phase6/README.md, results docs/poisson2d/phase6/results.md. Phase 8 (MLflow) is optional; Phase 9 (HPC: profiling, checkpointing,
  multi-GPU) is a separate systems track. Their 4s prerequisites
  (T10/T12 for Phase 9 T1, T16 for the optional θ-map T1) are merged. Each phase gets its README and briefs when it
  starts; 4s briefs are in docs/poisson2d/phase4s/T*.md.
- Background: docs/design/2d-chebyshev-poisson-fno.md (2D Poisson on a Chebyshev grid,
  RLST reference solver, FNO; signed off 2026-10-05, amended 2026-10-08 and 2026-10-09,
  decisions in its §12). CONVENTIONS.md wins on any conflict.
- Roadmap: design §10 (every phase's goal, ordered tasks, dependencies and exit).

## Working agreement
- The author (AHA-HH) is the sole approver of designs, phase plans, briefs and decisions.
  Never ask for or wait on supervisor approval; record approvals as the author's.
- Approval for one action is not approval for the next one of its kind. A request to
  commit, push, delete, publish or open a PR covers the message it appears in and
  nothing after it; ask again, even when the next action looks like an obvious
  continuation.
- Exception for `/next-task` and `/milestone-gate` (`.claude/skills/`, the author,
  2026-11-11): invoking one is a request to create its branch (`<objective>/<id>`), commit
  to it, push it, and open or update its PR (a draft while VM runs, sign-offs or open
  questions are pending). Merging, pushing to `main`, force-pushing, rewriting history,
  deleting branches and closing PRs still need a yes in the current message.
- `main` is protected on GitHub (2026-11-11): changes only by PR, the CI jobs
  `run-tests`, `run-tests-datagen` and `style-checks` green. Since 2026-11-24 the branch
  need not be up to date with `main` (`strict` off, the author's choice): GitHub still
  refuses a PR with conflicts, and CI on every push to `main` catches a combination that
  breaks. Merged branches are deleted. The rules do not bind admins, by the author's
  choice: the author may merge past them with `gh pr merge --admin` (e.g. when an apt
  mirror outage fails `run-tests-datagen` on a PR it cannot judge); never suggest
  changing that. `.claude/settings.json` denies pushing to `main`, force-pushing,
  deleting remote branches, and `gh pr merge` / `gh pr close`, so no session can merge or
  push to `main`: the author runs those (`! <command>` in the prompt). Resolve a PR branch's conflicts with `main` by merging `origin/main` into it,
  never by rebasing. Branch from `origin/main` with `git switch --no-track -c`, never
  checking out `main` (worktrees).
- Default flow: make the change, run the checks, report exactly which ones ran and what
  they said, and leave the result uncommitted unless the current message asks for a
  commit. Never report an unrun check as passing; say plainly when something could not
  run (no GPU backend, no dataset, no gnuplot).
- One task per branch and PR; stay inside the modules the task names.
- Task numbers within a phase are execution order, from Phase 1 on (design §10). Phase 0
  keeps its signed-off numbers and runs T2, then T3 and T4, then T1.
- Keep changes targeted: no drive-by reformatting or refactors.
- When listing tasks (status reports, summaries of a phase), order them by completion,
  earliest first; tasks still open follow, in execution order.

## Skills
Slash commands in `.claude/skills/` for the objectives with a roadmap (`laplace3d`,
`operators`, `preconditioning`, `fitted-residual`; the docs are the whole state, no GitHub
issues):
- `/next-task`: the default loop. Use it whenever the user says "continue" or "next",
  names a roadmap ID (CL…, CM…) or an objective: it syncs the open task PRs, picks the next
  runnable task from the objective's roadmap, plans it (`tasks/<ID>.md`), implements it
  tests first, verifies, reviews (the `reviewer` agent against the plan, and a
  thermo-nuclear code quality review per task), logs (`progress.md`) and opens the PR. One
  PR per task; a task over about 1,000 lines or three modules is split first.
- `/verify`: the checks below for what a branch changed, with the objective's constraint 1.
  Run before calling anything done.
- `/milestone-gate`: a milestone's gate report (`gates/<milestone>.md`), with a
  thermo-nuclear review of the milestone's whole diff, and at an objective's last
  milestone the thermo-nuclear repo review; then the close.
- `/neuralop-sync` (by hand only: before an `operators` milestone gate or comparison, or a pin
  move): `neuraloperator`'s commits since the pin against `docs/operators/differences.md` and
  the feature matrix, and whether every row's test still exists; a git-ignored report in
  `docs/code-quality/` proposing tasks or a pin move. Changes no code or docs.
- Thermo-nuclear reports are git-ignored, always in this checkout's `docs/code-quality/`
  (also from worktrees); PR texts and gate reports carry their verdicts.

## Working rules
- Run `cargo fmt` after every Rust edit, before the other checks or committing. CI
  rejects unformatted code.
- Document every public item; follow the existing rustdoc style (shape of every tensor
  argument, and the panics). `lib.rs` sets `#![warn(missing_docs)]`, so clippy's
  `-D warnings` rejects an undocumented public item.

## Layout
- `src/neural_operators/`: `models/fno/` (`mod.rs`: FNO; since library CM1.9b2 `config.rs`: FNOConfig, `BlockMlpConfig`, `init`; `PositionalEmbedding` re-exported from `layers/embedding.rs` since CM2.3b1; since library CM2.2b `block.rs`: `BlockRef`, one layer's forward on borrowed parts, and `FNOBlock` (`FNOConfig::init_block`), one block that owns them, with its own widths; `Activation` (ReLU, or GELU since optimisers CO1.1) re-exported from `layers/activation.rs`; tests in `tests/{reference,padding,grid,checkpoint,activation}.rs`;
  since library CM0.8 `spectral_layers.rs`: the FNO's `SpectralLayers` (`set_layer_modes`,
  `layer_spectral_weights`; the trait in `models/operator.rs` since CM2.2d), the incremental
  hooks, and `FNO::with_layer_modes`),
  `models/uno/` (library CM2.2c: main's `UNO`, a stack of `FNOBlock`s with horizontal skips;
  `config.rs`: `UNOConfig`, flat, each layer a one-layer `FNOConfig`; parity `tests/parity_uno.rs`;
  since CM2.2d kind `"uno"`, `Operator for UNO<R>`, `train_poisson`'s `MODEL=uno`, `predict_poisson`),
  `models/local_no/` (library CM2.3b2: main's `LocalNO`, `LocalNOBlock`s of an `FNOBlock`, its norms
  and the local terms, a finite-difference and a DISCO convolution run by `BlockRef`'s `LocalTerms`;
  `config.rs`: `LocalNOConfig`, flat, each block a one-layer `FNOConfig`; parity
  `tests/parity_local_no.rs`),
  `models/operator.rs` (library CM0.3, D4: `Operator`, the trait every model implements for
  the training stack, with associated `Config`, `Input` and `Output` (its name is the config's
  `OperatorConfig::KIND`; `NAME` retired in CM0.7; `OperatorConfig` here since CM0.8, and
  one defaulted hook `spectral_layers_mut`, `None` but on the FNO; since CM2.2d the trait
  `SpectralLayers` here, and the UNO's impl);
  `GridOperator<R>`, rank-R tensors in and out, which `training/`, `runs` and
  `predict_host` are generic over; since CM0.6 the generic names only: `train::<FNO<R>, …>`,
  `build_components`, `RunDir::load_model`, `checkpoint_of`, `OperatorCheckpoint<M>`),
  `models/registry.rs` (library CM0.4: the `kind` written first in `model_cfg.json`, absent
  meaning `"fno"`; `ModelConfig`, one enum variant per kind; `RunDir::any_model_config`;
  since CM0.8 `config_of`, the one kind check behind `RunDir::model_config::<C>()`, the one
  model-config reader (the FNO-only one retired); `Model<R>` removed in CM0.8: Burn's enum
  `Module` puts the variant in every parameter path),
  `models/predict.rs` (`predict_host`: batched inference to host f64, any rank, any
  `GridOperator`), `layers/spectral_convolution/`
  (SpectralConv, SpectralInit; since library CM1.2 `new_separable` and `with_modes`, modes
  below the stored ones; tests in `tests.rs` since CM1.5e; since CM1.8c
  `SpectralInit::NeuralopAuto`, main's `init_std="auto"`, set by `with_neuralop_defaults`;
  since CM1.7g `BlockPrecision` (`Half`, `Mixed`, f16), `with_precision`, set by `FNOConfig`'s
  `fno_block_precision`: `neuraloperator`'s half blocks, the FFTs in f32 around f16 rounding, parity
  `tests/parity_precision.rs` on cuda fixtures (main's since library CM2.0b2) from `tools/parity/generate_precision.py`; since
  CM2.1a `factorized.rs`: `Factorization` (Tucker, CP, TT), `FactorizedWeight` (an enum
  `Module`, mode rows in corner order, `reconstruct`), tensorly's `tucker_ranks`, `cp_rank`,
  `tt_ranks`, and `SpectralConv::new_factorized` / `from_factorized`, the forward reconstructing
  then contracting as the dense layer; parity `tests/parity_factorized*.rs` on fixtures from
  `tools/parity/generate_factorized.py`; since CM2.1b `FNOConfig`'s `factorization` and `rank`,
  and `FNOConfig::with_tfno_defaults` (main's `TFNO`: Tucker, rank 0.1, kind `"fno"`;
  `train_poisson`'s `FNO_PRESET=tfno`), parity with gradients `tests/parity_tfno*.rs`), `layers/activation.rs` (library CM1.9b2: `Activation`, the one nonlinearity of the FNO and `ChannelMlp`), `layers/{channel_mlp,skip,norm}.rs` (library CM1.3a:
  main's `ChannelMlp`, `SkipKind`/`Skip<R>`, `AdaIn`; `layers/pointwise.rs`, the shared
  `conv1x1`; activations `layers/activation.rs`'s since CM1.9b2, instance and group norm Burn's;
  parity in `tests/parity_block_parts*.rs`; since CM1.3b `norm::{NormKind, Norm}`, the
  block's norm choice, and `pointwise::linear_cf`; the FNO's block options are `FNOConfig`'s
  `activation` (CO1.1's `Activation`, ten functions since CM1.3b), `fno_skip`, `channel_mlp` (`BlockMlpConfig`), `norm`, `preactivation`, each
  `None` the original block, run by `FNO::fourier_layers`, parity in
  `tests/parity_fno_blocks.rs`; since CM1.4 `layers/embedding.rs`: main's
  `GridEmbeddingNd`, `SinusoidalEmbedding`, `RotaryEmbedding2d` and the rotary helpers, and
  `FNOConfig`'s `lifting_channel_ratio`, `projection_channel_ratio`, `positional_embedding`
  (`PositionalEmbedding::{GridNd, Disabled}`), each `None` today's, parity in
  `tests/parity_embeddings*.rs`; since CM1.5a `conv_bias`, `separable`, `max_modes`,
  `tanh_stabilizer`, and main's whole `FNO` in `tests/parity_fno*.rs`; since
  CM2.0d main's `conv_bias_kernel` (`skip::Skip::local`, 1D to 3D) and `norm_groups`; since CM1.5b
  `domain_padding`, `resolution_scaling_factor`, `FNO::forward_with_output_shape`,
  `SpectralConv::forward_to` and `layers/resample.rs`, main's `resample` (since CM2.2f also
  `resample_separable`, the 2D resize as matrix products with a GPU backward, the UNO's and
  `FNOBlock`'s; the FNO keeps `resample`); since CM2.4a
  `layers/fourier_continuation.rs`: `FourierContinuation` (main's `FCLegendre`, `FCGram`;
  the Gram matrices vendored in `layers/fcgram_matrices/`), parity in `tests/parity_losses*.rs`;
  since CM2.3a `layers/differential_conv.rs` (`FiniteDiffConvConfig`, `FiniteDiffConv`, main's
  `FiniteDifferenceConvolution`, 1D–3D, `ConvPadding`) and `layers/disco.rs`
  (`EquidistantDiscoConv2dConfig`, `EquidistantDiscoConv2d`, main's equidistant DISCO convolution,
  piecewise-linear basis, its filter computed in the layer's precision as torch's), the shared
  `pointwise::{conv_nd, torch_conv_weight}`, parity `tests/parity_local_conv*.rs` from
  `tools/parity/generate_local_conv.py`; since CM2.3b1 the models' shared code: `layers/domain_padding.rs`
  (`domain_pads`, `total_scaling`, `crop_ranges`), `layers/layout.rs` (`to_channels_first`, `to_channels_last`) and in
  `layers/embedding.rs` `PositionalEmbedding`, `append_coordinates`, `coord_channels` and
  CONVENTIONS §2's grid `grid_cl`), `losses/` (LpLoss; since library CM1.6a main's
  `differentiation::FiniteDiff`, `sobolev::SobolevLoss` (H1, Hdiv) and
  `pointwise::{PointwiseQuantileLoss, mse_loss}`; since CM1.6b `meta_losses`:
  `WeightedSumLoss`, `FieldwiseAggregatorLoss`, `SoftAdapt`, `Relobralo`; since CM2.5
  `equation_losses`: `BurgersEqnLoss`, `ic_loss`, the nonlinear Poisson losses, on a
  `differentiation::GridDiff` (`FiniteDiff`, or `MatrixDiff`, a matrix per axis,
  `chebyshev` behind `datagen`), with `pointwise::mean_squared_error` (`F.mse_loss`);
  since CM1.6c `differentiation::FourierDiff` (periodic spectral derivatives; since CM2.4b
  its `fc` (Fourier continuation), `low_pass_filter_ratio`, `derivative`, `derivatives`), `GridDiff`
  carrying `dx`/`dy`/`dz`, `gradient`, `divergence`, `curl_2d`/`curl_3d` for every grid
  operator, and `non_uniform_fd::NonUniformFd` (point-cloud first derivatives, host f64
  weights); parity in `tests/parity_losses*.rs`), `data/` (loaders, `device_loader`, io for
  npz/.mat, transforms: normalizers and `take_strided`, and since library CM1.7d `patching`
  (main's `make_patches`, `MultigridPatching2D`, `MGPatchingDataProcessor`, channels-last,
  parity bit for bit in `tests/parity_patching*.rs`); `host_oracle` is the test-only host
  batcher), `metrics/` (Poisson
  errors, `ErrorStats`; `pod`, behind `datagen`: `Pod`, the weighted POD of a snapshot set, by LAPACK `gesvd`
  since Accelerate's `gesdd` returned wrong singular values), `utils/fft.rs` (icfft_full_spectrum; since library CM1.5e the spectral layers' N-d
  transforms `fft_ctensor`, `ifft_ctensor` and `ifft_ctensor_to`, the inverse to a new size at
  main's forward-norm amplitude), `utils/complex.rs` (library CM2.1b: `ComplexTensor`, a complex
  tensor by its parts, for GaLore and the factorised weights), `utils/backend.rs`
  (`backend_features`, `git_commit`).
- `training/`: `config` (`TrainingConfig`; since Phase 10 T3 `optimizer`, an
  `OptimizerConfig`, `None` meaning Adam; since T5 `adam_epochs`, the Hybrid arm's Adam
  epochs before Gauss–Newton; since optimisers CO1.1 `OptimizerConfig::AdamW`,
  `lr_schedule` (`None` the cosine, `LrSchedule::Step` halving every k epochs) and `loss`
  (`TrainLoss::SquaredRelL2`, PETScML's eq. 6, for the Adam path); since CO3.3
  `OptimizerConfig::Soap(SoapConfig)`, SOAP built in Adam's place, one device; since library
  CM1.7a `OptimizerConfig::NeuralopAdamW(NeuralopAdamWConfig)`, main's AdamW in Adam's place;
  since CM1.9b1 `TrainingConfig::validate`, the config's rules, and `one_device_only`), `step` (`flatten_pair`,
  `forward_flat`, the one forward of the Adam loss and the GN residual, `forward_loss`,
  `evaluate`: the per-sample mean test loss; since optimisers CO2.5 `batch_metrics`, the
  second-order epochs' metrics forward), `trainer` (components, `train_epoch`,
  `training_loop` with its `EpochObserver<'_, M>`, `train`; since CO2.5 `SecondOrder`
  (`GaussNewton` or `Lbfgs`), the components' one `second_order`, and one step sink over
  `runs::StepRow`), `gn` (Phase 10 T3:
  `GridResidual`, any `GridOperator`'s Gauss–Newton residual, and `train_epoch_gn`, the epoch the loop
  runs when the config asks for Gauss–Newton; since optimisers CO6.2a on Phase 9 T2's replicas
  too, each device's shard by `step_sharded`, `GridOperator` `Sync` for it), `incremental` (library CM1.7c: main's
  `IncrementalModes`, the mode schedule of layer 0 applied by `FNO::with_layer_modes`, and
  `IncrementalResolution`; parity `tests/parity_incremental.rs`; since CM1.7f run by
  `training_loop` for `TrainingConfig::incremental` (`IncrementalConfig`) through
  `IncrementalState` (`start`, `resume`, `begin_epoch`, `prepare`, `end_epoch`; tests in
  `incremental/tests.rs`, the trainer's in `trainer/tests/incremental.rs`), the mode
  schedule (`IncrementalModes::step`, `step_fno` retired) through
  `Operator::spectral_layers_mut` (CM0.8: `SpectralLayers`, `None` but on the FNO), the
  resolution on training batches with the decoder's points (`FlatDecoder::select_points`),
  the state in `checkpoint.bin`; the examples' `INCREMENTAL*` variables), `lbfgs` (optimisers CO2.1:
  `train_epoch_lbfgs`, one Burn `LBFGS::step` per epoch on the full batch, its closure Φ +
  ½μ‖θ‖², for `OptimizerConfig::Lbfgs(LbfgsArm)`), `mixed_precision` (library CM1.7h:
  main's `Trainer(mixed_precision=True)` as `TrainingConfig::mixed_precision`, a
  `MixedPrecisionConfig` with an optional static `loss_scale`: each training forward in f16
  through `half_forward_model` (the parameters cast inside the graph, so the backward reaches
  the f32 master weights), the loss and the optimiser in f32, `unscale`; plain optimiser path,
  one device; buffers (batch norm) rejected; the spectral layer runs an f16 input's FFTs in
  f32; the examples' `MIXED_PRECISION=1`, `LOSS_SCALE`, run name `_mixed`), `learner` (Burn
  `Learner` impls).
- `optim/gauss_newton/` (Phase 10 T1, generic over any Burn `Module`; imports nothing from
  `models/` or `training/`): `ParamVec` (a model's float parameters as one vector, on
  the model's device without autodiff), `params` / `with_params`, `LeastSquares`
  (residual, optional exact J v), `vjp` (Jᵀu, one backward), `jvp` (central finite
  differences, step ∛u · max(‖θ‖, 1) / ‖v‖), `adjoint_error`, and `cg` (preconditioned
  CG, warm start, Martens' stop, Lanczos Ritz values); since T2 `GaussNewton` (`step`:
  one damped step, ρ on the same batch, backtracking over CG's iterates, λ from ρ;
  `GaussNewtonConfig`, `GnStep` diagnostics, `GaussNewtonState` (owned state, bytes for checkpoints))
  and `hutchinson_diagonal` (the `Preconditioner::HutchinsonDiagonal`); since T6 `lanczos`
  (every Ritz value, full reorthogonalisation); since preconditioning CK1.1 `dual.rs`: the
  step solved in output space, (JJᵀ + cI) y = r − (μ/c)Jθ, p = −Jᵀy − (μ/c)θ, behind
  `GaussNewtonConfig::solve` (`Option<Solve>`, `None` the primal), `cg_dual` (CG on `[m]`
  tensors; `cg`'s loop `pcg` generic over `CgVector`), the `OutputPreconditioner` trait
  (M⁻¹r for a shift c on flattened outputs) passed by `GaussNewton::step_chunked_with`;
  the step shares its tail (`Point`, `Solved`, `Outcome`) between the two solves (its
  tests in `step/tests/dual.rs`); since CK1.2a `output.rs`: C1 (`SineDiagonal`, the per-sample
  sine basis with the batch's mean sine diagonal from Hutchinson probes) and C4 (`Nystrom`,
  column-sampled Nyström, M = UΛUᵀ + cI), and since CK1.5a C1f (`FourierDiagonal`, the 1D
  periodic real-Fourier form, state kind 2; `train_burgers`'s `c1` through
  `GnLiterals::periodic_points`) built by `GaussNewton` from its own kernel products
  for `GaussNewtonConfig::output_preconditioner`, rebuilt by `output_refresh` (`Refresh::D4A`
  or every T), counted in the step's passes, reported by `GaussNewton::output_step`, held in
  `GaussNewtonState::output` (a trailing section of its bytes only when present); since
  optimisers CO6.1 `step/sharded.rs`: `GaussNewton::step_sharded` (the model and a replica
  forked onto each other device, one problem and one chunk list each; each product's
  per-replica work on a scoped thread, CG and the state with the model; no other device is
  `step_chunked`; the primal solve only, `Solve::Dual` refused: output-sized vectors, D17); since
  CO6.5 one step body, `step_on`, over the products (`step/chunks.rs`: `StepProducts`, `Chunks`; and
  `Replicas`). Its FNO tests are in
  `tests/gauss_newton_fno.rs` (helpers in `tests/gauss_newton_common/`), and the f64
  ones are `#[ignore]`d in `tests/gauss_newton_f64.rs` (flex's f64 rfft uses f32
  twiddles).
- `optim/soap/` (optimisers CO3.2, any tensor rank; imports nothing from `models/` or
  `training/`): `SoapConfig` (reference defaults; `init` a `ModuleOptimizer`), `Soap`, Burn's
  per-parameter `Optimizer` (one factor per dimension, D8; first basis by a host f64 Jacobi
  eigendecomposition (CO3.3; Burn's `svd` failed on rank-deficient factors), refreshes by a
  host f64 Householder QR, D9; M kept in the original space, V in the bases),
  `SoapState` (`RecordState` by hand: Burn's derive works only inside `burn-optim`) and
  `Factor`; tests in `soap/tests.rs` (CO3.3's `log_first_refresh` removed in CO3.4; old
  configs still load). The trainer builds it for
  `OptimizerConfig::Soap`.
- `hmatrix/` (preconditioning CK0.2, behind `datagen`, host f64; imports nothing from
  `models/`, `training/` or `optim/`, and nothing imports it; shared with the fitted residual
  preconditioner): `ClusterTree` (tensor-grid bisection, uniform
  depth, tree order `perm`), `Hodlr` (`from_dense` with a `Truncation`, `from_parts`,
  `apply`, `solve` by recursive Woodbury, `to_dense`; `LowRank`, `OffDiagonal`), `peel`
  (a symmetric matrix from its products, 2(k + p)·levels + leaf size); LAPACK `gesvd`,
  `getrf`/`getrs` in `linalg.rs`; tests in `hmatrix/tests.rs`. Since fitted-residual CF0.1
  `fit.rs`: a `Hodlr` fitted to data pairs with a ridge term, `fit_then_compress` (the dense
  ridge fit, compressed from its factors by `LowRank::recompress`, never formed) and
  `fit_in_structure` (alternating least squares over the blocks, finest first).
- `optim/adamw.rs` (library CM1.7a; imports nothing from `models/` or
  `training/`): `NeuralopAdamWConfig` (main's defaults: ε 1e-6, `correct_bias`, decay 0),
  `NeuralopAdamW`, main's `AdamW` without GaLore as Burn's per-parameter `Optimizer` (ε on
  the uncorrected √v, the decay after the update; complex weights per part, as `weights_re`
  and `weights_im` are two parameters), `NeuralopAdamWState`; parity
  `tests/parity_adamw*.rs`. The trainer builds it for `OptimizerConfig::NeuralopAdamW`.
  Since CM1.7b main's GaLore options, `galore: Option<AdamWGaLoreConfig>` (`params`, path
  substrings: `init` adds a `with_group` of `build_galore`'s optimiser; `rank`,
  `update_proj_gap`, `scale`, `refresh`; an `Option` so CM1.7a configs load); the moments in the low-rank space, the factors in the
  state's record; a real projector per part of a complex weight. `optim/mod.rs`: `ema` and
  `bias_corrections`, shared with SOAP bit for bit (CM1.7b F1).
- `optim/galore.rs` (library CM3.6a, real tensors of any rank; CM3.6b complex ones; imports
  nothing from `models/` or `training/`): `neuraloperator`'s projector (main's `TensorGRaDProjector`, 2.0.0's
  `TensorGaLoreProjector`) as `TensorGaLoreProjector<D, T>` (`T` a
  `Tensor<D>` or a `ComplexTensor<D>`, through the sealed `GaLoreTensor`; `TensorGaLoreConfig`,
  `GaLoreRank`; factors computed once, on the first `project`, as 2.0.0; main refreshes them), `tucker_factors`
  (tensorly's HOOI, Burn's host `svd`, `svd_flip` signs; `SVD_SWEEPS` in `optim/mod.rs`;
  complex: a host f64 Jacobi SVD on `num-complex`, gesdd's phase, then tensorly's sgn rule); tests in
  `galore/tests.rs`, parity in `tests/parity_galore*.rs`. Since CM1.7b `TensorGaLoreConfig`
  is a Burn `Config` with the refresh as its field `refresh` (`with_refresh` retired),
  `init_with` (saved factors) and `into_factors`; `NeuralopAdamW` uses it. Since CM2.0e main's
  schedule as options of both configs (`refresh`, `warm_restart: Some(true)`,
  `tucker_n_iter_max: Some(10)`; the defaults stay 2.0.0's), parity
  `tests/parity_galore_main*.rs` on fixtures from `tools/parity/generate_galore_main.py`.
- `runs` (`RunDir`, `EpochMetrics`, `RunCosts`) owns the run directory:
  `create(root, name)`, `save_configs`, `append_metrics` (the only `metrics.csv` writer,
  one row per epoch, with `epoch_time_s` since Phase 5 T4; old five-column files still
  read), `save_plot`, `save_normalizers`, `save_weights`, `save_costs` (`costs.json`,
  Poisson runs since Phase 5 T4, `optimisation_steps` since Phase 7 T1, `resumes` since
  Phase 9 T1; `forward_passes` / `backward_passes` since Phase 10 T3), `save_checkpoint` /
  `checkpoint_of::<M>(device)` (`checkpoint.bin`, Phase 9 T1; `save_checkpoint_with` and
  its `CheckpointExtras` add the Gauss–Newton state, Phase 10 T3, the L-BFGS record,
  optimisers CO2.1, and the incremental schedules, library CM1.7f, since CM1.7f in place of
  `save_checkpoint_gn` and `save_checkpoint_lbfgs`), `truncate_metrics`, and since Phase 10 T3
  `append_gn_step` (`gn_steps.csv`, `GnStepRecord`, the only writer), `truncate_gn_steps`
  and `gn_passes`; since CO2.1 `append_lbfgs_step` (`lbfgs_steps.csv`, `LbfgsStepRecord`),
  `truncate_lbfgs_steps` and `lbfgs_passes`; since CO2.5 `SecondOrderState` (the
  checkpoint's one second-order section, `CheckpointExtras::second_order`), `StepRow` and
  `append_step` (either step file), `StepFilePasses` (was `GnPasses`; the alias deleted in CO1.9)
  and its `with_metrics_forwards`; since preconditioning CK1.2b `GnStepRecord::dual`
  (`DualStepRecord`: a dual run's `gn_steps.csv` has `solve`, `rhs_jvp`, `precond_age`,
  `precond_rebuilt`, `construction_products` before the wall time; a primal file unchanged),
  `gn_construction_products` and `RunCosts::construction_products`; `curve` reads a dual row
  by `optim::gauss_newton::dual_oracle_calls`; since replication CP0.3 `curve()` (`RunCurve`, `CurvePoint`: a run on PETScML's four axes, from our files or the shared layout with `steps.csv`; since CP0.4 starting at the initial point where recorded); since CP0.4 `save_initial` / `initial` (`initial.json`, `InitialPoint`: the test metric before the first step, written by `train_components` on a fresh run); since CP5.3 `save_epoch_weights` (`model_weights_epoch<k>.bpk`, the examples' `SAVE_EPOCHS`), `save_init_weights` / `init_weights` (`init_weights.json`, the source of the examples' `INIT_WEIGHTS`) and `runs::load_weights` (any weights file into a model, refusing a partial load); `open(dir)`, `load_model::<M>`, `model_config`,
  `training_config`, `data_config::<C>`, `normalizers()`, `costs()`, `metrics()`, `artifacts()` (the files the MLflow export uploads). Run-file names appear
  nowhere else; examples pass `CARGO_MANIFEST_DIR/runs` as the root.
- `tracking/` (behind `mlflow`, Phase 8 T1): `export_requests` (pure: a Poisson
  `RunDir` to the MLflow REST requests: tags, params, per-epoch and summary metrics in
  `log-batch`es within its limits, artifact `PUT`s from `RunDir::artifacts`) and `Client`
  (ureq: sends them, threads the run id, finds/deletes runs by the `sciml.run_dir` tag,
  marks a failed export `FAILED`; `MlflowError`), driven by `examples/mlflow_export.rs`;
  `start_requests` / `epoch_request` / `finish_requests` (the same run in three parts)
  and `MlflowObserver` (opt-in live logging, best-effort, off after the first failure),
  which `train_poisson` passes to `train_components` as an extra `EpochObserver`.
- `src/neural_operators/chebyshev/` builds without features, except `diff_matrix`/
  `diff2_matrix`, behind the `datagen` feature (need system libfftw3; design §12, decision
  27). `points` and `quadrature` (RLST nodes, `clenshaw_curtis`) are
  `#[cfg(all(test, feature = "datagen"))]` oracles for the closed forms.
- `chebyshev/transfer` is ungated (ndarray only): `nodes` (closed-form CGL nodes),
  `uniform_nodes`, `cheb_to_uniform` (T_cu), `uniform_to_cheb` (T_uc, Floater–Hormann),
  `apply`, `Transfers` (its tests in `transfer/tests.rs`); `chebyshev/tensor` (3D CL3.3) the
  N-D helpers: `apply_nd` (one 1D matrix along each axis, any rank), `as_matrix`, `kron`,
  `rank2`, `check_per_axis`.
- `chebyshev/clencurt` is ungated (ndarray only): `clencurt` (closed-form Clenshaw–Curtis
  weights, Trefethen) and `cc_rel_l2_error` (relative CC-L² error on the CGL tensor grid);
  since 3D CL3.6b `cc_norm_sq`, `cc_rel_l2_error` and `cc_rel_l2_error_weighted` take any
  rank (the `_nd` twins merged, as `Transfers::to_uniform`, `to_cheb`, `to_uniform_all`).
- `src/neural_operators/pde/poisson/` (behind `datagen`): `collocation`
  (`CollocationSolver`, solver A, fast diagonalisation; `CollocationSolver3d`, A3, its 3D
  form, laplace3d CL2.1; its `solve_laplace`, Δu = 0 with u = g by the discrete lifting, CL5.1b);
  `sparse` (`SparseSolver`, solver C, Q1 + unpreconditioned CG,
  validation oracle, test-only); `manufactured` (test-only fixtures).
- `pde/poisson/grf3d` (3D laplace3d CL3.1): the 3D GRF, α = 3, ChaCha8 stream 3, separable
  evaluation; shares `grf::{TAU, K_MAX, sine_basis}`.
- `pde/poisson/laplace3d` (3D laplace3d CL5.1a, D7): the Laplace face data, six independent
  2D GRF draws (`grf::forcing_coeffs`) on ChaCha8 stream 4 (`draw_xi`, `face_coeffs`, faces
  x = −1, +1, y = −1, +1, z = −1, +1), their exact harmonic extension (`extension`, the sinh
  profile in a stable form) and `eps_k_u` with `T_INF` (ε_K of u; ε_K of g is `grf::eps_k`);
  since CL5.1c `blend`, D6's input (the faces' data blended linearly along their normals).
- `pde/poisson/laplace_dataset3d` (3D laplace3d CL5.1c): `Laplace3d`, the third kind of the
  one generic split (`dataset::SplitKind`: `type Dim`, `sample` → a `Sample` (input,
  label, check), `INPUT` a `PoissonField`, `LABEL_CHECK_TOL`), `LaplaceSplit3d` (generated and written by
  `dataset::generate_split` / `write_split_files` since CL5.1d): `g` (the blend) and `u` (the closed form, the author's answer to
  CL5.1b Q1), the label check A3's `solve_laplace` against it at `LAPLACE_LABEL_CHECK_TOL`
  (1e-7) from n = 65; named by `catalogue::Laplace3dSet` (`laplace3d_n{n}_K{K}_{split}`,
  `GENERATED_LAPLACE_3D`), driven by `examples/generate/laplace3d.rs` (`generate_laplace3d
  [-- <n> ...]`; since CL5.1d it and `generate_poisson3d` share the driver
  `examples/generate/split3d.rs`, `#[path]`-included, `generate(Problem3d)`), loaded by `load_laplace_uniform_3d` / `load_laplace_uniform_test_3d`
  (`uniform3d`, input field `PoissonField::G`).
- `pde/poisson/dataset3d` (laplace3d CL3.2): the 3D splits (`Split3d`, A3 labels, the 2D
  `SplitSpec` and `SidecarRecord`); since CL3.6a only the `Ix3` `SplitKind` and the 3D
  names over `dataset`'s generic `PoissonSplit<D>`, `generate_split`, label check and
  `write_split_files` (the wrappers `generate_3d` / `write_split_3d` retired in CL5.1d); named by
  `catalogue::Poisson3dSet` (`poisson3d_n{n}_K{K}_{split}`, `GENERATED_3D`), driven by
  `examples/generate/poisson3d.rs` (`generate_poisson3d [-- <n> ...]`).
- `pde/poisson/grf` (GRF forcings, ChaCha8 draws, exact sine series) and `pde/poisson/dataset`
  (`generate`, `label_check`, `write_split`), driven by `examples/generate/poisson.rs`
  (`generate_poisson`), which writes `datasets/poisson/`.
- `data/loaders/common` holds the loader tail shared by Darcy and Poisson: `Normalizers { x, y }`
  and `normalize_split_pair` (fit, encode, channel axis, cast; CONVENTIONS §10).
- `data/catalogue` (ungated, loads nothing) names the dataset files: `BurgersFiles`,
  `DarcyFiles`, `NavierStokesFiles` (replication CP4.3: the N1200 and N5000 ν = 1e-3
  files), and `PoissonSet { n, k }` for a Poisson dataset's split files
  (`poisson_n{n}_K{K}_{split}`); `STAGES` / `stage(n)` are the training stages and
  `GENERATED` the sets `generate_poisson` writes; in 3D `Poisson3dSet`, `GENERATED_3D`
  and since 3D CL5.1d `Problem3d` and `Dataset3d` (`lookup(problem, n)`, `of_file`; `set_3d(n)`
  of 3D CL4.2 retired). Since 3D CL3.6a `PoissonSet` and `Poisson3dSet` are aliases
  of one `PoissonDataset<const D: usize>`. The loaders' callers and the generator
  take file names from here, not literals.
- `data/loaders/navier_stokes` (replication CP4.3): `NavierStokesConfig` (the file's name,
  `t_in` 10, `t_out` 40) and `load_navier_stokes`, Li et al.'s `fourier_3d.py` split of the
  field `u` `[N, 64, 64, 50]`: train from the start, test from the end, inputs encoded and
  repeated to `[n, 64, 64, 40, 10]`, targets physical; driven by
  `examples/train/navier_stokes.rs` (`train_navier_stokes`, `FNO<5>`, 6,558,377 parameters:
  `fourier_3d.py`'s 6,558,537 without its four unused batch norms, `tests/navier_stokes_fno.rs`).
- `data/loaders/poisson/` is ungated: `mod.rs` (`PoissonConfig` with the learning grid `s`,
  unset meaning n − 1, and since Phase 5 T4 K, d and the split files with their sidecar
  commits, and since Phase 7 T1 an optional `subset`; `SidecarRecord`), `subset`
  (`SubsetConfig`, `subset_indices`: nested seeded train subsets by ChaCha8, sorted, with
  an FNV-1a `indices_hash` the loader checks; `rand_chacha` is a default dependency for
  it), `uniform` (`load_poisson_uniform` reads those
  `.npz` files and applies T_cu at load time, giving Darcy-shaped datasets on the uniform
  grid of s points, so one dataset serves every s) and `cheb`
  (`load_poisson_cheb_field` reads one split's raw field, `PoissonField::F` or `U`, on the
  CGL grid, untransferred); since 3D CL3.3 `uniform3d` (`load_poisson_uniform_3d`,
  `load_poisson_uniform_test_3d`: the 3D splits, 'ijk', nodes `x`, `y`, `z`, T_cu along every
  axis, the same `PoissonConfig`) and `load_poisson_cheb_field_3d` in `cheb`.
  3D naming (laplace3d CL3.6b, the author's rule A, 2026-12-02): a 3D type or module takes
  the suffix `3d` (`Split3d`, `Poisson3dSet`, `CollocationSolver3d`, `grf3d`, `uniform3d`),
  a 3D function or constant `_3d` (`load_poisson_uniform_3d`,
  `GENERATED_3D`); data-format names (`poisson3d_` files, the `*_poisson3d` examples) stay.
- `metrics/poisson` is ungated (ndarray, f64): `poisson_errors` gives design §7's errors 2–5
  on the Chebyshev grid with the run's `Transfers` (any s since Phase 5 T6: error 2 is the
  transfer-only floor, 3 the coarse error, 4 the fine-grid error) and `check_error3` the
  cross-check against the run's metrics, driven by `examples/predict/poisson.rs`
  (`predict_poisson`), which writes `errors.json` (`ERRORS_JSON`) into the run directory;
  `poisson_matrix` tabulates evaluated runs. Since 3D CL4.1 one per-sample loop serves
  `poisson_errors` and `poisson_errors_nd` (the old 2D body frozen in its tests as the D2
  oracle), and `evaluate_3d` (the 2D record, error 1 quoted from 3D CL2.1) is driven by
  `examples/predict/poisson3d.rs` (`predict_poisson3d`) on runs of
  `examples/train/poisson3d.rs` (`train_poisson3d`, `FNO<5>`, D4). Since 3D CL5.1d
  `laplace_errors_nd` (error 5 against g = u on ∂Ω, relative to g) and `evaluate_laplace_3d`
  for Laplace runs (`PROBLEM=laplace train_poisson3d`; `predict_poisson3d` takes the problem
  from the run's split files, `PoissonConfig::set_3d`; `catalogue::Problem3d` (`PROBLEM`'s
  values) and `Dataset3d`, a generated 3D set of either problem).
- `training/trainer` (`train`, one trainer for every PDE: `Some(y)` decodes with the
  target normaliser, `None` trains in physical units), driven on those datasets by
  `examples/train/poisson.rs` (`train_poisson`), which writes `runs/poisson_fno_p{p}_*/`.
- `spikes/`: standalone packages, never built by CI: Phase 0 measurements, and
  `metal_diag` (op-by-op GPU vs Flex diagnostics behind `upstream/burn/*`; a non-default
  workspace member sharing the root's lock and Burn pin: `cargo test -p metal-diag-spike`),
  and `linalg` (optimisers CO3.1: Burn's `qr` and `svd` at SOAP's sizes; a member the same way:
  `cargo run -p linalg-spike --release --bin linalg_check`), and `half` (library CM1.7e:
  Burn's f16 and bf16 on the FNO's operations against f32; a member the same way:
  `cargo run -p half-spike --release [--features metal]`; its cuda run `spikes/half/vm.sh`),
  and `sht` (library CM3.1: the spherical harmonic transform against torch_harmonics; a member
  the same way; references from `tools/parity/probe_sht.py`),
  and `ns_profile` (replication CP4.4c: the cost of a Navier–Stokes Gauss–Newton chunk's parts; a
  member the same way; run by `docs/replication/cp4_4c_profile.sh`).
- Unit tests sit in `#[cfg(test)] mod tests` in each file. `tests/spectral_init.rs` reseeds
  Flex's process-wide RNG and `tests/run_artifacts_without_gnuplot.rs` clears `PATH`; each
  needs its own test binary, so keep such tests out of `src/`. `tests/gpu_parity.rs` holds
  the Burn bug repros and the 2D GPU replay check; only its `*_flex` twins run without a
  GPU feature. `tests/flex_f64/` is the one Flex-in-f64 device helper, included by the f64 test
  binaries (`gauss_newton_f64`, `parity_*_f64`).
- Examples are registered in `Cargo.toml`; hyperparameters are literals at the top of
  each file. Training writes `runs/<name>_<unix_secs>/`. On the Mac, runs are grouped in
  folders named `<dim>_<pde>_<purpose>` (`1d_burgers_petscml_seeds`, `3d_poisson_baseline`,
  `2d_ns_petscml_four_solvers`; logs without runs `vm_logs_<date>`), never by task code
  (`vm-cp2-1`): runs copied from the VM go straight into such a folder, and docs cite it.
  `runs/RENAMES.tsv` maps the task-code names of before 2026-12-10. `examples/train/common/`
  (optimisers CO1.2; since CO1.9 `mod.rs`, `config.rs`, `run.rs`) is no example but `mod common;` of `train_burgers`, `train_darcy` and
  `train_poisson`, and since 3D CL4.3 `train_poisson3d`: `training_config` (`OPTIMIZER`, `WEIGHT_DECAY`, `TIME_BUDGET_S`, the
  `GN_*` variables over each example's `Literals`); since optimisers CO1.7 `Arm` (the
  optimiser, parsed once; the allowed arms from `Literals`, the run-name tag, the costs'
  and `reopen`'s dispatch), `create_run` (name and configs; since CO1.9, as `reopen`, a whole `Session`), `session` (a `Session`: new
  run or `--resume`), `Data` and `train_and_save` (timed training, `costs.json`, the save
  tail); `docs/optimisers/train_vars.sh` the run scripts' variables to clear; every item must be used by all five, `train_navier_stokes` (replication
  CP4.3) included (no `dead_code` allows); its unit tests run in `train_navier_stokes`'s test
  target (`test = true`, replication CP5.3). `examples/train/fourier_3d.rs` is no example
  either: `mod fourier_3d;` of `train_navier_stokes`, `#[path]`-included by `tests/navier_stokes_fno.rs`.
  `examples/predict/poisson_score.rs` (library CM1.8a) is no example either: the scoring tail
  (`poisson_errors`, `evaluate`, `errors.json`) that `predict_poisson` and `poisson_parity`
  include with `#[path]`.
- `datasets/` (.mat files and `datasets/poisson/`, see `datasets/README.md`) and `runs/` are
  git-ignored.
- `Cargo.lock` is committed: CI builds from it, so a yanked dependency (e.g. `zip 6.0.0`)
  cannot break a fresh resolve. `.gitignore` covers `*.csv` and `*.png`.

## Build environment
Stable Rust, edition 2024 (Rust 1.85+), with `rustfmt` and `clippy`. `gnuplot` is
optional: plots are skipped with a warning when it is missing. Examples need the datasets;
tests do not. `.cargo/config.toml` links with `lld` on aarch64 Linux. The optional
`datagen` feature (RLST, the reference solvers in `pde/`, `generate_poisson`) needs a system
libfftw3, and OpenBLAS on Linux (Accelerate on macOS).

GPU VM (2× A100, `ssh cricket`, repository at `~/sciml-rs`): `source ~/sciml-gpu.sh`
before any `cargo` command (it also sets up `datagen` there: Spack FFTW, system OpenBLAS, `LIBCLANG_PATH`; env/vm-a100/README.md). It activates the Spack environment in `env/vm-a100/` (NCCL
built for a CUDA the driver supports, gnuplot), which the system NCCL is not. Long runs
go in tmux with a `tee` log under `logs/`. Runs of `/next-task` tasks each use a worktree
of their own, `~/sciml-rs-wt/<id>` (`.claude/skills/next-task`, step 6), so parallel runs
never share a checkout.

## Checks
CI (GitHub Actions, `.github/workflows/run-tests.yml`, pushes and pull requests to `main`)
has three jobs:
```sh
# run-tests
cargo test
cargo doc --no-deps
# style-checks
cargo fmt -- --check
cargo clippy --no-deps -- -D warnings
cargo clippy --no-deps --examples -- -D warnings
# run-tests-datagen (installs OpenBLAS, FFTW and libclang first)
cargo clippy --no-deps --features datagen --all-targets -- -D warnings
cargo test --features datagen
```
CI compiles the examples but never runs them (they need `datasets/` and `runs/`).
A `changes` job runs first: a pull request that touches none of `src/`, `examples/`,
`tests/`, `benches/`, `spikes/`, `Cargo.toml`, `Cargo.lock`, `.cargo/`, the workflows or
`docs/CONVENTIONS.md` skips the three jobs, which then report success (pushes to `main`
always run them). The apt step retries and times out after 4 minutes.
Before finishing any task, also run `cargo clippy --all-targets -- -D warnings`. Keep
clippy clean without blanket `#[allow]`s. For backend-sensitive changes, also run the
relevant tests with `--features metal` and say whether it was run.

GPU parity, for backend-sensitive changes: `cargo test --features metal --test gpu_parity`.
Its GPU `repro_*` tests (the Burn fusion bugs of the old fork, fixed in 0.23.0-pre.2) run
as regression tests.

An exact test filter needs the full module path:
`cargo test neural_operators::models::fno::tests::<group>::<name> -- --exact`. A shorter path runs
0 tests and still reports `ok`; check the "running N tests" line.

## Burn
- Burn is pinned exactly in `Cargo.toml` (`[workspace.dependencies]`): `burn = "=0.23.0-pre.2"`
  from crates.io, a pre-release, features `autodiff, linalg, signal, store, train`
  (`linalg` since optimisers CO3.1). It replaced the fork `ax1s-x1zz/burn` at `ddfa9af`
  on 2026-11-13 (the fork's Bluestein FFT is upstream #5757); every 2D Phase 1–10 result
  was measured on the fork.
- `cubek.toml` (repository root) sets `[matmul] allow_tf32 = false`: Burn 0.23's cuda matmuls
  default to TF32, which made the GPU 50× less accurate than Flex in `replay_2d_poisson`
  (1.6e-4; 1.4e-6 with it off). It is found by walking up from the working directory, so
  run from the repository. cuda f64 matmuls are unsupported in this release (every cubek
  kernel declines f64), so f64 on cuda still fails, now in the matmul rather than the FFT.
- `signal` provides `rfft`, `irfft` and a forward `cfft` but no inverse complex FFT;
  `utils/fft.rs::icfft_full_spectrum` supplies it. Non-power-of-two lengths go through
  Bluestein, so any grid size works.
- Backends are additive cargo features: `flex` (default, pure-Rust CPU), `metal`, `cuda`,
  `wgpu`. `Device::default()` picks CUDA > Metal > ROCm > Vulkan > wgpu > Flex;
  `BURN_DEVICE` overrides at runtime. `rocm`/`vulkan` are disabled, and `ndarray` is
  unusable (no FFT). Building with no backend feature is a `compile_error!`.
- Metal: a channels-first `cat` after a permute zeroed grid entries, so `layers::embedding::grid_cl`
  builds the grid channels-last (regression test in `models/fno/tests/grid.rs`).
- `device_loader(&data, &device, batch_size, shuffle)` uploads a split once and batches it
  on `device`: pass the `.autodiff()` device for training, or no gradients flow. The trainer
  evaluates on `device.inner()`; predict examples pass their plain `Device::default()`.
  `data::host_oracle::OperatorBatcher` (host batching) is a test-only oracle for its
  bit-identity tests.

## Navigating the code
Prefer LSP tools (go-to-definition, find-references) over `grep` for symbols. Use `grep`
for comments, CI YAML and `Cargo.toml`. Burn's sources are in
`~/.cargo/registry/src/*/burn-*-0.23.0-pre.2/` (FFTs: `burn-signal-0.23.0-pre.2/src/functions/fft.rs`);
other versions there are not the pin. Read the implementation and tests rather
than trusting prose when checking how an API behaves.

## Commands
- All tests: `cargo test`
- Tests with the reference solvers and RLST oracles: `cargo test --features datagen`
- Generate the Poisson datasets: `cargo run --release --features datagen --example generate_poisson`
  (writes `datasets/poisson/`)
- Train: `cargo run --release --example train_burgers [--features metal]`
  (also `train_darcy`). `train_burgers` (optimisers CO1.1): `RECIPE=petscml` is PETScML's
  Burgers setting (n_train 1,000, s = 128, GELU, the squared loss), `OPTIMIZER=adamw`
  AdamW with the lr halved every `EPOCHS / 5` epochs (100 at 500), `WEIGHT_DECAY` and
  `SUBSAMPLE` override; it writes `costs.json`. Since CO1.2 `train_burgers` and `train_darcy`
  take `OPTIMIZER=adam|adamw|gauss-newton` (Gauss–Newton at O1's D12: full batch, CG cap 100,
  Hutchinson, μ 1e-4; `GN_WEIGHT_DECAY=0` is G0, `GN_BATCH_SIZE=200` G0-200), the `GN_*`
  variables, `SEED`, `EPOCHS`, `TIME_BUDGET_S` (AdamW and Gauss–Newton), checkpoints every 25
  epochs (`CHECKPOINT_EVERY`) and `-- --resume runs/<run_dir>`, as `train_poisson`
- `train_burgers_learner` is a showcase of Burn's `Learner` and needs a real terminal for its
  TUI: `train_epoch` is the canonical loop; this is the Burgers-only (`FNO<3>`) Learner
  equivalent. It writes `runs/burgers_fno_learner_<unix_secs>/` (configs and weights, no
  `metrics.csv`), which `predict_burgers` evaluates.
- Train on Poisson: `cargo run --release --example train_poisson [--features metal] [-- [<padding>] [<n>] [<s>] [<seed>] [<N> <subset_seed>]]`
  (the first argument overrides `PADDING`, the second picks the stage, n ∈ {65, 129, 257},
  default 65, the third the learning grid s, default n − 1, with modes min(12, s/2), the
  fourth the seed, default 42, the fifth and sixth together a training subset of N samples
  and its seed (Phase 7), default the whole split; needs that stage in `datasets/poisson/`; `predict_poisson`
  evaluates any s, `poisson_resolution` and `poisson_plot` only s = n − 1). On cuda:
  `--no-default-features --features cuda`. It checkpoints every 25 epochs and after the
  last; `train_poisson -- --resume runs/<run_dir>` continues an interrupted run from its
  checkpoint with the run's saved configs (Phase 9 T1). `OPTIMIZER=gauss-newton` trains a new run with
  Gauss–Newton (the `GN_*` literals; one device; run name `_gn`; writes `gn_steps.csv`;
  Phase 10 T3). `OPTIMIZER=hybrid` trains `HYBRID_ADAM_EPOCHS` with Adam, then
  Gauss–Newton (run name `_hybrid`); `GN_PRECONDITIONER=none|hutchinson` picks the
  preconditioner (Phase 10 T5); `GN_WEIGHT_DECAY`, `GN_CG_MAX_ITERS` and Adam's `WEIGHT_DECAY` override
  those literals (Phase 10 follow-ups). `OPTIMIZER=lbfgs` (optimisers CO2.1) trains with
  Burn's L-BFGS on Φ, one step per epoch on the full batch of N (the `LBFGS_*` literals,
  overridden by `LBFGS_HISTORY`, `LBFGS_MAX_ITER`, `LBFGS_MAX_EVAL`, `LBFGS_WEIGHT_DECAY`;
  `TIME_BUDGET_S`; one device; run name `_lbfgs`; writes `lbfgs_steps.csv`).
  `OPTIMIZER=soap` (optimisers CO3.3) trains with SOAP on Adam's batch and cosine (the
  `SOAP_*` literals; `LEARNING_RATE`, `WEIGHT_DECAY` (decoupled), `SOAP_FREQUENCY`;
  `TIME_BUDGET_S`; one device; run name `_soap`. Gauss–Newton's output-space solve
  (preconditioning CK1.2b): `GN_SOLVE=dual`, `GN_OUTPUT_PRECONDITIONER=none|c1|c4`
  (`GN_PRECOND_PROBES`, 20; `GN_PRECOND_COLUMNS`, 200; C4 at full batch, unshuffled),
  `GN_PRECOND_REFRESH=rule|<T>`, run names `_dual_c0d|_dual_c1|_dual_c4`. `MIXED_PRECISION=1` (library CM1.7h, every training
  example) runs each training forward in f16 on f32 master weights, `LOSS_SCALE` its static
  loss scale (e.g. `1024`; none by default); plain optimiser path, one device; run name
  `_mixed`)
- Train on Navier–Stokes (replication CP4.3; `fourier_3d.py` at PETScML's reference):
  `OPTIMIZER=adamw cargo run --release --example train_navier_stokes`
  (`NS_FILE`, `N_TRAIN`, `N_TEST`, `EPOCHS`, `SEED`; needs the file in `datasets/`; on
  the Mac use Flex: Metal's GPU watchdog killed the first epoch, CP4.3's plan). P5's arms
  (replication CP5.3, every training example): `GN_LAMBDA_FIXED=<λ>` fixes Gauss–Newton's
  damping (λ₀ = λ_min = λ_max), `SAVE_EPOCHS=<k,...>` writes `model_weights_epoch<k>.bpk`
  after those epochs, `INIT_WEIGHTS=<file>` starts a new run from saved weights (run name
  `_init`). κ of G + μI at saved weights: `cargo run --release --example
  navier_stokes_conditioning -- <out.md> runs/<run_dir> <weights.bpk> ...` (`SAMPLES` 200,
  `LANCZOS_ITERS` 30, `GN_CHUNK` 50)
- Training parity with 2.0.0 (library CM1.8): `train_poisson` takes `FNO_PRESET=neuralop`
  (`FNOConfig::with_neuralop_defaults`, run name `_neuralop`) and `OPTIMIZER=neuralop-adamw`
  (`_nadamw`); `cargo run --release --example poisson_parity -- export <out.npz> | predict
  <run_dir> | score <run_dir>` (the baseline's data for Python; a crate run's predictions;
  `predictions.npz` scored by `poisson_errors` into `errors.json`); the Python side in
  `tools/parity/train/` (its own uv lock, CUDA torch on Linux)
- Export run directories to a local MLflow server (Phase 8 T1; server: `mlflow server
  --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///$HOME/mlflow/mlflow.db
  --artifacts-destination $HOME/mlflow/artifacts`, see `README.md`):
  `cargo run --features mlflow --example mlflow_export -- [--replace] <experiment> runs/<run_dir> ...`
  (`MLFLOW_TRACKING_URI`, default `http://127.0.0.1:5001`; skips directories already
  exported, `--replace` re-exports them; exits non-zero if any failed)
- Live MLflow logging while training (opt-in, Q7): `MLFLOW_EXPERIMENT_NAME=<exp> cargo run
  --release --features mlflow --example train_poisson -- ...`; unset, training is
  unchanged. From the GPU VM: `ssh -R 5001:127.0.0.1:5001 <vm>`, then on the VM
  `MLFLOW_EXPERIMENT_NAME=<exp> MLFLOW_TRACKING_URI=http://127.0.0.1:5001 cargo run
  --release --no-default-features --features cuda,mlflow --example train_poisson -- ...`.
  After `--resume` re-trained epochs appear twice; `mlflow_export --replace` gives the
  clean record (and adds `errors.json`)
- Evaluate a run: `cargo run --release --example predict_burgers -- runs/<run_dir>`
  (also `burgers_resolution -- runs/<run_dir> [<rate> ...]` on Burgers runs, s = 8192 / rate;
  `predict_darcy`, `darcy_plot` on Darcy runs)
- Evaluate a Poisson run (the five errors, the boundary verdict, the worst sample):
  `cargo run --release --example predict_poisson [--features metal] -- runs/<run_dir>`
- Train and evaluate on 3D Poisson (3D CL4.1; n ∈ {33, 65}, default 65, s default n − 1;
  `EPOCHS` overrides 500; `--resume runs/<run_dir>` as in 2D; `PROBLEM=laplace` the 3D
  Laplace splits, 3D CL5.1d, run name `laplace3d_fno_…`):
  `cargo run --release --example train_poisson3d [--features metal] [-- [<padding>] [<n>] [<s>] [<seed>]]`,
  then `cargo run --release --example predict_poisson3d [--features metal] -- runs/<run_dir>`
- Plateau table and four-axis plots (replication CP0.3) over run directories from both code
  bases (ours, and `tools/petscml/`'s shared layout): `cargo run --release --example
  replication_plots -- <out.md> [<label>=]runs/<run_dir> ...` (plots `<stem>_test.png`,
  `<stem>_loss.png` beside it)
- Phase 5 comparison table and plots from evaluated Poisson runs (mean and min–max over
  seeds per (padding, s); plots `<stem>_*.png` beside the table, skipped without gnuplot):
  `cargo run --release --example poisson_matrix -- docs/poisson2d/phase5/results.md runs/<run_dir> ...`;
  with `--by-n` the Phase 7 table instead (runs at one (padding, s) and one backend,
  grouped by N, whole-split runs as N = 1000; D7 verdict, spread by seed, cost per fall in
  error; plots against N): `poisson_matrix -- --by-n docs/poisson2d/phase7/results.md runs/<run_dir> ...`;
  with `--by-optimizer` the Phase 10 table (runs at one (padding, s) and one backend,
  grouped by optimiser arm; plots of error 4 against time, updates and passes):
  `poisson_matrix -- --by-optimizer docs/poisson2d/phase10/results.md runs/<run_dir> ...`
- Conditioning of trained Poisson runs (Phase 10 T6: Ritz values of G + μI at s = 32, 64,
  128, the tangent kernel in the sine basis, the Laplacians' κ; `datagen` adds the
  Chebyshev κ): `cargo run --release --example poisson_conditioning --
  docs/poisson2d/phase10/conditioning.md runs/<run_dir> ...`
- The NTK study (preconditioning CK0.3; `datagen`, Mac): one sample's dense tangent kernels
  Kᵢⱼ = JᵢJⱼᵀ of trained Poisson runs, then HODLR ranks and κ under C1, C2, C3 and Nyström; both
  commands resume. `cargo run --release --features datagen --example ntk_study -- kernels
  <out_dir> <s> runs/<run_dir> ...`, then `... -- tables <out.md> <out_dir>/<run>_s<s> ...`
  (modules in `examples/predict/ntk_study/`). Since CK0.4 the batch matrix of 16 samples at s = 32
  and the rule on C4 (Nyström of the whole batch): `... -- batch-kernels <out_dir> runs/<run_dir> ...`
  (the cross-sample blocks and `residual.npy`), then `... -- nystrom <out.md> <out_dir>/<run>_s32 ...`
  (2.9 GB at B = 16; both resume)
- Resolution study (errors 3 and 4 of a Poisson run on finer grids at the run's K, weights
  unchanged, normalisers refit on that n's `_train` split):
  `cargo run --release --example poisson_resolution [--features metal] -- runs/<run_dir> <n> [<n> ...]`
- POD of the stage 3 f and u, on the CGL grid and the learning grids (Phase 6; tables to
  `<out.md>`, plots beside it):
  `cargo run --release --features datagen --example poisson_pod -- docs/poisson2d/phase6/results.md`
- Plot one Poisson test sample (f, u, û, û − u on the CGL nodes, on the run's stage; writes
  `prediction_<sample>.png`):
  `cargo run --release --example poisson_plot [--features metal] -- runs/<run_dir> [<sample>]`
- Fitting study of the fitted residual preconditioner (fitted-residual CF0.2: HODLR fits of
  the Poisson inverse from 25–250 labels, κ(P L); about 2 h and 9 GB for both n; modules in
  `examples/predict/fit_study/`):
  `cargo run --release --features datagen --example fit_study -- <out.md> [<n> ...]`
- Metric study of the fitted residual preconditioner (fitted-residual CF0.3a; `datagen`, Mac):
  metrics M_α from the exact, fitted, probed and label-spanned map on `ntk_study`'s dense
  kernels: κ, CG counts, the metric loss's step, gradient descent, and HM1 and HM2 judged.
  `cargo run --release --features datagen --example metric_study -- measure <out_dir> <s>
  <kernels_dir> runs/<run_dir> ...` (resumes per matrix; about an hour a matrix at s = 64),
  then `... -- tables <out.md> <out_dir>/<run>_s<s>.tsv ...` (modules in
  `examples/predict/metric_study/`)
