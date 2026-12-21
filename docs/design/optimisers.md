# Optimiser benchmarks for the neural operators: L-BFGS and SOAP against Adam and Gauss–Newton: design proposal

Draft 0.3, 2026-12-21 (draft 0.2 of 2026-11-24 is the plan of record, D0; draft 0.3 adds O6,
Section 14; D15–D19 signed off 2026-12-21). No convention changes. It adds two optimisers to the comparison the 2D
objective's Phase 10 began (`docs/poisson2d/phase10/results.md`), on the 2D Poisson baseline
first and on the 3D objective's Poisson baseline later, and, since draft 0.2, replicates the
one published Gauss–Newton training of an FNO (Zampini et al. 2024, PETScML) on 1D Burgers,
with Darcy as an extension. Section 12 lists the decisions the proposal needs from the
author. The reference notes behind Sections 5 and 13 are in `docs/optimisers/references.md`;
the literature search behind Section 3.1 is in `paper/literature-search.md` (git-ignored).

> `docs/CONVENTIONS.md` takes precedence over this document. Nothing here changes a
> convention.

Recommendation in one paragraph: Phase 10 found that matrix-free Gauss–Newton, without
weight decay, reaches lower fine-grid errors than Adam, but at about 100 Adam updates' worth
of passes per update, and that at equal wall-clock the margin over three seeds is not
settled. The open question is whether the gain comes from *exact* curvature products or
from curvature information at all. Two cheaper curvature-aware optimisers answer it: L-BFGS,
which infers curvature from its gradient history (Burn 0.23 ships one), and SOAP, Adam run
in the eigenbasis of a Kronecker-factored preconditioner (to be written). First rerun the
Phase 10 reference arms on Burn 0.23 with five seeds, because every Phase 10 run was on the
old Burn fork (O0). Add L-BFGS as a full-batch arm minimising Gauss–Newton's objective, with
every closure evaluation counted as passes (O2). Write SOAP as a per-parameter Burn
`Optimizer`, so it reuses Adam's training path unchanged, with one Kronecker factor per
tensor dimension, the reference implementation's default (O3). Compare all four at equal wall-clock and at
a long budget of 5,400 s (O4; about 1.83× the equal-time budget on Burn 0.23, 2,952 s;
6.3× was Phase 10's 859.4 s on the fork), then carry the arms that hold up into 3D (O5).

Draft 0.2 adds a replication (O1). Zampini et al. (2024, arXiv 2403.12188, §4.1.1) trained
the FNO paper's 1D Burgers model with trust-region Gauss–Newton and found it "almost two
orders of magnitude" better in test error than the reference AdamW, but that AdamW carried
weight decay 1e-4, while their Gauss–Newton minimises eq. 6 with no regulariser stated. Phase 10 found weight decay helps Adam and
traps Gauss–Newton, so part of that gap may be the weight decay, not the curvature. O1
reruns their setting as a 2 × 2: {AdamW, Gauss–Newton} × {weight decay 0, 1e-4}, five seeds,
then the same on Darcy. It needs only Adam and Gauss–Newton, with its own settings (D12), so it can run beside O0. Draft
0.2 also proposes weight decay as a factor in every arm of O4 (D13). The hypothesis it
tests: an optimiser that reaches the penalised minimiser within the budget (full-batch
Gauss–Newton, full-batch L-BFGS on Φ + ½μ‖θ‖²) is hurt by the penalty, while a stochastic
first-order one is helped, whether its decay is coupled (our Adam, helped in Phase 10) or
decoupled (AdamW, SOAP). O1's optional coupled-Adam cells beside AdamW tell "reaches the
minimiser" apart from "coupled or decoupled".

Draft 0.3 adds O6 (Section 14, the author's request of 2026-12-21): Gauss–Newton's batch
products run across the VM's two A100s, each device taking a contiguous share of the step's
chunks (replication CP4.4a's chunked residual) on a model replica of its own, driven by a
host thread of its own; only parameter-sized vectors cross between devices, and CG, λ and the
step stay on the first. Then L-BFGS's full-batch closure the same way, if O6's measurements
call for it; SOAP is out of scope. Measured per step on Navier–Stokes, where one Gauss–Newton
step takes one to three hours (replication CP4.4b), and on 2D Poisson, with Phase 9 T3's
host-bound 0.44× as the risk. A systems milestone: no comparison of O4 or O5 changes.

## 1. Purpose, scope and non-goals

### 1.1 Purpose

Measure whether cheaper curvature-aware optimisers match Gauss–Newton's advantage over Adam
on the Poisson FNO, at equal A100 wall-clock and at equal passes, with enough seeds to
separate the arms; and settle Phase 10's open equal-time question on the same Burn. Test
whether the published Gauss–Newton advantage on Burgers survives once both arms are run
with and without weight decay, and whether weight decay's effect on an optimiser follows
from whether that optimiser minimises the penalised objective.

### 1.2 In scope

- **O0, re-baseline on Burn 0.23:** Adam and the reference Gauss–Newton arm, five seeds;
  Adam at the long budget; a cost profile of one Gauss–Newton step.
- **O1, the Burgers replication and the Darcy extension:** PETScML's Burgers setting
  (Section 3.1) with an AdamW arm and Burn's step schedule wired into the trainer, Gauss–Newton
  wired into `train_burgers` and `train_darcy`; the 2 × 2 on each.
- **O2, L-BFGS:** Burn's `LBFGS` as a training arm.
- **O3, SOAP:** a new optimiser, `optim/soap/`, and its training arm.
- **O4, the 2D comparison:** four arms, five seeds, two budgets; results.
- **O5, the 3D arms:** the arms O4 keeps, on the 3D objective's Poisson baseline.
- **O6, second-order optimisers across GPUs (draft 0.3):** Gauss–Newton's step over two
  devices, and L-BFGS's closure if D18 is taken; per-step speed-up and memory on
  Navier–Stokes and 2D Poisson (Section 14).

### 1.3 Non-goals

- f64 (blocked upstream on cuda, and unnecessary at 5–7 digits: decision 31's amendment of
  2026-11-24), and low precision (FP16, FP8): a later paper.
- New architectures, PyTorch parity (the library objective). Multi-GPU training with the new
  optimisers was a non-goal until draft 0.3; O6 (Section 14) takes Gauss–Newton, and L-BFGS if
  D18 is taken, across one node's GPUs; SOAP across GPUs stays a non-goal (Section 14.6), as
  do several nodes.
- Tuning Adam beyond its Phase 5 settings, and changing Gauss–Newton's algorithm (an exact
  JVP, new preconditioners). O0's profile may propose such work; it is not part of this
  objective.
- Mini-batch L-BFGS variants (stochastic quasi-Newton).
- Replicating PETScML's *solver* (trust region, Steihaug–Toint CG, an L-BFGS
  preconditioner) or its f64 arithmetic: O1 replicates their *setting and baseline* with
  our Levenberg–Marquardt Gauss–Newton in f32 (D10). Their 2D Navier–Stokes FNO case and
  their DeepONet cases are not rerun.
- Phase 10 T6's conditioning study (H10b) on Burgers or Darcy: a later task if O1's results
  call for it.

### 1.4 Guiding principle

**Constraint 1:** every existing output stays bit for bit identical: the Adam and
Gauss–Newton paths, their run files, and every 2D and 3D result. The new optimisers are
additive: a new `OptimizerConfig` variant each, new modules, and no edit to the existing
branches of the trainer. Enabling Burn's `linalg` feature (Section 5.4) must not change any
existing output either; O3's first task checks it.

## 2. Constraints from the existing code

- **The trainer** (`training/`): `TrainingConfig.optimizer` is an `Option<OptimizerConfig>`
  (`None` = Adam) with variants `Adam` and `GaussNewton(GaussNewtonConfig)`
  (`training/config.rs`); the Hybrid arm is set by `adam_epochs`, not a variant. Adam is built
  as a `ModuleOptimizer` with coupled L2 weight decay and the cosine schedule
  (`trainer.rs`, `build_training_components`) and stepped per batch by `train_epoch`; Gauss–Newton
  runs `train_epoch_gn` (`training/gn.rs`) with `FnoResidual`, Φ = (1/2B) Σᵢ ‖rᵢ‖².
  Everything in `training/` is typed to `FNO<R>`, any rank.
- **Burn's per-parameter `Optimizer` trait** (`burn-optim/src/optim/module/base.rs`): one
  tensor of any rank at a time, with a recordable per-tensor state; any implementation wraps
  into the same `ModuleOptimizer` Adam uses. A new optimiser written this way reuses
  `train_epoch`, the scheduler, checkpoints and the run directory unchanged.
- **Burn's L-BFGS** (`burn-optim/src/optim/lbfgs.rs`, a port of PyTorch's): `LBFGSConfig`
  derives `Config` (`max_iter` 20, `history_size` 100, tolerances, `max_eval`,
  `line_search_fn` `None` or `StrongWolfe`); `LBFGS::step(lr, module, closure)` runs up to
  `max_iter` inner iterations, each calling `closure(module) -> (loss, grads)`; state saves
  through `into_bytes` / `from_bytes` (or `to_record` / `load_record`). It is not a per-parameter `Optimizer`: it needs its
  own epoch function, as Gauss–Newton has.
- **Run files:** `costs.json` records `optimisation_steps`, `forward_passes` and
  `backward_passes` (Phase 10 T3); `checkpoint.bin` has an optional optimiser section;
  `poisson_matrix --by-optimizer` tabulates arms. The new arms need passes counted by the
  same rule, and their own checkpoint section where the state is not a `ModuleOptimizer`'s.
- **Burn 0.23 (`burn-linalg`, feature `linalg`, not enabled in this crate today):** `qr`
  (Householder, written in tensor ops), `svd` (host), `cholesky`, `lu`, `solve`; `argsort`
  and `select` are in the core. There is **no `eigh`**.
- **Phase 10's runs are on the Burn fork `ddfa9af`, commit `9dbeb91`**: not bit-comparable
  with runs on 0.23 (#119). Every arm of this objective is run on the same Burn.
- `cubek.toml` disables TF32 on cuda (#119); every run here is f32 without TF32.

## 3. Experimental protocol

The Poisson protocol (O0, O2–O5), inherited from Phase 10 (2D design §13.17, G4) unless a
decision below changes it. O1's Burgers and Darcy protocol is Section 3.1.

- **Problem:** stage 3 (n = 129, K = 64), s = 64, p = 0, modes [12, 12], width 32, 4 layers,
  N = 1000, the 200 test samples; one A100 per run (the VM has two, so two runs at once).
- **Seeds (D2, amended 2026-11-25):** 42–46 at the equal-time budget, 42–44 at the long one. Phase 10's seed 42 at μ = 0 lay outside Adam's range on the other
  side from seeds 43 and 44, so three seeds cannot separate the arms.
- **Budgets (D2):** *equal time*, the mean training time of O0's Adam reruns (Phase 10's
  was 859.4 s); and *long*, 5,400 s, where Phase 10's best Gauss–Newton run was measured.
  Every arm runs at both, so the long budget also answers whether Adam improves with
  about 1.83× the time (5,400 s against O0's 2,952 s on Burn 0.23; 6.3× against Phase 10's
  859.4 s on the fork, amended 2026-11-27); three seeds there, since Adam's spread is small (1.04–1.10e-2 in Phase
  10) and the long budget asks how far each arm goes, not the close equal-time question.
- **Arms (D1, D3, D6):** Adam (Phase 5 settings, μ = 1e-4, batch 20); Gauss–Newton (GN200-D
  at μ = 0, the CG cap from O0); L-BFGS (full batch, Φ at μ = 0); SOAP (batch 20).
- **Reported per run:** error 4 (fine grid) and error 3, final train and test L² and the
  gap, updates, forward and backward passes, training time, peak memory, and the
  optimiser's own diagnostics.
- **Passes (D7):** one pass is one forward or one backward of the FNO on one batch, as in
  Phase 10. SOAP: one each per step, its preconditioner work reported as time, not passes.
  L-BFGS: one each per closure evaluation, on the closure's batch.
- **Tuning budget:** the new arms get a fixed pilot (one seed, the equal-time budget, a
  short grid named in D5 and D6) before the matrix; Adam keeps its untuned Phase 5 settings
  and Gauss–Newton its Phase 10 ones. Stated in the results as a limitation either way.

### 3.1 The Burgers replication and the Darcy extension (O1)

**What is replicated.** Zampini, Zerbinati, Turkiyyah, Keyes (2024), "PETScML: Second-order
solvers for training regression problems in Scientific Machine Learning", arXiv 2403.12188
(PASC '24), §4 and §4.1.1, read 2026-11-24 from the arXiv HTML:

| | PETScML §4.1.1 | O1 |
| --- | --- | --- |
| Data | Li et al.'s `burgers_data_R10.mat`, 8192 points subsampled to **s = 128**, "following" Lu et al. 2022 (their [44]); 1,000 train, 100 test pairs | the same file (`BurgersFiles::DATA`), subsample rate 64; **n_train = 1,000** (`train_burgers` uses 1,024 today); s = 128 and the 1,000/100 split checked against Lu et al. 2022 and PETScML's public scripts in CO1.1 (Li et al. start at s = 256 with 200 test samples) |
| Model | dense 64, 4 Fourier layers, 16 modes, width 64, dense 128, GELU: **549,569** parameters | `FNOConfig` modes [16], width 64, 4 layers (`train_burgers`'s model): the same shapes, the count (549,569, computed from the layer shapes) asserted in a test; but our FNO's activation is **ReLU**, so GELU is added in CO1.1 as an `FNOConfig` option whose default stays ReLU (D10) |
| Loss | mean squared relative L² (eq. 6) | Gauss–Newton's Φ = (1/2B) Σ eᵢ² (`FnoResidual`) is eq. 6 up to the ½. The Adam path's `LpLoss` is **not**: it sums the unsquared relative L² (Li et al.'s convention, eq. 7's quantity), so CO1.1 adds a squared option for the Adam path, default unchanged (D10). Phase 10's Adam and Gauss–Newton arms trained on these two different objectives |
| Metric | mean relative L² on the 100 test pairs (eq. 7); reference **0.0014**; the legends show "the minimum value attained throughout the minimization process" (§4), a best-so-far test error, from **one run per solver** (one shared initialisation) | the run's final test L², and the best-so-far minimum as PETScML report it; also error at every 100 epochs; five seeds |
| Reference | AdamW ("the solver used in" Li et al.), weight decay 1e-4, batch 20, lr 1e-3 halved every 100 epochs; the epoch count is not stated (Li et al.'s paper, §5: 500 epochs, with **Adam**, coupled L2 in PyTorch); first-order solvers run in Optax/JAX (§4) | an `AdamW` arm with Burn's `AdamWConfig` (ε set to 1e-8, Optax's default; Burn's is 1e-5; Burn's decay is lr-scaled, as Optax's) and Burn's step schedule (`StepLrSchedulerConfig`) |
| Second-order | TR-GN, Steihaug–Toint CG ≤ 100 iterations, L-BFGS preconditioner (5 vectors), full batch, **f64** | our Gauss–Newton (D12), full batch, CG cap 100, **f32** (D10) |
| Cost | oracle calls: a gradient 2, a GN product 2; "training times are always strongly correlated" with them; no timings | passes by Phase 10's rule (one forward or one backward on one batch; our central-difference JVP is two forwards where theirs is one), their oracle calls computed alongside, plus training time and updates |

**The 2 × 2 (D11, D12).** Seeds 42–46 at equal time and 42–44 at the long budget (D2), every cell:

| | weight decay 0 | weight decay 1e-4 |
| --- | --- | --- |
| AdamW, the reference recipe | **A0** | **A1** (PETScML's reference) |
| Gauss–Newton (D12) | **G0** (PETScML's TR-GN, on our solver) | **G1** (the Tikhonov term, ½μ‖θ‖², μ = 1e-4) |

The question the cells answer: PETScML's gap is A1 against G0. If A0 closes most of it, the
gap was the weight decay; if G0 still wins by an order of magnitude over A0, Gauss–Newton's
advantage on Burgers is real. G1 against G0 tests Phase 10's trap on a second problem.
*Outcome (CO1.3; the author, 2026-12-09, at the O1 gate):* between the two cases. A0
closes none of the gap, and G0 wins by about 5× (4.9× at equal time, 5.0× at 6T on the final
error; 3.4× on the best so far), not an order of magnitude: the gap is the optimiser's, not
the weight decay's, about 5×.
A fifth cell, **G0-200** (D12): G0 at batch 200 instead of the full batch, the batch behind
Phase 10's best results (batch 200; its best, 3.03e-3, had CG cap 150); there full batch
lost to batch 200 at μ = 0 (2.12e-2 against 5.58e-3 at 5,400 s, seed 42 only,
`docs/poisson2d/phase10/results.md`). G0 is the faithful cell,
G0-200 our method at its best; both are reported, and the verdict on PETScML's gap uses
G0.
Recommended extra cells (D11): our Adam (coupled L2, cosine) at weight decay 0 and 1e-4.
They link the replication to the Poisson arms, and beside A0 and A1 they tell whether
weight decay helps a stochastic first-order method whether coupled or decoupled (D13's
hypothesis).

**Acceptance (D10).** A1's mean test L² over seeds 42–46 within a factor 2 of PETScML's
0.0014 counts as reproducing their reference. Outside that band, O1 reports the gap, checks
the data split and the parameter count first, and goes on: the 2 × 2 is internally
comparable either way.

**Budgets.** Every cell at A1's mean training time (equal time, seeds 42–46) and at 6 × that
(long, seeds 42–44), as Poisson's D2; AdamW's step schedule spans its epochs, so at the long budget AdamW runs
6 × the epochs with the halving every 6 × 100 (D11). G1 and C1 were not run at the long
budget (the author, 2026-12-02): both sat on their penalised minimiser's plateau from half
the equal-time budget on.

**Darcy (extension, not a replication).** PETScML has no Darcy case. The same 2 × 2 on Li et
al.'s 2D Darcy data at `train_darcy`'s resolution and model, seeds 42–46, at equal time
only. Its role: a second elliptic problem whose solution depends nonlinearly on the input,
to see whether the Burgers and Poisson findings carry over. Gauss–Newton runs at batch 200 (`g0b200`, `g1b200`) if
D12's full batch does not fit one A100 (the author, 2026-12-02, #195). Since the O1 gate
(2026-12-09) the Darcy 2 × 2 (CO1.4) is outside O1's gate: it runs when the VM is free, its
memory probe first.

**Machines.** Code and smoke runs on the Mac; the cells on one A100 each on the VM, as
Poisson's, so that times compare.

## 4. L-BFGS

- **Objective (D3):** Φ at μ = 0, the residual Gauss–Newton minimises (`FnoResidual`), so
  that L-BFGS against Gauss–Newton isolates history-based against exact curvature on one
  objective. Alternative: the baseline loss L that Adam minimises. Burn's L-BFGS has no
  weight decay, so μ = 0 is also the natural setting; a μ > 0 arm would add ½μ‖θ‖² inside
  the closure.
- **Batch (D4): full batch**, one closure evaluation over all 1,000 training samples.
  L-BFGS's curvature pairs (s, y) assume the same function at every step; mini-batch noise
  corrupts y. Two ways to evaluate it: one batch of 1,000 (Phase 10's full-batch GN ran at
  12,619–17,195 MiB with its CG vectors, so the FNO alone fits an A100 80 GB), or the sum of 50
  batches of 20 with gradients accumulated (no memory risk, but 50× the per-batch overhead
  at batch 20). Recommended: one batch of 1,000, falling back to accumulation if memory
  says so.
- **Settings (D5):** `line_search_fn = StrongWolfe` (without it the step length is a fixed
  learning rate), lr 1, `history_size` and `max_iter` from a pilot: history ∈ {10, 100},
  max_iter ∈ {1, 20}. An "update" is one inner iteration that moves θ; the epoch is one
  `step` call.
- **Code:** `OptimizerConfig::Lbfgs(LbfgsArm)` (the Burn config plus the batch and objective
  choices), `train_epoch_lbfgs` beside `train_epoch_gn`, closure evaluations counted into
  `costs.json`, the state as a checkpoint section, `OPTIMIZER=lbfgs` and the `_lbfgs` run
  name in `train_poisson`.

## 5. SOAP

Vyas et al. 2024 (arXiv 2409.11321, Algorithm 3), with the reference implementation's
handling of tensors (nikhilvyas/SOAP @a1e5535); details and citations in
`docs/optimisers/references.md` §1.

### 5.1 The algorithm

For each tensor G (the gradient) with dimensions d₁ … d_k: one factor per dimension
Lⱼ ∈ ℝ^{dⱼ×dⱼ}, a moving average (rate β₂, `shampoo_beta`) of G's mode-j Gram matrix;
an eigenbasis Qⱼ of each Lⱼ. Each step projects G into the basis (mode products with Qⱼᵀ),
runs Adam's moment updates and normalisation there, and projects the update back. The
bases are recomputed every f steps (default 10): the first by a full symmetric
eigendecomposition, later ones by one step of power iteration and QR (Algorithm 4), which
the paper finds as good as a full one. On a refresh the first moment is rotated into the
new basis and the second only permuted to follow the eigenvalue order (reference code; the
paper's Algorithm 3 keeps M in the original space, equivalent for M). The first step
updates no parameters (reference code). The paper runs the optimiser in f32 (its models in bf16 mixed precision).

### 5.2 Our tensors

16 spectral tensors [32, 32, 12, 12] (4 layers × 2 corners × re, im) hold 99.6 % of the
2,368,001 parameters; the rest are small matrices ([3, 32], [32, 32, 1] ×4, [32, 128],
[128, 1]) and biases. In 3D, 32 tensors [32, 32, m, m, m].

| Handling of a 2D spectral tensor (D8) | Factors | Factors + bases / tensor | 3D, m = 8 |
| --- | --- | --- | --- |
| **A. One factor per dimension** (reference default, `merge_dims` off) | 32, 32, 12, 12 | 3.2 % | 0.85 % |
| B. Mode dimensions merged | 32, 32, 144 | 31 % | 1.0× |
| C. Reference `merge_dims` on | 1024, 144 | 14.5× | 256× |
| D. Mode dimensions not preconditioned | 32, 32 | 2.8 % | 0.78 % |

Recommended: **A**, the reference code's default. The only SOAP-on-FNO use found (one
search; Khodakarami et al. 2026, a Tucker-factorised FNO) ran the code's defaults
(`merge_dims` off) with the complex weights viewed as real, adding a 2 × 2 re/im factor. B lets the 144 modes mix, at 10×
A's memory; D is a cheap ablation (channel rotation only). C is impractical in 3D. Biases
take plain Adam, as in the reference code.

**re and im separately.** Burn's per-parameter `Optimizer` sees one tensor at a time, and
the FNO stores `weights_re` and `weights_im` as separate parameters, so each gets its own
factors (block-diagonal over tensors). Stacking them into one [32, 32, 12, 12, 2] tensor
with a 2 × 2 factor, as Khodakarami et al.'s code does with complex weights, would need a
change to the model's parameter layout: out of scope under constraint 1.

### 5.3 Hyperparameters (D6)

Reference defaults: lr 3e-3, β = (0.95, 0.95), shampoo_beta = β₂, ε 1e-8, decoupled weight
decay 0.01, f = 10, `max_precond_dim` 10,000 (never reached under A), `normalize_grads`
off. The paper's small-batch runs used β₂ 0.99 and weight decay 1e-4; Khodakarami et al.
used lr 1e-3, weight decay 1e-4. Recommended starting point: our Adam's lr 1e-3 with the
cosine schedule and weight decay 1e-4, β = (0.95, 0.95), f = 10; the pilot tries
lr ∈ {1e-3, 3e-3} and f ∈ {10, 50}, on seed 42 at the equal-time budget.

### 5.4 What it needs from Burn (D9)

| Operation | When | In Burn 0.23 |
| --- | --- | --- |
| Mode products (permute, reshape, `matmul`) | every step | yes |
| Moving averages, `sqrt`, division | every step | yes |
| `argsort`, `select` (eigenvalue order, permuting V) | every refresh | yes |
| QR of the 12 × 12, 32 × 32 and 128 × 128 factors | every f steps | `linalg::qr`, written in tensor ops; on-device behaviour not verified |
| Symmetric eigendecomposition (first basis) | once per tensor | no `eigh`; `linalg::svd` (host) of the symmetric PSD factor gives its eigenvectors |

Recommended: enable `linalg`; the first basis by `svd` on the host (sizes ≤ 128, once per
tensor), the refreshes by `qr` on the device if O3's first task shows it correct and fast
on cuda, metal and flex, else on the host. Precision f32, as the paper's optimiser; O3's first task
checks the refresh against an f64 host reference at our sizes.

*As taken (D9, signed off 2026-11-25, amended 2026-12-02; the O3 gate):* the refreshes by a
host f64 Householder QR on every backend (device `qr` correct but 18–240× slower, CO3.1);
the first basis by a host f64 cyclic Jacobi eigendecomposition, sorted descending, since
Burn's `svd` failed on rank-deficient first factors (CO3.3). f32 factors stand (the largest
eigenvalue ratio above f32's floor 6.99e5).

### 5.5 Code

`optim/soap/` (generic over any Burn tensor rank, imports nothing from `models/` or
`training/`, like `optim/gauss_newton/`): `SoapConfig` (derives `Config`), `Soap`
implementing Burn's `Optimizer` with a recordable per-tensor state. In the trainer, an
`OptimizerConfig::Soap(SoapConfig)` variant builds `Soap` where Adam's `ModuleOptimizer` is
built; nothing else in the Adam path changes. `OPTIMIZER=soap` and the `_soap` run name in
`train_poisson`.

## 6. Software architecture

| Module | Change | Milestone |
| --- | --- | --- |
| `training/config.rs` | `OptimizerConfig::AdamW`; `TrainingConfig.lr_schedule`, an `Option` whose `None` is today's cosine (old configs load unchanged) and whose step variant halves every k epochs | O1 |
| `training/trainer.rs` | the AdamW arm's construction and the step schedule; the Adam and GN branches untouched | O1 |
| `models/fno/mod.rs` | an activation option in `FNOConfig` (`Option`, `None` = ReLU, so saved configs load and every output is unchanged), GELU for O1 | O1 |
| `training/step.rs` | a squared relative-L² option for the Adam path's loss (PETScML's eq. 6), off by default | O1 |
| `examples/train/burgers.rs`, `examples/train/darcy.rs` | `OPTIMIZER=adamw|gauss-newton`, `WEIGHT_DECAY`, `GN_*` as in `train_poisson`; `BURGERS_S` (subsample rate); `costs.json` (passes, time); unset, every output as today | O1 |
| `training/config.rs` | `OptimizerConfig::Lbfgs`, `OptimizerConfig::Soap` | O2, O3 |
| `training/lbfgs.rs` (new) | `train_epoch_lbfgs`, the closure over Φ | O2 |
| `training/trainer.rs` | the new variants' construction and dispatch; Adam and GN branches untouched | O2, O3 |
| `optim/soap/` (new) | `SoapConfig`, `Soap` | O3 |
| `runs/` | the L-BFGS checkpoint section; passes for the new arms | O2 |
| `examples/train/poisson.rs` | `OPTIMIZER=lbfgs|soap`, the new literals | O2, O3 |
| `examples/predict/poisson_matrix.rs` | the new arms in `--by-optimizer` | O4 |
| `Cargo.toml` | Burn's `linalg` feature | O3 |
| `optim/gauss_newton/` | a step over several model replicas, each with a shard of the step's chunks (Section 14.2); `step_chunked` unchanged | O6 |
| `training/gn.rs`, `training/config.rs`, `training/trainer.rs` | Gauss–Newton's epoch over Phase 9 T2's replicas; Gauss–Newton out of `one_device_only` | O6 |
| `training/lbfgs.rs` | the closure over the replicas, if D18 is taken | O6 |
| `examples/train/common/` and the five training examples (`burgers`, `darcy`, `poisson`, `poisson3d`, `navier_stokes`) | `TRAIN_DEVICES` read once in `common` (today `train_poisson`'s only; every `common` item is used by all five), so `train_navier_stokes` takes it | O6 |

## 7. Cost and memory model (initial estimates)

- **SOAP (A):** factors and bases 0.3 MB for all spectral tensors; per step about 880·N flops
  per spectral tensor (four projections plus the factor updates; not measured), about
  2·10⁹ in all, small beside the FNO's forward and backward. Expected per-step time close to
  Adam's at batch 20, which is overhead-bound (Phase 10: 58 passes per second on the fork;
  about 17 on Burn 0.23, CO0.1, amended at the O0 gate); O3 measures it. Measured (CO3.3,
  amended at the O3 gate, 2026-12-09): about 1.8× Adam's time per step at batch 20 (10.77 s
  against 5.97 s an epoch of 50 steps), so about 54 % of Adam's steps at equal time (13,450
  against 25,000); peak memory as Adam's (985–1,130 MiB).
- **L-BFGS (full batch):** 2 × 100 history vectors of 9.5 MB = 1.9 GB at the default
  history; the full-batch forward and backward at N = 1,000 below Phase 10's full-batch GN
  peak (12,619–17,195 MiB); Phase 10's full-batch GN ran about 0.26 s per pass of 1,000 samples (5,413 s for 20,614
  passes), so about 0.5 s per closure evaluation, about 1,700 at the equal-time budget.
  Measured (CO2.2, amended at the O2 gate, 2026-12-09): about 0.6 s per closure evaluation
  and about 4,900 evaluations at B = 2,952 s for D5's cell (history 10, `max_iter` 20),
  peak 17,187 MiB (16.8 GiB); +2.1 GiB at history 100.
- **The matrix (O4):** four arms × five seeds at B = 2,952 s, and × three seeds at 5,400 s
  (D2): about 16 h and 18 h of A100 time, half that on the VM's two A100s. With weight decay
  as a factor (D13), twice that: about 33 h and 36 h, about 69 GPU-h in all, about 1.5×
  the 46 h estimated at Phase 10's 900 s (amended at the O0 gate, 2026-12-09).
- **O1 (Burgers):** measured in CO1.3: T = 1,198.9 s (A1's 500 epochs); 50 runs (seven
  cells at equal time on five seeds, five cells at 6T on three), about 40.5 GPU-h. The model
  has 549,569 parameters (a quarter of the 2D FNO's) on 128 points. Darcy (CO1.4): 25 runs,
  21–104 GPU-h until its memory probe gives T (amended at the O1 gate, 2026-12-09).
- **O6 (across GPUs):** per device, about a one-device run's peak (each device holds its
  chunks' graphs one at a time and, by D17, a whole copy of the training split), so two
  devices halve a step's time at best and do not lower its memory. Measurements (CO6.3):
  about 10 GPU-h on Navier–Stokes at an ideal 2× (steps 0–3 on one device, about 18,100 s as
  in replication CP4.4b's seed 42, then on two; about 12 GPU-h at 1.5×), under 1 GPU-h on
  Poisson (four short runs of 20 steps, about 26 s a step at s = 64, with the data's load
  and the kernels' tuning); CO6.4 under 1 GPU-h.

## 8. Risks

- **R1, L-BFGS in f32 stalls** near convergence (the curvature pairs lose precision); seen
  in second-order PINN work. Report where it stalls; f64 is out of scope. Not seen at the
  equal-time budget (CO2.2, seed 42: no stall in any cell, Φ still falling at B; O2 gate).
- **R2, the full batch does not fit** with the history at large `history_size`; fall back to
  accumulation (D4). Did not occur: the full batch fits one A100 at history 100 (19,334 MiB;
  CO2.2, O2 gate).
- **R3, SOAP's QR on the device is wrong or slow** on some backend (the repo has met GPU
  kernel bugs before: `upstream/`); fall back to the host (D9). Occurred as slow: Burn's
  device `qr` is correct but 18–23× slower than a host QR on metal and 95–240× on cuda
  (CO3.1), so the host is used on every backend. Unforeseen: Burn's host `svd` failed to
  converge on rank-deficient first factors with zero rows (CO3.3's first pilot), so the first
  basis is a host f64 cyclic Jacobi eigendecomposition (D9 amended 2026-12-02; O3 gate).
- **R4, unequal tuning** favours whichever arm was tuned most; the tuning budget is fixed
  and stated (Section 3).
- **R5, the equal-time result stays unsettled** at five seeds; report it as such, with the
  spread. On cuda, two Gauss–Newton runs of one seed diverge after the first step (CO0.1,
  seed 43), so each budget's runs are independent draws, not one trajectory read twice,
  and Adam's run-to-run spread is unmeasured: five seeds at equal time absorb it, three at
  5,400 s may not (O0 gate, 2026-12-09).
- **R6, 3D cost:** O5 waits on the 3D objective's baseline (CL4.2) and its memory (D4 there).
- **R7, the reference is not reproduced** (A1 outside D10's band): f32 against their f64, a
  different data split or schedule length, or a GELU or squared-loss option not matching
  theirs. Check the split, the parameter count and the
  epoch count; report the gap; the 2 × 2 stays internally comparable.
- **R8, f32 limits Gauss–Newton** where PETScML's f64 did not, so G0 falls short of their
  TR-GN for reasons of precision, not of the method. If G0 stalls, a flex f64 run of G0 on
  seed 42 tells the two apart, provided flex's f64 FFT is correct on Burn 0.23 (not checked;
  on the old fork its f64 rfft used f32 twiddles).
- **R9, host-bound (O6):** Phase 9 T3 measured Adam data-parallel on two A100s at 0.44× one
  device (s = 64) and 0.61× (s = 128), because the training thread drove the two replicas
  in turn, each issuing ~1,500 kernel launches a step (two launching threads, overlapping
  14.8 %). D16's thread per device answers that cause; it does not
  remove the host's ~23 µs a launch, so Poisson's products (a Φ forward at batch 200 in
  0.0465 s, CO0.2) may stay host-bound and gain little. Navier–Stokes, at about 181 s a pass,
  should not be. CO6.3 measures both; an nsys trace if Navier–Stokes stays below 1.5×.
- **R10, the serial part (O6):** CG's own work (21 % of a GN200-D step at cap 50, CO0.2),
  λ and backtracking's choice stay on the first device, so Poisson's speed-up is at most
  about 1.6–1.7× even if everything else halves (CO0.2's shares at cap 50; at cap 150 not
  measured); on Navier–Stokes CG's work is small beside a pass.
- **R11, threads and Burn (O6):** the new step needs `M: Send`, `P: Sync` (one `&P` shared
  by the threads) and `P::Batch: Send`, on the new function only (`step_chunked`'s signature
  unchanged); cubecl's per-device streams and autotune must hold under concurrent issue; and
  Burn's autodiff keeps one process-wide graph lock (`burn-autodiff`'s `runtime/graph.rs`,
  `static STATE: Mutex<…>`), taken by every tracked operation and on backward, so the
  threads' tracked forwards and backwards (each product's VJP half; the finite-difference
  JVPs run without autodiff) contend for it and a thread per device may not halve Poisson's
  host time (R9). CO6.1 measures the threaded host time on flex, CO6.3 on cuda. Burn 0.23's
  own DDP strategy (`burn-train`, `learner/supervised/strategies/ddp/`) runs one thread per
  device, which suggests they do; CO6.1 shows it on flex, and CO6.2b's two-device step 0 on
  cuda. If not, D16's fallback is the training thread in turn.

## 9. Validation

- **SOAP:** with every basis fixed at the identity, it equals Adam with the same moments to
  f32 round-off; a quadratic with a known Kronecker-structured Hessian; tensors of rank 1 to
  5; the refresh against a host f64 eigendecomposition; the state's record round trip and a
  resumed run bit for bit equal to an uninterrupted one; small fixtures from the reference
  implementation (Python, outside CI, as in the library objective).
- **L-BFGS:** the trainer integration on a small least-squares problem (it converges, the
  passes add up, resume is exact); Burn's own tests cover the algorithm.
- **O1:** the Burgers model's parameter count is 549,569; `FnoResidual` on a rank-3 batch
  gives ½‖r‖² = (1/2B) Σ eᵢ², half the mean squared relative error, as its 2D test does; the AdamW arm
  with weight decay 0 equals Adam with weight decay 0 under the same schedule to f32
  round-off; the GELU and squared-loss options off reproduce today's outputs bit for bit; the step schedule halves at the stated epochs; a Gauss–Newton Burgers smoke run
  on flex and its resume.
- **O6:** on flex, two replicas naming one device, each holding one chunk, against
  `step_chunked` on those two chunks: g, J v, every CG iterate and the Hutchinson diagonal
  bit for bit (the J_dᵀ sum taken in `vjp_chunks`' order); Φ, ρ, λ's next value and the
  adjoint error within f32 (Φ is summed per device, then on the host, where `step_chunked`
  takes one device sum); more chunks than replicas within f32, the Hutchinson diagonal
  and the adjoint check included; a two-replica run and its resume; on cuda, a two-device
  first step's Φ and step within f32 of one device's (only the first: R5).
- **Constraint 1:** the existing suite unedited, `train_burgers` and `train_darcy` with no
  new variable set bit for bit equal before and after, the Adam replay check of Phase 10 T3, and an
  Adam and a Gauss–Newton run on flex bit for bit equal before and after each change.

## 10. Phased plan

Milestones O0–O5, each ending at a gate (`docs/optimisers/gates/O<n>.md`). The tasks, their
*Done when* and *Needs* are in `docs/optimisers/roadmap.md`.

```mermaid
flowchart LR
  O0["O0 re-baseline on Burn 0.23"] --> O4
  O0 --> O2
  O0 --> O3
  O1["O1 Burgers replication, Darcy"] -.->|D14| O4
  O2["O2 L-BFGS"] --> O4["O4 2D comparison"]
  O3["O3 SOAP"] --> O4
  O4 --> O5["O5 3D arms"]
  L4["3D L4 (CL4.2)"] --> O5
  M03["library CM0.3"] --> O1
  M03 --> O2
  M03 -->|CO3.3| O3
  O1 -.->|CO1.1 before CO2.1| O2
  O0 --> O6["O6 second-order across GPUs"]
  O2 --> O6
  O4 -.->|VM shared, no runs at once| O6
```

CO0.1, CO0.2 and CO3.1 can start at once (code on the Mac; the runs and CO3.1's cuda check
on the VM); CO3.2 follows CO3.1; the pilots CO2.2 and CO3.3 need CO0.1's equal-time budget.
O1 needs nothing from O0 and can run beside it, but its code (CO1.1, CO1.2) touches
`training/`, as CO2.1 does, so both wait for the library objective's CM0.3 (the generic
trainer) and run one after the other, never at once: CO1.1 first, then CO2.1; CO3.3, which
adds the SOAP arm to `training/`, also waits for CM0.3 and runs apart from them. O5 also
needs the 3D objective's Poisson baseline. O6 (draft 0.3) needs D15–D17 and the code of
O0–O2, nothing of O4 or O5: its code (CO6.1 on the Mac) can start at once, its `training/`
task (CO6.2a) waits for no other open PR on `training/`, and its runs (CO6.3) need the VM's
two GPUs free together, so not while CO4.1's or replication CP4.4b's runs hold either.

## 11. Alternatives considered

- **Muon** (in Burn 0.23, a per-parameter `Optimizer`): cheap to add, but a first-order
  orthogonalised update, not curvature-aware in the sense compared here; an optional arm if
  O4's results call for it.
- **Shampoo:** SOAP's parent, with the same factors (as moving averages in SOAP) and a
  matrix root instead of Adam in the basis; SOAP adds one hyperparameter (f) over AdamW and
  degrades more slowly than Shampoo as f grows.
- **K-FAC:** curvature from layer activations and gradients; needs per-layer hooks that the
  FNO's spectral layers do not have in Burn.
- **Mini-batch L-BFGS:** out of scope (Section 1.3).
- **SOAP's `merge_dims`:** 14.5× to 256× the tensor's memory for our shapes (Section 5.2).
- **Replicating with PETScML's own code** (Python, JAX and PETSc): it would reproduce their
  solver exactly, but the 2 × 2 would then compare two code bases; and constraint 1 keeps
  Python outside the crate. Their solver, in Rust, is a non-goal (Section 1.3).
- **Replicating their 2D Navier–Stokes FNO case** instead of, or as well as, Burgers: a
  6.6 M-parameter 3D-convolution FNO on a time series, far costlier per run; Burgers is the
  case with their headline gap.

## 12. Decisions needed

| ID | Decision | Recommendation |
| --- | --- | --- |
| D0 | This proposal as the plan of record | draft 0.2, after the author's review |
| D1 | The reference Gauss–Newton arm | GN200-D at μ = 0; the CG cap (50 or 150) chosen from O0's seed-42 runs at both budgets |
| D2 | Seeds and budgets | seeds 42–46 at equal time (O0's Adam mean), 42–44 at 5,400 s; every arm at both (amended 2026-11-25) |
| D3 | L-BFGS's objective and weight decay | Φ at μ = 0, Gauss–Newton's objective |
| D4 | L-BFGS's batch | full batch, one batch of 1,000; accumulation over batches of 20 if memory requires |
| D5 | L-BFGS's settings | strong Wolfe, lr 1; history and `max_iter` from the pilot |
| D6 | SOAP's hyperparameters | lr 1e-3 cosine, weight decay 1e-4, β (0.95, 0.95), f = 10; pilot lr ∈ {1e-3, 3e-3}, f ∈ {10, 50} |
| D7 | Pass accounting for the new arms | one forward and one backward per SOAP step and per L-BFGS closure evaluation; SOAP's preconditioner work as time |
| D8 | SOAP's handling of the spectral tensors | A, one factor per dimension; re and im separate; biases on Adam |
| D9 | Where SOAP's linear algebra runs | `linalg` enabled; first basis by host `svd`, refreshes by device `qr` if O3's first task passes, else host |
| D10 | O1's fidelity to PETScML | their data, model (GELU, an `FNOConfig` option added in CO1.1), loss (eq. 6: a squared-loss option for the Adam path, added in CO1.1), metric and reference recipe (Section 3.1); f32 on cuda, not their f64; our Levenberg–Marquardt Gauss–Newton, not their trust region; reproduced if A1's mean over seeds 42–46 is within a factor 2 of 0.0014 |
| D11 | O1's Adam arms | AdamW (decoupled), lr 1e-3 halved every 100 epochs, batch 20, 500 epochs, ε 1e-8, at weight decay 1e-4 (A1) and 0 (A0); at the long budget the epochs and the halving period scaled by 6; our Adam (coupled L2, cosine) at 0 and 1e-4 as two more cells (recommended: they separate coupled from decoupled decay) |
| D12 | O1's Gauss–Newton arm | full batch (1,000), CG cap 100 (PETScML's), Phase 10's damping and backtracking, the Hutchinson diagonal (Phase 10's `-D`, fixed here so that O1 does not wait for D1), μ = 0 (G0) and 1e-4 (G1); and G0-200, G0 at batch 200 (Phase 10's GN200-D batch); seeds 42–46 at equal time and 42–44 at the long budget (D2), as Section 3.1 |
| D13 | Weight decay as a factor in O4 | every arm at weight decay 0 and 1e-4: L-BFGS with ½μ‖θ‖² in its closure (D3 becomes μ ∈ {0, 1e-4}), SOAP with decoupled decay at 0 and 1e-4 (D6's 1e-4 plus 0), Adam and Gauss–Newton at both; doubles O4's cost (Section 7) |
| D14 | Burgers in O4 | the four arms of O4 also on O1's Burgers setting, at the equal-time budget only, seeds 42–46; PETScML ran L-BFGS there too (30 history vectors, Armijo backtracking), so L-BFGS's Burgers cell is a comparison point, a replication point only if that cell uses their settings |
| D15 | O6, second-order optimisers across GPUs (draft 0.3) | a milestone of its own, independent of O4 and O5, not under O4: a faster arm would move O4's equal-time comparison, which is measured on one A100 (Section 3); draft 0.3 as the plan of O6; signed off 2026-12-21 (the author), as recommended |
| D16 | How O6 drives the devices | one host thread per device for each step's products (Phase 9 T3's finding; Burn's own DDP); fallback the training thread in turn, as Phase 9 T2; signed off 2026-12-21 (the author), as recommended |
| D17 | What crosses devices in O6 | parameter-sized vectors only (v, the J_dᵀ sums, θ); residual-length vectors stay on their device; CG, λ, the warm start, the preconditioner's diagonal and the state on the first device; every device a whole copy of the training split (Phase 9 T2's replicas); signed off 2026-12-21 (the author), as recommended |
| D18 | L-BFGS and SOAP in O6 | L-BFGS's closure across devices (CO6.4) if CO6.3's two-device Poisson step at s = 64 is at least 1.2× faster than one device's; SOAP out of scope (Section 14.6); signed off 2026-12-21 (the author), as recommended |
| D19 | O6's measurements | Section 14.4: Navier–Stokes at replication CP4.4b's Gauss–Newton setting, steps 0–3, one device and two at one commit; Poisson GN200-D (D1) at s = 64 and 128, 20 steps each way; speed-up per step and peak memory per process; no O6 number in O4's or O5's comparison; signed off 2026-12-21 (the author), as recommended |

## 13. References

- Vyas, N. et al. (2024). SOAP: Improving and stabilizing Shampoo using Adam. arXiv
  2409.11321. Reference code: github.com/nikhilvyas/SOAP (@a1e5535).
- Gupta, V., Koren, T., Singer, Y. (2018). Shampoo: Preconditioned stochastic tensor
  optimization. arXiv 1802.09568.
- Khodakarami, S. et al. (2026). Spectral bias in physics-informed and operator learning: Analysis and mitigation guidelines.
  arXiv 2602.19265 (SOAP on DeepONet, DeepOKAN, FNO and CNO; its Appendix D on second-order
  methods for neural operators).
- Liu, D. C., Nocedal, J. (1989). On the limited memory BFGS method for large scale
  optimization. Mathematical Programming 45; Burn's `burn-optim/src/optim/lbfgs.rs`.
- Zampini, S., Zerbinati, U., Turkiyyah, G., Keyes, D. (2024). PETScML: Second-order solvers
  for training regression problems in Scientific Machine Learning. PASC '24,
  DOI 10.1145/3659914.3659931; arXiv 2403.12188 (§4, §4.1.1: the Burgers setting O1
  replicates).
- Li, Z. et al. (2021). Fourier neural operator for parametric partial differential
  equations. ICLR 2021, arXiv 2010.08895 (the Burgers and Darcy data and `fourier_1d.py`).
- Zhang, G., Wang, C., Xu, B., Grosse, R. (2019). Three mechanisms of weight decay
  regularization. ICLR 2019, arXiv 1810.12281 (weight decay and K-FAC's damping; the
  contrast for D13).
- Lu, L. et al. (2022). A comprehensive and fair comparison of two neural operators (with
  practical extensions) based on FAIR data. CMAME 393 (PETScML's [44]; their s = 128 Burgers
  setting).
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization. ICLR 2019,
  arXiv 1711.05101 (AdamW).
- The 2D design §13.17 and `docs/poisson2d/phase10/` (Gauss–Newton, the protocol, the
  results); `docs/optimisers/references.md` (the reading notes).

## 14. Second-order optimisers across GPUs (O6, draft 0.3)

The author's request of 2026-12-21. Gauss–Newton's batch products across the VM's two A100s
(80 GB PCIe, topology `NODE`, no NVLink; Phase 9 T3), then L-BFGS's closure if D18 is
taken.

### 14.1 Today, and where it would pay

- **One device only.** `TrainingConfig::one_device_only` names Gauss–Newton, L-BFGS and SOAP
  (and the squared loss, incremental training and mixed precision) as one-device options;
  `replicas` and `run_loop` panic with that reason if devices are given, and the trainer's
  second-order branch with replicas is `unreachable!`. Phase 9 T2's data-parallel path
  (`training/data_parallel.rs`, `TRAIN_DEVICES` in `train_poisson`) runs only a
  `ModuleOptimizer`'s step: each batch split into one shard per replica, the gradients summed
  with Burn's `Tensor::all_reduce`, the same update on every replica.
- **Navier–Stokes, the bottleneck.** Replication CP4.4b's Gauss–Newton run, seed 42
  (`runs/2d_ns_adamw_gauss_newton_seeds/navier_stokes_fno_gn_1797688107`, 6,558,377
  parameters): the full batch of 1,000 in chunks of 50 (replication D7, CP4.4a), 14 steps in
  92,392 s of training, a step 3,462–11,565 s (`gn_steps.csv`'s `wall_time_s`), about 181 s
  a pass as that file counts them (506 forward and backward passes in the steps' 91,641 s),
  peak 60,474 MiB for the process. A chunk's pass runs for seconds on the GPU, far above the
  host's time to launch it: two devices should come near half a step's time.
- **2D Poisson.** GN200-D (D1) at s = 64: 15.3 s a step at cap 50 and 25.8 s at cap 150; at
  cap 50 the JVPs take 41 % of a step and the VJPs 40 %, CG's own work 21 % (CO0.2). Halving
  everything but CG's own work gives at most about 1.6–1.7× (R10), and a Φ forward at batch
  200 takes 0.0465 s, near Phase 9 T3's host-bound regime (R9). Full-batch L-BFGS: about
  0.6 s a closure evaluation over the 1,000 samples, peak 17,187 MiB (CO2.2).

### 14.2 The design

1. **Shards of chunks.** With D devices, the trainer (CO6.2a) splits the step's batch into D
   contiguous shards in device order (`data_parallel::shard`'s rule), and each shard into
   chunks of `chunk_size` (CP4.4a) in order; the optimiser (CO6.1) takes one chunk list per
   replica, already split, as `optim/gauss_newton/` imports nothing from `training/`:
   Navier–Stokes' 1,000 at chunk 50 on two devices is ten chunks each, the same chunks as on
   one device. Each device holds a replica of the model and its copy of the training split
   (Phase 9 T2's `replicas`; D17), and slices its shard from its own copy of the batch.
   Gauss–Newton reuses `Replica` and `replicas`, not `Peers` (whose `new` takes a
   `ModuleOptimizer`).
2. **Products per device.** Device d computes its chunks' r_d, J_d v and J_dᵀ u_d. The
   curvature product is Σ_d J_dᵀ(J_d v) + (λ + μ) v, so J_d v never leaves device d: its
   VJP consumes it there. Φ's pieces ½‖r_d‖² and the adjoint check's ⟨u_d, J_d v⟩ come to
   the host as scalars. The finite-difference step ε (from ‖θ‖ and ‖v‖) is computed once
   and used by every device. The Hutchinson probes z are drawn on the host at the full
   residual length from the step's seed, as `hutchinson_chunks` does, each device taking its
   range at its residual offset: the same probes as one device. Σ_d J_dᵀ z_d is summed on the
   first device and only then squared; squaring each device's part would drop the cross
   terms. Φ is summed per device and then on the host, so it rounds differently from one
   device's single sum (Section 9's tolerance).
3. **What crosses (D17).** Only parameter-sized vectors: v to every device for each product,
   the J_dᵀ(·) summed onto the first device (a transfer and an add in device order, which fixes
   the summation order; NCCL's `Tensor::all_reduce` keeps its own), v and θ sent by
   transfers or Burn's `Tensor::broadcast`; θ + p to every device for each backtracking
   trial and θ after an accepted step. On Navier–Stokes one such vector is 6,558,377 f32,
   about 26 MB, against a product's three forwards and a backward of seconds each.
4. **One device keeps the optimiser.** CG (its vectors, Martens' stop, the Ritz values),
   λ, backtracking's choice, the warm start, the preconditioner's diagonal and
   `GaussNewtonState` live on the first device, so checkpoints, `gn_steps.csv` and the pass
   counts are as on one device (a pass over every chunk of every device is one pass).
5. **One thread per device (D16).** Each product's per-device work runs on a host thread of
   its own (scoped threads, or workers kept for the run: CO6.1's choice), so the devices'
   launches overlap. Phase 9 T3 found the serial issue of two replicas the cause of its
   0.44×, and Burn 0.23's `burn-train` DDP strategy spawns one thread per device.
6. **Where the code goes.** `optim/gauss_newton/` gains a step over replicas and shards,
   still generic over any Burn `Module` and importing nothing from `models/` or
   `training/`; with one replica it is `step_chunked`, called unchanged. `training/gn.rs`
   runs it over Phase 9 T2's replicas; plain Gauss–Newton leaves `one_device_only`, the
   Hybrid arm (`adam_epochs`) does not (its Adam epochs would take Phase 9 T2's path, out of
   scope), L-BFGS until CO6.4, SOAP for good. The per-epoch metrics forward
   (`chunked_metrics`) and the test evaluation stay on the first device: serial work outside
   the step, which `wall_time_s` does not count, so CO6.3 reports the epoch's time as well.
   `TRAIN_DEVICES` moves into `examples/train/common/`, so every training example reads it
   (data-parallel Adam becomes possible in `train_burgers`, `train_darcy` and
   `train_poisson3d` too, unset meaning one device as today).

### 14.3 L-BFGS (D18)

Burn's `LBFGS::step(lr, module, closure)` asks the closure (`FnMut(M) -> (f64,
GradientsParams)`) for the loss and gradients of one module. Across devices, the closure
runs each device's shard of the 1,000 forward and backward on its replica (one thread each),
sums the gradients across the devices (as Phase 9 T2's `sum_across`) for the first device's
module and the losses on the host, adds ½μ‖θ‖² once, and L-BFGS's state stays on the first
device; each evaluation first sends the trial θ it is given to every replica. It reuses all
of CO6.2a's machinery, so it is cheap once that lands, and its work per device (a full-batch
forward and backward of 1,000) is larger than GN200-D's products (200). Taken if CO6.3 finds
Poisson's two-device Gauss–Newton step at least 1.2× faster (D18).

### 14.4 Measurements (CO6.3, D19)

- **Navier–Stokes:** CP4.4b's Gauss–Newton setting (seed 42, the full batch in chunks of
  50, the example's literals), one device and `TRAIN_DEVICES=0,1` at one commit, each
  stopped after step 3 (step 0 carries the Hutchinson probes, the adjoint check and the
  kernels' tuning; steps 1–3 the plain cost). Reported per step: `wall_time_s`, passes,
  seconds per pass, the speed-up per step and per epoch (the metrics forward included), and
  peak memory per process on each GPU (`nvidia-smi --query-compute-apps` polled through the
  run, its maximum kept, CO1.3's way); step 0's Φ after on two devices
  against one device's (equal up to summation order; R5 makes later steps independent
  draws). CP4.4b's own run gives a third one-device reference.
- **2D Poisson:** GN200-D at D1's cap 150, seed 42, at s = 64 and s = 128 (Phase 9 T3's
  scaling rose from 0.44× to 0.61× with the load), 20 steps on one device and on two;
  the median step time over steps 1–19, the speed-up and peak memory.
- **Against:** Phase 9 T3's Adam data-parallel 0.44× and 0.61×. An nsys trace of one
  two-device Navier–Stokes step if its speed-up is below 1.5× (R9).
- **What it is not:** an optimiser result. No O6 number enters O4's or O5's comparison,
  whose equal time is one A100's (Section 3), as Phase 9's results enter no conclusion of
  Phases 5–7. Whether replication's later Navier–Stokes runs use two devices is that
  objective's decision. Darcy's Gauss–Newton (optimisers CO1.4, #195's draft: a warm step
  500–670 s) would gain the same way; O6 does not measure it.

### 14.5 Constraint 1

One-device outputs stay bit for bit identical: the one-device step is `step_chunked`, not
a one-replica instance of the new code; `tests/fno_bit_identity.rs`'s dumps `cmp`-equal to
`main`'s; with `TRAIN_DEVICES` unset, every example's configs byte for byte and run names
as `main`'s; replication CP4.4b's one-device runs unaffected.

### 14.6 Out of scope

- **SOAP across GPUs.** SOAP rides Adam's mini-batch path at Adam's batch of 20 (CO3.3),
  Phase 9 T3's host-bound case, and its basis refresh runs on the host in f64 (D9). Across
  GPUs it would be Phase 9 T2's path with SOAP's state on every replica, expected to lose as
  Adam did (0.44×) until that path is itself threaded; revisit only if a threaded
  data-parallel Adam is ever measured faster than one device.
- More than two GPUs or several nodes (the VM has two); model parallelism; CG's vectors
  split across devices (26 MB each, nothing to gain); the Hybrid arm's Adam epochs across
  devices (Phase 9 T2's path, unmeasured here); bucketed all-reduces (Phase 9 T3, finding
  3); any comparison at equal GPU-hours.

## Appendix A. Revision history

- **Draft 0.1 (2026-11-24).** First draft: scope (L-BFGS and SOAP against Adam and
  Gauss–Newton, 2D then 3D, the author's choice of 2026-11-24), protocol, SOAP's tensor
  handling from the reading notes, milestones O0–O4, decisions D0–D9.
- **Draft 0.2 (2026-11-24).** The Burgers replication of Zampini et al. 2024 (PETScML) and
  the Darcy extension as a new milestone O1 (Section 3.1); the former O1–O4 renumbered
  O2–O5 and their tasks CO1.x–CO4.x renumbered CO2.x–CO5.x (no task had started); weight
  decay as a factor in the 2D comparison proposed (D13) and Burgers in it (D14); decisions
  D10–D14; risks R7–R8. The author's request of 2026-11-24.
- **Draft 0.2, corrections (2026-11-24).** After an independent check against PETScML
  (arXiv 2403.12188), the code and Burn 0.23: their Gauss–Newton's lack of a regulariser
  stated as not stated, not as none; the s = 128 split attributed to Lu et al. 2022 and
  n_train = 1,000 added to CO1.1; Li et al.'s Adam (coupled) and 500 epochs cited from the
  paper; ε justified by Optax; PETScML's best-so-far, single-run metric recorded; Phase 10's
  best result and seed stated; Burn's step schedule reused; D14's L-BFGS cell a comparison
  point; CM0.3 added to CO3.3's Needs.
- **D2 amended (2026-11-25).** Three seeds (42–44) instead of five at the 5,400 s budget, for
  every arm (O0, O1's Burgers cells, O4); five stay at the equal-time budget. Section 3,
  Section 3.1's budgets and Section 7's costs updated (O4's long budget 30 h → 18 h).
- **Draft 0.2, O0 gate corrections (2026-12-09).** Estimates only, the plan unchanged
  (`docs/optimisers/gates/O0.md`, Q2, signed off by the author): Section 7's O4 matrix at
  CO0.1's B = 2,952 s (about 69 GPU-h with D13, was 46 h); Adam's passes per second on Burn
  0.23 (about 17, Phase 10's 58 on the fork); R5, same-seed Gauss–Newton runs on cuda as
  independent draws.
- **Draft 0.2, O1 gate corrections (2026-12-09).** Outcomes and estimates, the plan
  unchanged (`docs/optimisers/gates/O1.md`, Q2–Q3, signed off by the author): Section 3.1's
  outcome (the gap the optimiser's, about 5×, not an order of magnitude); its budgets
  (G1 and C1 not run at 6T, 2026-12-02); its Darcy paragraph (batch 200 if the full batch
  does not fit; CO1.4 outside O1's gate); Section 7's O1 line (about 40.5 GPU-h measured).
- **Draft 0.2, O2 gate corrections (2026-12-09).** Estimates and outcomes, the plan
  unchanged (`docs/optimisers/gates/O2.md`, Q2, signed off by the author): Section 7's
  L-BFGS line (about 0.6 s per closure evaluation, about 4,900 at B, peak 16.8 GiB); R1 (no
  stall at B); R2 (the full batch fits).
- **Draft 0.2, O3 gate corrections (2026-12-09).** Estimates and outcomes, the plan
  unchanged (`docs/optimisers/gates/O3.md`, Q2, signed off by the author): Section 7's SOAP
  line (about 1.8× Adam's time per step, about 54 % of Adam's steps at equal time); R3
  (device QR slow, so host; Burn's `svd` failed on rank-deficient factors, so Jacobi);
  Section 5.4's D9 as taken.
- **Draft 0.3 (2026-12-21).** O6, second-order optimisers across GPUs (Section 14), the
  author's request of 2026-12-21: Gauss–Newton's batch products over the VM's two A100s on
  replication CP4.4a's chunks, a thread per device, parameter-sized vectors the only
  traffic, CG on the first device; L-BFGS's closure if D18 is taken; SOAP out of scope.
  The multi-GPU non-goal (Section 1.3) narrowed to SOAP and several nodes; Sections 1.2, 6,
  7, 9 and 10; risks R9–R11; decisions D15–D19, open. Draft 0.2 stays the plan of record
  (D0) for O0–O5.
- **D15–D19 signed off (2026-12-21).** The author, as recommended: O6 a milestone of its
  own (D15), a host thread per device (D16), parameter-sized vectors the only traffic with
  CG and the state on the first device (D17), L-BFGS by CO6.3's 1.2× rule and SOAP out of
  scope (D18), Section 14.4's measurements (D19); draft 0.3 the plan of record for O6.
