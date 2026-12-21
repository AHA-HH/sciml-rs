# A hierarchical inverse fitted from labels to precondition the residual loss (side track): design proposal

Draft 0.6, 2026-12-21 (**reopened by the author**: the main form is now a fitted map as a
metric on the data loss, Section 15; D10 (i) reversed; D11–D19 signed off the same day, D17
changed from the recommendation; Appendix A). Draft 0.3,
2026-12-16, closed the track at F0 with a negative result for the residual form (Section 14).
Draft 0.1, 2026-12-11, was signed off by the author 2026-12-14 as the plan of record: D0, D1,
D4 and D7 as recommended, D9 changed (Section 12). D4's route and D10 signed off 2026-12-16;
D2, D3, D5 and D6 moot with the residual form, D8 open for F2's budget and seeds. No
convention changes. It is the side track to `docs/design/ntk-preconditioning.md`, the main
line, and reuses that proposal's hierarchical-matrix code (its CK0.2). The idea, the
author's of 2026-12-11: assume the map from the training forcings to the solutions has a
hierarchical-matrix structure (HODLR, HSS, H²), fit that matrix from a few labelled pairs,
and use it to precondition a PDE residual loss, so a few labels plus many unlabelled
forcings train the FNO. Section 12 lists the decisions the proposal needs from the author.

> `docs/CONVENTIONS.md` takes precedence over this document. Nothing here changes a
> convention.

Recommendation (draft 0.4, the metric form) in one paragraph: on the map itself the data loss
is already optimally conditioned on the output side, so a metric built from the fitted map can
help only by flattening the network's tangent kernel's output-side decay (its spectral bias).
On the FNO that decay goes like a power 2–3 of the inverse Laplacian on the Adam run, and more
steeply on the Gauss–Newton runs (Phase 10 T6), so the metric to test is ‖Ĝ⁻¹e‖² (power 2) or
higher, more than the literal Ĝ⁻¹ (power 1). It is block diagonal and the same for every
sample, the structure the NTK objective's CK0.3 found limited, so measure that first: F0b, on
the Mac with no trainer code, compares the exact, fitted, span-only and label-covariance
metrics against the data loss and the NTK objective's sine-diagonal C1 on CK0.3's kernels
(Section 15).

Recommendation (draft 0.1, the residual form, closed at F0) in one paragraph: on a linear
elliptic problem the data map is linear,
u = G f with G the discrete Green's operator, and inverses of elliptic operators are known to
have accurate hierarchical approximations, so the structural assumption is sound for 2D
Poisson. What is open is whether G can be *learned from the training data* (fixed, global,
band-limited forcings, not the designed probes the classical constructions use) well enough
to precondition the residual, and whether that buys label efficiency. Start on the Mac with
no trainer code (F0): fit G from 25, 100 and 250 labels, measure its accuracy on and off the
forcings' span against the exact inverse, and the condition number of the preconditioned
residual. If F0's gate passes, add the loss (F1) and compare against supervised training on
Phase 7's label-efficiency curve (F2). It runs beside the main line when the main line does
not need the Mac or the GPUs.

## 1. Purpose, scope and non-goals

### 1.1 Purpose

Test whether a hierarchical inverse fitted from n_ℓ labelled pairs preconditions a PDE
residual loss well enough that n_ℓ labels plus the residual over all training forcings
reach the accuracy of supervised training with several times the labels.

Hypotheses (each tested at a gate, Section 10). These are the residual form's: HB1 failed at F0,
and HB2 and HB3 are withdrawn with that form (2026-12-21). The metric form's are HM1–HM3
(Section 15.7).

- **HB1.** A HODLR fit of G from n_ℓ ≤ 250 labelled pairs, completed off the forcings' span
  by a cheap diagonal (Jacobi) tail, makes κ(P L) at least 100× smaller than the raw
  residual's κ(L), at n = 129.
- **HB2.** Training on n_ℓ labels plus the preconditioned residual over all 1,000 training
  forcings reaches the fine-grid error (error 4) that supervised training reaches with at
  least 4 × n_ℓ labels (Phase 7's curve, Section 3).
- **HB3.** Preconditioning the residual helps Gauss–Newton more than Adam: fewer CG
  iterations per step and a shorter slow start.

### 1.2 In scope

From draft 0.4: F0b (the metric study, Mac) and F1–F3 as redefined in Section 15.8. The list
below is the residual form's.

- **F0, feasibility (Mac):** the fitting routines (`hmatrix::fit`) and the fitting study.
- **F1, the residual loss:** the loss with labelled data, its Gauss–Newton residual, the
  data wiring.
- **F2, the experiment (VM)** and its results.
- **F3 (optional):** a successor proposal for the case this track is for: an operator whose
  action is cheap and whose inverse has no fast solver (rough or variable coefficients,
  irregular geometry).

### 1.3 Non-goals

- The main line's output-space Gauss–Newton solve.
- 3D, Navier–Stokes, other neural operators, stochastic second-order methods.
- The hierarchical matrix as an *architecture* (a learned H-matrix layer, as MNN-H): it
  changes the model, and constraint 1 keeps the FNO as it is.
- Reproducing Wen et al.'s multigrid preconditioner (Section 2.2): on Chebyshev collocation
  the exact inverse is cheap, so the oracle arm replaces it.
- The fitted G as a linear branch or warm start (option A of 2026-12-11): not chosen; F0's
  fit makes it a cheap later task if wanted.

### 1.4 Guiding principle

**Constraint 1:** every existing output stays bit for bit identical. The new loss is a new
`TrainLoss` variant; the fitting code extends the main line's new `hmatrix/` module.

## 2. Background

### 2.1 Why the data loss is already preconditioned

With L the discrete operator, f the forcing, u = L⁻¹f the label and û the model's output,
‖L⁻¹(Lû − f)‖ = ‖û − u‖: the supervised loss is the residual loss preconditioned by the exact
inverse. The raw residual ‖Lû − f‖ is ill-conditioned (κ(L) grows like s² for uniform finite
differences, n⁴ for Chebyshev collocation; Phase 10 T6 measured 1,608 at s = 64 for the
former), and the squared loss squares it. A preconditioner P ≈ L⁻¹ sits between the two: it
needs no label for the forcings it is applied to. This track asks whether P can be *fitted
from a few labels*, so the residual loss needs only L's action.

On Poisson the exact inverse is cheap (`CollocationSolver`, fast diagonalisation), so Poisson
is the testbed on which a fitted P can be measured against the exact one; F3's operators are
the case the track is for.

### 2.2 Prior work (each to be checked in the main line's CK0.1)

- **Preconditioned residual losses for neural operators.** Wen, Mishra and Zeinhofer,
  "Preconditioned Physics-Informed Neural Operator Training" (arXiv 2609.36216, 2026-09-28):
  a residual loss preconditioned by one multigrid V-cycle (P ≈ A⁻¹), FNO on Poisson and
  Allen–Cahn, GAOT on Stokes; label-free training matches supervised; **Adam only**. Yang, Lu
  and Mou (arXiv 2609.32797, NeurIPS 2026): residual losses for an FNO's sensitivities,
  preconditioned by a DST inverse Laplacian; Adam only. This track differs in fitting P from
  labels, in the Gauss–Newton arm, and in the Chebyshev setting.
- **Preconditioning in physics-informed training.** De Ryck, Bonnet, Mishra and de Bézenac
  (arXiv 2310.05801); "Preconditioning for Physics-Informed Neural Networks" (arXiv
  2402.00531).
- **Hierarchical inverses and learning them.** Inverses of elliptic operators have H-matrix
  approximations (Bebendorf and Hackbusch 2003). Boullé and Townsend (2022–2023) learn
  elliptic Green's functions from random forcings on a hierarchical partition, with error
  bounds. Fan, Feliu-Fabà, Lin, Ying and Zepeda-Núñez (2019, MNN-H) use the structure as a
  network architecture (a non-goal here).

## 3. Constraints from the existing code

- **The baseline** (Phase 5, Phase 10, optimisers O0): stage 3 (n = 129, K = 64), s = 64,
  p = 0, modes [12, 12], width 32, 4 layers, 2,368,001 parameters; batch 20, Adam 1e-3 with
  weight decay 1e-4, cosine to 1e-5. On Burn 0.23 at the equal-time budget B = 2,952 s on one
  A100: Adam error 4 1.029e-2 [9.637e-3–1.105e-2] and Gauss–Newton GN200-D 6.341e-3
  [4.48e-3–1.008e-2], seeds 42–46 (`docs/optimisers/progress.md`, O0).
- **Label efficiency, Phase 7** (Adam, Burn fork, error 4, mean of 9 runs; 3 at N = 1,000):

  | N | 25 | 50 | 100 | 250 | 500 | 1,000 |
  | --- | --- | --- | --- | --- | --- | --- |
  | error 4 | 2.34e-1 | 1.50e-1 | 7.62e-2 | 3.62e-2 | 1.97e-2 | 1.06e-2 |

  HB2's comparison; F2 reruns the n_ℓ rows it needs on Burn 0.23.
- **Data:** `SubsetConfig` gives nested, seeded training subsets (the labelled sets);
  `load_poisson_cheb_field` reads a split's raw f or u on the CGL grid; `chebyshev/transfer`
  has T_cu and T_uc (uniform ↔ CGL); the forcings are sine series truncated at K = 64 per
  axis, so they span at most K² = 4,096 dimensions of the 127² = 16,129 interior nodes.
- **Solvers and operators** (behind `datagen`): `CollocationSolver` (the exact inverse, fast
  diagonalisation), `diff2_matrix`, `MatrixDiff` with Chebyshev matrices; ungated:
  `losses::equation_losses` (`PoissonEqnLoss`, `poisson_boundary_loss`), `clencurt` and
  `cc_rel_l2_error` (Clenshaw–Curtis norms).
- **Training:** `TrainingConfig::loss` is a `TrainLoss` (`RelL2`, `SquaredRelL2`); new losses
  are new variants. Gauss–Newton runs any residual through `LeastSquares`.
- **The main line's `hmatrix/`** (its CK0.2): cluster tree, HODLR format, apply, solve. This
  track adds `fit`.

## 4. The loss

For a training forcing f_j, the model output û_j on the learning grid (s = 64) is moved to
the CGL grid by T_uc (the same path as error 4), giving ũ_j. On the interior nodes,
ρ_j = L_h ũ_j − f_j, with L_h the Chebyshev collocation Laplacian; on the boundary, ũ_j|∂Ω
should vanish. With a labelled set 𝓛 (n_ℓ samples) and the unlabelled pool 𝓤 (the other
training forcings):

  Φ = Σ_{j∈𝓛} ‖û_j − u_j‖²/‖u_j‖² + α Σ_{j∈𝓛∪𝓤} ‖P ρ_j‖²/‖P f_j‖² + β Σ_j ‖ũ_j|∂Ω‖²/‖P f_j‖²,

norms Clenshaw–Curtis weighted (D2). With P = L_h⁻¹ the second term is exactly the CGL
relative error of ũ_j, so the oracle arm is supervised training on every forcing: F1's
identity test. Each term is a residual, so Φ = ½‖r‖² for a stacked r, and Gauss–Newton runs
it through `LeastSquares` unchanged.

Training: Adam at the baseline's settings and batch 20, each batch drawing labelled and
unlabelled forcings in proportion (D6); Gauss–Newton at GN200-D's settings on the stacked
residual; the Hybrid arm (Adam epochs, then Gauss–Newton) for the best preconditioner only.
In 2D P is applied as a dense matrix on the device inside the graph (at n = 129, 16,129² f32
numbers, 1.0 GB; a batch of 20 costs 10 GFLOP a product, negligible beside the FNO): the
HODLR form is how P is learned, not how it is applied (`shortcut: dense apply, 2D only`).

## 5. The preconditioner

### 5.1 Arms (D3)

| Arm | P | Needs | Role |
| --- | --- | --- | --- |
| P0 | I | L's action | the raw residual (PINO-style); expected to fail |
| P1 | L_h⁻¹, exact | a fast solver | oracle: supervised on all forcings |
| P3a | HODLR fit of G from 𝓛 | n_ℓ labels | the idea as stated |
| P3b | P3a on the forcings' span, Jacobi (diag L_h)⁻¹ off it | n_ℓ labels, diag(L) | the idea with a tail (Section 5.2) |
| P4 | Jacobi alone | diag(L) | the cheapest always-available preconditioner |
| — | no residual term | n_ℓ labels | supervised on 𝓛 only (Phase 7's row) |

An optional P2 (the exact inverse on a coarser grid, n = 33, with transfers) stands in for a
realistic approximate known-operator inverse if F0 asks for one.

### 5.2 Fitting G, and what the data cannot say

G is fitted on the interior CGL nodes (127² = 16,129 at n = 129) by minimising
Σ_{j∈𝓛} ‖G f_j − u_j‖² plus a ridge term, in HODLR form: a cluster tree of the nodes by
alternate bisection along x and y, dense leaves of about 64 nodes, off-diagonal blocks of
rank k. Two routes are compared in F0 (D4): **fit then compress** (the minimum-norm dense
fit, then a truncated SVD per block) and **fit in structure** (alternating least squares
over the blocks' factors).

Two limits shape the arms. First, counting: the HODLR form at k = 20 has about 6 million
numbers (16,129 × 64 in the leaves, 2 × 20 × 16,129 × 8 levels off the diagonal), and each
label gives 16,129 equations, so about 400 labels are needed by counting. That count is
necessary, not sufficient: a block is determined only by as many independent inputs as it has
columns, about 8,000 for the coarsest blocks at n = 129 and 2,000 at n = 65. The forcings span
at most K² sine directions (4,096 and 1,024), so no number of these labels determines the
root's blocks, and 250 labels can determine only blocks of at most 250 columns; on the rest the
ridge term decides. Counting pairs overstates what is determined on the fine blocks too: the
forcings are smooth, so on a cluster of 64 nodes 250 labels excite 17 directions above 1e-2 of
the largest (n = 129).

Second, span: the forcings span at most 4,096 sine directions, and n_ℓ labels span n_ℓ of them;
the data say nothing about G on the rest.
The residual ρ of an imperfect model is not band-limited (its high-frequency content is
exactly where L is worst conditioned), so a preconditioner wrong there fails where it
matters. The dense minimum-norm fit is zero off the labels' span, but the fit-then-compress
route is not, since compressing each block moves it; the fit-in-structure route extrapolates by
its low ranks; P3b replaces it off the span by Jacobi. F0 measures all three against the exact
inverse, on and off the span (HB1).

A preconditioner needs little accuracy (relative 1e-1 to 1e-2), so the ranks it needs are
far below an accurate solver's; that is the case for fitting a structured inverse at all.

## 6. Software architecture

- `hmatrix::fit` (behind `datagen`, in the main line's module): Section 5.2's two routes;
  tests beside it.
- `losses/preconditioned_residual.rs`: Section 4's loss for any P given as a dense device
  matrix; `TrainLoss::PreconditionedResidual(PreconditionedResidualConfig)` (α, β, the
  preconditioner's file, n_ℓ, the unlabelled pool) in `training/config.rs`; a
  `PreconditionedResidual` implementing `LeastSquares` in `training/`.
- Examples: `fit_study` (F0's tables, Mac, `datagen`); `train_poisson`'s
  `LOSS=preconditioned-residual`, `PRECONDITIONER=p0|p1|p3a|p3b|p4`, `N_LABELLED`; run names
  `_pres_<arm>_L<n_ℓ>`.

## 7. Cost (initial estimates)

| Item | Estimate |
| --- | --- |
| F0 | dense fits at n = 65 (3,969² f64, 126 MB) and n = 129 (2.1 GB); κ by host Lanczos; Mac, hours |
| F2 | 3 n_ℓ × 4 arms (labels only, P0, the gate's P3, P4) × 2 optimisers × 3 seeds, plus P1: about 80 runs × 0.82 h (B) ≈ 65 GPU-h, two A100s about 1.5 days |
| Device memory | P dense, 1.0 GB |

## 8. Risks

1. **The data cannot see the high modes.** The fit is blind off the forcings' span, where
   the residual's preconditioning matters most. P3b's Jacobi tail is the mitigation; if F0
   finds the tail does all the work, HB1 fails, and the track reduces to "Jacobi plus
   labels".
2. **Circularity.** Where L is assembled, building the hierarchical inverse from L (H-LU) is
   the classical route and more accurate than a fit from data; this track's claim is limited
   to what labels add, and F3's operators are where neither a fast solver nor a good H-LU is
   at hand.
3. **The boundary penalty** (β) adds its own conditioning; D5.
4. **Prior art.** Wen et al. cover label-free preconditioned FNO training with Adam; a
   Gauss–Newton follow-up from that group is plausible.
5. **Focus.** It is the side track: it uses the Mac and the GPUs only when the main line
   does not (D9).

## 9. Validation

- **`fit`:** recovers a planted HODLR G from enough synthetic pairs, and its error grows as
  pairs are removed.
- **The loss:** with P = L_h⁻¹ the residual term equals the CC relative error of ũ on the CGL
  grid to 1e-12 in f64 (Section 4's identity); the `LeastSquares` residual's ½‖r‖² equals the
  loss to 1e-5 in f32, and its adjoint error is as small as `GridResidual`'s.
- **Constraint 1:** the FNO bit-identity dumps, the default `TrainLoss` unchanged, every
  existing test passing unedited.

## 10. Phased plan

Milestones F0–F3, tasks `CF<m>.<n>` (D0). Each task's plan is written when it starts. From
draft 0.4 the plan from F0b on is Section 15.8; the F1–F3 below are the residual form's, never
started, withdrawn 2026-12-21.

- **F0, feasibility (Mac; needs the main line's CK0.2).**
  - CF0.1 `hmatrix::fit`, with Section 9's test.
  - CF0.2 The fitting study: fit G from n_ℓ ∈ {25, 100, 250} labels at n = 65 and 129, both
    routes; accuracy on and off the forcings' span against L_h⁻¹; κ(P L_h) for P0, P3a,
    P3b, P4 (host Lanczos).
  - **Gate:** go on if HB1 holds for P3a or P3b at n_ℓ ≤ 250.
- **F1, the residual loss.** CF1.1 the loss and the identity test; CF1.2 the data wiring
  (labelled subset, unlabelled pool) and the Adam arm; CF1.3 the Gauss–Newton residual.
- **F2, the experiment (VM)** and `docs/fitted-residual/results.md`: HB2, HB3.
- **F3 (optional)** a successor proposal for a variable-coefficient elliptic problem.

## 11. Alternatives considered

- **Build the hierarchical inverse from L (H-LU).** Section 8, risk 2.
- **A dense ridge fit only.** Possible in 2D (2.1 GB at n = 129) and F0's first route; it is
  blind off the span and does not extend to 3D.
- **Option A (warm start or linear branch).** Targets the stall directly and reuses F0's fit;
  not chosen on 2026-12-11.

## 12. Decisions needed

D0, D1, D4 and D7 signed off by the author 2026-12-14, as recommended; D9 signed off the same
day with a change (its row); D4's route and D10 signed off 2026-12-16;
D2, D3, D5 and D6 are moot with the residual form (withdrawn 2026-12-21); D8 stays open for
the metric form's F2 budget and seeds. D10 (i) reversed by the author 2026-12-21;
the metric form's D11–D19 are signed off 2026-12-21 (the author): D11–D16, D18 and D19 as
recommended, D17 changed (designed probes an F0b arm from the start; its row). The roadmap's table
(`docs/fitted-residual/roadmap.md`) records each when it is taken, and D10, the new decision
D9's change calls for.

| # | Decision | Recommendation |
| --- | --- | --- |
| D0 | The objective's name, folder and IDs | "Fitted residual preconditioner", `docs/fitted-residual/`, milestones F0–F3, tasks `CF<m>.<n>` |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64; F0 also at n = 65 |
| D2 | Residual grid and norm | CGL interior through T_uc, Clenshaw–Curtis weighted (the error metrics' path) |
| D3 | Arms | P0, P1, P3a, P3b, P4 and labels only; P2 only if F0 asks |
| D4 | Fitting route | both in F0; the gate picks one |
| D5 | Boundary | a penalty β, relative, not a hard constraint (which would change the model) |
| D6 | Label budgets and batches | n_ℓ ∈ {25, 100, 250} (Phase 7's nested subsets), the unlabelled pool the rest of the 1,000; batches drawn in proportion |
| D7 | Code | `fit` in the main line's `hmatrix/`, host f64, behind `datagen`; dense device apply in 2D |
| D8 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HB1–HB3 as written |
| D9 | Priority | after the main line: F0 when the main line's K0 is done, F2 on GPUs the main line is not using. Changed 2026-12-14 (the author): F0 (CF0.1, CF0.2) runs right after the main line's CK0.2 (the HODLR core), not after all of K0; the track pauses after F0: F1 needs a new decision (D10), taken after F0's gate and the main line's CK0.3, on where a data-fitted map is used (the residual loss as drafted, or as a metric on the data loss) |
| D11 | Milestone and IDs from the reopening | F0b, tasks CF0.3 and CF0.4 (F0's numbering continued, no letter suffixes); F1–F3 redefined by Section 15.8, reusing the IDs of the residual form's never-started tasks |
| D12 | The metric's form and power | M_α = (ĜĜᵀ)^(−α/2) in physical units on the learning grid, scaled to 1 on the lowest sine mode, per-sample relative by ‖u_j‖² (the data loss's); F0b measures α ∈ {1/2, 1, 3/2, 2, 3}; training takes α = 2 first (solves only, `LeastSquares` unchanged), α = 1 only with a symmetric fit |
| D13 | Where M enters | V1, M in the loss (the author's definition) in F1–F2; V2 (M in Gauss–Newton's matrix only) an extra F2 arm only if V1 raises error 4 |
| D14 | Off the labels' span | the span Q at a relative singular-value tolerance τ, swept over {1e-2, 1e-4, 1e-6} in CF0.3 and chosen so that τ^(−α) does not exceed the exact metric's largest eigenvalue (a smaller τ weights near-noise directions inside the span, CF0.2's failure again); Mspan with a constant tail c continuing the on-span spectrum, and the control c = 1; Mfit damped, (ĜĜᵀ + δI)^(−α/2), with its own extrapolation and δ set from the on-span spectrum; CF0.2's Jacobi tail a control |
| D15 | Where to linearise | Poisson: one fixed fit from all training pairs, before training, no refresh; nonlinear maps: the best linear fit, fixed; refitting α from K only if F0b finds the best α differs between runs |
| D16 | F0b's bars | HM1 (a)–(c) and HM2 as in Section 15.7: against M0, C1, Mpod, Mspan and the exact map, at λ = 1e-5 and 1e-8, on all three runs, with Section 15.7's shift convention; M scaled to 1 on the lowest sine mode |
| D17 | Sampling arms | `fit_then_compress` on each run's training pairs in CF0.3, beside the bar arms Mpod and Mspan; designed probes (`peel` on solver-labelled forcings) and the symmetric fit in CF0.4, only if CF0.3's gate asks (Section 15.8). Cost of making designed probes an F0b arm now (Mprobe in CF0.3): `peel` takes 2(k + p)·levels + leaf products, with leaves of 64 and 4 levels at s = 32, 6 at s = 64 (CK0.3's counts: 192 and 256 at k = p = 8); at CF0.2's rank 20 with oversampling 10, 304 at s = 32 and 424 at s = 64. Each product is one solver-labelled forcing (a random forcing moved to the CGL grid by T_uc, one `CollocationSolver` solve at n = 129, back by T_cu), the same solves of which CF0.3 already makes 4,096 for the dense G at s = 64; given that G the products are G Ω, so the added Mac time is minutes, not hours (an estimate, not measured). The labels are extra to the training set; on Poisson a probe costs what a training label costs. The code is the real cost: `peel` is symmetric-only, so in CF0.3 it runs on (G + Gᵀ)/2, its error bounded by G's measured asymmetry, with nothing added to `src/`; a nonsymmetric `peel` (products with G and Gᵀ, about twice the count) or Levitt and Martinsson's HSS construction (about 3k products with each, 120 at k = 20, but no HSS format in `hmatrix/`) is new `src/` code, a task of its own (D18). Either way the arm then tests the construction, not a fit from data.. Decided 2026-12-21 (the author), changed: designed probes an F0b arm from the start, by the existing `peel` on (G + Gᵀ)/2 (§15.1, §15.6) |
| D18 | Shared code | F0b adds nothing to `src/`; CF0.4's symmetric fit and nonsymmetric `peel` go in `hmatrix/` (the NTK objective's module), the latter shared with its C5 if C5 needs it; a HODLR Cholesky or shifted solve planned by whichever task needs it first, with the owner |
| D19 | Testbed and priority (D1 and D9 for the metric form) | the learning grid, s = 32 and 64, CK0.3's three runs and four samples plus a new one-epoch Adam run (stage 3, s = 64, seed 42); F0b on the Mac now, beside the NTK objective's reopening (the measurements are counts, not timings, so the two need not take turns); F2 on the VM at the author's go |

## 13. References

- S. Wen, S. Mishra, M. Zeinhofer, Preconditioned physics-informed neural operator training,
  arXiv 2609.36216 (2026).
- X. Yang, L. Lu, S. Mou, Derivative-informed training of neural operators on-the-fly via
  sketched tangent consistency, arXiv 2609.32797 (NeurIPS 2026).
- T. De Ryck, F. Bonnet, S. Mishra, E. de Bézenac, An operator preconditioning perspective on
  training in physics-informed machine learning, arXiv 2310.05801.
- Preconditioning for physics-informed neural networks, arXiv 2402.00531.
- M. Bebendorf, W. Hackbusch, Existence of H-matrix approximants to the inverse FE-matrix of
  elliptic operators with L∞-coefficients, Numer. Math. (2003).
- N. Boullé, A. Townsend, Learning elliptic partial differential equations with randomized
  linear algebra, Found. Comput. Math. (2023).
- Y. Fan, L. Lin, L. Ying, L. Zepeda-Núñez, A multiscale neural network based on hierarchical
  matrices, Multiscale Model. Simul. (2019).
- J. Levitt, P.-G. Martinsson, Linear-complexity black-box randomized compression of
  rank-structured matrices, SIAM J. Sci. Comput. 46(3), A1747–A1763 (2024), arXiv:2205.02990
  (HSS only; verified in the NTK objective's CK0.1, A11).
- L. Lin, J. Lu, L. Ying, Fast construction of hierarchical matrix representation from
  matrix–vector multiplication, J. Comput. Phys. 230(10), 4071–4087 (2011): the peeling
  algorithm (verified in CK0.1, A9).
- Internal: `docs/design/ntk-preconditioning.md` (the main line), `docs/preconditioning/results/CK0.3.md`, `docs/poisson2d/phase7/results.md`,
  `docs/poisson2d/phase10/conditioning.md`, `docs/optimisers/progress.md` (O0).

The references from memory (all but the two arXiv 2026 papers and the internal ones) are
unverified until the main line's CK0.1.

## 14. Closing note (2026-12-16; the reopening of 2026-12-21 is Section 15)

The author closed the track at F0 on 2026-12-16, with a negative result: HB1 fails
(`docs/fitted-residual/results/CF0.2.md`, gate report `docs/fitted-residual/gates/F0.md`). At
n = 129 with 250 labels the fit alone (P3a) is singular, and with its Jacobi tail (P3b) κ(P L)
is 1.2e7 at best, against 5.2e6 for the raw residual and 8.5e3 for Jacobi alone. With the tail
off the labels' own span κ is 3.2e3, which the same labels reach without a hierarchical matrix:
Section 8's risk 1, "Jacobi plus labels". The format is not at fault: the exact inverse at rank
20 gives κ = 4.3. F1–F3 do not start, and HB2 and HB3 are untested. Not studied, so not ruled
out: designed probes (the classical construction from the operator), a symmetric fit, and a
fitted map as a metric on the data loss (D10). The shared `hmatrix/`, with `fit`, stays.

## 15. The metric form (reopened 2026-12-21)

### 15.1 What the author decided

The author, 2026-12-21:

- The track reopens. D10 (i), "not pursued", is reversed: the main form to study is a
  **fitted map as a change of metric on the data loss**. Assume an unknown linear map L with
  L x̂ = ŷ from the training inputs to the labels. Sample it as a hierarchical (block
  low-rank) matrix from the data pairs, with linear-complexity sampling methods where they
  apply. Invert it fast (log-linear). Use the inverse, or a function of it, as the metric M of
  the data loss ‖N(x̂) − ŷ‖²: a variable metric in gradient descent (the step −η Jᵀ M e) and in
  Gauss–Newton (the matrix JᵀMJ), not a different loss.
- This section answers four questions before any task is planned: what such a metric does to
  the data loss's conditioning; where to linearise; how the form deals with CF0.2's singular
  fits; and what becomes of the items F0 left "not studied, so not ruled out".
- F0b runs on the Mac with no trainer code. It measures whether the metric form helps, and
  F1–F3 follow from it. The shared `hmatrix/` (`fit.rs`) stays the code base.
- Designed probes and a symmetric fit stay as candidate arms. D10 (ii) stands as a finding:
  fixed smooth labels do not stand in for designed probes.
- D17, the author, 2026-12-21: designed probes are an F0b arm from the start, built by the
  existing symmetric `peel` on (G + Gᵀ)/2 with no change to `src/`, G's measured asymmetry
  reported as its error bound. A nonsymmetric `peel` or an HSS construction is a later task of
  its own (D18). The symmetric fit stays a candidate arm (CF0.4).

The residual form of Sections 4–5 (the preconditioned PDE residual) stays closed: HB1 failed.
HB2 and HB3 are withdrawn with it, and so are its F1–F3 (Section 10, never started).

Notation. Everything here is on the learning grid (s × s points, N_s = s² outputs per sample),
in physical units: e_j = N_θ(f_j) − u_j is the decoded error on sample j, J is the Jacobian of
the outputs with respect to θ, K = JJᵀ is the empirical neural tangent kernel (the NTK
objective's matrix) and G is the map f → u on this grid. Poisson's G is T_cu L_h⁻¹ T_uc, up to
the transfers' error.

### 15.2 The answer in short

1. **For the map itself, the data loss is already optimal on the output side.** Section 2.1
   says so for the residual. Section 15.3 (b) shows it for training too: with any model that
   is linear in its input, an output metric M multiplies the condition number by κ(M). So
   M = I is best, and M ≈ L makes it worse by κ(L).
2. **An output metric helps only through the network's tangent kernel.** Both gradient
   descent and the Gauss–Newton solve see M^{1/2} K M^{1/2}. A metric built from the map helps
   exactly as far as a power of L models K's output-side spectrum, the network's spectral bias.
3. **On the FNO the power is 2 or more, not 1.** Phase 10 T6 found K's sine diagonal ordered
   as the modes are (log correlation 0.91–0.95). On the Adam run it falls like (1/μ_kl)^p with
   p ≈ 2.1–3.4, and on the Gauss–Newton runs more steeply at the low modes (about 5 at (1, 2))
   (`docs/poisson2d/phase10/conditioning.md`). Its off-diagonal part was not measured. A metric
   M_α with sine eigenvalues μ_kl^α leaves μ_kl^(α−p). The literal "inverse as metric" (α = 1)
   removes one power. The form ‖Ĝ⁻¹ e‖² (α = 2) removes most of it on the Adam run and needs
   only solves; α = 3 matches its steepest cells. The best α may depend on the run, so F0b
   measures it.
4. **So the arm is defined on the NTK side.** M_α is a θ-independent model of K's output
   factor, derived from labels, and must be judged against the NTK objective's
   sine-diagonal C1, which measures that factor. It is block diagonal and the same for every
   sample, as C1 is. CK0.3 found such preconditioners limited by the cross-sample blocks
   (`docs/preconditioning/results/CK0.3.md`, finding 4): on the 4-sample matrix at s = 32, with
   its shift Bλ, C1 took more CG iterations than no preconditioner at λ = 1e-2 and 1e-5 on all
   three runs. On a single sample's block it did save iterations at λ = 1e-5. That is this
   form's main risk, and F0b measures it first (Section 15.8).
5. **The input side is beyond any metric built from L alone.** The other factor of the
   conditioning, the forcings' covariance (Section 15.3 (b)), enters K across samples, not
   across output modes, and only a change of the inputs reaches it. That changes what the model
   learns (Section 1.3's non-goals keep the model as it is), so it is not an arm here. The data
   distribution does reach the output side through the labels' covariance: T6 found K's decay of
   the order of u's POD spectrum. That gives a metric that needs no map at all, Mpod, the
   cheapest data-only alternative (Section 15.7).

### 15.3 What a metric does to the conditioning

Let Φ_M = ½ Σ_j e_jᵀ M e_j, with M symmetric positive definite.

**(a) The gradient step.** Linearised, the step −η Jᵀ M e changes the outputs by
Δe = −η K M e. In M's norm the error converges at rates set by the spectrum of
M^{1/2} K M^{1/2}. With M = I this is K's own spectrum: the error's high sine modes converge
(μ_kl)^p times more slowly than the lowest. A metric diagonal in the sine basis with
eigenvalues μ_kl^α leaves μ_kl^(α−p). The decay is gone at α = p and reversed beyond it,
where the low modes become the slow ones.

**(b) A model linear in its input (the control).** For N(x) = A x the Hessian of Φ_M with
respect to A is (Σ_j x_j x_jᵀ) ⊗ M, so κ = κ(X Xᵀ) · κ(M). The output factor is best at
M = I, and κ(M) ≥ 1 only adds to it. The input factor, the forcings' covariance (a decaying
GRF spectrum), is beyond any M. An FNO's kernel differs from this model by its output-side
decay, the spectral bias T6 measured, and only that decay gives an output metric something to
correct.

**(c) Gauss–Newton.** The damped step solves (JᵀMJ + μI) δ = −JᵀM e. In the dual form this
is δ = −Jᵀ M^{1/2} (M^{1/2} K M^{1/2} + μI)⁻¹ M^{1/2} e. Three consequences follow:

- If J has full row rank and μ → 0, the exact step zeroes the linearised error whatever M is.
  This is dimensionally possible for a batch of B = 20 at s = 64 (81,920 outputs against
  2,368,001 parameters), though K's small eigenvalues (T6) make numerical full rank doubtful.
  M then changes only the damped and truncated step. Over the full batch of N = 1,000
  (4,096,000 outputs) J cannot have full row rank, and M changes the step itself.
- M^{1/2} K M^{1/2} + μI = M^{1/2} (K + μ M⁻¹) M^{1/2}. In V1 (below) M is therefore not a
  preconditioner of the data loss's damped system K + μI but a change of system: its damping
  μ M⁻¹ is smaller on the high modes once M is scaled to 1 on the lowest. A lower CG count can
  come from a different step, not from better conditioning. F0b keeps the two apart
  (Section 15.7): M as a preconditioner of the same system, M^{1/2} (K + μI) M^{1/2}, and V1's
  changed system judged by the quality of its step as well as its count.
- As a preconditioner of K + μI, and on Poisson with a Dirichlet square where L^α is close to
  diagonal in the sine basis, M_α is structurally C1 with the measured diagonal d̂ replaced by
  the power law μ_kl^(−α).

**(d) Is it a different loss?** Φ_M has the data loss's minimisers only where the model
interpolates, with e_j = 0 on every sample. Otherwise it weights the high modes more (α > 0),
and runs are judged on error 4, an L² error. There are two variants (D13):

- **V1** puts M in the loss, as the author defined it: gradient descent and Gauss–Newton on
  Φ_M.
- **V2** puts M in Gauss–Newton's matrix only: the step −(JᵀMJ + μI)⁻¹ Jᵀ e, a
  parameter-space variable metric that keeps the data loss's stationary points.

V1 and V2 share their CG matrix and differ in the right-hand side; F0b's step quality separates
them on the linearised model, and F2 in training.

### 15.4 The metric's form

On normalised data the map is linear too. The normalisers are pointwise affine (CONVENTIONS
§10), and because they are fitted on the same split, the offset vanishes up to the transfers'
error: mean(u) = G mean(f). So ŷ = D_y⁻¹ G D_x x̂, where D_x and D_y are the diagonal scales. This
linear part is not symmetric, so "its inverse as a metric" needs a symmetric form. The error e
lives in G's output space, so the family, in physical units on the learning grid, is:

  M_α = (ĜĜᵀ)^(−α/2), scaled to 1 on the lowest sine mode,

where α = 0 is the data loss. The scaling makes M boost the higher modes only, so damping
values stay comparable across arms (D16). Two members need no matrix function:

- **α = 2:** M = (ĜĜᵀ)⁻¹ = Ĝ⁻ᵀĜ⁻¹, so eᵀMe = ‖Ĝ⁻¹ e‖², one solve per sample. Its factor
  R = Ĝ⁻¹ (M = RᵀR) gives Gauss–Newton's residual R e, so `LeastSquares` runs it unchanged.
  On the labelled pairs Ĝ⁻¹ u_j ≈ f_j, to the fit's residual and only with a damped or tailed
  inverse (Ĝ is singular), so the term is about ‖Ĝ⁻¹ N(f_j) − f_j‖²: the residual loss with a
  fitted forward operator, applied to the model's error rather than in place of labels.
- **α = 1:** eᵀĜ⁻¹e when Ĝ is symmetric positive definite, that is, with the symmetric fit
  (Section 15.6). Gauss–Newton's residual form needs a factor of Ĝ⁻¹ as well, which
  `hmatrix/` does not have.

F0b measures α ∈ {1/2, 1, 3/2, 2, 3} with dense matrix functions. Training takes α = 2 first
(D12). The per-sample relative form divides by ‖u_j‖², as the data loss does, so F0b's
kernels (which carry 1/‖u_i‖ already) and training weight the samples alike.

### 15.5 Where to linearise (D15)

- **Poisson.** The map is linear (Section 15.4), so a fixed Ĝ is fitted once, before
  training, from the run's training pairs. Nothing needs refreshing: the map belongs to the
  data, not to θ. The few-labels setting of the residual form does not apply either, since
  the data loss has every label (n_ℓ = N).
- **Refreshing as training goes** applies only to a metric built from θ-dependent
  quantities, that is, to the NTK. That is the NTK objective's refresh (its D4, every T
  steps), the setting of preconditioners for parameter-dependent problems (reuse while CG's
  count holds, rebuild when it grows). One hybrid stays in reach: the metric's structure from
  the data, its power α refitted from K's sine diagonal by a few Hutchinson probes (C1's
  construction). It is a candidate only if F0b finds the best α differs between runs. T6's
  Adam and Gauss–Newton runs differ in their low modes, for example 4.6e-2 against 8.2e-3 at
  (1, 2).
- **A nonlinear map later** (Darcy a → u, Burgers, CM2.5's nonlinear Poisson) has no single
  L. The recommended choice is the best linear fit Ĝ = U F⁺, fixed: a metric needs only the
  right spectrum and positive definiteness, not an accurate model of the map, which is why
  the form may survive nonlinearity at all. Piecewise fits over input clusters come next if
  that fails. Local Jacobians of the data map would need derivative data, which pairs do not
  give.

### 15.6 Singular fits, the span, sampling and inversion

**What CF0.2's failure means here.** CF0.2 found every fitted map singular to working
precision and the fit no better than zero off the labels' span (error 1.0 compressed; 21–41
times G's norm in structure at ρ = 1e-4). In the residual form, P stood in for L_h⁻¹ on a
residual that L amplifies by up to κ(L), and an unbounded error there gave κ(P L) = 1.2e7. In
the metric form M weights the data loss's own error, whose metric is I, so the harm a wrong
tail can do is bounded by the tail's own weight, which D14 sets.

**The span and the tail (D14).** Q is an orthonormal basis of the labels' output span,
truncated at a relative singular-value tolerance τ: the smooth labels' numerical rank is far
below their number (CF0.2 item 4: 41 directions above 1e-4 on a cluster from 250 labels), and
F0b reports it at s = 32 and 64. Three forms are compared:

- **Span and constant tail:** M = Q M_span Qᵀ + c (I − QQᵀ), with c continuing the on-span
  spectrum so that M does not jump at the span's edge. Because M is scaled to 1 on the lowest
  mode, c is large; the control c = 1 is the data loss off the span.
- **Damping:** (ĜĜᵀ + δI)^(−α/2), with Ĝ's own extrapolation off the span. A small δ puts weight
  δ^(−α/2) on exactly the directions the data say nothing about, which is CF0.2's failure
  again, so δ is set from the on-span spectrum (D14).
- **CF0.2's Jacobi tail** needs L's diagonal, so it is no longer data-only; a control.

**No structure is the bar.** On the labels' span the metric is determined by the pairs alone:
there Ĝ⁻¹ = F U⁺, which is CF0.2's "no structure, U F⁺" control. With N = 1,000 labels this is
rank ≤ 1,000 on 4,096 points at s = 64, about eight million numbers as two factors, so 2D
needs no hierarchical matrix to store or apply it. The hierarchical fit adds two things: its
own extrapolation off the span, which CF0.2 found poor, and cost where the span is large (3D,
more labels). So the fitted arm keeps that extrapolation (damping, not the span projection;
the span-and-tail form is applied to Mspan), and Mspan is a bar it must clear (the lesson of
F0's gate report, Section 7).

**Sampling.**

- **From the training pairs:** `fit_then_compress` (D4) on the learning grid's cluster tree.
  No method with guarantees fits a hierarchical matrix from fixed smooth pairs (the NTK
  objective's CK0.1, Question (ii); D10 (ii)).
- **Designed probes (an F0b arm, D17):** choose the forcings, label them with the solver (on
  Poisson `CollocationSolver`; in general, the cost of making labels), and build Ĝ by
  `peel`. That takes 2(k + p)·levels + leaf-size products (CK0.2's count), a few hundred at
  s = 64. This is the classical construction and the case the linear-complexity randomized
  methods are for (Levitt and Martinsson compress an HSS matrix from about 3k products with A
  and 3k with Aᵀ, so they need the adjoint too; NTK CK0.1, A11). `peel` assumes a symmetric
  matrix. G on the learning grid is symmetric only up to the transfers (F0b measures it;
  CF0.2 measured L_h⁻¹'s at 6.2e-6 at n = 129 and 3.9e-5 at n = 65, Clenshaw–Curtis weighted on
  the CGL interior), so a nonsymmetric peel would need products with Gᵀ too: the adjoint
  solve. In F0b (D17) the existing `peel` runs on (G + Gᵀ)/2, 304 products at s = 32 and 424 at
  s = 64 (rank 20, oversampling 10), and ‖G − Gᵀ‖/2 is reported as the bound on what that
  costs. A nonsymmetric `peel` or Levitt and Martinsson's HSS construction is a later task of
  its own, planned only if that bound limits the arm.
- **Symmetric fit (candidate arm):** a fit constrained to Ĝ = Ĝᵀ, which α = 1 needs. CF0.2
  bounds what symmetry adds for a dense matrix: the undetermined part falls from 0.11 to
  0.095 at 250 labels. With all 1,000 labels, F0b measures it again.

**Inversion.** `Hodlr::solve` (recursive Woodbury) is log-linear in N at fixed rank, and α = 2
and α = 1 each need one solve per sample per step. F0b, F1 and F2 use dense matrices in 2D, as
in Section 4 (`shortcut: dense apply, 2D only`: at s = 64, 4,096² f32 numbers, 67 MB), so the
fast inverse is not on their path. CF0.3 checks it once: a `Hodlr::solve` of the fitted Ĝ with
a shift added to its leaves, that is (Ĝ + δI)⁻¹, not the arm's (ĜĜᵀ + δI)^(−α/2), against the
dense (Ĝ + δI)⁻¹, in accuracy and time at s = 64, with Ĝ's smallest |eigenvalue| (Ĝ + δI stays
near-singular where Ĝ has eigenvalues near −δ). If the arm passes the gate, F1 decides between
‖(Ĝ + δI)⁻¹ e‖², the form the fast path computes, and the dense form.
The first task to depend on it is the first beyond 2D's dense apply (3D, or F3 if Darcy's
grid asks).

### 15.7 Arms and hypotheses

| Arm | M | Needs | Role |
| --- | --- | --- | --- |
| M0 | I, the data loss (α = 0) | – | baseline |
| Mex_α | (GGᵀ)^(−α/2) from the exact G (on Poisson also a DST power law) | the solver | ceiling: what a perfect map gives |
| Mpod_α | (C_u + δI)^(−α/2), C_u = U Uᵀ / N, the labels' covariance (Phase 6's `Pod`), scaled to 1 on its lowest mode; its α is not comparable with M_α's (C_u already carries the forcings' decay) | the labels | no map at all; the cheapest bar |
| Mspan_α | F U⁺ on the labels' span (tolerance τ), tail c; control c = 1 | the pairs | no structure; a bar |
| Mfit_α | `fit_then_compress` Ĝ, damped, its own extrapolation off the span | the pairs | the idea |
| Msym_1 | a symmetric fit, α = 1 | the pairs | candidate (CF0.4) |
| Mprobe_α | `peel` of (G + Gᵀ)/2 on designed, solver-labelled forcings, damped as Mfit | 304 or 424 chosen labels | the classical construction (CF0.3, D17) |
| C1 | the measured sine diagonal of K (the NTK objective's arm) | probes of K | the θ-dependent reference |

Shift convention: with CK0.3's shift Bλ, an arm as a preconditioner is measured on
M^{1/2} (K + BλI) M^{1/2}, the same system as M0's and C1's; V1's changed system is
M^{1/2} K M^{1/2} + BλI. HM1 is judged at λ = 1e-5 and 1e-8, where M0 needs 107 to 5,000 CG
iterations on CK0.3's 4-sample matrix at s = 32; at λ = 1e-2 (6 to 18) the counts are reported
only. At s = 64 the systems are the three 2-sample matrices [K₀₀ K₀ⱼ; Kⱼ₀ Kⱼⱼ], j = 1–3, the
blocks `ntk_study` writes there; CF0.3 reports M0's counts on them before judging.

- **HM1 (F0b, the Gauss–Newton solve).** (a) Mex_α at its best α, as a preconditioner, needs
  at most half of M0's CG iterations and fewer than C1's, on all three runs: on the 4-sample
  matrix at s = 32 and on the 2-sample matrices at s = 64. (b) At s = 64, Mfit_α or Mprobe_α
  comes within 2× of Mex_α's count and needs at most half of Mspan_α's and of Mpod_α's; each is
  judged on its own. (c) V1's changed system, for Mex_α at its best α (and for Mfit_α and
  Mprobe_α where (b) is judged): its converged damped
  step leaves a linearised L² error ‖e + JΔθ‖ no larger than M0's step does, at the same λ.
  A bar arm (Mspan or Mpod) *passes* when it meets (a)'s bar in Mex's place and (c); it does
  *as well as* Mfit or Mprobe when its count is within 2× of theirs.
- **HM2 (F0b, gradient descent).** Linearised gradient descent on Φ_M from the runs' actual
  errors, each arm at its own stable step 1/λ_max, for a fixed budget of steps: Mex_α and
  Mfit_α reach at most half of M0's L² error after the same number of steps.
- **HM3 (F2, training).** A run with the best fitted metric reaches a lower error 4 than the
  data loss at equal time, with Adam or Gauss–Newton.

The bars are D16's recommendation. Unlike HB1's, they are set against the cheapest
alternatives as well as against nothing: Mpod, Mspan, C1 and the exact map.

### 15.8 Phased plan from F0b

- **F0b, the metric study (Mac, no trainer code).**
  - **CF0.3 The metric study.** In an example (`datagen`):
    - G on the learning grid at s = 32 and 64, dense (T_cu L_h⁻¹ T_uc by the solver), with
      its asymmetry; the labels' numerical rank at τ.
    - The kernels of CK0.3's three runs, reread from `ntk_study kernels` files or recomputed:
      at s = 32 the 4-sample matrix; at s = 64 the per-sample blocks and the cross blocks with
      sample 0, the ones it writes there. Each run's Mspan, Mpod and Mfit come from its own
      training pairs: 1,000 for the Adam and GN200-D runs, 100 for T4's GN-D run (N = 100).
    - A near-initial kernel from a new one-epoch Adam run (`EPOCHS=1 train_poisson -- 0 129
      64 42`, stage 3, s = 64, seed 42, Mac; the slow start is early, and CK0.3 had final
      weights only). Its cosine schedule is compressed into the one epoch, so it is close to
      but not the baseline's first epoch.
    - p fitted per sample from K's sine diagonal.
    - Mprobe: `peel` of (G + Gᵀ)/2 from 304 and 424 designed products (D17), with
      ‖G − Gᵀ‖/2 as its error bound.
    - For each arm of Section 15.7 except Msym, by Section 15.7's shift convention:
      κ and CG counts as a preconditioner; V1's counts and step quality. CK0.3's kernels are of
      `GridResidual`'s decoded, per-sample-relative residual, in physical units, so M applies
      to them directly, the 1/‖u_i‖ weights already in K.
    - Linearised gradient descent from the runs' own errors (HM2).
    - τ swept over {1e-2, 1e-4, 1e-6} for Mspan, and Mpod's δ = τ times C_u's largest
      eigenvalue (D14).
    - The shifted `Hodlr::solve` check (Section 15.6).
    - *Gate:*
      - HM1 (a), (b), (c) and HM2 → F1 with Mfit or Mprobe, whichever passes (b) with the
        lower count; Mprobe in training means labelling its probes once before the run.
      - HM1 (a) and (c), and Mspan or Mpod does as well as Mfit or Mprobe → F1 with that
        arm: no hierarchical matrix is needed, and CF0.4 is not run.
      - HM1 (a) and (c) without (b), and neither bar arm passes → CF0.4, then the gate again.
        If Mprobe misses (b) by no more than its asymmetry bound explains, the nonsymmetric
        `peel` or HSS task is proposed instead (D18).
      - HM1 passes and HM2 fails → F1 for Gauss–Newton only, at the author's decision.
      - HM1 (a) fails and HM2 passes → F1 for Adam only, at the author's decision.
      - HM1 (a) and HM2 both fail → the form fails on Poisson whatever the fit, and the track
        closes again.
  - **CF0.4 The symmetric fit (only if CF0.3's gate asks).** Msym_1 in the same study; the
    symmetric fit in `hmatrix/fit.rs`.
- **F1, the metric in training.**
  - CF1.1 `TrainLoss::DataMetric` (V1) with M or R as a dense device matrix, its identity
    test (M = I equals `SquaredRelL2` to 1e-6 in f32) and constraint 1.
  - CF1.2 its Gauss–Newton residual R e (`LeastSquares`) and a short Mac run per arm.
- **F2, the experiment (VM).** M0, the gate's arm, the best bar arm (Mspan or Mpod) and Mex,
  with Adam and Gauss–Newton, at D8's budget and seeds: 4 × 2 × 3 = 24 runs × 0.82 h ≈ 20
  GPU-h. HM3 is judged in `docs/fitted-residual/results.md`.
- **F3, a nonlinear map.** The fixed best linear fit as the metric on Darcy (a → u), first a
  F0b-style study, then runs. Planned when F2's gate passes.

### 15.9 Shared code with the NTK objective

The NTK objective owns `hmatrix/` and reopened beside this track (2026-12-21). Its new arm C5,
a hierarchical matrix of the whole batch kernel (`docs/design/ntk-preconditioning.md` §5.1,
CK0.5), also builds on `hmatrix/`. The list below names what this track would add.

- **CF0.3 adds nothing to `src/`.** Its matrices are dense on the host, inside the example, as
  `fit_study`'s; the shifted solve is built from `Hodlr::from_parts` there, and Mprobe uses the
  existing `peel` on (G + Gᵀ)/2 (D17).
- **CF0.4 would add to `hmatrix/`** a symmetric fit (`fit.rs`).
- **A later task of its own** (D17, D18) would add a nonsymmetric `peel` (products with A and
  Aᵀ) or an HSS construction; the nonsymmetric `peel` is the one C5 might also need.
- **F1 adds none in 2D** (dense device apply). A HODLR Cholesky (a factor of Ĝ⁻¹ for α = 1 in
  `LeastSquares`) and a shifted `Hodlr::solve` in `src/` are named here for the record and
  planned by whichever task needs them first, in coordination with the owner (D18).

## Appendix A. Revision history

- Draft 0.1, 2026-12-11: first draft; track B of the combined draft of the same day, made a
  side track in its own proposal.
- Draft 0.2, 2026-12-14: the author's sign-offs, D0, D1, D4 and D7 as recommended; D9
  changed (F0 right after the main line's CK0.2; the track pauses after F0 for D10); no
  other change.
- Draft 0.3, 2026-12-16: the author closed the track at F0 (Section 14); §5.2 corrected (what a
  count of labels determines, on coarse and fine blocks; the compressed fit is not zero off the
  span); D4's route and D10 signed off.
- Draft 0.4, 2026-12-21: reopened by the author. D10 (i) reversed: the main form is a fitted
  map as a metric on the data loss (Section 15). The residual form's F1–F3 and HB2–HB3
  withdrawn. Decisions D11–D19 added, open. D2, D3, D5 and D6 moot with the residual form;
  D8 open for F2's budget and seeds.
- Draft 0.5, 2026-12-21: the author's sign-offs, D11–D16, D18 and D19 as recommended; D17 open,
  its row given the cost of designed probes as an F0b arm now; no other change.
- Draft 0.6, 2026-12-21: D17 signed off by the author, changed: designed probes are an F0b
  arm from the start (Mprobe, the existing symmetric `peel` on (G + Gᵀ)/2, G's asymmetry as its
  error bound); CF0.4 is the symmetric fit only; a nonsymmetric `peel` or HSS construction is a
  later task of its own. §15.1, §15.6–§15.9 updated.
