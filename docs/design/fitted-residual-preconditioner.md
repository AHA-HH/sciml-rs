# A hierarchical inverse fitted from labels to precondition the residual loss (side track): design proposal

Draft 0.3, 2026-12-16 (§5.2 corrected; **the track closed at F0 with a negative result**,
Section 14; Appendix A). Draft 0.1, 2026-12-11, was signed off by the author 2026-12-14 as the
plan of record: D0, D1, D4 and D7 as recommended, D9 changed (Section 12). D4's route and D10
signed off 2026-12-16; D2, D3, D5, D6 and D8 open, not needed. No convention changes. It is the side track to `docs/design/ntk-preconditioning.md`, the main
line, and reuses that proposal's hierarchical-matrix code (its CK0.2). The idea, the
author's of 2026-12-11: assume the map from the training forcings to the solutions has a
hierarchical-matrix structure (HODLR, HSS, H²), fit that matrix from a few labelled pairs,
and use it to precondition a PDE residual loss, so a few labels plus many unlabelled
forcings train the FNO. Section 12 lists the decisions the proposal needs from the author.

> `docs/CONVENTIONS.md` takes precedence over this document. Nothing here changes a
> convention.

Recommendation in one paragraph: on a linear elliptic problem the data map is linear,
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

Hypotheses (each tested at a gate, Section 10):

- **HB1.** A HODLR fit of G from n_ℓ ≤ 250 labelled pairs, completed off the forcings' span
  by a cheap diagonal (Jacobi) tail, makes κ(P L) at least 100× smaller than the raw
  residual's κ(L), at n = 129.
- **HB2.** Training on n_ℓ labels plus the preconditioned residual over all 1,000 training
  forcings reaches the fine-grid error (error 4) that supervised training reaches with at
  least 4 × n_ℓ labels (Phase 7's curve, Section 3).
- **HB3.** Preconditioning the residual helps Gauss–Newton more than Adam: fewer CG
  iterations per step and a shorter slow start.

### 1.2 In scope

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

Milestones F0–F3, tasks `CF<m>.<n>` (D0). Each task's plan is written when it starts.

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
day with a change (its row); D4's route and D10 signed off 2026-12-16; D2, D3, D5, D6 and D8
open, not needed since the track closed. The roadmap's table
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
- Internal: `docs/design/ntk-preconditioning.md` (the main line), `docs/poisson2d/phase7/results.md`,
  `docs/poisson2d/phase10/conditioning.md`, `docs/optimisers/progress.md` (O0).

The references from memory (all but the two arXiv 2026 papers and the internal ones) are
unverified until the main line's CK0.1.

## 14. Closing note (2026-12-16)

The author closed the track at F0 on 2026-12-16, with a negative result: HB1 fails
(`docs/fitted-residual/results/CF0.2.md`, gate report `docs/fitted-residual/gates/F0.md`). At
n = 129 with 250 labels the fit alone (P3a) is singular, and with its Jacobi tail (P3b) κ(P L)
is 1.2e7 at best, against 5.2e6 for the raw residual and 8.5e3 for Jacobi alone. With the tail
off the labels' own span κ is 3.2e3, which the same labels reach without a hierarchical matrix:
Section 8's risk 1, "Jacobi plus labels". The format is not at fault: the exact inverse at rank
20 gives κ = 4.3. F1–F3 do not start, and HB2 and HB3 are untested. Not studied, so not ruled
out: designed probes (the classical construction from the operator), a symmetric fit, and a
fitted map as a metric on the data loss (D10). The shared `hmatrix/`, with `fit`, stays.

## Appendix A. Revision history

- Draft 0.1, 2026-12-11: first draft; track B of the combined draft of the same day, made a
  side track in its own proposal.
- Draft 0.2, 2026-12-14: the author's sign-offs, D0, D1, D4 and D7 as recommended; D9
  changed (F0 right after the main line's CK0.2; the track pauses after F0 for D10); no
  other change.
- Draft 0.3, 2026-12-16: the author closed the track at F0 (Section 14); §5.2 corrected (what a
  count of labels determines, on coarse and fine blocks; the compressed fit is not zero off the
  span); D4's route and D10 signed off.
