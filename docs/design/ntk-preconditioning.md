# Hierarchical preconditioning of the neural tangent kernel in Gauss–Newton training: design proposal

Draft 0.2, 2026-12-14 (the sign-offs; Appendix A). Draft 0.1, 2026-12-11, was signed off by
the author 2026-12-14 as the plan of record: D0, D1 and D6 as recommended (Section 12); D2–D5
and D7 open; no
convention changes. Corrected 2026-12-15 (the author): Section 9's product count of `peel`.
It is the main line after the supervisors' meeting (a preconditioner, 2D
first, the FNO only, deterministic full-batch Gauss–Newton allowed) and the author's idea of
2026-12-11: assume a hierarchical-matrix structure (HODLR, HSS, H²) and use the fitted matrix
as a preconditioner. Here it preconditions the inner linear solve of Gauss–Newton, written
in output space, where the matrix is the FNO's empirical neural tangent kernel. The side
track, a hierarchical inverse fitted from labels to precondition a PDE residual loss, is a
separate proposal, `docs/design/fitted-residual-preconditioner.md`, which reuses this
proposal's hierarchical-matrix code. Section 12 lists the decisions the proposal needs from
the author.

> `docs/CONVENTIONS.md` takes precedence over this document. Nothing here changes a
> convention.

Recommendation in one paragraph: a Gauss–Newton step's cost is its conjugate-gradient
iterations (50–150 per step at the baseline's settings; up to 100 per step, 9 h, on
PETScML's Navier–Stokes), and their number is set by the conditioning of the curvature.
Written in output space, the step solves (JJᵀ + cI) y = r, and JJᵀ is the FNO's empirical
neural tangent kernel (NTK) on the batch: a matrix indexed by grid points, with spatial
structure, unlike the parameter-space matrix JᵀJ. Phase 10 T6 found the Poisson FNO's
kernel nearly diagonal in the sine basis with a steep decay, so it should be hierarchically
compressible, and so cheaply preconditioned. Start on the Mac with no trainer code (K0):
build one trained FNO's per-sample kernel exactly, measure its hierarchical ranks, how much
it differs between samples, and how far a hierarchical preconditioner built from a few
hundred products lowers its condition number against a sine-diagonal one. If K0's gate
passes, add the output-space solve to Gauss–Newton as an opt-in (K1) and compare
preconditioners on the 2D Poisson baseline at equal wall-clock (K2).

## 1. Purpose, scope and non-goals

### 1.1 Purpose

Test whether a hierarchical-matrix preconditioner of the output-space Gauss–Newton system,
built from Jacobian products, cuts the CG iterations per step by more than it costs to
build, and shortens Gauss–Newton's slow start.

Hypotheses (each tested at a gate, Section 10):

- **HC1.** The per-sample kernel Kᵢ = JᵢJᵢᵀ of a trained FNO is HODLR-compressible to a
  preconditioner's accuracy (relative 1e-1 to 1e-2) at ranks k ≤ 32, and the kernels of
  different samples differ little, so one mean kernel can serve the batch.
- **HC2.** A HODLR preconditioner of (K + cI) y = r, built from at most 500 single-sample
  products and refreshed every T steps, cuts CG iterations per step by more than its
  construction costs within T steps, and beats the sine-diagonal preconditioner Phase 10 T6
  suggests.
- **HC3.** With it, Gauss–Newton's slow start shortens: on 2D Poisson, GN200-D's Φ falls
  only from 0.50 to 0.48 over its first two steps, then 0.41 and fast
  (`runs/2d_poisson_gauss_newton_matrix/poisson_fno_n129_s64_p0_gn_1794402852/gn_steps.csv`);
  on Burgers, G0 seed 42 stalls 3 steps (`docs/replication/roadmap.md`).

### 1.2 In scope

- **K0, feasibility (Mac):** the literature check; the HODLR core (`hmatrix/`, shared with
  the side track); the NTK study.
- **K1, the output-space solve and its preconditioners.**
- **K2, the experiment (VM)** and its results.
- **K3 (optional):** a successor proposal: 3D (H² with strong admissibility), and Burgers
  or Navier–Stokes, where PETScML's stall is documented.

### 1.3 Non-goals

- The side track (a preconditioned residual loss): its own proposal.
- 3D, Burgers, Navier–Stokes (K3 or later), other neural operators, stochastic second-order
  methods, mixed or half precision.
- Parameter-space preconditioners for Gauss–Newton (Kronecker factors, as SOAP's): the
  optimisers objective's territory.
- Changing the primal solve: it stays today's default, bit for bit.
- GPU kernels for hierarchical matrices: in 2D the preconditioner is applied densely on the
  device; hierarchical arithmetic stays on the host in f64.

### 1.4 Guiding principle

**Constraint 1:** every existing output stays bit for bit identical: every optimiser path,
run file and result. The output-space solve is an opt-in setting of `GaussNewtonConfig`
whose default is today's primal solve, and the hierarchical code a new module that nothing
existing imports.

## 2. Background

### 2.1 The output-space step is a kernel solve with the NTK

Our Levenberg–Marquardt step solves (JᵀJ + cI) δ = −(Jᵀr + μθ), c = λ + μ, μ the weight
decay, in parameter space (2,368,001 unknowns). By the Woodbury identity the same step is
δ = −Jᵀy − (μ/c)θ with (JJᵀ + cI) y = r − (μ/c)Jθ; at μ = 0, δ = −Jᵀy with
(JJᵀ + λI) y = r. The output-space matrix JJᵀ is the FNO's empirical neural tangent kernel on
the batch (Jacot et al. 2018), Θ(x, x′) = J(x)J(x′)ᵀ, indexed by (sample, grid point); the
output change Jδ = −Θ(Θ + λI)⁻¹r is a kernel ridge regression of the residual. JᵀJ and JJᵀ
share their nonzero eigenvalues, so the flat directions behind the replication's stall (P2,
H5: the gradient in the Gauss–Newton matrix's flat directions) are the NTK's small
eigenvalues, the directions first-order training learns last (spectral bias). Gauss–Newton
with small damping inverts Θ and so removes that bias, at the price of CG iterations that
grow with Θ's condition number. A good preconditioner of Θ + λI makes the inversion cheap.

### 2.2 What Phase 10 T6 found about the kernel

`docs/poisson2d/phase10/conditioning.md` (H10b): the Gauss–Newton curvature of the trained
Poisson FNO does not grow with s (θ_max changes by at most 1.6 % from s = 32 to 128); in the
orthonormal sine basis, the diagonal of one sample's kernel JᵢJᵢᵀ correlates with 1/μ_kl (log
correlation 0.91–0.95) and falls like (1/μ_kl)^p (p ≈ 2.1–3.4 for the Adam-trained run), close
to u's POD spectrum. So the kernel is close to diagonal in the sine basis with a steep
decay: a sine-diagonal preconditioner is the cheap baseline this proposal must beat. A
matrix nearly diagonal in the sine basis with a smooth symbol is also hierarchically
compressible in physical space; the hierarchical form captures what the sine-diagonal one
misses (the boundary, the off-diagonal sine coupling). Only one sample's diagonal was
measured; the off-diagonal sine entries and the variation between samples were not.

### 2.3 Prior work (each to be checked in CK0.1)

- **Output-space second-order methods.** "Dual Natural Gradient Descent for Scalable
  Training of PINNs" (arXiv 2505.21404) solves in the residual space; Gauss–Newton natural
  gradient for PINNs (arXiv 2402.10680). The closest prior work: CK0.1 checks whether any
  preconditions the dual system with a hierarchical matrix, or treats a neural operator.
- **The NTK.** Jacot, Gabriel and Hongler (2018); Wang, Yu and Perdikaris (2022), "When and
  why PINNs fail to train: a neural tangent kernel perspective", which rebalances losses by
  the kernel's eigenvalues. CK0.1 searches for NTK analyses of neural operators.
- **Hierarchical matrices for kernels.** Fast HODLR direct solvers for Gaussian-process
  kernel matrices (Ambikasaran et al. 2016). Inverses of elliptic operators have H-matrix
  approximations (Bebendorf and Hackbusch 2003; Hackbusch's monograph). HODLR (weak
  admissibility, Ambikasaran and Darve 2013) is the simplest format; with weak admissibility
  in 2D, an off-diagonal block between neighbouring clusters has rank growing with their
  shared interface, about √n, so 3D needs strong admissibility (H, H²).
- **Hierarchical matrices from products.** Peeling (Lin, Lu and Ying 2011) and randomized
  HSS and HODLR construction (Martinsson 2011; Levitt and Martinsson 2024) build a
  hierarchical matrix from O(k log n) products with designed probe vectors: the NTK has no
  formula and is reached only through Jacobian products, so this is how it is built here.

## 3. Constraints from the existing code

- **The baseline** (Phase 5, Phase 10, optimisers O0): stage 3 (n = 129, K = 64), s = 64,
  p = 0, modes [12, 12], width 32, 4 layers, 2,368,001 parameters. On Burn 0.23 at the
  equal-time budget B = 2,952 s on one A100: Adam error 4 1.029e-2 [9.637e-3–1.105e-2] and
  Gauss–Newton GN200-D (batch 200, CG cap 150, no weight decay) 6.341e-3 [4.48e-3–1.008e-2],
  seeds 42–46 (`docs/optimisers/progress.md`, O0).
- **Gauss–Newton** (`optim/gauss_newton/`) is generic over any Burn `Module` through
  `LeastSquares` (a flattened residual, an optional exact JVP; JVPs otherwise by central
  finite differences), solves the primal system above by CG in parameter space (`ParamVec`,
  9.5 MB) with `Preconditioner::{None, HutchinsonDiagonal}`, and records each step in
  `gn_steps.csv` and the passes in `costs.json`. It imports nothing from `models/` or
  `training/`, and nothing here may change that.
- **Products and memory:** one sample's Jacobian (4,096 × 2,368,001) is 38.8 GB in f32 and
  the output-space Gram of a batch of 20 26.8 GB (Phase 10 README): neither is ever formed. A
  single-sample J v or Jᵀu is cheap; one kernel product Kᵢ v costs one of each.
- **Finite-difference JVPs:** Phase 10 T3 measured adjoint errors from 1.3e-6 (step 0) to
  1.17e-3 (step 10) during a run.
- **Host linear algebra:** LAPACK through `datagen` (`gesvd`; Accelerate's `gesdd` returns
  wrong values, Phase 6), ndarray. The hierarchical code lives on the host in f64, as SOAP's
  eigendecomposition does.
- **The trained runs K0 needs are on the Mac:** the Adam and GN200-D runs in
  `runs/2d_poisson_gauss_newton_matrix/` and T4's GN-D run (N = 100, subset 0) in
  `runs/2d_poisson_gauss_newton_validation/`, weights only.

## 4. The output-space step

Section 2.1's dual system has M = B s² unknowns (81,920 at B = 20; 409,600 at B = 100;
819,200 at B = 200). A CG iteration costs the same in both forms (one VJP and one JVP), and
the two give the same step when CG converges; truncated, they differ (CG on the normal
equations against CG on the dual). The dual form gains nothing by itself: it puts the
system where the structure is spatial, and so where a hierarchical preconditioner applies.
At μ > 0 it needs one extra JVP per step (Jθ); K2 runs at μ = 0.

## 5. Preconditioners

### 5.1 Arms (D3)

K has blocks Kᵢⱼ = JᵢJⱼᵀ, each s² × s². The arms use block-diagonal preconditioners (the
cross-sample blocks are ignored):

| Arm | Preconditioner of K + λI | Construction |
| --- | --- | --- |
| C0p | primal, Hutchinson diagonal (today's) | as today |
| C0d | dual, none | none |
| C1 | per sample, sine-diagonal: S diag(d̂ + λ)⁻¹ Sᵀ | d̂ the mean diagonal of Sᵀ Kᵢ S over the batch, by Hutchinson probes in sine coordinates (about 10–30 batch products) |
| C2 | one mean kernel K̄ = mean of Kᵢ, in HODLR form, for every sample: (K̄ + λI)⁻¹ ⊗ I_B | peeling with b samples per probe (b ≪ B), at most 500 single-sample products |
| C3 | per-sample HODLR of each Kᵢ | peeling per sample; only if K0 finds the samples' kernels differ |

### 5.2 Construction and application

λ changes every step, so a preconditioner must give (K̄ + λI)⁻¹ for any λ cheaply: in 2D,
K̄ (4,096², 134 MB in f64) is eigendecomposed once per refresh on the host (about
9n³ ≈ 0.6 TFLOP with eigenvectors), then every λ is a diagonal shift, applied densely on the
device. The HODLR form is how K̄ is *built from few products* (a dense K̄ needs 4,096
single-sample products per sample), not how it is applied (`shortcut: dense apply, 2D only;
3D needs HODLR or H² apply`). Refresh every T steps (D4), and count the construction's
products in `costs.json` with the step's.

### 5.3 Cost

A Gauss–Newton step at the baseline's settings uses 50–150 CG iterations (the cap-150 run
averages 98; its first steps 7–23). C2's construction (at most 500 single-sample products,
about 5 batch products at B = 100) pays for itself if it saves 5 iterations over T steps.
The open question is staleness: how fast K̄ changes as θ moves. K0 can compare only the
runs' initial and final weights (the runs keep their weights only); K2 measures it along a
run.

### 5.4 Settings (D5)

Stage 3, s = 64: full batch on Phase 7's N = 100 subset 0 (the setting T6 measured, and small
enough for C3) and GN200 on N = 1,000; μ = 0 (GN200-D); CG cap 150.

## 6. Software architecture

- `src/neural_operators/hmatrix/` (new, behind `datagen`; imports nothing from `models/`,
  `training/` or `optim/`; shared with the side track): `ClusterTree` (tensor-grid
  bisection), `Hodlr` (`from_dense`, `apply`, `solve` by recursive Woodbury, `to_dense`),
  `peel` (construction from a product closure and designed probes); tests beside each.
- `optim/gauss_newton/dual.rs`: `cg_dual` and the output-space step, behind
  `GaussNewtonConfig::solve` (`Primal` by default, constraint 1; `Dual`), with an
  `OutputPreconditioner` trait on flattened output tensors, so the module still imports no
  model: the FNO side supplies the [B, s, s] layout.
- Examples: `ntk_study` (K0's tables, Mac, `datagen`); `train_poisson`'s `GN_SOLVE=dual`,
  `GN_OUTPUT_PRECONDITIONER=c1|c2|c3`, `GN_PRECOND_REFRESH`; run names `_dual_<arm>`.

## 7. Cost (initial estimates)

| Item | Estimate |
| --- | --- |
| K0, the NTK study | one sample's Kᵢ dense at s = 32 (1,024 products) and s = 64 (4,096), for 3 runs and 4 samples; Mac (flex or Metal), about a day |
| K2 | 2 settings × 5 arms × 3 seeds = 30 runs × 0.82 h (B) ≈ 25 GPU-h, two A100s about half a day |
| Device memory | the preconditioner dense, 67 MB in f32 at s = 64 |

## 8. Risks

1. **Construction against savings.** If C2 needs many more than 500 products, or K̄ goes
   stale within a few steps, it cannot pay for itself; then C1 (sine-diagonal) is the
   result, which is still a finding.
2. **Finite-difference JVPs in the dual CG.** The dual system's symmetry rests on J(Jᵀy)
   being consistent; adjoint errors reach 1e-3 during a run (Section 3). CG may stall or
   break down; K1's tests measure it; flexible CG is the fallback.
3. **Weak admissibility in 2D.** HODLR ranks of neighbouring blocks grow like √n: harmless
   at a preconditioner's accuracy in 2D (K0 measures it), fatal in 3D, hence H² in K3.
4. **The cross-sample blocks.** A block-diagonal preconditioner ignores Kᵢⱼ, i ≠ j; if they
   carry much of the spectrum, CG still needs many iterations. K0 measures their size for a
   few pairs.
5. **Prior art** in dual natural-gradient methods for PINNs; CK0.1 checks, and the claims are
   scoped to neural operators and hierarchical preconditioners.

## 9. Validation

- **HODLR core:** `from_dense` then `to_dense` of a planted HODLR matrix is exact to 1e-12;
  `apply` and `solve` against dense products and LAPACK solves; `peel` recovers a planted
  symmetric HODLR matrix from 2(k + p)·levels + leaf size designed products to 1e-10 (the
  range and the co-range of each level's blocks take a probe set each, then the leaves;
  symmetric matrices only, as K̄ is; corrected 2026-12-15).
- **The dual step:** on a small FNO, it equals the primal step at full CG convergence, at
  μ = 0 and at μ > 0; each preconditioner is symmetric positive definite (checked on random
  vectors); the construction's products are counted in `costs.json`.
- **Constraint 1:** the FNO bit-identity dumps, the default `solve` unchanged, every
  existing test passing unedited.

## 10. Phased plan

Milestones K0–K3, tasks `CK<m>.<n>` (D0). Each task's plan is written when it starts.

- **K0, feasibility (Mac).**
  - CK0.1 Literature check: Section 2.3, and any preconditioned dual Gauss–Newton or NTK
    analysis for neural operators (plain HTTP or Orca's browser).
  - CK0.2 The HODLR core (`hmatrix/`: tree, format, apply, solve, peel), with Section 9's
    tests.
  - CK0.3 The NTK study: Kᵢ dense for 4 samples at s = 32 and 64 from the three runs of
    Section 3; HODLR ranks at 1e-1 and 1e-2; the spread between samples' kernels and the
    size of a few cross-sample blocks; κ of K + λI under C1, C2 and C3; the products C2's
    peeling needs, 2(k + p)·levels + leaf size (Section 9).
  - **Gate:** go on if HC1 holds and C2 lowers κ at least 10× below C1 with at most 500
    products.
- **K1, the output-space solve.** CK1.1 `cg_dual` and the step, with the equality test;
  CK1.2 the preconditioners C1, C2 (and C3 if K0 asks), refresh and cost counting.
- **K2, the experiment (VM)** and `docs/preconditioning/results.md`: HC2, HC3.
- **K3 (optional)** a successor proposal: 3D with H², and Burgers or Navier–Stokes.

## 11. Alternatives considered

- **The sine-diagonal preconditioner alone (C1).** Cheap and suggested by T6; it is an arm,
  and the result if the hierarchical form adds nothing.
- **A dense kernel from 4,096 products per refresh.** Possible on one sample in 2D; too
  costly per refresh, and impossible in 3D. K0 uses it as the reference.
- **Parameter-space preconditioners** (Kronecker factors, the Hutchinson diagonal): the
  latter is arm C0p; the former is the optimisers objective's.
- **HSS or H² from the start.** More capable, more code; HODLR is the smallest format that
  tests the idea in 2D.

## 12. Decisions needed

D0, D1 and D6 signed off by the author 2026-12-14, as recommended; D2–D5 and D7 open. The
roadmap's table (`docs/preconditioning/roadmap.md`) records each when it is taken.

| # | Decision | Recommendation |
| --- | --- | --- |
| D0 | The objective's name, folder and IDs | "NTK preconditioning", `docs/preconditioning/`, milestones K0–K3 (κ, the condition number), tasks `CK<m>.<n>` |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64, as Phases 5–10 and O0 |
| D2 | Formulation | the output-space step, opt-in (`GaussNewtonConfig::solve`), primal by default |
| D3 | Arms | C0p, C0d, C1, C2; C3 if K0 asks |
| D4 | Refresh | T ∈ {10, 50} |
| D5 | Settings | full batch on N = 100 subset 0, and GN200 on N = 1,000; μ = 0 |
| D6 | Format and code | HODLR, own code, host f64, ndarray and LAPACK behind `datagen`; dense device apply in 2D |
| D7 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HC1–HC3 as written |

## 13. References

- A. Jacot, F. Gabriel, C. Hongler, Neural tangent kernel: convergence and generalization in
  neural networks, NeurIPS (2018).
- S. Wang, X. Yu, P. Perdikaris, When and why PINNs fail to train: a neural tangent kernel
  perspective, J. Comput. Phys. (2022).
- Dual natural gradient descent for scalable training of physics-informed neural networks,
  arXiv 2505.21404; Gauss–Newton natural gradient descent for physics-informed
  computational fluid dynamics, arXiv 2402.10680.
- S. Ambikasaran, D. Foreman-Mackey, L. Greengard, D. W. Hogg, M. O'Neil, Fast direct methods
  for Gaussian processes, IEEE TPAMI (2016); S. Ambikasaran, E. Darve, An O(N log N) fast
  direct solver for partial hierarchically semi-separable matrices, J. Sci. Comput. (2013).
- M. Bebendorf, W. Hackbusch, Existence of H-matrix approximants to the inverse FE-matrix of
  elliptic operators with L∞-coefficients, Numer. Math. (2003); W. Hackbusch, Hierarchical
  Matrices: Algorithms and Analysis, Springer (2015).
- L. Lin, J. Lu, L. Ying, Fast construction of hierarchical matrix representation from
  matrix–vector multiplication, J. Comput. Phys. (2011); P.-G. Martinsson, A fast randomized
  algorithm for computing a hierarchically semiseparable representation of a matrix, SIAM J.
  Matrix Anal. Appl. (2011); J. Levitt, P.-G. Martinsson, Linear-complexity black-box
  randomized compression of rank-structured matrices, SIAM J. Sci. Comput. (2024).
- Internal: `docs/poisson2d/phase10/conditioning.md` (T6, H10b), `docs/optimisers/progress.md`
  (O0), `docs/replication/` (P2's stall verdicts).

All the external references are from memory, unverified until CK0.1.

## Appendix A. Revision history

- Draft 0.1, 2026-12-11: first draft, after the supervisors' meeting and the author's
  hierarchical-matrix idea; track C of the combined draft of the same day, made the main
  line, with the side track in its own proposal.
- Draft 0.2, 2026-12-14: the author's sign-offs, D0, D1 and D6 as recommended; no other
  change.
- Correction to draft 0.2, 2026-12-15 (signed off by the author; CK0.2's Open question 1):
  `peel` takes 2(k + p)·levels + leaf size products, of a symmetric matrix only, in place of
  (k + p)(levels + 1): one probe set per level gives a block's range but not its co-range
  (Sections 9 and 10).
