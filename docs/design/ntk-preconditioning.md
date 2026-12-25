# Hierarchical preconditioning of the neural tangent kernel in Gauss–Newton training: design proposal

Draft 0.4, 2026-12-23 (the author's request of the same day; §5.7 and Appendix A): a 1D
Burgers stage in K1, CK1.5, Gauss–Newton training with C1 and C4 end to end on the Mac, with
each preconditioner's algorithm and cost stated; decisions D19–D23 signed off by the author
2026-12-23, as recommended (Section 12).

Draft 0.3, 2026-12-21 (the reopening; Section 0 and Appendix A). The objective stopped at K0
on 2026-12-18 (the author, CK0.4's option (c)); the author reopened it on 2026-12-21, with a
new arm, C5, a hierarchical matrix of the whole batch kernel, and a path to the first
training run with a preconditioner. Section 0 says what K0 found and what changes; the
decisions the reopening needs, Section 12, were signed off by the author 2026-12-21, as
recommended.

Draft 0.2, 2026-12-14 (the sign-offs; Appendix A). Draft 0.1, 2026-12-11, was signed off by
the author 2026-12-14 as the plan of record: D0, D1 and D6 as recommended (Section 12); D2–D5
and D7 open; no
convention changes. It is the main line after the supervisors' meeting (a preconditioner, 2D
first, the FNO only, deterministic full-batch Gauss–Newton allowed) and the author's idea of
2026-12-11: assume a hierarchical-matrix structure (HODLR, HSS, H²) and use the fitted matrix
as a preconditioner. Here it preconditions the inner linear solve of Gauss–Newton, written
in output space, where the matrix is the FNO's empirical neural tangent kernel. The side
track, a hierarchical inverse fitted from labels to precondition a PDE residual loss, is a
separate proposal, `docs/design/fitted-residual-preconditioner.md`, which reuses this
proposal's hierarchical-matrix code. Section 12 lists the decisions the proposal needs from
the author. Corrected 2026-12-15 (the author): Section 9's product count of `peel`.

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

## 0. What K0 found, and the reopening (draft 0.3)

### 0.1 What K0 found

From `docs/preconditioning/results/CK0.3.md` and `CK0.4.md` (s = 32 and 64, three trained
runs, final weights only):

- **Each sample's kernel compresses.** Kᵢ is HODLR of rank ≤ 2 at 1e-1 and ≤ 5 at 1e-2 (HC1's
  first half holds). But λ₁ is 20 to 1e4 and the shift Bλ is 1e-3 at λ = 1e-5, so 1e-2 is
  accurate enough only at large damping (CK0.3, finding 1).
- **One mean kernel (C2) fails**: the samples' kernels differ by 0.4 to 4.6 times their own
  size, and κ(C1)/κ(C2) ≤ 1.45 against the gate's 10 (HC1's second half and the gate fail).
- **A kernel per sample (C3) beats C1 on its own block** 8–24× on average at λ = 1e-2 and
  7–29× at 1e-5 (shift floored at δ), but it is block-diagonal, and **the cross-sample blocks
  Kᵢⱼ are 0.67–0.99 the size of the diagonal ones**: on the 4-sample matrix, even the exact Kᵢ
  in every block needs 157–209 CG iterations at λ = 1e-5 on the GN runs (CK0.3, finding 4).
- **Nyström of the whole batch matrix (C4)**, D-NGD's preconditioner (arXiv:2505.21404), sees
  the cross-sample blocks. With ℓ ≤ 200 columns it holds its quality as B grows from 4 to 16
  (κ at ℓ = 200, λ = 1e-5: 5.2e2 → 8.3e2 on the Adam run), but by CK0.4's rule it serves only
  at λ = 1e-2 (plain CG's 22–83 iterations become 3–21); at 1e-5 it serves the Adam run, not
  the GN runs, and at 1e-8 no arm converges within 1,000 iterations on the GN runs at B ≥ 8.
  It fails by λ, not by B (CK0.4, findings 1–4).
- **Training's damping spans all three columns** (CK0.4, finding 8): GN200-D's λ runs from 1 to
  its floor of 1e-8, median 1e-5 over its 80 steps; GN-D's 25 steps stay at 1.2e-2 and above.
- **K0 measured κ and CG iterations only.** No network was trained with a preconditioner, so
  no training speed-up has been measured.

So the hierarchical format compresses what the block-diagonal arms keep, and the one arm
that keeps the cross-sample coupling (C4) is global low rank, which fails where the shift is
small: one sample's kernel already has 111–394 eigenvalues above Bλ at λ = 1e-5 and
860–1,712 at 1e-8 (CK0.3, the spectra, geometric means at B = 100), against ℓ ≤ 200 columns
for the whole batch.

### 0.2 The reopening (the author, 2026-12-21)

The author reversed CK0.4's option (c) of 2026-12-18 and reopened the objective (D8). Three
changes, each detailed below and each with its decisions in Section 12:

1. **A new arm, C5** (§5.1): a hierarchical matrix of the whole batch kernel, clustered over
   samples and grid points together, built from batch products. It keeps the cross-sample
   coupling the block-diagonal arms drop, and, unlike C4, its rank is local, so it is not
   bounded by one global ℓ. A new K0 task, **CK0.5**, measures it as CK0.3 and CK0.4 did,
   against C1 and C4, with a hybrid **C6** (C4's global low rank plus a hierarchical
   remainder) beside it (§5.1, D11).
2. **A path to a measured speed-up** (§5.5, §10): the author asked whether K1 can start in
   parallel with CK0.5, with C4 at large damping, where it served; draft 0.3 recommends it
   (D9, signed off 2026-12-21). So CK1.3 is the first training run with a preconditioner,
   whatever CK0.5 finds. The refresh becomes a rule driven by CG's own counts (D4a).
3. **K0's gate rewritten** for the reopened arms (§10, D10).

Unchanged: 2D Poisson (D1), the FNO, deterministic full-batch Gauss–Newton, constraint 1.
Navier–Stokes stays K3 or later; §2.4 says where the replication's Navier–Stokes stall
connects. Later the same day the author made K3 a planned milestone on Navier–Stokes (D13,
§5.6), conditional on K1's gate showing a speed-up on Poisson; the old K3, the successor
proposal for 3D Poisson and Burgers, becomes the optional K4 (D18).

## 1. Purpose, scope and non-goals

### 1.1 Purpose

Test whether a hierarchical-matrix preconditioner of the output-space Gauss–Newton system,
built from Jacobian products, cuts the CG iterations per step by more than it costs to
build, and shortens Gauss–Newton's slow start.

Hypotheses (each tested at a gate, Section 10; K0's verdicts in Section 0.1: HC1's first
half holds, its second half fails, and C2 failed the κ bar):

- **HC1.** The per-sample kernel Kᵢ = JᵢJᵢᵀ of a trained FNO is HODLR-compressible to a
  preconditioner's accuracy (relative 1e-1 to 1e-2) at ranks k ≤ 32, and the kernels of
  different samples differ little, so one mean kernel can serve the batch.
- **HC2.** An output-space preconditioner of (K + cI) y = r (draft 0.2: a HODLR one from at
  most 500 single-sample products; draft 0.3: D3a's arms, with their own construction costs),
  refreshed by D4a's rule, cuts CG iterations per step by more than its
  construction costs within T steps, and beats the sine-diagonal preconditioner Phase 10 T6
  suggests.
- **HC3.** With it, Gauss–Newton's slow start shortens: on 2D Poisson, GN200-D's Φ falls
  only from 0.50 to 0.48 over its first two steps, then 0.41 and fast
  (`runs/2d_poisson_gauss_newton_matrix/poisson_fno_n129_s64_p0_gn_1794402852/gn_steps.csv`);
  on Burgers, G0 seed 42 stalls 3 steps (`docs/replication/roadmap.md`).
- **HC4** (draft 0.3). The whole batch kernel K, clustered over samples and grid points
  together, is hierarchically compressible to the accuracy the shift asks for (an error
  below about Bλ, not 1e-2‖K‖) at λ = 1e-5, and the preconditioner so built from batch
  products (C5, or C6 with C4's columns) serves at λ = 1e-5 by K0's rewritten rule (§10),
  its construction counted, where C4 did not.

### 1.2 In scope

- **K0, feasibility (Mac):** the literature check; the HODLR core (`hmatrix/`, shared with
  the side track); the NTK study; Nyström against the batch (CK0.4); since draft 0.3 the
  hierarchical matrix of the whole batch, C5, and the hybrid C6 (CK0.5).
- **K1, the output-space solve and its preconditioners**, started beside CK0.5 with C1 and C4
  (D9), and the first training runs with a preconditioner (CK1.3).
- **K2, the experiment (VM)** and its results.
- **K3, the preconditioners on the Navier–Stokes stall (VM; planned since 2026-12-21, D13):**
  K1's best preconditioner applied to Gauss–Newton on Navier–Stokes, against the replication
  objective's stall baseline, if K1's gate shows a speed-up on Poisson (D14; §5.6).
- **K4 (optional):** a successor proposal: 3D Poisson (H² with strong admissibility), and
  Burgers (K3's old scope).

### 1.3 Non-goals

- The side track (a preconditioned residual loss): its own proposal.
- 3D Poisson and Burgers (K4, optional), other neural operators, stochastic second-order
  methods, mixed or half precision. (Navier–Stokes was a non-goal until 2026-12-21; it is
  K3's, §5.6.)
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

### 2.4 Where the replication's Navier–Stokes stall connects (draft 0.3)

The replication objective (`docs/replication/roadmap.md`) traced Gauss–Newton's plateau on
Burgers to H5, the gradient in the Gauss–Newton matrix's flat directions (P2's gate,
2026-12-10), which are the NTK's small eigenvalues (§2.1). On Navier–Stokes, PETScML's TR-GN's CG grew from 1–3 to 34
iterations over 14 steps, 3.0 h a step at step 14 (CP4.2a); LS-GN's step 11 hit the cap of
100 (`ksp_max_it`) and took 9.0 h, and its plateau of 4 steps at the top is reproduced
(CP4.2b). Two links follow (K3, §5.6, acts
on them):

- **The mechanism may be the one K0 measured** (an inference, not the replication's finding).
  The replication places the gradient at about 3.6 % of λ_max on Burgers and finds that the
  smallest Ritz values do not mark the plateau (`docs/design/petscml-replication.md`, CP2.3),
  so the stall is not shown to live at the small shifts of Poisson's λ = 1e-5 and 1e-8
  columns. What carries over is the cost side: the long Navier–Stokes steps are CG
  iterations, and a preconditioner that fails at small shift, as C4 does at λ ≤ 1e-5 on the
  GN runs, leaves them to CG; C5 is the arm that could take them (HC4).
- **The size is not.** `fourier_3d.py`'s model has 6,558,377 parameters and 64 × 64 × 40 =
  163,840 outputs per sample, so the dual system of a 1,000-sample batch has about 1.6e8
  unknowns, 25 times the primal, and K has rank at most the parameter count: at full batch
  the output-space form is on the wrong side of Woodbury. It is the smaller system only
  where B·n is below the parameter count, B ≤ 40 at 163,840 outputs per sample, so K3
  needs small batches there, or a primal-side preconditioner (§5.6). A hierarchical matrix
  over that index set, space-time in 3D, needs strong admissibility (H², §8 risk 3).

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

K has blocks Kᵢⱼ = JᵢJⱼᵀ, each s² × s². Draft 0.2's arms used block-diagonal preconditioners
(the cross-sample blocks ignored); K0 found those blocks as large as the diagonal ones
(§0.1), so draft 0.3 adds arms over the whole batch. D3 (signed off 2026-12-16) dropped C2
and C3 and added C4 if CK0.4 passed; its amendment for C4, C5 and C6, D3a, was signed off 2026-12-21 (the author).

| Arm | Preconditioner of K + λI | Construction |
| --- | --- | --- |
| C0p | primal, Hutchinson diagonal (today's) | as today |
| C0d | dual, none | none |
| C1 | per sample, sine-diagonal: S diag(d̂ + λ)⁻¹ Sᵀ | d̂ the mean diagonal of Sᵀ Kᵢ S over the batch, by Hutchinson probes in sine coordinates (about 10–30 batch products) |
| C2 | one mean kernel K̄ = mean of Kᵢ, in HODLR form, for every sample: (K̄ + λI)⁻¹ ⊗ I_B | peeling with b samples per probe (b ≪ B), at most 500 single-sample products |
| C3 | per-sample HODLR of each Kᵢ | peeling per sample; only if K0 finds the samples' kernels differ |
| C4 | Nyström of the whole batch matrix from ℓ columns, P's shift the system's c (CK0.4) | ℓ columns, (1 + 1/B)ℓ/2 batch products: 101 at ℓ = 200, B = 100 |
| C5 (draft 0.3) | a hierarchical matrix K̂ of the whole batch matrix, (K̂ + cI)⁻¹ | HODLR (or HSS, H²) over the B·s² index set, clustered over samples and grid points together, from batch products by peeling or randomised sampling (§5.2) |
| C6 (draft 0.3) | C4 + C5: C4's columns for the global leading directions, a hierarchical matrix of the remainder K − K̂_ℓ | C4's columns, then C5's construction on K − K̂_ℓ (one extra product per probe with the low-rank part, none of the network) |

C2 and C3 stay in the table as K0 measured them. **C5's tree** is the question CK0.5 answers
first. `ClusterTree::new` on the shape [B, s, s] already clusters samples and grid points
together, bisecting the axis of largest extent first (ties to the samples), so space before samples
at B < s and samples first at B ≥ s. The
alternative splits samples first, so the top-level blocks are whole cross-sample blocks Kᵢⱼ,
in index order or ordered by the forcings' distance. **C6's reason** is CK0.3's finding 2:
on the GN runs the samples' kernels share their leading direction (cosine 0.995–0.9996), a
direction that is global, which a hierarchical format pays for at every level and a few
Nyström columns take at once; what remains is local, the part HODLR compresses. Kernel
approximations of that form, a global low-rank part plus a local or hierarchical remainder,
exist for Gaussian-process and kernel regression matrices (§13); CK0.5 reads them first.

### 5.2 Construction and application

Draft 0.2's paragraph, for C2's K̄ (dropped with D3; C4–C6 below): λ changes every step, so a preconditioner must give (K̄ + λI)⁻¹ for any λ cheaply: in 2D,
K̄ (4,096², 134 MB in f64) is eigendecomposed once per refresh on the host (about
9n³ ≈ 0.6 TFLOP with eigenvectors), then every λ is a diagonal shift, applied densely on the
device. The HODLR form is how K̄ is *built from few products* (a dense K̄ needs 4,096
single-sample products per sample), not how it is applied (`shortcut: dense apply, 2D only;
3D needs HODLR or H² apply`). Refresh by D4's rule (§5.5), and count the construction's
products in `costs.json` with the step's.

C4 is applied in its own form, P⁻¹ = (λ_ℓ + c)U(Λ + c)⁻¹Uᵀ + (I − UUᵀ) (U, Λ the Nyström
factors, λ_ℓ the smallest of Λ), on the device, any c at no new cost. C5 cannot be applied densely: the whole batch matrix has 409,600 rows at B = 100
and s = 64, 1.3 TB in f64. It is applied as a HODLR solve of K̂ + cI on the host in f64
(`Hodlr::solve`, recursive Woodbury, with c added to the leaves), refactored when c changes
(each step) and applied once per CG iteration, the vector moved between device and host
(1.6 MB in f32 at that size). K̂ + cI must stay positive definite: a truncation error of K̂
above c can make it indefinite, which breaks preconditioned CG exactly at small λ. CK0.5
checks the smallest eigenvalue of K̂ + cI, scores an indefinite P as failing the case, and may
truncate so as to keep K̂ positive semidefinite. Where C5 lives in the trainer: `hmatrix/` is
behind `datagen` and nothing in `optim/`, `models/` or `training/` may import it, so C5's
`OutputPreconditioner` is implemented on the example side, behind `datagen`, and
`train_poisson` needs `--features datagen` for `c5|c6` only. That changes D6's "dense device apply in 2D" for C5 and C6
(D6a, signed off 2026-12-21).

### 5.3 Cost

A Gauss–Newton step at the baseline's settings uses 50–150 CG iterations (the cap-150 run
averages 98; its first steps 7–23). (Draft 0.2, for C2, dropped with D3:) C2's construction (at most 500 single-sample products,
about 5 batch products at B = 100) pays for itself if it saves 5 iterations over T steps.
The open question is staleness: how fast K̄ changes as θ moves. K0 can compare only the
runs' initial and final weights (the runs keep their weights only); K2 measures it along a
run.

C5's construction (draft 0.3) is in batch products, since each probe spans the whole index
set. `peel` needs 2(k + p)·levels + leaf size of them (§9): at k = p = 8 and leaves of 64
points, 320 at B = 16, s = 32 (16,384 rows, 8 levels) and 480 at B = 100, s = 64
(409,600 rows, 13 levels, the largest leaf 64 points: 32·13 + 64). k = 8 is the rank K0 measured at 1e-2, not at
the shift's accuracy (risk 6), so these are lower bounds: the count is linear in k + p, about
2·levels batch products per unit, 16 at B = 16 and 26 at B = 100. Over T = 10 steps it is
32–48 batch products per step, a fifth to nearly all of a step's 50–150 CG iterations: peeling pays only with a long
refresh, few levels or few CG iterations left. The HSS and H² sampling methods need fewer:
Levitt and Martinsson's HSS takes about 3k products of A and 3k of Aᵀ, independent of N, and
Yesypenko and Martinsson's H² a count independent of N (CK0.1, notes A11 and C7), at the
price of nested bases, whose ranks are larger than HODLR's. CK0.5 measures the count each
needs for the accuracy of §0.1, against C4's 101 at ℓ = 200.

### 5.4 Settings (D5)

Stage 3, s = 64: full batch on Phase 7's N = 100 subset 0 (the setting T6 measured, and small
enough for C3) and GN200 on N = 1,000; μ = 0 (GN200-D); CG cap 150. Draft 0.3: K0 found that
at μ = 0 training reaches λ = 1e-8, where no arm converged (CK0.4, findings 4 and 8), and
that the runs it measured trained at μ = 1e-4, which kept the shift at or above λ = 1e-5. D5
stays open, now with that in view: CK1.3's first runs use GN-D's own setting (N = 100,
full batch, μ = 1e-4), and K2's settings are decided at K1's gate with CK1.3's counts.

### 5.5 A path to a measured speed-up, and the refresh (draft 0.3)

**K1 beside CK0.5 (D9, signed off 2026-12-21).** C4 served at λ = 1e-2 (CK0.4), and GN-D's 25
steps never left λ ≥ 1.2e-2, GN200-D's first steps neither (CK0.4, finding 8). So K1 need not
wait for CK0.5: CK1.1 (the dual solve) and CK1.2 (C1 and C4) start at
once, and **CK1.3** trains with C4 at GN-D's setting (CG cap 50, as GN-D) against C0p and C0d, logging CG iterations per step, the damping, the
preconditioner's age and the construction's products. That is the first training run with
a preconditioner, and it is measured whatever CK0.5 finds. C4 serving at large λ only is then
visible per step: the log shows where along the run it stops paying. The gain CK1.3 can show
is bounded: GN-D's steps already take at most 50 iterations (43 on average, Phase 10 T4), and
C4's construction at ℓ = 200 adds about 10 batch products per step at T = 10. And μ = 1e-4
keeps the shift at or above 1e-4, so CK1.3 never reaches the λ = 1e-5 column K0's gate is
about: C5's value in training shows only at μ = 0, in K2. C5 and C6 join K1 (CK1.4) only if
CK0.5 passes K0's gate.

**The refresh (D4a, D4 amended).** λ changes every step and θ moves, so a preconditioner built
at step t₀ ages in two ways. The shift is handled exactly: C4 takes any c at no new cost, and C5
refactors K̂ + cI on the host each step, a cost in wall-clock rather than products (§5.2). The drift of K with θ is not, and K0 could not see it (final weights
only). Draft 0.2 fixed T ∈ {10, 50}. Draft 0.3 recommends a rule driven by CG's own counts,
as preconditioners are lagged and refreshed in Jacobian-free Newton–Krylov practice (Knoll and
Keyes; §13, to be read in CK0.5); the literature's alternatives, a limited-memory correction
from CG's Ritz pairs (Gratton, Sartenaer and Tshimanga, in Gauss–Newton data assimilation) and
interpolation between stored preconditioners across the parameter (Zahm and Nouy), are noted
below and in §13:
after each build, keep a reference count per decade of λ, the CG count of the first step in
that decade; rebuild when a step's count exceeds ρ = 1.5 times its decade's reference, or when
the preconditioner is T_max = 50 steps old, whichever comes first. A step in a decade with no
reference yet sets it and cannot trigger a rebuild, so a fall in damping, which raises the
count whether or not P is stale, does not by itself cause one. Between rebuilds, a correction from CG's own Ritz
pairs (a limited-memory preconditioner; `cg` computes the Lanczos coefficients internally but keeps
no Lanczos vectors, which Ritz pairs need) is the
cheap update to try if rebuilds turn out frequent; it is not in K1's scope. CK1.2 implements
the rule and the fixed T, and CK1.3 logs both, so D4 is revisited at K1's gate on measured
staleness.

### 5.6 K3: the preconditioners on the Navier–Stokes stall (draft 0.3, D13–D18)

The author made K3 a planned milestone on 2026-12-21 (D13): K1's best preconditioner (C4, or
C5 or C6 if CK0.5 passes) applied to Gauss–Newton on Navier–Stokes (`train_navier_stokes`,
`FNO<5>`, the chunked residual of the replication's CP4.4a), measured against the
replication objective's stall baseline: CP4.4b's Gauss–Newton and AdamW at seeds 42–44, and
P5's arms GN-200, GN-fixed and the hybrid (draft #322), on PETScML's four axes and wall clock.

**Entry bar (D14).** K3 starts only if K1's gate shows a speed-up on Poisson: in CK1.3 (or
CK1.4), the best preconditioned arm reaches the better unpreconditioned arm's (C0p's or
C0d's) final training Φ in at most 0.8 times its wall clock, the construction included, with
a test error 4 within 1.1 times. Otherwise K3 closes empty, recorded with CK1.3's counts.

**What changes from 2D Poisson.**

| | 2D Poisson (K0–K2) | Navier–Stokes (K3) |
| --- | --- | --- |
| Model, parameters | `FNO<4>`, 2,368,001 | `FNO<5>`, 6,558,377 (`fourier_3d.py`'s) |
| Input per sample | the forcing on 64 × 64 | 10 time steps, repeated to [64, 64, 40, 10] (CP4.3) |
| Output per sample, n | s² = 4,096 | 64 × 64 × 40 = 163,840: space-time, 40× Poisson's |
| One sample's kernel Kᵢ | 4,096², 134 MB in f64, built densely in K0 | 163,840², 215 GB in f64: never formed; ranks and κ by Lanczos and sampling only |
| Geometry of the index set | a square, Dirichlet (u = 0 on ∂Ω) | a 3D box in space-time, periodic in x and y (padded along t only, `examples/train/fourier_3d.rs`), anisotropic (t not like x, y) |
| Hierarchical format | HODLR (weak admissibility) suffices in 2D | 3D: H² with strong admissibility (§8 risk 3), periodic clusters in x, y |
| Batch and cross-sample coupling | B = 100 (N = 100, full batch) or 200 | full batch 1,000 in chunks of 50 (D7 of the replication), or GN-200; the cross-sample blocks unmeasured: CK3.1 measures their size by products at a few pairs, as CK0.3 did densely |
| Dual system against primal | 409,600 against 2,368,001 at B = 100 | 1.6e8 (25×) at full batch, 3.3e7 (5×) at GN-200: smaller than the primal only at B ≤ 40 |
| A CG iteration | seconds | about 4 passes (a central-difference JVP, a VJP): at 0.28 s a sample and pass (CP4.4's probe) about 19 min at full batch, 3.7 min at GN-200 |
| CG iterations a step | 50–150 (the baseline) | our Gauss–Newton 3–4 at the start (CP4.4's probe); PETScML's TR-GN 1–3 rising to 34 by step 14, LS-GN 100 at step 11 (CP4.2a, CP4.2b) |

Two consequences. **The form (D15):** at full batch and GN-200 the dual is the larger system,
so K3 applies C4 in its primal form: a Nyström approximation of G = JᵀJ from ℓ products
(JᵀJ and JJᵀ share their nonzero eigenvalues; NysNewton-CG, Rathore et al., arXiv:2402.01868,
CK0.1), P⁻¹ applied to the 6,558,377-vector (U at ℓ = 50 is 1.3 GB in f32). C5 and C6 have
no primal form (parameters have no spatial structure), so they enter K3 only in the dual
at a batch of at most 40, an arm GN-40, and only if CK0.5 passed. **The budget (D16):** a
product costs as much as a CG iteration, 19 min at full batch, so ℓ = 20 is about 6 h of a
24 h run and ℓ = 200 more than the run. K3's construction therefore reuses what CG already
computes, the Krylov vectors of the previous steps (the limited-memory preconditioner of
§5.5, 100 vectors 2.6 GB in f32), and adds sketched products only up to D16's budget; a
preconditioner pays only where CG takes many iterations, which CK3.1 measures first.

**Arms (D17).** The preconditioned Gauss–Newton (K1's best arm, in D15's form) at the
baseline's setting (full batch in chunks of 50, μ 1e-4, CG at most 100, Levenberg–Marquardt as
CP4.4b), at GN-200, and as Hybrid-1's second stage (from P5's AdamW weights at epoch 1);
GN-40 only if C5 or C6 passed CK0.5. Each is compared with its unpreconditioned twin from the
replication (CP4.4b's Gauss–Newton, P5's GN-200 and Hybrid-1), and all with AdamW and GN-fixed,
by steps at the top (test metric ≥ 0.56) and the first step below 0.5, as the replication
measures the stall, on the four axes and on wall clock (P5's CP5.10 figure).

**Cost on the VM** (two A100s, shared with the replication's P5; a Navier–Stokes Gauss–Newton
run capped at 24 h, the replication's D5): CK3.1 reuses CP4.4b's and P5's step files and the κ values of P5's CP5.6
(`lanczos` at about 3 saved weights on a 200-sample batch, about 2 h a point there), so it needs
no VM time of its own; at the full batch a point would cost about 9.5 h (30 products at 19 min),
measured only if CK3.1 finds the batch-200 values do not carry over; CK3.3 runs the
preconditioned Gauss–Newton at the baseline (full batch), at GN-200 and as the hybrid's second
stage, seed 42: 3 runs × 24 h = 72 GPU-h, and seeds 43–44 only for an arm that separates, up
to 216 GPU-h; GN-40 (if C5 or C6 passed) adds 24 to 72. The baseline runs are the
replication's and are not rerun.

**What stays optional (K4, D18).** The old K3: a successor proposal for 3D Poisson (H², strong
admissibility; the 3D objective's datasets) and Burgers (where G0 seed 42 stalls 3 steps;
the replication's P2 found its plateau 1–3 steps, H5). Nothing in K3 waits for it.

### 5.7 A 1D Burgers stage in K1 (draft 0.4, D19–D23)

The author's request of 2026-12-23: make the preconditioners concrete as algorithms with a
stated cost, and run them in Gauss–Newton training end to end, to a target test error, where a
run takes minutes to hours on the Mac rather than VM time. So far K0 measured stored kernels
offline (CK0.3–CK0.5), and the only training runs with a preconditioner are CK1.2b's smoke:
25 steps on 2D Poisson at s = 32, one per arm, which checked the wiring and compared nothing
(`docs/preconditioning/results/CK1.2b.md`). The stage is CK1.5 (§10), strictly first in 1D:
it runs before CK1.3 (D19 as changed by the author on 2026-12-23), and CK1.3's ℓ, refresh rule
and CG cap are chosen from its results. It is on 1D Burgers in
PETScML's setting, which the optimisers (CO1.1, CO1.3) and replication (P1, P2) objectives
already ran and measured.

**What it is for.** The arms' convergence and cost in real training: CG iterations per step,
each preconditioner's build and refresh products, seconds per step, and seconds and passes to a
target test error, against C0p, C0d and Adam, with the refresh rule (D4a) acting on a real
trajectory. It is fast enough to iterate the design (ℓ, the probes, the rule) before CK1.3
spends VM time.

**What it cannot show.**

- **The stall.** Burgers has none to remove: the Gauss–Newton solvers sit 0–6 steps on the
  plateau (replication P1–P2, H5: our G0 3–5, PETScML's TR-GN and LS-GN 0–3, LS-H 6), and G0 tracks their solvers step for step to
  1e-3 (CP2.4). The stage measures convergence and cost, not the stall; that is K3's, on
  Navier–Stokes.
- **The 2D or 3D structure.** 1D is the best case for hierarchical compression (points on a
  line: an off-diagonal block's rank does not grow with its interface), and one sample's
  kernel is 128 × 128, small enough to hold dense. A hierarchical or block result here does not
  carry to 2D Poisson (s² = 4,096 a sample) or 3D without measurement there.
- **K1's verdict.** K1's gate stays on CK1.3's counts, and D14's bar on CK1.3 (or CK1.4). The
  stage sets CK1.3's settings and informs K3's go; it decides neither alone.

**The order and what it delays (D19, changed 2026-12-23).** K1 runs CK1.5a (the timing probe
and C1f), then CK1.5b (the comparison and its report), then CK1.3, then K1's gate. CK1.3 waits
for CK1.5b; CK1.5c (C4b, D23) is conditional and holds nothing. The delay to CK1.3 is CK1.5a's
work (C1f, about 200 lines, and a probe of minutes) plus CK1.5b's runs. At an unmeasured t
seconds a batch product, a Gauss–Newton arm to 1e-3 takes about 6,000 t s, up to about
14,000 t s at the 100-step cap, plus 200 t s per C4 build. So at t = 1 s and N = 1,000 an arm is
about 1.7 h and seed 42 (four Gauss–Newton arms and A1) about 7–10 h; at D20's fallback N = 200,
about a fifth of that. Seeds 43–44, where the arms separate, multiply it by up to 3. The VM's
GPUs, busy with the replication's runs, are not needed for CK1.5, so the delay is Mac time
only.

**The setting (D20).** `train_burgers` with `RECIPE=petscml`: the first 1,000 samples, s = 128
(subsample 64), the FNO of 549,569 parameters with GELU, PETScML's squared loss. Gauss–Newton
at O1's D12 (full batch, CG cap 100, λ₀ = 1) at μ = 0 (G0): at μ = 1e-4 (G1) our Gauss–Newton
is trapped at 1.02e-2 (CO1.3), a weight-decay effect no preconditioner addresses. The output
space has m = B s = 128,000 entries against P = 549,569 parameters, so the dual is the smaller
system (0.23×), unlike Navier–Stokes (§2.4). Target test L² 1e-3: G0 reached it in 41–42 steps
on the VM (CP2.4). No Mac timing of our Burgers Gauss–Newton exists. A G0 step takes about 140
batch products (CP2.4: 137–141 oracle calls a step); at CP2.3's 1 s a product on the Mac, which
was PETScML's JAX code, that would be about 140 s a step, past D20's fallback of 120 s. So
CK1.5a measures a step first, and D20's fallback (N = 200) is the likely setting. A1 may miss
1e-3 within its 500 epochs (CO1.3: final 1.05e-3 on average, seeds 43 and 44 above 1e-3); then
its best test L² and the time to it are reported instead.

**The arms (D21–D23).**

| Arm | Form | Code it needs |
| --- | --- | --- |
| A1 | AdamW, PETScML's reference (CO1.1): lr 1e-3 halved every 100 epochs, batch 20 | none (`OPTIMIZER=adamw`) |
| C0p | primal, Hutchinson diagonal (D12's) | none (`OPTIMIZER=gauss-newton`) |
| C0d | dual, none | none (`GN_SOLVE=dual`) |
| C1f | C1 in 1D periodic form: each sample's block in the real Fourier basis of s points, the batch's mean diagonal there from Hutchinson probes | a 1D periodic variant of C1 and Burgers' grid in its literals: CK1.5a |
| C4 | Nyström of the whole batch kernel from ℓ = 200 columns, M = K̂ + cI, full batch, unshuffled (CK1.2b's decision (a)) | none (`GN_SOLVE=dual GN_OUTPUT_PRECONDITIONER=c4`) |
| C4b (optional, D23) | C4 plus the dense diagonal blocks of the Nyström remainder, one per sample | single-sample products and a block-Woodbury apply: CK1.5c, only if CK1.5b asks |

C1 as built (CK1.2a) is the 2D sine basis of a Dirichlet square, made for Poisson (§2.2); on
Burgers `train_burgers` refuses it (`GN_OUTPUT_PRECONDITIONER=c1 needs a 2D grid`). Burgers is
periodic, and the FNO's spectral layers act diagonally in the Fourier basis, so the natural
analogue is the real Fourier basis (cos and sin modes, orthonormal on s points). The appended
coordinate channel (`PositionalEmbedding::GridNd`) breaks translation equivariance, so a
sample's kernel is not circulant, and only the batch's mean diagonal is estimated there.
Whether the Burgers FNO's kernel is close to diagonal there is not measured (Phase 10 T6 measured the
Poisson kernel's sine diagonal only); CK1.5b's CG counts are that measurement.

C4b is the variant CK0.5 leaves open (its note: C4 with a hierarchical matrix of each sample's
own block of the remainder). In 1D a sample's block is s × s = 128 × 128 (64 KB in f32), so it
is held dense, not hierarchically: the hierarchical block is the 2D form, for CK1.4 or a
successor. In exact arithmetic C4's Nyström remainder K − K̂ is positive semidefinite (dropping
eigenvalues of W or FᵀF only lowers K̂), so its diagonal blocks are, and
M = K̂ + blockdiag(Kᵢᵢ − K̂ᵢᵢ) + cI is positive definite. In training it is not guaranteed: K̂
comes from batch products and Kᵢᵢ from single-sample ones, both in f32 with finite-difference
JVPs (relative error about 1e-5 of ‖K‖, with λ₁ from 20 to 1e4, §0.1), so a block difference
can be indefinite by more than c at λ = 1e-5, the regime D23 is about. C4b therefore
eigendecomposes each block difference, symmetrised, and clamps its negative eigenvalues to 0,
as CK0.5 found it must keep K̂ + cI definite.

**The algorithms and their cost.** Symbols: B samples, s points a sample, m = B s outputs, ℓ
columns, k ≤ ℓ kept Nyström directions, q probes. A *batch product* is one K v = J(Jᵀv) over
the batch: a VJP and a finite-difference JVP, 3 forwards and 1 backward, the cost of a CG
iteration. Memory in f32.

- **C1f.** *Build:* F, the s × s orthonormal real Fourier basis; q Rademacher probes z (m
  entries); for each, K(F z) and then d̂ += (Fᵀ K F z) ⊙ z per sample; d̂ = the mean over probes
  and samples, clamped at 0 (s values). Cost: q batch products, plus 2q transforms of O(B s²)
  (dense F; O(B s log s) by FFT). Memory: s² + s. *Apply,* once per CG iteration:
  M⁻¹r = F diag(d̂ + c)⁻¹ Fᵀ r on each sample, O(B s²). *Refresh:* a new d̂, q batch products;
  a new c costs nothing.
- **C4** (`Nystrom::build`, as implemented). *Build:* ℓ distinct columns of K, C = K E (ℓ batch
  products); W = the rows of C at those columns; F = C U_W diag(w)^(−1/2); FᵀF = Q Λ Qᵀ on the
  host in f64; U = F Q Λ^(−1/2). Cost: ℓ batch products, O(m ℓ²) on the device, O(ℓ³) on the
  host. Memory: at most 2 m ℓ values during the build (C and F, then F and U): 205 MB at
  m = 128,000, ℓ = 200; U alone, m k, kept. *Apply:*
  M⁻¹r = U((Λ + c)⁻¹ − c⁻¹)Uᵀr + r/c, two products with U, O(m k). *Refresh:* a new build, ℓ
  batch products; a new c costs nothing.
- **C4b (optional).** *Build:* C4's, then each sample's block Kᵢᵢ = JᵢJᵢᵀ from s products on
  that sample alone, minus C4's block (U Λ Uᵀ)ᵢᵢ, symmetrised and eigendecomposed,
  Rᵢ = Vᵢ diag(ρᵢ) Vᵢᵀ with negative ρᵢ clamped to 0, O(B s³). A single-sample product is about
  1/B of a batch product if cost scales with the batch, so all B blocks are about s = 128 batch
  products; but they are B s = 128,000 separate calls whose overhead may dominate, which CK1.5c
  measures. Cost: ℓ + s batch products and O(B s³) arithmetic. Memory: B s² values (65 MB) plus
  C4's. *Apply* by Woodbury with D = blockdiag(Vᵢ diag(ρᵢ + c) Vᵢᵀ):
  M⁻¹r = D⁻¹r − D⁻¹U(Λ⁻¹ + UᵀD⁻¹U)⁻¹UᵀD⁻¹r, O(B s² + m k). *Refresh:* a new c changes only
  ρᵢ + c, so each step recomputes D⁻¹U and the k × k matrix Λ⁻¹ + UᵀD⁻¹U, O(B s² k + k³), no
  products and no new factorisation; a new build when D4a's rule asks.

A build pays off when the products it costs are fewer than the CG iterations it saves before
the next one. With ℓ = 200, C4 must save 200 CG iterations over its life: about 4 a step if it
lasts D4a's 50 steps, 20 a step if it lasts 10.

**Reruns and replans.** None of the existing tasks, results or runs, in any objective, is
rerun because of the stage:

- CK0.3–CK0.5 measured 2D Poisson kernels offline; a 1D result does not carry to them (above),
  so they stand.
- CK1.2b's smoke runs checked the wiring; the stage uses that wiring unchanged.
- CK1.3 is replanned, not rerun (it has not run): it waits for CK1.5b, and its ℓ, refresh rule
  and CG cap are chosen from CK1.5's results (D19 as changed). Its arms, its 2D Poisson setting
  otherwise and the VM stay. If the chosen CG cap is not GN-D's 50, CK1.3's C0p and C0d run at
  the chosen cap too, and Phase 10 T4's GN-D (cap 50) is then a reference, not a like-for-like
  arm.
- The optimisers' CO1.1 and CO1.3 and the replication's P1–P2 Burgers runs are cited (G0's 41–42
  steps to 1e-3, A1, G1's trap at 1.02e-2), not rerun: they ran on the VM in cuda, so the stage
  measures its own C0p and A1 on the Mac and compares its arms only with each other.
- K3 (CK3.1–CK3.3) and its bar D14 are unchanged: D14 judges CK1.3 (or CK1.4), not CK1.5.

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
  `GN_OUTPUT_PRECONDITIONER=c1|c4` (and `c5|c6` if CK0.5 passes; draft 0.2's `c2|c3`
  dropped with D3), `GN_PRECOND_REFRESH`; run names `_dual_<arm>`.
- Draft 0.3, for C5 and C6 in CK0.5: a tree over the batch index set, `ClusterTree::new` on
  [B, s, s] as it stands, and if CK0.5's plan asks for samples split first, a new
  constructor beside `new` (no change to `new`, so CK0.2's tests and the side track's fits
  are unchanged); `peel` on batch products as it is; a randomised HSS or H² construction only
  if CK0.5's reading and its first measurements ask for one. `ntk_study` gains the arms, as
  CK0.4 added `nystrom`.

## 7. Cost (initial estimates)

| Item | Estimate |
| --- | --- |
| K0, the NTK study | one sample's Kᵢ dense at s = 32 (1,024 products) and s = 64 (4,096), for 3 runs and 4 samples; Mac (flex or Metal), about a day |
| K2 | 2 settings × 5 arms × 3 seeds = 30 runs × 0.82 h (B) ≈ 25 GPU-h, two A100s about half a day (draft 0.3: D3a gives 4 arms, 24 runs, or 6 with C5 and C6, 36 runs ≈ 30 GPU-h) |
| Device memory | the preconditioner dense, 67 MB in f32 at s = 64 (C2's); draft 0.3: C4's U at B = 100, s = 64, ℓ = 200 is 328 MB in f32; C5 on the host |
| CK0.5 (draft 0.3) | CK0.4's batch kernels reused (B ≤ 16 at s = 32, `runs/2d_poisson_ntk_nystrom/`), the trees and ranks from dense, then the constructions from products of the stored matrix; Mac, a day or two. Beyond B = 16 the dense matrix hardly fits (B = 32 is 8.6 GB in f64, about 12 GB of the Mac's 16 GB with CK0.4's overhead), so larger B is measured matrix-free, through the network's products, or not at all (CK0.5's plan) |
| CK1.3 (draft 0.3) | 3 arms (C0p, C0d, C4) at GN-D's setting, one seed first; on the VM at the author's go, as Phase 10 T4's GN-D |
| CK1.5 (draft 0.4, §5.7) | Mac only. CK1.5a: a 3-step timing probe per arm and about 200 lines (C1f, Burgers' grid in its literals). CK1.5b: 5 arms at seed 42 to test L² 1e-3 or 100 steps (A1 to 500 epochs), seeds 43–44 only where arms separate. A G0 step is about 140 batch products (CP2.4); at an unmeasured t seconds a product, a Gauss–Newton arm to 1e-3 (41–42 steps on the VM) is about 6,000 t s, up to about 14,000 t s at the 100-step cap, plus 200 t s per C4 build; at t = 1 s (CP2.3's figure for PETScML's code) about 1.7 h an arm and 7–10 h for seed 42 at N = 1,000, about a fifth of that at D20's fallback N = 200. CK1.5c (C4b, optional): about 300 lines and one more arm |
| K3 (draft 0.3, Navier–Stokes) | CK3.1 none (CP5.6's κ reused; about 9.5 GPU-h a point at full batch if needed); CK3.3 72 GPU-h at seed 42 (3 runs at the 24 h cap), up to 216 with seeds 43–44, GN-40 24–72 more; the baseline runs are the replication's (§5.6) |

## 8. Risks

1. **Construction against savings.** If C2 needs many more than 500 products, or K̄ goes
   stale within a few steps, it cannot pay for itself; then C1 (sine-diagonal) is the
   result, which is still a finding. (Draft 0.3: the same holds for C4–C6; risks 7 and 8.)
2. **Finite-difference JVPs in the dual CG.** The dual system's symmetry rests on J(Jᵀy)
   being consistent; adjoint errors reach 1e-3 during a run (Section 3). CG may stall or
   break down; K1's tests measure it; flexible CG is the fallback.
3. **Weak admissibility in 2D.** HODLR ranks of neighbouring blocks grow like √n: harmless
   at a preconditioner's accuracy in 2D (K0 measures it), fatal in 3D, hence H² in K3 and K4.
4. **The cross-sample blocks.** A block-diagonal preconditioner ignores Kᵢⱼ, i ≠ j; if they
   carry much of the spectrum, CG still needs many iterations. K0 measures their size for a
   few pairs. (Draft 0.3: they do, 0.67–0.99 the size of the diagonal ones; hence C4–C6.)
5. **Prior art** in dual natural-gradient methods for PINNs; CK0.1 checks, and the claims are
   scoped to neural operators and hierarchical preconditioners.
6. **C5's accuracy at small shift** (draft 0.3). An error below Bλ is 5e-5 to 1e-7 of one
   sample's λ₁ at λ = 1e-5 (§0.1), and about B times tighter relative to the whole batch
   matrix, whose norm is about B·λ₁ (the leading direction is shared; CK0.3's 4-sample
   check): about 5e-7 to 1e-9; ranks were measured only at 1e-1 and 1e-2 and may grow fast below. CK0.5
   measures the ranks from dense first, before any construction, so a format that cannot reach
   the shift's accuracy at a useful rank is known in hours. At λ = 1e-8 one sample's kernel
   has 860–1,712 eigenvalues above the shift, and C5 may fail there as C4 did.
7. **C5's construction cost** (draft 0.3): peeling over 8–13 levels costs a fifth to nearly all of
   a step's CG iterations at T = 10 (§5.3); the refresh rule (§5.5) and the HSS or H²
   sampling methods are the answers to measure.
8. **Staleness** (draft 0.3): K0 saw final weights only; CK1.3 is the first measurement.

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

Milestones K0–K4 (K0–K3 until 2026-12-21; K4 the old optional K3, D18), tasks `CK<m>.<n>` (D0). Each task's plan is written when it starts.

- **K0, feasibility (Mac).**
  - CK0.1 Literature check: Section 2.3, and any preconditioned dual Gauss–Newton or NTK
    analysis for neural operators (plain HTTP or Orca's browser).
  - CK0.2 The HODLR core (`hmatrix/`: tree, format, apply, solve, peel), with Section 9's
    tests.
  - CK0.3 The NTK study: Kᵢ dense for 4 samples at s = 32 and 64 from the three runs of
    Section 3; HODLR ranks at 1e-1 and 1e-2; the spread between samples' kernels and the
    size of a few cross-sample blocks; κ of K + λI under C1, C2 and C3; the products C2's
    peeling needs, 2(k + p)·levels + leaf size (Section 9).
  - CK0.4 (added 2026-12-16, D3) Nyström of the whole batch, C4, against ℓ and B.
  - CK0.5 (draft 0.3) C5 and C6: first the literature on hierarchical and hybrid
    approximations of a kernel over a product index set, and on preconditioner refresh for
    sequences of systems; then, on CK0.4's batch matrices (s = 32, B = 4, 8, 16, and beyond
    if memory allows or matrix-free), the HODLR ranks of the whole batch matrix under both
    trees at tolerances down to the shift (Bλ/‖K‖), then κ and CG iterations of C5 and C6
    at λ = 1e-2, 1e-5 and 1e-8 against none, C1 and C4 (ℓ ≤ 200) on the runs' residuals,
    with the construction's batch products against the 50–150 CG iterations of a step.
  - **Gate (draft 0.2, recorded):** go on if HC1 holds and C2 lowers κ at least 10× below C1
    with at most 500 products. Not met (CK0.3); C4 then served in part (CK0.4).
  - **Gate (draft 0.3, D10):** CK0.4's rule (its plan, fixed in 2768263), applied to C5 and
    to C6 in C4's place, with three changes: the rival is the cheapest of none, C1 and C4 at
    ℓ ≤ 200; condition 1 reads κ(rival)/κ(C5) ≥ 10; and the construction is one setting
    (tree, k, p, leaf size, or the sampling method's parameters) the same at every B, its
    cost A the batch products counted at each measured B and, for condition 3 at B = 100,
    peel's formula at B = 100's levels (or the sampling method's count there); T = 10 as in
    CK0.4; a randomised construction scored by the worst of 3 seeds, as C4's draws. **C5 (or
    C6) joins D3's arms if it serves every case of λ = 1e-5 that needs a preconditioner**, the
    median damping of GN200-D's steps, where C4 failed on the GN runs; λ = 1e-8 is reported, not required. CK0.5's
    plan restates the rule before any measurement, as CK0.4's did. Whatever the verdict, K0
    closes with CK0.5, and K1 is not held (D9).
- **K1, the output-space solve** (started beside CK0.5, D9). CK1.1 `cg_dual` and the step,
  with the equality test; CK1.2 the preconditioners C1 and C4, D4's refresh rule and cost
  counting; CK1.3 the first training runs with a preconditioner (C4 against C0p and C0d at
  GN-D's setting); CK1.4 C5 and C6, only if CK0.5 passes K0's gate; since draft 0.4 (D19,
  §5.7) CK1.5, the 1D Burgers stage on the Mac, before CK1.3 (D19 as changed 2026-12-23):
  CK1.5a the timing probe and C1's periodic form, CK1.5b the runs to a target test error, from
  which CK1.3's ℓ, refresh and CG cap are chosen, CK1.5c (optional, D23) C4b. K1's order:
  CK1.5a, CK1.5b, CK1.3, then K1's gate.
- **K2, the experiment (VM)** and `docs/preconditioning/results.md`: HC2, HC3 (and HC4's
  training half if C5 joins).
- **K3, the Navier–Stokes stall (VM; D13–D17; §5.6).** CK3.1 where a Navier–Stokes step's
  cost is (CG counts and κ from the replication's runs and saved weights); CK3.2 the
  preconditioner on `train_navier_stokes`; CK3.3 the runs against the stall baseline.
  *Entry (D14):* K1's gate shows the speed-up below. *Gate:* the four axes and wall clock
  judged against CP4.4b's seeds and P5's arms.
- **K4 (optional)** a successor proposal: 3D Poisson with H², and Burgers (K3's old scope).

## 11. Alternatives considered

- **The sine-diagonal preconditioner alone (C1).** Cheap and suggested by T6; it is an arm,
  and the result if the hierarchical form adds nothing.
- **A dense kernel from 4,096 products per refresh.** Possible on one sample in 2D; too
  costly per refresh, and impossible in 3D. K0 uses it as the reference.
- **Parameter-space preconditioners** (Kronecker factors, the Hutchinson diagonal): the
  latter is arm C0p; the former is the optimisers objective's.
- **HSS or H² from the start.** More capable, more code; HODLR is the smallest format that
  tests the idea in 2D. (Draft 0.3: over the whole batch, HSS and H² sampling may cost fewer
  products than peeling, §5.3; CK0.5 decides whether one is needed.)
- **Stop at K0** (CK0.4's option (c), the author's decision of 2026-12-18, reversed
  2026-12-21): it would record that the hierarchical format failed, though K0 tested it only
  in block-diagonal form, and leave the cross-sample structure, the one K0 found decisive,
  untested in hierarchical form; and no training run with a preconditioner would exist.
- **C4 alone** (CK0.4's option (a)): D9's K1 is that, and it is kept; draft 0.3 adds C5 beside
  it rather than in place of it.
- **C4 at a larger ℓ** (CK0.4's option (b), ℓ = 800 served GN200-D at λ = 1e-5): 400 batch
  products per construction at B = 100, and still nothing at λ = 1e-8; C6 is the cheaper form
  of the same idea if the remainder is local.

## 12. Decisions needed

Draft 0.4 adds D19–D23 (§5.7), signed off by the author 2026-12-23, as recommended. D0, D1 and D6 signed off by the author 2026-12-14, as recommended; D3 and D4 2026-12-16; D8,
the reopening, 2026-12-21; D2, D5, D7, D3a, D4a, D6a and D9–D12 signed off 2026-12-21 (the
author), as recommended. D13, K3 on Navier–Stokes, requested by the author 2026-12-21; D14–D18 signed off 2026-12-21 (the author), as recommended. The roadmap's table (`docs/preconditioning/roadmap.md`)
records each when it is taken, with the answers given so far.

| # | Decision | Recommendation |
| --- | --- | --- |
| D0 | The objective's name, folder and IDs | "NTK preconditioning", `docs/preconditioning/`, milestones K0–K3 (κ, the condition number; K0–K4 since 2026-12-21, D18), tasks `CK<m>.<n>` |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64, as Phases 5–10 and O0 |
| D2 | Formulation | the output-space step, opt-in (`GaussNewtonConfig::solve`), primal by default |
| D3 | Arms | C0p, C0d, C1, C2; C3 if K0 asks |
| D4 | Refresh | T ∈ {10, 50} |
| D5 | Settings | full batch on N = 100 subset 0, and GN200 on N = 1,000; μ = 0 (draft 0.3: decided at K1's gate with CK1.3's counts, §5.4) |
| D6 | Format and code | HODLR, own code, host f64, ndarray and LAPACK behind `datagen`; dense device apply in 2D |
| D7 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HC1–HC3 as written (draft 0.3: and HC4's) |
| D3a (draft 0.3) | Arms, D3 amended | C0p, C0d, C1 and C4 (ℓ ≤ 200, P's shift the system's c) in K1 now; C5 and C6 added by CK1.4 only if CK0.5 passes K0's gate (D10); C2 and C3 stay dropped |
| D4a (draft 0.3) | Refresh, D4 amended | rebuild when a step's CG count exceeds 1.5 times the first count after the last build in the same decade of λ (no reference yet, no trigger), or at 50 steps; fixed T = 10 logged beside it in CK1.3; revisited at K1's gate |
| D6a (draft 0.3) | Applying C5 and C6, D6 amended | a HODLR solve of K̂ + cI on the host in f64, refactored when c changes, once per CG iteration, kept positive definite; implemented on the example side behind `datagen`, so nothing in `optim/` imports `hmatrix/`; C1 and C4 stay on the device |
| D8 (draft 0.3) | Reopening | signed off 2026-12-21 (the author): CK0.4's option (c) of 2026-12-18 reversed; C5, CK0.5, a path to a measured speed-up, K0's gate rewritten |
| D9 (draft 0.3) | K1 beside CK0.5, with C4 | yes: CK1.1–CK1.3 start once signed off, needing D2, D3a and D4a but not K0's gate; CK1.3 at GN-D's setting (N = 100 subset 0, full batch, μ = 1e-4, CG cap 50), C4 against C0p and C0d, one seed, on the VM at the author's go |
| D10 (draft 0.3) | K0's gate | §10: CK0.4's rule with the rival the cheapest of none, C1 and C4, condition 1 against that rival, one construction setting at every B, its products as counted (peel's formula at B = 100), T = 10, worst of 3 seeds; C5 or C6 joins D3 if it serves every case of λ = 1e-5 that needs a preconditioner; K0 closes with CK0.5 either way |
| D11 (draft 0.3) | The hybrid C6 in CK0.5 | yes, measured on the same matrices as C5, since the GN runs' kernels share one global leading direction (CK0.3, finding 2) |
| D12 (draft 0.3) | CK0.5's batch sizes | B = 4, 8 and 16 on CK0.4's dense matrices; beyond 16, B = 32 matrix-free through the network's products (CG counts, κ by Lanczos), only if one batch product takes under a minute on the Mac; otherwise CK0.4's extrapolation to B = 100 |
| D13 (draft 0.3) | K3 a planned milestone on Navier–Stokes | requested 2026-12-21 (the author): K1's best preconditioner on Gauss–Newton on Navier–Stokes against the replication's stall baseline, conditional on K1's gate |
| D14 (draft 0.3) | K3's entry bar | K1's gate: the best preconditioned arm of CK1.3 (or CK1.4) reaches the better unpreconditioned arm's final Φ in ≤ 0.8× its wall clock, construction included, test error 4 within 1.1×; otherwise K3 closes empty |
| D15 (draft 0.3) | K3's form | C4 in its primal form (Nyström of JᵀJ) at full batch and GN-200, where the dual is 25× and 5× the primal; C5 or C6 only in the dual at a batch ≤ 40 (GN-40), if CK0.5 passed |
| D16 (draft 0.3) | K3's construction budget | the previous steps' CG Krylov vectors first (no products); sketched products at most 10 per build at full batch (about 3 h) and 50 at GN-200 (about 3 h); rebuilt by D4a's rule; skipped where CK3.1 finds CG below 10 iterations a step |
| D17 (draft 0.3) | K3's arms, seeds and comparison | §5.6: the baseline, GN-200 and Hybrid-1's second stage, preconditioned, seed 42 first, seeds 43–44 only where an arm separates; against CP4.4b's seeds and P5's arms, reused; the four axes and wall clock |
| D18 (draft 0.3) | K4, the old K3 | optional: a successor proposal for 3D Poisson with H² and Burgers; nothing in K3 waits for it |
| D19 (draft 0.4) | A 1D Burgers stage in K1 | yes: CK1.5 (§5.7) on the Mac, beside CK1.3, needing CK1.2b (merged) and D19–D22; it holds neither CK1.3 nor K1's gate; if it finishes first, CK1.3's ℓ and refresh may be chosen from its counts. Alternative: none, and CK1.3 on the VM is the first comparison. signed off 2026-12-23 as recommended; changed the same day by the author: CK1.5 before CK1.3 (CK1.3 needs CK1.5b; its ℓ, refresh rule and CG cap are chosen from CK1.5's results) |
| D20 (draft 0.4) | CK1.5's setting | `train_burgers` `RECIPE=petscml` (N = 1,000, s = 128, 549,569 parameters); Gauss–Newton at D12 but μ = 0 (G0; G1 is trapped at 1.02e-2, CO1.3); target test L² 1e-3, at most 100 steps; seed 42, then 43 and 44 only where the best preconditioned arm's time to target is outside 0.8–1.25× C0d's; Mac, Flex or Metal, whichever CK1.5a's probe finds faster. Fallback if a C0d step takes over 120 s: N = 200 by an `N_TRAIN` override (a few lines in CK1.5a) at the same s and target. Alternatives: G1 (μ = 1e-4), or s = 64 (`SUBSAMPLE=128`) |
| D21 (draft 0.4) | C1 on Burgers | C1f, the periodic form (each sample's block in the real Fourier basis of s points, the batch's mean diagonal from q = 20 probes; built in CK1.5a, about 200 lines in `optim/gauss_newton/output.rs` (its factors in `GaussNewtonState`'s output bytes, older checkpoints still loading), `examples/train/common/` and `examples/train/burgers.rs` (the grid from `SUBSAMPLE`, not a literal 128)). Alternative: no C1 arm on Burgers |
| D22 (draft 0.4) | CK1.5's first-order reference | A1, AdamW at PETScML's reference (CO1.1), run on the Mac to the same target, at most 500 epochs; the VM's CO1.3 runs cited, not compared directly. Alternative: cite CO1.3's A1 only |
| D23 (draft 0.4) | C4b, C4 plus dense per-sample blocks of the remainder | not now: CK1.5c only if CK1.5b shows C4 at λ ≤ 1e-5 taking more than half of C0d's CG iterations a step (C4 failing by λ, as in CK0.4); if G0's λ never falls to 1e-5 on Burgers, C4b stays untested here and the variant is left to 2D. Dense in 1D, hierarchical blocks being 2D's. Alternative: build it in CK1.5a regardless |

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

All the external references are from memory, unverified until CK0.1. CK0.1's note
(`docs/preconditioning/tasks/CK0.1.md`) verified or corrected them; its corrections go into
the next draft at K0's gate. Its further reading includes the low-rank baseline (Frangella,
Tropp and Udell, arXiv:2110.02820; Díaz et al., arXiv:2304.12465), the products-only
constructions (Chen et al., arXiv:2407.04686; Levitt and Martinsson, arXiv:2205.02990 and arXiv:2205.03406;
Yesypenko and Martinsson, arXiv:2311.01451) and Ding, Kondor and Eskreis-Winkler's
multiresolution kernel approximation (arXiv:1708.02183).

Draft 0.3 adds, from memory and unverified until CK0.5's reading:

- Hybrid global low-rank plus local or hierarchical kernel approximations: J. Chen, H. Avron,
  V. Sindhwani, hierarchically compositional kernels (JMLR, 2017; CK0.1 searched for it but
  did not open it); R. Wang, Y. Li, M. W. Mahoney, E. Darve, block basis factorization for
  kernel matrices (SIAM J. Matrix Anal. Appl., 2019).
- Preconditioners for sequences of systems: D. A. Knoll, D. E. Keyes, Jacobian-free
  Newton–Krylov methods (J. Comput. Phys., 2004), on lagging the preconditioner; S. Gratton,
  A. Sartenaer, J. Tshimanga, limited-memory preconditioners from CG's Ritz pairs, used in
  Gauss–Newton data assimilation (SIAM J. Optim., 2011); M. L. Parks, E. de Sturler et al.,
  Krylov subspace recycling (SIAM J. Sci. Comput., 2006); O. Zahm, A. Nouy, interpolation of
  inverse operators for preconditioning parameter-dependent equations (SIAM J. Sci. Comput.,
  2016).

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
- Draft 0.3, 2026-12-21: the reopening (the author, 2026-12-21, D8), reversing CK0.4's option
  (c) of 2026-12-18. New: Section 0 (K0's findings and the reopening), HC4, §2.4 (the
  replication's Navier–Stokes stall), arms C4–C6 (§5.1), C5's application and construction
  cost (§5.2, §5.3), §5.5 (K1 beside CK0.5, CK1.3, the refresh rule), CK0.5, CK1.3 and CK1.4
  and K0's rewritten gate (§10), risks 6–8, three alternatives (§11), the references to read
  in CK0.5 (§13). §6, §7 and risks 1 and 4 updated, HC2 generalised.
  Decisions: D8 signed off; D2, D5 and D7 open, no longer moot; D3a, D4a and D6a (the
  amendments of D3, D4 and D6) and D9–D12 new, open. CK0.1's corrections are still for K0's gate.
- Sign-offs to draft 0.3, 2026-12-21: D2, D5, D7, D3a, D4a, D6a and D9–D12 signed off by the
  author, as recommended; no other change.
- Addition to draft 0.3, 2026-12-21 (the author's request of the same day, D13): K3 becomes
  a planned milestone, the preconditioners on the Navier–Stokes stall (§5.6: what changes
  from 2D Poisson, the form, the budget, the arms, the VM cost), conditional on K1's gate
  (D14); the old K3 becomes the optional K4 (D18). §1.2, §1.3, §2.4, §7, §8 risk 3 and §10
  updated. Decisions D13 (the request, recorded) and D14–D18 (open).
- Sign-offs to the addition, 2026-12-21: D14–D18 signed off by the author, as recommended; no
  other change.
- Draft 0.4, 2026-12-23 (the author's request of the same day): §5.7, a 1D Burgers stage in K1
  (CK1.5) with C1f, C4 and the optional C4b, each preconditioner's build, apply and refresh with
  its cost in s, B and ℓ, what the stage cannot show, and the reruns it causes (none); §7 and
  §10 updated; decisions D19–D23 (open). §5's other subsections and §13 untouched (CK0.5's
  corrections for K0's gate stay separate).
- Sign-offs to draft 0.4, 2026-12-23: D19–D23 signed off by the author, as recommended; no
  other change.
- Change to D19, 2026-12-23 (the author, after its sign-off): strictly 1D first. CK1.5 runs
  before CK1.3; CK1.3 needs CK1.5b, and its ℓ, refresh rule and CG cap are chosen from CK1.5's
  results; K1's gate follows CK1.3 as before; CK1.5c stays conditional and holds nothing. §5.7
  (the order, the delay and its cost, the replan of CK1.3) and §10 updated.
