# CK0.1 Literature check

Started 2026-12-14 on `preconditioning/ck0-1`. Roadmap: "**CK0.1 Literature check.** No
code. Proposal §2.3, and any preconditioned dual Gauss–Newton method or NTK analysis for
neural operators; the side track's §2.2 (its proposal checks its references here); every
reference of both proposals' §13, from memory until now, verified or corrected. […] Added
2026-12-14 (the author): the sampling methods of (ii), the hierarchical-matrix sampling
methods of the side track's CF0.2 question (ii)." Proposal: §10 (K0); §2.3, §8 risk 5, §13;
side track `docs/design/fitted-residual-preconditioner.md` §2.2, §5.2, §13, and its roadmap's
CF0.2 question (ii).

## Goal
Verify every external reference of both proposals, find the closest prior work to each
objective, and survey hierarchical-matrix construction from samples, so that K0's gate and
the side track's D10 rest on read sources.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
- Roadmap: "a reading note per reference (`docs/preconditioning/tasks/CK0.1.md`), the
  closest prior work stated, and the proposals' corrections listed for K0's gate."
- Proposal §8 risk 5: "Prior art in dual natural-gradient methods for PINNs; CK0.1 checks,
  and the claims are scoped to neural operators and hierarchical preconditioners."
- The author's brief (2026-12-14): cite only what was read; mark anything that could not be
  opened.

## Read first
- Both proposals' §2 and §13; the side track's §5.2; both roadmaps.
- `docs/poisson2d/phase10/conditioning.md` (what T6 found, for the NTK questions).

## Changes
Docs only: this file (the reading notes, below the plan), the roadmap tick and status line,
`progress.md`, and one sentence in the side track's roadmap (CF0.2's question (ii) points
at the answer). The proposals are not edited: their corrections are listed here for K0's gate
and put to the author in the PR.

## Method
- Each reference is checked against a primary record read over plain HTTP: the arXiv
  abstract page or API, the publisher's or DOI landing page (Crossref API), the author's
  page, or a web.archive.org copy. No browser on the author's Chrome.
- Each note gives: the verified citation (authors, title, venue, volume, pages, year,
  arXiv id, DOI), what was read (abstract only, or full text), what it says that the
  proposals rely on, and the correction if any.
- Searches (arXiv API, Crossref, Semantic Scholar API, web search) for: (a) preconditioned
  output-space (dual, kernel, Woodbury) Gauss–Newton or natural gradient, above all with a
  hierarchical or structured preconditioner; (b) NTK analyses of neural operators (FNO,
  DeepONet); (c) hierarchical-matrix construction from matrix–vector products or from
  input/output samples (peeling, randomized HSS/HODLR/H², sketching, operator learning with
  rank structure), and whether fixed data pairs can replace designed probes; (d) learned or
  fitted preconditioners for residual losses.
- Every finding is labelled by what was read: **full text**, **abstract**, or **could not
  open** (with the reason).

## Tests that prove it
None (no code). The check is the independent plan review of each note against its source.

## Checks
No Rust check: docs only (CI's `changes` job skips the Rust jobs).

## VM runs
None.

## Constraints and risks
Constraint 1: nothing touched outside `docs/` (`docs/preconditioning/`, one sentence in
`docs/fitted-residual/roadmap.md`). Risk: paywalled full texts;
then the note says abstract only.

## Pending runs
None.

## Open questions
1. Whether CK0.3 should also measure κ under a Nyström preconditioner of K̄ (D-NGD's; note
   A3 below), so that D3 can take a Nyström arm beside C1. Put to the author in the PR.
   Answered 2026-12-15 (the author): yes; added to CK0.3's roadmap line.

# Reading notes (2026-12-14)

Read over plain HTTP: arXiv abstract, HTML and PDF pages, the arXiv API, Crossref, OpenReview,
proceedings indexes, and web.archive.org copies of Springer pages (Springer and SIAM refuse
plain HTTP). DBLP and Semantic Scholar refused automated requests. **Read** says what was
opened: *full text* (the arXiv version unless stated), *abstract*, or *metadata*
(Crossref only). "(Crossref)" marks a field seen only in Crossref.

## A. The references of the NTK preconditioning proposal (§2.3, §13)

**A1. Jacot, Gabriel, Hongler 2018.** Arthur Jacot, Franck Gabriel, Clément Hongler, "Neural
tangent kernel: convergence and generalization in neural networks", Advances in Neural
Information Processing Systems 31 (NeurIPS 2018), pp. 8571–8580 (from arXiv's journal
reference). arXiv:1806.07572. *Read:* full text. Defines Θ = Σ_p ∂_{θ_p}F ⊗ ∂_{θ_p}F, which is
J(x)J(x′)ᵀ evaluated at x and x′. The paper never writes it in that form. Θ depends on θ and
is constant only in the infinite-width limit. *Correction:* none (add the volume and pages).

**A2. Wang, Yu, Perdikaris 2022.** Sifan Wang, Xinling Yu, Paris Perdikaris, "When and why
PINNs fail to train: a neural tangent kernel perspective", J. Comput. Phys. 449, 110768
(2022). DOI 10.1016/j.jcp.2021.110768 (Crossref). arXiv:2007.14527. *Read:* full text. Its
Algorithm 1 sets the loss weights from NTK *traces*, λ_b = Tr K / Tr K_uu (eqs. 6.5–6.6); the
abstract speaks of eigenvalues. It rebalances loss terms and preconditions no solve.
*Correction:* "by the kernel's eigenvalues" should read "by ratios of the kernel's traces".

**A3. Jnini, Vella 2025 (D-NGD).** Anas Jnini, Flavio Vella, "Dual natural gradient descent for
scalable training of physics-informed neural networks", Transactions on Machine Learning
Research (10/2025), OpenReview GDHVRy6SDd. arXiv:2505.21404 (v2). *Read:* full text. It solves
the Levenberg–Marquardt step in residual space: (JJᵀ + λI) y = −J∇L, then
Δθ = −(Jᵀy + ∇L)/λ (Theorem 3.1, the push-through identity). Small systems use dense
Cholesky. Large ones use matrix-free CG, one VJP and one JVP per iteration (§3.3), with a
**low-rank Nyström preconditioner** built by column sampling ("landmarks", eq. 11),
P⁻¹ = U(Λ̂ + λI)⁻¹Uᵀ + λ⁻¹(I − UUᵀ). There is no hierarchical matrix. PINNs only; operator
learning appears in one discussion paragraph, with no experiments. *Correction:* the authors
and venue were missing. §2.3's open question has an answer: the dual system *is*
preconditioned in prior work, by a global low-rank Nyström approximation, for PINNs.

**A4. Jnini, Vella, Zeinhofer (Gauss–Newton natural gradient for CFD).** Anas Jnini, Flavio
Vella, Marius Zeinhofer, "Gauss–Newton natural gradient descent for physics-informed
computational fluid dynamics", Computers & Fluids 307, 106955 (2026), DOI
10.1016/j.compfluid.2025.106955 (Crossref). arXiv:2402.10680. *Read:* full text of arXiv v1. It
solves the **primal** (parameter-space) Gramian system Gv = Jᵀ(Jv), matrix-free by CG or
directly, with a line search. The word "preconditioner" does not occur. *Correction:* the
authors and venue were missing, and §2.3 lists it among the output-space methods. It is
primal, so it belongs with Phase 10's method, not with the dual one.

**A5. Ambikasaran, Foreman-Mackey, Greengard, Hogg, O'Neil 2016.** "Fast direct methods for
Gaussian processes", IEEE TPAMI 38(2), 252–265 (2016). DOI 10.1109/TPAMI.2015.2448083.
arXiv:1403.6015. *Read:* full text. It factors σ²I + K, with K in HODLR form, in
O(n log² n), applies the inverse in O(n log n), and gives the determinant. The low-rank
blocks come from **matrix entries** (an ACA-type partial-pivoted LU), not from products. It
cites Ambikasaran–Darve 2013 for the HODLR class. *Correction:* none (add the volume and
pages). Note that its construction needs entries, which an NTK gives only at the cost of
Jacobian rows.

**A6. Ambikasaran, Darve 2013.** Sivaram Ambikasaran, Eric Darve, "An O(N log N) fast direct
solver for partial hierarchically semi-separable matrices", J. Sci. Comput. 57(3), 477–501
(2013). DOI 10.1007/s10915-013-9714-z. No arXiv version found. *Read:* abstract only
(archived Springer page; the full text is paywalled). The abstract describes a recursive
Sherman–Morrison–Woodbury solver for "partial HSS" matrices, with low rank by Chebyshev
interpolation. It names neither HODLR nor weak admissibility. *Correction:* the bibliographic
data are right. That it introduces the HODLR format is **unverified at the source**; A5 and
A11 cite it for that.

**A7. Bebendorf, Hackbusch 2003.** Mario Bebendorf, Wolfgang Hackbusch, "Existence of
ℋ-matrix approximants to the inverse FE-matrix of elliptic operators with L∞-coefficients",
Numer. Math. 95(1), 1–28 (2003). DOI 10.1007/s00211-002-0445-6. *Read:* abstract (archived
Springer page). It proves that blockwise low-rank approximants exist for the inverse FE
matrix of uniformly elliptic operators with L∞ coefficients. It applies to the NTK only by
analogy. *Correction:* none (add the volume and pages).

**A8. Hackbusch 2015.** Wolfgang Hackbusch, *Hierarchical Matrices: Algorithms and Analysis*,
Springer Series in Computational Mathematics 49, Springer (2015). DOI
10.1007/978-3-662-47324-5. ISBN 978-3-662-47323-8. *Read:* publisher page only (archived).
*Correction:* none (add the series and volume).

**A9. Lin, Lu, Ying 2011 (peeling).** Lin Lin, Jianfeng Lu, Lexing Ying, "Fast construction of
hierarchical matrix representation from matrix–vector multiplication", J. Comput. Phys.
230(10), 4071–4087 (2011). DOI 10.1016/j.jcp.2011.02.033. arXiv:1001.0149. *Read:* full text.
It builds an ℋ representation (strong admissibility, a neighbour-list partition in 2D) from
**products only**, using structured random probes: random on chosen boxes and zero
elsewhere, with non-overlapping boxes combined into one product. Each level's recovered part
is subtracted before the next ("peeling"). The cost is 64(r + c) products per level over
O(log N) levels, i.e. O(k log n). The opening example is the HODLR-like case; A is assumed
symmetric. *Correction:* none to the data. Its main algorithm is for ℋ with strong
admissibility, and the HODLR case is its simplest instance.

**A10. Martinsson 2011.** P.-G. Martinsson, "A fast randomized algorithm for computing a
hierarchically semiseparable representation of a matrix", SIAM J. Matrix Anal. Appl. 32(4),
1251–1274 (2011). DOI 10.1137/100786617. No arXiv id of its own; the precursor is
arXiv:0806.2339, "Rapid factorization of structured matrices via randomized sampling" (2008),
under a different title. *Read:* the abstract (Crossref) and the full text of the precursor.
It needs fast products **and** the evaluation of individual entries (about 2(k + 10)
products plus 2Nk entries); Levitt–Martinsson call it "not a true black-box algorithm".
*Correction:* §2.3 groups it with methods that build from products alone. It also needs
entries.

**A11. Levitt, Martinsson 2024.** James Levitt, Per-Gunnar Martinsson, "Linear-complexity
black-box randomized compression of rank-structured matrices", SIAM J. Sci. Comput. 46(3),
A1747–A1763 (2024). DOI 10.1137/22M1528574. arXiv:2205.02990. *Read:* full text. It compresses
**HSS (HBS) only** from products Y = AΩ and Z = A*Ψ with unstructured random probes drawn
up front, s ≈ 3k samples of each, and no entries, at linear cost. HODLR appears only in the
introduction, and ℋ² not at all. It says peeling covers a broader class at O(k log N)
samples. *Correction:* §2.3 attributes "HODLR construction from O(k log n) products" to this
paper and A10. For HODLR from products alone, cite A9 and C4 (Chen et al. 2025, below).

## B. The references of the side track (§2.2, §13)

**B1. Wen, Mishra, Zeinhofer 2026.** Shizheng Wen, Siddhartha Mishra, Marius Zeinhofer,
"Preconditioned physics-informed neural operator training", arXiv:2609.36216 (v1,
2026-09-28), preprint. *Read:* full text (arXiv HTML). Its loss is ½‖P(Au − f)‖², where P = A⁻¹
gives the supervised loss exactly. **Its Poisson setup is close to ours:** Q1 elements on a
uniform 65² grid of [0,1]², forcings from truncated sine series (K = 10, and K = 4 in a
sweep), and an FNO whose output grid is the element nodes. P is one geometric multigrid
V-cycle for Poisson and Allen–Cahn. Stokes (GAOT) uses a block-diagonal preconditioner with
one AMG V(2,2) cycle. A sweep P_t = (1 − t)I + tA⁻¹ shows diminishing returns once
κ(AP_t²A) is below about 1e3–1e4. Training is Adam with a cosine schedule throughout;
Gauss–Newton appears only in the conditioning analysis. *Correction:* label-free training
matches supervised on Poisson only; it "trails it slightly on Allen–Cahn, and surpasses it
on Stokes". The V-cycle is used for Poisson and Allen–Cahn, not Stokes. "Adam only" is right.

**B2. Yang, Lu, Mou 2026.** Xinhan Yang, Lu Lu, Shancong Mou, "Derivative-informed training of
neural operators on-the-fly via sketched tangent consistency", arXiv:2609.32797 (v2). NeurIPS
2026 according to the arXiv comment; no proceedings page was found. *Read:* full text (HTML).
The residual-form loss ⟨Aw + b, M(Aw + b)⟩ is *added to* the supervised data loss, so
training is not label-free. M depends on the PDE: the inverse Dirichlet Laplacian by DST-I
for nonlinear diffusion only; MINRES target matching for Helmholtz; Leray–Oseen weighting for
Navier–Stokes; none for Burgers and Allen–Cahn. Every run is an FNO trained with Adam.
*Correction:* the DST inverse Laplacian is used in one case, not throughout, and the
residual term sits beside a data loss.

**B3. De Ryck, Bonnet, Mishra, de Bézenac.** Tim De Ryck, Florent Bonnet, Siddhartha Mishra,
Emmanuel de Bézenac, "An operator preconditioning perspective on training in
physics-informed machine learning", ICLR 2024 (poster; OpenReview WWlxFtR5sV).
arXiv:2310.05801. *Read:* abstract. Gradient-descent training of residual losses is governed
by the conditioning of an operator tied to the Hermitian square of the PDE operator, so
preconditioning that operator is crucial. *Correction:* none (add ICLR 2024).

**B4. Liu et al. 2024.** Songming Liu, Chang Su, Jiachen Yao, Zhongkai Hao, Hang Su, Youjia
Wu, Jun Zhu, "Preconditioning for physics-informed neural networks", arXiv:2402.00531,
preprint (not in the ICML 2024 proceedings index, not found on OpenReview, no journal
reference). *Read:* abstract. It proposes the condition number as a metric of training
pathologies and gives a preconditioning algorithm, tested on 18 PDEs. *Correction:* add the
authors and cite it as a preprint.

**B5. Bebendorf, Hackbusch 2003.** As A7.

**B6. Boullé, Townsend 2023.** Nicolas Boullé, Alex Townsend, "Learning elliptic partial
differential equations with randomized linear algebra", Found. Comput. Math. 23(2), 709–739
(2023). DOI 10.1007/s10208-022-09556-w. arXiv:2102.00491. *Read:* full text.
- It is **theory only**: 3D uniformly elliptic −∇·(A∇u), Dirichlet conditions, no experiments.
  2D is "expected" but not proved.
- It separates "experimentally-determined input-output pairs, where one must do the best one
  can with the predetermined information" from "algorithmically-determined input-output
  pairs, where the data-driven learning algorithm can select for itself", and treats only the
  second.
- The inputs are Gaussian-process draws restricted to each admissible block's domain and
  zero outside it, plus adaptively chosen follow-up inputs built from earlier outputs. These
  use self-adjointness in place of adjoint queries (§4.1.2).
- Near-diagonal blocks are set to zero.
- The error is O(Γ_ε^{-1/2} log³(1/ε) ε) with N = O(ε⁻⁶ log⁴(1/ε)) pairs, where Γ_ε measures how
  well the GP suits the operator.
- It names O(log n)-product ℋ recovery (A9, A10) as an open route to a better rate.

*Correction:* §2.2's "learn elliptic Green's functions from random forcings on a
hierarchical partition, with error bounds" holds only for forcings the algorithm chooses, in
3D. It gives no support for a fit from a fixed set of label pairs, which is the side track's
case. Related papers (titles, authors and venues verified; abstracts not read): "A
generalization of the randomized singular value decomposition", ICLR 2022, arXiv:2105.13052;
with S. Kim and T. Shi, "Learning Green's functions associated with time-dependent partial
differential equations", JMLR 23 (2022), arXiv:2204.12789; "A mathematical guide to operator
learning", Handbook of Numerical Analysis 25, 83–125 (2024), arXiv:2312.14688; and C9 below.

**B7. Fan, Lin, Ying, Zepeda-Núñez 2019 (MNN-H).** Yuwei Fan, Lin Lin, Lexing Ying, Leonardo
Zepeda-Núñez, "A multiscale neural network based on hierarchical matrices", Multiscale Model.
Simul. 17(4), 1189–1213 (2019). DOI 10.1137/18M1203602. arXiv:1807.01883. *Read:* abstract. It is
a network shaped like an ℋ-matrix, with a local network per scale, for nonlinear maps
(nonlinear Schrödinger, Kohn–Sham). It does nothing with inverses or preconditioning.
*Correction:* §13 is right, but §2.2's author list "Fan, Feliu-Fabà, Lin, Ying and
Zepeda-Núñez" is a different paper, MNN-H²: "A multiscale neural network based on
hierarchical nested bases", Res. Math. Sci. 6(2), article 21 (2019), DOI
10.1007/s40687-019-0183-3, arXiv:1808.02376 (abstract read).

## C. Further prior work found

Each item was read at the abstract, unless marked *full text*.

*Output-space (dual, Woodbury) second-order training.*
- **C1.** Y. Ren, D. Goldfarb, "Efficient subsampled Gauss–Newton and natural gradient methods
  for training neural networks", arXiv:1906.02353 (2019). An LM Gauss–Newton step through
  Sherman–Morrison–Woodbury, which is the dual solve. The abstract names no preconditioner.
- **C2.** A. Guzmán-Cordero, F. Dangel, G. Goldshlager, M. Zeinhofer, "Improving energy natural
  gradient descent through Woodbury, momentum, and randomization", arXiv:2505.12149 (2025).
  ENGD in kernel space, with randomized algorithms for large batches; PINNs.
- **C3.** N. Schwencke, C. Furtlehner, "ANaGRAM: a natural gradient relative to adapted model
  for efficient PINNs learning", ICLR 2025, arXiv:2412.10782. Has a sample-space branch; no
  preconditioner is named.
- Parameter-space preconditioners of the Gramian: P. Rathore, W. Lei, Z. Frangella, L. Lu, M.
  Udell, "Challenges in training PINNs: a loss landscape perspective", ICML 2024,
  arXiv:2402.01868 (NysNewton-CG, Nyström); I. Bioli, C. Marcati, G. Sangalli, "Accelerating
  natural gradient descent for PINNs with randomized numerical linear algebra",
  arXiv:2505.11638 (randomized low-rank); S. Badia, A. F. Martín, "A two-level Gauss–Newton
  method for the distributed neural approximation of partial differential equations",
  arXiv:2612.06876 (2026). The last is two-level domain decomposition on a partition-of-unity
  architecture, the one structured Gauss–Newton preconditioner found, and it is in parameter
  space.

*Hierarchical matrices from products (question (ii)).*
- **C4.** T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco, D. Persson, "Near-optimal
  hierarchical matrix approximation from matrix-vector products", SODA 2025, arXiv:2407.04686.
  A robust HODLR peeling with products of A and Aᵀ: (1 + β)^{log n}-optimal with
  O(k log n / β³) products, with "randomly perforated" sketches against error propagation,
  and a lower bound of Ω(k log n + k/ε) products. By its abstract, the first such guarantee
  for a matrix that is only approximately HODLR, as K̄ will be (Amsel et al., below, give one
  for HSS).
- **C5.** D. Halikias, A. Townsend, "Structured matrix recovery from matrix-vector products",
  arXiv:2212.09841. Hierarchical low rank from O((k + p) log N) products, with designed
  randomized inputs.
- **C6.** J. Levitt, P.-G. Martinsson, "Randomized compression of rank-structured matrices
  accelerated with graph coloring", J. Comput. Appl. Math. (2024) 116044, arXiv:2205.03406.
  Peeling with probes designed by colouring the tree.
- **C7.** A. Yesypenko, P.-G. Martinsson, "Randomized strong recursive skeletonization:
  simultaneous compression and LU factorization of hierarchical matrices using matrix-vector
  products", J. Sci. Comput. 106(3), article 63 (2026), DOI 10.1007/s10915-025-03157-9,
  arXiv:2311.01451. ℋ² with strong admissibility and an LU factorisation, from dense
  Gaussian probes; the count is independent of N. A candidate for
  K3 (3D).
- Also: N. Amsel et al., "Quasi-optimal hierarchically semi-separable matrix approximation",
  arXiv:2505.16937 (HSS, O(k log(N/k)) products); K. J. Pearce, A. Yesypenko, J. Levitt,
  P.-G. Martinsson, "Randomized block low-rank matrix compression by tagging",
  arXiv:2501.05528; F. Schäfer, H. Owhadi, "Sparse recovery of elliptic solvers from
  matrix-vector products", arXiv:2110.05351 (a sparse Cholesky factor of an elliptic solver
  from O(log N · log^d(N/ε)) chosen right-hand sides).

*Hierarchical approximations of curvature and kernels.*
- **C8.** C. Chen, S. Reiz, C. Yu, H.-J. Bungartz, G. Biros, "Fast approximation of the
  Gauss-Newton Hessian matrix for the multilayer perceptron", arXiv:1910.12184 (2019). An
  ℋ-matrix of an MLP's Gauss–Newton matrix: in **parameter space**, built from **entries**
  (GOFMM, arXiv:1707.00164). It is the only hierarchical approximation of a network's
  curvature found.
- T. Hartland, G. Stadler, M. Perego, K. Liegeois, N. Petra, "Hierarchical off-diagonal
  low-rank approximation of Hessians in inverse problems", Inverse Problems (2023),
  arXiv:2301.03644. HODLR beats global low rank on spatially indexed Gauss–Newton Hessians,
  built matrix-free.
- The low-rank baseline line: Z. Frangella, J. A. Tropp, M. Udell, "Randomized Nyström
  preconditioning", arXiv:2110.02820; M. Díaz, E. N. Epperly, Z. Frangella, J. A. Tropp, R. J.
  Webber, "Robust, randomized preconditioning for kernel ridge regression",
  arXiv:2304.12465 (the K + λI form). Y. Ding, R. Kondor, J. Eskreis-Winkler, "Multiresolution
  kernel approximation for Gaussian process regression", arXiv:1708.02183, argues that low
  rank fails when the spectrum decays slowly, which is the case for a hierarchical form.

*The NTK of neural operators.*
- C. Ainslie, C.-Y. Lai, A. Chattopadhyay, "The dynamics of spectral bias in operator
  learning", arXiv:2611.34988 (2026). This is the closest analysis: the eigenstructure of the
  training kernel of neural operators on discrete Poisson. Small eigenvalues lie along
  high-wavenumber eigenvectors under smooth forcing; a linear FNO's eigendirections are the
  sine modes; samples are coupled in the kernel. This agrees with Phase 10 T6. It does not
  treat compressibility.
- S. Wang, H. Wang, P. Perdikaris, "Improved architectures and training algorithms for deep
  operator networks", arXiv:2110.01654 (the NTK of DeepONet, used for reweighting);
  S. Khodakarami et al., "Spectral bias in physics-informed and operator learning",
  arXiv:2602.19265 (second-order optimisers change the order in which modes are learned).

*Fits from fixed data pairs (question (ii)).*
- **C9.** N. Boullé, D. Halikias, A. Townsend, "Elliptic PDE learning is provably
  data-efficient", PNAS 120(39) e2303904120 (2023), arXiv:2302.12888 (*full text*). Peeling
  carried to infinite dimensions on GP inputs generated for the hierarchy, not on fixed data.
- D. Halikias, M. E. Hochstenbach, A. Townsend, "Transpose-free linear algebra",
  arXiv:2606.01335 (2026). With forward queries only, least squares is not identifiable.
- G. Stepaniants, "Learning partial differential equations in reproducing kernel Hilbert
  spaces", JMLR 24 (2023), arXiv:2108.11580. A Green's function fitted from given pairs by
  regression in an RKHS, with smoothness rather than rank as the structure.
- M. V. de Hoop, N. B. Kovachki, N. H. Nelsen, A. M. Stuart, "Convergence rates for learning
  linear operators from noisy data", SIAM/ASA JUQ 11(2) (2023), arXiv:2108.12515. Given random
  inputs and a known eigenbasis; smooth inputs make high-frequency eigenvalues slow to learn.
- T. Parshakova, T. Hastie, E. Darve, S. Boyd, "Factor fitting, rank allocation, and
  partitioning in multilevel low rank matrices", arXiv:2310.19214. Alternating least squares
  of HODLR-like factors, fitted to a given matrix.
- Learned preconditioners: Y. Li et al., arXiv:2305.16432; P. Häusner, O. Öktem, J. Sjölund,
  arXiv:2305.16368; "Neural approximate inverse preconditioners", arXiv:2510.13034. These are
  networks trained to give a factor or an approximate inverse; none is a HODLR fit from label
  pairs.

*Preconditioned residual losses.*
- R. Y. He, Y. Liang, H. Zhao, Y. Zhong, "From frequency bias to spectral balance:
  operator-aware preconditioners for PINNs", arXiv:2603.00904 (2026). The residual is
  preconditioned by a reference Green's function; PINNs.

## Closest prior work

**NTK preconditioning.** The closest paper is **D-NGD (A3)**. It solves the same dual
Levenberg–Marquardt system by matrix-free CG with one JVP and one VJP per iteration, and
preconditions it with a column-sampling Nyström (global low-rank) approximation, on PINNs.
This objective differs in three ways:
1. the preconditioner is hierarchical (HODLR), aimed at the structured, slowly decaying part
   of the spectrum that a global low-rank form misses (Ding et al.; Hartland et al.);
2. it is built from products by peeling, not from columns;
3. the model is a supervised FNO, whose kernel is indexed by (sample, grid point).

C8 is the only hierarchical approximation of a network's curvature found, and it works in
parameter space from entries. No paper read preconditions a neural operator's empirical NTK,
or uses HODLR, HSS or ℋ² on a dual system. The analysis closest to CK0.3 is Ainslie et al.
2026.

**Fitted residual preconditioner.** The closest paper is **Wen, Mishra, Zeinhofer (B1)**: a
preconditioned residual loss for neural-operator training, on a Poisson setup close to ours,
with multigrid as P, Adam only. He et al. 2026 use a reference Green's function. The side
track differs in fitting P from labels, in HODLR form, with a Gauss–Newton arm, on the
Chebyshev grid. On the fitting side the closest work is Boullé–Townsend (B6, C9), which sets
the fixed-data case aside. No paper read fits a HODLR or ℋ-matrix by least squares from given
pairs.

## Question (ii): the sampling method, and fixed pairs in place of designed probes

**What the papers say.**

| Method | Format | Products | Probes | Transpose |
| --- | --- | --- | --- | --- |
| Peeling, Lin–Lu–Ying (A9) | ℋ (HODLR as the simplest case) | O(k log n): 64(r + c) per level | designed: random on chosen boxes, zero elsewhere | A symmetric |
| Robust HODLR peeling, Chen et al. (C4) | HODLR | O(k log n / β³); lower bound Ω(k log n + k/ε) | designed ("randomly perforated") | A and Aᵀ |
| Halikias–Townsend (C5) | hierarchical low rank | O((k + p) log N) | designed | (abstract silent) |
| Levitt–Martinsson (A11) | HSS only | ≈ 3k of A and 3k of A* | unstructured Gaussian, up front | A and A* |
| Martinsson (A10) | HSS | ≈ 2(k + 10), plus 2Nk **entries** | Gaussian | — |
| Yesypenko–Martinsson (C7) | ℋ², with LU | independent of N | dense Gaussian | A and A* |
| Boullé–Townsend (B6, C9) | hierarchical Green's function | O(ε⁻⁶ log⁴(1/ε)) (FoCM) | GP draws chosen per block, plus adaptive inputs | self-adjointness |

Both of this work's matrices, K̄ and L_h⁻¹, are symmetric, so the transpose costs nothing.
For the main line, HODLR peeling (A9, made robust by C4) is the method CK0.2's `peel`
implements: 2(k + p) designed products per level (k + p on each half of every node, the
co-range from symmetry), then the largest leaf's size (corrected 2026-12-15, CK0.2; this note
said (k + p) per level).

On fixed data:
- Boullé–Townsend treat only pairs the algorithm chooses, and their count grows as the
  inputs suit the operator less (Γ_ε).
- Forward-only least squares is not identifiable without transpose data (Halikias,
  Hochstenbach, Townsend 2026).
- Fits from fixed data exist only with other structure: an RKHS (Stepaniants), a known
  eigenbasis (de Hoop et al.), or a nonlinear network (B7).
- The two methods that use unstructured probes (A11, C7) still need dense Gaussian probes,
  full rank on every cluster.
- **No paper read gives a HODLR or ℋ least-squares fit from a fixed set of pairs, nor
  conditions under which one is identifiable.**

**Inference (this note's, not any paper's).**
1. *Span.* The forcings span at most the 4,096 sine modes of K = 64. With P the projector on
   their span, the pairs fix L_h⁻¹P. Symmetry adds PL_h⁻¹, so only P⊥L_h⁻¹P⊥, the high-to-high
   block, is unidentified. The side track's §5.2 says the same thing ("the data say nothing
   about G on the rest"), and its P3b fills that block with Jacobi. This is the
   finite-dimensional form of B6's use of self-adjointness.
2. *Fine levels.* Restricted to a small cluster, smooth forcings are numerically low rank, so
   they excite few right singular vectors of the fine-level off-diagonal blocks. That is a
   low Γ_ε in matrix form. Fixed GRF forcings are never zero off a cluster, so peeling's
   subtraction cannot be replayed on them.
3. So the literature gives no reason to expect fixed pairs to stand in for designed probes.
   The defensible fixed-data route is the proposal's: a regularised least-squares fit over
   HODLR factors (fit in structure, ALS as Parshakova et al.) or fit then compress, each with
   an explicit complement off the span (P3b), judged by κ(P L_h) rather than by recovery
   error. Where the solver may be called, designed probes (A9, C4, or Schäfer–Owhadi) are
   the methods, and the labels become a test set.

## Corrections for K0's gate

None of these changes a decision or a task; they go into each proposal's next draft. Each is
listed against the note that shows it.

*NTK preconditioning proposal.*
1. §2.3: the output-space dual system *is* preconditioned in prior work, by D-NGD's Nyström
   (A3). The novelty is narrowed to a hierarchical preconditioner built from products, for a
   neural operator; §8 risk 5 is resolved that way.
2. §2.3 and §13: arXiv 2505.21404 is Jnini and Vella, TMLR 2025 (A3). arXiv 2402.10680 is
   Jnini, Vella and Zeinhofer, Computers & Fluids 307 (2026), and it is a *primal* solve
   (A4); it moves out of "output-space methods".
3. §2.3: Wang–Yu–Perdikaris rebalance by NTK traces, not eigenvalues (A2).
4. §2.3: Martinsson 2011 needs entries as well as products (A10). Levitt–Martinsson 2024 is
   HSS only, at about 3k products of A and of A* (A11). "HODLR from O(k log n) products" is
   Lin–Lu–Ying (A9) and Chen et al. (C4), which §2.3 and §13 should add.
5. §2.3: Ambikasaran–Darve as the origin of HODLR is unverified at the source (A6). Ambikasaran
   et al. 2016 builds from entries (A5).
6. §13: add volumes, pages and DOIs (A1–A11). Martinsson 2011 has no arXiv id of its own.
7. §2.3 should add C4, C8, Hartland et al., Ainslie et al. and the Nyström line
   (Frangella–Tropp–Udell) as related work.

*Fitted residual proposal.*
8. §2.2: in Wen–Mishra–Zeinhofer, label-free matches supervised on Poisson only, and the
   V-cycle is for Poisson and Allen–Cahn only. Their Poisson setup (65², sine-series forcings
   with K) is close to ours and should be said (B1).
9. §2.2: in Yang–Lu–Mou, the DST inverse Laplacian is used for nonlinear diffusion only, and
   the residual term is added to a data loss (B2).
10. §2.2: Boullé–Townsend learn from forcings the algorithm chooses (localised GP draws and
    adaptive inputs), in 3D theory without experiments. They do not support fitting from
    fixed labels (B6). §5.2's span argument agrees with the literature (Question (ii)).
11. §2.2: "Fan, Feliu-Fabà, Lin, Ying and Zepeda-Núñez (2019, MNN-H)" mixes two papers. MNN-H
    has four authors (MMS 17(4)); the five-author paper is MNN-H² (Res. Math. Sci. 6(2)) (B7).
12. §13: arXiv 2402.00531 is Liu et al., a preprint (B4). Boullé–Townsend is FoCM 23(2),
    709–739 (B6). Add DOIs and pages throughout.

## Could not open

- Full texts of Ambikasaran–Darve 2013, Bebendorf–Hackbusch 2003 and Hackbusch 2015
  (paywalled; abstract or publisher page only).
- The SIMAX version of Martinsson 2011 (SIAM refused; the abstract came from Crossref).
- The published versions of A2, A4 and C7 (the arXiv versions were read).
- Full texts of C4 and C5: their probe designs are from the abstracts.
- Searched for but not opened: Chen, Avron, Sindhwani on hierarchically compositional kernels
  (id unverified); a thesis on a HODLR preconditioner for PCG (table of contents only); a
  low-rank ALS paper from input–output data (arXiv 1206.2493, abstract not fetched).
- Coverage of 2025–2026 preprints is targeted, not exhaustive: the arXiv and Semantic Scholar
  APIs rate-limited the search.
