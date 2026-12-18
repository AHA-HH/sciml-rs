# NTK preconditioning roadmap

The tasks of `docs/design/ntk-preconditioning.md` (draft 0.2), Section 10, in the order they
are taken. The proposal is the full record: where a task's *Done when* and the proposal
differ, the proposal wins. Progress is logged in `docs/preconditioning/progress.md`; each
task's plan is `docs/preconditioning/tasks/<ID>.md`, written when it starts; each milestone's
gate report is `docs/preconditioning/gates/<milestone>.md`; results in
`docs/preconditioning/results/`, K2's in `docs/preconditioning/results.md` (proposal §10).
This is the main line; the side track, a hierarchical inverse fitted from labels, is
`docs/fitted-residual/roadmap.md`, and it reuses this objective's `hmatrix/` (CK0.2).

Status: **Stopped at K0 2026-12-18 (the author, CK0.4's option (c)): a negative result.** K1–K3
are not started; K0's gate and the objective's close follow in their own PR. Draft 0.1 written 2026-12-11 (#285); D0, D1 and D6 signed off
2026-12-14 (the author), as recommended; the proposal at draft 0.2. D3 and D4
signed off 2026-12-16; D2, D5 and D7 open, moot since the stop at K0. The side track ran F0 right after CK0.2
(its D9, changed 2026-12-14) and closed at F0 2026-12-16 with a negative result, so its F1 is not
started and waits on nothing here.

CK0.1 done 2026-12-14 (the literature check, `docs/preconditioning/tasks/CK0.1.md`): the
closest prior work is D-NGD (a Nyström-preconditioned dual solve, PINNs); no hierarchical
preconditioner of a dual system or of a neural operator's NTK was found; twelve corrections to
the two proposals listed for K0's gate.

CK0.2 (the HODLR core) done 2026-12-14, in review; the product count of its *Done when*
corrected 2026-12-15 (the author; its plan's Open question 1).

CK0.3 (the NTK study) done 2026-12-15 (`docs/preconditioning/results/CK0.3.md`): the kernels are
HODLR of rank ≤ 5 at 1e-2, but differ between samples by as much as their own size, so HC1
holds in part and C2 misses the gate's κ bar (κ(C1)/κ(C2) ≤ 1.45, against 10).

CK0.4 (Nyström columns against the batch) done 2026-12-18
(`docs/preconditioning/results/CK0.4.md`): with ℓ ≤ 200, C4 holds its quality as B grows from 4
to 16, but by the rule fixed in its plan it serves only in part, at λ = 1e-2 and not at 1e-5 or
1e-8. The author's decision, 2026-12-18: option (c), stop at K0.

Next: K0's gate and the objective's close (`/milestone-gate K0`, on its own branch, after CK0.4
merges), as the side track's at F0. `hmatrix/` stays, shared with the side track.

## How to read this file

- `- [ ]` is open, `- [x]` done. The tick is part of the task's own pull request, so a task
  counts as done once that PR is merged into `main`.
- A task is **runnable** when it is open, has no branch or open PR, and everything in its
  *Needs* is done: the tasks ticked on `main`, the decisions signed off in the table below.
  Every task also needs **D0**.
- `/next-task` (`.claude/skills/next-task`) takes the first runnable task in the order of
  this file unless the author names one; `/milestone-gate` closes a milestone by writing
  its gate report and changing its `**Gate:**` line to `**Gate (closed <YYYY-MM-DD>):**`.
- A task too big for one reviewable PR is split here into lettered sub-tasks (CK0.2a,
  CK0.2b), each with its own *Done when* and *Needs*, before it starts.
- Task IDs are `CK<milestone>.<n>`; milestones are K0–K3 (κ, the condition number);
  branches `preconditioning/<id>`. Always name the objective with the number in prose
  elsewhere ("preconditioning CK0.2").
- *Needs* may name another objective's task by its ID; it is met when ticked on `main` in
  that objective's roadmap.
- *Machines* names what a task's runs need besides the Mac. Every VM step runs at the
  author's go. *Sign-off* marks a task whose PR ends with questions for the author.
- **Constraint 1** applies to every task: every existing output stays bit for bit
  identical, every optimiser path, run file and result (proposal §1.4). The output-space
  solve is an opt-in setting of `GaussNewtonConfig` whose default is today's primal solve;
  `hmatrix/` is a new module that nothing existing imports.
- **The shared `hmatrix/`** (`src/neural_operators/hmatrix/`, behind `datagen`; D6): this
  objective owns it (CK0.2); the side track adds `fit` (its CF0.1, its D7). It imports
  nothing from `models/`, `training/` or `optim/`.

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | The proposal as the plan of record; the objective's name, folder and IDs | draft 0.1; "NTK preconditioning", `docs/preconditioning/`, milestones K0–K3, tasks `CK<m>.<n>` | – | every task | signed off 2026-12-14: as recommended (draft 0.1 as the plan of record; "NTK preconditioning", `docs/preconditioning/`, milestones K0–K3, tasks `CK<m>.<n>`) |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64, as Phases 5–10 and O0 | – | CK0.3 | signed off 2026-12-14: as recommended (testbed 2D Poisson stage 3 (n = 129, K = 64), s = 64) |
| D2 | Formulation | the output-space step, opt-in (`GaussNewtonConfig::solve`), primal by default | – | CK1.1 | open; moot since 2026-12-18 (stopped at K0) |
| D3 | Arms | C0p, C0d, C1, C2; C3 if K0 asks | CK0.3 | CK1.2 | signed off 2026-12-16: as recommended by CK0.3, option (a) (arms C0p, C0d and C1; C2 and C3 dropped; C4, Nyström of the whole batch matrix, added only if CK0.4 passes) |
| D4 | Refresh | T ∈ {10, 50} | CK0.3 | CK1.2 | signed off 2026-12-16: as recommended by CK0.3 (T ∈ {10, 50}, T = 10 the default; CK1.2 logs CG iterations against the preconditioner's age, and D4 is revisited then) |
| D5 | Settings | full batch on N = 100 subset 0, and GN200 on N = 1,000; μ = 0 | – | CK2.1 | open; moot since 2026-12-18 (stopped at K0) |
| D6 | Format and code | HODLR, own code, host f64, ndarray and LAPACK behind `datagen`; dense device apply in 2D | – | CK0.2 | signed off 2026-12-14: as recommended (HODLR, own code, host f64, ndarray and LAPACK behind `datagen`; dense device apply in 2D) |
| D7 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HC1–HC3 as written | – | CK2.1 | open; moot since 2026-12-18 (stopped at K0) |

## K0: Feasibility

**Gate:** go on if HC1 holds and C2 lowers κ at least 10× below C1 with at most 500
products (proposal §10); D3 and D4 put to the author. CK0.1's corrections (its
"Corrections for K0's gate") go into both proposals' next drafts at the gate. CK0.3 found the κ
bar not met, and D3 dropped C2 (2026-12-16). The gate therefore stays open until CK0.4, and K1
starts only if C4 still serves there with ℓ ≤ 200 columns. CK0.4 found it serves in part (at
λ = 1e-2 only), and the author decided on 2026-12-18 to stop at K0
(its option (c)): K1 does not start. D3's arms go into the proposal's next draft (§5.1, §12) at the
gate too.

- [x] **CK0.1 Literature check.** (`docs/preconditioning/tasks/CK0.1.md`.) No code.
  Proposal §2.3, and any preconditioned dual Gauss–Newton method or NTK analysis for neural operators; the side track's §2.2 (its
  proposal checks its references here); every reference of both proposals' §13, from memory
  until now, verified or corrected. Plain HTTP or Orca's browser, never the author's Chrome.
  Added 2026-12-14 (the author): the sampling methods of (ii), the hierarchical-matrix
  sampling methods of the side track's CF0.2 question (ii). *Done when:* a reading note per
  reference (`docs/preconditioning/tasks/CK0.1.md`), the closest prior work stated, and the
  proposals' corrections listed for K0's gate. *Needs:* –. May run beside CK0.2.
  *Machines:* the Mac.
- [x] **CK0.2 The HODLR core.** Done 2026-12-14: `src/neural_operators/hmatrix/`, plan and
  record `docs/preconditioning/tasks/CK0.2.md`; peel's count, 2(k + p)·levels + leaf size
  for a symmetric matrix, signed off 2026-12-15 (the author; the plan's Open question 1).
  `src/neural_operators/hmatrix/` (proposal §6, D6): `ClusterTree` (tensor-grid bisection), `Hodlr` (`from_dense`, `apply`, `solve` by recursive
  Woodbury, `to_dense`), `peel` (construction from a product closure and designed probes).
  *Done when:* proposal §9's tests: `from_dense` then `to_dense` of a planted HODLR matrix
  exact to 1e-12; `apply` and `solve` against dense products and LAPACK solves; `peel`
  recovers a planted symmetric HODLR matrix from 2(k + p)·levels + leaf size designed
  products to 1e-10 (corrected 2026-12-15 from (k + p)(levels + 1)); no existing module
  imports it. *Needs:* D6. *Machines:* the Mac.
- [x] **CK0.3 The NTK study.** Done 2026-12-15: `docs/preconditioning/results/CK0.3.md`, plan
  and record `docs/preconditioning/tasks/CK0.3.md`. The example `ntk_study` (Mac, `datagen`): Kᵢ dense for 4
  samples at s = 32 and 64 from the three runs of proposal §3 (Adam and GN200-D in
  `runs/2d_poisson_gauss_newton_matrix/`, T4's GN-D in
  `runs/2d_poisson_gauss_newton_validation/`); HODLR ranks at 1e-1 and 1e-2; the spread
  between samples' kernels and the size of a few cross-sample blocks; κ of K + λI under C1,
  C2 and C3, and beside them under a Nyström preconditioner (column sampling; reference
  D-NGD, arXiv:2505.21404, CK0.1's note A3; added 2026-12-15, the author's decision, as an
  input to D3); the products C2's peeling needs, 2(k + p)·levels + leaf size (corrected
  2026-12-15, the author, CK0.2). *Done when:* the tables in
  `docs/preconditioning/results/CK0.3.md`, with HC1 and the gate's κ bar judged; D3 (whether
  K0 asks for C3) and D4 proposed. *Needs:* CK0.2, D1. *Machines:* the Mac. *Sign-off:* D3,
  D4 (both signed off 2026-12-16).
- [x] **CK0.4 Nyström columns against the batch.** Done 2026-12-18:
  `docs/preconditioning/results/CK0.4.md` (verdict: serves in part, at λ = 1e-2; whether K1
  starts is the author's, the open question of its PR), plan and record
  `docs/preconditioning/tasks/CK0.4.md`. Added 2026-12-16 (D3). In the example
  `ntk_study` (Mac, `datagen`), at s = 32 on CK0.3's three runs: κ and CG counts of C4,
  Nyström of the whole B-sample matrix, against its columns ℓ at B = 4 and 8, and 16 if memory
  allows, beside no preconditioner and C1; the right-hand sides are the runs' own residuals. The
  scans of P's shift and of the right-hand side, one-off scripts in CK0.3, in code. Its plan
  reuses CK0.3's s = 32 kernels of 4 samples (`runs/ntk_study/` of CK0.3's worktree, to be kept
  as `runs/2d_poisson_ntk_study/`; git-ignored), so only the new samples' blocks are built, and
  states before measuring what "serves" means. *Done when:* the tables in
  `docs/preconditioning/results/CK0.4.md`, with a verdict on whether ℓ ≤ 200 still serves as B
  grows: if so C4 joins D3's arms and K1 can start, if not K1 does not start. *Needs:* CK0.3, D3.
  *Machines:* the Mac. *Sign-off:* the verdict "serves in part" (K1 with C4, or stop at K0):
  decided 2026-12-18 (the author): option (c), stop at K0.

## K1: The output-space solve

**Gate:** the dual step equals the primal step at full CG convergence, at μ = 0 and μ > 0;
each preconditioner symmetric positive definite; the construction's products counted in
`costs.json`; constraint 1 shown (proposal §9).

- [ ] **CK1.1 `cg_dual` and the step.** `optim/gauss_newton/dual.rs` (proposal §4, §6):
  `cg_dual` and the output-space step behind `GaussNewtonConfig::solve` (`Primal` by
  default, `Dual`), an `OutputPreconditioner` trait on flattened output tensors, so the
  module still imports no model. *Done when:* on a small FNO the dual step equals the primal
  step at full CG convergence, at μ = 0 and at μ > 0; constraint 1 shown by the
  `fno_bit_identity` dumps and every existing test passing unedited. *Needs:* CK0.4 (and
  K0's gate), D2. *Machines:* the Mac.
- [ ] **CK1.2 The preconditioners.** C1, and C4 if CK0.4 passes (D3), refresh every T steps and
  cost counting (proposal §5); `train_poisson`'s `GN_SOLVE=dual`,
  `GN_OUTPUT_PRECONDITIONER=c1|c4`, `GN_PRECOND_REFRESH`, run names `_dual_<arm>`.
  *Done when:* each preconditioner symmetric positive definite on random vectors; the
  construction's products in `costs.json` with the step's; a short Mac run per arm,
  with CG iterations logged against the preconditioner's age, on which D4 (T = 10 the default) is
  revisited. *Needs:* CK1.1, D3, D4. *Machines:* the Mac. *Sign-off:* D4 again.

## K2: The experiment

**Gate:** HC2 and HC3 judged in `docs/preconditioning/results.md`.

- [ ] **CK2.1 The experiment.** D3's arms at D5's settings, D7's budget and seeds, on 2D
  Poisson (proposal §5.4, §7: about 25 GPU-h). *Done when:* `docs/preconditioning/results.md`
  with HC2 and HC3 judged. *Needs:* CK1.2, D5, D7. *Machines:* the VM. *Sign-off:* the
  verdicts.

## K3: Successor proposal (optional)

**Gate:** a successor proposal drafted, or K3 closed empty by the author.

- [ ] **CK3.1 The successor proposal.** 3D with H² (strong admissibility), and Burgers or
  Navier–Stokes, where PETScML's stall is documented (proposal §1.2). *Done when:* a draft
  proposal in `docs/design/`, or the author closes K3. *Needs:* CK2.1 (and K2's gate).
  *Machines:* the Mac. *Sign-off:* whether to go on.
