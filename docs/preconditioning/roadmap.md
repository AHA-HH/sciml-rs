# NTK preconditioning roadmap

The tasks of `docs/design/ntk-preconditioning.md` (draft 0.3), Section 10, in the order they
are taken. The proposal is the full record: where a task's *Done when* and the proposal
differ, the proposal wins. Progress is logged in `docs/preconditioning/progress.md`; each
task's plan is `docs/preconditioning/tasks/<ID>.md`, written when it starts; each milestone's
gate report is `docs/preconditioning/gates/<milestone>.md`; results in
`docs/preconditioning/results/`, K2's in `docs/preconditioning/results.md` (proposal §10).
This is the main line; the side track, a hierarchical inverse fitted from labels, is
`docs/fitted-residual/roadmap.md`, and it reuses this objective's `hmatrix/` (CK0.2).

Status: **Reopened 2026-12-21 (the author, D8)**, reversing the stop at K0 of 2026-12-18
(CK0.4's option (c)). The proposal at draft 0.3 (Section 0: K0's findings and the reopening):
a new arm C5, a hierarchical matrix of the whole batch kernel, measured in CK0.5 with the
hybrid C6; K1 beside it with C4 (D9), CK1.3 the first training run with a preconditioner;
K0's gate rewritten (D10). D2, D5, D7, D3a, D4a, D6a and D9–D12 signed off 2026-12-21 (the
author), as recommended. Since the same day K3 is planned on Navier–Stokes (D13, the author's
request); D14–D18 signed off 2026-12-21 (the author), as recommended. Draft 0.1 written 2026-12-11 (#285); D0, D1 and D6
signed off 2026-12-14 (the author), as recommended; D3 and D4 signed off 2026-12-16. The side track ran F0 right after CK0.2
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
1e-8. The author's decision, 2026-12-18: option (c), stop at K0; reversed 2026-12-21 (the
author, D8).

CK1.1 (`cg_dual` and the output-space step) done 2026-12-21, in review
(`docs/preconditioning/tasks/CK1.1.md`): the dual step equals the primal one at full CG
convergence on the tiny FNO (to the finite-difference noise, 5e-4 at λ = 1e-3) and with exact
products (to f32 rounding); the primal step unchanged bit for bit.

CK1.2 split 2026-12-21 at its start into CK1.2a and CK1.2b. CK1.2a (C1, C4 and D4a's rule in
the optimiser) done 2026-12-21, in review (`docs/preconditioning/tasks/CK1.2a.md`): both SPD
and equal to their dense definitions, the rule and T on scripted counts, the construction
counted in the step's passes, resume bit for bit; the primal step and every existing output
unchanged. C4's form: CK0.4's M = K̂ + cI, as implemented, decided 2026-12-21 (the author);
§5.2 corrected at K0's gate.

CK1.2b (the trainer, the run files, the Mac runs) done 2026-12-22, in review
(`docs/preconditioning/tasks/CK1.2b.md`, `docs/preconditioning/results/CK1.2b.md`):
`train_poisson` trains dual runs with C0d, C1 or C4 (`GN_SOLVE`, `GN_OUTPUT_PRECONDITIONER`,
`GN_PRECOND_*`, run names `_dual_<arm>`); a dual step's row names its solve and the
preconditioner's age and builds, its oracle calls follow their own rule, its builds are in
`costs.json`; a primal run's files are unchanged. C4 and the batch decided 2026-12-21 (the
author): a C4 run trains at full batch, unshuffled.

Draft 0.4 of the proposal (2026-12-23, the author's request): a 1D Burgers stage in K1, CK1.5
(proposal §5.7), Gauss–Newton training with C1 and C4 end to end on the Mac to a target test
error, each preconditioner's algorithm and cost stated; D19–D23 signed off 2026-12-23 (the author), as
recommended; D19 changed the same day by the author: strictly 1D first, CK1.5 before CK1.3. No
existing task, result or run is rerun because of it; CK1.3 is replanned (§5.7, "Reruns and
replans").

CK1.5a done 2026-12-23 (in review): the probe (t ≈ 0.135 s a batch product on Metal, N = 1,000)
and C1f.

CK1.5b done 2026-12-27 (in review; `docs/preconditioning/results/CK1.5.md`): only the primal arms
reach test L² 1e-3 on Burgers (A1 in 86 s, C0p in 42 steps and 398 s); the dual arms stall (C4
2.2e-3, C0d 6.2e-3, C1f 6.9e-3) because the dual CG stops on Martens' progress rule far from
convergence, where its iterate is not a descent step of Φ's model, and rejected steps hold λ
between 1e-4 and 1e-1 (C0p's falls to 1e-8). C4 halves C0d's CG iterations and breaks even in seconds; C1f does not pay; D23's
condition is not met here. The author's decisions of 2026-12-28 on CK1.5b's four questions: CK1.5d
(the dual's progress rule off) before CK1.3; seeds 43–44 after CK1.5d; CK1.3's settings (ℓ 200,
D4a's rule with T = 10 logged, CG cap 50) confirmed after CK1.5d; D23 judged again after CK1.5d.

Next: CK0.5 and, beside it, CK1.5d (the dual's stopping rule, signed off 2026-12-28; once #344
merges, on its own branch), then seeds 43–44 of CK1.5b's arms, then CK1.3 (the first VM runs with a preconditioner, its settings from CK1.5) once the GPUs are free. K0's gate (`/milestone-gate K0`) follows CK0.5. `hmatrix/` stays, shared
with the side track.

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
- Task IDs are `CK<milestone>.<n>`; milestones are K0–K4 (κ, the condition number; K4 since
  2026-12-21, D13 and D18);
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
  nothing from `models/`, `training/` or `optim/`, and nothing in those imports it; C5's
  trainer side (CK1.4, D6a) is on the example side, behind `datagen`.

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | The proposal as the plan of record; the objective's name, folder and IDs | draft 0.1; "NTK preconditioning", `docs/preconditioning/`, milestones K0–K3 (K0–K4 since 2026-12-21, D18), tasks `CK<m>.<n>` | – | every task | signed off 2026-12-14: as recommended (draft 0.1 as the plan of record; "NTK preconditioning", `docs/preconditioning/`, milestones K0–K3, tasks `CK<m>.<n>`) |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64, as Phases 5–10 and O0 | – | CK0.3 | signed off 2026-12-14: as recommended (testbed 2D Poisson stage 3 (n = 129, K = 64), s = 64) |
| D2 | Formulation | the output-space step, opt-in (`GaussNewtonConfig::solve`), primal by default | – | CK1.1 | signed off 2026-12-21 (the author), as recommended |
| D3 | Arms | C0p, C0d, C1, C2; C3 if K0 asks | CK0.3 | CK1.2 | signed off 2026-12-16: as recommended by CK0.3, option (a) (arms C0p, C0d and C1; C2 and C3 dropped; C4, Nyström of the whole batch matrix, added only if CK0.4 passes) |
| D4 | Refresh | T ∈ {10, 50} | CK0.3 | CK1.2 | signed off 2026-12-16: as recommended by CK0.3 (T ∈ {10, 50}, T = 10 the default; CK1.2 logs CG iterations against the preconditioner's age, and D4 is revisited then) |
| D5 | Settings | full batch on N = 100 subset 0, and GN200 on N = 1,000; μ = 0; draft 0.3: decided at K1's gate with CK1.3's counts (CK1.3 at GN-D's setting, μ = 1e-4) | – | CK2.1 | signed off 2026-12-21 (the author), as recommended |
| D6 | Format and code | HODLR, own code, host f64, ndarray and LAPACK behind `datagen`; dense device apply in 2D | – | CK0.2 | signed off 2026-12-14: as recommended (HODLR, own code, host f64, ndarray and LAPACK behind `datagen`; dense device apply in 2D) |
| D7 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HC1–HC3 as written (draft 0.3: and HC4's) | – | CK2.1 | signed off 2026-12-21 (the author), as recommended |
| D3a | D3 amended (draft 0.3): arms | C0p, C0d, C1 and C4 (ℓ ≤ 200, P's shift the system's c) in K1 now; C5 and C6 by CK1.4 only if CK0.5 passes K0's gate; C2 and C3 stay dropped | the reopening | CK1.2 | signed off 2026-12-21 (the author), as recommended |
| D4a | D4 amended (draft 0.3): refresh | rebuild when a step's CG count exceeds 1.5 times the first count after the last build in the same decade of λ (no reference yet, no trigger), or at 50 steps; fixed T = 10 logged beside it in CK1.3; revisited at K1's gate | the reopening | CK1.2 | signed off 2026-12-21 (the author), as recommended |
| D6a | D6 amended (draft 0.3): applying C5 and C6 | a HODLR solve of K̂ + cI on the host in f64, refactored when c changes, once per CG iteration, kept positive definite; implemented on the example side behind `datagen` (nothing in `optim/`, `models/` or `training/` imports `hmatrix/`); C1 and C4 on the device | the reopening | CK1.4 | signed off 2026-12-21 (the author), as recommended |
| D8 | Reopening | – | – | CK0.5 | signed off 2026-12-21 (the author): CK0.4's option (c) of 2026-12-18 reversed; C5 and CK0.5 (a hybrid C4 + C5 if the literature suggests it); a path to a measured speed-up asked for (whether K1 starts with C4 beside CK0.5: D9; a refresh rule: D4a); K0's gate rewritten (D10); 2D Poisson, the FNO, deterministic full-batch Gauss–Newton; Navier–Stokes K3 or later |
| D9 | K1 beside CK0.5, with C4 | yes: CK1.1–CK1.3 start once signed off, needing D2, D3a and D4a but not K0's gate; CK1.3 at GN-D's setting (N = 100 subset 0, full batch, μ = 1e-4, CG cap 50), C4 against C0p and C0d, one seed | the reopening | CK1.1 | signed off 2026-12-21 (the author), as recommended |
| D10 | K0's gate rewritten | proposal §10: CK0.4's rule with the rival the cheapest of none, C1 and C4 (ℓ ≤ 200), condition 1 against that rival, one construction setting at every B, its products as counted (peel's formula at B = 100), T = 10, worst of 3 seeds; C5 or C6 joins D3 if it serves every case of λ = 1e-5 that needs a preconditioner; λ = 1e-8 reported; K0 closes with CK0.5 either way | the reopening | CK0.5 | signed off 2026-12-21 (the author), as recommended |
| D11 | The hybrid C6 in CK0.5 | yes, on the same matrices as C5 (the GN runs' kernels share a global leading direction, CK0.3's finding 2) | the reopening | CK0.5 | signed off 2026-12-21 (the author), as recommended |
| D12 | CK0.5's batch sizes | B = 4, 8, 16 on CK0.4's dense matrices; B = 32 matrix-free through the network's products only if one batch product takes under a minute on the Mac; otherwise CK0.4's extrapolation to B = 100 | the reopening | CK0.5 | signed off 2026-12-21 (the author), as recommended |
| D13 | K3 a planned milestone on Navier–Stokes | – | – | CK3.1 | requested 2026-12-21 (the author): K1's best preconditioner (C4, or C5 or C6 if CK0.5 passes) on Gauss–Newton on Navier–Stokes (`train_navier_stokes`, `FNO<5>`, CP4.4a's chunked residual) against the replication's stall baseline (CP4.4b's seeds, P5's GN-200, GN-fixed and hybrid) on the four axes with wall clock, conditional on K1's gate |
| D14 | K3's entry bar | K1's gate: the best preconditioned arm of CK1.3 (or CK1.4) reaches the better unpreconditioned arm's final Φ in ≤ 0.8× its wall clock, construction included, test error 4 within 1.1×; otherwise K3 closes empty | – | CK3.1 | signed off 2026-12-21 (the author), as recommended |
| D15 | K3's form | C4 in its primal form (Nyström of JᵀJ) at full batch and GN-200, where the dual is 25× and 5× the primal; C5 or C6 only in the dual at a batch ≤ 40 (GN-40), if CK0.5 passed | CK3.1 | CK3.2 | signed off 2026-12-21 (the author), as recommended |
| D16 | K3's construction budget | the previous steps' CG Krylov vectors first; sketched products at most 10 per build at full batch and 50 at GN-200 (about 3 h each); D4a's rule; none where CK3.1 finds CG below 10 iterations a step | CK3.1 | CK3.2 | signed off 2026-12-21 (the author), as recommended |
| D17 | K3's arms, seeds and comparison | the baseline (full batch, chunks of 50), GN-200 and Hybrid-1's second stage, preconditioned; seed 42 first, 43–44 only where an arm separates; against CP4.4b's seeds and P5's arms, reused; the four axes and wall clock | CK3.1 | CK3.3 | signed off 2026-12-21 (the author), as recommended |
| D18 | K4, the old K3 | optional: a successor proposal for 3D Poisson with H² and Burgers; nothing in K3 waits for it | – | CK4.1 | signed off 2026-12-21 (the author), as recommended |
| D19 | A 1D Burgers stage in K1 (draft 0.4) | yes: CK1.5 on the Mac, beside CK1.3, holding neither CK1.3 nor K1's gate; CK1.3's ℓ and refresh may be chosen from it if it finishes first | the author's request 2026-12-23 | CK1.5a | signed off 2026-12-23 as recommended; changed the same day by the author: CK1.5 before CK1.3 (CK1.3 needs CK1.5b; its ℓ, refresh rule and CG cap are chosen from CK1.5's results) |
| D20 | CK1.5's setting (draft 0.4) | `RECIPE=petscml`, Gauss–Newton at D12 with μ = 0 (G0), target test L² 1e-3 within 100 steps, seed 42 then 43–44 only where arms separate (best preconditioned arm outside 0.8–1.25× C0d's time to target); N = 200 by `N_TRAIN` if a C0d step takes over 120 s on the Mac (likely: about 140 batch products a step) | – | CK1.5a | signed off 2026-12-23 (the author), as recommended |
| D21 | C1 on Burgers (draft 0.4) | C1f: the real Fourier basis of s points per sample, the batch's mean diagonal from 20 probes, built in CK1.5a | – | CK1.5a | signed off 2026-12-23 (the author), as recommended |
| D22 | CK1.5's first-order reference (draft 0.4) | A1 (AdamW, PETScML's reference) on the Mac to the same target, at most 500 epochs | – | CK1.5b | signed off 2026-12-23 (the author), as recommended |
| D23 | C4b, C4 plus dense per-sample blocks of the remainder (draft 0.4) | not now: CK1.5c only if CK1.5b shows C4 at λ ≤ 1e-5 above half of C0d's CG iterations a step | – | CK1.5c | signed off 2026-12-23 (the author), as recommended; changed 2026-12-28 (the author, CK1.5b's question 4): CK1.5b did not meet the condition only because the dual's stall kept λ above 1e-5, so it is judged again after CK1.5d |

## K0: Feasibility

**Gate (draft 0.2, superseded 2026-12-21):** go on if HC1 holds and C2 lowers κ at least 10× below C1 with at most 500
products (proposal §10); D3 and D4 put to the author. CK0.1's corrections (its
"Corrections for K0's gate") go into both proposals' next drafts at the gate. CK0.3 found the κ
bar not met, and D3 dropped C2 (2026-12-16). The gate therefore stays open until CK0.4, and K1
starts only if C4 still serves there with ℓ ≤ 200 columns. CK0.4 found it serves in part (at
λ = 1e-2 only), and the author decided on 2026-12-18 to stop at K0
(its option (c)): K1 does not start (superseded 2026-12-21: D8 reopened the objective; K1's
start is D9's). D3's arms go into the proposal's next draft (§5.1, §12) at the
gate too.

**Gate:** (draft 0.3, D10, signed off 2026-12-21; it replaces the one above) CK0.4's rule (its plan, fixed in
2768263) applied to C5 and to C6 in C4's place: the rival the cheapest of none, C1 and C4 at
ℓ ≤ 200; condition 1 κ(rival)/κ(C5) ≥ 10; one construction setting the same at every B, its
cost A the batch products counted at each B and, at B = 100, peel's formula at that B's levels
(or the sampling method's count); T = 10; a randomised construction scored by the worst of 3
seeds. C5 or C6 joins D3's arms (CK1.4) if it serves every case of λ = 1e-5 that needs a
preconditioner (where C4 failed on the GN runs); λ = 1e-8 is reported, not required. CK0.5's plan restates the rule before any
measurement. K0 closes with CK0.5 whatever the verdict; K1 is not held by it (D9). CK0.1's
corrections and D3a's arms go into the proposal's next draft at the gate, and so does §5.2's
C4: M = K̂ + cI, M⁻¹ = U(Λ + c)⁻¹Uᵀ + c⁻¹(I − UUᵀ), as CK0.4 measured it, in place of the
Frangella form (the author's decision 2026-12-21, CK1.2a's question 1).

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
  decided 2026-12-18 (the author): option (c), stop at K0; reversed 2026-12-21 (the author, D8).
- [ ] **CK0.5 A hierarchical matrix of the whole batch (C5) and the hybrid (C6).** Added
  2026-12-21 (the author, D8; proposal draft 0.3, §0.2, §5.1–§5.3). First a reading note in its
  plan: hierarchical and hybrid (global low rank plus a hierarchical remainder) approximations
  of a kernel over a product index set, and preconditioner refresh for sequences of systems
  (proposal §13's draft 0.3 list). Then in `ntk_study` (Mac, `datagen`), on CK0.4's batch
  matrices (s = 32, the three runs, `runs/2d_poisson_ntk_nystrom/`): the HODLR ranks of the
  whole B-sample matrix under two trees (`ClusterTree::new` on [B, s, s]; samples split
  first) at tolerances from 1e-2 down to Bλ/‖K‖, from dense, before any construction; then C5
  by `peel` on products of the stored matrix (and an HSS or H² sampling construction if the
  reading and the ranks ask for one), and C6 (C4's ℓ columns, C5 on the remainder); κ and CG
  iterations of C5 and C6 at λ = 1e-2, 1e-5 and 1e-8 against none, C1 and C4 (ℓ ≤ 200) on the
  runs' residuals, plain and reorthogonalised as in CK0.4, at D12's batch sizes; each
  construction's batch products against a step's 50–150 CG iterations. If the plan asks for
  samples split first, a new `ClusterTree` constructor beside `new` (no change to `new`).
  *Done when:* `docs/preconditioning/results/CK0.5.md` with D10's verdict for C5 and C6.
  *Needs:* CK0.4, D8, D10, D11, D12. May run beside K1. *Machines:* the Mac. *Sign-off:* the
  verdict, and D3a's C5 and C6 with it.

## K1: The output-space solve

Beside CK0.5 (D9, signed off 2026-12-21): CK1.1–CK1.3 do not wait for K0's gate; CK1.4 does.
CK1.5 (draft 0.4, D19 as changed 2026-12-23) runs before CK1.3: CK1.3 needs CK1.5b, and K1's gate
follows CK1.3. CK1.5c (conditional, D23) holds neither.

**Gate:** the dual step equals the primal step at full CG convergence, at μ = 0 and μ > 0;
each preconditioner symmetric positive definite; the construction's products counted in
`costs.json`; constraint 1 shown (proposal §9); since draft 0.3, CK1.3's counts in its results
file, on which D4a and D5 are revisited.

- [x] **CK1.1 `cg_dual` and the step.** Done 2026-12-21: plan and record
  `docs/preconditioning/tasks/CK1.1.md`. `optim/gauss_newton/dual.rs` (proposal §4, §6):
  `cg_dual` and the output-space step behind `GaussNewtonConfig::solve` (`Primal` by
  default, `Dual`), an `OutputPreconditioner` trait on flattened output tensors, so the
  module still imports no model. *Done when:* on a small FNO the dual step equals the primal
  step at full CG convergence, at μ = 0 and at μ > 0; constraint 1 shown by the
  `fno_bit_identity` dumps and every existing test passing unedited. *Needs:* CK0.4, D2, D9
  (K0's gate until 2026-12-21). *Machines:* the Mac.
- **CK1.2 The preconditioners**, split 2026-12-21 at its start (four modules: the optimiser,
  the run files, the trainer and an example, and Mac runs) into CK1.2a and CK1.2b below; the
  text that follows is the task as planned, which the two together meet.
  - [x] **CK1.2a C1, C4 and the refresh rule in the optimiser.** Done 2026-12-21: plan and
    record `docs/preconditioning/tasks/CK1.2a.md`. In `optim/gauss_newton/` only
    (no model import): C1 (the per-sample 2D sine basis with the batch's mean sine diagonal,
    estimated by Hutchinson probes in sine coordinates; the grid side given by the trainer) and
    C4 (column-sampled Nyström of the whole batch kernel from ℓ columns, P = K̂ + cI as CK0.4
    measured it) as `OutputPreconditioner`s built from the step's kernel products, D4a's
    rebuild rule and a fixed T, owned by `GaussNewton` behind `GaussNewtonConfig` (the dual
    solve only), the construction's passes counted in the step's, age and rebuilds from
    `GaussNewton::output_step` (`GnStep` unchanged), the preconditioner and the rule's state in
    `GaussNewtonState` (absent: today's bytes). *Done when:* each preconditioner symmetric positive definite on random vectors
    and equal to its dense definition on a small kernel; D4a's rule and T on scripted CG
    counts; a dual step with each counting its construction's passes; resume equal to the
    uninterrupted steps; constraint 1 (the dumps, every existing test unedited). *Needs:*
    CK1.1, D3a, D4a. *Machines:* the Mac.
  - [x] **CK1.2b The trainer, the run files and the Mac runs.** Done 2026-12-22: plan and
    record `docs/preconditioning/tasks/CK1.2b.md`, the Mac runs
    `docs/preconditioning/results/CK1.2b.md`. C4 and the batch, decided 2026-12-21 (the
    author, option (a) of the plan's question 1): a C4 run trains at full batch with an
    unshuffled training loader, `build_components` refusing a smaller batch as for L-BFGS;
    C1 is unrestricted; existing runs and configs unchanged. Not taken: (b) C4 under shuffle
    or mini-batches, rebuilt by D4a's rule; (c) a permutation-aware C4, which maps its columns
    through the loader's sample order, a possible later task should C4 be wanted with
    mini-batches. The step record and
    `ObjectiveEvaluations`' rule for a dual step (below), the construction's products in
    `costs.json`, `train_poisson`'s `GN_SOLVE`, `GN_OUTPUT_PRECONDITIONER`,
    `GN_PRECOND_REFRESH`, run names `_dual_<arm>`, existing run files unchanged; the short Mac
    run per arm. From CK1.2a: whether mini-batch Gauss–Newton refuses C4 (built on one
    batch's outputs; a batch of another size rebuilds it, one of the same size would reuse
    it). *Done when:* CK1.2's *Done when* below. *Needs:* CK1.2a. *Machines:* the Mac.

  The task as planned: C1 and C4 (D3a), D4a's refresh rule beside a fixed T, and
  cost counting (proposal §5, §5.5); `train_poisson`'s `GN_SOLVE=dual`,
  `GN_OUTPUT_PRECONDITIONER=c1|c4`, `GN_PRECOND_REFRESH`, run names `_dual_<arm>`. From
  CK1.1: the trainer passes the preconditioner through `GaussNewton::step_chunked_with`; a
  dual step's passes (a JVP for Jθ at μ > 0, a VJP per tried candidate, a JVP for the judged
  J p, no warm start) do not follow the primal rule `ObjectiveEvaluations` recovers, so the
  step record names its solve and the dual gets its own rule before a dual run's
  `gn_steps.csv` is read by `RunDir::curve`.
  *Done when:* each preconditioner symmetric positive definite on random vectors; the
  construction's products in `costs.json` with the step's; a short Mac run per arm,
  with CG iterations logged against the preconditioner's age and λ. *Needs:* CK1.1, D3a, D4a.
  *Machines:* the Mac.
- [ ] **CK1.3 The first training runs with a preconditioner** (added 2026-12-21, D8; proposal
  §5.5). C4 (ℓ ≤ 200) against C0p and C0d at GN-D's setting (stage 3, s = 64, Phase 7's N = 100
  subset 0, full batch, μ = 1e-4, CG cap 50 as GN-D), one seed first, each arm to the same number of steps as
  Phase 10 T4's GN-D (25); per step the CG iterations, λ, the preconditioner's age and
  rebuilds (D4a's rule and fixed T = 10), the construction's products, Φ and the test error
  against wall-clock. From CK1.2b (the author's decision of 2026-12-21): C4 trains on a fixed
  sample order (full batch, unshuffled) while C0p and C0d keep the shuffled one; at full batch
  only the summation order differs. *Done when:* `docs/preconditioning/results/CK1.3.md`: CG iterations
  per step and wall-clock to GN-D's final Φ for each arm, and where along the run C4 stops
  paying; its gain is bounded (GN-D's steps already take at most 50 iterations) and μ = 1e-4
  keeps the shift above the λ = 1e-5 column (proposal §5.5). From D19 as changed 2026-12-23 (the
  author): C4's ℓ, the refresh rule (D4a's or a fixed T) and the CG cap are chosen from CK1.5's
  results before CK1.3 starts, the C0p and C0d arms at the same CG cap (Phase 10 T4's GN-D, cap
  50, then a reference rather than a like-for-like arm if the cap changes). *Needs:* CK1.2,
  CK1.5b (the comparison done and its report written), CK1.5d (the author, 2026-12-28: CK1.3
  waits on it; its settings ℓ 200, D4a's rule with T = 10 logged and CG cap 50 confirmed after it),
  D9, D19. *Machines:* the VM (the author's go). *Sign-off:* D4a and D5
  revisited on its counts.
- [ ] **CK1.4 C5 and C6 in the trainer** (added 2026-12-21, D8; only if CK0.5 passes K0's
  gate). The arms CK0.5 passed, applied as D6a says (an `OutputPreconditioner` on the example
  side, behind `datagen`), refreshed by D4a's rule; `GN_OUTPUT_PRECONDITIONER=c5|c6`; a short Mac run per arm and CK1.3's setting on the VM.
  *Done when:* each SPD on random vectors; its products in `costs.json`; CK1.3's table extended
  by the arm. *Needs:* CK1.3, CK0.5 and K0's gate, D3a, D4a, D6a. *Machines:* the Mac, then the VM
  (the author's go).
- **CK1.5 The 1D Burgers stage** (added 2026-12-23, the author's request; proposal draft 0.4
  §5.7, D19–D23): Gauss–Newton training with the output-space preconditioners end to end on the
  Mac, before CK1.3 (D19 as changed 2026-12-23: CK1.3 needs CK1.5b and takes its ℓ, refresh
  rule and CG cap from CK1.5's results). Split at planning into:
  - [x] **CK1.5a The timing probe and C1's periodic form.** Done 2026-12-23: plan, record and
    the probe's table `docs/preconditioning/tasks/CK1.5a.md`; t ≈ 0.135 s a batch product on
    Metal (0.96 on Flex), so CK1.5b runs on Metal at N = 1,000 (no D20 fallback). A probe first: 3 steps each of
    C0p, C0d and C4 at D20's setting (`train_burgers`, `RECIPE=petscml`,
    `OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=0`, `GN_SOLVE=dual`, `GN_OUTPUT_PRECONDITIONER=c4`)
    on Flex and Metal, seconds per step and per C4 build, which fixes the backend and D20's
    fallback. Then C1f (D21): a periodic 1D variant of `OutputPreconditionerConfig` (the real
    Fourier basis of s points, the mean diagonal from probes; its factors in the state's bytes)
    and Burgers' grid in its `GnLiterals` so `GN_OUTPUT_PRECONDITIONER=c1` builds it; `N_TRAIN`
    only if the probe asks. *Done when:* the probe's table in the task's plan; C1f symmetric
    positive definite on random vectors and equal to its dense definition on a small kernel;
    resume bit for bit; constraint 1 (the `fno_bit_identity` dumps, every existing test
    unedited). *Needs:* CK1.2b, D19, D20, D21. *Machines:* the Mac.
  - [x] **CK1.5b The runs.** Done 2026-12-27: `docs/preconditioning/results/CK1.5.md`, plan and
    record `docs/preconditioning/tasks/CK1.5b.md`; seed 42 only: seeds 43–44 run after CK1.5d
    (the author, 2026-12-28; D20's measure is undefined with no dual arm at 1e-3); C1f did not
    pay, so the C1/C1f merge below is not done.
    A1, C0p, C0d, C1f and C4 at D20's setting, seed 42, each to test
    L² 1e-3 or 100 steps (A1 500 epochs), D4a's rule; seeds 43–44 where D20 asks. On Metal at
    N = 1,000 (CK1.5a's probe), every arm on Metal (Flex starts from other weights). From
    CK1.5a's code review: if C1f pays, C1 and C1f become one basis-diagonal preconditioner
    (one build loop, a per-basis transform; C1's 2D path bit for bit), and the Rademacher probe
    draw (four copies) one helper. *Done when:*
    `docs/preconditioning/results/CK1.5.md`: per arm and step the CG iterations, λ, the
    preconditioner's age, builds and their products, seconds; per arm the seconds, steps and
    passes (builds included) to 1e-3 and the final test L² (an arm that misses 1e-3, A1 among
    them, reports its best and the time to it); the algorithms' measured build and
    apply cost against §5.7's formulas; CK1.3's ℓ, refresh rule and CG cap, chosen from them.
    *Needs:* CK1.5a, D22. *Machines:* the Mac. *Sign-off:* whether CK1.3's settings change, and D23.
  - [ ] **CK1.5d The dual's stopping rule** (proposed 2026-12-27 by CK1.5b's results; signed off
    2026-12-28 (the author): this remedy, and CK1.3 waits on it). CK1.5b found the dual CG stopping on Martens' progress rule, which watches
    the dual quadratic, at a relative residual of about 0.3, where the iterate p(y) = −Jᵀy raises
    Φ's model; the rejected steps hold λ between 1e-4 and 1e-1 and no dual arm reaches 1e-3. A
    `GaussNewtonConfig` setting for the dual's progress rule (off: CG to its relative tolerance or
    the cap) and a `GN_CG_PROGRESS_TOL` variable, every existing output unchanged; then C0d and C4
    rerun at CK1.5b's setting, seed 42. *Done when:* the reruns in `CK1.5.md` beside CK1.5b's, with
    rejections, λ and the seconds to 1e-3; whether the dual arms then reach 1e-3 and C4 pays;
    constraint 1 (the `fno_bit_identity` dumps, every existing test unedited); D23 judged again
    on the reruns, and seeds 43–44 of CK1.5b's arms follow (the author, 2026-12-28). *Needs:*
    CK1.5b. *Machines:* the Mac.
  - [ ] **CK1.5c C4b (optional, D23).** C4 plus the dense diagonal blocks of the Nyström
    remainder (§5.7): single-sample kernel products, each block's eigendecomposition with
    negative eigenvalues clamped, and the Woodbury apply, recomputed per shift. *Done when:* SPD
    on random vectors and equal to its dense definition; definite also with the step's own
    finite-difference products (the smallest eigenvalue of each Dᵢ and of the k × k matrix
    recorded); its products and the single-sample calls' time in `costs.json` and the results;
    CK1.5's table extended by the arm. *Needs:*
    CK1.5b and D23's condition met. *Machines:* the Mac. CK1.5b (2026-12-27): the condition is not
    met (no dual arm reached λ ≤ 1e-5; C4 took half of C0d's CG iterations), so CK1.5c is not
    started. D23 changed 2026-12-28 (the author): judged again after CK1.5d, since λ ≤ 1e-5 was
    out of reach only because of the dual's stall (as signed off it left C4b to 2D).

## K2: The experiment

**Gate:** HC2 and HC3 judged in `docs/preconditioning/results.md`.

- [ ] **CK2.1 The experiment.** D3's arms at D5's settings, D7's budget and seeds, on 2D
  Poisson (proposal §5.4, §7: about 25 GPU-h). *Done when:* `docs/preconditioning/results.md`
  with HC2 and HC3 judged (and HC4's training half if C5 or C6 joins). *Needs:* CK1.3 (CK1.4 if
  CK0.5 passes), K1's gate, D3a, D5, D7. *Machines:* the VM. *Sign-off:* the
  verdicts.

## K3: The preconditioners on the Navier–Stokes stall

Planned since 2026-12-21 (the author, D13; proposal §5.6). Runs only if K1's gate shows the
speed-up of D14; otherwise closed empty with CK1.3's counts.

**Gate:** CK3.3's results judged: per arm, the stall (steps at the top, test metric ≥ 0.56,
and the first step below 0.5) and the four axes with wall clock, against its unpreconditioned
twin from the replication.

- [ ] **CK3.1 Where a Navier–Stokes step's cost is.** No new runs of the trainer: from the step
  files of the replication's CP4.4b (our Gauss–Newton, seeds 42–44) and P5's GN-200, GN-fixed and
  Hybrid-1 (draft #322), CG iterations, λ and wall clock per step; κ of G + μI at about 3 saved
  weights from P5's CP5.6 (`lanczos` on a 200-sample batch, reused, not rerun) and, by products, the size of a few cross-sample blocks and
  the leading eigenvalues a Nyström sketch would capture. *Done when:*
  `docs/preconditioning/results/CK3.1.md`: where along each run CG costs more than D16's
  construction would, and D15–D17 confirmed or revised. *Needs:* K1's gate (D14), D13; the
  replication's CP4.4b and CP5.3, CP5.4, CP5.6, CP5.7 (P5, draft #322). *Machines:* the Mac; the VM
  only for the products of the cross-sample blocks, or a full-batch `lanczos` point (about 9.5 h
  each) if the batch-200 κ does not carry over (the author's go). *Sign-off:* D15–D17
  as revised.
- [ ] **CK3.2 The preconditioner on Navier–Stokes.** K1's best arm in D15's form on
  `train_navier_stokes` (`FNO<5>`, CP4.4a's chunked residual): C4 as a primal Nyström of JᵀJ
  built first from the previous steps' CG Krylov vectors, then sketched products within D16's
  budget, refreshed by D4a's rule; GN-40 in the dual only if C5 or C6 passed CK0.5. Every
  existing Navier–Stokes output unchanged (constraint 1). *Done when:* the preconditioner SPD on
  random vectors; its products in `costs.json`; a short Navier–Stokes smoke at `GN_CHUNK=2` on
  the Mac, as CP4.4a's; the `fno_bit_identity` dumps. *Needs:* CK3.1, CK1.2 (CK1.4 for GN-40),
  D15, D16. *Machines:* the Mac.
- [ ] **CK3.3 The runs.** D17's arms, seed 42 first (3 runs × 24 h = 72 GPU-h; GN-40 24 h more),
  seeds 43–44 only where an arm separates (up to 216 GPU-h); against CP4.4b's seeds and P5's
  arms, reused. *Done when:* `docs/preconditioning/results/CK3.3.md` with the K3 gate's
  judgement, the figures by `replication_plots` (P5's runtime figure included). *Needs:* CK3.2,
  D17. *Machines:* the VM (the author's go). *Sign-off:* the verdicts.

## K4: Successor proposal (optional)

The old K3, renumbered 2026-12-21 (D18).

**Gate:** a successor proposal drafted, or K4 closed empty by the author.

- [ ] **CK4.1 The successor proposal** (CK3.1 until 2026-12-21). 3D Poisson with H² (strong
  admissibility), and Burgers (proposal §5.6, "What stays optional"). *Done when:* a draft
  proposal in `docs/design/`, or the author closes K4. *Needs:* CK2.1 (and K2's gate), D18.
  *Machines:* the Mac. *Sign-off:* whether to go on.
