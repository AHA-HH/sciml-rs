# Fitted residual preconditioner roadmap

The tasks of `docs/design/fitted-residual-preconditioner.md` (draft 0.6), Section 10 and, from F0b
on, Section 15.8, in the order they are taken. The proposal is the full record: where a task's *Done when* and the
proposal differ, the proposal wins. Progress is logged in `docs/fitted-residual/progress.md`;
each task's plan is `docs/fitted-residual/tasks/<ID>.md`, written when it starts; each
milestone's gate report is `docs/fitted-residual/gates/<milestone>.md`; results in
`docs/fitted-residual/results/`, F2's in `docs/fitted-residual/results.md` (proposal §10).
This is the side track to the NTK preconditioning objective (`docs/preconditioning/roadmap.md`,
the main line), whose `hmatrix/` (its CK0.2) it extends.

Status: **Reopened 2026-12-21 (the author); F0b measured 2026-12-22, its verdicts awaiting the
author's sign-off.** D11–D19 signed off 2026-12-21 (the
author): D11–D16, D18 and D19 as recommended, D17 changed (designed probes an F0b arm from the
start). The track closed at
F0 on 2026-12-16 with a negative result for the residual form: HB1 fails
(`docs/fitted-residual/results/CF0.2.md`, `docs/fitted-residual/gates/F0.md`). The author
reopened it on 2026-12-21 with a new main form, reversing D10 (i): a fitted map as a change of
metric on the data loss (proposal draft 0.6, Section 15). The residual form's F1–F3 (never
started) are withdrawn, and F1–F3 are redefined below; D2, D3, D5 and D6 are moot with the
residual form, and D8 stays open for F2's budget and seeds. The shared `hmatrix/`, with `fit`, stays the code base.

CF0.3 (the metric study) done 2026-12-22: HM1 and HM2 fail
(`docs/fitted-residual/results/CF0.3.md`). The gate's branch: the metric form fails on Poisson and
the track closes again. The result covers this metric on the data loss, on 2D Poisson; it
does not show that hierarchical matrices, or preconditioning the data loss, do not help
(the report's "Scope"). CF0.4 and F1–F3 depend on the author's answer.

Next: the author's sign-off of the verdicts, D13 and D15; then F0b's gate and the close.

## How to read this file

- `- [ ]` is open, `- [x]` done. The tick is part of the task's own pull request, so a task
  counts as done once that PR is merged into `main`.
- A task is **runnable** when it is open, has no branch or open PR, and everything in its
  *Needs* is done: the tasks ticked on `main`, the decisions signed off in the table below.
  Every task also needs **D0**.
- `/next-task` (`.claude/skills/next-task`) takes the first runnable task in the order of
  this file unless the author names one; `/milestone-gate` closes a milestone by writing
  its gate report and changing its `**Gate:**` line to `**Gate (closed <YYYY-MM-DD>):**`.
- A task too big for one reviewable PR is split here into lettered sub-tasks (CF0.1a,
  CF0.1b), each with its own *Done when* and *Needs*, before it starts.
- Task IDs are `CF<milestone>.<n>`; milestones are F0–F3; branches `fitted-residual/<id>`.
  Always name the objective with the number in prose elsewhere ("fitted-residual CF0.1").
- *Needs* may name another objective's task by its ID (`CK0.2` is the NTK preconditioning
  objective's); it is met when ticked on `main` in that objective's roadmap.
- *Machines* names what a task's runs need besides the Mac. Every VM step runs at the
  author's go. *Sign-off* marks a task whose PR ends with questions for the author.
- **Constraint 1** applies to every task: every existing output stays bit for bit
  identical (proposal §1.4). The new loss is a new `TrainLoss` variant; the fitting code
  extends the main line's new `hmatrix/` module (D7).
- **Priority** (D9; from F0b D19): F0 (CF0.1, CF0.2) ran right after the main line's CK0.2.
  F0b runs on the Mac beside the NTK objective's reopening; its measurements are CG counts, not
  timings, so the two need not take turns. VM steps run at the author's go.

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | The proposal as the plan of record; the objective's name, folder and IDs | draft 0.1; "Fitted residual preconditioner", `docs/fitted-residual/`, milestones F0–F3, tasks `CF<m>.<n>` | – | every task | signed off 2026-12-14: as recommended (draft 0.1 as the plan of record; "Fitted residual preconditioner", `docs/fitted-residual/`, milestones F0–F3, tasks `CF<m>.<n>`) |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64; F0 also at n = 65 | – | CF0.2 | signed off 2026-12-14: as recommended (stage 3 (n = 129, K = 64), s = 64; F0 also at n = 65) |
| D2 | Residual grid and norm | CGL interior through T_uc, Clenshaw–Curtis weighted (the error metrics' path) | – | – | moot 2026-12-21 (the residual form withdrawn) |
| D3 | Arms | P0, P1, P3a, P3b, P4 and labels only; P2 only if F0 asks | CF0.2 | – | moot 2026-12-21 (the residual form withdrawn; the metric form's arms are proposal §15.7) |
| D4 | Fitting route | both in F0; the gate picks one | – | CF0.1 | signed off 2026-12-14: as recommended (both fitting routes in F0; F0's gate picks one). The pick, signed off 2026-12-16, as recommended by CF0.2: `fit_then_compress`, if a fit from fixed labels is used at all |
| D5 | Boundary | a penalty β, relative, not a hard constraint (which would change the model) | – | – | moot 2026-12-21 (the residual form withdrawn) |
| D6 | Label budgets and batches | n_ℓ ∈ {25, 100, 250} (Phase 7's nested subsets), the unlabelled pool the rest of the 1,000; batches drawn in proportion | – | – | moot 2026-12-21 (the metric form uses every label) |
| D7 | Code | `fit` in the main line's `hmatrix/`, host f64, behind `datagen`; dense device apply in 2D | – | CF0.1 | signed off 2026-12-14: as recommended (`fit` in the shared `hmatrix/`, host f64, behind `datagen`; dense device apply in 2D) |
| D8 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HB1–HB3 as written | – | CF2.1 | open for its budget and seeds (F2 of the metric form uses them); its bars moot (HB2, HB3 withdrawn; HM1–HM3 in D16) |
| D9 | Priority | after the main line: F0 when the main line's K0 is done, F2 on GPUs the main line is not using | – | CF0.1 | signed off 2026-12-14, changed from the draft: F0 (CF0.1, CF0.2) runs right after the main line's CK0.2 (the HODLR core), not after all of K0; the side track pauses after F0: F1 needs a new author decision (D10), taken after F0's gate and the main line's CK0.3, on where a data-fitted map is used (the residual loss as drafted, or as a metric on the data loss) |
| D10 | Where a data-fitted map is used (added 2026-12-14 with D9's change) | – (the residual loss as drafted, or as a metric on the data loss; CF0.2's open questions) | F0's gate | CF1.1 | signed off 2026-12-16, as recommended by CF0.2. (i) Not pursued: every fitted map is singular to working precision, so a data-loss metric would need a damping or a tail, which would set it off the labels' span. (ii) Fixed smooth labels do not stand in for designed probes (250 leave 0.11 of G undetermined, 0.095 with its symmetry); designed probes would be the classical hierarchical construction from the operator, not a fit from data. (i) reversed by the author 2026-12-21: the main form is now a fitted map as a metric on the data loss (proposal §15); (ii) stands as a finding, and designed probes and a symmetric fit stay as candidate arms (D17) |
| D11 | Milestone and IDs from the reopening | F0b, tasks CF0.3 and CF0.4 (F0's numbering continued); F1–F3 redefined (proposal §15.8), reusing the IDs of the residual form's never-started tasks | – | CF0.3 | signed off 2026-12-21 (the author), as recommended |
| D12 | The metric's form and power | M_α = (ĜĜᵀ)^(−α/2), physical units, learning grid, 1 on the lowest sine mode, per-sample relative by ‖u_j‖²; F0b measures α ∈ {1/2, 1, 3/2, 2, 3}; training α = 2 first, α = 1 only with a symmetric fit | – | CF0.3 | signed off 2026-12-21 (the author), as recommended |
| D13 | Where M enters | V1 (M in the loss) in F1–F2; V2 (M in Gauss–Newton's matrix only) an extra F2 arm only if V1 raises error 4 | CF0.3 | CF1.1 | signed off 2026-12-21 (the author), as recommended |
| D14 | Off the labels' span | the span at tolerance τ, swept over {1e-2, 1e-4, 1e-6} in CF0.3, chosen so τ^(−α) stays below the exact metric's largest eigenvalue; Mspan with a constant tail c (control c = 1); Mfit damped with its own extrapolation, δ from the on-span spectrum; Jacobi tail a control | – | CF0.3 | signed off 2026-12-21 (the author), as recommended |
| D15 | Where to linearise | Poisson: one fixed fit from all training pairs, no refresh; nonlinear maps: the best linear fit, fixed; α refitted from K only if F0b finds it differs between runs | CF0.3 | CF1.1 | signed off 2026-12-21 (the author), as recommended |
| D16 | F0b's bars | HM1 (a)–(c), HM2 (proposal §15.7): against M0, C1, Mpod, Mspan and the exact map, λ = 1e-5 and 1e-8, all three runs, §15.7's shift convention, M scaled to 1 on the lowest sine mode | – | CF0.3 | signed off 2026-12-21 (the author), as recommended |
| D17 | Sampling arms | `fit_then_compress` on each run's training pairs in CF0.3, beside Mpod and Mspan; designed probes and the symmetric fit in CF0.4, only if CF0.3's gate asks. Cost of making designed probes an F0b arm now (Mprobe in CF0.3): `peel` takes 2(k + p)·levels + leaf products, with leaves of 64 and 4 levels at s = 32, 6 at s = 64 (CK0.3's counts: 192 and 256 at k = p = 8); at CF0.2's rank 20 with oversampling 10, 304 at s = 32 and 424 at s = 64. Each product is one solver-labelled forcing (a random forcing moved to the CGL grid by T_uc, one `CollocationSolver` solve at n = 129, back by T_cu), the same solves of which CF0.3 already makes 4,096 for the dense G at s = 64; given that G the products are G Ω, so the added Mac time is minutes, not hours (an estimate, not measured). The labels are extra to the training set; on Poisson a probe costs what a training label costs. The code is the real cost: `peel` is symmetric-only, so in CF0.3 it runs on (G + Gᵀ)/2, its error bounded by G's measured asymmetry, with nothing added to `src/`; a nonsymmetric `peel` (products with G and Gᵀ, about twice the count) or Levitt and Martinsson's HSS construction (about 3k products with each, 120 at k = 20, but no HSS format in `hmatrix/`) is new `src/` code, a task of its own (D18). Either way the arm then tests the construction, not a fit from data. | – | CF0.3 | signed off 2026-12-21 (the author), changed from the recommendation: designed probes are an F0b arm from the start (Mprobe in CF0.3), built by the existing symmetric `peel` on (G + Gᵀ)/2 with no `src/` change, G's measured asymmetry reported as its error bound; the nonsymmetric `peel` or an HSS construction is a later task of its own (under D18); the symmetric fit stays a candidate arm (CF0.4) |
| D18 | Shared code | F0b adds nothing to `src/`; CF0.4's symmetric fit and nonsymmetric `peel` in `hmatrix/`, the latter shared with the NTK objective's C5 if it needs it; a HODLR Cholesky or shifted solve planned by the first task that needs it, with the owner | – | CF0.4 | signed off 2026-12-21 (the author), as recommended; amended by D17 2026-12-21: the nonsymmetric `peel` moves out of CF0.4 to a later task of its own |
| D19 | Testbed and priority | learning grid s = 32 and 64, CK0.3's three runs and four samples plus a new one-epoch Adam run; F0b on the Mac now beside the NTK reopening; F2 on the VM at the author's go | – | CF0.3 | signed off 2026-12-21 (the author), as recommended |

## F0: Feasibility

**Gate (closed 2026-12-16):** go on if HB1 holds for P3a or P3b at n_ℓ ≤ 250 (proposal §10);
the fitting route picked (D4); CF0.2's open questions put to the author with D10. *Not met:
HB1 fails, so the track closes here* (report `docs/fitted-residual/gates/F0.md`).

- [x] **CF0.1 `hmatrix::fit`.** Proposal §5.2's two routes in the main line's `hmatrix/`
  (D7): **fit then compress** (the minimum-norm dense fit, then a truncated SVD per block)
  and **fit in structure** (alternating least squares over the blocks' factors), each with a
  ridge term. *Done when:* proposal §9's test: `fit` recovers a planted HODLR G from enough
  synthetic pairs, and its error grows as pairs are removed, for both routes. *Needs:* CK0.2,
  D4, D7. *Machines:* the Mac. *Plan and measurements:* `docs/fitted-residual/tasks/CF0.1.md`.
- [x] **CF0.2 The fitting study.** Done 2026-12-16: `docs/fitted-residual/results/CF0.2.md`,
  plan `docs/fitted-residual/tasks/CF0.2.md`. HB1 fails; route proposed: `fit_then_compress`.
  The example `fit_study` (Mac, `datagen`): fit G from
  n_ℓ ∈ {25, 100, 250} labels at n = 65 and 129 (D1), both routes (D4); accuracy on and off
  the forcings' span against L_h⁻¹; κ(P L_h) for P0, P3a, P3b, P4 (host Lanczos). *Done
  when:* the tables in `docs/fitted-residual/results/CF0.2.md`, with HB1 judged and a route
  proposed. *Needs:* CF0.1, D1. *Machines:* the Mac. *Sign-off:* the route (D4), and D10
  with the questions below.
  Open questions (the author, 2026-12-14), to be answered before F1 (D10):
  (i) **Where a fitted map enters training:** a hierarchical linear map fitted from input to
  output samples, its inverse used as a change of metric in ordinary data-loss training (any
  optimiser, gradient descent included), with no PDE operator; the proposal uses the fitted
  map to precondition a PDE residual loss.
  (ii) **The sampling method:** which hierarchical-matrix sampling method to use (the main
  line's CK0.1 reads the candidates), and whether a fit from fixed data pairs can stand in
  for the designed probes such methods use. The main line's CK0.1 read the candidates
  (`docs/preconditioning/tasks/CK0.1.md`, "Question (ii)"): no paper fits a hierarchical
  matrix from fixed pairs; the methods with guarantees choose their probes.
  From CF0.1 (its plan, "What the pairs determine" and Open question 1): a block is determined
  only by as many independent inputs as it has columns, which the coarse blocks never get from
  these labels; the compressed fit is not zero off the labels' span; use a ridge above 0.
  CF0.2 reports the error per level as well as on and off the span, and the sweeps the
  in-structure fit needs.

## F0b: The metric study

**Gate** (proposal §15.8, D16): HM1 (a)–(c) and HM2 → F1 with Mfit or Mprobe, whichever passes
(b) with the lower count. HM1 (a) and (c) with Mspan or Mpod as good as Mfit or Mprobe → F1
with that arm, no hierarchical matrix, no CF0.4. HM1 (a) and (c) without (b), no bar arm
passing → CF0.4, then this gate again (or, if Mprobe misses (b) by no more than its asymmetry
bound explains, the nonsymmetric `peel` or HSS task, D18). HM1 without HM2 → F1 for
Gauss–Newton only, at the author's decision. HM2 without HM1 (a) → F1 for Adam only, at the
author's decision. Neither → the metric form fails on Poisson whatever the fit, and the track
closes again. Bar arms pass and compare as defined in proposal §15.7.

- [x] **CF0.3 The metric study.** An example (Mac, `datagen`; nothing in `src/`, D18), proposal
  §15.8: G dense on the learning grid at s = 32 and 64 (T_cu L_h⁻¹ T_uc), its asymmetry and the
  labels' numerical rank; the kernels of CK0.3's three runs (s = 32: the 4-sample matrix;
  s = 64: the three 2-sample matrices with sample 0) and of a new one-epoch Adam run;
  p per sample from K's sine diagonal; Mprobe_α by the existing `peel` on (G + Gᵀ)/2 from 304
  and 424 designed, solver-labelled products, ‖G − Gᵀ‖/2 its error bound (D17); for M0, Mex_α
  (α ∈ {1/2, 1, 3/2, 2, 3}), Mpod_α, Mspan_α, Mfit_α, Mprobe_α and C1, the data arms each from
  the run's own training pairs: κ and CG counts as a
  preconditioner, V1's counts and step quality; linearised gradient descent from the runs' own
  errors; τ swept; one shifted `Hodlr::solve`, (Ĝ + δI)⁻¹, against the dense one. Split
  2026-12-22 (program and study together are over one reviewable PR); plan of both
  `docs/fitted-residual/tasks/CF0.3.md`:
  - [x] **CF0.3a The program.** Done 2026-12-22. `examples/predict/metric_study/`: `measure` and `tables`, the
    verdict rules included. *Done when:* the plan's tests pass, and at s = 32 M0's counts agree
    with CK0.3's on the Adam run. *Needs:* CF0.2, CK0.3, D11, D12, D14, D16, D17, D19.
    *Machines:* the Mac.
  - [x] **CF0.3b The study.** Done 2026-12-22: HM1 fails (a) and (b), HM2 fails; the branch is the
    close (`docs/fitted-residual/results/CF0.3.md`). The four runs at s = 32 and 64. *Done when:*
    `docs/fitted-residual/results/CF0.3.md` with HM1 and HM2 judged and the gate's branch
    named. *Needs:* CF0.3a. *Machines:* the Mac. *Sign-off:* the verdicts, D13 and D15.
- [ ] **CF0.4 The symmetric fit** (only if CF0.3's gate asks, D17). Msym_1 in CF0.3's study;
  the symmetric fit in `hmatrix/fit.rs` (D18). *Done when:* `results/CF0.4.md` with HM1 (b)
  judged for it. *Needs:* CF0.3b, D18. *Machines:* the Mac.

A nonsymmetric `peel` or an HSS construction is a later task of its own (D17, D18), added here
only if CF0.3's gate asks for it.

## F1: The metric in training

**Gate:** M = I gives `SquaredRelL2` to 1e-6 in f32; the `LeastSquares` residual's ½‖R e‖²
equals Φ_M to 1e-5 in f32, its adjoint error as small as `GridResidual`'s; constraint 1 shown.

The residual form's CF1.1–CF1.3 (never started) are withdrawn 2026-12-21; their text stays in
the proposal's §10 and git history.

- [ ] **CF1.1 The metric loss.** `TrainLoss::DataMetric` (V1, D13): Φ_M with M or R given as a
  dense device matrix in 2D. *Done when:* the identity test; the default `TrainLoss` unchanged
  and the `fno_bit_identity` dumps. *Needs:* F0b's gate, D12, D13, D15. *Machines:* the Mac.
- [ ] **CF1.2 The Gauss–Newton residual and the arms.** R e through `LeastSquares`;
  `train_poisson`'s variables for the arm and α; a short Mac run per arm with Adam and
  Gauss–Newton. *Done when:* ½‖R e‖² equals Φ_M to 1e-5 in f32, the adjoint error, the runs.
  *Needs:* CF1.1. *Machines:* the Mac.

## F2: The experiment

**Gate:** HM3 judged in `docs/fitted-residual/results.md`.

- [ ] **CF2.1 The experiment.** M0, the gate's arm, the best bar arm (Mspan or Mpod) and Mex, Adam and Gauss–Newton, at
  D8's budget and seeds: 24 runs, about 20 GPU-h (proposal §15.8). *Done when:*
  `docs/fitted-residual/results.md` with HM3 judged. *Needs:* CF1.2, D8. *Machines:* the VM.
  *Sign-off:* the verdict.

## F3: A nonlinear map

**Gate:** the metric judged on Darcy, or F3 closed empty by the author.

- [ ] **CF3.1 The metric on Darcy.** The fixed best linear fit as the metric (D15): an
  F0b-style study, then runs; planned when F2's gate passes. *Done when:* its plan and results,
  or the author closes F3. *Needs:* CF2.1 (and F2's gate). *Machines:* the Mac, then the VM.
  *Sign-off:* whether to go on.
