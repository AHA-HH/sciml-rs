# Fitted residual preconditioner roadmap

The tasks of `docs/design/fitted-residual-preconditioner.md` (draft 0.2), Section 10, in the
order they are taken. The proposal is the full record: where a task's *Done when* and the
proposal differ, the proposal wins. Progress is logged in `docs/fitted-residual/progress.md`;
each task's plan is `docs/fitted-residual/tasks/<ID>.md`, written when it starts; each
milestone's gate report is `docs/fitted-residual/gates/<milestone>.md`; results in
`docs/fitted-residual/results/`, F2's in `docs/fitted-residual/results.md` (proposal §10).
This is the side track to the NTK preconditioning objective (`docs/preconditioning/roadmap.md`,
the main line), whose `hmatrix/` (its CK0.2) it extends.

Status: **Closed at F0 2026-12-16 (the author): a negative result.** HB1 fails
(`docs/fitted-residual/results/CF0.2.md`): at n = 129 no HODLR matrix fitted to at most 250
labels preconditions the residual. F0's gate is not met (`docs/fitted-residual/gates/F0.md`),
and F1–F3 are closed with the track, not started; their tasks stay below as the record. D4 and
D10 signed off 2026-12-16; D2, D3, D5, D6 and D8 were not needed and stay open. The shared
`hmatrix/`, with `fit`, stays in the crate. The proposal is at draft 0.3.

Next: nothing. No task of this file is runnable; `/next-task` skips this objective unless the
author reopens it.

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
- **Priority** (D9): the side track uses the Mac and the GPUs only when the main line does
  not, except F0 (CF0.1, CF0.2), which runs right after the main line's CK0.2, beside its
  CK0.1 and CK0.3; from F1 on the side track yields to the main line.

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | The proposal as the plan of record; the objective's name, folder and IDs | draft 0.1; "Fitted residual preconditioner", `docs/fitted-residual/`, milestones F0–F3, tasks `CF<m>.<n>` | – | every task | signed off 2026-12-14: as recommended (draft 0.1 as the plan of record; "Fitted residual preconditioner", `docs/fitted-residual/`, milestones F0–F3, tasks `CF<m>.<n>`) |
| D1 | Testbed | stage 3 (n = 129, K = 64), s = 64; F0 also at n = 65 | – | CF0.2 | signed off 2026-12-14: as recommended (stage 3 (n = 129, K = 64), s = 64; F0 also at n = 65) |
| D2 | Residual grid and norm | CGL interior through T_uc, Clenshaw–Curtis weighted (the error metrics' path) | – | CF1.1 | open |
| D3 | Arms | P0, P1, P3a, P3b, P4 and labels only; P2 only if F0 asks | CF0.2 | CF1.2 | open |
| D4 | Fitting route | both in F0; the gate picks one | – | CF0.1 | signed off 2026-12-14: as recommended (both fitting routes in F0; F0's gate picks one). The pick, signed off 2026-12-16, as recommended by CF0.2: `fit_then_compress`, if a fit from fixed labels is used at all |
| D5 | Boundary | a penalty β, relative, not a hard constraint (which would change the model) | – | CF1.1 | open |
| D6 | Label budgets and batches | n_ℓ ∈ {25, 100, 250} (Phase 7's nested subsets), the unlabelled pool the rest of the 1,000; batches drawn in proportion | – | CF1.2 | open |
| D7 | Code | `fit` in the main line's `hmatrix/`, host f64, behind `datagen`; dense device apply in 2D | – | CF0.1 | signed off 2026-12-14: as recommended (`fit` in the shared `hmatrix/`, host f64, behind `datagen`; dense device apply in 2D) |
| D8 | Budgets, seeds and the success bars | equal time B = 2,952 s, seeds 42–44, the bars of HB1–HB3 as written | – | CF2.1 | open |
| D9 | Priority | after the main line: F0 when the main line's K0 is done, F2 on GPUs the main line is not using | – | CF0.1 | signed off 2026-12-14, changed from the draft: F0 (CF0.1, CF0.2) runs right after the main line's CK0.2 (the HODLR core), not after all of K0; the side track pauses after F0: F1 needs a new author decision (D10), taken after F0's gate and the main line's CK0.3, on where a data-fitted map is used (the residual loss as drafted, or as a metric on the data loss) |
| D10 | Where a data-fitted map is used (added 2026-12-14 with D9's change) | – (the residual loss as drafted, or as a metric on the data loss; CF0.2's open questions) | F0's gate | CF1.1 | signed off 2026-12-16, as recommended by CF0.2. (i) Not pursued: every fitted map is singular to working precision, so a data-loss metric would need a damping or a tail, which would set it off the labels' span. (ii) Fixed smooth labels do not stand in for designed probes (250 leave 0.11 of G undetermined, 0.095 with its symmetry); designed probes would be the classical hierarchical construction from the operator, not a fit from data |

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

## F1: The residual loss

**Not started; closed with the track 2026-12-16.**

**Gate:** with P = L_h⁻¹ the residual term equals the CC relative error of ũ on the CGL grid
to 1e-12 in f64; the `LeastSquares` residual's ½‖r‖² equals the loss to 1e-5 in f32, its
adjoint error as small as `GridResidual`'s; constraint 1 shown (proposal §9).

F1's tasks stand as drafted (proposal §4, §6).

- [ ] **CF1.1 The loss and the identity test.** `losses/preconditioned_residual.rs`:
  proposal §4's loss for any P given as a dense device matrix;
  `TrainLoss::PreconditionedResidual(PreconditionedResidualConfig)` in `training/config.rs`.
  *Done when:* the identity test (P = L_h⁻¹, 1e-12 in f64); the default `TrainLoss`
  unchanged and the `fno_bit_identity` dumps. *Needs:* CF0.2 (and F0's gate), D10, D2, D5.
  *Machines:* the Mac.
- [ ] **CF1.2 The data wiring and the Adam arm.** The labelled subset (`SubsetConfig`) and
  the unlabelled pool, batches drawn in proportion; `train_poisson`'s
  `LOSS=preconditioned-residual`, `PRECONDITIONER=p0|p1|p3a|p3b|p4`, `N_LABELLED`; run names
  `_pres_<arm>_L<n_ℓ>`. *Done when:* a short Mac run per arm with Adam; constraint 1 as in
  CF1.1. *Needs:* CF1.1, D3, D6. *Machines:* the Mac.
- [ ] **CF1.3 The Gauss–Newton residual.** `PreconditionedResidual` implementing
  `LeastSquares` in `training/`. *Done when:* ½‖r‖² equals the loss to 1e-5 in f32; its
  adjoint error as small as `GridResidual`'s; a short Mac Gauss–Newton run. *Needs:* CF1.2.
  *Machines:* the Mac.

## F2: The experiment

**Not started; closed with the track 2026-12-16.** HB2 and HB3 are untested.

**Gate:** HB2 and HB3 judged in `docs/fitted-residual/results.md`.

- [ ] **CF2.1 The experiment.** D3's arms at D6's label budgets, Adam and Gauss–Newton, D8's
  budget and seeds, beside Phase 7's curve rerun on Burn 0.23 at the n_ℓ rows it needs
  (proposal §3, §7: about 65 GPU-h), on GPUs the main line is not using (D9). *Done when:*
  `docs/fitted-residual/results.md` with HB2 and HB3 judged. *Needs:* CF1.3, D3, D6, D8.
  *Machines:* the VM. *Sign-off:* the verdicts.

## F3: Successor proposal (optional)

**Not started; closed with the track 2026-12-16.**

**Gate:** a successor proposal drafted, or F3 closed empty by the author.

- [ ] **CF3.1 The successor proposal.** A variable-coefficient elliptic problem: an operator
  whose action is cheap and whose inverse has no fast solver (proposal §1.2). *Done when:* a
  draft proposal in `docs/design/`, or the author closes F3. *Needs:* CF2.1 (and F2's gate).
  *Machines:* the Mac. *Sign-off:* whether to go on.
