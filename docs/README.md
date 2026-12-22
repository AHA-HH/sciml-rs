# Documentation

The repository is organised by **objective**. Each objective has a design document in
`design/` and a folder of its own for its execution (phases or milestones, task briefs,
results). Phase or milestone numbers start at 0 within each objective, so always name the
objective with the number ("2D Phase 10 T3", "3D L2").

`CONVENTIONS.md` is shared by every objective and wins over any design document.

| Objective | Design | Execution | Status |
| --- | --- | --- | --- |
| 2D Poisson on a Chebyshev grid | [`design/2d-chebyshev-poisson-fno.md`](design/2d-chebyshev-poisson-fno.md) | [`poisson2d/`](poisson2d/): `phase0/` to `phase10/`, `phase4s/`, `optional/`; roadmap in the design's §10 | Phase 10 (Gauss–Newton) done 2026-11-24; next phase not planned |
| 3D Poisson, then 3D Laplace | [`design/3d-chebyshev-laplace-fno.md`](design/3d-chebyshev-laplace-fno.md) (draft 0.2) | [`laplace3d/`](laplace3d/): `roadmap.md`, `progress.md`, later `tasks/` and `gates/` | draft 0.2 for review, nothing signed off |
| Neural operator library (`neuraloperator` and beyond) | [`design/neural-operator-library.md`](design/neural-operator-library.md) (draft 0.3) | [`operators/`](operators/): `roadmap.md`, `progress.md`, `feature-matrix.md`, `tasks/`, `results/` and `gates/` | D0 and D1 signed off; M0 and M1 closed 2026-12-09; M2 open |
| Optimiser benchmarks (L-BFGS, SOAP against Adam and Gauss–Newton) | [`design/optimisers.md`](design/optimisers.md) (draft 0.1) | [`optimisers/`](optimisers/): `roadmap.md`, `progress.md`, `references.md`, later `tasks/`, `results/` and `gates/` | draft 0.2; D0 and D2 signed off; O0 and CO3.1 runnable |
| PETScML replication and its plateau | [`design/petscml-replication.md`](design/petscml-replication.md) (draft 0.1) | [`replication/`](replication/): `roadmap.md`, `progress.md`, later `tasks/`, `results/` and `gates/` | D0–D8 signed off 2026-12-03; P0 runnable |
| NTK preconditioning (a hierarchical preconditioner for Gauss–Newton's output-space solve; main line) | [`design/ntk-preconditioning.md`](design/ntk-preconditioning.md) (draft 0.3) | [`preconditioning/`](preconditioning/): `roadmap.md`, `progress.md`, later `tasks/`, `results/`, `results.md` and `gates/` | D0, D1 and D6 signed off 2026-12-14, D3 and D4 2026-12-16; stopped at K0 2026-12-18, reopened 2026-12-21 (the author, D8); K0 open until CK0.5 |
| Fitted residual preconditioner (a hierarchical map fitted from data pairs, now as a metric on the data loss; side track) | [`design/fitted-residual-preconditioner.md`](design/fitted-residual-preconditioner.md) (draft 0.6) | [`fitted-residual/`](fitted-residual/): `roadmap.md`, `progress.md`, `tasks/`, `results/`, `gates/` | reopened 2026-12-21 (the metric form); F0b measured 2026-12-22, a negative result awaiting sign-off: [`results/CF0.3.md`](fitted-residual/results/CF0.3.md); the residual form closed at F0 2026-12-16, a negative result: [`results/CF0.2.md`](fitted-residual/results/CF0.2.md) |

[`experiments.md`](experiments.md) indexes every experiment of every objective (one table
each, in completion order, with links to the results) and the queue of planned ones.

The library's differences from PyTorch `neuraloperator`: [`operators/differences.md`](operators/differences.md).

Other folders: `code-quality/` holds repository-wide reviews.

## Layout of an objective

- The 2D objective keeps the layout it was built with: one design document whose §10 is
  the roadmap and whose §12 holds the decisions, and a folder per phase with a `README.md`
  and briefs `T<k>-<name>.md`.
- New objectives follow the layout of the Helmholtz work in `tbetcke/fmm`: the design
  document is a proposal (versioned drafts, decisions in its §12, phased plan in its §10);
  `roadmap.md` carries the milestones, tasks (with *Done when* and *Needs*) and the
  decision table with their sign-offs; `progress.md` is the log, one entry per task;
  `tasks/<ID>.md` is each task's plan, written when it starts; `gates/<milestone>.md` is
  each milestone's close-out report.

## Running an objective

The files above are the whole state of an objective; nothing is tracked outside the
repository. `/next-task` (`.claude/skills/next-task/`) reads the roadmap and the last
progress entries, picks the next runnable task, writes its plan in `tasks/`, implements
and verifies it, ticks the roadmap and logs it in the same pull request. `/milestone-gate`
writes `gates/<milestone>.md` and closes the milestone on the author's sign-off. `/verify`
runs the checks. The 2D objective has no `roadmap.md` and is outside this loop.
