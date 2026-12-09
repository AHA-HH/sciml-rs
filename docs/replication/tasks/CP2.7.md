# CP2.7 TR with the exact Hessian (TR-H)

Started 2026-12-09 on `replication/cp2-7`. Roadmap: "CP2.7 TR with the exact Hessian (TR-H,
Fig. 1's pink curve; added 2026-12-09, the author)" (P2). Proposal: §10; §2.1, §2.2, §4, §5
(H6); D3, D4, D5. The pattern: CP1.4 (`docs/replication/tasks/CP1.4.md`).

## Goal
Add PETScML's exact-Hessian trust region to `tools/petscml/burgers_fno.py` as `--solver
tr-h` (every existing solver unchanged), smoke it on the Mac's CPU, and queue the two VM runs
that set it beside Fig. 1's pink curve.

## Acceptance (roadmap *Done when*, verbatim)
"`docs/replication/results/CP2.7.md`: per start the best test metric against TR's legend
(5.3e-5; D3's factor 2) and the plateau statistic (D5), beside CP1.1's and CP1.3's TR-GN
and CP1.4's LS-H."

The author's reason for the task (2026-12-09): it is the only solver in Fig. 1 not yet run,
and the paper says the exact-Hessian variants of TR and LS stall longest. D3 as amended
2026-12-04 said "TR with the exact Hessian is not added"; this task is the author's later
addition, so D3's measures are used as for LS-H (sign-off question 1).

**Read from Fig. 1** (arXiv 2403.12188v1, p. 12; legend text by `uv run --with pymupdf`, the
curves from the page's vector paths, TR's colour (0.933, 0.51, 0.933), the log axes fixed by
the tick labels; the same reading gives LS 1.20e-4 and TR-GN 3.15e-5 against their legends,
and LS's end at 599 epochs, as CP1.4's 600–630 by eye):
- **Legend (TR, pink):** test metric **5.3e-05**, loss 1.5e-11; the curve's minimum reads
  5.2e-5. D3's band: best test metric ≤ 1.06e-4 (and ≥ 2.65e-5).
- **The curve:** 2.68 at epoch 1, ≤ 1.1 from about epoch 4, below 0.5 at about epoch 10, so
  D5's plateau about 6 epochs in Fig. 1 (LS's by the same reading 2 → 41, about 39; TR-GN's
  5 → 6). It ends at **599 epochs** (panels A and B agree) and about **1.9 × 10⁵ oracle
  calls** (panel D).
- **Cap (D5): 650 steps**, as CP1.4 (the curve's end plus a margin; the best metric comes at
  the very end).

## Read first
- PETScML `a253a8bf`: `demo/deeponet_ic.py` lines 175–178: solver `tr` is
  `solver_options['tr']` with `model.gauss_newton = solver_type == 'tr-gn'`, i.e. `False`.
  So TR-H is TR-GN's `pasc.py` options with FlaxModel's exact product (`jax.jvp` of
  `jax.grad`), nothing else. `pasc.py`'s `tr` + `cg`: `newtontr`, δ₀ 0.2, δ ≤ 10, CG ≤ 100
  with LMVM(5), `ksp_converged_neg_curve`.
- `tools/petscml/burgers_fno.py`: `SECOND_ORDER` (CP1.4's table: `ls-h` = (`ls`,
  `EXACT_PRODUCT`)), `build_second_order`, `TrialLog` (CP2.2: δ and ρ per step from PETSc's
  `-info`, opened in `main` only for `tr-gn`).
- `docs/replication/results/CP1.1.md` (TR-GN: 500 steps, 2.82 s a step on the VM, best
  3.58e-5), `CP1.3.md` (`--init he`), `CP1.4.md` (LS-H: 650 steps, 1,812 s, 2,183 MiB).

## Changes
`tools/petscml/` only, in the solver table and `main`'s trial-log line:
- `burgers_fno.py`: `SECOND_ORDER['tr-h'] = ('tr', EXACT_PRODUCT)` (so `SOLVERS`, the CLI,
  `gauss_newton = False`, the oracle weight 4 and the passes follow from CP1.4's code); the
  trial log opened for both trust-region solvers (`tr-gn`, `tr-h`), so `steps.csv` carries δ
  and ρ for TR-H too; the docstrings name `tr-h`.
- `test_burgers_fno.py`: the tests below.
- `vm_burgers_probe.sh`: a header line (no logic: it already takes any `SOLVERS`).
- `README.md`: the solver table's `tr-h` row.
- Crate untouched; conventions none; `pixi.toml` / `pixi.lock` untouched. CP1.2 (#245) and
  CP4.1 (#247) edit the same file elsewhere (an option, its run name, the NS driver); this
  task touches neither; a conflict is resolved by merging `origin/main`.

## Tests that prove it
In `test_burgers_fno.py`, without PETSc:
- `parse_args` accepts `--solver tr-h`; an unknown solver is still refused.
- `SECOND_ORDER['tr-h'] == ('tr', EXACT_PRODUCT)`, and the four existing entries exactly as
  before (constraint 1 for the default runs: same option key, same product).
- the trial log is opened for `tr-gn` and `tr-h` only (`uses_trial_log`).
The product itself is PETScML's code; the smoke checks that it runs.

## Checks
- `ruff check`, `ruff format --check` on `tools/petscml/`; `bash -n` on the script.
- `pytest tools/petscml/test_burgers_fno.py` in a throwaway `uv` environment at the lock's
  pins (CPU), as CP2.5.
- **CPU smoke on the Mac** (new for this objective: PETSc 3.25.6 and petsc4py built from
  PyPI's sources against Homebrew's MPICH, host PETSc, so PETScML runs JAX on the CPU; PETScML
  cloned at `a253a8bf` on `PYTHONPATH`): `burgers_fno.py --solver tr-h --steps 3` on
  `datasets/burgers_data_R10.mat`, and `--solver tr-gn --steps 3` beside it. Passes if: exit
  0, `train_cfg.json` has `gauss_newton: false` and `trial_log`, `steps.csv` has δ, ρ and CG
  values per step, oracle calls at weight 4, the loss falls. Not a bit-identity check (the
  VM is the run's machine).
- No Rust changed: `/verify` has nothing beyond that (CI's `changes` filter skips).

## VM runs
At the author's go, by the orchestrator, after CP4.1's probe: a smoke (`SOLVERS=tr-h
STEPS=5`, about 1 min), then two runs in parallel, `SOLVERS=tr-h STEPS=650` at seed 42 from
`haiku` (GPU 0) and from `INIT=he` (GPU 1). TR-GN took 2.82 s a step; an exact product costs
about twice a GN one, so about 30–90 min each. Decides D3's verdict for TR-H and whether the
exact-Hessian TR stalls where TR-GN does not. Commands in "Pending runs".

## Constraints and risks
- Constraint 1: the existing solvers' table entries, options and products unchanged (test);
  the trial log for `tr-gn` opened as before; no Rust, no existing output touched.
- Python stays in `tools/petscml/` (GPL-3.0), outside CI.
- Exact Hessians are indefinite: CG stops on negative curvature (`ksp_converged_neg_curve`)
  and `newtontr` takes the boundary step. `tr_step`'s check (trials with a solve = solves
  counted) holds whatever CG's stop; if it trips, the run fails loudly rather than misreads.
- Memory: LS-H peaked at 2.2 GB on the VM; TR-H uses the same product.
- From our initialisation TR-GN had no plateau (CP1.1); TR-H may not either. That is a
  result, as for LS-H.

## Pending runs
(filled at step 6)

## Open questions
1. D3 for TR-H: the band (factor 2 of 5.3e-5) and the plateau reported separately, as for
   LS-H. Recommended: yes; D3's 2026-12-04 line "TR with the exact Hessian is not added"
   recorded as superseded by this task.
