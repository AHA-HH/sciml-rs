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
addition, so D3's measures are used as for LS-H (sign-off question 1, signed off 2026-12-09).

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
(All three in `test_tr_h_is_tr_gn_with_the_exact_product`.)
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

## Done on the Mac (2026-12-09)
- pytest 35 passed (uv environment at the lock's pins, CPU: jax/jaxlib 0.12.1, flax 0.12.12,
  optax 0.2.9, dm-haiku 0.0.17, torch 2.14.1, numpy 2.5.5, scipy 1.18.1, Python 3.12.12);
  `ruff format --check` clean; `ruff check` the same 18 findings as `main` (none on changed
  lines); `bash -n` on the script.
- **CPU smoke** (M2 Pro; PETSc 3.25.6 and petsc4py 3.25.6 built from PyPI's sources with
  `--with-fc=0 --with-debugging=0` against Homebrew's MPICH, mpi4py 4.1.2; PETScML
  `a253a8bf` on `PYTHONPATH`): `--solver tr-h --steps 3` and `--solver tr-gn --steps 3`,
  seed 42, `haiku` (CPU `init_sha256` `582cad03…`, the test's). Both exit 0 (PETSc's one
  unused option, `-device_enable eager`, is a host build's). TR-H: `gauss_newton: false`,
  `petsc_type` `newtontr`, `trial_log` read every step (δ 0.2, 0.4, 0.2; ρ 1.03, 0.85, 0.43;
  step 2 one rejected trial, `backtracks` 1, then a 2-iteration CG solve stopped on the
  radius), the oracle rule "exact Hessian product 4", loss 1.053 → 0.853 → 0.517 → 0.310,
  test 0.922 → 0.655 → 0.535, 20 s a step on the CPU. TR-GN beside it: `gauss_newton:
  true`, the GN rule, loss → 0.237, 8 s a step. The first step is the same Cauchy step in
  both (same Φ after; ρ differs, the model's curvature does), as it should be. Run
  directories in the session scratchpad, not kept (a smoke, not a result).

## Pending runs
None. Done 2026-12-09 by the orchestrator at the author's go, from `ea5cd5b`: the smoke
(EXIT 0, 0.26 s a step, 2,182 MiB) and both 650-step runs (EXIT 0, no unused options), both
on GPU 0 one after the other (the He run moved from GPU 1, which ran CP4.1's probe); results
in `docs/replication/results/CP2.7.md`. The commands as run:

At the author's go, by the orchestrator, after CP4.1's probe. GPU 0 and GPU 1, worktree
`~/sciml-rs-wt/cp2-7` on `origin/replication/cp2-7`, from `env -i` as CP1.4:

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp2-7 origin/replication/cp2-7
# (1) smoke, about 1 min
env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-7 && SOLVERS=tr-h STEPS=5 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs-smoke 2>&1 | tee ~/sciml-rs/logs/cp2-7-smoke.log"
# (2) the two runs, 650 steps (D5's cap), in parallel, about 30-90 min each
tmux new -d -s cp2-7-haiku 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-7 && { SOLVERS=tr-h STEPS=650 SEED=42 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp2-7-haiku.log"'
tmux new -d -s cp2-7-he 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=1 bash -c "cd ~/sciml-rs-wt/cp2-7 && { SOLVERS=tr-h STEPS=650 SEED=42 INIT=he bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp2-7-he.log"'
```
Pass for the smoke: EXIT 0, `gauss_newton: false`, δ and ρ per step, peak memory. Returns:
the three logs, `runs-smoke/burgers_petscml_tr-h_seed42_*/`,
`runs/burgers_petscml_tr-h_seed42_*/` and `runs/burgers_petscml_tr-h_he_seed42_*/`, copied to
`~/sciml-rs/runs/vm-cp2-7/` (and from there to the Mac) before the worktree is removed
(`runs-smoke/` is not git-ignored, so `git worktree remove` refuses until it is moved). On
the Mac: `cargo run --release --example replication_plots --
docs/replication/results/CP2.7-table.md` over the two TR-H runs, CP1.1's and CP1.3's TR-GN
runs and CP1.4's LS-H run (`CARGO_TARGET_DIR=~/sciml-rs-target/cp2-7`), then
`docs/replication/results/CP2.7.md` with D3's verdict per start.

## Open questions
1. D3 for TR-H: the band (factor 2 of 5.3e-5) and the plateau reported separately, as for
   LS-H. Recommended: yes; D3's 2026-12-04 line "TR with the exact Hessian is not added"
   recorded as superseded by this task. Signed off 2026-12-09 (the author, through the
   orchestrator): "D3's measures apply to TR-H as to LS-H (factor-2 band around 5.3e-5, the
   plateau reported separately); D3's 2026-12-04 line 'TR with the exact Hessian is not
   added' recorded as superseded."
2. D3's verdict for TR-H. Signed off 2026-12-09 (the author, through the orchestrator):
   "Haiku start, accuracy reproduced (4.09e-5, 0.77x of 5.3e-5), plateau not reproduced from our initialisation (4 steps against about 6, no long stall); He start, accuracy not reproduced (2.60e-4, 4.9x; a generalisation miss, the training loss as TR-GN-he's), plateau 1 step".
