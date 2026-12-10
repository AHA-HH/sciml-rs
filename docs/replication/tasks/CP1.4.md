# CP1.4 LS with the exact Hessian (LS-H)

Started 2026-12-04 on `replication/cp1-4`. Roadmap: "CP1.4 LS with the exact Hessian
(LS-H; added on CP1.1's PR, the author, 2026-12-04)" (P1). Proposal: §10; §2.1, §2.2, §4,
§5 (H6); D3 as amended 2026-12-04, D4, D5.

## Goal
Add PETScML's exact-Hessian line search to `tools/petscml/burgers_fno.py` as `--solver
ls-h` (every existing solver unchanged), check it on the Mac, and plan the VM smoke and the
seed-42 run that gives D3's verdict for Fig. 1's cyan curve.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"`docs/replication/results/CP1.4.md`: D3's verdict (best test metric within a factor 2 of
the legend; the plateau statistic) beside CP1.1's four solvers."

D3 (amended 2026-12-04): its acceptance also covers LS-H. D4: CP1.1's initialisation (seed
42, `init_params`'s default draw). D5: plateau from the first step with test metric ≤ 1.1
to the first below 0.5; the run capped where its curve ends in Fig. 1, or 24 h.

**Read from Fig. 1** (arXiv 2403.12188v1, p. 12, legend text extracted from the PDF;
curve read from the page rendered at 220 dpi):
- **Legend value (LS, cyan):** test metric **1.2e-04**, loss 2.8e-10. D3's band: best test
  metric ≤ 2.4e-4 (and ≥ 6e-5).
- **The curve:** from about 2.5 at epoch 1 down to about 1.0 by epoch 3, flat at about 1.0
  to about epoch 40–50, then down; it ends a little before 10³ epochs (panel B, about
  550–650) and about 7 × 10⁴ oracle calls (panel D). Proposal §2.2 recorded "LS about 600".
- **Cap (D5): 650 steps** (one SNES iteration is one epoch at full batch, CP1.1). The plan
  review read the curve's end at about 600 (panel A) to 630 (panel B) epochs; the best
  test metric is reached at the very end, so 650 keeps truncation out of D3's verdict.

This task's run is the first in this objective with exact Hessian products, so it adds
nothing to the PR this plan makes beyond the driver; the results file comes with the run.

## Read first
- PETScML `a253a8bf` (cloned read-only to the scratchpad):
  - `src/petscml/jax/flax.py`: `FlaxModel.gauss_newton` (default `True`) picks
    `_minibatch_hessian_mult_gn` (J v by `jax.jvp`, the loss's second derivative, Jᵀ by
    `jax.vjp`) or `_minibatch_hessian_mult_full`, the **exact** Hessian–vector product,
    `jax.jvp(jax.grad(loss), (params, batch), (v, 0))` (forward over reverse).
  - `src/petscml/petsc/solver.py`: SNES gets the product through `setJacobian` on a
    python `Mat` (`dm.create_hessian`), whichever product the model chose; the monitor
    `_snes_monitor_log_hessian` books the products as `oracle_log['h']` either way.
  - `demo/deeponet_ic.py`, `deeponet_rd.py`, `greenlearning.py`: solver `ls` is
    `solver_options['ls']` (the same `pasc.py` options as `ls-gn`) with
    `model.gauss_newton = solver_type == 'ls-gn'`, i.e. `False`. So LS-H is LS-GN's
    options with the exact product; nothing else changes.
- The paper, §4: "an exact Hessian matrix-vector product costs 4 calls since we need to
  differentiate the gradient operation"; the GN product 2. PETScML's log stores raw counts;
  the weights are applied when plotting (not in their library), as our `oracle_calls`.
- `tools/petscml/burgers_fno.py` (`build_second_order`, `oracle_calls`, `passes`,
  `Monitor`), `test_burgers_fno.py`, `vm_burgers_probe.sh`, `README.md`.
- `docs/replication/tasks/CP1.1.md` (the run recipe on the VM; LS-GN 2.69 s a step).

## Changes
`tools/petscml/` only:
- `burgers_fno.py`: a `Product` record (name, oracle calls, forward and backward passes):
  `GN_PRODUCT` (2; 2 + 1) and `EXACT_PRODUCT` (4; 2 + 2, forward over reverse); one table
  `SECOND_ORDER = {solver: (pasc.py key, product)}`, `ls-h` = (`ls`, exact), from which
  `SOLVERS` is built; `build_second_order` sets `model.gauss_newton = product is
  GN_PRODUCT` (FlaxModel's default `True` for the existing solvers, `False` for `ls-h`);
  `Run.product`, `Monitor(..., product=GN_PRODUCT)`, `oracle_calls(raw, fraction, product)`,
  `passes(raw, product)` and `oracle_rule(product)` (the `train_cfg.json` text) take it.
  Defaults give the same arithmetic in the same order and the same text, so every existing
  solver's output is unchanged. (A boolean `exact_hessian` in the first version; the
  code-quality review's F1–F4.)
- `test_burgers_fno.py`: the tests below.
- `vm_burgers_probe.sh`: header names `ls-h` (no logic change: it already takes `SOLVERS`).
- `README.md`: the solver table's `ls-h` row and the cost rule.
- Crate: untouched. Conventions: none. `pixi.toml` / `pixi.lock`: untouched.
- CP1.3 edits the same file (an initialisation option): this task touches only the solver
  option, its CLI value and the oracle weight; on a conflict, `origin/main` is merged in.

## Tests that prove it
In `test_burgers_fno.py`, all without PETSc:
- `parse_args` accepts `--solver ls-h` and still rejects an unknown solver.
- `oracle_calls`: the exact weight (`h` × 4), and the default unchanged (CP0.2's asserts).
- `oracle_rule`: the existing solvers' text exactly as CP0.2 wrote it; `SECOND_ORDER` maps
  `ls-h` to the exact product and the rest to Gauss–Newton's.
- `passes`: exact 2 + 2 per product; default unchanged.
- `Monitor` through `_fake_run` with `exact_hessian=True`: `steps.csv`'s `oracle_calls` and
  `costs.json`'s totals at weight 4; the existing `_fake_run` test unchanged at weight 2.
The exact product itself is PETScML's code; the VM smoke checks it runs
(`train_cfg.json`'s `gauss_newton: false`, booked `gn_products`, loss decreasing).

## Checks
- `ruff check` and `ruff format --check` on `tools/petscml/`; `bash -n
  tools/petscml/vm_burgers_probe.sh`; `python -m py_compile tools/petscml/burgers_fno.py`.
- `pytest tools/petscml/test_burgers_fno.py` in a throwaway `uv` environment on the Mac (JAX,
  Flax, DM-Haiku, SciPy from PyPI; the pixi lock is linux-aarch64 + CUDA only), if it
  installs; the versions are recorded, and any Haiku bit-identity test that differs only
  by version is reported, not changed.
- No Rust changed: `/verify` has nothing to run beyond that (CI's `changes` filter skips).

## VM runs
At the author's go, run by the orchestrator: GPU 0, worktree `~/sciml-rs-wt/cp1-4` on
`origin/replication/cp1-4`, from `env -i` as CP1.1. (1) A smoke, `SOLVERS=ls-h STEPS=5`
(about 1 min with JIT): exit 0, `gauss_newton: false`, `gn_products` > 0 per step, oracle
calls at weight 4, peak memory. (2) The run, `SOLVERS=ls-h STEPS=650` from seed 42 (CP1.1's
initialisation): LS-GN took 2.69 s a step; an exact product costs about twice a GN one, so
about 30–60 min. Decides D3's verdict for LS-H. Commands in "Pending runs".

## Constraints and risks
- Constraint 1: the default solvers' code is unchanged in effect (same options, same
  arithmetic; `gauss_newton` left at FlaxModel's default for them), shown by the unchanged
  tests; no Rust, no existing output touched.
- Python stays in `tools/petscml/` (GPL-3.0), outside CI.
- Memory: their Navier–Stokes exact-Hessian runs ran out of memory (§2.1); Burgers' model
  is 12× smaller and LS-GN peaked at 1.3 GB, so the exact product should fit; the smoke
  shows it first.
- From CP1.1's initialisation LS-GN had no plateau (H6); LS-H may not either. That is a
  result (D3 as signed off for CP1.1: accuracy and plateau reported separately), not a
  failure of the task. A run from CP1.3's start is CP1.3's or CP2.1's, not this task's.
- PETSc 3.25.6 against their 3.21 (CP1.1's caveat): `newtonls` with the exact product may
  meet a non-positive curvature in CG (`ksp_converged_neg_curve` is set, so CG stops there
  and the line search takes the direction so far).

## Pending runs
None. Both ran 2026-12-07 at the author's go (the orchestrator), from `f55f134`: the smoke
EXIT 0 (0.28 s a step, 2,178 MiB); the run 650 steps to the cap (SNES −5), EXIT 0, 1,812 s,
2,183 MiB. Results `docs/replication/results/CP1.4.md`; files in the main checkout's
`runs/1d_burgers_petscml_ls_exact_hessian/`; the VM worktree removed. The commands as run:

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp1-4 origin/replication/cp1-4
# (1) smoke, about 1 min
env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp1-4 && SOLVERS=ls-h STEPS=5 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs-smoke 2>&1 | tee ~/sciml-rs/logs/cp1-4-smoke.log"
# (2) the run, 650 steps (D5's cap), about 30-60 min
tmux new -d -s cp1-4 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp1-4 && { SOLVERS=ls-h STEPS=650 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp1-4.log"'
```
Returns: the two logs, `runs-smoke/burgers_petscml_ls-h_seed42_*/` and
`runs/burgers_petscml_ls-h_seed42_*/`, copied to `~/sciml-rs/runs/` (and from there to the
Mac) before the worktree is removed (`runs-smoke/` is not git-ignored, so `git worktree
remove` refuses until it is moved). On the Mac:
`cargo run --release --example replication_plots -- docs/replication/results/CP1.4-table.md
<CP1.1's four run directories> <the LS-H run directory>`, and
`docs/replication/results/CP1.4.md` with D3's verdict.

## Open questions
1. D3's verdict for LS-H (`results/CP1.4.md`), proposed as CP1.1's: "accuracy reproduced;
   plateau not reproduced from our initialisation" (best 1.32e-4 against 1.2e-4; a 4-epoch
   stall at 0.82 from the line search, D5's statistic 6 steps against Fig. 1's ~40–50).
   Signed off 2026-12-07 (the author), as proposed.

Earlier, none blocking. Recorded choices: the CLI value `ls-h` (PETScML's demos call it `ls`; the
roadmap's name avoids a clash with `ls-gn` in prose); the cap 650 steps (the curve ends
at about 600–630 epochs on the rendered figure; proposal §2.2 recorded about 600).
