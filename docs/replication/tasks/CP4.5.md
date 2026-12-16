# CP4.5 The driver's harness

Started 2026-12-14 on `replication/cp4-5`. Roadmap: CP4.5 (P1's gate, Q4, D12; widened by P2's
gate, Q5, D13; CP4.1's F2 and CP2.3's F1–F2 folded in 2026-12-10 by the author). Proposal: §1.5
(constraint 1), §8 (`tools/petscml/`); none of its sections change. The findings are
`gates/P1.md` §4 (B1, F2–F7), `gates/P2.md` §4 (F4, F5, P1's F5), CP4.1's plan "Follow-ups"
(F2) and CP2.3's review (F1–F2: the copied PETScML start-up, `dm._petscml_f`).

## Goal
Split `tools/petscml/burgers_fno.py`'s five jobs so the three drivers share one harness, give
a run's start one flag, and let the VM queues call the drivers directly, with every output
and every queue's runs unchanged.

## Acceptance (roadmap *Done when*, verbatim)
The writer fixture byte for byte, the default draw's hash and a dry run of every queue
unchanged.

The roadmap line also fixes: run names byte-identical (B1; `vm_cp1_2.sh` finds REF's run by
glob), and `navier_stokes_fno.py` imports no JAX module.

## Read first
`gates/P1.md` §4; `gates/P2.md` §4 (F4, F5, P1's F5); `tasks/CP4.1.md` "Follow-ups";
`tools/petscml/{burgers_fno,curvature,navier_stokes_fno}.py` and their tests; the `vm_*.sh`
queues; `tools/petscml/README.md`.

## Changes (all in `tools/petscml/`; no crate file)
- **`petscml_run.py` (new, F2; CP4.1's F2; CP2.3's F1–F2).** The harness, importing neither
  JAX nor Flax nor PETScML at module level: the shared layout's columns, `Product` and the
  oracle rule (`oracle_calls`, `oracle_rule`, `passes`, `OracleCounter`), the trust region's
  trial log (`Trial`, `tr_trials`, `tr_step`, `TrialLog`), `RunWriter`, `Monitor`, the
  solver table and builders (`SECOND_ORDER`, `ref_run`, `second_order_run`), `start_petscml`
  (PETScML's start-up: `rc.seed`, `rc.petsc_args`, then the imports every driver needs),
  `train` (the shared tail of each `main`: config, writer, monitor, the hook, train, the
  costs, the trial log closed, the summary) and `_versions`.
  `Monitor` takes `flatten` from the driver (JAX's `ravel_pytree` stays in the Burgers
  driver); the step norm stays JAX's `jnp.linalg.norm`, imported at the call, so every
  `step_norm` and `alpha` keeps its bits.
- **B1 and P1's F5.** `burgers_fno.py` gets a `Start` (`init:<seed>[:<init>[:<fc2 scale>]] |
  <file>.npz`, `curvature.py`'s spec, moved here from `parse_point`) and one `--start <spec>`
  in place of `--init`, `--fc2-scale` and `--start <file>`; `--start` defaults to
  `init:<--seed>`, and an `init:` start whose seed is not `--seed` is refused (the run name
  carries one seed). `parse_args`' seven checks become six: the four that `--init` and
  `--fc2-scale` against a file `--start` needed go, the seed's comes (a file start or `--set`
  with REF, a missing file, a seed not `--seed`'s, `--save-epochs` without REF or past
  `--epochs`). `run_name` gives the same names as before for every old flag set (tested).
  `--steps` against `--epochs` (F5's last point) stays a help-text convention: REF reads only
  `--epochs`, the others only `--steps`, and the queues pass both.
- **F4.** `SECOND_ORDER` becomes one entry per solver: its `pasc.py` option set, its Hessian
  product and its configure hook (L-BFGS's TAO evaluation cap and α, the trust region's
  update parameters and trial log, the line search's pre-check); the string tests on the
  option key go. `build_second_order` / `second_order_run` and `ref_run` take explicit
  `solver, steps, sets` and `epochs, save_epochs, seed` in place of the argparse namespace,
  so `curvature.py`'s `args.set = []` and `navier_stokes_fno.py`'s `save_epochs=[]` go. An
  assert ties the trial log to the trust regions (P2's F4 note).
- **CP2.3's F1–F2.** `curvature.py`'s solver mode uses `start_petscml` and `Run.model` (the
  PETScML model, in place of `dm._petscml_f`); its `--solver` choices come from
  `SECOND_ORDER` (P2's F4: the SNES solvers, so TR-H and LS-H too); its points are `Start`s.
- **CP4.1's F2.** `navier_stokes_fno.py` imports `petscml_run`, not `burgers_fno`, and no JAX
  module (`protocol_dlpack` imports `jax.dlpack` at its call, inside PETScML's run, which
  needs JAX anyway); a module-level `evaluator` already exists.
- **F6.** `INITS` and `INIT_DESCRIPTIONS` become one table of `Init(kwargs, description)`.
- **F7.** REF's saved files computed once (`Run.saves`), defined before the hook uses them.
- **P2's F5.** `Trial.cauchy` renamed `Trial.no_solve`.
- **F3.** `vm_env.sh`, sourced by every queue: the Spack check, `PY`, the GPU header and
  `drive <driver> <args...>` (a driver run; `FAILED` on error; `DRY_RUN=1` prints the
  command, the driver not run). The probes keep `STEPS`, `EPOCHS`, `SEED(S)`, `SOLVERS`
  (`CHUNK` for Navier–Stokes) and pass any further arguments to the driver (Navier–Stokes'
  only to the full-batch solvers, as `SET` was); `INIT`, `SET`, `FC2_SCALE`, `START` and
  `SAVE_EPOCHS` go. `vm_cp1_2.sh`, `vm_cp2_2.sh`, `vm_cp2_3.sh`, `vm_cp2_5.sh` call `drive`
  directly. Their queue names, arguments, run order and final lines stay.
- `README.md`: the new layout and flags. `init_survey.py`: `INITS['he'].kwargs` (its printed
  labels unchanged).
- No convention, no dependency, nothing in the crate; P0's findings 3 and 4 won't-do
  (the roadmap).

## Tests that prove it
- **The writer fixture byte for byte:** `test_writer_fixture_is_current` (unchanged), and
  `cargo test` reading it (`runs::curve` `reads_the_writers_fixture`).
- **The default draw's hash:** `test_the_default_initialisation_is_unchanged`, its hash
  literal unchanged, now through `Start.parse('init:42')` and the default `--start`.
- **Run names:** every name form the old tests pinned (plain, `he`, `fc2-…`, `--set`,
  `from-ref-epoch10`, both `--set` and `he`) asserted for the new flags.
- **`Start`:** `curvature.py`'s point tests moved; the refusals (bad spec, unknown init, a
  scale ≤ 0, a REF file start, a seed mismatch).
- **The table:** every solver's option key, product and kind; the trust regions are
  exactly the entries with a trial log; `curvature.py`'s choices are the SNES entries.
- **No JAX in the Navier–Stokes driver:** a subprocess imports `navier_stokes_fno` and finds
  no `jax` or `flax` in `sys.modules`.
- **A dry run of every queue unchanged:** every queue of every `vm_*.sh` (and the probe
  variants CP1.1, CP1.3, CP1.4, CP2.1, CP2.7 and CP4.2 used) run on `origin/main` and on the
  branch with a fake interpreter that parses each driver call and prints the run name (at
  t = 0), the starting parameters' SHA-256 and every parsed option; the two listings
  identical. The scripts are in the plan's record below, not committed (they emulate the
  VM's environment); `DRY_RUN=1` is the committed, simpler form.
- **No output change, the Mac (CPU, PETSc 3.25.6 built from source, PETScML `a253a8bf`):**
  short runs of every driver path, `origin/main` against the branch: Burgers TR-GN, LS-GN,
  L-BFGS (3 steps), LS-H, TR-H (2), REF (1 epoch, saving it), a `he` start with fc2 scale
  and `--set` at seed 43, REF from `he`, LS-GN from a file; `curvature.py` file mode (three
  points, k = 5) and solver mode (TR-GN, 1 step); Navier–Stokes REF, TR-GN, LS-GN, L-BFGS on
  20 / 10 samples, chunk 10. `train_cfg.json`, `metrics.csv`, `steps.csv`, `costs.json`,
  the saved `.npz` and the JSON lines equal, but for wall times, run directory names'
  seconds and the commit.

## Checks
`pytest tools/petscml/` (a uv environment at the lock's pins, CPU); `ruff format --check`
and `ruff check` on `tools/petscml/`; `bash -n` on every script; the two comparisons above;
`cargo test` (the fixture reader). `/verify`'s Rust checks: no crate file changes, so the
diff shows constraint 1.

## VM runs
None planned. One was added on 2026-12-16 at the author's go: the Navier–Stokes TR-GN, LS-GN
and L-BFGS comparison (Results).

## Constraints and risks
- Constraint 1: no crate file; the drivers' outputs unchanged (the comparisons).
- Risk: a moved line changes a float's bits (e.g. the step norm in NumPy rather than JAX).
  Kept by moving code verbatim and by the run comparison.
- Risk: the queues' documented env-variable forms in older task plans (`INIT=he`, `SET=…`)
  stop working. Those plans are records of what ran; the README gives the new form.

## Results (2026-12-14, M2 Pro, CPU)

Environment: a uv venv at the lock's pins (Python 3.12, jax/jaxlib 0.12.1, flax 0.12.12,
optax 0.2.9, dm-haiku 0.0.17, dm-tree, torch 2.14.1), PETSc and petsc4py 3.25.6 built from
PyPI's sources against Homebrew's MPICH (CP2.7's build, from uv's cache), mpi4py 4.1.2,
PETScML `a253a8bf` on `PYTHONPATH`. `origin/main` (`2358909`) extracted beside the branch.

- `pytest tools/petscml/`: 66 passed (65 on `main`; the new
  `test_the_driver_imports_no_jax`). `ruff format --check` clean; `ruff check` (0.17.6) the same 18
  findings as `main` (two moved with their lines into `petscml_run.py`). `bash -n` on every
  script. `cargo test --lib reads_the_writers_fixture`: 1 passed (the fixture unchanged).
- **Every queue:** each `vm_*.sh` queue (`vm_burgers_probe.sh`, `vm_cp1_2.sh` smoke, ref, a,
  b, c, `vm_cp2_2.sh` smoke, a, b, `vm_cp2_3.sh` smoke, a, b, ref, `vm_cp2_5.sh` smoke, a, b,
  seeds, `vm_navier_stokes_probe.sh`) and the probe variants of CP1.1, CP1.3, CP1.4, CP2.1
  (`haiku` and `he`), CP2.7 and a `--set` run of each probe, on a fake interpreter
  (`PETSCML_ROOT`) that parses each driver call and prints the run name at t = 0, the start's
  SHA-256 and every parsed option, with a stub `nvidia-smi`: 119 driver calls on each side,
  identical. The other log lines differ only where meant: the probes' inner `EXIT 0` lines
  (the queues now call the drivers directly) and the `FAILED` line's wording.
- **Burgers and `curvature.py`:** TR-GN, LS-GN, L-BFGS (3 steps), LS-H, TR-H (2), REF (1
  epoch, saving `ref-epoch1.npz`), TR-GN from `he` × 1e-3 with `snes_tr_delta0=2` at seed 43,
  REF from `he` at seed 43, LS-GN from a saved file with `snes_ksp_ew_rtol0=0.1`;
  `curvature.py` file mode (three points, k = 5) and solver mode (TR-GN, 1 step, k = 5):
  run names, `train_cfg.json`, `metrics.csv`, `steps.csv`, `costs.json`,
  `petsc_info.log.0`, the saved `.npz` and every JSON line identical but for wall times
  (rerun after the review's fixes: identical again). The run first found a bug, the
  trial-log assert refusing `curvature.py`'s TR-GN without a log; fixed.
- **`init_survey.py`** (CP1.3's table): output identical.
- **Navier–Stokes** (20 / 10 samples, chunk 10): REF (1 epoch, 2 steps) identical but for
  wall times: `train_cfg.json`, `metrics.csv`, `steps.csv`, `costs.json`. So REF's Optax
  path, whose f64 now comes from PETScML's import rather than `burgers_fno`'s, is unchanged.
  TR-GN, LS-GN and L-BFGS were not compared on the Mac: the host stopped the branch's side
  for low memory, and the author declined a rerun there (2026-12-15). They ran on the VM.

### Navier–Stokes TR-GN, LS-GN and L-BFGS (2026-12-16, the VM, A100, GPU 0)

`main` (`3e4d50c`), the branch (`d98d175`), then `main` again as the control: 20 / 10 samples,
chunk 10, 3 steps, seed 42. Every run finished (189, 132 and 134 s a side, the first with the
warm-up). Every value of `train_cfg.json`, `metrics.csv`, `steps.csv`, `costs.json` and TR-GN's
`petsc_info.log.0` compared, wall times and the run directory's path
excluded. Runs and logs:
`runs/2d_ns_petscml_harness_check/` (the Mac).

| Solver | Values | `main` vs branch | `main` vs `main` again |
| --- | --- | --- | --- |
| TR-GN | 194 | 2: `step_norm`, steps 0 and 1, 1 ulp each | 0 |
| LS-GN | 177 | 0 | 5: `step_norm`, steps 0–2, 1 ulp each; `alpha`, step 1, 2 ulp, and step 2, 1 ulp |
| L-BFGS | 166 | 0 | 2: `step_norm`, step 0, 1 ulp, and step 1, 2 ulp |
| All | 537 | 2 | 7 |

TR-GN's two: 0.2 against 0.19999999999999998, and 0.3999999999999999 against
0.39999999999999997. LS-GN's `alpha` is `step_norm` over the direction's norm. Both columns are only
written to `steps.csv`, never passed back to the solver, and both sides compute `step_norm` by
the same `jnp.linalg.norm` call. Every other value is identical on all three sides: losses,
gradient norms, test metrics, weight norms, ρ, the CG columns, the call counts, TR-GN's PETSc
log and `peak_gpu_memory` (14,566 MiB for TR-GN and LS-GN, 7,526 MiB for L-BFGS).

So `main` does not reproduce its own `step_norm` on the GPU, and the branch differs from it in
the same column by no more. **Caveat:** for TR-GN itself `main`'s two runs agreed and only the
branch differed, so that its difference is the GPU's round-off is inferred from LS-GN and
L-BFGS, not observed on `main`'s TR-GN. The mechanism inside JAX/XLA was not identified.

**Decision (the author, 2026-12-16, option A): accepted as passed.** The alternative, not
taken, was to repeat TR-GN several times on both sides.

## Pending runs
None. A follow-up, not needed for acceptance: the next Burgers run on the VM compares its
`peak_gpu_memory` with an earlier one's, since PETScML's sub-packages load in another order
there too and only Navier–Stokes' was checked.

## Open questions
None. The code-quality review's F2, answered by the author on 2026-12-15 (no change, the
seed stays inside `init:<seed>`): an `init:` start
names its seed, so a run at seed s passes it twice (`--seed s --start init:s:he`) and
`SEEDS=... ` with a draw other than the default needs a loop. Kept as the roadmap asked
(`curvature.py`'s spec); an `init` spec without the seed, meaning `--seed`'s, would end the
repetition at the cost of a second spec form.
