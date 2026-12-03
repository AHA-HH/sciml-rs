# PETScML replication progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- Existing outputs: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-12-03: Proposal and roadmap
- Done: `docs/design/petscml-replication.md` draft 0.1 (#209) and this roadmap; D0–D8
  signed off by the author 2026-12-03, as recommended.
- Decisions: D0–D8 signed off.
- Follow-ups: D6, the authors asked for their FNO drivers (the author's action).

## 2026-12-03: CP0.3 Plots and the plateau statistic
- Done: `RunDir::curve` (`runs/curve.rs`: `RunCurve`, `CurvePoint`), one reader for our run
  directories and the shared layout, whose exact columns are now recorded in the roadmap
  for CP0.2; the example `replication_plots` (D5's plateau statistic, the per-run table,
  best-so-far test metric and eq. 6 loss on PETScML's four axes); the table and plots for
  CO1.3's A1 and G0, seed 42, at T and 6T in `docs/replication/results/CP0.3.md`: G0's
  plateau 3 steps (3.6 s), A1 none; oracle calls A1 1,000, G0 20,322.
- Tests: the plateau statistic (never ≤ 1.1, never < 0.5, starting < 0.5, a stall of
  three steps); the reader on fixture directories `tests/fixtures/replication/` (shared,
  ours Gauss–Newton, ours Adam), a missing column, and epochs that differ between
  `steps.csv` and `metrics.csv` or are not whole numbers.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test`; no
  datagen, metal or VM check needed (no tensor code).
- Decisions: signed off 2026-12-03 on the PR: commit only the table, no PNGs (the plots
  are made beside it by the command); our oracle calls counted by PETScML's rule,
  objective evaluations included, folded into CP2.4 (its roadmap line).
- Review: plan review PASS (four advisories: the oracle rule, a question; the roadmap
  columns, done here; the rest below); code quality APPROVE, no blockers (findings 1 and 3,
  silent epoch mismatches and fractional epochs, fixed; the rest follow-ups in the PR).
- Existing outputs: not touched (new module, method and constant only; no existing code
  path changed; `training/` untouched).
- Follow-ups: our L-BFGS runs are refused by the reader until their oracle count is
  defined, and our oracle calls leave out objective evaluations until CP2.4 adds them
  (both CP2.4 sentences in the roadmap).

## 2026-12-03: CP0.1 Their environment
- Done: `tools/petscml/`: `pixi.toml` and `pixi.lock` (conda-forge, linux-aarch64, CUDA 12
  on the A100: PETSc and petsc4py 3.25.6 `cuda12_real`, JAX and jaxlib 0.12.1, PyTorch
  2.14.1, CuPy, Flax, Optax, DM-Haiku; nothing from PyPI), `vm_install_smoke.sh` (pixi
  0.85.0 and the environment under `~/petscml`, never the Spack environment; PETScML
  cloned at `a253a8bf` and put on the path), `smoke.py`, `README.md`, `LICENSE` (GPL-3.0).
  Plan and run record `docs/replication/tasks/CP0.1.md`.
- Tests: `smoke.py` on the VM's GPU (attempt 4, `1fd5e91`): y = 2.1 e^{−1.5x} through
  `FlaxModel` with `bntr` (|θ − θ*|∞ 4.7e-14), `bnls` (8.0e-15), both on Gauss–Newton
  products, and `lmvm` (1.4e-11); PyTorch `lmvm` on a quadratic (0); devices and f64
  asserted. Passed; no fallback.
- Checks: ran `bash -n`, `py_compile`, ruff on the Mac; the VM run above. No Rust changed,
  so CI's Rust jobs are skipped by its `changes` filter.
- Decisions: within D2, PETSc 3.25.6 rather than 3.26.2: 3.26 removed `TAO.setInitial`
  and `TAO.Reason`, which PETScML calls (every petsc4py name in their source checked
  against both). The roadmap's `createSolver` is `create_solver` in the code.
- Review: plan review FAIL → fixed (the torch dtype check that could never pass, TAO's
  reason and the loss bound unchecked); code quality APPROVE with findings (PyPI shadow
  guard, `x0=None`, non-fatal nvidia-smi, torch device fixed; three left, in the PR).
- Existing outputs: not touched (no Rust, no existing file changed outside the docs).
- Follow-ups: VM attempts 1–3 found the platform's CUDA arch, PETScML's packaging (its
  subpackages without `__init__.py`), non-GPU-aware MPICH and the petsc4py 3.26 removals;
  all fixed here, recorded in the plan. Their packaging bug could be reported upstream
  (the author's call).
