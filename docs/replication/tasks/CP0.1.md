# CP0.1 Their environment

Started 2026-12-03 on `replication/cp0-1`. Roadmap: "CP0.1 Their environment" (P0).
Proposal: §10; §2.1, §2.3, §8, §9 (R1), §12 (D2), §13.

## Goal
A locked environment for PETScML on the VM (aarch64 Linux, 2× A100), installed under the
VM's home and outside the Spack environment, with a smoke test that runs TAO's
trust-region and line-search Newton (Gauss–Newton Hessian) and L-BFGS through PETScML in
f64 on the GPU.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"a smoke script solves a small nonlinear least-squares problem with TAO's trust-region and
line-search Newton (with a Gauss–Newton Hessian) and L-BFGS through PETScML's
`createSolver`, in f64 on the GPU, and its result matches the known minimiser; the versions
are recorded; the fallback taken, if any, is stated."

D2 (signed off 2026-12-03): their library at its latest commit; the newest JAX and PETSc
that install on the VM's aarch64 with CUDA, locked and recorded; CPU for Burgers if the GPU
stack fails.

## Read first
- PETScML at `a253a8bf` (2024-11-04, its latest commit): `src/petscml/petsc/solver.py`
  (`create_solver`, `TAOSolver`), `petsc/__init__.py` (`-device_enable eager`, the PETSc
  device), `runtime/__init__.py` (CuPy as the device array module when PETSc's device is
  CUDA, else NumPy and the CPU), `jax/__init__.py` (x64 always on; JAX on PETSc's device),
  `jax/flax.py` (`FlaxModel`, `gauss_newton = True`: J ᵀ ∇²ℓ J v), `petsc/dm.py` (CUDA
  vectors when the model's device matches), `tests/test_solver.py`.
- Their `conf/conda-environment-cuda118.yml` (conda-forge: `petsc=*=*cuda*`, jaxlib cuda,
  cupy, mpi4py, flax, optax, dm-tree).

Findings that shape the task:
1. JAX runs on the GPU only if PETSc itself is a CUDA build and CuPy is installed: with a
   host PETSc, `runtime_backend.device_type` is `cpu` and JAX and PyTorch fall back to the
   CPU. So "f64 on the GPU" needs a CUDA PETSc.
2. The entry point is `petscml.petsc.solver.create_solver` (snake case; the roadmap's
   `createSolver`). TAO's types are `bntr` (trust-region Newton), `bnls` (line-search
   Newton) and `lmvm` (L-BFGS); the Hessian is PETScML's shell matrix, Gauss–Newton for
   `FlaxModel` and `TorchModel` by default.
3. The library's JAX model class is `FlaxModel` (Flax linen), not DM-Haiku; the paper's
   Burgers FNO was in Haiku. CP0.2's question, recorded below; DM-Haiku is installed so
   either way stays open.

## Changes
`tools/petscml/` only (new; Python and shell, outside the crate and CI):
- `pixi.toml`: a conda-forge environment for `linux-aarch64`, CUDA 12 on the A100
  (the platform declares `cuda = { driver = "12", arch = "8.0" }`: jaxlib's cuDNN needs
  `__cuda_arch`; VM attempt 1 failed to solve without it) (`cuda-version
  12.9`), top-level packages pinned exactly to the newest conda-forge builds on 2026-12-03:
  PETSc and petsc4py 3.25.6 (`cuda12_real`, MPICH; the newest that runs PETScML, see attempt 3), JAX and jaxlib 0.12.1 (CUDA 12.9),
  PyTorch 2.14.1 (CUDA 12.9), CuPy 14.2.0, Flax 0.12.12, Optax 0.2.9, DM-Haiku 0.0.17,
  dm-tree, mpi4py 4.1.2, Python 3.12. PETScML is cloned by the script at `a253a8bf`
  and put on the path (a wheel drops its subpackages without `__init__.py`). Why conda-forge: it
  is the one channel with CUDA builds of PETSc, jaxlib and PyTorch for linux-aarch64 that
  share one CUDA runtime, and it is what PETScML's own environment files use.
- `pixi.lock`: solved on the VM (pixi could not be run on the Mac in this session), then
  committed; installs use `--frozen`. Attempt 2's lock (PETSc 3.26.2) was committed and
  then removed for attempt 4, which re-solves with PETSc 3.25.6.
- `vm_install_smoke.sh`: installs pixi (pinned 0.85.0, SHA-256 checked) and the
  environment into `~/petscml/` (manifest, lock, `.pixi/envs/default`, logs), refuses to
  run with a Spack environment active, then runs the smoke test on one GPU and, if it
  fails, on the CPU (D2's fallback, exit code 3).
- `smoke.py`: the acceptance test (below); writes the versions and results as JSON.
- `README.md` (versions, setup, how to run), `LICENSE` (GPL-3.0, gnu.org's text).
- Conventions: none. Crate: untouched.

## Tests that prove it
`smoke.py` on the VM, each case against a closed-form minimiser:
- y = a e^{bx} fitted to exact data (a = 2.1, b = −1.5, 64 points on [0, 2]) by a Flax
  module through `FlaxModel` (full batch, mean squared error), from (1, 0), with `bntr`,
  `bnls` (both on PETScML's Gauss–Newton product) and `lmvm`: each converges (TAO reason
  > 0) to |θ − θ*|∞ ≤ 1e-8, loss ≤ 1e-16, with Gauss–Newton products counted (> 0) for
  `bntr` and `bnls`. f32 rounds a = 2.1 by 9.5e-8, so passing
  the tolerance shows f64 (the dtype asserts below show it directly).
- PyTorch backend: `lmvm` on Σ (p − c)² through `TorchFunction`, |p − c|∞ ≤ 1e-8.
- Device and precision asserted, not assumed: PETSc's device type `cuda` and its solution
  vector a CUDA type, JAX's and PyTorch's device `cuda`, PETSc scalars and the parameters
  float64 (on the CPU fallback the device asserts are `host`/`cpu` and stated as such).
- Versions recorded: PETSc, every Python package, PETScML's commit, the CUDA driver and
  the GPU.

## Checks
- `/verify`: the change touches none of `src/`, `examples/`, `tests/`, `Cargo.*`, so CI's
  `changes` job skips the Rust jobs; nothing in the crate to run beyond confirming that.
- `bash -n vm_install_smoke.sh`, `python3 -m py_compile smoke.py`, `ruff` if present, on
  the Mac (PETScML itself cannot run on the Mac without its stack).
- The VM run (below).

## VM runs
`bash tools/petscml/vm_install_smoke.sh 2>&1 | tee ~/sciml-rs/logs/cp0-1.log` from a fresh
login shell (no `~/sciml-gpu.sh`), in the worktree `~/sciml-rs-wt/cp0-1`; the orchestrator
runs it at the author's go. About 10–20 minutes (a few GB of conda packages, then seconds
of smoke). Decides: the GPU stack works (or the CPU fallback is taken), the lock, the
versions. Returns the log, `~/petscml/pixi.lock` and `~/petscml/logs/smoke-*.json`.

## Constraints and risks
- Constraint 1: no Rust, no existing output touched.
- Python outside the crate and CI, GPL-3.0 kept inside `tools/petscml/` (proposal §1.5,
  §13); PETScML cloned on the VM, not vendored.
- Never inside the Spack environment (the script refuses when `SPACK_ENV` is set and
  clears `LD_LIBRARY_PATH` and `PYTHONPATH`).
- R1: PETScML was written for JAX 0.4.21 and PETSc 3.21; on JAX 0.12 or PETSc 3.26 an API
  may have moved. A failure is reported with its traceback; a fix in our code goes in the
  smoke test, a fix in theirs is a question (a patch applied at install, recorded).
- The VM's driver must support CUDA 12.9 (driver ≥ 525 with conda-forge's minor-version
  compatibility); the script prints `nvidia-smi` first, and pixi refuses to solve if the
  driver's CUDA is older than 12.

## Pending runs
- Attempt 1 (2026-12-03, driver 610.57.04): exit 1 at pixi's solve, before any install.
  jaxlib 0.12.1 needs cuDNN 9.28+, whose `libcudnn` needs `cuda-arch`, i.e. the
  `__cuda_arch` virtual package, which the manifest did not declare (pixi 0.85 also
  deprecates `[system-requirements]`). Fixed by declaring the platform with CUDA 12 and
  arch 8.0.
- Attempt 2 (`ef53c57`): solve and install passed, nothing from PyPI but PETScML; the
  lock is committed from it. The GPU smoke aborted in PETSc ("your MPI is not GPU-aware",
  MPI_Abort 76): fixed by `-use_gpu_aware_mpi 0` in `rc.petsc_args`. The CPU fallback
  failed at `import petscml.petsc.tao`: their setuptools config (`namespaces = false`)
  leaves out `petsc/tao`, `petsc/pc` and `torch/models`, which have no `__init__.py`.
  Fixed by cloning at the pin and adding its `src/` by a `.pth`; `smoke.py` now stops at
  once if those files are missing. UCX's `cuDeviceGetCount ... initialization error` on the
  CPU run is UCX probing CUDA with no visible device: it logs and drops the transport.
- Attempt 3 (`2e5c11e`): install and imports passed, no GPU-aware-MPI abort. Both runs
  failed in PETScML: `solver.py:357` calls `TAO.setInitial`, an alias of `setSolution` in
  every petsc4py from 3.18 to 3.25 and removed in 3.26. Every petsc4py name in their source
  was checked against the 3.25.6 and 3.26.2 bindings: 3.26 also removed `TAO.Reason` (their
  `optax.py`); nothing else they call is missing from 3.25.6. Fixed by pinning PETSc and
  petsc4py 3.25.6 (`cuda12_real`, MPICH 5, hypre 3.2, as 3.26.2), the newest release that
  runs their code (D2), not a shim in our code or an edit of theirs. PETScML's own
  environment files leave PETSc unpinned (about 3.22 in November 2024); 3.25.6 keeps the
  rest of the stack as solved. JAX's `cuInit CUDA_ERROR_NO_DEVICE` on the CPU run is
  expected with no visible GPU; `smoke.py` records and asserts JAX's device (`cpu`).
- Attempt 4 (`1fd5e91`, 2026-12-03): EXIT 0, `SMOKE PASSED gpu`; the lock solved on the VM
  is committed (no PyPI entries). PETSc `cuda` and f64, vectors `seqcuda`; JAX and PyTorch
  `cuda:0`, f64. `bntr` (KSP `stcg`) 6 iterations, |θ − θ*|∞ 4.7e-14, loss 2.0e-28, 10
  Gauss–Newton products; `bnls` (`stcg`) 5, 8.0e-15, 7.0e-30, 10; `lmvm` 12, 1.4e-11,
  1.7e-23; PyTorch `lmvm` 2, 0. Every case TAO reason 3 (gradient tolerance). The CPU
  fallback was not needed. Versions: PETSc and petsc4py 3.25.6, JAX and jaxlib 0.12.1,
  PyTorch 2.14.1 (CUDA 12.9), CuPy 14.2.0, Flax 0.12.12, Optax 0.2.9, DM-Haiku 0.0.17
  (imports), NumPy 2.5.5, mpi4py 4.1.2, Python 3.12.16, PETScML `a253a8bf`; A100 80GB
  PCIe, driver 610.57.04. `~/petscml` on the VM is the replication environment from now on.
- Pending: none.

## Open questions
1. CP0.2's model library: answered by the author 2026-12-03: Flax with Haiku's default
   initialisation (reverses the design §13 drafting call; carried into CP0.2).
2. The roadmap's `createSolver` is `create_solver` in the code (`petscml.petsc.solver`); the
   roadmap's text is left verbatim and the name recorded here and in the README.
