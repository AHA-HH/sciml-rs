# PETScML's environment (replication objective)

The Python side of the replication objective (`docs/design/petscml-replication.md`, D2):
a locked environment with [PETScML](https://gitlab.com/stefanozampini/petscml) (Zampini et
al., PASC '24) and the drivers that run its solvers on our problems. It stays outside the
crate and CI; the crate imports nothing from here. PETScML is GPL-3.0, so this folder carries
its own `LICENSE` (GPL-3.0); PETScML is cloned at its pinned commit on the VM, not copied into the repository.

## What is pinned

`pixi.toml` (conda-forge, `linux-aarch64`, CUDA 12 on an A100, compute capability 8.0) pins the top-level packages exactly, to
the newest conda-forge builds on 2026-12-03 (PETSc excepted, below); `pixi.lock` pins everything else, with hashes.

| Package | Version | Build |
| --- | --- | --- |
| PETScML | `a253a8bf` (2024-11-04, its latest commit) | git |
| PETSc, petsc4py | 3.25.6 (3.26 removed `TAO.setInitial` and `TAO.Reason`, which PETScML calls) | `cuda12_real` (f64), MPICH |
| JAX, jaxlib | 0.12.1 | CUDA 12.9 |
| PyTorch | 2.14.1 | CUDA 12.9 |
| CuPy | 14.2.0 | |
| Flax, Optax, DM-Haiku | 0.12.12, 0.2.9, 0.0.17 | |
| mpi4py, Python | 4.1.2, 3.12 | |

PETScML's own environment (`conf/conda-environment-cuda118.yml`) used JAX 0.4.21, CUDA
11.8 and PETSc 3.21 on x86-64; those builds do not exist for the VM's aarch64, hence the
newer stack (proposal R1). Conda-forge is the one channel with CUDA builds of PETSc,
jaxlib and PyTorch for aarch64 that share one CUDA runtime.

**PETSc must be a CUDA build.** PETScML puts JAX and PyTorch on the device PETSc reports
(`petscml/runtime`): with a host PETSc both run on the CPU, whatever JAX finds. CuPy moves
PETSc's CUDA vectors to and from the models by DLPack.

## Setup and the smoke test (the VM)

From a fresh login shell (not after `source ~/sciml-gpu.sh`: the script refuses to run
inside a Spack environment), in the repository or a worktree of it:

```sh
bash tools/petscml/vm_install_smoke.sh 2>&1 | tee ~/sciml-rs/logs/cp0-1.log
```

It installs pixi 0.85.0 (SHA-256 checked) and the environment into `~/petscml/`
(`PETSCML_ROOT` overrides): the manifest and lock, `.pixi/envs/default/`, the package
cache and `logs/`. The install is `--frozen`: exactly `pixi.lock` (solved on the VM),
without checking it against `pixi.toml`, so re-lock after editing the manifest; without a
lock the environment is solved on the VM. Nothing comes from PyPI. PETScML is cloned at
`a253a8bf` into `~/petscml/src/petscml` and its `src/` put on the path by a `.pth` file: a
wheel of it leaves out `petsc/tao`, `petsc/pc` and `torch/models` (no `__init__.py`, and
their setuptools config does not look for namespace packages). The environment's
interpreter is `~/petscml/.pixi/envs/default/bin/python`. PETSc runs with
`-use_gpu_aware_mpi 0` (one process; conda-forge's MPICH is not CUDA-aware).

`smoke.py` then runs on one GPU (`CUDA_VISIBLE_DEVICES`, default 0): y = a e^{bx} fitted
to exact data (a = 2.1, b = −1.5) through PETScML's `FlaxModel`, with TAO's trust-region
Newton (`bntr`) and line-search Newton (`bnls`), both on PETScML's Gauss–Newton Hessian
product, and L-BFGS (`lmvm`); then `lmvm` on a quadratic through the PyTorch backend. Each
must reach the known minimiser to 1e-8 (beyond f32). It asserts PETSc's device and vectors
are CUDA, JAX and PyTorch are on the GPU, and everything is f64, and writes the versions
and results to `~/petscml/logs/smoke-gpu.json`. If the GPU run fails, the script runs the
CPU fallback (`--cpu`, D2) and exits 3.

## Using PETScML

The solver interface is `petscml.petsc.solver.create_solver(f, solver_type='tao',
tao_type=..., max_steps=..., prefix=...)`, with TAO's options under the prefix
(`-<prefix>tao_...`). PETScML's JAX model class is `FlaxModel` (`gauss_newton = True` by
default), PyTorch's `TorchModel`.

## The Burgers driver (CP0.2)

`burgers_fno.py` runs PETScML's Burgers FNO case (§4.1.1 of their paper): Li et al.'s
`burgers_data_R10.mat` at s = 128 (first 1,000 samples train, last 100 test), the FNO as a
Flax model (549,569 parameters, asserted) with DM-Haiku 0.0.17's default initialisation per
layer (D9: `Linear`'s `TruncatedNormal(1/sqrt(fan_in))` and zero bias; the spectral weights,
which have no Haiku default, `RandomUniform(0, 1/(c_in c_out))` per part as Li et al.), eq. 6's
loss and eq. 7's metric, one solver per process, f64:

| `--solver` | PETScML solver | Settings |
| --- | --- | --- |
| `ref` | `OPTAX` (TAO python) | `optax.adamw`, weight decay 1e-4, batch 20, lr 1e-3 halved every 100 epochs |
| `tr-gn` | SNES `newtontr`, Gauss–Newton | `demo/options/pasc.py`'s `tr` (δ₀ 0.2, δ ≤ 10; CG ≤ 100, LMVM(5) PC) |
| `ls-gn` | SNES `newtonls`, Gauss–Newton | `pasc.py`'s `ls` (Eisenstat–Walker ν₀ 0.9, backtracking) |
| `ls-h` | SNES `newtonls`, exact Hessian (CP1.4; FlaxModel's `gauss_newton = False`, as their demos' `ls`) | `pasc.py`'s `ls`, as `ls-gn` |
| `tr-h` | SNES `newtontr`, exact Hessian (CP2.7; `gauss_newton = False`, as their demos' `tr`) | `pasc.py`'s `tr`, as `tr-gn` (δ and ρ from the same trial log) |
| `l-bfgs` | TAO `blmvm` | `pasc.py`'s `l-bfgs` (history 30, Armijo) |

The second-order settings are read from the pinned clone's `demo/options/pasc.py`, the
authors' file, and recorded in the run's `train_cfg.json`. Every solver starts from
`--start` (CP4.5), by default `init:<--seed>`, the parameters of `jax.random.PRNGKey(--seed)`
(their SHA-256 in `train_cfg.json`); `--seed` is also PETScML's `rc.seed` and REF's shuffle. Each run
writes `<--runs>/burgers_petscml_<solver>_seed<seed>_<unix secs>/` in the shared layout
(`docs/replication/roadmap.md`), a row per step, which `cargo run --release --example
replication_plots` reads.

The timing probe (10 steps each, REF 2 epochs), on the VM from a fresh login shell:

```sh
bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs \
  2>&1 | tee ~/sciml-rs/logs/cp0-2.log
```

CP1.1's full runs at the published setting are the same script with D5's caps
(`SOLVERS="tr-gn ls-gn" STEPS=500`, `SOLVERS=l-bfgs STEPS=10000`, `SOLVERS=ref EPOCHS=500`;
the exact commands in `docs/replication/tasks/CP1.1.md`). Arguments after the runs directory
go to every run (`... runs --start init:42:he`).

**The start** (CP4.5; it replaced `--init`, `--fc2-scale` and `--start <file>`, whose run
names it keeps): `--start init:<seed>[:<init>[:<c>]]` or `--start <file>.npz`, the spec
`curvature.py`'s points use. An `init:` start's seed must be `--seed` (the run name carries
one). The initialisation is `haiku`, the default (D9), or `he`
(CP1.3: the dense layers' kernels from Haiku's `VarianceScaling(2.0)`, the spectral weights
as `haiku`), which starts near Fig. 1's initial test metric of about 2.5; a non-default
initialisation is named in the run directory (`burgers_petscml_<solver>_he_seed<seed>_…`).
`init_survey.py` is CP1.3's forward-pass survey of the candidates (no PETSc; its docstring
gives the `uv run` command, results in `docs/replication/results/CP1.3.md`).

`SEEDS="42 43 44"` runs every solver at each seed in turn (CP2.1; unset, the one `SEED`); a
start other than the default draw then needs a loop per seed (`SEED=$s ... --start init:$s:he`).
Each epoch's end (every step for the full-batch solvers) logs, beside `test_metric` and
`output_norm_ratio`, the projection's kernel norms `fc1_weight_norm` and `fc2_weight_norm`
(Frobenius; H7's evidence), also in `train_cfg.json`'s `initial`.

`--set KEY=VALUE` (repeatable) puts a PETSc option over
`pasc.py`'s for a full-batch solver (CP2.2's ablations, e.g. `--set snes_tr_delta0=2`); the
merged options and the overrides go in `train_cfg.json`, the overrides in the run directory's
name (`burgers_petscml_tr-gn_snes_tr_delta0-2_seed42_…`). `vm_cp2_2.sh` holds CP2.2's queues.

A start's scale c (`init:<seed>:<init>:<c>`; any solver, default 1) multiplies `fc2`'s initial
kernel and bias by c > 0 after the draw, every other layer as drawn: CP2.5's zero-output
start (H7). At 1 nothing changes (the draw, `init_sha256` and `model.init`); otherwise
`model.init` says the scale and the run directory is `burgers_petscml_<solver>_fc2-<c>_seed<seed>_…`.
`vm_cp2_5.sh` holds CP2.5's queues.

The hybrid of Fig. 2 (CP1.2): `ref --save-epochs K ...` writes REF's parameters after each
epoch K to `ref-epoch<K>.npz` in its run directory
(every leaf by name, f64); a full-batch solver with `--start <that file>` starts
from them instead of the seed's draw. The file must exist and hold this model's names and shapes
(REF's draw is `haiku`); `train_cfg.json` records it as `model.start`, with its
hash as `init_sha256`, and the run
directory is named `burgers_petscml_<solver>_from-ref-epoch<K>_seed<seed>_…`. `vm_cp1_2.sh`
holds CP1.2's queues.

`curvature.py` (CP2.3, H5 and H7) gives the curvature at a point: k Lanczos steps (`--k`,
default 100, CG's cap) with full reorthogonalisation, in f64, on the Gauss–Newton matrix
(`gn`) and the exact Hessian (`hessian`) of eq. 6's loss on the full batch, from the
gradient (the space CG works in) and from a seeded random vector (negative curvature the
gradient misses). Each record, a JSON line in `--out`, has every Ritz value, the smallest
and largest, the smallest positive, the count below zero and the start's Rayleigh quotient.
The products are PETScML's (`flax.py`'s `_minibatch_hessian_mult_gn` and `_full`). File
mode needs no PETSc and runs on any CPU (about 1 s a Gauss–Newton product, 2.5 s an exact
one, on an M2 Pro): `--points init:42 init:42:he init:42:haiku:0.01 <run>/ref-epoch1.npz`
(the driver's starts: a draw, or parameters saved by CP1.2's `--save-epochs`). Solver mode
(`--solver tr-gn|ls-gn|ls-h|tr-h --steps n --points <one>`, the Newton solvers of the driver's
table, the VM) runs the driver's PETScML solver and
measures at iterations 0..n through PETScML's own Hessian `Mat`, which any PETScML model
provides (Navier–Stokes' PyTorch one is the follow-up); at iteration 0 its gradient-start
records carry `ritz_diff_rel`, how far our JAX products' Ritz values are from PETScML's, and
the run exits 1 if it exceeds `--max-diff` (1e-8). `vm_cp2_3.sh`
holds CP2.3's queues; `test_curvature.py` checks Lanczos and the products against explicit
matrices.

TR-GN's radius has no getter in PETSc 3.25.6, so `tr-gn` runs with `-info <run dir>/petsc_info.log:snes`
and keeps PETSc's trial log, `petsc_info.log.0`, in its run directory: every trial, accepted or
rejected, prints its ρ and radius δ (`tr.c`). Each `steps.csv` row then has the accepted trial's
`delta` (six significant digits) and `rho`, and `backtracks`, the rejected trials before it.
Its CG columns are the accepted trial's solve, or empty with `cg_stop` `cauchy` when that trial
took the Cauchy point without a KSP solve; a KSP monitor counts the solves to check the log.

Seconds per step are `costs.json`'s `seconds_per_step` (the mean over steps after the first,
which includes JIT compilation). For `tr-gn`, `ls-gn` and `ls-h` a step's time also
includes one full-batch objective evaluation that PETScML's SNES monitor wrapper makes for
the monitor (not counted as an oracle call); `l-bfgs` and `ref` get theirs from the solver.
Oracle calls, and the passes in `costs.json`, follow PETScML's own log, weighted by the
paper's §4 (a Gauss–Newton product 2 oracle calls, 2 forward + 1 backward passes; an exact
Hessian product, `ls-h`, 4 calls, 2 + 2 passes): the first row also
holds the evaluation at the initial parameters, and REF's count leaves out the gradient the
Optax wrapper recomputes after each batch change, which their log does not book (so REF's
real gradient work is about twice its booked count).

The tests of everything but the PETScML run (model, initialisation, loss, metric, data,
oracle count, layout) need JAX, Flax, DM-Haiku, Optax, SciPy and pytest at `pixi.toml`'s
pins, not PETSc: `python -m pytest tools/petscml/test_burgers_fno.py` (one test also runs
`replication_plots` through cargo). Format: `ruff format` (`ruff.toml`: CP0.1's single quotes, line length 100).

## The harness and the VM queues (CP4.5)

`petscml_run.py` is what the drivers share and holds no model: the run layout's writer and
monitor, PETScML's oracle rule, TR's trial log, the solver table `SECOND_ORDER` (each
full-batch solver's `pasc.py` option set, PETSc object, Hessian product and configure hook),
the REF and full-batch builders, PETScML's start-up (`start_petscml`) and a run's tail
(`train`). It imports neither JAX nor PETScML at module level.

Every `vm_*.sh` queue sources `vm_env.sh`: the Spack check, `~/petscml`'s interpreter, one GPU,
the commit and GPU at the top of the log, and `drive <driver.py> <args>`, one run (`FAILED
...` and exit status 1 if it fails, the queue going on). `DRY_RUN=1` prints each driver
command without running it (a queue that waits for an earlier run's files, as
`vm_cp1_2.sh smoke`, then reports them missing).

## The Navier-Stokes driver (CP4.1)

`navier_stokes_fno.py` runs PETScML's Navier-Stokes FNO case (§4.1.2 of their paper): Li et
al.'s nu = 1e-3 vorticity `u` (`fourier_3d.py`'s split: the first 1,000 samples train, the
last 200 test; steps 0-9 in, 10-49 out, 64 × 64), `fourier_3d.py`'s `FNO3d` at commit
`fd7b0ded5370` (modes 8, width 20, exact GELU) through PETScML's `TorchModel`, PyTorch's
default initialisation (`torch.manual_seed(--seed)`, f32 on the CPU as Li's script, then f64),
eq. 6's loss and eq. 7's metric, f64. Solvers `ref` (Optax AdamW through PETScML's OPTAX
wrapper, batch 10, lr 1e-3 halved every 100 epochs, weight decay 1e-4), `tr-gn`, `ls-gn`,
`l-bfgs` (`pasc.py`'s options, `--set` as for Burgers); no exact-Hessian solver (the paper's
ran out of memory). The full-batch solvers see the 1,000 samples as `--chunk` (50) equal
minibatches, which PETScML's `Model` averages to the full-batch mean: a memory knob only.
Runs go to `<--runs>/navier_stokes_petscml_<solver>_seed<seed>_<unix secs>/`, the shared
layout, through `petscml_run.py`'s writer and monitor; the driver imports no JAX module.

Two changes to `fourier_3d.py`, neither to its function or initial values: its complex
spectral weights are stored as their real views (`TorchFunction` flattens real parameters
only), and its four `BatchNorm3d(20)`, which `forward` never calls, are removed before PETScML
sees the model (an unused parameter has no gradient, which `TorchModel`'s gradient and
Gauss-Newton product cannot handle). The model is asserted at 6,558,537 parameters as built,
the paper's count, and 6,558,377 trained (as our `FNO<5>`, CP4.3). The inputs are repeated
over the 40 output times inside the model's forward, not stored 40 times.

The data file is `ns_V1e-3_N1200_T50.mat` (MAT v5): Li et al.'s `ns_V1e-3_N5000_T50.mat` is
MAT v7.3, which scipy does not read, and the N1200 file equals its first 1,000 and last 200
samples bit for bit, `fourier_3d.py`'s split (CP4.1's plan, with both hashes). `--smoke --n-train 20 --n-test 10` runs a few plain-PyTorch AdamW steps on the CPU
without PETSc. The probe, on the VM from a fresh login shell:

```sh
bash tools/petscml/vm_navier_stokes_probe.sh datasets/ns_V1e-3_N1200_T50.mat runs 2>&1 | tee ~/sciml-rs/logs/cp4-1.log
```

Arguments after the runs directory (`--set KEY=VALUE`, ...) go to the full-batch solvers.

Tests: `python -m pytest tools/petscml/test_navier_stokes_fno.py` (torch and the JAX
stack as above; the model against a verbatim copy of Li's classes).

## Recorded runs

| Date | Machine | Mode | Result |
| --- | --- | --- | --- |
| 2026-12-03 | VM (aarch64), A100 80GB PCIe, driver 610.57.04 | GPU (`cuda:0`), f64 | passed: `bntr` 6 iterations, \|θ − θ*\|∞ 4.7e-14; `bnls` 5, 8.0e-15; `lmvm` 12, 1.4e-11; PyTorch `lmvm` 2, 0; all TAO reason 3 (gradient tolerance), vectors `seqcuda`, Gauss–Newton products 10 each for `bntr` and `bnls`. No fallback. |
| 2026-12-03 | VM, A100 80GB PCIe | `vm_burgers_probe.sh` (CP0.2), seed 42, f64 | EXIT 0: TR-GN 10 steps 0.73 s/step, 494 oracle calls, 1,299 MiB; LS-GN 0.56, 368, 1,295 MiB; L-BFGS 0.051, 46, 1,122 MiB; REF 2 epochs 0.029 s/step, 6.06, 698 MiB (JAX's peak). Test metric after: 1.45e-2, 3.93e-2, 2.11e-1, 2.99e-2. |
| 2026-12-04 | VM, A100 80GB PCIe, GPU 0 | CP1.1, D5's caps, seed 42, f64 (`17ca9ba`) | TR-GN 500 steps, best test 3.58e-5, 2.82 s/step, 1,299 MiB; LS-GN 500, 5.03e-5, 2.69 s/step; REF 500 epochs, 8.32e-4, 0.027 s/step, 698 MiB; L-BFGS stopped at 1,918 of 10⁴ by `blmvm`'s 4,000-evaluation default (fixed after, rerun pending), 4.91e-4. No plateau (`docs/replication/results/CP1.1.md`). |
| 2026-12-07 | VM, A100 80GB PCIe, GPU 0 | CP1.1's L-BFGS rerun, 10⁴ steps, seed 42, f64 (`44f8bb5`, `PETSC_UNLIMITED`) | TAO −2 (the cap), best test 7.11e-5 at step 9,585, 0.054 s/step, 40,394 oracle calls, 1,127 MiB. No plateau. |
