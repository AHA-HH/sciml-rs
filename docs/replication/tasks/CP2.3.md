# CP2.3 The saddle and precision (H5–H7)

Started 2026-12-09 on `replication/cp2-3`. Roadmap: "CP2.3 The saddle and precision
(H5–H7)". Proposal: §5 (H5's row: "ρ small or erratic early; small Ritz values"; H7's row:
"the smallest Ritz values and the projection layer's weight norm small"; H6's: "an f32 run
of TR-GN"), §4 (D5's plateau statistic).

## Goal
Measure the curvature the second-order solvers see near the initialisation and through
their first steps: the extreme Ritz values of the Gauss–Newton matrix G and of the exact
Hessian H of eq. 6's loss on the full batch, in f64, and H's negative curvature. Then give
H5–H7's verdicts with CP1.2's, CP2.1's and CP2.5's evidence.

## Acceptance (roadmap *Done when*, verbatim)
"the verdicts H5–H7 with CP1.2's, CP2.1's and CP2.5's evidence, in
`docs/replication/results/CP2.3.md`."

This PR's **Mac part** (the orchestrator's split, 2026-12-09, as CP2.5's): the plan, the
curvature tool and its tests, and its check on the Mac's CPU on Burgers from the default
start (`haiku`) and from `--init he`, both at seed 42. The VM runs and the results file
follow on this branch; the PR stays a draft until then.

## Read first
- PETScML `a253a8bf` (read-only clone in the scratchpad): `src/petscml/jax/flax.py`
  (`_minibatch_hessian_mult_gn`: `jax.jvp` of the forward, the loss's second derivative by
  `jax.jvp(jax.grad(loss))` at the prediction, `jax.vjp` back;
  `_minibatch_hessian_mult_full`: `jax.jvp(jax.grad(netloss))`, forward over reverse),
  `src/petscml/torch/model.py` (the same two products for `TorchModel`, which CP4.1's
  Navier–Stokes driver uses), `src/petscml/petsc/dm.py` (`create_hessian(params)`: a
  PETSc `Mat` whose `mult` is the model's product at those parameters, whichever model).
- `docs/replication/results/CP2.1.md`, `CP2.2.md` (LS-H's negative-curvature first step),
  `CP2.5.md` (H7 weakened: G singular in the inner layers' directions, not `fc2`'s).
- `tools/petscml/burgers_fno.py`: `FNO1d`, `init_params`, `loss_eq6`, `load_burgers`,
  `build_second_order`, `main`.
- Open PRs touching `tools/petscml/`: #245 (CP1.2: `save_params`, `load_params`,
  `--start`, REF's `ref-epoch<K>.npz`), #247 (CP4.1: `navier_stokes_fno.py`, PyTorch).

## Changes
`tools/petscml/` only, in new files, so no conflict with #245 or #247:
- `curvature.py`:
  - `lanczos(matvec, v0, k)`: k steps with full reorthogonalisation, host f64 NumPy, stops
    early on an invariant subspace; returns the tridiagonal (α, β).
  - `ritz(alpha, beta)`: its eigenvalues (`scipy.linalg.eigh_tridiagonal`).
  - `summary(ritz values, rayleigh)`: smallest, largest, the count below zero, the
    smallest positive, and the Rayleigh quotient of the start vector (α₁; from the
    gradient, the curvature along steepest descent).
  - `jax_products(apply, params, x, y, loss)`: PETScML's two products written as
    `flax.py`'s (`gn` and `hessian`) on flat vectors, with the flat gradient and the
    parameters' `ravel_pytree`; any Flax model (Burgers).
  - `petscml_products(model, dm, params)`: the same two products through PETScML's own
    `dm.create_hessian(params)` `Mat`, toggling `model.gauss_newton`, in PETSc's vector
    space: any PETScML model, Flax or PyTorch (the VM; Navier–Stokes through it).
  - `measure(products, k, starts, seed)`: Lanczos on each operator from each start
    (`grad`: the gradient, what CG sees from a zero guess; `random`: a seeded Gaussian, the
    one that finds negative curvature the gradient misses), each summarised, every Ritz
    value kept.
  - The CLI, two modes, JSON out (one record per point and operator and start):
    - **file mode** (any CPU or GPU, no PETSc): Burgers at `init:<seed>[:<init>[:<c>]]`
      (the driver's draw, CP2.5's `fc2` scale included) or at an `.npz` of #245's
      `save_params` format (CP1.2's REF checkpoints), with `jax_products`;
    - **solver mode** (VM, PETSc): `--solver tr-gn|ls-gn --steps n` runs the driver's
      `build_second_order` from the same start and measures at the monitor of iterations
      0..n with `petscml_products`, also writing the step's loss and test metric; at
      iteration 0 it also runs `jax_products` and records the largest difference of the
      gradient-start Ritz values (the check that our products are PETScML's).
  - `--k` (default 100, CG's cap in `pasc.py`), `--operators gn,hessian`, `--starts
    grad,random`.
- `test_curvature.py` (pytest, CPU).
- `vm_cp2_3.sh`: the VM queues.
- `README.md`: a section on the tool.
- No Rust, no conventions, no dependency (SciPy, JAX and Flax are in the lock).

The `.npz` reader is `load_params`'s format (#245) written here in a few lines; when #245
merges, it becomes `bf.load_params` (a one-line follow-up on this branch, before merge).

## Tests that prove it
In `test_curvature.py`, against explicit matrices (the trusted path):
- `test_lanczos_full_space_gives_the_spectrum`: a symmetric 30 × 30 matrix with negative
  eigenvalues, k = 30: the Ritz values equal `numpy.linalg.eigvalsh`'s to 1e-10 relative.
- `test_lanczos_partial_ritz_values_interlace`: k = 8 on 200 × 200: every Ritz value
  within [λ_min, λ_max], the largest within 1e-6 of λ_max on a gapped spectrum.
- `test_lanczos_stops_on_an_invariant_subspace`: a start in a 3-eigenvector span stops at
  3 steps with those three eigenvalues.
- `test_products_match_explicit_matrices`: a small Flax model (two dense layers, GELU, 43
  parameters) with eq. 6's loss: `gn` equals Jᵀ ∇²ℓ J built from `jax.jacfwd` and
  `jax.hessian`, and `hessian` equals `jax.hessian` of the loss in θ, both to 1e-12.
- `test_gn_is_psd_and_hessian_finds_negative_curvature`: on that model at a point where
  `jax.hessian` has a negative eigenvalue: G's Ritz values ≥ −1e-12 · λ_max, H's smallest
  Ritz value (random start, full k) equals the true λ_min to 1e-8.
- `test_point_spec_parses`: `init:42`, `init:42:he`, `init:42:haiku:0.01`, an `.npz`
  path; bad specs refused.
- `test_npz_round_trip`: parameters written as #245's `save_params` load back bit for bit;
  another model's file refused.

The PETSc path (`petscml_products`, solver mode) runs only on the VM: its smoke checks the
products against `jax_products` at iteration 0 (gradient-start Ritz values equal to 1e-8
relative; the run exits 1 otherwise, `--max-diff`), and, by eye, that the solver's loss per
iteration matches CP2.1's seed-42 `steps.csv` through the measured steps to the reruns'
known agreement (the measurement does not perturb the run).

## Checks
- pytest `test_curvature.py` and `test_burgers_fno.py` in the throwaway CPU environment of
  CP1.3's plan (the lock's versions), `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-3` for the
  `replication_plots` test.
- `ruff format --check`, `ruff check` (no new findings against `main`), `bash -n` on the
  script and a dry run of its queues on a fake interpreter.
- **The Mac check:** file mode on `burgers_data_R10.mat` at `init:42` and `init:42:he`,
  k = 100, both operators, both starts, on the M2 Pro's CPU (JAX, f64); the table in the
  progress entry and the PR.
- No Rust changes: no cargo checks beyond that test.

## VM runs (pending; at the author's go, by the orchestrator)
1. Smoke, GPU, a few minutes: solver mode `tr-gn --steps 2 --k 20` from `init:42`: the
   iteration-0 cross-check passes, the JSON has 3 points.
2. Through the early steps, k = 100: TR-GN and LS-GN, 8 steps each (CP2.1's plateaus are
   2–5 steps), from `init:42` (`haiku`) and `init:42:he`; about 4 × 9 × 4 Lanczos runs of
   100 products, at CP2.1's 0.1–0.4 s a product about 1–2 h a queue, two queues.
3. CP1.2's REF checkpoints (after CP1.2's runs, `ref-epoch{1,10,20,80}.npz`): file mode,
   k = 100, on the GPU (or the Mac, once copied to `runs/1d_burgers_petscml_hybrid/`). Done on the Mac
   2026-12-09 (the orchestrator's word): the table in `progress.md`.
4. H7's other test (roadmap): TR-GN and LS-GN from a larger projection, `--fc2-scale 10`
   (the driver accepts any c > 0 since CP2.5), CP1.1's caps, seed 42, through
   `vm_burgers_probe.sh`; about 1 h on one GPU. Skipped, signed off 2026-12-09 by the author: the larger-projection runs skipped, CP2.5 already weakened H7.
5. Navier–Stokes (after CP4.1, #247, merges and its runs show the stall of Fig. 3): solver
   mode on its driver through `petscml_products` (a follow-up on this branch: the driver
   hook, a few lines, once `navier_stokes_fno.py` is on `main`).

## Constraints and risks
- Constraint 1: nothing existing changes (new files only); the driver's default runs are
  untouched, shown by `test_burgers_fno.py` unchanged and passing.
- G is singular (rank ≤ N · s = 128,000 < 549,569 parameters), so its λ_min is 0: the
  meaningful "smallest Ritz value" is the one in the Krylov space of the gradient, which
  is exactly what CG (≤ 100 iterations) works in. Both are recorded; the results say which.
- Lanczos in f64 with full reorthogonalisation keeps k ≤ 100 vectors of 549,569 (440 MB):
  fine on the Mac and the A100. Navier–Stokes' 6.6 M parameters need 5.3 GB at k = 100 on
  the host; acceptable on the VM, or k = 50.
- Solver mode's extra products run between the solver's steps; PETScML caches the last
  vector it saw, so the measurement could perturb the trajectory. The smoke compares it with
  CP2.1's; if it differs beyond the reruns' noise, solver mode saves the parameters instead
  and measures in file mode (`--save-steps`).

## Follow-ups (after #245 merges, on this branch, the code-quality review's F1 and F2)
`load_npz` becomes `bf.load_params` (done 2026-12-09, after #245 merged); `burgers_fno.py` gains `start_petscml(seed, extra_args)`
(the PETScML start-up `main` and solver mode both need), a module-level `evaluator`, a
`model` field on `Run` (in place of `dm._petscml_f`) and explicit `solver, steps, sets`
parameters for `build_second_order` (in place of solver mode's `args.set = []`). These touch
`burgers_fno.py`, which #245 and #247 also edit, so they wait for #245.

## Pending runs
(filled at the VM step)

## Open questions
1. **TR-GN in f32 (H6, the roadmap line).** Signed off 2026-12-09 by the author: "TR-GN in
   f32 is dropped from CP2.3 (f64 is the paper's setting; no stall for precision to
   explain)". The question as asked: The pinned PETSc is `cuda12_real` f64, and
   PETScML takes its dtype from PETSc, so an f32 TR-GN needs a second PETSc build (a
   `single` variant in another pixi environment). Recommendation: drop the f32 run from
   CP2.3; H6's precision part is already weak (D9's f64 is the paper's own setting, and
   CP2.1's seeds show no stall to explain). Alternative: a second pixi environment with a
   single-precision PETSc, about a day's work and an R1-type risk on aarch64.
