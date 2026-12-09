# CP4.1 Navier–Stokes data and their driver

Started 2026-12-09 on `replication/cp4-1`. Roadmap: "CP4.1 Navier–Stokes data and their
driver" (P4). Proposal: §10; §2.1 (the Navier–Stokes column), §6 (P4), §8 (P4's software),
R5; P0's gate C2 (D10).

**The author's decisions, 2026-12-09 (recorded as given):**
1. CP4.1's *Needs: P2's gate* is waived: Burgers' accuracy is replicated (D3), its stall is
   not, and Navier–Stokes is now the main test of the stall, since its model is Li et al.'s
   published `fourier_3d.py` through PETScML's PyTorch backend (PyTorch's default
   initialisation, no reconstruction). CP2.3 and P2's gate continue in parallel.
2. D6 is not sent: the email stays deferred, revisited only after CP4.2.

This pass is the Mac part: the plan, the driver, its tests, a CPU smoke on a few samples,
and the VM probe's exact commands (pending the author's go, after CP1.2's queues).

## Goal
Run PETScML's four solvers on Li et al.'s ν = 1e-3 Navier–Stokes case as their paper's
§4.1.2 does: `fourier_3d.py`'s model through PETScML's `TorchModel`, in the shared run
layout, ready for the VM probe and CP4.2's runs.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
Roadmap: "The ν = 1e-3 file (`NavierStokes_V1e-3_N5000_T50.mat`) downloaded, its hash
recorded; `tools/petscml/navier_stokes_fno.py`: 1,000 train and 200 test pairs, 64 × 64, 10
steps in and 40 out, Li et al.'s `fourier_3d.py` model through PETScML's PyTorch backend,
parameter count asserted at 6,558,537, REF at batch 10, the shared run layout. *Done when:*
5 steps of each solver on the VM; seconds per step and memory recorded, with CG iterations
per step for TR-GN and LS-GN and their full-run cost projected from CG's growth (a 10-step
probe understated a Burgers Gauss–Newton step 4–5×; P0's gate, C2, the author, 2026-12-07).
The file's MAT version checked: our `MatFileReader` reads v5 only, and a 4.1 GB `u` is
likely v7.3 (CP4.3's open question 2: an HDF5 path, a sign-off for its dependency, or a
one-off `.npz` conversion)."

Proposal §8 (P4): "Python: their Navier–Stokes driver (the `fourier_3d.py` model in their
PyTorch backend)". Paper §4.1.2 (p. 13–14): 1,000 training and 200 test pairs, 64 × 64 × 10
in, 64 × 64 × 40 out, "the first column of Table 4 in [34]", 6,558,537 parameters, "the
original PyTorch code", loss eq. 6, metric eq. 7, REF as for Burgers with mini-batch 10, no
exact-Hessian variants (out of memory).

What this pass can show on the Mac, and what waits:

| Item | Here | Waits for |
| --- | --- | --- |
| The driver, 1,000 / 200, 64 × 64, 10 → 40, REF at batch 10, the layout | tests, CPU smoke | – |
| Parameter count 6,558,537 asserted | test (as built) | – |
| The file hashed, MAT version checked | done: the author's copy (Drive refused the download), v7.3; the N1200 file equals its split (below) | – |
| 5 steps of each solver on the VM, s/step, memory, CG per step, projected cost | the exact commands (below) | the author's go after CP1.2's queues |

## Fig. 3, read from the paper (p. 14, the PDF's vector paths)
Read with `uv run --with pymupdf` from the curves' coordinates (the scripts in the PR's
notes); calibrated by the legends: each curve's last point reads 0.0099 (REF, legend
9.9e-3), 0.00551 (L-BFGS, 5.5e-3), 0.00448 (TR-GN, 4.5e-3); LS-GN's last is 0.0076 against
its best 6.9e-3 (its overfitting at the end, as the paper says). The panel's top edge is a
test metric of 0.56: every curve starts above it (clipped), so the initial metric is not
readable and D5's threshold (first ≤ 1.1) falls outside the axes.

| Solver (legend best) | Last epoch | Last epoch at the top edge (≥ 0.56) | First < 0.5 | First < 0.1 | First < 0.02 |
| --- | --- | --- | --- | --- | --- |
| REF (9.9e-3) | 501 | 1 | 2 | 5 | 71 |
| TR-GN (4.5e-3) | 146 | 5 | 15 | 37 | 51 |
| LS-GN (6.9e-3) | 191 | 1 | 6 | 25 | 42 |
| L-BFGS (5.5e-3) | 5,002 | 6 | 30 | 217 | 895 |

So on Navier–Stokes the second-order solvers do stall where REF does not: TR-GN about 5
epochs at the top and 15 to fall below 0.5, L-BFGS 6 and 30, LS-GN 1 and 6, REF 1 and 2.
Panel A (loss) and C/D (oracle calls) are left for CP4.2's comparison. The roadmap's caps
for CP4.2 (REF 500, TR-GN 150, LS-GN 200, L-BFGS 5 × 10³) agree with the last epochs.

## The data: which file
The paper's footnote 8 names Li et al.'s Drive folder (`1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-`);
listed 2026-12-09 (gdown), its one ν = 1e-3 file is `NavierStokes_V1e-3_N5000_T50.zip`
(Drive id `1r3idxpsHa21ijhlu3QQ1hVuXcqnBTO7d`); it holds no N1200 file. Li et al.'s Table 4,
first column, is ν = 1e-3, T = 50, N = 1,000. So the paper used the N5000 file: settled from
the text, not a sign-off question. Which 200 samples it tested on is not stated; this
driver uses `fourier_3d.py`'s split on one file (train the first 1,000, test the last 200),
as CP4.3's loader does, and records it in `train_cfg.json`.

**Download, 2026-12-09:** refused by Drive ("Too many users have viewed or downloaded this
file recently", quota exceeded) to gdown and to plain HTTP (`drive.usercontent.google.com`,
`confirm=t`), so the zip was not fetched and has no hash here. The author already had the
file (the orchestrator, 2026-12-09): `ns_V1e-3_N5000_T50.mat`, symlinked into the main
checkout's `datasets/` (not copied).

| File | Bytes | SHA-256 | Format |
| --- | --- | --- | --- |
| `ns_V1e-3_N5000_T50.mat` | 3,849,343,632 | `78b8d9e83d767dc7050fb8145ee7e7f11e2d18d325bff9abc7f108ec3292ee78` | MATLAB 7.3 (HDF5; "Created on: Sun Sep 13 13:15:17 2020"): `a` (64, 64, 5000), `t` (50, 1), `u` (50, 64, 64, 5000) as h5py sees them (column-major: `u` `[5000, 64, 64, 50]`), float32, gzip |
| `ns_V1e-3_N1200_T50.mat` (CP4.3) | 983,040,192 | `8a2d4f1e8166db3e76495b0eaeb984253dbf33c1a077d47c333257ff36d1fa51` | MAT v5: `u` `[1200, 64, 64, 50]` float32 |

**The N1200 file is the split (checked 2026-12-09, h5py and scipy, every value):** its first
1,000 samples equal the N5000 file's first 1,000 and its last 200 the N5000 file's last 200,
bit for bit. So `fourier_3d.py`'s split of the N5000 file (train the first 1,000, test the
last 200) is the N1200 file read whole, and CP4.3's loader on it already gives the paper's
data. The check:

```python
u = h5py.File(n5000)['u']                      # [T, S, S, N] as h5py sees MATLAB's
n12 = scipy.io.loadmat(n1200)['u']             # [1200, S, S, T]
np.array_equal(u[..., :1000].transpose(3, 2, 1, 0), n12[:1000])   # True
np.array_equal(u[..., -200:].transpose(3, 2, 1, 0), n12[-200:])   # True
```

**The conversion (sign-off question 2): not needed.** The MAT version is checked (v7.3,
which neither `scipy.io.loadmat` nor `MatFileReader` reads), but the N1200 file, MAT v5, holds
exactly the 1,200 samples the split uses, so both drivers read it unchanged and no `.npz`,
HDF5 path or conversion script is needed. Recommendation: use the N1200 file, its hash and
the equality above recorded; no conversion.

## Two things `fourier_3d.py` cannot do through `TorchModel` as written
Found from PETScML's source at `a253a8bf` (`torch/model.py`, `torch/function.py`) and
checked in plain PyTorch (2.15, CPU) on the Mac:
1. **Complex parameters.** `TorchFunction` flattens the parameters with
   `parameters_to_vector`: with `fourier_3d.py`'s `cfloat` weights beside real ones the
   vector is complex128 and counts a complex entry once (3,281,817 entries, not 6,558,537
   reals), which PETSc's real f64 vector cannot hold. The driver stores each spectral
   weight as its real view (`torch.view_as_real`, shape `[20, 20, 8, 8, 8, 2]`) and takes
   `torch.view_as_complex` in the forward: the same values and function, the count
   unchanged (`count_params` counts a complex entry as 2), and in f64 (PETSc's dtype)
   instead of `cfloat`. As burgers_fno.py's `weights_re`, `weights_im` (D9).
2. **The four unused `BatchNorm3d(20)` (sign-off question 1).** `TorchModel` hands every
   `named_parameters()` to the solver. A parameter the forward never uses has no gradient:
   `concretize_gradient` returns `None` for it and the flatten fails (`'NoneType' object has
   no attribute 'device'`), and the Gauss–Newton product's `torch.autograd.grad` raises
   ("appears to not have been used in the graph"). So the model PETScML trains cannot hold
   them. The driver builds `fourier_3d.py`'s `FNO3d` as written (6,558,537 asserted, the
   paper's count, the random draws in Li's order), then removes `bn0`–`bn3` (no random draw
   of theirs is lost: `BatchNorm3d` initialises to ones and zeros) and asserts 6,558,377
   trained, the count CP4.3 settled for our `FNO<5>` (6,558,537 − 4 · 2 · 20). CP4.2's
   roadmap note ("160 null directions") is then moot: a correction proposed in the PR.

Neither changes the function or the initial values the paper's model computes.

A third, in PETScML's REF path (found by the plan review, checked on the Mac at the lock's
jax 0.12.1 and torch 2.14.1): `petsc/tao/optax.py`'s torch branch converts with the legacy
DLPack capsule calls, `jdl.from_dlpack(tdl.to_dlpack(x))` and `tdl.from_dlpack(jdl.to_dlpack(x))`;
jax 0.12.1 refuses a capsule ("must have `__dlpack__`") and has no `to_dlpack`, so REF would
fail at its first step (Burgers never took the branch: its parameters are JAX). The driver's
`protocol_dlpack` points that module's `jdl` and `tdl` names at namespaces whose `to_dlpack`
is the identity, so each `from_dlpack` takes the tensor itself (DLPack's protocol form, the
same zero-copy exchange, f64 both ways). PETScML's code is not edited (sign-off question 3).

## Read first
`tools/petscml/burgers_fno.py` (the driver this mirrors), `test_burgers_fno.py`,
`vm_burgers_probe.sh`, `README.md`; PETScML `a253a8bf`: `torch/model.py`,
`torch/function.py`, `model.py`, `petsc/tao/optax.py`, `utils/loader.py`; `fourier_3d.py` at
`fd7b0ded5370` (sha256 `d780ef1a…aa27`, CP4.3); CP4.3's plan; the paper p. 13–15.

## Changes
- **`tools/petscml/navier_stokes_fno.py`** (new): Li's `SpectralConv3d` and `FNO3d` as in
  `fourier_3d.py` but for the two points above; `build_model(seed)` (built under
  `torch.manual_seed(seed)` in f32 on the CPU, as Li's script does, then cast to f64);
  `NavierStokesFNO`, the model PETScML trains: the normalised 10 input steps `[n, 64, 64,
  10]` in, repeated over the 40 output times inside the forward (`fourier_3d.py`'s
  `repeat`, done on the device instead of storing the 40× copy: 1,000 inputs are 13 GB in
  f64 repeated, 328 MB not), `FNO3d`, then the target normaliser's decode (buffers, not
  parameters), so eq. 6 and eq. 7 are on physical targets `[n, 64·64·40]` as
  `fourier_3d.py`'s loss; `UnitGaussianNormalizer` as `utilities3.py` (mean and unbiased
  std over samples, eps 1e-5); `load_navier_stokes(path)` (`scipy.io.loadmat`, the split
  above, f64); the solvers as `burgers_fno.py`'s: `ref` (Optax AdamW through PETScML's
  OPTAX wrapper on the torch parameters, batch 10, lr 1e-3 halved every 100 epochs, weight
  decay 1e-4), `tr-gn`, `ls-gn`, `l-bfgs` (`pasc.py`'s options, `--set` overrides); no
  `ls-h` (the paper: out of memory). The full-batch solvers see the 1,000 samples as
  `--chunk`-sized minibatches that PETScML's `Model` accumulates (`average=True`: the mean
  of equal-size chunks is the full-batch eq. 6), so memory, not the math, sets the chunk
  (default 50; recorded). `N_TRAIN` / `N_TEST` overridable (`--n-train`, `--n-test`) for
  the smoke only, recorded.
- In it, `protocol_dlpack` (above) and `evaluator`, which evaluates the monitor's
  parameters with `torch.func.functional_call`, leaving the model PETScML trains alone.
- **`tools/petscml/burgers_fno.py`** (shared parts reused, behaviour unchanged): `Monitor`
  takes a `flatten` (default `ravel_pytree`, today's), so torch parameters flatten without
  JAX; `build_ref` and `build_second_order` split at the model (`ref_run`,
  `second_order_run` take a built PETScML model), so the NS driver reuses the solver
  set-up, the trial log and the CG columns instead of copying them.
- **`tools/petscml/test_navier_stokes_fno.py`** (new), and `test_burgers_fno.py`
  unchanged (it shows the Burgers path unchanged).
- **`tools/petscml/vm_navier_stokes_probe.sh`** (new): the probe, as `vm_burgers_probe.sh`.
- **`tools/petscml/README.md`**: a Navier–Stokes section.
- Docs: this plan, the roadmap (the waiver, D6, the status line, CP4.1's line), progress.
- No change to the crate (`src/`, `examples/`, `tests/`), `pixi.toml` or `pixi.lock`.
  Conventions: none.

## Tests that prove it
`test_navier_stokes_fno.py`, CPU, the lock's versions (torch 2.14.1 from PyPI for macOS):
1. **The model is `fourier_3d.py`'s, bit for bit.** A verbatim copy of Li's two classes
   (`fd7b0ded5370`, in the test as the oracle) built at the same seed: every parameter
   equal bit for bit after the f64 cast (the spectral weights through `view_as_real`), the
   bn layers there; our f64 forward on a random `[2, 16, 16, 40, 10]` input against the
   oracle cast to f64 (`.double()`, its weights `cdouble`) to 1e-12 relative.
2. **The counts:** 6,558,537 for `FNO3d` as built (Li's `count_params` rule, complex as 2),
   6,558,377 for the trained model = 6,558,537 − 4 · 2 · 20, every trained parameter real
   f64 and used (a backward reaches each: no `None` gradient), so `TorchModel`'s gradient
   and product work: the GN product `J^T J v` of `_minibatch_hessian_mult_gn`'s steps on a
   tiny batch runs without the error above.
3. **The data:** a synthetic `u` `[N, S, S, 50]` with each value encoding its index, written
   as a v5 `.mat`: train the first 1,000, test the last 200 (small N and n in the test),
   inputs steps 0–9 encoded by the input normaliser, targets steps 10–49 physical; the
   normaliser against closed forms (`mean(0)`, `std(0, ddof=1)`, eps 1e-5); too few
   samples refused.
4. **The wrapper:** `NavierStokesFNO`'s output equals `y_normalizer.decode(FNO3d(repeat(a)))`
   computed by hand, `[n, 64·64·40]`; eq. 6 and eq. 7 against closed forms (as Burgers').
5. **The initialisation is the seed's:** equal hashes at one seed, different at another;
   the parameters' SHA-256 independent of the device (built on the CPU).
6. **The run layout:** `parse_args`, `run_name`, and a fake monitor run through
   `burgers_fno.Monitor` with the torch `flatten`: the columns, the epoch rows at REF's
   100 steps an epoch.
7. **REF's conversions:** optax.py's two expressions, as written, on a namespace patched by
   `protocol_dlpack`, round-trip f64 values; the legacy form refused. `evaluate` reads the
   given parameters and leaves the model's own unchanged; `--n-test 0` refused.
8. `test_burgers_fno.py`'s 34 tests pass unchanged (the refactor keeps Burgers' path).

## Checks
- `pytest tools/petscml/` in a throwaway `uv` environment (CPU; the lock's versions: jax
  0.12.1, flax 0.12.12, dm-haiku 0.0.17, optax 0.2.9, torch 2.14.1, numpy, scipy);
  `CARGO_TARGET_DIR=~/sciml-rs-target/cp4-1` for the `replication_plots` test.
- `ruff format --check` and `ruff check` (no new findings beyond `main`'s).
- `bash -n` on the probe script, and a dry run on a fake interpreter.
- **CPU smoke (the Mac, no PETSc):** the forward, eq. 6 and a few AdamW steps in plain
  PyTorch on 20 / 10 samples of the N1200 file (same layout as the N5000 file's), through
  `navier_stokes_fno.py --smoke` (no PETScML import), its loss falling; the full PETScML
  path runs only on the VM (PETSc's CUDA build is linux-aarch64).
- Constraint 1: no crate file changes (the diff); the Burgers driver's outputs unchanged
  (its tests, and the default draw's hash test).

**Results, 2026-12-09 (M2 Pro, CPU, f64):** pytest 50 passed (16 Navier–Stokes, 34
Burgers, `replication_plots` built with `CARGO_TARGET_DIR=~/sciml-rs-target/cp4-1`); ruff
format clean, `ruff check` no finding in the new files (`main`'s 18 elsewhere unchanged);
`bash -n` and a dry run of the probe on a fake interpreter and `nvidia-smi` (arguments, no
`--set` to REF, the memory line). The smoke, `navier_stokes_fno.py --smoke --data
datasets/ns_V1e-3_N1200_T50.mat --n-train 20 --n-test 10 --steps 5`: 6,558,377 trained
parameters (init sha256 `b55c4829…c59d` at seed 42), initial test metric 0.5824 (above Fig.
3's top edge of 0.56, as its clipped starts), after 5 AdamW steps 0.5810 (each step lower),
train-batch loss 0.304 → 0.276; 12–79 s a step at batch 10; peak RSS 8.4 GB. Run twice
(before and after the review's `evaluate` change): the same numbers.

## VM runs (pending the author's go, after CP1.2's queues)
Each in its own worktree, from a fresh login shell (no Spack), GPU 1 unless CP1.2 holds it:

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp4-1 origin/replication/cp4-1
cd ~/sciml-rs-wt/cp4-1
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
tmux new -d -s cp4-1 "CUDA_VISIBLE_DEVICES=1 STEPS=5 EPOCHS=1 bash tools/petscml/vm_navier_stokes_probe.sh datasets/ns_V1e-3_N1200_T50.mat runs 2>&1 | tee ~/sciml-rs/logs/cp4-1.log"
```

The VM needs `ns_V1e-3_N1200_T50.mat` in `~/sciml-rs/datasets/` (sha256 `8a2d4f1e…1fa51`;
copied from the Mac if absent, `scp` by the orchestrator). The probe prints each solver's peak
device memory from `nvidia-smi` (every 0.5 s: torch, JAX's Optax buffers and PETSc's vectors)
beside `costs.json`'s `peak_gpu_memory` (torch's allocator only). Expected: REF one epoch (100 steps); TR-GN, LS-GN, L-BFGS 5 steps each, full batch in
chunks of 50. Burgers' TR-GN step took 0.73 s at 10 steps and 2.8 s at 500 (CG's growth); NS
has 12× the parameters and 64·64·40 / 128 = 1,280× the grid per sample, so a GN product is
roughly 10³× Burgers': minutes per CG iteration is possible. The probe records seconds per
step, peak memory, CG iterations per step; the projection: per-step time ≈ (fixed part) +
(CG iterations) × (time per product), with CG iterations growing as in CP1.1's TR-GN
(10-step mean ×4–5 by step 500, C2), applied to CP4.2's caps. It decides CP4.2's queue and
whether 24 h caps bind. If one TR-GN step exceeds 30 min the probe is stopped and the chunk
or the product revisited.

### The probe, 2026-12-09 (b781dc6, GPU 1, 15:00–15:09; log and runs on the Mac in `~/Code/sciml-rs/runs/vm-cp4-1/`)

| Solver | Steps | s / step | First step | Oracle calls | Peak, torch (`costs.json`) | Peak, `nvidia-smi` | Test metric |
|---|---|---|---|---|---|---|---|
| REF (batch 10) | 100 (1 epoch) | 0.36 | 1.07 s | 3.03 | 24,014 MiB | 33,641 MiB | 0.2296 after epoch 1 |
| L-BFGS (chunk 50) | 5 | 37.7 (28.9–60.5) | 42.5 s | 40 (14, 4, 4, 5, 13) | 39,985 MiB | 53,093 MiB | 0.5661 → 0.5620 |
| TR-GN (chunk 50) | 0 | — | — | — | out of memory | 80,541 MiB | — |
| LS-GN (chunk 50) | 0 | — | — | — | out of memory | 80,609 MiB | — |

- **L-BFGS**: about 7.2 s an oracle call (a full-batch objective or gradient, 20 chunks).
  At 37.7 s a step, CP4.2's cap of 5,000 steps is about 52 h: over a 24 h cap.
- **REF**: 500 epochs at 0.36 s a step (100 steps an epoch) are about 5 h.
- **TR-GN and LS-GN**: `torch.OutOfMemoryError` in the first Gauss–Newton product, in
  `torch/model.py`'s `_minibatch_hessian_mult_gn`, at `Jv = autograd.grad(tu, u, …)` (asking
  for 7.81 GiB, `fc1`'s output at 50 samples, with 64.8 GiB allocated), then PETSc error 101;
  no `costs.json`. PETScML's `Model.hessian_mult` runs the chunks one after another, and each
  chunk's graph is freed by the product's last `autograd.grad`, which does not retain it. So
  the peak is one chunk's double backward, linear in `--chunk`. Measured on the Mac's CPU
  (the same ops, f64): 1.6 GiB a sample (1.59 GiB at 1 sample, 3.32 GiB at 2), so about
  80 GiB at 50. The fix is the existing `--chunk`, no code change: at 20, about 32 GiB plus
  about 3 GiB of data on the device. Rerun, TR-GN and LS-GN only, chunk 20, at the author's go:

```sh
cd ~/sciml-rs-wt/cp4-1 && git fetch origin && git checkout --detach origin/replication/cp4-1
tmux new -d -s cp4-1-gn "CUDA_VISIBLE_DEVICES=1 SOLVERS='tr-gn ls-gn' CHUNK=20 STEPS=5 bash tools/petscml/vm_navier_stokes_probe.sh datasets/ns_V1e-3_N1200_T50.mat runs 2>&1 | tee ~/sciml-rs/logs/cp4-1-gn.log"
```

  The run directories are named `…_chunk20_seed42_…`. A chunk of 20 changes only the order of
  the sum: the product is still the full-batch mean.

## Constraints and risks
- Constraint 1: the crate untouched; `burgers_fno.py`'s refactor moves code without
  changing it (its tests, the default-draw hash).
- Memory on the A100 (80 GB): f64, 6.6 M parameters; a chunk of 50 holds activations of
  50 · 20 · 64 · 64 · 46 · 8 B = 1.5 GB per tensor, several per layer and the double
  backward of the GN product: the probe measures it; `--chunk` lowers it.
- Time: see VM runs. The paper's own claim is the cost comparable in oracle calls.

## Pending runs
The probe ran on 2026-12-09: REF and L-BFGS are measured. TR-GN and LS-GN ran out of
memory at chunk 50. Their rerun at chunk 20 (above) waits for the author's go.

## Open questions
1. **The four unused batch norms in PETScML's model.** Recommendation: build Li's model as
   written (6,558,537 asserted), remove `bn0`–`bn3` before PETScML sees it (6,558,377
   trained, as our `FNO<5>`); `TorchModel` fails on unused parameters otherwise (checked).
   CP4.2's roadmap note on 160 null directions becomes "removed before training".
   Alternative: keep them by changing PETScML's `TorchModel` (`allow_unused`, zero
   gradients): a patch to their code, not recommended.
2. **The conversion.** Recommendation: none. The N5000 file is v7.3 (checked), but the N1200
   file (MAT v5) equals its first 1,000 and last 200 samples bit for bit, which is
   `fourier_3d.py`'s split, so both drivers read the N1200 file and record its hash and the
   equality. Alternatives: a one-off conversion of the N5000 file (it would write the same
   1,200 samples); an HDF5 reader in the crate (a new dependency).
3. **REF's DLPack calls.** Recommendation: `protocol_dlpack`, the driver re-pointing
   PETScML's `optax` module's `jdl` and `tdl` names (no edit to their code), recorded in
   `train_cfg.json`'s `model.changes`. Alternatives: pin an older JAX for the torch case (a
   second environment; jax 0.12.1 is D2's lock); patch PETScML's `optax.py` in the clone.

**Signed off 2026-12-09 (the author, through the orchestrator):** "Q1 remove the four unused BatchNorm3d before PETScML sees the model (6,558,377 trained, as CP4.3); Q2 no conversion, the N1200 file with its hash and the equality to N5000's split recorded; Q3 the driver's protocol_dlpack shim, PETScML's code not edited."

- Found in review, not this task's: the catalogue's `NavierStokesFiles::V1E3_N5000` names
  `NavierStokes_V1e-3_N5000_T50.mat` (CP4.3), while the author's file is
  `ns_V1e-3_N5000_T50.mat`. Nothing reads it now (the N1200 file is the data); a note for the
  PR, not a change here.
