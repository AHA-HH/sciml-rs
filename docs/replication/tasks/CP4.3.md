# CP4.3 Navier–Stokes in Rust: data and model

Started 2026-12-08 on `replication/cp4-3`. Roadmap: "CP4.3 Navier–Stokes in Rust: data and
model" (P4). Proposal: §10; §2.1 (the Navier–Stokes column), §7 (our side), §8 (P4's
software), R5.

**Needs waived (the author, 2026-12-08):** CP4.1 is not done. The author waived CP4.3's
*Needs: CP4.1* for the Rust code only: the loader, the model and the example. CP4.1's
download and hash, their driver `navier_stokes_fno.py` and the VM probe stay behind P2's
gate. Recorded in the roadmap line too.

## Goal
Load Li et al.'s ν = 1e-3 Navier–Stokes vorticity data as `fourier_3d.py` does, build its
space-time FNO as an `FNO<5>` configuration, and train it with AdamW at PETScML's setting in
a `train_navier_stokes` example.

## Acceptance (roadmap *Done when*, verbatim, and proposal §7)
Roadmap: "A loader for the Navier–Stokes `.mat` (`data/loaders/`, a catalogue entry),
normalised as `fourier_3d.py`; the space-time model as an `FNO<5>` configuration with its
parameter count tested against 6,558,537 (a gap is a sign-off question, not accepted
silently); a `train_navier_stokes` example with AdamW at their setting. *Done when:* loader
and parameter-count tests; a 2-epoch smoke run on the Mac; constraint 1 shown by the
bit-identity dumps."

Proposal §7: "a loader for the Navier–Stokes `.mat` (input 10 steps, output 40, at 64 × 64,
normalised as `fourier_3d.py`), the space-time model as `FNO<5>` with the parameter count
asserted at 6,558,537 (any gap a decision, not silently accepted), AdamW at their setting".
§2.1: 1,000 train, 200 test; REF AdamW, weight decay 1e-4, batch 10, lr 1e-3 halved every
100 epochs; loss the mean squared relative L² (eq. 6), metric the mean relative L².

## The source: `fourier_3d.py`, from its git history
neuraloperator's repository dropped the root scripts, and its rewritten history does not
hold them (its oldest tag, 0.1.0 of 2023-02-13, has no `fourier_3d.py`). Forks of the
original `zongyi-li/fourier_neural_operator` keep the old `master`. The file's last commit
there is `fd7b0ded5370861c43cc1e014ff70e0d047d6fe9` (2021-08-16, "padding", after
`d2152fd` "fix Adam, add padding, add position, use gelu"), read through
`gh api repos/etan2000/fourier_neural_operator/contents/fourier_3d.py?ref=fd7b0ded5370`
(sha256 of the file `d780ef1abea2fd12056c3a600287943c29cc145d946a299492afee0c9fc0aa27`).
The commit is the same in three forks (`etan2000`, `jwk0601219`, `dtphan`). This plan
follows that file, not only the proposal's one-line description.

What it does:
- **Data:** `u = read_field('u')`; train `u[:1000, :, :, :10]` → `u[:1000, :, :, 10:50]`,
  test `u[-200:, …]` the same (test from the **end** of the file); `sub = 1`, S = 64.
- **Normalisation:** `a_normalizer = UnitGaussianNormalizer(train_a)` (pointwise mean and
  unbiased std over the samples, eps 1e-5) encodes both input splits; `y_normalizer` on
  `train_u` encodes the train targets, and the loss decodes output and target before the
  relative L². Then `train_a.reshape(n, S, S, 1, 10).repeat([1, 1, 1, 40, 1])`: the 10 input
  steps are channels, constant along the 40 output times.
- **Model `FNO3d(8, 8, 8, 20)`:** grid channels (x, y, t), each `linspace(0, 1)`, appended
  after the 10 data channels; `fc0` Linear(13 → 20); pad 6 zeros at the end of the **time
  axis only** (`F.pad(x, [0, 6])`); 4 layers of `SpectralConv3d` (4 corner blocks of
  20 × 20 × 8 × 8 × 8 complex weights, `scale · rand`, no bias) plus `Conv3d(20, 20, 1)` with
  bias, GELU after all but the last; crop; `fc1` Linear(20 → 128), GELU, `fc2`
  Linear(128 → 1). It also builds `bn0`–`bn3 = BatchNorm3d(20)`, which `forward` never
  calls.
- **Parameter count** (`utilities3.count_params`, complex as 2): fc0 280 + spectral
  4 · 4 · 20 · 20 · 512 · 2 = 6,553,600 + w 4 · 420 = 1,680 + **bn 4 · 40 = 160** + fc1
  2,688 + fc2 129 = **6,558,537**: the published count includes the four unused batch norms.

## Data: which file
The author has `ns_V1e-3_N1200_T50.mat` (sha256
`8a2d4f1e8166db3e76495b0eaeb984253dbf33c1a077d47c333257ff36d1fa51`, 983,040,192 bytes,
MATLAB 5.0): one field `u`, `[1200, 64, 64, 50]`, single. The proposal names
`NavierStokes_V1e-3_N5000_T50.mat` (fields `a`, `u` `[5000, 64, 64, 50]`, `t`). Which file
PETScML used is open, and because the test set is the file's last 200 samples, the two
files give different test sets (and the same train set only if the first 1,000 samples
agree, which nobody has checked). The loader reads only `u`, as `fourier_3d.py`, so it takes
either file's layout (but see open question 2: the N5000 file is likely MAT v7.3, which our
reader does not read); the catalogue names both; the data config records the file name, so a run says
which test set it scored. **Tests and the smoke run use the N1200 file** (the one on the
Mac); CP4.1 downloads the N5000 file and records its hash.

## Read first
`src/neural_operators/data/loaders/{burgers,darcy,common}.rs`, `data/catalogue.rs`,
`data/io/readers/mat.rs`, `data/transforms/normalizers.rs`; `models/fno/mod.rs`
(`domain_padding`, `pads`, `crop_ranges`); CONVENTIONS §2, §3, §10, §11;
`examples/train/{burgers,darcy,common}.rs`; `tests/fno_bit_identity.rs`.

## Changes
- **`data/loaders/navier_stokes.rs`** (new): `NavierStokesConfig` (a Burn `Config`: `base:
  DatasetConfig`, `file: String`, `t_in` 10, `t_out` 40) and
  `load_navier_stokes::<T>(path, &config) -> (train, test, Normalizers)`: reads `u`
  `[N, S, S, T]`, train the first `n_train`, test the last `n_test`; x = steps
  `..t_in`, y = steps `t_in..t_in + t_out`; `Normalizers { x, y }` fitted on the train
  splits (the existing `UnitGaussianNormalizer`, as `fourier_3d.py`'s); inputs encoded and
  repeated to `[n, S, S, t_out, t_in]` straight into `T` (no f64 copy of the 40× array),
  targets `[n, S, S, t_out]` physical (CONVENTIONS §10: decoding the prediction equals
  `fourier_3d.py`'s encode-then-decode of the target). Split into a reader part and
  `navier_stokes_from_field` so it tests without the file.
- **`data/catalogue.rs`:** `NavierStokesFiles { V1E3_N1200, V1E3_N5000 }`.
- **`data/loaders/mod.rs`:** the module.
- **`examples/train/navier_stokes.rs`** (new, `train_navier_stokes` in `Cargo.toml`): the
  `fourier_3d.py` model as literals, `OPTIMIZER=adamw` (the default asked for explicitly:
  `common::training_config` defaults to Adam, which this example does not allow) or
  `gauss-newton` (for CP4.4), batch 10, lr 1e-3, weight decay 1e-4, halving every
  `EPOCHS / 5` (100 at 500), `TrainLoss::SquaredRelL2` (eq. 6); `NS_FILE` (default the
  N1200 file), `N_TRAIN` / `N_TEST` (defaults 1,000 / 200) for the Mac smoke run; the shared
  `common` module as the other trainers (unchanged).
- **The model as an `FNOConfig`, no new option:** `modes [8, 8, 8]`, `hidden_channels 20`,
  `data_channels 10`, `n_layers 4`, GELU, `domain_padding [0, 0, 0.075]` (3 zeros at both
  ends of time, 46 in all, as Li's 6 at the end). Every layer is circular-shift-equivariant
  on the padded grid, so symmetric padding with a centre crop computes the same function as
  end padding with a front crop (CONVENTIONS §3, tested by
  `symmetric_padding_with_centre_crop_matches_end_padding`). CONVENTIONS §3's `padding`
  pads every axis, so it cannot express Li's time-only padding.
- **Grid channel order:** ours is `[data, t, y, x]` (CONVENTIONS §2), Li's `[data, x, y, t]`:
  a permutation of `fc0`'s three grid rows, the same function class and, with `fc0`'s iid
  initialisation, the same distribution at initialisation. No change.
- **No change** to `models/`, `training/` (CM1.7h's lane), `tools/petscml/` (CP2.5's), or
  `examples/train/common.rs`. Conventions: none.

## Tests that prove it
1. `navier_stokes` loader unit tests (synthetic `u` with the value encoding its index):
   splits are the first `n_train` and last `n_test` samples, x the first `t_in` steps and y
   the next `t_out`; inputs `[n, S, S, t_out, t_in]`, equal to the x normaliser's encoding
   at every output time (repeat exact); targets physical, equal to the field; normalisers
   equal `UnitGaussianNormalizer::fit` on the train slices; errors for `n_train < 2`, too
   few samples, too few steps, a field that is not rank 4, a missing file.
2. `#[ignore]`d `reads_the_n1200_file` (needs `datasets/ns_V1e-3_N1200_T50.mat`):
   shapes, and values against scipy's (`scipy.io.loadmat`, f64): `u[0, 0, 0, :3]`,
   `u[-1, 5, 7, 49]` (test sample 199, target step 39), and the fitted normalisers at one
   point against NumPy's `mean(0)` and `std(0, ddof=1)` to 1e-12 relative.
3. `tests/navier_stokes_fno.rs`: the configuration's `num_params()` is 6,558,377, asserted
   as 6,558,537 − 4 · 2 · 20 (the unused batch norms), as signed off (question 1); a
   forward on `[1, 16, 16, 40, 10]` gives `[1, 16, 16, 40, 1]` (16 × 16 to keep the test cheap; time, the padded axis, at its 40) (the padding crops back).
4. Constraint 1: `tests/fno_bit_identity.rs` on a `main` worktree and on the branch, each
   with its own target dir, the dumps `cmp`'d.

## Checks
`/verify` with `CARGO_TARGET_DIR=~/sciml-rs-target/cp4-3` (the `main` side in
`~/sciml-rs-target/cp4-3-main`); the ignored file test run locally; the smoke run:
`N_TRAIN=100 N_TEST=20 EPOCHS=5 OPTIMIZER=adamw cargo run --release --example
train_navier_stokes` (Flex). Five epochs, not two: `common::training_config` requires
AdamW's epochs to be a multiple of 5 (it halves the rate every `EPOCHS / 5`), and 5 covers
the roadmap's 2 with the schedule's first halvings in it.

**Smoke run, 2026-12-08 (M2 Pro, 16 GB).** On Metal (`--features metal`) the first epoch
failed: macOS's GPU watchdog killed a command buffer ("Impacting Interactivity",
`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`) at 10 GB peak memory, so nothing
trained; the empty run directory was removed. On Flex the same command passed:
5 epochs in 4,737 s of training (4,909 s with the release build already done; 678–1,337 s
an epoch), peak memory 12.5 GB; test relative L² 0.5654, 0.5600, 0.5534, 0.5484, 0.5454
(train 0.5567 → 0.5379), the rate halved every epoch (1e-3 → 6.25e-5); run
`runs/navier_stokes_fno_1796750897` (local, git-ignored). The Metal failure is a property of
the desktop GPU's watchdog on these 64³·40 batches, not of the code; CP4.4's runs are on the
VM.

## VM runs
None (Mac only). The full 1,000 / 200 run is CP4.4's: the 40× repeated inputs are
1000 · 64 · 64 · 40 · 10 · 4 B = 6.6 GB on the device, too much beside a host copy on the
16 GB Mac, so the Mac smoke trains on 100 / 20.

## Constraints and risks
- Constraint 1 (every existing output bit for bit): no existing code path changes (a new
  module, new catalogue constants, a new example and a new test file); shown by the dumps.
- Memory: the loader holds `u` in f64 (2 GB for the N1200 file) while slicing; the repeated
  inputs are built in `T`.
- The parameter count differs by the unused batch norms (sign-off question 1).

## Pending runs
None. The smoke run and the bit-identity dumps are done (Checks; the four dumps of
`fno_bit_identity` `cmp` equal, `main` 1e9afd4 against this branch).

## Open questions
1. **The parameter count (roadmap: a gap is a sign-off question).** Our `FNO<5>` has
   6,558,377 parameters, 160 fewer than 6,558,537: exactly `fourier_3d.py`'s four
   `BatchNorm3d(20)` (weight and bias, 40 each), built and counted but never used in
   `forward`. Recommendation: accept; the test asserts 6,558,377 and states it as
   6,558,537 − 160. Alternative: add four unused 40-parameter tensors to match the count
   (a new model option for dead parameters; not recommended).
   **Signed off 2026-12-08 (the author, through the orchestrator):** "Q1 accepted as
   recommended: the test asserts 6,558,377, written as 6,558,537 - 4*2*20 (fourier_3d.py's
   four BatchNorm3d(20), built and counted but never called)." With it: on PETScML's side
   the PyTorch model keeps those 160 parameters with zero gradient, so its Gauss–Newton
   matrix has 160 null directions there (damping or the trust region handles them): a note
   in CP4.2's roadmap line.
2. **The N5000 file's format (found in review, 2026-12-08).** `MatFileReader` (`matfile`
   0.5) reads MAT v5 files only. The N5000 file's `u` is 5000 · 64 · 64 · 50 · 4 B = 4.1 GB,
   above the 2 GB per-variable limit of MAT v5/v7, so it is almost certainly v7.3 (HDF5),
   which Li et al.'s `MatReader` reads with `h5py` (axes reversed). Unverified: the file is
   not on the Mac. The layout code (`navier_stokes_from_field`) takes either file once `u`
   is read as `[N, 64, 64, 50]`. Recommendation: CP4.1, which downloads the file, checks its
   format; if v7.3, a follow-up adds an HDF5 path to `MatFileReader` (a new dependency, the
   `hdf5` crate and the system libhdf5, so a sign-off question then), or CP4.1 converts the
   file once to `.npz` with `tools/petscml/`. Nothing in CP4.3 waits for it.
