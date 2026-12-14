# CM2.0a The 2.0.0 → main review

Started 2026-12-14 on `operators/cm2-0a`. Roadmap: "CM2.0a The 2.0.0 → main review" (added
by this task, with CM2.0, the author's decision of 2026-12-11). Proposal: §10; §1.4, §2; D1.

## Goal

Read every change from `neuraloperator` 2.0.0 to main at `a6648ee` in the modules the crate
matches, classify each, record it in the feature matrix, and split the rest of the re-pin
(CM2.0) into tasks.

## Acceptance (from the author's brief of 2026-12-11)

- "classify each change (changes an output we match / new option / new item / internal /
  not planned), add a 'main' column or appendix to docs/operators/feature-matrix.md, and
  split the rest of CM2.0 into tasks (CM2.0b, ...) in the roadmap. Docs only; no code, no
  fixtures regenerated. Done when: the review in docs/operators/tasks/CM2.0a.md, the matrix
  updated, the split written."
- Constraint 1 (proposal §1.4): every existing FNO output stays bit for bit identical. Docs
  only, so this holds trivially.

## Read first

- `git diff 2.0.0 a6648ee -- neuralop/` (the same diff as `gh api
  repos/neuraloperator/neuraloperator/compare/2.0.0...a6648ee`, read from a clone so it can
  be read module by module): 70 commits in the range (38 touch `neuralop/`), 63 files, +4,369 −485. 2.0.0 is
  `b307030d9b7ee530823d6a05bddb8238ba22a743`, main is
  `a6648eeeb60fe0837f2d7d021517a945a159a0c8` (2026-10-17, "Conditioning Refactored (#739)").
  No release since 2.0.0: main's `neuralop/__init__.py` still says `__version__ = "2.0.0"`.
- `docs/operators/feature-matrix.md` (the rows), `tools/parity/generate*.py` (which fixtures
  each change can reach).

## Changes

Docs only: this file, `feature-matrix.md` (an appendix for main, the header), `roadmap.md`
(CM2.0, its split, D1 amended, four tasks for main's new items), `progress.md`.

## Tests that prove it

None (docs). Three facts were checked by running code, on the Mac, in `tools/parity`'s
environment (torch 2.9.0, CPU):
1. main's Hermitian inverse (`ifftn` over the leading axes, the imaginary parts of the 0th
   and Nyquist bins zeroed, `irfft` on the last) against 2.0.0's `irfftn`, `norm="forward"`:
   **bit for bit** in f32 and f64, 1D (n 8 and 9), 2D (odd and even extents, odd and even last
   axis) and 3D, when the output keeps the input's extents. In 1D main's `ifftn(…, s=[],
   dim=[])` is the identity (checked). **Not** when the output is resized: main zeroes the
   imaginary part of `out_fft[..., -1]`, the last *stored* bin, whenever the *output's* last
   extent is even; that bin is the Nyquist bin only if the output keeps the input's last
   extent. Upsampled with the kept modes filling the last axis, main zeroes an ordinary bin:
   relative max difference 0.50 on random spectra (`(2, 3, 8, 6, 3)` to `(16, 6, 8)`), and
   0.437 on `fno3d_scaling`'s layer 0 (`n_modes=(4, 4, 4)` on `(8, 6, 5)`, scaling
   `[2, 1, 1.5]`; measured by the plan review on 2.0.0's layer with main's inverse swapped in).
   `fno1d_scaling` and `fno2d_scaling` are unaffected (their last modes do not fill the axis).
   This reads as a bug in main (#702 means the Nyquist bin).
2. main's lifting at `lifting_channel_ratio=0`: torch's forward fails (`Given groups=1,
   expected weight to be at least 1 at dimension 0, but got weight of size [0, 2, 1]`).
3. The rest is read from the source.

## Checks

None to run beyond the diff itself (no code). `/verify` on a docs-only branch: the changes
job skips CI's three jobs.

## VM runs

None.

## Constraints and risks

Constraint 1 binds the tasks this split creates, not this one. The risk this review guards
against is a parity test that passes on 2.0.0 fixtures and no longer describes main; each
change below names the fixtures it can reach.

## The review

Classes: **output** (changes an output we match), **option** (a new option, its default
2.0.0's behaviour), **item** (a new public item), **internal** (no output we match changes:
docs, dead code, refactors, warnings), **not planned** (outside proposal §1.2, or an item the
matrix already has as not planned).

### Summary

On the paths the crate matches, main's defaults give 2.0.0's outputs, with five exceptions:
the spectral layer on odd grid extents (a fix), the spectral layer on a resized output whose
kept modes fill the last axis (`enforce_hermitian_symmetry`'s default zeroes an ordinary bin
there, fact 1), `ICLoss`'s target (the label in place of the input, and every channel), the GaLore projector (it now refreshes,
warm-started, with a sweep cap), and the linear lifting (`lifting_channel_ratio=0`, removed).
Every other new FNO option defaults to 2.0.0's behaviour. On outputs of the input's extents
the Hermitian default is bit for bit 2.0.0's on the CPU: a workaround for cuFFT's `irfftn`.
Existing fixtures that change at main: `spectral_conv2d_odd_extent` and `fno3d_scaling`;
`generate_galore.py`'s would, but they are frozen at 2.0.0 (the author's decision B, below);
CM2.0b lists them all.

### `layers/spectral_convolution.py` (#688, #702, #739, cleaning #689)

| Change | Class | Effect on the crate |
| --- | --- | --- |
| After the contraction, `ifftshift` in place of `fftshift` over the leading axes (#688). For an even extent the two are the same; for an odd one `fftshift∘fftshift` moves every bin one place, `ifftshift∘fftshift` is the identity. | output (a fix) | 2.0.0's outputs on an odd grid extent on a non-last axis were shifted by one bin: the matrix's "not representable" limit of CM1.2. Main's should equal the crate's corner layout, which is already the unshifted one: the limit is expected to go. The existing fixture `spectral_conv2d_odd_extent` (`(2, 3, 23, 21)`, `generate.py`) changes at main, and its test `odd_extent_is_not_representable` (`tests/parity_spectral_conv.rs`, asserting an error above D3) is expected to fail against it, to become a parity test (CM2.0c). Fixtures on even extents are unchanged by this. **Not** CM1.9b3's limit (an odd centred count under a larger `max_n_modes`): the weight and mode slicing are unchanged at main, so that limit stays. |
| `enforce_hermitian_symmetry=True` (default; #702): the inverse as `ifftn` on the leading axes, the imaginary parts of the 0th and (even n) Nyquist bins zeroed, then `irfft`; `False` is 2.0.0's `irfftn`. | output (resized outputs) | Bit for bit on the CPU when the output keeps the input's extents (the c2r transform drops those imaginary parts anyway). On a resized output with the kept modes filling the last axis, main zeroes the imaginary part of an ordinary bin (fact 1): `fno3d_scaling` changes (0.437). The crate's inverse matches 2.0.0's, i.e. main's `enforce_hermitian_symmetry=False`. Question 6. CM2.0c. The cuda precision fixtures (`generate_precision.py`) go through this path too, and may change in their last digits. |
| `ConditionalSpectralConv` (#739): the kept modes multiplied by a per-mode factor, a `ChannelMLP` of the conditioning embedding and a power or sinusoidal embedding of the mode index (`real`, `complex`, `polar`), through a new hook `_modulate_modes` (the identity in `SpectralConv`). | item | New row. `SpectralConv`'s output is unchanged (the hook returns its input). CM2.9. |
| `rank` default 0.5 → 1.0 | internal for us | The FNO always passes its own `rank` (default 1.0), and every factorised fixture passes `rank` explicitly (`generate_factorized.py`). |
| The dense weight always through `FactorizedTensor.new` (the `factorization is None` branch was dead: 2.0.0 had already set `"Dense"`); `forward` split into `_forward_impl`; docstrings. | internal | None. |

### `layers/fno_block.py` (#715, #722, #739)

| Change | Class | Effect on the crate |
| --- | --- | --- |
| `conv_bias_kernel=1` (#722): with `fno_skip="linear"`, a kernel above 1 makes the skip an `nn.Conv{1,2,3}d(k, padding="same", bias=False)` (1D–3D; above 3D `NotImplementedError`; with another skip a kernel ≠ 1 is a `ValueError`). 1 is 2.0.0's linear skip, built by the same call. | option | New option on the `FNOBlocks` and `FNO` rows. CM2.0d. torch's `"same"` puts the extra cell of an even kernel on the high side: the parity fixture needs an even kernel. |
| `norm_groups=1` (#715): `nn.GroupNorm(num_groups=norm_groups, …)`; 1 is 2.0.0's. | option | New option (`NormKind`'s group norm has one group today). CM2.0d. |
| `enforce_hermitian_symmetry` passed to a `SpectralConv` (or subclass) `conv_module` | option | As the spectral layer. |
| `ConditionalFNOBlocks` (#739): `ConditionalSpectralConv` (mode modulation) and FiLM after each norm site, `x · (1 + scale) + shift`, one `nn.Linear(embedding, 2C)` per site; hooks `_apply_conv` and `_condition` (identities in `FNOBlocks`). | item | New row. CM2.9. |
| `SubModule.forward(x, **kwargs)`; docstrings | internal | None. |

### `models/fno.py` (#739, #722, #715, cleaning 14c0f73)

| Change | Class | Effect on the crate |
| --- | --- | --- |
| The lifting is always a two-layer `ChannelMLP` with `lifting_channels` hidden channels: 2.0.0's branch for `lifting_channels == 0` (a linear lifting) is removed as "unreachable", but `lifting_channel_ratio=0` reaches it: at main that ratio builds a 0-channel layer and the forward fails (fact 2). | output (an option removed) | The crate keeps 2.0.0's linear lifting (`lifting_channel_ratio` 0). Two fixtures use it, `fno_lift_project2d_linear` and `fno1d_group_skips` (`generate.py`): main cannot produce them (question 3). |
| `norm_groups`, `conv_bias_kernel`, `enforce_hermitian_symmetry` passed through | option | As the blocks. |
| `block_factory=FNOBlocks` (a hook for `ConditionalFNO`); `forward` split into `_forward_impl` | internal | None. |
| `ConditionalFNO` (#739, registry name `ConditionalFNO`): `forward(x, output_shape, *, condition_embedding)` | item | New row. CM2.9. |
| `TFNO` | internal | Unchanged (inherits the above). |

### `models/base_model.py`, `models/__init__.py`, `neuralop/__init__.py`

`get_model` drops zencfg's `_config_name`; a version warning prints the right version; a
stray `print` removed: **internal**. `RNO` exported from `neuralop`, `ConditionalFNO`, `RNO`,
`OTNO` from `neuralop.models`: **item** (rows below).

### `layers/skip_connections.py`, `layers/embeddings.py`, `layers/legacy_spectral_convolution.py`

Docstrings (`Flattened1dConv`'s), a removed `print("SEPARABLE")` and a no-op `else`:
**internal**. `channel_mlp.py`, `normalization_layers.py`, `padding.py`, `resample.py`,
`fourier_continuation.py`: unchanged.

### `layers/complex.py`

`cselu` (SELU on each part), for RNO's complex case: **item**, with `complex_data` (CM2.8,
optional).

### `losses/` (#683, b48b6e5)

| Change | Class | Effect on the crate |
| --- | --- | --- |
| `ICLoss.__call__(y_pred, y)`: `loss(y_pred[:, :, 0], y[:, :, 0])`, every channel at the first time, against the second argument, now named `y`; 2.0.0's was `__call__(y_pred, x)`, `loss(y_pred[:, 0, 0, :], x[:, 0, 0, :])`, the first channel. Both take any number of trailing spatial axes. | output (the target, and more than one channel) | The target changes. The `Trainer` calls `training_loss(out, **sample)`, which binds by keyword: 2.0.0's `x` is the input, main's `y` the label, so through the `Trainer` the loss changes even with one channel (the other key goes to `**kwargs`, ignored with a warning). Unchanged only for a positional call with one channel, which is the fixture's `ICLoss()(u, x)` (`ic`, `(2, 1, …)`), so the fixture is unchanged. The crate's `equation_losses::ic_loss(y_pred, x)` (`Tensor<4>`, the first channel; its doc, `equation_losses.rs:82–84`, says "against the input") is 2.0.0's; under question 2 (a) it changes meaning: CM2.0f makes the second argument the label, takes every channel, and rewrites that doc. The crate's one spatial axis is a gap it already had against 2.0.0, not a change of main's. Question 2. CM2.0f. |
| `FourierDiff`'s `use_fc` case-insensitive, an unknown string a `ValueError` (2.0.0 ignored it silently) | internal for us | The crate's `fc` is an enum: nothing to match. |
| `data_losses.py`, `differentiation.py`'s other changes | internal | Docstrings only. |

### `training/` (#730)

| Change | Class | Effect on the crate |
| --- | --- | --- |
| `tensor_galore_projector.py` removed; `AdamW` builds `tensorgrad.TensorGRaDProjector`, the same class renamed with three changes: (1) `project` recomputes the factors when `proj_tensor is None **or** iter % update_proj_gap == 0` (2.0.0: `and`, so once, and only at a multiple of the gap); (2) `tucker` gets `n_iter_max=tucker_n_iter_max` (10; 2.0.0 left tensorly's default, 100); (3) `warm_restart` takes effect (2.0.0 had the same branch but never reached it, its factors computed once): it starts the next HOOI from `(core, factors)` of the previous factors, and `AdamW`'s default is `warm_restart=True`. | output | GaLore's default schedule at main is the crate's opt-in `TensorGaLoreConfig::refresh` (CM3.6c), plus a warm start the crate does not offer and a cap of 10 sweeps (the crate's HOOI allows 100). The first `project` at an `iter` not a multiple of the gap now computes factors (the crate panics, as 2.0.0 would never compute them). Fixtures: `generate_adamw.py` (5 steps, `STEPS`, under a gap of 50, so no refresh; gradients built so the HOOI stops well inside tolerance) is expected unchanged, to be confirmed by CM2.0b. `generate_galore.py` changes: it imports `neuralop.training.tensor_galore_projector` (line 23), which main deletes, so it would need rebasing on `TensorGRaDProjector` (its `CdoubleProjector` too) to run at main; under the author's decision B it is not run at main. `generate_adamw.py` imports its helper `structured` (`from generate_galore import structured`, line 34), so as it stands it cannot run at main either: CM2.0b moves `structured` out of `generate_galore.py` (into `fixtures.py`) so that `generate_adamw.py` reruns at main; and its `low2 = p.project(grad2, gap)` (line 75) at `iter == gap` makes main recompute the factors from `grad2`, so `low2` and the stored factors change, and the first factors come from a HOOI of at most 10 sweeps. `tests/parity_galore_common/mod.rs` (lines 103–104) compares the crate's `low2` without refresh against it, so it would fail against main's fixture. By the author's decision B (2026-12-14) these fixtures stay frozen at 2.0.0, the external reference for the crate's 2.0.0 default (question 1 (a)), and main's refresh gets new fixtures in CM2.0e; the test is then unchanged. Question 1. CM2.0e. |
| `TensorGRaD` (an AdamW with a low-rank and a sparse residual branch per parameter group), `UnstructuredSparseProjector`, `fno_tensorgrad_param_groups` | item | New rows. CM3.8. |
| `trainer.py`, `data_processors.py` | internal | Docstrings only. |
| `incremental.py`, `patching.py`, `training_state.py`, `torch_setup.py` | – | Unchanged. |

### `data/`

| Change | Class | Effect on the crate |
| --- | --- | --- |
| `PTDataset(dtype=None)` keeps the saved dtype (2.0.0 cast `x` to f32: main's default differs from 2.0.0's); `DarcyDataset(dtype=torch.float32)` keeps the cast (its fields are saved as bool) | option, its default changed (not matched) | The crate reads `.mat` and `.npz` (the `PTDataset` row: missing, with the first operator that needs it). Darcy unchanged. |
| `OTDataModule`, `CarOTDataset`, `load_saved_ot`, `CFDDataProcessor`, a bundled 1.8 MB `.pt` | item | With OTNO (CM3.7). |
| `download_from_zenodo_record` returns on an empty file list; `test_resolutions` typed; `car_cfd_dataset.py` a docstring | internal | None. |

### Modules of items the crate does not have yet

| Module | Change | Class | Task |
| --- | --- | --- | --- |
| `models/uno.py` | `norm_groups`, `enforce_hermitian_symmetry`; its `integral_operator` now reaches `FNOBlocks` (`conv_module=`; 2.0.0 ignored it and always used `SpectralConv`); prints removed | option, and a fix | CM2.2 ports main's |
| `layers/local_no_block.py`, `models/local_no.py` | `norm_groups`, `enforce_hermitian_symmetry`; two `NotImplementedError`s now raised (2.0.0 built them without `raise`) | option, internal | CM2.3 |
| `models/codano.py`, `layers/coda_layer.py` | `enforce_hermitian_symmetry` through `layer_kwargs`; conditions reordered so `None` is tested first | option, internal | CM3.5 |
| `models/fnogno.py`, `models/gino.py`, `layers/gno_block.py`, `layers/integral_transform.py`, `layers/neighbor_search.py` | `fno_norm_groups`, `fno_enforce_hermitian_symmetry`; a `print` now a warning; a dead squeeze removed; docstrings | option, internal | CM3.3, CM3.4 |
| `layers/spectral_projection.py` | docstring only | internal | CM2.7 |
| `models/sfno.py`, `layers/spherical_convolution.py`, `layers/discrete_continuous_convolution.py` | a docstring reference, a `print`, a doubled assignment | internal | CM3.1–CM3.2, CM2.3 |
| `models/uqno.py` | one line, a docstring | internal | CM2.6 |
| `utils.py` | docstring | internal | – |

### New items at main

| Item | Source | What | Task |
| --- | --- | --- | --- |
| `ConditionalFNO`, `ConditionalFNOBlocks`, `ConditionalSpectralConv` | `models/fno.py`, `layers/fno_block.py`, `layers/spectral_convolution.py` | Parameter conditioning by FiLM and per-mode spectral modulation, the embedding computed by the caller | CM2.9 |
| `RNO`, `RNOBlock`, `RNOCell` | `models/rno.py`, `layers/rno_block.py` | A GRU whose matrix products are FNO blocks, SELU candidate state | CM2.10 |
| `OTNO`, its datasets | `models/otno.py`, `data/datasets/{ot_datamodule,car_ot_dataset}.py` | An FNO on an optimal-transport latent grid; Sinkhorn by POT, meshes by open3d | CM3.7 |
| `TensorGRaD`, `UnstructuredSparseProjector`, `fno_tensorgrad_param_groups` | `training/tensorgrad.py` | Low-rank plus sparse gradient compression | CM3.8 |
| `cselu` | `layers/complex.py` | Complex SELU | CM2.8 (optional) |

### The orchestrator's list, checked

Confirmed: `enforce_hermitian_symmetry` (default True), conditioning (#739), `conv_bias_kernel`,
`norm_groups`, the `ICLoss` fix (#683), GaLore through TensorGRaD's projector with
`tensor_galore_projector.py` removed (#730), `PTDataset`'s dtype, RNO, OTNO, TensorGRaD as new
items. Corrected: the `ifftshift` fix concerns odd *grid extents* on a non-last axis (CM1.2's
limit), not odd centred counts (CM1.9b3's limit stays); the Hermitian default changes
outputs only when the output is resized (fact 1), and no other FNO default changes; `data_losses.py`,
`trainer.py` and `data_processors.py` changed only in docstrings; `differentiation.py` only
in `use_fc`'s validation. Added: the projector also gained a sweep cap and a warm start
(on by `AdamW`'s default); the linear lifting is gone; UNO's `integral_operator` now takes
effect.

## The split (written in the roadmap)

- CM2.0b Fixtures at main (Python and fixtures only): `tools/parity` on `a6648ee`, every CPU
  generator rerun, a per-fixture report.
- CM2.0c The spectral layer at main: odd grid extents, and the Hermitian zeroing on resized
  outputs (question 6).
- CM2.0d The FNO block options of main: `conv_bias_kernel`, `norm_groups`.
- CM2.0e GaLore at main: refresh, warm start, sweep cap.
- CM2.0f `ICLoss` at main.
- CM2.0g The re-pin's close: the matrix and its appendix regenerated at main, the
  proposal's correction, `tools/parity/README.md`.
- Main's new items, each its own task outside the re-pin: CM2.9 ConditionalFNO, CM2.10 RNO,
  CM3.7 OTNO, CM3.8 TensorGRaD.

## Pending runs

None.

## Decisions

- **The neuralop preset: the author's decision of 2026-12-14, option (a).**
  `FNOConfig::with_neuralop_defaults` follows the new pin's (main at `a6648ee`) default FNO.
  CM1.8's training-parity result stands as a 2.0.0 result. The crate's own FNO (Li et al.'s
  architecture, linear lifting) is unchanged. Amended by the author's decision A2 (2026-12-14,
  below): no exception to constraint 1. This review's findings for the preset: main's default
  FNO differs from 2.0.0's in two cases, (1) an odd grid extent on a non-last axis (#688: main
  drops 2.0.0's one-bin shift, which the crate never had, so the crate already gives main's
  output there; CM2.0c confirms it), and (2) a resized output whose kept modes fill the last
  axis, where main's Hermitian default zeroes an ordinary bin (fact 1) and the crate keeps its
  inverse (question 6 (b): main's `enforce_hermitian_symmetry=False`, no such option in the
  crate). Every other new option defaults to 2.0.0's behaviour.
- **A2: no exception to constraint 1 for the preset** (the author, 2026-12-14). The preset
  follows main, and after answer 6 (b) and the new options' defaults it changes no output
  today. If a later CM2.0 task finds a preset output that would change, it asks the author
  then.
- **B: `generate_galore.py`'s fixtures frozen at 2.0.0** (the author, 2026-12-14), on the
  2.0.0-only list beside `fno_lift_project2d_linear` and `fno1d_group_skips` (the generator not
  run at main), so the crate's 2.0.0 no-refresh default (question 1 (a)) keeps an external
  reference. Main's refresh gets its own new fixtures in CM2.0e.
- **Questions 1–6: the author's answers of 2026-12-14** (signed off 2026-12-14, as given):
  1. (a) Main's GaLore behaviour (refresh every `update_proj_gap`, warm start, at most 10
     sweeps) as option values; the defaults stay 2.0.0's, every saved config unchanged.
  2. (a) `ic_loss` follows main (every channel, against the label, any spatial rank).
  3. (a) `fno_lift_project2d_linear` and `fno1d_group_skips` kept as frozen 2.0.0 fixtures: a
     2.0.0-only list that `--check` at main skips and names; parity tests unchanged.
  4. Yes to the pin: `tools/parity` moves from `neuraloperator==2.0.0` to a git dependency on
     `a6648ee` (with `setuptools<80`), in CM2.0b. Fixtures (a): regenerated in place, git
     keeps 2.0.0's; those main cannot produce kept as in 3.
  5. The new items (CM2.9, CM2.10, CM3.7, CM3.8) come after M2's existing 2.0.0 tasks (UNO,
     LocalNO, UQNO, the divergence-free projection); their order is chosen when reached.
  6. (b) The crate keeps its inverse (2.0.0's = main's `enforce_hermitian_symmetry=False`); the
     resized-output case is recorded as a known difference against main's default and checked
     against main with the option off. Reporting the bug upstream is the author's call: it is
     not reported.

## Open questions

None: 1–6 below were answered by the author 2026-12-14 (Decisions above). Kept as asked.

1. **GaLore's default.** Main refreshes the factors every `update_proj_gap` steps, warm-started,
   with at most 10 sweeps; the crate's `TensorGaLoreConfig` defaults to 2.0.0's (no refresh, a
   fresh HOOI of up to 100 sweeps). (a) Main's behaviour as option values, the defaults kept
   (every saved config unchanged); (b) the defaults follow main (a saved GaLore config without
   `refresh` then trains differently, so its serde default must keep 2.0.0's).
2. **`ICLoss`.** (a) `ic_loss` follows main (every channel, any spatial rank; one channel
   unchanged, more channels change); (b) main's as a second function, `ic_loss` kept.
   *Correction (2026-12-14):* "one channel unchanged" holds only for a positional call; through
   the `Trainer` the target changes from the input to the label (the `training/` table).
3. **The linear-lifting fixtures** (asked of the author 2026-12-14). Main cannot build
   `lifting_channel_ratio=0` (fact 2), so it cannot produce `fno_lift_project2d_linear` or
   `fno1d_group_skips`. The crate keeps the option either way (the decision above: its own FNO
   unchanged). (a, recommended) keep the two files as frozen 2.0.0 fixtures: `generate.py`
   moves their entries to a 2.0.0-only list that `--check` at main skips and names, the
   parity tests unchanged; (b) drop them, the ratio-0 path then tested only by the crate's
   own tests (no external reference left for it).
4. **The pin.** CM2.0b moves `tools/parity`'s `neuraloperator==2.0.0` to a git dependency on
   `a6648ee` (main adds only `setuptools<80`; torch, tensorly and tensorly-torch unchanged), a
   dependency move that needs the author's yes. And main's fixtures: (a) regenerated in place
   (git keeps 2.0.0's), those main cannot produce kept as in question 3; (b) beside 2.0.0's
   under a `main/` folder.
5. **The order of the new items.** CM2.9, CM2.10, CM3.7 and CM3.8 are added unordered; D6's
   order within M2 does not name them.
6. **Main's Hermitian zeroing on resized outputs** (found by the plan review, fact 1). With
   `enforce_hermitian_symmetry=True` main zeroes the imaginary part of the last stored bin
   whenever the output's last extent is even, an ordinary bin when the output is resized and
   the kept modes fill the last axis (`fno3d_scaling`: 0.437). (a) The crate copies main's rule
   behind an `enforce_hermitian_symmetry` option, on in the neuralop preset (the preset then
   matches main's default everywhere, the bin's loss included); (b, recommended) the crate keeps
   its inverse (2.0.0's, main's `False`), the resized case recorded as a limit against main's
   default and checked against main with the option off, and the bug reported upstream (the
   author's call whether to report it). (b) keeps a known error out of the crate; (a) is the
   letter of "the preset follows main".
