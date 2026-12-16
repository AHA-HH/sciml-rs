# CM2.0b Fixtures at main

2026-12-14, the Mac (Darwin arm64), CPU. `tools/parity` on `neuraloperator` main at
`a6648eeeb60fe0837f2d7d021517a945a159a0c8` (a git dependency; `setuptools<80`, main's `doc`
extra, locked at 79.0.1; torch 2.9.0, tensorly 0.9.0, tensorly-torch 0.5.0, torch-harmonics
0.7.4, numpy 2.3.4, as before). Every sidecar's `versions.neuraloperator` now reads
`2.0.0 (git a6648eeeb60fe0837f2d7d021517a945a159a0c8)`: main's `__version__` still reads 2.0.0,
so the commit is read from the install's `direct_url.json`.

## Method

1. **Control at 2.0.0.** The changed scripts (`structured` moved to `fixtures.py`, the frozen
   list, the commit in the metadata) run with `--check` in a scratch environment built from
   `origin/main`'s lock (`neuraloperator==2.0.0`): all 135 CPU files of the seven CPU
   generators, sidecars included, the same bit for bit. So any difference below comes from
   `neuraloperator`, not from the scripts.
2. **At main.** `generate.py`, `generate_factorized.py`, `generate_incremental.py`,
   `generate_losses.py`, `generate_patching.py` and `generate_adamw.py` write in place (with
   `generate.py`'s reload round trip, bit for bit), then each `--check` at main: 128 files the
   same, 3 frozen names skipped and named.
3. **Against 2.0.0.** Each new `.npz` against its `origin/main` copy (29e77ea): same keys,
   dtypes and shapes; per array max |a − e| / max |e| (D3's error); classed bit for bit, within
   D3 (≤ 1e-5 f32, ≤ 1e-12 f64), or changed.
4. **Trace.** Each changed file rebuilt at main with the CM2.0a change behind it switched off
   (`enforce_hermitian_symmetry=False` on every layer; `torch.fft.ifftshift` replaced by
   `fftshift`, i.e. #688 reverted): back to 2.0.0's file bit for bit.

## Per fixture file

| Files | Generator | Class | Max rel. error vs 2.0.0 | Cause |
| --- | --- | --- | --- | --- |
| 76 files (every other `generate.py` file: FNOs 1D–3D, the centred and legacy spectral layers, blocks, embeddings, norms, skips, activations, `fno1d_scaling`, `fno2d_scaling`, …) | `generate.py` | bit for bit | 0 | – |
| 24 files (`factorized*`, `tfno*`) | `generate_factorized.py` | bit for bit | 0 | – |
| `incremental_f32` | `generate_incremental.py` | bit for bit | 0 | – |
| 16 files (losses, `ic` included) | `generate_losses.py` | bit for bit | 0 | `ICLoss`'s change (#683) does not reach the fixture's positional one-channel call, as CM2.0a said |
| `patching_f32`, `patching_f64` | `generate_patching.py` | bit for bit | 0 | – |
| `adamw_{f32,f64}`, `adamw_galore_{f32,f64}` | `generate_adamw.py` | bit for bit | 0 | Main's projector (#730) reaches no difference in 5 steps under a gap of 50; its HOOI stops inside main's 10-sweep cap. As CM2.0a expected |
| `spectral_conv2d_odd_extent_f32`, `_f64` | `generate.py` | **changed** | 1.771 (`output`) | #688 (`ifftshift`): with `fftshift` restored, bit for bit. Expected. In the repository the files stayed at 2.0.0 until CM2.0c (question 1 (c)), which regenerated them at main |
| `fno3d_scaling_f32` | `generate.py` | **changed** | 5.622e-3 (`output`) | #702 (`enforce_hermitian_symmetry=True` on a resized output): with it off, bit for bit. Expected (CM2.0a fact 1). In the repository the file stayed at 2.0.0 until CM2.0c (question 1 (c)), which regenerated it at main with the option off and added main's default as `fno3d_scaling_hermitian_f32` |
| `spectral_conv2d_backward_f64` | `generate.py` | **changed** (over D3 in f64) | 1.068e-7 (`output`) | #702: with it off, bit for bit. **Not expected** (finding 1) |
| `spectral_conv2d_backward_f32` | `generate.py` | within D3 | 1.424e-7 (`output`) | #702, as the f64 file (finding 1) |
| `fno_lift_project2d_linear_{f32,f64}`, `fno1d_group_skips_f32` | `generate.py` | not producible; frozen at 2.0.0 | – | Main removed the linear lifting (CM2.0a fact 2, question 3 (a)); on `fixtures.FROZEN`, skipped and named at main |
| `galore_{f32,f64}`, `galore_complex_{f32,f64}` | `generate_galore.py` | frozen at 2.0.0 | – | The author's decision B; the script imports the module main deleted, and is not run at main |
| `spectral_conv1d_{half,mixed}_f32` | `generate_precision.py` (cuda; CM2.0b2, 2026-12-16) | bit for bit | 0 | – |
| `fno2d_{half,mixed}_f32` | as above | within D3 (f16: 2e-4) | 2.707e-5, 2.215e-5 (`output`) | #702: with it off, bit for bit. See "The cuda fixtures" |

Totals: 139 `.npz` files; 128 regenerated at main (123 bit for bit, 1 within D3, 4 changed),
7 frozen, 4 cuda regenerated in CM2.0b2 (2 bit for bit, 2 within D3). Of the 4 changed, 3 (`spectral_conv2d_odd_extent_{f32,f64}`,
`fno3d_scaling_f32`) are committed at 2.0.0 in this task, on `fixtures.FROZEN` as "kept at
2.0.0, regenerated at main in CM2.0c" (skipped and named at main), so the two tests that read
them pass unedited until CM2.0c edits them (question 1 (c), the author's request of
2026-12-14); `spectral_conv2d_backward_f64` is committed as main wrote it. In every changed file only `output` differs; inputs and parameters
are bit for bit. The 101 committed sidecars of the regenerated files that carry
`versions` change in that line only.

## Finding 1: `spectral_conv2d_backward` changes at main

CM2.0a fact 1 found main's Hermitian inverse bit for bit 2.0.0's when the output keeps the
input's extents, checked with `norm="forward"`, the layer's default. Under
`fft_norm="backward"` it is not: the split inverse (`ifftn` on the leading axes, then `irfft`)
scales by 1/24 and then by 1/21 where `irfftn` scales once by 1/504, and rounds differently.
On f64 spectra that is 2.5e-16 (checked), but 2.0.0 and main both allocate the layer's
`out_fft` as `cfloat` whatever the input's dtype (`spectral_convolution.py`, `out_dtype =
torch.cfloat`), so the "f64" fixture's inverse runs in f32 at both versions and the
difference is f32 rounding: the changed entries are multiples of 2⁻²⁸ to 2⁻²⁶ on outputs of
order 1. With `norm="forward"` there is no scaling and so no difference (every other
spectral fixture is bit for bit).

Effect: the f32 file stays within D3 (1.4e-7), and its test passes. The f64 file exceeds
D3's 1e-12, but its test is `#[ignore]`d (D3's amendment: Flex's f64 `rfft` uses f32
twiddles), and it failed before as well (see below). The crate's own spectral layer
inverts in the input's dtype, so against 2.0.0 its f64 output was already f32-limited by
the reference. Nothing to change in the crate; CM2.0c, which takes #702, should record it
beside question 6 (main's default differs from 2.0.0 and from `False` by f32 rounding under
`norm="backward"`).

## The cuda fixtures (CM2.0b2)

2026-12-16, the GPU VM (A100 80GB PCIe, GPU 1, driver 610.57.04), Python 3.12.9, torch
2.9.0+cu128. The environment at main is `tools/parity/uv.lock` with torch's cu128 build of the
same version (the recipe in `generate_precision.py`'s docstring); it differs from
`tools/parity/train`'s (2.0.0, untouched) in two packages, `neuraloperator` and `setuptools`
(79.0.1 for 84.2.1). Pins: `tasks/CM2.0b2.md`.

1. **Control at 2.0.0**, in `tools/parity/train`'s environment on the same GPU: `--check`
   finds the four committed files and sidecars the same, bit for bit. So what follows is
   `neuraloperator`'s, not the machine's.
2. **At main**: the four files written, then `--check`: the same.
3. **Against 2.0.0**: `spectral_conv1d_{half,mixed}` bit for bit. `fno2d_{half,mixed}` differ in
   `output` alone, by 2.707e-5 and 2.215e-5; inputs, parameters and `output_full` (the model in
   `"full"`) are bit for bit.
4. **Trace**: the four rebuilt at main with `enforce_hermitian_symmetry=False` on every layer:
   2.0.0's files bit for bit. So #702's inverse is the whole difference.

So #702 does change the 2D files. The likely mechanism is f16 rounding: in `half` and `mixed`
the spectrum is `chalf`, and main's split inverse (`ifftn` on the leading axis, then `irfft`)
stores a `chalf` tensor between its stages, where `irfftn` is one call. The switch also turns
off the zeroing of the zeroth and Nyquist bins' imaginary parts; that alone changes nothing in
1D, where there is no leading axis to split off, and with the split nothing in f32
(`output_full`). The two were not separated in 2D. The change is smaller than the precision's
own error, which stays about where it was:

| Fixture | Main's error from its own f32 | 2.0.0's |
| --- | --- | --- |
| `spectral_conv1d_half` | 8.26e-4 | 8.26e-4 |
| `spectral_conv1d_mixed` | 8.33e-4 | 8.33e-4 |
| `fno2d_half` | 4.75e-5 | 4.46e-5 |
| `fno2d_mixed` | 4.90e-5 | 4.76e-5 |

`tests/parity_precision.rs`, unedited, on the new files: 4 passed, 0 failed on each backend.
D3's metric (bounds: the layer 2e-3, the FNO 2e-4):

| Fixture | Flex | Metal (M2 Pro) | cuda (A100) | Flex on 2.0.0's file (CM1.7g) |
| --- | --- | --- | --- | --- |
| `spectral_conv1d_half` | 9.6e-4 | 7.2e-4 | 7.2e-4 | 9.6e-4 |
| `spectral_conv1d_mixed` | 7.2e-4 | 6.6e-4 | 7.9e-4 | 7.2e-4 |
| `fno2d_half` | 5.3e-5 | 5.4e-5 | 5.4e-5 | 5.7e-5 |
| `fno2d_mixed` | 3.4e-5 | 3.3e-5 | 3.5e-5 | 3.8e-5 |

## Parity tests against the new fixtures

`cargo test --release --no-fail-fast --test 'parity_*'`, the 27 parity binaries, unedited.
With every changed file as main wrote it: **159 passed, 2 failed, 23 ignored**, the two below.
With the committed files (those two tests' three files kept at 2.0.0): **161 passed, 0
failed, 23 ignored**; `cargo test`: 844 passed, 0 failed.

| Test | Result | Traced to |
| --- | --- | --- |
| `odd_extent_is_not_representable` (`tests/parity_spectral_conv.rs`) | against main's file: FAILED: "2.0.0's odd-extent shift now matches: 3.639e-7" | #688. The test asserts an error above D3; the crate's corner layout is now **within D3 of main** (3.6e-7 in f32), as CM2.0a predicted. CM2.0c makes it a parity test |
| `fno3d_scaling_matches_2_0_0` (`tests/parity_fno.rs`) | against main's file: FAILED: 5.620e-3 > 1e-5 | #702. The crate keeps 2.0.0's inverse (question 6 (b)); CM2.0c checks it against main with `enforce_hermitian_symmetry=False` |

`spectral_conv2d_backward_f32_matches_2_0_0` passes against the new file.

The 23 `#[ignore]`d tests (`-- --ignored`), run on the new fixtures and again on 2.0.0's
(`origin/main`'s `tests/fixtures/parity/` checked out, then restored): 23 failed in both,
the same tests (the f64 limit of D3's amendment). No ignored test changes its outcome.

## Not in scope

- `tools/parity/train/` (CM1.8's training parity, its own lock at 2.0.0): CM1.8's result
  stands as a 2.0.0 result (D1's 2026-12-14 note); not rerun.
- `probe_precision.py`: a probe, no fixtures.
