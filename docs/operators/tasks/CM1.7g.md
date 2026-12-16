# CM1.7g `fno_block_precision` (`half`, `mixed`)

Started 2026-12-08 on `operators/cm1-7g`. Roadmap: CM1.7g (split from CM1.7e, signed off
2026-12-07). Proposal: §10 (CM1.7); the spike `spikes/half/REPORT.md` and CM1.7e's plan,
"After the spike".

## Goal
2.0.0's `fno_block_precision` (`"half"`, `"mixed"`) as `FNOConfig::fno_block_precision`,
passed to each layer's `SpectralConv`, matching 2.0.0's cuda output within D3's 2e-3 in f16 (the whole FNO 2e-4 since 2026-12-08).

## Acceptance (roadmap *Done when*, verbatim)
The blocks match 2.0.0 fixtures (1D layer, 2D FNO, generated on cuda) within D3's ≤ 2e-3
in f16 for the layer and for the whole FNO (signed off 2026-12-07; f16 only, bf16 later),
and `fno_bit_identity`'s dumps equal `main`'s.

## Read first
- 2.0.0 `layers/spectral_convolution.py` `forward` and `einsum_utils.einsum_complexhalf`
  (read 2026-12-08): `half`: `x.half()` before `rfftn` (cuFFT in half); `mixed`: `rfftn` in
  f32, then `chalf()`; both: the output spectrum `zeros(dtype=chalf)`, the contraction as
  four real half products (`view_as_real`, `.half()`, `re·re − im·im`, `im·re + re·im`),
  `irfftn` in half, then the f32 bias (promotes to f32). Only `SpectralConv` reads the option.
- `layers/spectral_convolution/mod.rs` (`forward_to`, `complex_multiplication`),
  `models/fno/mod.rs` (`FNOConfig`, `init`), `tests/parity_common/{centred_conv,biased_conv,fno}.rs`,
  `tools/parity/generate.py`, `spikes/half/vm.sh`.

## Changes
- `layers/spectral_convolution/mod.rs`: `BlockPrecision { Half, Mixed }` (a Burn `Config`
  enum); `SpectralConv::with_precision(Option<BlockPrecision>)`, a `#[module(skip)]` field
  (no parameter, no record change). In `forward_to`, when set (f16 only, question 4):
  - `Half`: the input rounded to f16 and back (2.0.0's `x.half()`), the forward FFT in the
    input's float dtype (f32: Burn's GPU FFTs take no half, question 5), the spectrum cast
    to f16; `Mixed`: the FFT in f32, the spectrum cast to f16;
  - the spectrum divided by N (the input's spatial product) before the f16 cast and
    multiplied by N after the cast back: 2.0.0 rounds after `fft_norm="forward"`, and
    CONVENTIONS §4's unnormalised spectrum overflows f16 from N = 2^16 (the plan review's
    blocker, added 2026-12-08);
  - the weights cast to f16 (f32 master weights; autodiff through `cast`), the contraction
    in f16 by the direct four-product form, as 2.0.0's `einsum_complexhalf`, chosen by the
    operands' dtype (the f32 path keeps Gauss's three-product form, bit for bit);
  - the output spectrum's zeros created in the spectrum's dtype, `(&device, dtype)`: f32 on
    today's path, the same zeros;
  - the inverse in f32 on the f16 spectrum, its output rounded to f16 and cast back to the
    input's dtype (2.0.0's half `irfftn`, then the f32 bias).
- `models/fno/mod.rs`: `FNOConfig::fno_block_precision: Option<BlockPrecision>` (`None`,
  2.0.0's `"full"`, today's model; an `Option` so saved configs load), passed to every
  layer by `with_precision`.
- `tools/parity/generate_precision.py` (new; run on the VM in `tools/parity/train`'s cuda
  environment, as `probe_precision.py`): `spectral_conv1d_{half,mixed}_f32` (centred
  `SpectralConv(4, 4, n_modes=(16,))`, bias on; input (2, 4, 64)) and `fno2d_{half,mixed}_f32`
  (`generate.py`'s `fno2d`, 2.0.0's defaults; input (2, 1, 32, 32)): built and drawn on the
  CPU with `generate.py`'s seeds (f32 weights), run on cuda in eval under `no_grad`, the
  output cast to f32; also `output_full`, the same model in `"full"` on cuda, for the record.
  Power-of-two grids (cuFFT's half). A rerun on cuda must give the same bits (asserted).
- `tests/parity_precision.rs` (new): the four fixtures through the existing harness
  (`centred_conv::{convert, map}`, `biased_conv::run`, `fno::load`), D3 ≤ 2e-3 each, and the
  gap of 2.0.0's half to its own f32 printed for the record. `tools/parity/README.md`'s table.
- `CLAUDE.md` "Layout" (the spectral layer's `BlockPrecision`), the feature matrix's row.
- No convention, dependency or pin change.

## Tests that prove it
1. **Parity** (`tests/parity_precision.rs`): `spectral_conv1d_{half,mixed}` and
   `fno2d_{half,mixed}` within 2e-3 (D3's metric) of 2.0.0's cuda output, on Flex; the
   same with `--features metal`. Needs the VM fixtures: until they are in, the PR is a draft.
2. **Constraint 1**: `fno_bit_identity`'s dumps `cmp` equal to `main`'s (separate target
   dirs `~/sciml-rs-target/cm1-7g` and `~/sciml-rs-target/cm1-7g-main`), and every existing
   parity and FNO test unedited and green.
3. **Unit** (`spectral_convolution/tests.rs`): a `Half` and a `Mixed` layer, 1D and 2D,
   give an f32 output within 2e-3 of the f32 layer's on the same weights (the spike's
   4e-4), differ from it (the option reaches the layer), and a backward gives a finite,
   nonzero f32 gradient for every weight; an `FNO` built with the option has it in every
   layer (its output differs from `None`'s, within 2e-3).

## Checks
`/verify` (fmt, clippy default / `--examples` / `--all-targets`, `cargo test`, `cargo doc`,
datagen clippy and the touched tests), `cargo test --release --test fno_bit_identity --
--ignored` on both sides and `cmp`; `--features metal`: the spectral and parity tests and
`cargo test --features metal --test gpu_parity`. `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7g`
for every command (`-main` for `main`'s side).

## VM runs
One, a few minutes (no Rust build): the fixtures, on the orchestrator's go. Run as the
orchestrator (no session here ssh-es):

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cm1-7g origin/operators/cm1-7g
tmux new -d -s cm1-7g "env -i HOME=$HOME USER=$USER PATH=/usr/local/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES=N bash -c 'cd ~/sciml-rs-wt/cm1-7g && export PATH=~/.cargo/bin:~/.local/bin:\$PATH \
  && (cd tools/parity/train && uv sync --locked) \
  && uv run --no-sync --project tools/parity/train python -W ignore tools/parity/generate_precision.py' \
  2>&1 | tee ~/sciml-rs/logs/cm1-7g.log"
```

`N` the free GPU. No cargo build, so no `ld.lld` and no `~/sciml-gpu.sh` (torch brings its
own CUDA). It writes `tests/fixtures/parity/{spectral_conv1d,fno2d}_{half,mixed}_f32.{npz,json}`
in the worktree; fetch them (`scp cricket:~/sciml-rs-wt/cm1-7g/tests/fixtures/parity/*_{half,mixed}_f32.*`)
into this branch, then remove the worktree (`git -C ~/sciml-rs worktree remove --force
~/sciml-rs-wt/cm1-7g`: the fixtures are untracked there). It decides acceptance 1.

## Constraints and risks
- Constraint 1: on today's path the only change is the zeros' creation options
  (`(&device, dtype)`, f32 there: the same zeros) and a field skipped by the record; the
  dumps decide.
- The f16 contraction's matmul accumulates as each backend does (Flex, Metal, cuda may
  differ); the 2e-3 bound absorbs it (the spike: 4–9e-4 from f32).
- 2.0.0's `half` runs cuFFT in half; the crate rounds around an f32 FFT (question 5,
  signed off): a difference the tolerance covers.
- 2D effect: none (no 2D run sets the option).

## Pending runs
None. The fixture run finished 2026-12-08 at `c571922` (the orchestrator, at the author's
go; A100 GPU 1, torch 2.9.0+cu128, exit 0; log in the main checkout's
`runs/2d_poisson_neuralop_half_precision/cm1-7g.log`): 2.0.0's own error from its f32, `spectral_conv1d` half
8.26e-4, mixed 8.33e-4; `fno2d` half 4.46e-5, mixed 4.76e-5. The VM worktree is removed.

## Results (2026-12-08, M2 Pro)
`tests/parity_precision.rs`, D3's metric against 2.0.0's cuda output (bounds: layer 2e-3, FNO
2e-4 since question 1):

| fixture | Flex | Metal | 2.0.0's own from its f32 |
|---|---|---|---|
| `spectral_conv1d_half` | 9.6e-4 | 7.2e-4 | 8.3e-4 |
| `spectral_conv1d_mixed` | 7.2e-4 | 6.6e-4 | 8.3e-4 |
| `fno2d_half` | 5.7e-5 | 5.3e-5 | 4.5e-5 |
| `fno2d_mixed` | 3.8e-5 | 2.9e-5 | 4.8e-5 |

The crate's half blocks are as far from 2.0.0's as 2.0.0's are from its own f32.

## Open questions
1. **Tighten the FNO's bound?** Signed off 2026-12-07: ≤ 2e-3 for the whole FNO,
   "tightened later if the VM fixtures show it can be". They show 5.7e-5 (Flex) and
   5.3e-5 (Metal). Recommended: 2e-4 for the FNO (3.5× the worst measured), the layer
   kept at 2e-3. Or keep 2e-3.
   *Signed off 2026-12-08 (the author, via the orchestrator): yes, the whole FNO's bound
   tightened to 2e-4 (D3, f16, against 2.0.0's cuda fixtures); the layer stays at 2e-3.*
