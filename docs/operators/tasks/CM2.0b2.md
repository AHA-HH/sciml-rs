# CM2.0b2 The cuda fixtures at main

Started 2026-12-16 on `operators/cm2-0b2`. Roadmap: "CM2.0b2 The cuda fixtures at main" (split
from CM2.0b by the author 2026-12-15). Proposal: §10; §1.4, §2; D1 (amended 2026-12-11), D3.
The VM run: the author's go of 2026-12-16, for this task only, GPU 1.

## Goal

Regenerate `generate_precision.py`'s four cuda fixtures at `neuraloperator` main (`a6648ee`),
and class each against its 2.0.0 file.

## Acceptance (roadmap *Done when*, verbatim)

"each of the four classed against its 2.0.0 file in `results/cm2-0b.md` (bit for bit, within
D3, or changed and traced), the files regenerated in place with the commit in their metadata,
and `tests/parity_precision.rs` passing unedited or each failure traced."

And the feature matrix's rows that CM2.0g (#301) marks as resting on the 2.0.0 files updated.

## Read first

`tools/parity/{generate_precision.py,fixtures.py,pyproject.toml,train/pyproject.toml}`;
`tests/parity_precision.rs`; `tasks/CM1.7g.md`; `results/cm2-0b.md`; main's
`layers/spectral_convolution.py` (the inverse, #702).

What main changes on this path (the file's diff, 2.0.0 to `a6648ee`): with
`enforce_hermitian_symmetry=True`, the default, the inverse is `ifftn` on the leading axes, the
imaginary parts of the last axis's zeroth and Nyquist bins set to zero, then `irfft`, where
2.0.0 calls `irfftn`; and `ifftshift` for `fftshift` (#688), the same on these even extents. In
`half` and `mixed` the spectrum is `chalf`, so the split inverse also rounds to f16 between its
two stages: a change in f16's last digits is expected in 2D.

## Changes

- `tests/fixtures/parity/{spectral_conv1d,fno2d}_{half,mixed}_f32.{npz,json}`: regenerated in
  place on cuda.
- `tools/parity/generate_precision.py`: the docstring only (the environment at main).
  `tools/parity/README.md`: the same in "Half-precision blocks".
- `docs/operators/results/cm2-0b.md`: the four files' row and a cuda section.
- `docs/operators/feature-matrix.md`: the rows CM2.0g marks, after #301 merges (`origin/main`
  merged in, never rebased).
- No Rust code, no test edited, no convention, dependency or pin. `tools/parity/train` and its
  lock untouched (CM1.8's result is 2.0.0's).

## The environment at main

A scratch venv in the VM worktree's ignored `target/`, from `tools/parity/uv.lock` with one
package changed, torch's cu128 build of the same version (as `tools/parity/train` has):

```sh
uv export -q --locked --project tools/parity --no-hashes --no-emit-package torch -o target/req.txt
uv venv --python 3.12 target/parity-cuda
uv pip install --python target/parity-cuda --torch-backend cu128 -r target/req.txt torch==2.9.0
```

Exact pins as installed: see "Results".

## Tests that prove it

1. **Control**: `generate_precision.py --check` in `tools/parity/train`'s environment (2.0.0)
   on the same GPU: the four committed files and sidecars the same, so any difference below is
   `neuraloperator`'s, not the machine's.
2. **At main**: the script writes the four files (its own rerun asserts the bits), then
   `--check` there: the same.
3. **Against 2.0.0**: each new `.npz` against its `origin/main` copy: same keys, dtypes and
   shapes; per array max |a − e| / max |e|; classed bit for bit, within D3 (f16: 2e-3 for the
   layer, 2e-4 for the FNO; `output_full` in f32: 1e-5), or changed.
4. **Trace**: the same models at main with `enforce_hermitian_symmetry=False`: expected 2.0.0's
   files bit for bit.
5. `tests/parity_precision.rs`, unedited, on cuda (the VM), and on Flex and Metal (the Mac).

## Checks

`/verify`: no Rust changed; `cargo test` (the fixtures are its input), the parity binary with
`--features metal`; links.

## VM runs

One worktree, `~/sciml-rs-wt/cm2-0b2`, GPU 1 (`CUDA_VISIBLE_DEVICES=1`), in tmux, logs
`~/sciml-rs/logs/cm2-0b2*.log`: the two environments and steps 1–4 (minutes), then
`cargo test --release --no-default-features --features cuda --test parity_precision` in
`CARGO_TARGET_DIR=~/sciml-rs-target/cm2-0b2` (a cold cuda build). They decide the acceptance.

## Constraints and risks

Constraint 1: no Rust code changes, so no FNO output can. Risk: the machine, not the library,
moving a bit; step 1 rules it out.

## Pending runs

The run above.

## Open questions

None.
