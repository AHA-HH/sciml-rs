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
- `tools/parity/generate_precision.py`: the docstring (the environment at main) and a printed
  label. `vm_cm1_7h.sh`: its fixture step removed (it would write 2.0.0's files over main's).
  `tools/parity/README.md`: the same in "Half-precision blocks".
- `docs/operators/results/cm2-0b.md`: the four files' row and a cuda section.
- After #301 merges (`origin/main` merged in, never rebased), everything it says of these files
  as 2.0.0's: `feature-matrix.md`'s header list and rows, `tools/parity/README.md`'s
  introduction, root `CLAUDE.md`, the roadmap's status.
- `tests/parity_precision.rs`: the comments and the printed text only (question 1).
- No file in `src/`, no assertion, bound or test name, no convention, dependency or pin. `tools/parity/train` and its
  lock untouched (CM1.8's result is 2.0.0's).

## The environment at main

A scratch venv in the VM worktree's ignored `target/`, from `tools/parity/uv.lock` with one
package changed, torch's cu128 build of the same version (as `tools/parity/train` has):

```sh
uv export -q --locked --project tools/parity --no-hashes --no-emit-package torch -o target/req.txt
uv venv --python 3.12 target/parity-cuda
uv pip install --python target/parity-cuda --torch-backend cu128 -r target/req.txt torch==2.9.0
```

As run. The generator's docstring has it shorter, without naming torch: `uv pip compile`
resolves that to the same packages. Exact pins as installed: see "Results".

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

No run. The fixtures and `parity_precision` on cuda finished 2026-12-16 (logs
`~/sciml-rs/logs/cm2-0b2{,-rust}.log`; the cuda build 5 min, the tests 87 s).
The VM worktree, its two environments and the build cache were scratch and are removed; the two
logs are kept.

## Results

`results/cm2-0b.md`, "The cuda fixtures (CM2.0b2)". The environment at main as installed
(Python 3.12.9, `uv pip freeze`):

annotated-types==0.8.0, anyio==4.16.0, certifi==2026.11.20, charset-normalizer==3.5.3,
click==8.5.1, configmypy==0.2.0, contourpy==1.4.0, cwevals==0.0.1b3, cycler==0.12.1,
distro==1.9.0, filelock==4.3.1, fonttools==4.68.0, fsspec==2026.9.0, h11==0.16.0, h5py==3.16.0,
httpcore==1.0.9, httpx==0.28.1, idna==3.20, iniconfig==2.3.1, jinja2==3.1.6, kiwisolver==1.5.1,
markupsafe==3.0.4, matplotlib==3.11.2, mpmath==1.3.0, networkx==3.7, neuraloperator @
a6648eeeb60fe0837f2d7d021517a945a159a0c8, numpy==2.3.4, nvidia-cublas-cu12==12.8.4.1,
nvidia-cuda-cupti-cu12==12.8.90, nvidia-cuda-nvrtc-cu12==12.8.93,
nvidia-cuda-runtime-cu12==12.8.90, nvidia-cudnn-cu12==9.10.2.21, nvidia-cufft-cu12==11.3.3.83,
nvidia-cufile-cu12==1.13.1.3, nvidia-curand-cu12==10.3.9.90, nvidia-cusolver-cu12==11.7.3.90,
nvidia-cusparse-cu12==12.5.8.93, nvidia-cusparselt-cu12==0.7.1, nvidia-nccl-cu12==2.27.5,
nvidia-nvjitlink-cu12==12.8.93, nvidia-nvshmem-cu12==3.3.20, nvidia-nvtx-cu12==12.8.90,
opentelemetry-api==1.45.2, opentelemetry-exporter-otlp-proto-common==1.45.2,
opentelemetry-proto==1.45.2, opentelemetry-sdk==1.45.2,
opentelemetry-semantic-conventions==0.66b2, opt-einsum==3.4.0, packaging==26.4, pillow==13.0.0,
platformdirs==4.14.8, pluggy==1.7.0, protobuf==7.36.2, pydantic==2.14.4, pydantic-core==2.50.5,
pygments==2.21.0, pyparsing==3.3.3, pytest==9.2.0, pytest-mock==3.17.0, python-dateutil==4.0.0,
pyyaml==6.0.4, requests==2.34.2, ruamel-yaml==0.19.1, scipy==1.18.1, setuptools==79.0.1,
sniffio==1.3.1, sympy==1.14.0, tensorly==0.9.0, tensorly-torch==0.5.0, torch==2.9.0+cu128,
torch-harmonics==0.7.4, triton==3.5.0, typing-extensions==4.16.0, typing-inspection==0.4.5,
tzdata==2026.6, urllib3==2.8.0, wandb==0.31.2, xxhash==4.1.0, zencfg==1.0.0

## Open questions

1. **The wording of `tests/parity_precision.rs`.** Its header, comments and printed line still
   call the fixtures 2.0.0's; the acceptance has the test pass unedited, as it did. (a,
   recommended) Correct the comments and the printed text here, no assertion or name touched;
   (b) leave it. *Signed off 2026-12-16 (the author): "yes to the wording", (a).* Done after the
   runs, which were on the unedited file; cuda is not rerun for comments and a printed label.
