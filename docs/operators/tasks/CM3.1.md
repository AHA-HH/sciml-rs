# CM3.1 Spike: spherical harmonic transforms

Started 2026-12-16 on `operators/cm3-1`. Roadmap: "**CM3.1 Spike: spherical harmonic
transforms.** Legendre quadrature and the transform in Rust against torch_harmonics. *Done
when:* a spike report with accuracy and cost. *Needs:* M1." M1 closed 2026-12-09; D6 (signed off
2026-12-09) lets this spike run beside M2. Proposal: §10 (M3); §1.4, §2, §6.4.

## Goal
Measure how accurately and at what cost the scalar spherical harmonic transform that
`neuraloperator` main's `SphericalConv` uses can be built from Burn's FFT and matmul, so that
CM3.2 (SFNO) can be planned.

## Acceptance (roadmap *Done when*, verbatim)
"a spike report with accuracy and cost." Read as:
1. Quadrature nodes and weights and the Legendre tables against torch_harmonics in f64, within
   D3's 1e-12.
2. The forward and inverse transforms in Burn, f32, against torch_harmonics in f64, D3's error
   max |a − e| / max |e| against its 1e-5, on Flex and Metal, with torch's own f32 error beside
   it; the gradient through both.
3. The cost: set-up time, table memory, forward and backward time on Flex and Metal, against
   torch on the CPU and against the crate's `SpectralConv` at the same grid and modes.
4. `spikes/sht/REPORT.md` with these and what they mean for CM3.2.

## What main uses (read at `a6648ee`)
- The version: `torch_harmonics==0.7.4`, main's `doc` extra, already pinned in
  `tools/parity/pyproject.toml` and its `uv.lock`.
- `SphericalConv` calls `RealSHT` and `InverseRealSHT` only, `norm="ortho"`, the
  Condon–Shortley phase on, `lmax = n_modes[0]`, `mmax = n_modes[1] // 2`, on grids
  `"equiangular"` (the default; Clenshaw–Curtis, poles included) or `"legendre-gauss"`; the
  input and output grids of a layer may differ in kind and size.
- `RealSHT`: 2π/nlon · `rfft` in longitude, then for each order m a sum over latitudes with the
  table w_k P̄_lm(cos θ_k). `InverseRealSHT`: the sum over l with P̄_lm(cos θ_k), then an
  unnormalised `irfft`. Latitudes run from θ = 0 (north) to π.

## Read first
`torch_harmonics/{sht,legendre,quadrature}.py` (0.7.4), `neuralop/layers/spherical_convolution.py`;
`chebyshev/clencurt.rs` (the Clenshaw–Curtis weights, reused); `spikes/half/`, `spikes/linalg/`.

## Changes
- `spikes/sht/` (`Cargo.toml`, `src/lib.rs`, `src/main.rs`, `REPORT.md`), a non-default workspace
  member as `spikes/half`: root `Cargo.toml`'s `members` and one `Cargo.lock` entry, no new
  third-party package.
- `tools/parity/probe_sht.py`: writes torch_harmonics' references and timings to a directory the
  caller names (under `target/`, not committed). It runs in the existing `tools/parity`
  environment, as `probe_precision.py` does for `spikes/half`: no new environment or pin.
- Root `CLAUDE.md` "Layout" (`spikes/`); the roadmap, the progress log, the matrix row.
- Nothing in `src/`, `tests/` or `examples/`; no convention (CM3.2 proposes the CONVENTIONS
  section on spherical grids).

## Tests that prove it
In `spikes/sht/src/lib.rs`, against closed forms, without Python:
- Gauss–Legendre nodes and weights at n = 2, 3 and exactness for degree 2n − 1;
- P̄_lm against the closed forms for l ≤ 2, the sign (−1)^m included;
- orthonormality under the Gauss–Legendre rule, all l, l' < nlat;
- a field made of known harmonics gives those coefficients, and analysis inverts synthesis on
  random coefficients (f32, 1e-5).
The binary compares with torch_harmonics and exits non-zero if acceptance 1 or 2 fails.

## Checks
`cargo fmt -- --check`; `cargo clippy -p sht-spike --all-targets -- -D warnings` (Flex, and
`--features metal`); `cargo test -p sht-spike`; `/verify`'s root checks. Then
`uv run --locked --project tools/parity python -I tools/parity/probe_sht.py target/sht` and
`cargo run -p sht-spike --release [--features metal] -- target/sht`.

## VM runs
None. Cuda timings are a follow-up for CM3.2.

## Constraints and risks
- Constraint 1: no file in `src/` changes.
- Flex's f64 `rfft` uses f32 twiddles (D3's amendment), so the transform is judged in f32; the
  f64 check is on the tables. The f64 transform's error on Flex is recorded.
- Other work runs on this Mac: timings are the minimum of repeated calls, with the load average
  recorded.

## Out of scope
The vector transforms, the Lobatto grid and the `schmidt` and `four-pi` norms: `SphericalConv`'s
documented options do not reach them. The layer itself (CM3.2).

## Pending runs
None.

## Open questions
None.
