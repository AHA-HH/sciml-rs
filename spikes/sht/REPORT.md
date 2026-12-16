# Library CM3.1: spherical harmonic transforms on Burn

Spike for `docs/operators/tasks/CM3.1.md`, 2026-12-16. Burn `=0.23.0-pre.2`, release builds, Flex
and Metal on an M2 Pro Mac (10 cores). Reference: `torch_harmonics` 0.7.4, the version
`neuraloperator` main at `a6648ee` names in its `doc` extra, with torch 2.9.0, from
`tools/parity`'s locked environment.

## Verdict

**The transform needs nothing Burn lacks, and it meets D3 in f32.** `RealSHT` and
`InverseRealSHT` are one `rfft` or `irfft` in longitude and one batched matmul
`[m, l, latitude] × [m, latitude, batch]`. Against torch_harmonics in f64 the f32 error is at most
6.4e-7 on Flex and 1.9e-6 on Metal, gradient included (D3: 1e-5), and the tables agree to 4.3e-14
(D3: 1e-12). On Metal the pair costs 0.4 to 0.8 of the crate's 2D FFT pair at the same grid and
number of coefficients. On Flex it is 1.5 to 3.6 times slower than torch on the CPU, and at high
degree most of that time is spent reordering the axes, not on the Legendre sums. CM3.2 (SFNO) can start from
`src/lib.rs`.

## What is measured

- `src/lib.rs`: the two grids `SphericalConv` offers (equiangular with Clenshaw–Curtis weights,
  Gauss–Legendre by Newton's method), the Legendre table by torch_harmonics' recurrence in f64,
  rounded once to f32, and the two transforms. Norm `ortho`, Condon–Shortley phase, as main uses
  them. Its six tests use closed forms only.
- `tools/parity/probe_sht.py`: the references, in f64 from random fields and random coefficients.
  The coefficients are random everywhere, also where they must not count (the imaginary part of
  m = 0, and l < m).
- `src/main.rs`: the tables below.

Not covered, because `SphericalConv` does not use them: the vector transforms, the Lobatto grid,
the `schmidt` and `four-pi` norms.

## Accuracy

D3's error, max |a − e| / max |e|, against f64 torch_harmonics; torch's own f32 error in
parentheses. The gradient is that of ½‖isht(sht(x))‖². `eq` is equiangular, `gl` Gauss–Legendre.

| case | l × m | tables, f64 | sht, Flex | isht, Flex | gradient, Flex | sht, Metal | isht, Metal | gradient, Metal |
|---|---|---|---|---|---|---|---|---|
| `eq_32x64` | 32×16 | 7.0e-15 | 1.9e-7 (1.3e-7) | 1.8e-7 (1.5e-7) | 3.4e-7 (2.3e-7) | 2.1e-7 | 2.0e-7 | 3.3e-7 |
| `gl_32x64_every_order` | 32×33 | 1.5e-14 | 1.7e-7 (1.3e-7) | 2.0e-7 (1.5e-7) | 3.7e-7 (2.5e-7) | 2.3e-7 | 1.5e-7 | 3.9e-7 |
| `eq_33x64_odd` | 17×17 | 2.3e-15 | 2.0e-7 (1.4e-7) | 1.5e-7 (1.3e-7) | 3.4e-7 (2.2e-7) | 2.9e-7 | 1.9e-7 | 2.7e-7 |
| `eq_64x128_to_gl_32x64` | 32×16 | 1.5e-14 | 2.6e-7 (1.4e-7) | 1.7e-7 (2.0e-7) | 2.7e-7 (2.0e-7) | 3.8e-7 | 2.0e-7 | 3.7e-7 |
| `eq_181x360` (Bluestein) | 90×90 | 1.9e-14 | 5.7e-7 (4.4e-7) | 3.1e-7 (2.0e-7) | 5.4e-7 (4.4e-7) | 8.3e-7 | 5.6e-7 | 1.9e-6 |
| `eq_256x512` | 256×128 | 4.3e-14 | 6.4e-7 (5.9e-7) | 3.0e-7 (2.8e-7) | 5.9e-7 (6.2e-7) | 5.5e-7 | 3.9e-7 | 8.1e-7 |

- Within 2× of torch's f32 on Flex and 4.4× on Metal.
- Run in f64 on Flex, the worst transform error is still 4.1e-7: Flex's f64 `rfft` uses f32 twiddles
  (D3's amendment of 2026-11-25). An f64 parity test of SFNO will be `#[ignore]`d, as the FNO's are.
- On Metal the round-off can change between checkouts, with the kernels its autotuner picks.

## Quadrature and degree

How far analysis is from inverting synthesis: max |2π Σ w P̄ P̄ᵀ − I| over the degrees, host f64.

| nlat | lmax | equiangular | Gauss–Legendre |
|---|---|---|---|
| 64 | 32 | 2.4e-15 | 3.3e-15 |
| 64 | 33 | 2.1e-5 | 3.3e-15 |
| 64 | 48 | 7.4e-3 | 8.1e-15 |
| 64 | 64 | 8.5e-1 | 8.4e-15 |
| 65 | 33 | 2.9e-15 | 4.1e-15 |
| 65 | 34 | 3.9e-5 | 4.1e-15 |
| 65 | 65 | 8.5e-1 | 5.9e-15 |

- **Equiangular, main's default, is exact only for lmax ≤ (nlat + 1) / 2.** Above it
  Clenshaw–Curtis no longer integrates the products of two harmonics, and at lmax = nlat the
  highest degrees come back wrong by up to 85 %. Main accepts such modes, so parity needs the same; it is
  a property of the method, not an error of the port.
- **The recurrence fails above degree about 1,900, in torch_harmonics too.** Gauss–Legendre with
  nlat = lmax, orders 0, l/4, l/e, l/2 and l − 1:

| lmax | 1024 | 1800 | 1900 | 2048 | 3072 |
|---|---|---|---|---|---|
| error | 9.1e-14 | 2.1e-13 | 2.4e-13 | 2.9e-2 | 6.9e273 |

  The starting value P̄_mm ∝ sin^m θ leaves f64's range where P̄_lm at larger l does not. It becomes
  zero where sin θ < ½, and those values are lost; elsewhere it sticks at the smallest subnormal,
  5e-324, and the recurrence amplifies it. `torch_harmonics.legendre.legpoly` at sin θ = 0.6,
  m = 1800 and 3,072 degrees reaches 6.8e75, where P̄ is of order 1. A global 0.25° grid
  (721 × 1440) needs at most degree 720, so this does not bind; carrying the exponent of P̄_mm apart
  would remove it.

## Cost

f32, batch 4, 32 channels, equiangular grid; ms; torch on 6 threads. Each figure is the fastest of 4 rounds of 20
calls. Other work kept the load average at 17 to 21 on 10 cores, so these are upper bounds, and
small ratios between the CPU columns mean little. "FFT pair" is the forward of the crate's separable
`SpectralConv` with as many coefficients: `rfft2`, one multiply each, `irfft2`.

Forward transforms:

| grid | l × m | torch CPU (sht + isht) | Flex | Metal | Flex, FFT pair | Metal, FFT pair |
|---|---|---|---|---|---|---|
| 32×64 | 32×16 | 0.66 + 0.72 | 1.06 + 2.05 | 0.55 + 0.59 | 5.5 | 2.4 |
| 64×128 | 64×32 | 2.1 + 2.2 | 3.6 + 7.2 | 0.82 + 0.87 | 16.3 | 2.1 |
| 128×256 | 128×64 | 10.5 + 10.0 | 15.7 + 30.8 | 1.9 + 2.2 | 50.8 | 7.5 |
| 256×512 | 64×32 | 22.9 + 23.8 | 32.2 + 37.1 | 4.8 + 5.2 | 172 | 27.8 |
| 256×512 | 256×128 | 47.7 + 57.3 | 114 + 266 | 7.4 + 8.4 | 188 | 29.9 |

Both transforms forward and backward, the matmul alone, and the tables:

| grid | l × m | torch CPU | Flex | Metal | one matmul, Flex | one matmul, Metal | two tables, MB | set-up, torch | set-up, Rust |
|---|---|---|---|---|---|---|---|---|---|
| 32×64 | 32×16 | 3.7 | 9.0 | 1.7 | 0.07 | 0.19 | 0.1 | 13 | < 1 |
| 64×128 | 64×32 | 11.0 | 29.3 | 3.0 | 0.27 | 0.22 | 1.0 | 13 | 2 |
| 128×256 | 128×64 | 48.3 | 142 | 10.2 | 1.4 | 0.32 | 8.4 | 52 | 15 |
| 256×512 | 64×32 | 119 | 241 | 33.2 | 0.78 | 0.23 | 4.2 | 14 | 8 |
| 256×512 | 256×128 | 251 | 854 | 47.7 | 8.3 | 1.3 | 67.1 | 230 | 138 |

- **The Legendre sums are not the cost.** They grow as m·l·nlat, but at 256×128 one is 8 ms of
  Flex's 114 ms `sht`. The `rfft` does not depend on the modes, so it is within the 32 ms of the
  64×32 row; the remaining 70 ms or more are the copies that bring the orders first and back. Using
  the tables' parity or their zeros at l < m would save little.
- **On Metal** the pair is cheaper than the 2D FFT pair at every size, because only one axis is
  transformed by FFT.
- **Tables** take 4·m·l·nlat bytes each in f32. At 721 × 1440 they would be 24 MB each at
  128×64 modes and 1.5 GB each at 720×721. Main keeps a pair per layer.
- Set-up is host work, once per model.

## For CM3.2 (SFNO)

1. Take `RealSht` and `InverseRealSht` as they are, with `chebyshev::clencurt` for the weights
   (private to the crate, so the spike writes its own). One pair of tables can serve every layer on
   the same grid and modes; they are not parameters and are rebuilt from the config.
2. Main's modes: lmax = `n_modes[0]`, mmax = `n_modes[1] // 2`. The weight has one complex entry per
   (input channel, output channel, l), shared by every m, so D5's corner layout does not arise.
3. Read in main's source, not run: `SphericalConv.transform`, which resizes the skip connections,
   passes `n_modes` whole, so its mmax is `n_modes[1]`, not half of it.
4. Decisions to propose there: a CONVENTIONS section for spherical grids (θ from the north pole,
   the norm, the phase), and whether lmax > (nlat + 1) / 2 on the equiangular grid warns.
5. Follow-ups: cuda timings, which need the VM; on Flex, a layout with fewer copies, if SFNO is to be
   trained on the CPU.

## Reproduce

```sh
uv run --locked --project tools/parity python -I tools/parity/probe_sht.py target/sht  # 200 MB
uv run --locked --project tools/parity python -I tools/parity/probe_sht.py --time
cargo test -p sht-spike
cargo run -p sht-spike --release [--features metal] -- target/sht      # exits 1 above D3
cargo run -p sht-spike --release [--features metal] -- --time
cargo run -p sht-spike --release -- --quadrature
```
