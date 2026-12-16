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
(D3: 1e-12). On Metal the pair costs about 0.4 to 0.7 of the crate's 2D FFT pair at the same grid
and number of coefficients. On Flex it is 1.3 to 3.4 times slower than torch on the CPU, and at
high degree reordering the axes costs far more than the Legendre sums. CM3.2 (SFNO) can start from
`src/lib.rs`.

## What is measured

- `src/lib.rs`: the two grids `SphericalConv` offers (equiangular with Clenshaw–Curtis weights,
  Gauss–Legendre by Newton's method), the Legendre table by torch_harmonics' recurrence in f64,
  rounded once to f32, and the two transforms. Norm `ortho`, Condon–Shortley phase, as main uses
  them. Its eight tests need no reference: closed forms, a round trip, the rejected shapes.
- `tools/parity/probe_sht.py`: the references, in f64 from random fields and random coefficients.
  The coefficients are random everywhere, also where they must not count (the imaginary part of
  m = 0, and l < m).
- `src/main.rs`: the tables below.

Not covered, because `SphericalConv` does not use them: the vector transforms, the Lobatto grid,
the `schmidt` and `four-pi` norms.

## Accuracy

D3's error, max |a − e| / max |e|, against f64 torch_harmonics; torch's own f32 error in
parentheses. The nodes and weights agree to 7.8e-15. The gradient is that of ½‖isht(sht(x))‖².
`eq` is equiangular, `gl` Gauss–Legendre.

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

## Quadrature and degree

How far analysis is from inverting synthesis: max |2π Σ w P̄ P̄ᵀ − I| over the degrees, host f64.

| nlat | lmax | equiangular | Gauss–Legendre |
|---|---|---|---|
| 64 | 32 | 2.8e-15 | 3.3e-15 |
| 64 | 33 | 2.1e-5 | 3.3e-15 |
| 64 | 48 | 7.4e-3 | 8.1e-15 |
| 64 | 64 | 8.5e-1 | 8.4e-15 |
| 65 | 33 | 3.0e-15 | 4.1e-15 |
| 65 | 34 | 3.9e-5 | 4.1e-15 |
| 65 | 65 | 8.5e-1 | 5.9e-15 |

- **Equiangular, main's default, is exact only for lmax ≤ (nlat + 1) / 2.** Above it
  Clenshaw–Curtis no longer integrates the products of two harmonics, and at lmax = nlat the
  largest single error is 0.85, on a coefficient of 1. Main accepts such modes, so parity needs the same; it is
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

f32, batch 4, 32 channels, equiangular grid; ms; torch on 6 threads. Each figure is the fastest of
4 rounds of 20 calls. Other work kept the load average at 11 to 68 on 10 cores, so these are upper
bounds and small ratios mean little, on Metal too. "FFT pair" is the forward of the crate's separable
`SpectralConv` with as many coefficients: `rfft2`, one multiply each, `irfft2`.

Forward transforms, sht + isht:

| grid | l × m | torch CPU | Flex | Metal | Flex, FFT pair | Metal, FFT pair |
|---|---|---|---|---|---|---|
| 32×64 | 32×16 | 0.65 + 0.70 | 1.25 + 2.06 | 0.54 + 0.57 | 5.8 | 1.8 |
| 64×128 | 64×32 | 2.1 + 2.2 | 3.8 + 6.6 | 0.82 + 0.95 | 15.6 | 3.6 |
| 128×256 | 128×64 | 9.7 + 9.5 | 15.9 + 28.9 | 3.1 + 2.4 | 50.5 | 7.7 |
| 256×512 | 64×32 | 22.6 + 26.0 | 28.1 + 35.4 | 4.9 + 5.2 | 177 | 27.8 |
| 256×512 | 256×128 | 47.9 + 54.4 | 121 + 230 | 7.4 + 8.4 | 189 | 29.1 |

Both transforms forward and backward, the two tables, and their set-up:

| grid | l × m | torch CPU | Flex | Metal | tables, MB | set-up, torch | set-up, Flex |
|---|---|---|---|---|---|---|---|
| 32×64 | 32×16 | 3.1 | 8.9 | 2.6 | 0.1 | 20 | 2 |
| 64×128 | 64×32 | 10.4 | 27.9 | 3.7 | 1.0 | 13 | 2 |
| 128×256 | 128×64 | 43.2 | 117 | 10.4 | 8.4 | 58 | 16 |
| 256×512 | 64×32 | 113 | 240 | 32.2 | 4.2 | 14 | 7 |
| 256×512 | 256×128 | 243 | 764 | 46.3 | 67.1 | 229 | 136 |

The parts, each timed alone on contiguous inputs of the same shapes ("axes" brings the orders first,
before the matmul):

| grid | l × m | Flex: rfft | axes | matmul | irfft | Metal: rfft | axes | matmul | irfft |
|---|---|---|---|---|---|---|---|---|---|
| 128×256 | 128×64 | 6.2 | 6.2 | 1.4 | 6.6 | 1.4 | 0.39 | 0.35 | 1.6 |
| 256×512 | 64×32 | 19.0 | 5.5 | 0.89 | 24.3 | 4.2 | 0.31 | 0.23 | 4.7 |
| 256×512 | 256×128 | 20.0 | 59.8 | 7.6 | 20.4 | 4.2 | 0.98 | 1.3 | 5.1 |

- **The Legendre sums are not the cost.** They grow as m·l·nlat, but at 256×128 one is 8 ms on
  Flex, against 20 ms for an FFT and 60 ms for one reordering of the axes. Using the tables' parity
  or their zeros at l < m would save little.
- **Flex's remainder is not isolated.** The parts sum to 87 to 88 ms, of `sht`'s 121 and `isht`'s 230. What
  is left includes joining the real and imaginary parts and, in `isht`, an `irfft` that reads the
  matmul's result through a permuted view.
- **On Metal** the pair is cheaper than the 2D FFT pair in these figures, though not in every
  single round; one axis is transformed by FFT instead of two, and the FFTs are the largest part.
- **Tables** take 4·m·l·nlat bytes each in f32. At 721 × 1440 they would be 24 MB each at
  l × m = 128×64 and 1.5 GB each at 720×721. Main keeps a pair per layer.
- Set-up is host work, once per model.
- The backward of `SpectralConv` was not timed beside the transforms'.

## For CM3.2 (SFNO)

1. Take `RealSht` and `InverseRealSht` without their `dtype` argument, which is there for the f64
   column (a model's device carries it). One pair of tables can serve every layer on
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
# the cost tables: both --time commands four times in turn, the minimum of each cell
cargo run -p sht-spike --release -- --quadrature
```
