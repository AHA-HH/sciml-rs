# CF0.2 The fitting study: results

Measured 2026-12-16 on an M2 Pro (release build, host f64, Accelerate), by `fit_study` at
commit d3a812f: 991 s at n = 65, 6,569 s at n = 129. Plan and definitions:
`docs/fitted-residual/tasks/CF0.2.md`. The tables below "Tables" are the program's output,
unedited:

```sh
cargo run --release --features datagen --example fit_study -- target/fit/CF0.2.md 65 129
```

## Verdict

**HB1 fails.** It asks for κ(P L) at least 100× below κ(L) = 5.2e6 at n = 129, for P3a or P3b
with at most 250 labels.

| P at n = 129, 250 labels | best κ(P L) | κ(L) / κ(P L) | Jacobi's κ / κ(P L) |
| --- | --- | --- | --- |
| P3a, the fit alone, either route | singular to working precision | – | – |
| P3b, compress | 1.2e7 | 0.43 | 7e-4 |
| P3b, in structure (the sweeps table included) | 6.4e8 | 8e-3 | 1e-5 |
| P4, Jacobi, no labels | 8.5e3 | 6.0e2 | 1 |
| variant: tail off the labels' own span, compress | 3.7e3 | 1.4e3 | 2.3 |
| variant: tail off the labels' own span, in structure | 3.2e3 | 1.6e3 | 2.7 |
| control: no structure, U F⁺ with the same tail | 3.2e3 | 1.6e3 | 2.7 |
| control: P3b's ceiling, a perfect fit on the sine span | 6.3e1 | 8.2e4 | 1.3e2 |

Each best is over the ridge grid, chosen against the exact inverse, so in the hypothesis's
favour. The verdict is the same at n = 65, and there in the Euclidean norm too.

Two qualifications:

- **The bar does not separate the arms.** Jacobi passes 100× with no labels, so a pass alone
  would not have shown that a fit helps. It has to be read against P4 as well.
- **The verdict depends on which span carries the tail.** P3b, as the plan defines it, puts the
  tail off the K² sine modes. With the tail off the labels' own n_ℓ forcings, the variant
  passes the 100× bar. It was added after the first n = 65 run, before any at n = 129. It does
  not rescue the idea: at 250 labels it gains 2.3–2.7× on Jacobi, and U F⁺, which has no
  hierarchical matrix in it, gains the same. At 25 and 100 labels, at n = 129, both are worse
  than Jacobi. At n = 65 the gain at 250 labels is 6.2–6.8×, but in the Euclidean norm there
  both are worse than Jacobi (2.9e3 against 2.0e3), so the gain depends on the norm (D2, open).
  That is the outcome of the proposal's §8, risk 1: the track reduces to "Jacobi plus labels".

## What the tables show

1. **The HODLR format is not the obstacle.** G's own rank-20 form gives κ = 4.3 at n = 129,
   and with P3b's tail it equals the ceiling. What fails is fitting it from these labels.
2. **A small held-out error does not make a preconditioner.** Compressed, 250 labels predict
   held-out solutions to 5.1e-3, yet the error of Ĝ on the sine span is 0.10 and P3b is worse
   than no preconditioner. The test forcings are smooth and weight the directions the labels
   cover; κ weights every direction equally.
3. **The fine blocks do the damage, more than the undetermined coarse ones.** At 250 labels,
   compressed, n = 129:

   | levels 0–5 | levels 6–7 and leaves | κ P3a | κ P3b |
   | --- | --- | --- | --- |
   | fitted | fitted | singular | 1.2e7 |
   | exact | fitted | singular | 2.6e7 |
   | fitted | exact | 2.8e2 | 3.0e2 |

   Here exact coarse blocks do not help, and exact fine ones give κ 28× below Jacobi's with
   the coarse blocks still fitted. In the other cases (n = 65, and the in-structure route at
   both n) exact coarse blocks do lower P3b's κ, but never below Jacobi's; and exact fine
   blocks do not rescue the in-structure route (1.2e6 at n = 129). These splices use G itself:
   a diagnosis, not a method.
4. **The fine blocks meet CF0.1's count, but with nearly dependent inputs.** As many pairs as
   columns is necessary, not sufficient (CF0.1). On the 64-node clusters at n = 129, 250
   labels excite 17 directions above 1e-2 of the largest and 41 above 1e-4: the forcings are
   smooth, so they vary little over a small cluster. This is consistent with item 3, but the
   study does not isolate it as the cause.
5. **Rank is not the limit.** At n = 65, ranks 5 to 40 leave P3b between 3.7e5 and 1.4e6
   (compress) and between 1.1e6 and 2.1e8 (in structure), without a trend.
6. **G's symmetry would supply little** (for D10). Of G, the part that 250 labels leave
   undetermined is 0.11 in relative Frobenius norm at n = 129, and 0.095 if G's symmetry is
   used; with 25 labels, 0.40 and 0.31. This bounds what the labels and symmetry determine
   for a dense matrix; no symmetric HODLR fit was run.

## The routes (D4)

At n = 129 with 250 labels, each route at its ridge of least held-out error:

| | compress (ρ = 1e-8) | in structure (ρ = 1e-4) |
| --- | --- | --- |
| held-out error | 5.1e-3 | 9.1e-2 at 50 sweeps, 4.5e-2 at 100 |
| error on / off the sine span | 0.10 / 1.0 | 1.8 / 41 at 50 sweeps, 0.94 / 21 at 100 |
| κ P3b | 1.2e7 | 1.1e9 at 50 sweeps, 6.8e8 at 100 |
| time | 8 s | 179 s at 50 sweeps, 344 s at 100 |

**Sweeps.** With 250 labels the in-structure fit has not converged after 100: from 50 to 100
its held-out error still halves, at both grid sizes. The number it needs is above 100 and was
not found. Off the sine span it extrapolates wrongly at this ρ, by 21 to 41 times G's own norm
there (2.6e3 times at ρ = 1e-8, 1.0 at ρ ≥ 1e-2), where the compressed fit's error of 1.0 is no
better than zero.

**Proposed: `fit_then_compress`**, if a fit from fixed labels is used at all. It is more
accurate on held-out data, over 20× cheaper and needs no sweep count. The in-structure route
has the lower useful κ in one place only, the labels'-span variant at 250 labels
(3.2e3 at ρ = 1e-8, against 3.7e3 at ρ = 1e-4 compressed), where it matches U F⁺. Neither route makes P3a or P3b usable.

## What was not measured

- One label subset (seed 0); no spread over subsets.
- Ranks and the Euclidean norm at n = 65 only; sweeps at n = 129 for 250 labels only.
- κ measures the residual term in the model's output, not training: no network was trained.
- A P whose smallest LU pivot is below Nε of its largest is printed "singular". The pivots
  miss some singular P: since κ(P) ≤ κ(P L) κ(L), only a κ below 1e16 / κ(L) (3e10 at n = 65,
  2e9 at n = 129) is sure to carry digits. The best values quoted above are below it.

# Tables

Written by `fit_study` at d3a812fd6626de1a2900c907667f9f727cf50d1c.

## n = 65 (N = 3969, K = 32, 1024 of 3969 directions in the span, 6 levels)

### 65.1 References and controls

| P | κ(P L) | κ(L) / κ(P L) |
| --- | --- | --- |
| P0, the raw residual | 3.2e5 | 1.0e0 |
| P4, Jacobi | 2.1e3 | 1.5e2 |
| P3b's ceiling: G on the span, Jacobi off it | 3.2e1 | 1.0e4 |
| format: G's HODLR form at rank 20 | 2.1e0 | 1.5e5 |
| format, with P3b's tail | 3.2e1 | 1.0e4 |
| no structure, 25 labels | 1.1e4 | 2.8e1 |
| no structure, 100 labels | 1.6e3 | 2.1e2 |
| no structure, 250 labels | 3.1e2 | 1.1e3 |

‖G − Gᵀ‖_F / ‖G‖_F = 3.9e-5.

| n_ℓ | undetermined part of G | left if G is symmetric |
| --- | --- | --- |
| 25 | 3.9e-1 | 3.1e-1 |
| 100 | 1.8e-1 | 1.5e-1 |
| 250 | 1.1e-1 | 9.0e-2 |

### 65.2 Sweeps of the in-structure fit (ρ = 1e-4)

| n_ℓ | sweeps | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span | fit, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 1 | 1.5e-4 | 6.6e-1 | 9.5e0 | 1.3e2 | singular | 1.4e15 | 1.1e4 | 0.1 |
| 25 | 5 | 1.3e-3 | 5.4e-1 | 4.5e0 | 4.9e1 | singular | 8.2e15 | 1.1e4 | 0.2 |
| 25 | 10 | 2.5e-3 | 5.1e-1 | 3.4e0 | 3.4e1 | singular | 2.7e16 | 1.1e4 | 0.4 |
| 25 | 20 | 3.8e-3 | 4.7e-1 | 2.6e0 | 2.4e1 | singular | 4.9e16 | 1.1e4 | 0.9 |
| 25 | 50 | 4.2e-3 | 4.2e-1 | 1.9e0 | 1.6e1 | singular | 7.0e16 | 1.2e4 | 1.3 |
| 25 | 100 | 3.4e-3 | 3.6e-1 | 1.4e0 | 1.1e1 | singular | 4.7e17 | 1.2e4 | 2.9 |
| 100 | 1 | 3.4e-2 | 4.1e-1 | 8.6e0 | 1.4e2 | singular | 2.0e7 | 1.2e4 | 0.5 |
| 100 | 5 | 3.1e-2 | 2.9e-1 | 3.9e0 | 5.2e1 | singular | 2.1e7 | 6.9e3 | 1.2 |
| 100 | 10 | 2.7e-2 | 2.6e-1 | 3.1e0 | 4.1e1 | singular | 3.0e7 | 6.2e3 | 3.5 |
| 100 | 20 | 2.3e-2 | 2.3e-1 | 2.5e0 | 3.2e1 | singular | 3.8e7 | 5.6e3 | 4.3 |
| 100 | 50 | 1.6e-2 | 1.6e-1 | 1.7e0 | 2.1e1 | singular | 2.9e7 | 4.1e3 | 10.5 |
| 100 | 100 | 8.6e-3 | 8.4e-2 | 9.1e-1 | 1.1e1 | singular | 2.5e7 | 2.6e3 | 24.2 |
| 250 | 1 | 1.0e-1 | 2.9e-1 | 7.4e0 | 1.3e2 | singular | 2.8e6 | 1.1e5 | 1.5 |
| 250 | 5 | 5.6e-2 | 1.7e-1 | 3.5e0 | 6.2e1 | singular | 1.2e7 | 2.8e4 | 4.1 |
| 250 | 10 | 5.0e-2 | 1.5e-1 | 2.9e0 | 5.2e1 | singular | 1.7e7 | 8.8e4 | 11.6 |
| 250 | 20 | 4.0e-2 | 1.2e-1 | 2.3e0 | 4.1e1 | singular | 1.1e7 | 4.6e6 | 16.8 |
| 250 | 50 | 2.2e-2 | 7.2e-2 | 1.4e0 | 2.3e1 | singular | 2.1e8 | 8.6e4 | 55.7 |
| 250 | 100 | 9.6e-3 | 3.0e-2 | 5.9e-1 | 9.8e0 | singular | 1.6e6 | 2.6e5 | 92.7 |

### 65.3 The fits (rank 20, 50 sweeps)

| n_ℓ | route | ρ | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span | fit, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | compress | 1e-8 | 7.3e-3 | 1.5e-1 | 3.9e-1 | 1.0e0 | singular | 2.6e19 | 1.2e4 | 0.0 |
| 25 | compress | 1e-6 | 7.3e-3 | 1.5e-1 | 3.9e-1 | 1.0e0 | singular | 8.4e18 | 1.2e4 | 0.1 |
| 25 | compress | 1e-4 | 7.3e-3 | 1.5e-1 | 3.9e-1 | 1.0e0 | singular | 8.5e18 | 1.2e4 | 0.0 |
| 25 | compress | 1e-2 | 7.9e-2 | 2.3e-1 | 4.2e-1 | 1.0e0 | singular | 3.9e18 | 8.9e3 | 0.2 |
| 25 | compress | 1e0 | 7.8e-1 | 8.3e-1 | 8.6e-1 | 1.0e0 | singular | 1.3e20 | 3.6e3 | 0.0 |
| 25 | in structure | 1e-8 | 4.6e-12 | 1.1e0 | 4.2e1 | 1.1e3 | singular | 2.5e13 | 1.1e4 | 1.7 |
| 25 | in structure | 1e-6 | 8.2e-7 | 7.2e-1 | 1.1e1 | 1.4e2 | singular | 3.2e15 | 1.1e4 | 1.6 |
| 25 | in structure | 1e-4 | 4.2e-3 | 4.2e-1 | 1.9e0 | 1.6e1 | singular | 7.0e16 | 1.2e4 | 2.0 |
| 25 | in structure | 1e-2 | 7.9e-2 | 2.3e-1 | 4.2e-1 | 1.0e0 | singular | 1.3e18 | 8.9e3 | 3.7 |
| 25 | in structure | 1e0 | 7.8e-1 | 8.3e-1 | 8.6e-1 | 1.0e0 | singular | 9.7e18 | 3.6e3 | 1.6 |
| 100 | compress | 1e-8 | 6.2e-3 | 2.0e-2 | 1.7e-1 | 1.0e0 | singular | 3.0e6 | 1.7e3 | 1.1 |
| 100 | compress | 1e-6 | 6.2e-3 | 2.0e-2 | 1.7e-1 | 1.0e0 | singular | 3.1e6 | 1.7e3 | 0.6 |
| 100 | compress | 1e-4 | 6.9e-3 | 2.2e-2 | 1.7e-1 | 1.0e0 | singular | 4.9e6 | 1.6e3 | 0.5 |
| 100 | compress | 1e-2 | 8.6e-2 | 1.1e-1 | 2.8e-1 | 1.0e0 | singular | 2.3e7 | 3.7e3 | 0.7 |
| 100 | compress | 1e0 | 8.3e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 1.2e10 | 2.7e5 | 0.4 |
| 100 | in structure | 1e-8 | 1.1e-5 | 8.0e-1 | 5.0e1 | 1.8e3 | singular | 6.3e8 | 1.6e3 | 12.0 |
| 100 | in structure | 1e-6 | 6.0e-4 | 4.8e-1 | 1.0e1 | 1.3e2 | singular | 8.8e7 | 1.6e3 | 9.4 |
| 100 | in structure | 1e-4 | 1.6e-2 | 1.6e-1 | 1.7e0 | 2.1e1 | singular | 2.9e7 | 4.1e3 | 9.8 |
| 100 | in structure | 1e-2 | 8.6e-2 | 1.1e-1 | 2.8e-1 | 1.0e0 | singular | 1.4e7 | 4.4e3 | 10.1 |
| 100 | in structure | 1e0 | 8.3e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 8.9e9 | 2.7e5 | 9.4 |
| 250 | compress | 1e-8 | 2.6e-3 | 4.6e-3 | 9.0e-2 | 1.0e0 | singular | 4.0e5 | 3.8e2 | 1.5 |
| 250 | compress | 1e-6 | 2.6e-3 | 4.6e-3 | 9.0e-2 | 1.0e0 | singular | 1.7e6 | 3.8e2 | 1.3 |
| 250 | compress | 1e-4 | 4.2e-3 | 7.4e-3 | 1.0e-1 | 1.0e0 | singular | 1.6e5 | 3.4e2 | 1.2 |
| 250 | compress | 1e-2 | 8.6e-2 | 9.6e-2 | 2.5e-1 | 1.0e0 | singular | 9.9e6 | 1.4e5 | 1.2 |
| 250 | compress | 1e0 | 8.3e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 4.9e8 | 3.2e7 | 1.2 |
| 250 | in structure | 1e-8 | 2.4e-4 | 6.6e-1 | 4.3e1 | 1.6e3 | singular | 4.9e8 | 3.1e2 | 29.4 |
| 250 | in structure | 1e-6 | 2.9e-3 | 3.0e-1 | 8.6e0 | 1.3e2 | singular | 1.1e6 | 8.3e2 | 27.9 |
| 250 | in structure | 1e-4 | 2.2e-2 | 7.2e-2 | 1.4e0 | 2.3e1 | singular | 2.1e8 | 8.6e4 | 26.7 |
| 250 | in structure | 1e-2 | 8.6e-2 | 9.6e-2 | 2.5e-1 | 1.0e0 | singular | 1.1e8 | 1.6e5 | 25.3 |
| 250 | in structure | 1e0 | 8.3e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 5.0e8 | 3.1e7 | 26.6 |

### 65.4 Relative error per level, at the ρ of least held-out error

| n_ℓ | route | ρ | 0 (2016) | 1 (1024) | 2 (512) | 3 (256) | 4 (128) | 5 (64) | leaves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| – | G at rank 20 | – | 5.2e-3 | 1.7e-3 | 3.4e-3 | 1.1e-3 | 9.9e-4 | 1.3e-4 | 0.0e0 |
| 25 | compress | 1e-8 | 5.2e-1 | 4.3e-1 | 3.7e-1 | 3.6e-1 | 2.6e-1 | 2.5e-1 | 3.9e-1 |
| 25 | in structure | 1e-2 | 4.6e-1 | 4.1e-1 | 4.1e-1 | 4.1e-1 | 3.0e-1 | 3.0e-1 | 4.8e-1 |
| 100 | compress | 1e-8 | 2.0e-1 | 1.8e-1 | 1.7e-1 | 1.5e-1 | 1.0e-1 | 1.0e-1 | 2.0e-1 |
| 100 | in structure | 1e-2 | 2.1e-1 | 1.8e-1 | 2.3e-1 | 2.3e-1 | 1.8e-1 | 1.9e-1 | 3.8e-1 |
| 250 | compress | 1e-8 | 8.8e-2 | 8.7e-2 | 9.5e-2 | 8.2e-2 | 5.3e-2 | 5.2e-2 | 1.2e-1 |
| 250 | in structure | 1e-4 | 2.0e0 | 1.6e0 | 1.3e0 | 1.3e0 | 1.2e0 | 1.5e0 | 1.3e0 |

Directions the labels excite on a block's columns: the singular values of the
inputs there above 1e-2 / 1e-4 of the largest, the mean over the level.

| n_ℓ | 0 (2016) | 1 (1024) | 2 (512) | 3 (256) | 4 (128) | 5 (64) | leaves |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 25 / 25 | 25 / 25 | 25 / 25 | 24 / 25 | 22 / 24 | 17 / 23 | 17 / 23 |
| 100 | 100 / 100 | 96 / 100 | 73 / 100 | 49 / 81 | 33 / 62 | 21 / 40 | 21 / 40 |
| 250 | 194 / 250 | 129 / 250 | 88 / 179 | 55 / 110 | 35 / 67 | 22 / 40 | 22 / 40 |

### 65.5 What the undetermined levels cost (n_ℓ = 250)

| route | levels 0–3 | other levels | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compress | fitted | fitted | 2.6e-3 | 4.6e-3 | 9.0e-2 | 1.0e0 | singular | 4.0e5 | 3.8e2 |
| compress | exact | fitted | 4.4e-3 | 4.6e-3 | 6.9e-2 | 1.1e0 | singular | 2.8e4 | 3.8e2 |
| compress | fitted | exact | 4.1e-3 | 3.9e-3 | 5.7e-2 | 3.3e-1 | 4.8e1 | 6.5e1 | 3.1e2 |
| in structure | fitted | fitted | 2.2e-2 | 7.2e-2 | 1.4e0 | 2.3e1 | singular | 2.1e8 | 8.6e4 |
| in structure | exact | fitted | 3.1e-1 | 2.9e-1 | 9.2e-1 | 1.3e1 | singular | 6.6e5 | 1.6e5 |
| in structure | fitted | exact | 3.0e-1 | 2.9e-1 | 1.1e0 | 1.3e1 | 3.9e5 | 7.9e4 | 5.4e6 |

### 65.6 Rank (n_ℓ = 250, at the ρ of 65.4)

| route | rank | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compress | 5 | 5.2e-3 | 5.7e-3 | 8.1e-2 | 1.0e0 | singular | 4.2e5 | 3.8e2 |
| compress | 10 | 3.4e-3 | 4.6e-3 | 8.4e-2 | 1.0e0 | singular | 3.7e5 | 3.9e2 |
| compress | 20 | 2.6e-3 | 4.6e-3 | 9.0e-2 | 1.0e0 | singular | 4.0e5 | 3.8e2 |
| compress | 40 | 1.9e-3 | 4.6e-3 | 9.6e-2 | 1.0e0 | singular | 1.4e6 | 3.5e2 |
| in structure | 5 | 2.4e-2 | 6.8e-2 | 1.3e0 | 2.3e1 | singular | 1.3e6 | 5.7e5 |
| in structure | 10 | 2.3e-2 | 7.1e-2 | 1.3e0 | 2.3e1 | singular | 1.1e6 | 1.4e5 |
| in structure | 20 | 2.2e-2 | 7.2e-2 | 1.4e0 | 2.3e1 | singular | 2.1e8 | 8.6e4 |
| in structure | 40 | 2.2e-2 | 7.2e-2 | 1.4e0 | 2.3e1 | singular | 7.9e6 | 7.6e7 |

### 65.7 In the Euclidean norm (w = 1)

| P | κ(P L) | κ(L) / κ(P L) |
| --- | --- | --- |
| P0, the raw residual | 3.3e5 | 1.0e0 |
| P4, Jacobi | 2.0e3 | 1.6e2 |
| P3b's ceiling: G on the span, Jacobi off it | 6.7e2 | 4.9e2 |
| format: G's HODLR form at rank 20 | 2.1e0 | 1.6e5 |
| format, with P3b's tail | 6.7e2 | 4.9e2 |
| no structure, 25 labels | 9.0e4 | 3.7e0 |
| no structure, 100 labels | 1.5e4 | 2.2e1 |
| no structure, 250 labels | 2.9e3 | 1.1e2 |

| n_ℓ | route | ρ | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span | fit, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | compress | 1e-8 | 8.4e-3 | 1.9e-1 | 4.3e-1 | 1.0e0 | singular | 3.3e20 | 9.5e4 | 0.0 |
| 25 | compress | 1e-6 | 8.4e-3 | 1.9e-1 | 4.3e-1 | 1.0e0 | singular | 5.2e19 | 9.5e4 | 0.0 |
| 25 | compress | 1e-4 | 8.5e-3 | 1.9e-1 | 4.3e-1 | 1.0e0 | singular | 9.3e19 | 9.4e4 | 0.0 |
| 25 | compress | 1e-2 | 8.7e-2 | 2.7e-1 | 4.5e-1 | 1.0e0 | singular | 4.1e19 | 7.8e4 | 0.0 |
| 25 | compress | 1e0 | 8.0e-1 | 8.6e-1 | 8.8e-1 | 1.0e0 | singular | 1.1e20 | 2.3e4 | 0.0 |
| 25 | in structure | 1e-8 | 2.0e-12 | 1.1e0 | 4.1e1 | 1.2e3 | singular | 1.2e13 | 9.0e4 | 1.2 |
| 25 | in structure | 1e-6 | 5.1e-7 | 7.1e-1 | 1.1e1 | 1.4e2 | singular | 7.3e14 | 9.0e4 | 1.2 |
| 25 | in structure | 1e-4 | 3.7e-3 | 4.5e-1 | 1.8e0 | 1.4e1 | singular | 1.0e17 | 9.0e4 | 1.1 |
| 25 | in structure | 1e-2 | 8.7e-2 | 2.7e-1 | 4.5e-1 | 1.0e0 | singular | 4.8e18 | 7.7e4 | 1.1 |
| 25 | in structure | 1e0 | 8.0e-1 | 8.6e-1 | 8.8e-1 | 1.0e0 | singular | singular | 2.3e4 | 1.1 |
| 100 | compress | 1e-8 | 7.3e-3 | 2.6e-2 | 1.9e-1 | 1.0e0 | singular | 3.4e7 | 1.7e4 | 0.4 |
| 100 | compress | 1e-6 | 7.3e-3 | 2.6e-2 | 1.9e-1 | 1.0e0 | singular | 3.4e7 | 1.7e4 | 0.4 |
| 100 | compress | 1e-4 | 7.9e-3 | 2.8e-2 | 1.9e-1 | 1.0e0 | singular | 5.1e7 | 1.7e4 | 0.4 |
| 100 | compress | 1e-2 | 9.7e-2 | 1.3e-1 | 2.9e-1 | 1.0e0 | singular | 1.1e8 | 2.6e4 | 0.4 |
| 100 | compress | 1e0 | 8.5e-1 | 8.6e-1 | 8.8e-1 | 1.0e0 | singular | 4.9e9 | 1.4e6 | 0.4 |
| 100 | in structure | 1e-8 | 1.2e-5 | 7.9e-1 | 4.6e1 | 1.7e3 | singular | 6.2e8 | 1.5e4 | 8.9 |
| 100 | in structure | 1e-6 | 5.0e-4 | 4.9e-1 | 9.5e0 | 1.2e2 | singular | 2.6e8 | 1.5e4 | 9.1 |
| 100 | in structure | 1e-4 | 1.4e-2 | 1.7e-1 | 1.5e0 | 1.8e1 | singular | 6.2e7 | 2.0e4 | 9.2 |
| 100 | in structure | 1e-2 | 9.7e-2 | 1.3e-1 | 2.9e-1 | 1.0e0 | singular | 4.2e8 | 3.0e4 | 9.2 |
| 100 | in structure | 1e0 | 8.5e-1 | 8.6e-1 | 8.8e-1 | 1.0e0 | singular | 5.5e9 | 1.4e6 | 9.4 |
| 250 | compress | 1e-8 | 3.1e-3 | 5.8e-3 | 9.7e-2 | 1.0e0 | singular | 8.8e5 | 3.3e3 | 1.3 |
| 250 | compress | 1e-6 | 3.1e-3 | 5.9e-3 | 9.7e-2 | 1.0e0 | singular | 9.9e5 | 3.3e3 | 1.3 |
| 250 | compress | 1e-4 | 4.7e-3 | 8.9e-3 | 1.1e-1 | 1.0e0 | singular | 2.8e6 | 3.3e3 | 1.3 |
| 250 | compress | 1e-2 | 9.6e-2 | 1.1e-1 | 2.6e-1 | 1.0e0 | singular | 1.0e9 | 5.7e6 | 1.3 |
| 250 | compress | 1e0 | 8.6e-1 | 8.6e-1 | 8.8e-1 | 1.0e0 | singular | 1.0e9 | 1.3e7 | 1.3 |
| 250 | in structure | 1e-8 | 2.6e-4 | 6.7e-1 | 3.8e1 | 1.5e3 | singular | 8.2e8 | 2.9e3 | 30.6 |
| 250 | in structure | 1e-6 | 2.6e-3 | 3.2e-1 | 8.2e0 | 1.3e2 | singular | 2.8e6 | 3.7e3 | 27.0 |
| 250 | in structure | 1e-4 | 2.0e-2 | 7.2e-2 | 1.2e0 | 1.9e1 | singular | 3.1e6 | 3.1e5 | 30.9 |
| 250 | in structure | 1e-2 | 9.6e-2 | 1.1e-1 | 2.6e-1 | 1.0e0 | singular | 1.7e8 | 6.3e6 | 30.1 |
| 250 | in structure | 1e0 | 8.6e-1 | 8.6e-1 | 8.8e-1 | 1.0e0 | singular | 1.0e9 | 1.2e7 | 28.8 |

n = 65 took 991 s.

## n = 129 (N = 16129, K = 64, 4096 of 16129 directions in the span, 8 levels)

### 129.1 References and controls

| P | κ(P L) | κ(L) / κ(P L) |
| --- | --- | --- |
| P0, the raw residual | 5.2e6 | 1.0e0 |
| P4, Jacobi | 8.5e3 | 6.0e2 |
| P3b's ceiling: G on the span, Jacobi off it | 6.3e1 | 8.2e4 |
| format: G's HODLR form at rank 20 | 4.3e0 | 1.2e6 |
| format, with P3b's tail | 6.3e1 | 8.2e4 |
| no structure, 25 labels | 9.9e4 | 5.2e1 |
| no structure, 100 labels | 1.5e4 | 3.5e2 |
| no structure, 250 labels | 3.2e3 | 1.6e3 |

‖G − Gᵀ‖_F / ‖G‖_F = 6.2e-6.

| n_ℓ | undetermined part of G | left if G is symmetric |
| --- | --- | --- |
| 25 | 4.0e-1 | 3.1e-1 |
| 100 | 1.9e-1 | 1.5e-1 |
| 250 | 1.1e-1 | 9.5e-2 |

### 129.2 Sweeps of the in-structure fit (ρ = 1e-4)

| n_ℓ | sweeps | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span | fit, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 250 | 1 | 9.7e-2 | 3.0e-1 | 9.8e0 | 2.5e2 | singular | 4.2e9 | 8.3e6 | 7.5 |
| 250 | 5 | 7.1e-2 | 2.1e-1 | 4.9e0 | 1.2e2 | singular | 8.3e8 | 5.1e5 | 21.8 |
| 250 | 10 | 6.3e-2 | 1.9e-1 | 4.1e0 | 9.5e1 | singular | 1.7e9 | 2.5e7 | 38.2 |
| 250 | 20 | 5.0e-2 | 1.6e-1 | 3.3e0 | 7.3e1 | singular | 2.5e9 | 1.0e7 | 66.5 |
| 250 | 50 | 2.7e-2 | 9.1e-2 | 1.8e0 | 4.1e1 | singular | 1.1e9 | 9.0e7 | 155.3 |
| 250 | 100 | 1.4e-2 | 4.5e-2 | 9.4e-1 | 2.1e1 | singular | 6.8e8 | 5.0e6 | 343.5 |

### 129.3 The fits (rank 20, 50 sweeps)

| n_ℓ | route | ρ | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span | fit, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | compress | 1e-8 | 7.3e-3 | 1.5e-1 | 4.0e-1 | 1.0e0 | singular | 1.4e20 | 1.0e5 | 0.8 |
| 25 | compress | 1e-6 | 7.3e-3 | 1.5e-1 | 4.0e-1 | 1.0e0 | singular | 2.1e20 | 1.0e5 | 0.3 |
| 25 | compress | 1e-4 | 7.3e-3 | 1.5e-1 | 4.0e-1 | 1.0e0 | singular | 1.9e20 | 1.0e5 | 0.3 |
| 25 | compress | 1e-2 | 7.9e-2 | 2.4e-1 | 4.3e-1 | 1.0e0 | singular | 5.0e20 | 7.7e4 | 0.2 |
| 25 | compress | 1e0 | 7.8e-1 | 8.3e-1 | 8.6e-1 | 1.0e0 | singular | 3.3e20 | 1.3e4 | 0.2 |
| 25 | in structure | 1e-8 | 6.4e-12 | 1.0e0 | 1.0e2 | 3.2e3 | singular | 4.2e18 | 9.9e4 | 7.4 |
| 25 | in structure | 1e-6 | 9.9e-7 | 7.2e-1 | 1.4e1 | 2.7e2 | singular | 1.6e18 | 9.9e4 | 7.5 |
| 25 | in structure | 1e-4 | 4.9e-3 | 4.9e-1 | 2.5e0 | 3.2e1 | singular | 2.2e18 | 9.9e4 | 8.4 |
| 25 | in structure | 1e-2 | 7.9e-2 | 2.4e-1 | 4.3e-1 | 1.0e0 | singular | 9.8e18 | 7.7e4 | 8.5 |
| 25 | in structure | 1e0 | 7.8e-1 | 8.3e-1 | 8.6e-1 | 1.0e0 | singular | 1.2e20 | 1.3e4 | 9.1 |
| 100 | compress | 1e-8 | 6.4e-3 | 2.1e-2 | 1.8e-1 | 1.0e0 | singular | 1.1e9 | 1.7e4 | 3.2 |
| 100 | compress | 1e-6 | 6.4e-3 | 2.1e-2 | 1.8e-1 | 1.0e0 | singular | 1.4e9 | 1.7e4 | 3.1 |
| 100 | compress | 1e-4 | 7.1e-3 | 2.3e-2 | 1.8e-1 | 1.0e0 | singular | 5.6e8 | 1.6e4 | 4.5 |
| 100 | compress | 1e-2 | 8.7e-2 | 1.1e-1 | 2.8e-1 | 1.0e0 | singular | 5.4e9 | 1.4e4 | 4.6 |
| 100 | compress | 1e0 | 8.3e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 1.7e12 | 4.1e5 | 4.9 |
| 100 | in structure | 1e-8 | 1.9e-5 | 8.1e-1 | 1.0e2 | 3.0e3 | singular | 1.1e10 | 1.5e4 | 79.0 |
| 100 | in structure | 1e-6 | 9.1e-4 | 4.9e-1 | 1.3e1 | 2.5e2 | singular | 2.2e9 | 1.5e4 | 79.6 |
| 100 | in structure | 1e-4 | 1.9e-2 | 2.1e-1 | 2.2e0 | 3.7e1 | singular | 6.4e9 | 4.0e4 | 74.9 |
| 100 | in structure | 1e-2 | 8.7e-2 | 1.1e-1 | 2.8e-1 | 1.0e0 | singular | 1.5e10 | 1.8e4 | 85.5 |
| 100 | in structure | 1e0 | 8.3e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 9.6e11 | 4.1e5 | 59.3 |
| 250 | compress | 1e-8 | 2.9e-3 | 5.1e-3 | 1.0e-1 | 1.0e0 | singular | 1.2e7 | 4.1e3 | 8.3 |
| 250 | compress | 1e-6 | 2.9e-3 | 5.1e-3 | 1.0e-1 | 1.0e0 | singular | 2.6e7 | 4.1e3 | 7.4 |
| 250 | compress | 1e-4 | 4.4e-3 | 7.7e-3 | 1.1e-1 | 1.0e0 | singular | 2.5e7 | 3.7e3 | 7.3 |
| 250 | compress | 1e-2 | 8.6e-2 | 9.6e-2 | 2.5e-1 | 1.0e0 | singular | 1.4e9 | 1.7e5 | 9.5 |
| 250 | compress | 1e0 | 8.4e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 8.9e9 | 7.6e6 | 6.6 |
| 250 | in structure | 1e-8 | 2.2e-4 | 6.8e-1 | 9.3e1 | 2.6e3 | singular | 2.9e9 | 3.2e3 | 205.4 |
| 250 | in structure | 1e-6 | 3.8e-3 | 3.2e-1 | 1.1e1 | 2.6e2 | singular | 8.0e8 | 6.4e3 | 183.4 |
| 250 | in structure | 1e-4 | 2.7e-2 | 9.1e-2 | 1.8e0 | 4.1e1 | singular | 1.1e9 | 9.0e7 | 179.1 |
| 250 | in structure | 1e-2 | 8.6e-2 | 9.6e-2 | 2.5e-1 | 1.0e0 | singular | 6.4e8 | 3.9e5 | 196.4 |
| 250 | in structure | 1e0 | 8.4e-1 | 8.4e-1 | 8.6e-1 | 1.0e0 | singular | 8.9e9 | 7.7e6 | 214.0 |

### 129.4 Relative error per level, at the ρ of least held-out error

| n_ℓ | route | ρ | 0 (8128) | 1 (4096) | 2 (2048) | 3 (1024) | 4 (512) | 5 (256) | 6 (128) | 7 (64) | leaves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| – | G at rank 20 | – | 6.8e-3 | 2.5e-3 | 5.7e-3 | 3.0e-3 | 2.6e-3 | 5.3e-4 | 6.5e-4 | 8.9e-5 | 0.0e0 |
| 25 | compress | 1e-8 | 5.2e-1 | 4.4e-1 | 3.7e-1 | 3.6e-1 | 2.6e-1 | 2.6e-1 | 2.8e-1 | 3.1e-1 | 4.8e-1 |
| 25 | in structure | 1e-2 | 4.7e-1 | 4.1e-1 | 4.1e-1 | 4.1e-1 | 3.0e-1 | 3.0e-1 | 3.7e-1 | 4.0e-1 | 5.7e-1 |
| 100 | compress | 1e-8 | 2.1e-1 | 1.9e-1 | 1.8e-1 | 1.6e-1 | 1.1e-1 | 1.1e-1 | 1.0e-1 | 1.2e-1 | 2.7e-1 |
| 100 | in structure | 1e-2 | 2.2e-1 | 1.9e-1 | 2.4e-1 | 2.4e-1 | 1.8e-1 | 2.0e-1 | 2.5e-1 | 2.9e-1 | 4.7e-1 |
| 250 | compress | 1e-8 | 9.5e-2 | 9.4e-2 | 1.0e-1 | 8.9e-2 | 5.8e-2 | 5.8e-2 | 5.6e-2 | 6.3e-2 | 1.8e-1 |
| 250 | in structure | 1e-4 | 2.3e0 | 2.0e0 | 1.6e0 | 1.5e0 | 1.6e0 | 1.6e0 | 1.8e0 | 2.8e0 | 1.7e0 |

Directions the labels excite on a block's columns: the singular values of the
inputs there above 1e-2 / 1e-4 of the largest, the mean over the level.

| n_ℓ | 0 (8128) | 1 (4096) | 2 (2048) | 3 (1024) | 4 (512) | 5 (256) | 6 (128) | 7 (64) | leaves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 25 / 25 | 25 / 25 | 25 / 25 | 25 / 25 | 25 / 25 | 23 / 25 | 19 / 24 | 14 / 23 | 14 / 23 |
| 100 | 100 / 100 | 100 / 100 | 91 / 100 | 69 / 100 | 51 / 94 | 35 / 78 | 24 / 64 | 16 / 41 | 16 / 41 |
| 250 | 219 / 250 | 147 / 250 | 112 / 250 | 79 / 219 | 56 / 167 | 37 / 113 | 25 / 69 | 17 / 41 | 17 / 41 |

### 129.5 What the undetermined levels cost (n_ℓ = 250)

| route | levels 0–5 | other levels | misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compress | fitted | fitted | 2.9e-3 | 5.1e-3 | 1.0e-1 | 1.0e0 | singular | 1.2e7 | 4.1e3 |
| compress | exact | fitted | 5.6e-3 | 5.8e-3 | 7.4e-2 | 1.3e0 | singular | 2.6e7 | 4.3e3 |
| compress | fitted | exact | 5.3e-3 | 4.7e-3 | 6.8e-2 | 6.9e-1 | 2.8e2 | 3.0e2 | 3.3e3 |
| in structure | fitted | fitted | 2.7e-2 | 9.1e-2 | 1.8e0 | 4.1e1 | singular | 1.1e9 | 9.0e7 |
| in structure | exact | fitted | 4.0e-1 | 4.0e-1 | 1.1e0 | 2.1e1 | singular | 8.4e7 | 1.6e6 |
| in structure | fitted | exact | 4.0e-1 | 3.9e-1 | 1.5e0 | 2.6e1 | 2.6e6 | 1.2e6 | 3.8e6 |

n = 129 took 6569 s.
