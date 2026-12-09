# CL5.1c Laplace datasets and loader: generation

2026-12-09, the Mac (M2 Pro; host f64, `--release --features datagen`). Plan:
`docs/laplace3d/tasks/CL5.1c.md`. Code: `pde/poisson/laplace_dataset3d.rs`,
`examples/generate/laplace3d.rs`. Command:
`cargo run --release --features datagen --example generate_laplace3d -- 33 65`
(at commit e5145ff, CONVENTIONS version 4; the numbers are the sidecars'). n = 65 on the Mac
on the author's go (2026-12-09), not the VM: 70.6 s wall for both n (`/usr/bin/time`),
2.25 GB peak resident; the files are copied to the VM for CL5.1e.

Labels: the closed-form harmonic extension (CL5.1a); label check: A3 with the discrete
lifting (CL5.1b) against it, relative CC-L², enforced at 1e-7 from n = 65 (the author's
answer to CL5.1b's Q1, 2026-12-09); error 2: the transfer round trip of u at s = n − 1, d = 2.

| n | K | split | N | label check max / mean | error 2 max / mean | time | size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | 16 | train | 1000 | 4.6e-6 / 3.0e-6 (recorded) | 8.7e-3 / 5.6e-3 | 3.8 s | 575.0 MB |
| 33 | 16 | test | 200 | 4.5e-6 / 3.0e-6 (recorded) | 8.1e-3 / 5.6e-3 | 0.7 s | 115.0 MB |
| 65 | 32 | train | 1000 | 1.6e-8 / 1.0e-8 (enforced, ≤ 1e-7) | 2.9e-3 / 1.8e-3 | 35.5 s | 4394.0 MB (zip64) |
| 65 | 32 | test | 200 | 1.6e-8 / 1.0e-8 (enforced, ≤ 1e-7) | 2.6e-3 / 1.8e-3 | 7.1 s | 878.8 MB |

Worst label check at n = 65 (recomputed sample by sample with `Laplace3d::sample` in a
one-off release test, not committed; it matches the sidecars' max): train seed 974,
1.578e-8; test seed 1,000,049 (sample 49), 1.590e-8. Every sample passes 1e-7 by a factor
of 6; none would pass Poisson's 1e-8.

- n = 33's label check is CL5.1b's 7.6e-6 max at K = 16 (seed 3) seen on 1,200 seeds:
  the face modes' boundary layers are not resolved at n = 33. It is recorded, not enforced,
  as Poisson's stage 1; n = 33 is for tests and Mac runs only.
- One n = 65 sample (seed 0) checks at 9.4e-9 in
  `cargo test --release --features datagen --lib neural_operators::pde::poisson::laplace_dataset3d::tests::label_check_passes_at_n65 -- --exact --ignored --nocapture`.
- The n = 65 mean label check, 1.0e-8, is CL5.1b's 9.7e-9 (seed 3) across seeds: the
  K = 32 face modes' boundary layers at n = 65 (CL5.1b).
- ε_K of g at K = 16 is 1.86e-2 (the 2D table, CL5.1a), as the sidecars record.
- The sidecars record `convention_version` 4 (signed off 2026-12-09); n = 33 was
  regenerated after the bump; its label check and error 2 are those of the first run at
  9aad748 to the printed digits.
