# CL5.1c Laplace datasets and loader: generation

2026-12-09, the Mac (M2 Pro; host f64, `--release --features datagen`). Plan:
`docs/laplace3d/tasks/CL5.1c.md`. Code: `pde/poisson/laplace_dataset3d.rs`,
`examples/generate/laplace3d.rs`. Command:
`cargo run --release --features datagen --example generate_laplace3d -- 33`
(at commit 9aad748; the numbers are the sidecars').

Labels: the closed-form harmonic extension (CL5.1a); label check: A3 with the discrete
lifting (CL5.1b) against it, relative CC-L², enforced at 1e-7 from n = 65 (the author's
answer to CL5.1b's Q1, 2026-12-09); error 2: the transfer round trip of u at s = n − 1, d = 2.

| n | K | split | N | label check max / mean | error 2 max / mean | time | size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | 16 | train | 1000 | 4.6e-6 / 3.0e-6 (recorded) | 8.7e-3 / 5.6e-3 | 3.2 s | 575 MB |
| 33 | 16 | test | 200 | 4.5e-6 / 3.0e-6 (recorded) | 8.1e-3 / 5.6e-3 | 0.7 s | 115 MB |
| 65 | 32 | one sample (seed 0) | 1 | 9.4e-9 (enforced, ≤ 1e-7) | | | |

- n = 33's label check is CL5.1b's 7.6e-6 max at K = 16 (seed 3) seen on 1,200 seeds:
  the face modes' boundary layers are not resolved at n = 33. It is recorded, not enforced,
  as Poisson's stage 1; n = 33 is for tests and Mac runs only.
- The n = 65 row is
  `cargo test --release --features datagen --lib neural_operators::pde::poisson::laplace_dataset3d::tests::label_check_passes_at_n65 -- --exact --ignored --nocapture`.
  The n = 65 splits are generated on the VM on the author's go (D8); at n = 33's speed they
  would take minutes on the Mac.
- ε_K of g at K = 16 is 1.86e-2 (the 2D table, CL5.1a), as the sidecars record.
- The sidecars record `convention_version` 3: CONVENTIONS version 4 waits for the author's
  sign-off (the PR's Q2); the files' layout does not depend on it.
