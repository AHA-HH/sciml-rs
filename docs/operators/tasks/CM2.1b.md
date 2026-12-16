# CM2.1b TFNO in the FNO

Started 2026-12-09 on `operators/cm2-1b`. Roadmap: CM2.1b (M2), under CM2.1. Proposal: §10
(CM2.1); §1.4 and §2 (constraints); D3, D5. The split and CM2.1a's record:
`docs/operators/tasks/CM2.1.md`.

*Needs:* CM2.1a (merged 2026-12-09, #241). CM2.1's *Needs: M1* waived by the author
2026-12-08. No second model kind (the author's decision of 2026-12-08, CM2.1's question 2),
so CM0.8 does not come first (the author's go of 2026-12-09).

## Goal
2.0.0's `TFNO` (its `FNO` with `factorization="Tucker"`, `rank=0.1`) built, run and trained
by the crate's `FNO`: `FNOConfig::factorization` and `rank`, and the preset
`FNOConfig::with_tfno_defaults`, saved under kind `"fno"`.

## Acceptance (roadmap *Done when*, verbatim)
2.0.0's 2D `TFNO` against a fixture, output and gradients, within D3 in f32; FNO outputs
unchanged bit for bit.

"Gradients" is read as every parameter of the model: the gradient of `Σ probe · output`
with respect to each 2.0.0 parameter (lifting, every layer's Tucker core and factors, bias,
skips, channel MLPs, projection), compared through the load map.

## Read first
- 2.0.0 `models/fno.py`: `FNO(factorization=None, rank=1.0, fixed_rank_modes=False,
  implementation="factorized", decomposition_kwargs={})` passed through `FNOBlocks` to one
  `SpectralConv` per layer; `class TFNO(FNO)` sets `factorization="Tucker"` and
  `rank=0.1` by `setdefault`, nothing else.
- `models/fno/mod.rs` (`FNOConfig`, `with_neuralop_defaults`, `init`'s `conv`),
  `layers/spectral_convolution/{mod,factorized}.rs` (CM2.1a), `optim/galore.rs`
  (`ComplexTensor`, `GaLoreMatrix`), `tests/parity_common/{mod,fno,factorized}.rs`,
  `tools/parity/generate_factorized.py`, `examples/train/poisson.rs` (`FNO_PRESET`).

## Changes
1. **F2 first, its own commit** (CM2.1a's code-quality finding): `utils/complex.rs` (new),
   `ComplexTensor<D>` moved from `optim/galore.rs` (re-exported there, so its users and
   tests are unchanged), with `mul` (elementwise), `matmul` and `reshape`;
   `GaLoreMatrix::matmul` for `ComplexTensor<2>` and `factorized.rs` use them, the tuple
   `Complex<D>` and its helpers removed; `FactorizedWeight::reconstruct` returns a
   `ComplexTensor<R>`. The products keep their operation order, so GaLore and the factorised
   layer give the same bits.
2. **F6** (tests only): `tests/parity_common/factorized.rs`'s `tensor`, `rel_max` and
   `to_corners` through the shared harness: `Fixture::data`, a host-array core of
   `rel_max_error` (`rel_max_error_host`), and `to_corners` / `to_centred` in
   `parity_common/mod.rs`, `centred_to_corners` slicing `to_corners`' result per axis.
3. **The FNO**: `FNOConfig::factorization: Option<Factorization>` and `rank: Option<f64>`
   (`None`: the dense FNO, and rank 1.0, 2.0.0's `FNO` default); `init` builds each layer
   with `SpectralConv::new_factorized(width, width, stored, f, rank)` (2.0.0's
   `init_std="auto"`, tltorch's draw: `spectral_init` applies to dense weights only), then
   `with_precision` and `with_modes` as today; it panics for `separable` with a
   factorisation (2.0.0's separable factorised weight is not in CM2.1a).
   `FNOConfig::with_tfno_defaults()`: `with_neuralop_defaults()` with Tucker and rank 0.1.
   (As built: no `SpectralConv::factorized()` accessor; the parity test reads every
   parameter's gradient by its Burn path with a `ModuleVisitor`, so no public API was added
   for it.)
4. **The example**: `train_poisson`'s `FNO_PRESET=tfno` (the TFNO preset, run name
   `_tfno`), beside `neuralop`.
5. **The fixture**: `generate_factorized.py` writes `tfno2d_{f32,f64}`: 2.0.0's
   `TFNO(n_modes=(8, 8), in=1, out=1, hidden=8, n_layers=2)` on (2, 1, 32, 32), the
   output and the gradient of every parameter (`grad.<name>`, complex by `view_as_real`),
   as the CM2.1a fixtures; the f64 fixture for the `#[ignore]`d binary.
6. Docs: `CLAUDE.md`'s Layout, `feature-matrix.md` (`TFNO`, `FNO`'s factorisation options),
   `tools/parity/README.md`, the roadmap and progress.

## Tests that prove it
- `tests/parity_tfno.rs` (new): the fixture loaded into `FNOConfig::with_tfno_defaults()`'s
  `FNO` through `parity_common/fno.rs`'s map (each layer's Tucker core and factors, the
  factors' mode rows in corner order, D5), on the autodiff device: the output and every
  parameter's gradient within D3 (1e-5, f32). `tests/parity_tfno_f64.rs` `#[ignore]`d (Flex's
  f32 twiddles, as every f64 parity binary), its error recorded.
- Unit (`models/fno/tests/`): `with_tfno_defaults` is the neuralop preset plus Tucker and
  0.1; a factorised FNO's layers hold Tucker weights of tensorly's ranks for the stored
  modes (`tucker_ranks`); a saved TFNO config loads back with its factorisation (kind
  `"fno"`); `separable` with a factorisation panics; a config without the fields (today's
  saved files) loads as `None`.
- Unit (`layers/spectral_convolution/tests.rs`): f16 through the factorised layer, Tucker,
  CP and TT with `BlockPrecision::Half` against the same weights in f32, within CM1.7g's
  2e-3 (CM1.7h's probe: 1.5e-3, 8.1e-4, 1.2e-3).
- F2: `parity_galore*` and every GaLore unit test unchanged and passing; `parity_factorized`
  unchanged. F6: the factorised parity unchanged in its errors.
- Constraint 1: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (separate target
  dirs); the existing FNO tests unedited.

## Checks
`/verify` (fmt, clippy default / `--examples` / `--all-targets` / datagen, `cargo test`,
`cargo test --features datagen`, `cargo doc`), `fno_bit_identity` against `main`. The
spectral layer's forward is unchanged in behaviour but `factorized.rs`'s reconstruction is
rewritten on `ComplexTensor`: `--features metal` `gpu_parity`, `parity_factorized`,
`parity_tfno` and the layer's unit tests.

## VM runs
None.

## Constraints and risks
- Constraint 1: the dense FNO's `init` path is unchanged when `factorization` is `None`
  (the new fields default to `None`, read only in the factorised branch); the bit-identity
  dumps show it.
- GaLore's outputs: `ComplexTensor` moved, not changed; its parity and unit tests run.
- Not in scope: `fixed_rank_modes`, `decomposition_kwargs`, an integer or tuple `rank`,
  separable factorised weights (2.0.0 options; the matrix says "missing"); a direct
  factorised contraction (CM2.1's decision).

## As built
- The gradient check (`tests/parity_common/fno.rs`, `check_with_gradients`) walks the load
  map backwards: for each 2.0.0 parameter, the crate parameters the map loaded it into (by
  Burn path, through a `ModuleVisitor`), un-taken (a complex one stacked from its two parts,
  a transposed one transposed back), a Tucker factor of a non-last mode axis rolled back to
  centred order, then reshaped to 2.0.0's shape and compared. `load_into` already asserts
  the map covers every fixture parameter, so no gradient is skipped.
- Burn names the enum module's parameters after the variant:
  `conv.<l>.factorized.Tucker.{core,factors.<k>}.{re,im}`.
- The f16 test drives each factorised layer (Tucker, CP, TT, 2D, rank 0.5) with
  `BlockPrecision::Half`; the forward reconstructs in f32, then the dense path rounds.

- Code-quality review (APPROVE with findings, B+), fixed: F1 one table of a factorised
  weight's parameters (`parity_common::factorized_params`, its 2.0.0 names, Burn paths and
  mode axes, with `complex_to_fixture`) for the layer's and the FNO's parity, CP and TT FNO
  cases now needing only a `Case`; F2 the conv bias handled once in `convert` and `map`; F3
  `rank` without `factorization` panics at `init` (2.0.0 ignores it); F4 `ComplexTensor` at
  one public path, `utils::complex` (the re-export of change 1 dropped, three GaLore test
  imports moved); F6 this record. F5 (the `#[allow(dead_code)]`s of the `#[path]` harness)
  kept, the harness's pattern (CM0.9).
- `mul` is `std::ops::Mul` for `ComplexTensor` (clippy rejects an inherent `mul`).

- Plan review (on `c59ca28`): PASS. Open, for the resumed task: (3) `FNOConfig::init`'s
  panics omit a non-positive `rank`; (4) the round-trip test parses `to_string()`, which has
  no `kind`, so it shows "absent reads as fno", not that a saved TFNO is written as
  `"fno"` (a `RunDir::save_configs` round trip would); (5) the preset test restates the
  implementation; (6) `config.rs`'s added `fno_block_precision` assert is CM1.7g's, a
  drive-by to drop; (7) `tfno2d`'s counts are even and use no `max_n_modes`, so odd counts
  and `with_modes` are shown only by CM2.1a's layer fixtures (a second TFNO fixture, odd and
  under `max_n_modes`, would show them whole-model); (8) the f64 error recorded here
  (4.343e-9).
  Resolved 2026-12-10 after the pause: 3 (the panics list names a non-positive rank), 4 (the
  test writes the config through `Tagged`, as `RunDir::save_configs` does, and checks
  `"kind": "fno"` comes first), 6 (the assert dropped), 8 (recorded); 5 kept (the preset is
  defined as the neuralop preset plus two options, so the test pins that definition); 7 to
  CM1.9b's roadmap line.

## Pending runs
None. Paused 2026-12-09 by the author (M1 gate #248, Q4) for CM1.9a; resumed 2026-12-10 with
`origin/main` (CM1.9a's dumps included) merged in, `/verify` run on the merged head
(`8a2520c`, which #249 merged), M2 Pro: fmt; clippy default, `--examples`, `--all-targets`;
`cargo doc`; `cargo test` (all binaries pass, the library 614); `fno_bit_identity --ignored`
in release on the branch and on `main` (`77f07f7`, its own target dir): seven dumps `cmp`
equal; `--features metal`: `gpu_parity` 9, `parity_factorized` 3, `parity_tfno` 1,
`parity_spectral_conv` 11, `parity_fno` 34, all passed. Not run: the datagen jobs (no
`datagen` code touched; CI runs them).

## Open questions
None.
