# CM2.1 TFNO

Started 2026-12-08 on `operators/cm2-1`. Roadmap: CM2.1 (M2). Proposal: §10 (CM2.1); §1.4
and §2 (constraints); §6.2 (the registry); D3, D5.

*Needs: M1* waived by the author 2026-12-08 (M1's last task CM1.7h runs in parallel in
`training/`; TFNO has no code dependency on it). D6 (the order of M2 and M3) is otherwise
kept for the M1 gate, as for CM2.4.

## Goal
2.0.0's factorised spectral weights (`factorization="tucker" | "cp" | "tt"`, `rank`) in the
crate's `SpectralConv` and `FNO`, so that 2.0.0's `TFNO` (`FNO` with Tucker, rank 0.1) is
built, run and trained here, matching 2.0.0 in output and gradient.

## Split (over the size rule: about 1,400 lines, four modules)
- **CM2.1a The factorised layer.** `layers/spectral_convolution/factorized.rs`: Tucker, CP
  and TT weights for the dense (non-separable) layer: tensorly's rank rule for a fractional
  or integer rank, tltorch's initialisation, the reconstruction to the dense weight in
  corner order (D5); `SpectralConv::new_factorized`. *Done when:* the layer against 2.0.0
  fixtures (2D Tucker, CP, TT; 3D Tucker; one `n_modes` below `max_n_modes`), output and
  gradients with respect to every factor, within D3 in f32 (f64 `#[ignore]`d as CM1.2's,
  Flex's f32 twiddles, its error recorded); the rank rule against tensorly's ranks for a
  table of shapes; `fno_bit_identity`'s dumps equal `main`'s. *Needs:* CM1.2, CM0.5, M1
  waived as above.
- **CM2.1b TFNO in the FNO.** `FNOConfig::factorization` and `rank` (each `None` today's
  dense FNO), `FNOConfig::with_tfno_defaults` (2.0.0's `TFNO`: Tucker, rank 0.1, over the
  neuralop preset); the whole `TFNO` (2D) against 2.0.0, output and gradients, within D3;
  `train_poisson`'s `FNO_PRESET=tfno`; no second registry kind (question 2, signed off). *Needs:* CM2.1a.

This PR is CM2.1a; CM2.1b gets its own branch and PR.

## Acceptance (CM2.1a)
As its *Done when* above. The roadmap line's "factorised and reconstructed contractions,
with gradient parity": both of 2.0.0's `implementation`s are fixtured and matched (question
1).

## Read first
- 2.0.0 `layers/spectral_convolution.py` (read 2026-12-08): `weight_shape = (in, out,
  *max_n_modes)` with the last mode count `n // 2 + 1`, centred on the non-last axes;
  `FactorizedTensor.new(shape, rank, factorization, fixed_rank_modes, dtype=cfloat)` then
  `normal_(0, init_std)`; the forward slices the factorised weight (`weight[slices_w]`,
  tltorch slices the factors) and contracts with `_contract_{dense,tucker,cp,tt}`
  (`implementation="factorized"`, the `FNO`'s default) or reconstructs (`"reconstructed"`,
  the layer's default).
- tltorch 0.5.0 `factorized_tensors/factorized_tensors.py`: `TuckerTensor` (`core` of the
  ranks, `factors.factor_k` `(n_k, r_k)`), `CPTensor` (`weights` `(r,)`, `factors.factor_k`
  `(n_k, r)`), `TTTensor` (`factors.factor_k` `(r_k, n_k, r_{k+1})`, `r_0 = r_D = 1`);
  `normal_`: Tucker every part N(0, (σ/∏√r_k)^(1/(D+1))), CP weights 1 and factors
  N(0, (σ/√r)^(1/D)), TT N(0, (σ/∏r_k)^(1/D)); complex normals (each part variance halved).
- tensorly 0.9.0 `validate_tucker_rank` (fraction by `brentq` on c^N P + c Σ n_k² = ρ P,
  ranks `max(round(c n_k), 1)`, numpy's round half to even), `validate_cp_rank`
  (`round(ρ P / Σ n_k)`), `validate_tt_rank` (proportional to the neighbouring mean
  extents, the quadratic's root).
- `layers/spectral_convolution/mod.rs` (`draw`, `forward_to`, `corner_ranges`,
  `with_modes`), `tests/parity_common/{mod,centred_conv}.rs` (`centred_to_corners`),
  `tools/parity/generate.py`.

## Changes (CM2.1a)
- `layers/spectral_convolution/factorized.rs` (new): `Factorization { Tucker, Cp, Tt }` (a
  Burn `Config` enum), `FactorizedRank { Fraction(f64), Ranks(Vec<usize>) }`,
  `FactorizedWeight<R>` (a `Module`: the complex parts as separate real `Param`s, as the
  dense layer's `weights_re`/`weights_im`; Tucker: a `Tensor<R>` core and R `Tensor<2>`
  factors; CP: `Tensor<1>` weights and R `Tensor<2>` factors; TT: R `Tensor<3>` cores),
  `ranks` (tensorly's rule), the draw (tltorch's), and `reconstruct() ->
  (Tensor<R>, Tensor<R>)`, the dense complex weight `[in, out, 2m_0, .., 2m_{D-2}, m_{D-1}]`
  with each non-last mode axis in corner order (low frequencies `0..m`, then `-m..-1`):
  Tucker by mode products, CP by Khatri–Rao products and the weights, TT by successive
  matmuls; complex products as the dense layer's four real products. Mode-factor rows are in
  corner order, so 2.0.0's centred factors convert at load by a roll of their rows (and a
  zero row for an odd count, as `centred_to_corners`): D5 kept, no change to CONVENTIONS.
- `layers/spectral_convolution/mod.rs`: a field `factorized: Vec<FactorizedWeight<R>>`
  (empty for the dense layer, as the FNO's optional parts; `weights_re`/`weights_im` empty
  for a factorised one); `SpectralConv::new_factorized(device, in, out, modes,
  factorization, rank, init)`; in `forward_to`, a factorised layer reconstructs once per
  call and slices its corners from it, then runs the existing corner loop unchanged. The
  dense path (no factorised weight) is the same operations as today.
  `corner_weights` (CM1.7c's incremental schedule) returns the reconstructed corners.
- `tools/parity/generate_factorized.py` (new): the layer fixtures, input, output, a fixed
  probe `g` and the gradients of `Σ g·y` with respect to every factor (complex: `view_as_real`).
- `tests/parity_factorized.rs`, `tests/parity_factorized_f64.rs` (`#[ignore]`), the
  conversion helper in `tests/parity_common/`.
- CLAUDE.md "Layout", `feature-matrix.md` (`SpectralConv` row; `TFNO` stays missing until
  CM2.1b).

As built (the plan review, 2026-12-08): `rank` is a float only (2.0.0's `FNO` and `TFNO`
take a float), so no `FactorizedRank`; an integer or tuple rank is in the list below, and
the rank table holds fractions only. `new_factorized` takes no `init`: it always draws as
2.0.0's `init_std="auto"`; `from_factorized(weight)` builds a layer from given factors (the
parity tests', and any ranks of one's own). The reconstruction unit tests use a relative max
error of 1e-6; the init test checks each drawn part's scale against tltorch's (the
reconstruction's E|w|² is a product of normals, too heavy-tailed for a tight sample test).

Not in CM2.1a: an integer or tuple `rank`, separable factorised weights (2.0.0's `(channels, *modes)` shape; the
matrix records it missing), `fixed_rank_modes`, `decomposition_kwargs`, the
`joint_factorization` of the legacy layer.

## Tests that prove it (CM2.1a)
- Rank rule: tensorly's ranks for a table of shapes and ranks (fractions 1.0, 0.5, 0.1,
  integer ranks), from the generator's sidecar, exact.
- Reconstruction: unit tests on tiny tensors against a hand-written direct sum (Tucker, CP,
  TT, complex), within 1e-6 in f32; a Tucker of full rank with identity factors gives its
  core back exactly.
- Parity (trusted path: 2.0.0's fixtures): output, and the gradient of `Σ g·y` for every
  factor, within D3 in f32, for 2D Tucker, CP and TT at rank 0.5 under both
  `implementation`s, 3D Tucker, and 2D Tucker with `n_modes` below `max_n_modes`.
- Init: the reconstructed weight's std within a few percent of 2.0.0's `init_std` over a
  large draw (distribution, not bits).
- Constraint 1: `fno_bit_identity`'s four dumps `cmp` equal to `main`'s (separate target
  dirs per side); the existing spectral and FNO tests unedited.

## Checks
`/verify` (fmt, clippy default/`--examples`/`--all-targets`/datagen, `cargo test`,
`cargo test --features datagen`, `cargo doc`, the bit-identity comparison), all with
`CARGO_TARGET_DIR=~/sciml-rs-target/cm2-1`. The spectral layer's `forward_to` changes, so
`--features metal`: `gpu_parity`, `parity_spectral_conv`, `parity_fno`, `parity_factorized`.

## VM runs
None. Fixtures are generated on the Mac (CPU), `tools/parity/`'s lock.

## Constraints and risks
- Constraint 1: the dense path must stay the same operations. The new field is an empty
  `Vec` for the dense layer, so its record is unchanged in content (the FNO's optional parts
  set the precedent; an old checkpoint is loaded by `checkpoint.rs`'s tests).
- tensorly's Tucker rank uses `brentq` then numpy's round half to even: a bisection to 1e-14
  and `round_ties_even` reproduce it except at an exact tie within that tolerance, checked
  by the rank table.
- The reconstruction runs every forward: for TFNO's usual sizes this costs about one dense
  weight, as 2.0.0's `"reconstructed"` does.

## Results (CM2.1a, 2026-12-08, Flex on the M2 Pro)
`tests/parity_factorized.rs`, f32 (D3 1e-5), output / largest gradient error:

| Fixture | Output | Gradients |
| --- | --- | --- |
| `factorized_tucker2d` | 3.4e-7 | 4.6e-7 |
| `factorized_tucker2d_reconstructed` | 3.8e-7 | 4.6e-7 |
| `factorized_cp2d` | 3.8e-7 | 8.0e-7 |
| `factorized_cp2d_reconstructed` | 4.4e-7 | 8.0e-7 |
| `factorized_tt2d` | 9.3e-8 | 1.1e-6 |
| `factorized_tt2d_reconstructed` | 1.9e-7 | 7.9e-7 |
| `factorized_tucker2d_odd` | 6.6e-7 | 8.9e-7 |
| `factorized_cp2d_max_modes` | 3.3e-7 | 5.8e-7 |
| `factorized_tucker3d` | 4.8e-7 | 7.2e-7 |

f64 (`tests/parity_factorized_f64.rs`, `#[ignore]`d): `factorized_tucker2d_f64` output
2.0e-7, above D3's 1e-12 for CM1.2's two causes (2.0.0's `cfloat` spectrum, Flex's f32
twiddles). Ranks: tensorly's on all 36 entries (Tucker and TT exactly; CP where tensorly's
rank is not 0: 9 entries, three shapes at 0.01 and `(1, 1, 2, 1)` at every fraction, an empty weight in 2.0.0, a panic here).

Found on the way: tltorch's TT draw scales by `Π r_k` where its Tucker draw scales by
`Π √r_k`, so a TT weight's reconstructed std is `σ / √(Π r_k)`, not `σ`; kept as 2.0.0's
distribution, documented on `FactorizedWeight::new` and tested on the drawn scale.

## Pending runs
None.

## Open questions
1. **One contraction for both `implementation`s.** 2.0.0's `"factorized"` contracts the
   input with the factors directly and `"reconstructed"` rebuilds the weight first; they are
   equal up to rounding. Recommended: one path here (reconstruct, then the existing corner
   contraction), with fixtures of both 2.0.0 implementations matched within D3, and no
   `implementation` option. Alternative: also a direct factorised contraction per
   factorization (about 300 more lines, three einsum paths over complex parts), worth it
   only if reconstruction is shown to cost.
   **Signed off 2026-12-08 (the author, via the orchestrator):** as recommended: one
   contraction (reconstruct the dense weight, then the existing corner contraction), no
   `implementation` option; a direct factorised contraction later only if a benchmark shows
   it matters.
2. **TFNO in the registry (CM2.1b).** 2.0.0's `TFNO` is `FNO` with two defaults changed.
   Recommended: no second kind; `FNOConfig::with_tfno_defaults` and the existing `"fno"`
   kind (a TFNO run's `model_cfg.json` records `factorization` and `rank`), so `Model<R>`,
   the MLflow builder and the run directory need nothing. Alternative: the roadmap's second
   registered kind `"tfno"` (a `ModelConfig::Tfno` wrapping `FNOConfig`, its `Model`
   variant, the MLflow arm), which first exercises a second kind, as the roadmap intended.
   **Signed off 2026-12-08 (the author, via the orchestrator):** no second registry kind;
   TFNO is `FNOConfig::with_tfno_defaults` under kind `"fno"`, a departure from the
   roadmap's wording recorded there.
