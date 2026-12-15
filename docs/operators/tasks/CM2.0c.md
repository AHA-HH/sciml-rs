# CM2.0c The spectral layer at main

Started 2026-12-15 on `operators/cm2-0c`. Roadmap: "CM2.0c The spectral layer at main".
Proposal: §10; §1.4, §2; D1 (amended 2026-12-11 and 2026-12-14), D3, D5, D8. Spec:
`tasks/CM2.0a.md` (`layers/spectral_convolution.py`, fact 1, question 6);
`results/cm2-0b.md` (finding 1, the two failing tests).

## Goal

Check the crate's spectral layer against `neuraloperator` main at `a6648ee` on odd grid extents
(#688) and on resized outputs (#702), and drop the limit main no longer has.

## Acceptance (roadmap *Done when*, verbatim)

"the odd-extent fixtures within D3 in f32; `fno3d_scaling` against main per question 6; FNO
outputs unchanged bit for bit, the neuralop preset's included (D1's note)."

With the entry's terms: `spectral_conv2d_odd_extent` and its test become a parity test, with
odd-extent fixtures in 3D and factorised; the limit removed from the matrix if they pass
(CM1.9b3's stays); the three files CM2.0b kept at 2.0.0 regenerated at main and off
`fixtures.FROZEN`; question 6 (b): the crate keeps its inverse, the resized case a known
difference against main's default, checked against main with the option off; CM2.0b's finding 1
recorded with it.

## Read first

`tools/parity/{fixtures,generate,generate_factorized}.py`; `tests/parity_spectral_conv*.rs`,
`tests/parity_factorized.rs`, `tests/parity_fno.rs`, `tests/parity_common/{centred_conv,fno}.rs`;
`docs/CONVENTIONS.md` §4–§5.

## Changes

No code in `src/`: the crate's corner layout never had 2.0.0's shift, and keeps its inverse.

- `fixtures.py`: the three `UNTIL_CM2_0C` entries and the constant removed; `FROZEN` a set, the
  installed-commit check gone (`generate.py` now runs at main only; code-quality finding 1).
- `generate.py`: `fno3d_scaling` with `enforce_hermitian_symmetry=False` (main with the option
  off, question 6 (b)); new `fno3d_scaling_hermitian` (f32), the same model at main's default;
  new `spectral_conv3d_odd_extent` (f32, f64), every extent odd, (2, 2, 13, 11, 9); new
  `fno2d_odd_extent` (f32), main's default FNO on (2, 1, 23, 21), for CM2.0a's note that CM2.0c
  confirms the preset on odd extents. The odd-extent comment rewritten.
- `generate_factorized.py`: new `factorized_tucker2d_odd_extent` (f32), output and gradients on
  (2, 3, 23, 21).
- Tests: `odd_extent_is_not_representable` becomes `spectral_conv2d_odd_extent_f32_matches_main`,
  its case moved to `centred_conv.rs` so that the f64 binary has its `#[ignore]`d twin; the 3D,
  factorised and FNO ones beside their families; `fno3d_scaling_matches_2_0_0` keeps its name
  (CONVENTIONS §4 cites it, and main with the option off is 2.0.0's inverse), its case's doc
  rewritten; new `fno3d_scaling_at_mains_default_is_a_known_difference`, the error above D3.
- Docs: the matrix (`FNO`, `SpectralConv` rows, the appendix's two spectral rows), the parity
  README, `results/cm2-0b.md`'s two "stays at 2.0.0" notes, roadmap, progress.
- Conventions: none.

## Tests that prove it

Against main's fixtures, D3 in f32 (1e-5): the 2D, 3D and factorised layers (the last with
gradients) and the preset FNO on odd extents; `fno3d_scaling`. The regenerated `fno3d_scaling`
arrays equal the committed 2.0.0 ones bit for bit (main with the option off is 2.0.0). The
known difference: above D3 at main's default. f64 `#[ignore]`d, measured (D3's amendment).

## Checks

`/verify`; `generate.py --check`, `generate_factorized.py --check` at main; no other fixture
file in the diff.

## Measured

| Fixture | Output error | D3 |
| --- | --- | --- |
| `spectral_conv2d_odd_extent_f32` | 3.639e-7 (1.771 on 2.0.0's file) | within |
| `spectral_conv3d_odd_extent_f32` | 3.301e-7 | within |
| `factorized_tucker2d_odd_extent_f32` | 2.778e-7, gradients ≤ 6.513e-7 | within |
| `fno2d_odd_extent_f32` (the preset) | 3.214e-7 | within |
| `fno3d_scaling_f32` (the option off) | 6.072e-7 | within |
| `fno3d_scaling_hermitian_f32` (main's default) | 5.620e-3 | above, the known difference |
| `spectral_conv{2d,3d}_odd_extent_f64` | 2.515e-7, 2.015e-7 | `#[ignore]`d, f32-limited as the family |

`fno3d_scaling_f32.npz` as main wrote it is 2.0.0's file bit for bit; only its sidecar changed.

## VM runs

None.

## Constraints and risks

Constraint 1 holds trivially: no file in `src/` changes (`git rev-parse HEAD:src
origin/main:src` equal), so `fno_bit_identity`'s dumps need no rerun. The risk is an existing fixture rewritten by accident: the diff shows it.

## Pending runs

None.

## Open questions

None.
