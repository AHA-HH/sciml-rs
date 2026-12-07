# CM2.4c Tidy `losses/differentiation.rs`

Started 2026-12-04 on `operators/cm2-4c`. Roadmap: "CM2.4c (optional) Tidy
`losses/differentiation.rs`. CM2.4b's code-quality findings 1 and 6: one 1D spectral kernel
for CM1.6c's `FourierDiff::partial` and CM2.4b's `derivatives_1d` (two copies of rfft, kᵖ,
the Nyquist rule, iᵖ, irfft), and the file (925 lines, four types) split into
`losses/differentiation/{mod,finite,fourier,matrix}.rs`. *Done when:* the existing
`FourierDiff` outputs bit for bit unchanged (a bit-equality test written first) and the
parity tests unedited. *Needs:* CM2.4b, and the author's go on replacing CM1.6c's code path
(CM2.4b kept it verbatim)." The author's go was given 2026-12-04 (relayed by the
orchestrator with the task). Proposal: §10; §1.4, §2.

## Goal

One 1D spectral kernel behind `FourierDiff::partial` (no options) and the 1D path of
`FourierDiff::derivatives`, and the module split by type; a pure refactor.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the existing `FourierDiff` outputs bit for bit unchanged (a bit-equality test written
  first) and the parity tests unedited."
- Proposal §1.4 constraint 1: every existing FNO output bit for bit identical (no FNO code
  is touched).

## Read first

- `src/neural_operators/losses/differentiation.rs` (all four types and their tests).
- `tests/fno_bit_identity.rs` (the dump-and-`cmp` pattern against `main`).
- `tests/parity_losses{,_f64}.rs`, `tests/parity_losses_common/`.

## Changes

- `losses/differentiation.rs` becomes `losses/differentiation/`:
  - `mod.rs`: the module doc, `GridDiff`, `component_axis`, the re-exports
    `FiniteDiff`, `FourierDiff`, `MatrixDiff` (paths `losses::differentiation::*`
    unchanged), the trait's tests, and the test helpers shared by the submodules;
  - `finite.rs`: `FiniteDiff` and its tests;
  - `fourier.rs`: `FourierDiff`, the 1D kernel `spectral_1d` (rfft along one axis, kᵖ with
    the bins from the cutoff and, for an odd order, an even n's Nyquist bin zeroed, iᵖ,
    irfft; one forward transform for several orders), `derivatives_nd`, `times_i_pow`, and
    their tests; `GridDiff::partial` without options and `derivatives` in 1D both call
    `spectral_1d` (`derivatives_1d` retired);
  - `matrix.rs`: `MatrixDiff` and its tests.
- Public API unchanged; no convention touched.

## Tests that prove it

- New `tests/fourier_diff_bit_identity.rs`, written and run on `origin/main` before the
  refactor: it writes the raw f32 bytes of `FourierDiff`'s outputs to
  `target/bit-identity/fourier_diff_*.bin` (as `fno_bit_identity`): `partial` without
  options in 1D, 2D, 3D, every axis, orders 1–4, even and odd extents, a batch axis;
  `derivative` / `derivatives` in 1D and 2D with and without the filter and with Legendre
  and Gram continuation; `partial` with options. The dumps from `main` and the branch are
  `cmp`ed: bit identity. Within the process the test checks the cases are deterministic.
- The unit tests move unchanged with their types; `tests/parity_losses{,_f64}.rs` unedited
  (`git diff origin/main -- tests/parity_losses*` empty).

## Checks

`/verify` (fmt, clippy default, `--examples`, `--all-targets`, datagen `--all-targets`,
`cargo test`, `cargo doc`), the dumps `cmp`ed, no FNO code touched, so `fno_bit_identity` not needed;
`cargo test --features metal` on the losses tests. Every cargo command with
`CARGO_TARGET_DIR=~/sciml-rs-target/cm2-4c`.

## VM runs

None.

## Constraints and risks

- Constraint 1: no FNO code touched.
- The two paths differ in how they apply the sign of (i k)ᵖ: CM1.6c folds ±1 into the
  factor, CM2.4b negates after multiplying. IEEE multiplication is sign-symmetric, so the
  products agree bit for bit, except the sign of an exact zero at the bins a path zeroes
  (an even n's Nyquist bin for p ≡ 3 mod 4). The dump `cmp` decides; if it differs, the
  kernel keeps CM1.6c's convention for `partial`.
- training/ is not touched (optimisers CO1.6, #224).

## Pending runs

None.

## Open questions

None.
