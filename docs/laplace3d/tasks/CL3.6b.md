# CL3.6b The `_nd` twins and the naming pass

Started 2026-12-02 on `laplace3d/cl3-6b`, stacked on `laplace3d/cl3-6` (#194, CL3.6a, not
merged yet; the orchestrator's choice). Roadmap: "**CL3.6b The `_nd` twins and the naming
pass.** Finding 5 and the naming part of finding 6 …, and CL3.6a's review leftovers."
Split and *Done when* signed off by the author 2026-12-02. Proposal: §10; §1.4 and §2
(constraint 1), §9 (D2); L3 gate report §4, findings 5 and 6.

## Goal
One name per operation in `chebyshev`: the transfers and the Clenshaw–Curtis norms take a
field of any rank under their plain names, the 2D bodies kept as the private rank-2 kernel
they already were; then the naming pass the author picks; then CL3.6a's leftovers.

## Acceptance (roadmap *Done when*, verbatim)
"CL3.5's oracle and `files_round_trip` pass unedited and the rest of the datagen suite
passes with only call sites renamed (constraint 1)." The author, 2026-12-02: "the 2D bodies
frozen in the rank-2 tests as the oracle (the CL4.1 precedent)".

## Read first
`chebyshev/transfer.rs` 259–336, `chebyshev/clencurt.rs` 60–205, `chebyshev/tensor.rs`
(`apply_nd`, `rank2`), the rank-2 tests `rank_two_is_bit_identical_to_2d` in
`transfer/tests.rs` and `clencurt.rs`; L3 gate report findings 5, 6.

## Changes
1. **Transfers** (`transfer.rs`): `to_uniform`, `to_cheb`, `to_uniform_all` take the bodies
   of `to_uniform_nd`, `to_cheb_nd`, `to_uniform_all_nd` (generic over the rank); the `_nd`
   methods go. At rank 2 `apply_nd` already calls `apply`, the old 2D body. `apply` and
   `apply_nd` are not twins (a 2D kernel and the any-rank operation over it) and stay.
2. **CC norms** (`clencurt.rs`): `cc_norm_sq(v, ws)`, `cc_rel_l2_error(a, b)` and
   `cc_rel_l2_error_weighted(a, b, ws)` take the `_nd` bodies; the 2D bodies of
   `cc_norm_sq` and `cc_rel_l2_error_weighted` become private kernels (`norm_sq_2d`,
   `rel_l2_weighted_2d`), still what rank 2 and every rank's `[n_0, rest]` matrix reach.
   The `_nd` names go; `chebyshev/mod.rs` re-exports the plain ones.
3. Call sites renamed; the two 2D signatures that change (`cc_norm_sq` and
   `cc_rel_l2_error_weighted` take `&[wx, wy]`) are updated at their callers
   (`metrics/pod.rs` and tests).
4. The naming pass, rule A (the author, 2026-12-02): a 3D type or module takes the suffix
   `3d`, a 3D function or constant `_3d`; data-format names (`poisson3d_` files, the
   `*_poisson3d` examples, `AXES_3D`) unchanged. Renamed: `load_poisson3d_uniform` →
   `load_poisson_uniform_3d`, `load_poisson3d_uniform_test` → `load_poisson_uniform_test_3d`,
   `load_poisson3d_cheb_field` → `load_poisson_cheb_field_3d`. Recorded in CLAUDE.md.
5. CL3.6a leftovers: the `#[cfg(test)]` imports of `dataset.rs` and `dataset3d.rs` into
   their test modules (a `use` line each, no test body edited); one route to a file name,
   `PoissonSplit::stem` over `PoissonDim::stem` (`PoissonDim::files` and the unused
   `split_stem` removed). With the twins merged, `PoissonDim::rel_l2` and `round_trip` go:
   the generator calls `cc_rel_l2_error` and `Transfers` directly at every rank.

## Tests that prove it
- CL3.5's `generate_is_bit_identical_to_frozen` and `files_round_trip`, unedited.
- The rank-2 tests: the old 2D public bodies frozen in the tests (`to_uniform` = `apply`
  with T_cu on both axes, `to_cheb`, `to_uniform_all`; `cc_norm_sq`, `cc_rel_l2_error`,
  `cc_rel_l2_error_weighted`, verbatim), compared bit for bit with the merged functions on
  contiguous and transposed views.
- `metrics::poisson`'s D2 oracle (`poisson_errors_frozen`, CL4.1) unedited but for renames.
- The rest: renamed call sites only; a `should_panic` test whose message named a 2D
  function's own assert takes the merged function's message.

## Checks
`/verify` with `CARGO_TARGET_DIR=~/sciml-rs-target/cl3-6`. Metal: not relevant (host f64).

## VM runs
None.

## Constraints and risks
Constraint 1: at rank 2 the merged functions reach the same 2D kernels on the same views
and weights; the frozen-body tests check it. `spikes/transfer_floor` calls `to_uniform`,
`to_cheb` and `cc_rel_l2_error` on 2D views, which the generic signatures accept.

## Pending runs
None.

## Open questions
- Q1, the naming rule for the 3D items: answered 2026-12-02, rule A (Changes, item 4).
