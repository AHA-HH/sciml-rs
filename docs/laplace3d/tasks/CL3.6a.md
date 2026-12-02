# CL3.6a One split type for 2D and 3D

Started 2026-12-02 on `laplace3d/cl3-6`. Roadmap: "**CL3.6a One split type and one set
type.** L3 gate review findings 1–3, 7: one `Split` (generic over the dimension), one
generator, label check and writer, and one catalogue set type, the 2D and 3D names kept as
wrappers; `SidecarFacts` deleted." Split from CL3.6 when it started (three modules and two
concerns; CL3.6b takes findings 5 and the naming pass). The author's go for CL3.6:
2026-12-02. Proposal: §10; §1.4 and §2 (constraint 1), §9 (D2); L3 gate report §4 and Q1.

## Goal
One generic split, generator, label check and writer in `pde/poisson/dataset.rs`, and one
generic set type in `data/catalogue.rs`, with every 2D and 3D public name kept as a thin
wrapper or alias and every 2D output bit for bit unchanged.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
- Roadmap: "CL3.5's oracle, `files_round_trip` and the whole datagen suite pass unedited
  (constraint 1)." For CL3.6a this holds literally: no test is edited.
- Roadmap: "CL3.5's oracle shares `draw_xi`, `forcing_coeffs`, `evaluate`,
  `solution_coeffs` and `CollocationSolver::solve_full` with `generate()`: CL3.6 leaves
  them untouched." They are untouched.
- Proposal §2, constraint 1 (D2): every 2D output bit for bit identical, in process, old
  against new.

## Read first
`pde/poisson/dataset.rs`, `dataset3d.rs`, `data/catalogue.rs`,
`examples/generate/poisson{,3d}.rs`; L3 gate report findings 1–3, 7 (`gates/L3.md` §4).

## Changes
- `pde/poisson/dataset.rs`:
  - `PoissonDim`, a trait on ndarray's `Ix2` and `Ix3` (the field's dimension): the GRF's
    α, RNG and ε_K, the solver type, `forcing_coeffs(seed, k)`, `evaluate(c, x)` (x on
    every axis), `solution_coeffs`, `solve`, the label check's and error 2's relative
    CC-L² and transfer round trip, the axis names of the `.npz` and the set's file names.
    The `Ix2` impl calls exactly the 2D functions `generate()` calls today
    (`grf::*`, `CollocationSolver::solve_full`, `cc_rel_l2_error`,
    `Transfers::to_uniform`/`to_cheb`); the `Ix3` impl, in `dataset3d.rs`, the 3D ones.
    Bit identity of the 2D path is therefore by construction, and CL3.5's oracle checks
    it.
  - `PoissonSplit<D>` (fields `f`, `u`: `Array<f64, D::Larger>`), with `Split` and
    `Split3d` aliases; one private generic `generate_split`, `check_label` and
    `write_split_files`, with the public `generate`, `label_check`, `write_split` (2D) and
    `generate_3d`, `label_check_3d`, `write_split_3d` (3D) as one-line wrappers.
  - The generic loop keeps the 2D order of operations: f assigned into the batch first,
    then solved from that view (no change of memory layout on the 2D path).
  - `SidecarFacts` and `write_sidecar` deleted: the one writer builds the
    `SidecarRecord` from the split and `D`.
  - `SplitSpec::of_set` generic over the set's dimension; `SplitSpec`'s doc "every axis".
- `data/catalogue.rs`: `PoissonDataset<const D: usize>` (prefix `poisson` at D = 2,
  `poisson3d` at D = 3, any other D a compile error), with `PoissonSet` and
  `Poisson3dSet` aliases; `STAGES`, `GENERATED`, `GENERATED_3D`, `stage`, `set_3d`
  unchanged.
- `examples/generate/poisson3d.rs`: `SplitSpec::of_set` in place of the hard-coded
  `k: None` (finding 7).
- `CLAUDE.md` "Layout": the two entries.
No public name removed, no dependency, no convention change.

## Tests that prove it
- `generate_is_bit_identical_to_frozen` (CL3.5, unedited): `generate()` against its frozen
  94ef52e body, every field by its bits, n = 17 and n = 65.
- `files_round_trip` (unedited): the exact sidecar bytes and the `.npz` arrays of a 2D
  split.
- The 3D tests in `dataset3d.rs` (unedited): `generate_3d_matches_its_parts` (f and u
  equal to the 3D primitives, sample by sample), `files_round_trip_3d`,
  `split_3d_loads_back`, `label_check_3d_*`.
- `generator_stems_unchanged`, the catalogue tests (unedited): names and K of every set.
- The whole datagen suite, unedited.

## Checks
`/verify` with `CARGO_TARGET_DIR=~/sciml-rs-target/cl3-6`: fmt, the three CI clippy jobs,
`cargo clippy --all-targets`, datagen clippy (all targets), `cargo test`,
`cargo test --features datagen`, `cargo doc`. Metal: not relevant (host f64 code only).

## VM runs
None.

## Constraints and risks
- Constraint 1: the 2D path calls the same functions with the same inputs in the same
  order; checked by CL3.5's oracle and `files_round_trip`.
- 3D outputs: the 3D example's `of_set` gives `k: None` for both catalogued 3D sets
  (K = K(n)), so its files and sidecars are unchanged.
- Panic messages of the 3D generator lose their `_3d` suffix (no test matches them).

## Pending runs
None.

## Open questions
- For CL3.6b (not this PR): merging the `_nd` twins under the plain names renames calls in
  tests, so "the whole datagen suite unedited" cannot hold literally there; its plan
  proposes renames only, with the 2D bodies frozen in the rank-2 tests (the CL4.1
  precedent).
