# CL5.1c Laplace datasets and loader

Started 2026-12-09 on `laplace3d/cl5-1c`. Roadmap: "CL5.1c Laplace datasets and loader.
Generation, label check against CL5.1a, sidecar, catalogue names `laplace3d_n{n}_K{K}_{split}`,
the loader with D6's input; the boundary norm relative to ‖g‖ in CONVENTIONS (a version bump,
the author's sign-off). Built on CL3.6's single split and set types. The same CONVENTIONS
change records `laplace3d`'s face order and face-major draw order (CL5.1a review F3), now only
in its doc comments. Labels and their check (CL5.1b Q1) […]." Proposal: §1.4, §2, §3.4 (D6,
D7, the boundary error), §3.5, §4, §10; decisions D6, D7 (L4 gate), D8 (VM).

## Goal
Write the 3D Laplace train and test splits (D6's input, the labels of CL5.1b's Q1, a label
check, a sidecar) under `laplace3d_*` names, and load them on the learning grid as the 3D
Poisson splits are loaded.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
The roadmap line has no separate *Done when*; its content is the criterion:
- generation, the label check against CL5.1a, the sidecar;
- catalogue names `laplace3d_n{n}_K{K}_{split}`;
- the loader with D6's input;
- CONVENTIONS: the Laplace boundary norm relative to ‖g‖, `laplace3d`'s face order and
  face-major draw order; a version bump, the author's sign-off;
- built on CL3.6's split and set types.

Proposal §3.4 (D6): "one channel, the linear blend of the six faces' data along each face's
normal (on z = 1, g(x, y) (1 + z)/2, and so on). It equals g on ∂Ω because the face data
vanish on every edge, and keeps `FNO<5>`, the loader, T_cu and the normalisers as for
Poisson; the target is u." §3.4: "error 5 for Laplace is relative to ‖g‖ on ∂Ω in the face
CC norm, not to ‖u‖; a CONVENTIONS change in CL5.1." §3.4 (D7): "ε_K of the face series
measured before the datasets are written" (done, CL5.1a).

Scope here: the n = 33 splits generated on the Mac (after Q1). n = 65 is generated on the VM
on the author's go (D8), and recorded in this task's PR if it runs before the merge, else in
CL5.1e.

## Read first
`pde/poisson/{laplace3d, dataset, dataset3d, collocation}.rs` (`solve_laplace`),
`data/catalogue.rs`, `data/loaders/poisson/{mod, uniform, uniform3d, cheb}.rs`,
`examples/generate/poisson3d.rs`, `datasets/README.md`, CONVENTIONS §9 and §12,
`results/cl5-1a.md`, `results/cl5-1b.md`.

## Changes

### Independent of Q1 (tests first, now)
- `data/catalogue.rs`: `Laplace3dSet { n, k }` with `stem`, `npz`, `json`
  (`laplace3d_n{n}_K{K}_{split}`), `PoissonDataset<3, true>`; `PoissonDataset`'s names
  unchanged.
- `pde/poisson/laplace3d.rs`: `blend(g: ArrayView3, x: ArrayView1) -> Array3`, D6's input on
  the CGL grid `[n, n, n]` 'ijk': Σ over the six faces of the face's values times the linear
  weight along its normal, (1 − r)/2 on a face at −1 and (1 + r)/2 at +1. Reads only the
  six faces of `g`.
- `data/loaders/poisson`: `PoissonField::G` (key `"g"`, D6's input); the shared
  `load_uniform`, `load_uniform_test` and `read_uniform_split` take the input field (the 2D
  and 3D Poisson loaders pass `F`, unchanged); `load_laplace_uniform_3d` and
  `load_laplace_uniform_test_3d` in `uniform3d.rs` pass `G`. Inputs `[N, s, s, s, 1]`, the
  normalised blend; targets `[N, s, s, s]` physical u; T_cu, normalisers, subsets as Poisson.

### Depends on Q1 (path 1, the author's answer of 2026-12-09)
- The one generic split gains a third kind (as built): `dataset::PoissonDim` is no longer
  implemented on the dimension itself but has `type Dim` (`Ix2`, `Ix3`), one `sample`
  method (a `Sample` of a seed: input, label, and the check ‖u_solved − u_exact‖ /
  ‖u_exact‖; it replaces `forcing_coeffs`, `evaluate`, `solution_coeffs`, `solve`, with the
  same operations in the same order for Poisson), `INPUT` (a `PoissonField`, `F` or `G`) and
  `LABEL_CHECK_TOL` (code-quality review F1, F2). `check_label` takes the
  bound; `LabelCheckError` gains `tolerance`, which its message prints (Poisson's message
  unchanged). `pde/poisson/laplace_dataset3d.rs` (`datagen`): `Laplace3d` (input
  `blend(u)`, solved `solve_laplace(u)`, exact `u = extension(face_coeffs(draw_xi(seed), K))`,
  label the exact one, check the lifting against it), `LaplaceSplit3d`, `generate_laplace_3d`, `write_laplace_split_3d`,
  `LAPLACE_LABEL_CHECK_TOL` = 1e-7. The frozen D2 oracle `label_check_frozen` in
  `dataset.rs`'s tests gains the one line `tolerance: LABEL_CHECK_TOL` its struct literal
  needs to compile; its logic is unedited.
- The writer is `write_split_files`, the input under `D::INPUT`: `g`, `u` `[N, n, n, n]`
  f64 'ijk', `x`, `y`, `z`; the sidecar a `SidecarRecord` with α = 2 (the face GRF),
  `laplace3d::RNG`, ε_K of g (`grf::eps_k`), the Laplace bound.
- `catalogue::GENERATED_LAPLACE_3D` (n = 33 and 65, K = (n − 1)/2). `Laplace3dSet` is
  `PoissonDataset<3, true>` (a defaulted `LAPLACE` const parameter), not a separate type.
  No `laplace_set_3d(n)`: nothing calls it before CL5.1d.
- `examples/generate/laplace3d.rs` (`generate_laplace3d [-- <n> ...]`, `datagen`), seeds and
  counts as `generate_poisson3d` (train 0, N 1000; test 1,000,000, N 200), writing
  `datasets/poisson/`; registered in `Cargo.toml`.
- `datasets/README.md`: a "Laplace 3D (generated)" section. Root `CLAUDE.md` Layout.

### CONVENTIONS (a proposal for the author's sign-off, Q2)
Version 3 → 4 (§12 changes; `CONVENTION_VERSION` in `src/lib.rs` and the file's two
statements). Lands only on sign-off; the code above does not depend on it except the
sidecar's `convention_version`. Exact text in "Open questions", Q2.

## Tests that prove it
Independent of Q1:
1. `catalogue::tests::laplace3d_names`: `Laplace3dSet { n: 65, k: 32 }` gives
   `laplace3d_n65_K32_test`, `.npz`, `.json`; no Laplace name equals a Poisson 2D or 3D one
   for the sets in `GENERATED` and `GENERATED_3D`.
2. `laplace3d::tests::blend_equals_g_on_the_faces` (n = 33, K = 16, CL5.1a's `extension` as
   g): the blend equals g on all six faces to 1e-15 relative (the other faces' data vanish on
   the edges up to sin(kπ)).
3. `laplace3d::tests::blend_is_linear_along_the_normal`: g nonzero on one face only (each of
   the six in turn): the blend is g_f(p, q)(1 ± r)/2 at every node, bit for bit; the
   interior of the argument is ignored (a field with a random interior gives the same blend,
   bit for bit).
4. `uniform3d::tests::laplace_loader_reads_g`: a fixture file with `g`, `u`, `x`, `y`, `z`:
   shapes at s = n − 1 and s = 5; inputs and targets bit for bit against T_cu and the
   normalisers applied independently (as `transfer_and_normalization_bit_for_bit`); the
   test-only loader equals the pair's test split bit for bit; a file without `g` is a reader
   error naming `g`, and `load_poisson_uniform_3d` on a Laplace file fails on `f`.
5. Constraint 1: every existing 2D and 3D loader test unedited and passing.

Depending on Q1:
6. `generate_laplace_3d_matches_its_parts` (n = 17): the stored `g` is `blend` of the
   closed form; `u` is the path's label; the label check is `cc_rel_l2_error(u_A3, u_cf)`;
   draws on stream 4.
7. The label check enforced from n = 65: a forced failure (the tolerance as argument) gives
   `LabelCheckError` with the Laplace tolerance in its message; at n = 65, K = 32 one sample
   passes 1e-7 (paths 1, 2; `#[ignore]`d if over a minute in debug).
8. `write_and_load_laplace_round_trip` (n = 9): written with the writer, read by test 4's
   loader and by `load_poisson_cheb_field_3d`-style raw reads (`g`, `u`): bit for bit; the
   sidecar parses as `SidecarRecord` with the Laplace RNG, α, ε_K, tolerance.
9. Poisson writes unchanged: the existing `dataset`/`dataset3d` writer tests unedited; the
   2D label-check message test unedited.

## Checks
`/verify`: fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
`cargo doc` (with and without `datagen`), `cargo test`, `cargo test --features datagen`.
`CARGO_TARGET_DIR=~/sciml-rs-target/cl5-1c` (review: `-review`, `-tn`, deleted after). No
backend code: no metal or `gpu_parity`. After Q1: `generate_laplace3d -- 33` on the Mac
(release), its sidecars' label check and error 2 recorded in `results/cl5-1c.md`.

## VM runs
After Q1 and on the author's go (D8): `generate_laplace3d -- 65` (train about 4.4 GB, test
about 0.9 GB as `poisson3d_n65`; the Poisson n = 65 generation took about an hour on the Mac,
CL3.2). The orchestrator runs it.

## Constraints and risks
- Constraint 1: the 2D loader and generator change only by an argument (the input field;
  the tolerance) whose 2D value is today's constant; their tests stay unedited. 3D Poisson
  files and labels unchanged (`dataset3d` tests unedited).
- CONVENTIONS version 4 changes the `convention_version` a new 2D sidecar records: metadata,
  outside D2's bit identity, as at version 3.
- Risk: the blend reads g only on the faces; at the edges the six faces disagree by
  sin(kπ) round-off, so "equals g on ∂Ω" holds to about 1e-15, not bit for bit.
- Risk (path 2): A3's lifting at n = 65, K = 32 is 3.2e-8 max from the closed form, so the
  labels carry error 1 ≈ 1e-8 (CL5.1b).

## Pending runs
None. n = 65 generated on the Mac on the author's go (2026-12-09): 43 s, label check max
1.6e-8 (enforced), `results/cl5-1c.md`.

## Open questions
- **Q1 (CL5.1b's).** Answered by the author 2026-12-09: "the closed form as the Laplace
  labels (exact, cheaper than A3), with A3's lifting as the label check at a Laplace
  tolerance of 1e-7 relative CC-L² from n = 65." Path 1; paths 2 and 3 are not taken.
- **Q2 (CONVENTIONS, for sign-off).** Version 3 → 4. In §12 "Three dimensions", replace the
  sentence "For Laplace, û² becomes (û − g)², with g the boundary data, in the same norm."
  with the text below, and add to §9's History: "Version 4 (3D CL5.1c) adds §12's Laplace
  statements (face order, draw order, the input field `g`, the boundary norm relative to g)
  in place of version 3's one Laplace sentence, which no code implemented. Every version 1–3
  dataset file is still valid at version 4."

  > - Laplace (Δu = 0, u = g on ∂Ω; proposal §3.4, D6, D7). Faces are numbered f = 0, …, 5:
  >   x = −1, x = +1, y = −1, y = +1, z = −1, z = +1 (normal axis ⌊f / 2⌋, at −1 for even
  >   f). A face's two coordinates are the other two axes in ascending order, the first
  >   indexed by k. g on face f is the 2D sine series Σ_{k,l=1}^{K} c_kl φ_k φ_l of §3.3's
  >   2D GRF, so it vanishes on every edge.
  > - Draw order: a sample's standard normals fill a block [6, K_MAX, K_MAX] from one
  >   ChaCha8 stream (stream 4, seeded by the sample's seed) in row-major order, face-major:
  >   ξ_kl of face f is draw number (f · K_MAX + k − 1) · K_MAX + l − 1, and a truncation K
  >   uses each face's leading K × K block.
  > - Input (D6): one channel, the blend b = Σ_f g_f(p, q) (1 ± r)/2 of the six faces' data
  >   along their normals r, (1 − r)/2 on a face at −1 and (1 + r)/2 at +1. It equals g on
  >   ∂Ω because the face data vanish on the edges. A Laplace dataset file stores b as `g`
  >   and the solution as `u`, both [N, n, n, n] 'ijk', with `x`, `y`, `z`.
  > - Boundary norm (error 5 for Laplace): relative to g on ∂Ω, in the face quadrature
  >   above (the face area cancels):
  >
  >   ```math
  >   e_5 = \frac{\sqrt{\sum_{\text{faces}} \sum_{a, b} w_a\, w_b\, (\hat u - g)^2}}
  >              {\sqrt{\sum_{\text{faces}} \sum_{a, b} w_a\, w_b\, g^2}}
  >   ```
  >
  >   The max ratio max_∂Ω |û − g| / max_∂Ω |g| is reported beside it.

  Recommended: as written. The last line (the max ratio against max |g|) is a new choice,
  mirroring Poisson's max ratio; the alternative is to leave the max ratio to CL5.1d.
  **Signed off by the author 2026-12-09: as written, the max ratio included.** Landed as
  version 4, with the Laplace tests added to §12's Verification list.
