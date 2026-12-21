# 3D Poisson and Laplace progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- 2D: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-11-11: Planning
- Done: the proposal, draft 0.1, in `docs/design/3d-chebyshev-laplace-fno.md`; its
  Section 10 as `docs/laplace3d/roadmap.md`; the docs reorganised by objective (the 2D
  phases moved to `docs/poisson2d/`, index `docs/README.md`).
- Tests: none.
- Checks: none run for the proposal; its cost figures are estimates for CL0.1 to measure.
- Decisions: none yet; D0 (the proposal as the plan) comes first.
- 2D: docs moved and their paths rewritten; no code changed except path strings in
  comments.
- Follow-ups: review the draft; D0; then CL0.1, CL1.1.

## 2026-11-11: Draft 0.2
- Done: an independent review of draft 0.1 against the code and CONVENTIONS (verdict:
  revise first); draft 0.2 answers it (proposal Appendix A). Blocking items: the 3D GRF at
  α = 2 misses ε_K ≤ 5e-3 by 20× at K = 32 (ε_K ~ 1/K in 3D), so α = 3 is proposed (D3);
  D2 now names the 2D outputs, excludes metadata and requires in-process checks. Also:
  error 5 in 3D, the solver's sign, the Laplace discrete lifting with face sine series, the
  §4 grid-order conflict dropped, activation memory and the VM's A100 80 GB in §7, 3D
  dataset names, missing roadmap *Needs*.
- Tests: none (docs). The ε_K table was recomputed independently (lattice sums to K = 160
  plus an integral tail) and agrees with the review's.
- Checks: none (no code changed).
- Decisions: none signed off; D0 is asked again on draft 0.2, with D1–D3 recommendations
  revised.
- Review: the review of 0.1 is the input; 0.2 not yet reviewed by the author.
- 2D: not touched.
- Follow-ups: D0 on draft 0.2; then CL0.1 (the zip64 check added to it), CL0.2, CL1.1.

## 2026-11-24: CL1.1 CONVENTIONS 3D additions
- Done: proposal §4 written into `docs/CONVENTIONS.md` §12 as a "Three dimensions
  (version 3)" block ('ijk' storage, transfers along x, then y, then z, the 3D
  Clenshaw–Curtis norm, the 3D boundary norm of proposal §3.5); `CONVENTION_VERSION` 2 → 3
  in the header, §9 (with a History line) and `src/lib.rs`. Plan
  `docs/laplace3d/tasks/CL1.1.md`.
- Tests: none new (the conventions land before their code, CONVENTIONS §9; CL1.2 and
  CL1.3 add theirs). `convention_version_matches_conventions_md` checks the bump.
- Checks: see the PR (fmt, clippy ×4, `cargo test`, `cargo doc`, datagen clippy and tests).
- Decisions: the additions signed off by the author 2026-11-24 on #122, with two answers
  applied: §12 records the 2D boundary norm `metrics::poisson` already computes, and labels
  its 2D-only statements. The Laplace boundary norm's denominator (‖u‖ or ‖g‖ on ∂Ω) is
  deferred to the L4 gate (D6, D7).
- Review: plan review by the `reviewer` agent; no code-quality review (docs and one
  constant).
- 2D: no numerical code changed; newly generated 2D sidecars record
  `convention_version: 3`, metadata outside D2.
- Follow-ups: CL1.2 and CL3.1 once #122 is merged.

## 2026-11-24: CL0.2 Rank-5 backend parity
- Done: three GPU-against-Flex cases in `tests/gpu_parity.rs`: `grid_3d` (`FNO<5>` with no
  Fourier layers, so the grid channels are isolated; non-cubic shapes, one repeated after
  another), `spectral_conv_3d` (`SpectralConv<5>` forward and input gradient; Bluestein on
  both cfft axes, an even rfft half-width) and `replay_3d_poisson` (the 2D replay schedule
  at rank 5, s = 16, modes 6³, padding 0 and 4, with a resolution change). The 2D replay's
  body became a rank-generic `replay<R>` that both replays call.
- Tests: on metal (Mac, release), 9 of 9 pass. Rank 5 worst relative L² 1.5e-6, every
  max-entry error ≤ 7.2e-7, against 1e-5 (the 2D replay's max-entry error, printed and not
  asserted: 9.6e-7). No Burn bug at rank 5, so no workaround. The 2D
  replay's per-call errors at padding 4, 8, 16 are the same before and after the refactor;
  padding 0, the first configuration per test while Metal autotunes, varies run to run.
- Checks: ran fmt, the three clippy jobs, `cargo clippy --features metal --all-targets`,
  `cargo test` (flex), `cargo doc`, `cargo test --release --features metal --test
  gpu_parity`; not run: cuda (Mac-only lane), datagen and mlflow (not touched).
- Decisions: none.
- Review: plan review PASS (advisory: an even rfft half-width, added); code quality round 1
  BLOCKED (the replay harness duplicated, fixed by `replay<R>`) → round 2 APPROVE (its
  advisories taken: the 3D replay asserts the max-entry error too; the rest in the PR).
- 2D: no 2D code touched; the 2D replay is restructured with the same schedule, inputs,
  loss and tolerance, and passes on metal.
- Follow-ups: CL0.2's cases on cuda before CL4.2's first cuda run (a sentence in CL4.2).

## 2026-11-24: CL1.2 N-D transfers and quadrature
- Done: rank-generic siblings of the 2D transfers and Clenshaw–Curtis norms in
  `chebyshev/`: `apply_nd` (T₀ along axis 0 as one matrix product, then the rest on each
  slice, so rank 3 is x, then y, then z, CONVENTIONS §12), `Transfers::to_uniform_nd`,
  `to_cheb_nd`, `to_uniform_all_nd`, and `cc_norm_sq_nd`, `cc_rel_l2_error_nd`,
  `cc_rel_l2_error_weighted_nd` (a field read as `[n₀, rest]` with w₀ and the Kronecker
  product of the other weights, so the 2D scaling serves every rank). Rank 2 calls the
  existing 2D functions (D1). Plan `docs/laplace3d/tasks/CL1.2.md`.
- Tests: 18 new. 3D against closed forms on non-cubic grids: the 'ijk' layout both ways,
  separable fields against the 1D transfers (1e-14), the round trip exact on quadratics,
  the restriction exact on a resolved mode, ∫ 1 = 8 and ∫ x² y⁴ z² exact, (1 + ε) b
  against b, extreme magnitudes, permuted views; and the panics. D2: `rank_two_is_bit_identical_to_2d`
  in both modules (`assert_eq!`, a non-square grid and a transposed view).
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, `cargo test`,
  `cargo doc`, `cargo test --features datagen`; not run: metal (no backend code).
- Decisions: none.
- Review: plan review PASS (advisories in the PR); code quality APPROVE with findings: the
  shared `as_matrix`, the rank assert in `to_uniform_all_nd` and the docs taken; the
  duplicated shape checks (different panic texts) left; the file size a follow-up.
- 2D: unchanged bit for bit: no 2D function or caller edited, rank 2 routed to them, shown
  in process by the D2 tests; the whole 2D suite passes.
- Follow-ups: in CL1.2's roadmap line: the 3D test names in CONVENTIONS §12
  "Verification" (with CL1.3's, for sign-off); split `transfer.rs`'s tests out before its
  next edit.

## 2026-11-24: CL3.1 3D GRF
- Done: `pde/poisson/grf3d` (behind `datagen`), the 3D GRF of proposal §3.3 beside the 2D
  one: τ = 3, α = 3 (D3), S_K = ⅛ Σ λ_klm, S_∞ = 1.232538e-4 (cube sums to 80 and 160 with
  the (m + ½)⁻³ tail extrapolated), nested draws of 64³ normals on ChaCha8 stream 3 (2D
  and the Phase 7 subsets use stream 0; seeds numbered as in 2D; `grf3d::RNG` is the
  sidecar string), exact solution c / μ, separable evaluation (three mode products). Plan
  `docs/laplace3d/tasks/CL3.1.md`, report `docs/laplace3d/results/cl3-1.md`.
- Tests: 9 in `grf3d`: evaluation against the direct triple sum (1.3e-15 at scale 2.85),
  ε_K at K = 8, 16, 32, 64 = 2.742e-2, 4.265e-3, 5.892e-4, 7.703e-5 (the proposal's row to
  two digits), nesting, the stream distinct from 2D, the draw order, the pins, mean square
  1, zero on all six faces, −Δu = f by a stencil (2.0e-6 at h = 1e-3), the K > K_MAX panic.
- Checks: ran fmt, the three clippy jobs, `cargo clippy --all-targets`, `cargo test`,
  `cargo doc`, datagen clippy and tests (385 passed), datagen `cargo doc -D warnings`; not
  run: metal and gpu_parity (host-only ndarray code), cuda (no VM).
- Decisions: D3 confirmed by the author 2026-11-24 on the measured table, as recommended
  (#132); the 3D seed scheme, ChaCha8 stream 3 with the 2D seed numbering, approved by the
  author the same day, as recommended.
- Review: plan review FAIL on docs only (results file, plan text), fixed; code quality
  APPROVE, 0 blockers; F1 (own module), F2 (pin test), F3 (evaluate without slices), F7
  and F8 taken, plus the plan review's draw-order test; F4–F6 left (in the PR).
- 2D: `grf.rs` differs from `main` only by `sine_basis` becoming `pub(super)`; the 2D
  GRF and dataset tests pass unchanged.
- Follow-ups: none new; CL3.2 uses `grf3d` (needs CL1.2, CL2.1, D5).

## 2026-11-24: CL1.3 N-D errors
- Done: `metrics::poisson::poisson_errors_nd`, errors 2–5 for 2D or 3D fields (axis 0 the
  samples): 2D fields go to `poisson_errors` unchanged (D1); 3D uses CL1.2's
  `to_uniform_nd`, `to_cheb_nd` and `cc_*_nd`, and error 5 sums the six faces, each with
  2D tensor CC weights, edge and corner nodes once per face, 24 against 8 (CONVENTIONS §12).
  It returns the existing `PoissonErrors` (no new fields; `errors.json` untouched).
  `metrics/poisson.rs` became `metrics/poisson/{mod,tests}.rs`. Plan
  `docs/laplace3d/tasks/CL1.3.md`.
- Tests: 12 new. Every 3D error against explicit triple loops (transfers term by term, CC
  sums with w_i w_j w_k, the six faces written out) to 1e-13 at s = n − 1 and s = 5; the
  floor identity in 3D; the 24/8 boundary RMS and ‖u‖ against closed forms; the general
  face formula at rank 2 against `boundary_errors` (1e-14); the panics, including a 4D
  field. D2: `nd_rank_two_is_bit_identical_to_2d` (bits of all six vectors, s = n − 1 and
  s = 8, standard, transposed and IxDyn views).
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, `cargo test`
  (341 passed), `cargo doc`, datagen clippy and `cargo test --features datagen` (415
  passed); not run: metal and gpu_parity (host ndarray only).
- Decisions: none; for sign-off: the 3D test names of CL1.2 and CL1.3 in CONVENTIONS §12
  "Verification".
- Review: plan review PASS (advisory taken: rank 2 or 3 only, the ranks CONVENTIONS
  defines); code quality round 1 BLOCKED (the file past 1,000 lines, fixed by moving the
  tests to `poisson/tests.rs`; F2, F4 taken) → round 2 APPROVE with findings (N1 taken; F1,
  N2 to CL4.1; F3 declined, a public bound for one `.into_dyn()`).
- 2D: unchanged bit for bit: `poisson_errors`, `boundary_errors` and `evaluate` not edited,
  `rel_l2_equal_weights` generic with the same body, shown in process by the D2 test; the
  whole 2D suite passes.
- Follow-ups: in CL1.3's roadmap line (CONVENTIONS §12 "Verification") and CL4.1's (one
  loop for 2D and 3D, max |u| into `boundary_errors_nd`).

## 2026-11-24: CL2.1 Collocation solver A3
- Done: `CollocationSolver3d` in `pde/poisson/collocation.rs` (behind `datagen`), A3 of
  proposal §5: one interior D² eigendecomposition per axis (`real_eig`, `interior_d2`,
  reused), the two three-way mode products by CL1.2's `apply_nd`, and the division by
  −(λ_i + μ_j + ν_k); `new`, `solve`, `solve_full` as in 2D. Plan
  `docs/laplace3d/tasks/CL2.1.md`, report `docs/laplace3d/results/cl2-1.md`.
- Tests: 7 new (3D fixtures in `manufactured.rs`). Max and 3D CC errors ≤ 1e-12 from
  n = 33 on sin πx sin πy sin πz, sin πx sin 2πy sin 3πz and (1−x²)eˣ(1−y²)(1−z²) (worst
  3.3e-13 at n = 65), 100× decay from n = 9 to 17; `grf3d`'s closed form at K = 8, n = 33
  and K = 16, n = 65 (worst 1.9e-13); the discrete residual, without the
  eigendecomposition, ≤ 6.0e-17; a non-cubic grid [17, 25, 33] at 1.5e-14 and 8.6e-5
  with the axes reversed; the panics. Time per solve (M2 Pro, release, a loaded machine):
  0.38–0.49 ms at n = 33, 5.5–17.6 ms at n = 65; setup 5–17 ms.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, `cargo test`,
  `cargo doc`, datagen clippy and tests (384 passed), datagen `cargo doc -D warnings`, the
  timing test in release; not run: metal and gpu_parity (host-only ndarray code), cuda.
- Decisions: none.
- Review: plan review PASS (advisories taken: the residual range in the report, the decay
  assert over all three pairs); code quality APPROVE with findings, all six taken (3D
  fixtures moved to `manufactured.rs` with a rank-generic `rel_max` and `max_abs`, the
  test imports merged, `Debug` for the 3D solver, neutral `real_eig` panic texts, a doc
  reflow); the rank-generic single solver it waived (2D bit identity) is not a follow-up.
- 2D: unchanged bit for bit: no 2D function body edited (the diff to 2D lines is the
  widened imports, `real_eig`'s panic texts and test-only helpers made rank-generic); the
  whole 2D suite passes.
- Follow-ups: none new; CL3.2 uses A3 for the 3D labels.

## 2026-11-24: CL0.1 Rank-5 FNO cost
- Done: spike `spikes/fno3d_cost/` (a non-default workspace member): `fno3d_cost` times
  real `train_epoch` and `evaluate` epochs of `FNO<5>` on synthetic data, `run.sh` reads
  peak memory outside the process; `zip64_roundtrip`. Results
  `docs/laplace3d/results/cl0-1.md`: on the Mac (flex, metal) time per epoch at s = 32 and
  64, modes 8³ and 12³; activation memory per sample 0.15 GB (s = 32) and 1.15–1.19 GB
  (s = 64) on flex, under §7's 0.25 and 1.6–2 GB; a 4.09 GiB npz round trip passes bit for
  bit with the writer and reader as they are. On cuda (A100, 2026-11-25): 11.1 s (s = 32)
  and 64.0 s (s = 64) per epoch at batch 20, modes 12³; peak 30.6 GB at s = 64, batch 20;
  activation 1.44 GB per sample at s = 64 (12³); zip64 passes on Linux too.
- Tests: `param_counts_match_section_7` (16 785 953 and 56 631 841, exact); the zip64
  round trip checks every value.
- Checks: ran fmt, the four clippy runs, `cargo test`, `cargo doc`, the spike's tests and
  clippy (with metal), `cargo tree`; the cuda matrix and the zip64 check on the VM (2026-11-25, run by the
  coordinating session at the author's go).
- Decisions: D5 signed off by the author 2026-11-24; D4 signed off 2026-11-25 (width 32,
  4 layers, modes 12³, batch 20 at both s), on the cuda run's figures.
- Review: see the PR.
- 2D: not touched (no change under `src/`, `examples/`, `tests/`).
- Follow-ups: CL3.2 (D5 signed) and CL4.1 (D4 signed).

## 2026-11-25: L1 gate
- Done: gate report `docs/laplace3d/gates/L1.md`: CONVENTIONS version 3 (CL1.1), N-D
  transfers, norms and errors (CL1.2, CL1.3), 2D unchanged by the D2 tests; all met. The
  roadmap's L1 gate closed 2026-11-25.
- Tests: none new. `cargo test --lib -- chebyshev:: metrics::poisson::` on `aabd87a`, 80
  passed; `main`'s last five CI runs green.
- Checks: none beyond that (docs only: CONVENTIONS §9 and §12 Verification, roadmap,
  proposal, this log).
- Decisions: signed off by the author 2026-11-25: Q1 the 3D test names in CONVENTIONS §12
  "Verification" without a bump, §9 amended; Q2 the single per-sample loop stays in CL4.1;
  C4 the N-D tensor helpers folded into CL3.3's first commit; C1–C3 and the line count
  applied (proposal Appendix A, draft 0.2 unchanged).
- Review: thermo-nuclear review of the milestone's diff APPROVE, B+, no blockers (report
  git-ignored, `docs/code-quality/thermo-nuclear-review-2026-11-25-laplace3d-L1-gate.md`);
  findings to CL3.3 and CL4.1. The report fact-checked by an independent agent; its
  corrections applied.
- 2D: not touched (no code).
- Follow-ups: the L0 and L2 gates; CL3.2 (D4 and D5 signed off with CL0.1, #123).

## 2026-11-25: L0 gate
- Done: gate report `docs/laplace3d/gates/L0.md`: proposal §7's cost model measured
  (CL0.1: activations 10–43 % under §7, 30.6 GB peak at s = 64, batch 20, modes 12³; 64 s
  per epoch on an A100; zip64 one file per split), rank-5 parity on metal (CL0.2), D4 and
  D5 signed off; all met. The roadmap's L0 gate closed 2026-11-25.
- Tests: none new. `main`'s CI green after #123 (run 45610871692).
- Checks: none (docs only: proposal §7, §8 and Appendix A, roadmap, this log).
- Decisions: signed off by the author 2026-11-25: the gate with C1 (§7's measured figures)
  and C2 (§8's risk status); D8 as proposed (Q1); the `gpu_parity.rs` tidy-up a follow-up
  under CL4.2 (Q2).
- Review: thermo-nuclear review of the union of L0's two commits APPROVE, B+, no blockers
  (report git-ignored,
  `docs/code-quality/thermo-nuclear-review-2026-11-25-laplace3d-L0-gate.md`); findings 1–4 to
  the Q2 follow-up.
- 2D: not touched (no code).
- Follow-ups: the L2 gate; CL3.2.

## 2026-11-25: L2 gate
- Done: gate report `docs/laplace3d/gates/L2.md`: A3 (CL2.1, #136) at the f64 floor on
  manufactured solutions and `grf3d`'s closed form (≤ 4.3e-14 at n = 33, ≤ 3.3e-13 at
  n = 65); met. The roadmap's L2 gate closed 2026-11-25.
- Tests: none new. `cargo test --release --features datagen --lib solver_3d` on `636298b`
  (Mac), 7 passed, every number of `results/cl2-1.md` reproduced; `main`'s CI green.
- Checks: none beyond that (docs only: proposal §7 and Appendix A, roadmap, this log).
- Decisions: signed off by the author 2026-11-25: the gate with C1 (§7's measured solve
  time); Q1 the n = 129 floor measured before labelling (CL3.2); Q2 the 3D label check in
  CL3.2, three `pde/poisson` doc fixes in CL3.3's first commit.
- Review: thermo-nuclear review of CL2.1's commit APPROVE, A−, no blockers (report
  git-ignored, `docs/code-quality/thermo-nuclear-review-2026-11-25-laplace3d-L2-gate.md`);
  the report fact-checked by an independent agent, its corrections applied.
- 2D: not touched (no code).
- Follow-ups: CL3.2.

## 2026-11-25: CL3.2 3D dataset generation
- Done: `pde/poisson/dataset3d.rs` (behind `datagen`): `generate_3d` (3D GRF of CL3.1,
  A3 labels of CL2.1, label check against the closed form, error 2 by the `_nd`
  transfers), `label_check_3d`, `write_split_3d` (one `.npz` per split, f64, `f`, `u`
  `[N, n, n, n]` 'ijk', `x`, `y`, `z`; the 2D `SidecarRecord` with the 3D α, RNG, ε_K);
  `catalogue::Poisson3dSet` (`poisson3d_n{n}_K{K}_{split}`) and `GENERATED_3D`;
  `examples/generate/poisson3d.rs` (`generate_poisson3d [-- <n> ...]`). Plan
  `docs/laplace3d/tasks/CL3.2.md`, report `docs/laplace3d/results/cl3-2.md`.
- Tests: 5 new (`generate_3d_matches_its_parts`, `label_check_3d_at_n65`,
  `label_check_3d_aborts`, `files_round_trip_3d`, `poisson3d_names`). The n = 33 sets
  written on the Mac (1000/200, 575 MB and 115 MB, under 5 s): label check max 7.4e-7
  (recorded, as 2D at n = 33), error 2 max 4.8e-4; read back by Python's stdlib. The n = 65
  sets (1000/200, 4.39 GB and 879 MB) generated on the author's Mac at `075aa3c` in 31 s:
  label check max 6.2e-10 (enforced, ≤ 1e-8), error 2 max 5.4e-5; uploaded to the VM's
  `~/sciml-rs/datasets/poisson/`, SHA-256 identical on both machines.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo test` (354 passed), `cargo test --features datagen` (439 passed), `cargo doc`
  (with and without datagen); not run: metal and gpu_parity (host ndarray only). VM
  attempts 1 and 2 at n = 65 (2026-11-25) failed in the `datagen` build (libclang, then
  FFTW); the VM's FFTW is a separate infrastructure task.
- Decisions: the author chose to generate n = 65 on the Mac and upload it (2026-11-25), as
  the VM cannot build `datagen` yet (D8 signed off at the L0 gate). The plan's first draft enforced
  the label check from n = 33 on a misread CL2.1 figure (K = (n − 1)/4); the 2D rule
  (n ≥ 65) is kept, on measurement.
- Review: plan review PASS (advisories taken: the report, the assert order); code quality
  APPROVE with findings, B+: F3, F4, F5, F8 taken; F1 (one sidecar constructor) to CL3.4;
  F2 (a shared label-check rule) not taken, per the L2 gate's Q2; F6, F7, F9 in the PR.
- 2D: unchanged bit for bit: no 2D file, function body, constant or name edited (additions
  in `catalogue.rs` only); the whole 2D suite passes.
- Follow-ups: CL3.4 (roadmap); `datagen` on the VM (FFTW), outside this objective.

## 2026-11-26: CL3.3 3D loader
- Done: `data/loaders/poisson/uniform3d.rs`: `load_poisson3d_uniform` and
  `load_poisson3d_uniform_test` (the 3D splits, 'ijk', node fields `x`, `y`, `z`, T_cu along
  every axis at load time, the same `PoissonConfig`, rows, validation and normalisation as
  2D); `load_poisson3d_cheb_field` in `cheb.rs`. The 2D and 3D loaders share one body
  (`load_uniform`, `load_uniform_test`, `read_uniform_split`, `read_cheb_field`, taking the
  node fields). First commit, no behaviour change (L1 gate C4, L2 gate Q2):
  `chebyshev/tensor.rs` (`apply_nd`, `as_matrix`, `kron`, `rank2`, `check_per_axis`),
  `transfer.rs`'s tests in `transfer/tests.rs` (973 → 336 lines), "3D D1, D2" citations,
  the `_nd` sentences, the `IMAG_TOL` and `pde/poisson` module docs. Plan
  `docs/laplace3d/tasks/CL3.3.md`, report `docs/laplace3d/results/cl3-3.md`.
- Tests: 5 new (`shapes_and_closed_form_at_any_s`, `transfer_and_normalization_bit_for_bit`,
  `subset_takes_the_selected_rows`, `invalid_files_are_rejected`,
  `cheb_loader_3d_reads_raw_u`) and the ignored `error2_n65_against_2d`: error 2 at n = 65,
  3D 2.08e-5 mean (max 4.66e-5) at s = 64 and 1.99e-4 (4.56e-4) at s = 32, against 2D
  2.03e-5 (7.81e-5) and 2.33e-4 (8.93e-4); the sidecars' s = 64 figures recomputed to
  1e-12; error 3 exactly 0 on the loader's targets.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, `cargo test` (468
  passed), `cargo test --features datagen` (553 passed), `cargo doc`, the ignored
  measurement (release, Mac); not run: metal and gpu_parity (host ndarray only).
- Decisions: none. The L2 gate's "115-column line" (`collocation.rs:146`) is 115 bytes, 87
  characters: not edited, recorded in the plan.
- Review: plan review PASS (should-fix: record the 115-byte line; advisories: the sidecar
  check made unskippable, the plan's wording on a missing `z`, the module docs; all
  taken). Code quality BLOCKED (B; F1, the 3D readers copied the 2D ones) → APPROVE (A−,
  r2); F1, F3, F6, F7, F9 fixed; F2 (the measurement in the loader's tests, as
  `stage2_dataset_loads` is), F4, F5, F8 in the PR.
- 2D: unchanged bit for bit: the 2D suite unedited and passing (`normalization_matches_darcy`
  bit for bit against `Transfers::to_uniform_all`, every error message), the chebyshev D2
  tests and the datagen suite after the move; the 2D split reader now calls
  `to_uniform_all_nd`, `to_uniform_all` itself on 2D samples.
- Follow-ups: none new; CL3.4 and CL4.1 (which can use the 3D loader) stay as in the roadmap.

## 2026-11-26: CL3.4 One sidecar constructor for 2D and 3D
- Done: `pde/poisson/dataset.rs`: `SidecarFacts` and `write_sidecar` (`pub(super)`), the one
  `SidecarRecord` literal and JSON write; `write_split` (2D) and `write_split_3d` call it,
  each with its GRF's α, RNG and ε_K function. `dataset3d.rs` builds no sidecar field by
  field. The author's go to edit the 2D `write_split` body was given 2026-11-26. Plan
  `docs/laplace3d/tasks/CL3.4.md`.
- Tests: none new; `files_round_trip_3d` gains `crate_version` and `wall_time_s`. The 2D
  exact-bytes `files_round_trip` unedited and passing.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo test` (499 passed), `cargo test --features datagen` (586 passed), `cargo doc`
  (and with datagen, `-D warnings`); not run: metal and gpu_parity (host code only).
- Decisions: the author's go for the 2D function body (2026-11-26); F2 of CL3.2's review (a
  shared label-check rule) stays not taken.
- Review: plan review PASS (should-fix, the full suites on the final commit: done;
  advisory, the plan's ε_K wording: taken). Code quality APPROVE, A−: F2 (ε_K evaluated
  by the writer at K) and F3 (long doc lines) taken; F1 (one stats struct inside `Split`
  and `Split3d`) left in the PR, as it edits the 2D struct.
- 2D: unchanged bit for bit: the sidecar bytes by `files_round_trip`, the `.npz` writer not
  touched, the whole datagen suite passing.
- Follow-ups: none in the roadmap; the L3 gate is next.

## 2026-11-26: L3 gate
- Done: gate report `docs/laplace3d/gates/L3.md`: the 3D datasets of D5 written (n = 33 and
  65, 1000/200, 0.690 GB and 5.273 GB), label-checked (n = 65 max 6.2e-10, enforced ≤ 1e-8),
  loadable (error 2 at n = 65 within 15 % of the 2D floor's mean at s = 32 and 64); met. The
  roadmap's L3 gate closed 2026-11-26.
- Tests: none new or re-run; the eight files in the main checkout's `datasets/poisson/`
  re-checked for size and sidecar figures, the n = 65 SHA-256 equal to `results/cl3-2.md`;
  `main`'s CI green after #164 (run 45834459796).
- Checks: none beyond that (docs only: proposal §7 and Appendix A, roadmap, this log).
- Decisions: signed off by the author 2026-11-26: the gate with C1 (§7's measured storage
  and generation time, n = 65 generated on the Mac); Q1 "two tasks after L4" (CL3.5,
  CL3.6); Q2 "split as proposed" (CL4.2's first commit, CL3.6, the sidecar key later).
- Review: thermo-nuclear review of the four L3 PRs BLOCKED, B−, on 2D/3D duplication in
  `dataset3d.rs`, `SidecarFacts` and `Poisson3dSet`; no correctness or constraint 1 problem
  (report git-ignored, `docs/code-quality/thermo-nuclear-review-2026-11-26-laplace3d-L3-gate.md`).
  The blocker goes to CL3.5 and CL3.6 (Q1), not fixed here.
- 2D: not touched (no code).
- Follow-ups: CL4.1 (in progress), CL4.2 (its first commit per Q2), then CL3.5 and CL3.6.

## 2026-11-26: CL4.1 3D training and prediction examples
- Done: `examples/train/poisson3d.rs` (`train_poisson3d`: `FNO<5>`, D4's width 32, 4 layers,
  modes min(12, s/2)³, batch 20, Adam with `train_poisson`'s literals; n ∈ {33, 65};
  `EPOCHS` override; checkpoints and `--resume`; `costs.json`) and
  `examples/predict/poisson3d.rs` (`predict_poisson3d`: errors 2–5 in 3D, both
  cross-checks, `errors.json`, inference time). `metrics/poisson`: one private per-sample
  loop behind `poisson_errors` and `poisson_errors_nd` (the rank-3 shortcut and the 2D
  `boundary_errors` removed; `boundary_errors_nd` takes max |u|; CL1.3 review F1, N2, L1
  gate Q2); `evaluate_3d` and `ERROR1_QUOTE_3D` through a private `evaluate_core`;
  `PoissonEvaluation::plot_run_dir` replaces `run_dir`. `training/` untouched (rank-generic
  since CM0.3). Plan `docs/laplace3d/tasks/CL4.1.md`, with the short run.
- Tests: the D2 oracle `poisson_errors_frozen` (d466d46's body, verbatim) in
  `nd_rank_two_is_bit_identical_to_2d`, with a prediction zero on ∂Ω and one zero
  everywhere (asserting û = 0 on ∂Ω), both entry points and layouts;
  `evaluate_3d_differs_only_in_error1_and_the_plot_hint`. Short run on the Mac (metal):
  two epochs at n = 33, s = 32, then `predict_poisson3d` exit 0: error 2 against the sidecar
  1.4e-16, mean error 3 against test_l2 1.7e-7; errors 3, 4 ≈ 0.21 after two epochs (not a
  result). Epoch times (1,600–2,000 s) were on a loaded Mac, not a measurement.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, `cargo test`
  (500 passed), `cargo doc` (also with `-D warnings`), datagen clippy, `cargo test
  --features datagen` (587 passed), all on the final code; `cargo clippy --features metal
  --examples` (the plan reviewer, before the review fixes). Not run: `gpu_parity` and metal
  tests (no backend-sensitive code changed).
- Decisions: plan Q1, the 3D errors record reuses the 2D types (the author, 2026-11-26);
  the roadmap line amended.
- Review: plan review PASS (should-fix: a broken doc link, the rank-3 shortcut; advisories:
  the oracle made byte-faithful, the D2 premise asserted, the plan's test names; all
  taken). Code quality APPROVE with findings, B+: F1 (the shortcut), F2 (`evaluate_core`,
  `plot_run_dir`), F5 (test name) fixed; F3 (a 3D set lookup in `catalogue`) to CL4.2's
  first commit; F4 (the examples' copied helpers, the price of leaving `train_poisson`
  alone) left for the objective's repo review.
- 2D: unchanged bit for bit: the frozen-oracle D2 test (the zero-on-∂Ω cases included),
  the 2D `metrics::poisson` tests unedited but for their reference function, the whole
  2D suite; `train_poisson`, `predict_poisson` and the 2D record not edited.
- Follow-ups: CL4.2's first commit (F3, roadmap).

## 2026-11-27: CL3.5 Exact 2D generator oracle
- Done: `pde/poisson/dataset.rs` tests (test-only, L3 gate finding 4): `generate_frozen`
  and `label_check_frozen` (the bodies at 94ef52e, verbatim but for the wall time; the D2
  oracle), `split_bit_difference` (every `Split` field but the wall time by its bits,
  destructured exhaustively), and `generate_is_bit_identical_to_frozen` on two fixed splits
  (n = 17, default K, check recorded; n = 65, K = 16, check enforced). *Needs* CL4.2 waived
  by the author 2026-11-27 (its runs are on the VM; no shared files). Plan
  `docs/laplace3d/tasks/CL3.5.md`.
- Tests: the new test passes on `main`'s code. Failing control, in the test (one `u` entry
  one ulp off, caught at flat index 433) and by hand (`generate()` temporarily moving
  `u[[1, 8, 8]]` one ulp: "n = 17: u: flat index 433 differs: -1.6092992544957458e-2 vs
  -1.609299254495746e-2", the edit reverted).
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo test --features datagen` (664 passed), `cargo test` (576 passed), `cargo doc`, all
  on the final code. Not run: metal (host f64 code only).
- Decisions: none; the author's waiver of CL4.2 recorded on the roadmap line.
- Review: plan review PASS (should-fix: the shared primitives, now a sentence in CL3.6;
  advisory: the `catch_unwind` stderr, gone with F3). Code quality APPROVE with findings,
  A−: F1 (exhaustive comparison), F2 (the label check frozen), F3 (the control through the
  same comparison) fixed; F4 (a shared `to_bits` helper for the repo's ~15 ad hoc
  comparisons) left for the objective's repo review; F5 moot after F1.
- 2D: not touched (a test only); `files_round_trip` and the whole datagen suite unedited
  and passing.
- Follow-ups: CL3.6's roadmap line (the shared primitives).

## 2026-11-27: CL4.2 3D baseline, s = 32 pass (runs; the task stays open)
- Done: the s = 32 pass at the author's go (s = 32 only, p = 0): n = 65, seeds 42–44, 500
  epochs, one run per GPU on the VM at `69c05f6`. Error 4 mean 9.68e-3 [9.45e-3–1.01e-2],
  error 2 (transfer floor) 1.99e-4, boundary ratio 0.012–0.013 (no hard-constraint
  ablation); ~5,840 s per run. Results `docs/laplace3d/results/cl4-2.md`, with 2D Phase 5
  at s = 32 (1.33e-2, n = 129) as context.
- Tests: none new.
- Checks: `gpu_parity` 9/9 on cuda with `flex`; `predict_poisson3d` cross-check of error 3
  against `metrics.csv` (≤ 1.3e-7) on each run; run directories distinct.
- Decisions: the author chose s = 32 first and p = 0 (plan Q1, Q2, 2026-11-27); s = 64 open.
- Review: none (results and a plan fix only).
- 2D: not touched.
- Follow-ups: the plan's parity command lacked `flex` (4 of 9 failed: no Flex rfft without
  `burn/flex`); fixed in the plan and the roadmap line. s = 64 on the author's decision.

## 2026-11-28: CL4.2 3D baseline, s = 64 pass (task done)
- Done: s = 64 at the author's go (to complete the task): n = 65, p = 0, seeds 42–44, 500
  epochs, one run per GPU on the VM, the same `69c05f6` binaries. Error 4 mean 9.68e-3
  [9.47e-3–9.84e-3], the same as s = 32; error 2 2.08e-5 (0.2 % of error 4); boundary ratio
  0.013 (no hard-constraint ablation); ~32,100 s per run (5.5× s = 32). 2D Phase 5 at s = 64
  (1.06e-2, n = 129) as context. Seeds 45, 46 not run (spread 3.8 %). Results
  `docs/laplace3d/results/cl4-2.md`.
- Tests: none new.
- Checks: `predict_poisson3d` cross-checks on each run (error 3 against `metrics.csv`
  ≤ 1.6e-7; error 2 against the sidecar ≤ 5.1e-13); run directories distinct.
- Decisions: the author chose to run s = 64 (plan Q1, 2026-11-27).
- Review: none (results only).
- 2D: not touched.
- Follow-ups: the L4 gate (a finer learning grid buys nothing at n = 65 with modes 12³).

## 2026-12-02: CL3.6a One split type and one set type
- Done: CL3.6 split at its start (CL3.6a: L3 gate findings 1–3, 7; CL3.6b: finding 5 and
  the naming pass), the author's go of 2026-12-02. `pde/poisson/dataset.rs`: `PoissonDim`
  (on `Ix2`, and `Ix3` in `dataset3d.rs`), `PoissonSplit<D>` with the `Split` and `Split3d`
  aliases, one generator, label check and writer, the 2D and 3D public functions one-line
  wrappers; `SidecarFacts` and `write_sidecar` deleted. `data/catalogue.rs`:
  `PoissonDataset<const D>`, `PoissonSet` and `Poisson3dSet` its aliases.
  `generate_poisson3d` takes its spec from `SplitSpec::of_set` (finding 7). Plan
  `docs/laplace3d/tasks/CL3.6a.md`.
- Tests: none new, none edited: the three test modules are byte-identical to `main`'s.
  The 2D `Ix2` impl calls the same primitives in the same order, so the 2D path is
  identical by construction; CL3.5's `generate_is_bit_identical_to_frozen` and
  `files_round_trip` pass.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo doc` (also datagen with `-D warnings`), `cargo test` (635 passed), `cargo test
  --features datagen` (724 passed), all on the final code. Not run: metal (host f64 code
  only).
- Decisions: the split of CL3.6 (roadmap).
- Review: plan review PASS (advisories: a catalogue doc sentence, fixed; the 3D panic order
  and messages, accepted; the test-only imports and the unsealed trait, to CL3.6b or
  documented). Code quality APPROVE with findings, A−: F1 (a runtime cast, gone with a
  `Larger: Dimension<Smaller = Self>` bound), F2 (`expect` on the shape), F3 (a doc), F4
  (the trait documented as `Ix2`/`Ix3` only) fixed; F5 (test-only imports) to CL3.6b.
- 2D: unchanged bit for bit (CL3.5's oracle, `files_round_trip`, the whole datagen suite
  unedited). 3D: names and sidecars unchanged (`of_set` gives `k: None` at K(n)).
- Follow-ups: CL3.6b's roadmap line (the test-only imports, one route to a file name).

## 2026-12-02: CL3.6b The `_nd` twins and the naming pass
- Done: stacked on CL3.6a (#194). `chebyshev`: `Transfers::to_uniform`, `to_cheb`,
  `to_uniform_all`, `cc_norm_sq`, `cc_rel_l2_error`, `cc_rel_l2_error_weighted` take any
  rank (the `_nd` bodies); the six `_nd` names gone; the 2D bodies of the norms are the
  private rank-2 kernels; `cc_norm_sq` and `cc_rel_l2_error_weighted` take `&[wx, wy]`.
  The 3D loaders renamed by rule A. CL3.6a's leftovers: test-only imports into the test
  modules; one file-name route, `PoissonSplit::stem`; `split_stem` (unused) and
  `PoissonDim::{rel_l2, round_trip, files}` removed. Plan `docs/laplace3d/tasks/CL3.6b.md`.
- Tests: the rank-2 tests of `transfer` and `clencurt` compare against the e7735b6 2D
  bodies frozen in the tests, by `to_bits`, on contiguous and transposed views (the norms
  also at 1e±170). One `should_panic` message changed (`cc_norm_sq` at rank 2 now checks
  per axis). The rest: renamed call sites only. CL3.5's oracle and `files_round_trip`
  unedited (one `use` line in their module).
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo doc` (also datagen with `-D warnings`), `cargo test` (635 passed), `cargo test
  --features datagen` (724 passed), `cargo check` of `spikes/transfer_floor`, all on the
  final code. Not run: metal (host f64 code only).
- Decisions: CL3.6b's *Done when* (renames allowed, the 2D bodies frozen) and naming rule
  A, both the author's, 2026-12-02.
- Review: plan review PASS (advisories: the frozen body's comment restored, a doc line
  wrapped, the plan's wording; the `_nd` test names to the follow-ups). Code quality
  APPROVE with findings, A−: F1 (unreachable kernel asserts, now `debug_assert`), F2, F3,
  F6 (docs) fixed; F4 (test names ending `_nd`: CONVENTIONS §12 cites them) and F5 (2D/3D
  `should_panic` pairs, optional) left for the objective's repo review.
- 2D: unchanged bit for bit (the frozen-body rank-2 tests, CL3.5's oracle,
  `files_round_trip`, `poisson_errors_frozen`). 3D: outputs unchanged (renames only).
- Follow-ups: CL3.6b's roadmap line (the `_nd` test names, `poisson_errors_nd`, the
  `should_panic` pairs).

## 2026-12-02: L4 gate
- Done: gate report `docs/laplace3d/gates/L4.md`: a 3D Poisson baseline over seeds (n = 65,
  seeds 42–44, error 4 mean 9.68e-3 at s = 32 and 64; s = 64 no gain at 5.5× the time;
  §7's cost model within 1 %); met. The roadmap's L4 gate closed 2026-12-02.
- Tests: none new or re-run; an independent agent checked the report's numbers against
  `results/cl4-2.md`, the progress entries, the proposal and GitHub (three small mismatches,
  fixed); `main`'s CI green at `6eec53c` (run 46876373152).
- Checks: none beyond that (docs only: proposal §3.4, §7, §8, §12 and Appendix A, roadmap,
  this log).
- Decisions: signed off by the author 2026-12-02, all as recommended: the gate, C1 (§7's
  whole-run times and inference), C2 (R3 retired on cuda), D6 (one channel, the linear blend
  of the face data), D7 (face sine series, the 2D GRF's spectrum, stream 4), the Laplace
  boundary norm relative to ‖g‖ on ∂Ω, s = 32 for L5, CL5.1 split into CL5.1a–e, CL4.3.
- Review: thermo-nuclear review of #167 and #170 BLOCKED, B, on `train_poisson3d`'s copy of
  `examples/train/common.rs` (drifted: the commit read at the end of a run); no correctness
  or constraint 1 problem (report git-ignored,
  `docs/code-quality/thermo-nuclear-review-2026-12-02-laplace3d-L4-gate.md`). The blocker
  goes to CL4.3, not fixed here.
- 2D: not touched (no code).
- Follow-ups: CL4.3 (placeholder Gauss–Newton values in the 3D example, the author's choice),
  then CL5.1a.

## 2026-12-02: CL4.3 3D example cleanup
- Done: the L4 gate review's steps 1–3. `train_poisson3d` on `examples/train/common.rs`
  (`session`, `env_var("EPOCHS")`, `CHECKPOINT_EVERY`, `training_config(&["adam"], ..)`,
  `run_costs`); its own `reopen`, resume match, `EPOCHS` parse and `RunCosts` literal
  deleted; the commit read first in `main` (CO0.4), which closes optimisers CO0.5 part (2).
  Gauss–Newton literals: placeholders in the 3D example, never read (the author,
  2026-12-02). `evaluate_core` takes `error1` and `plot_run_dir` and builds the evaluation
  once. `nd_boundary_at_rank_two_matches_2d` bitwise. `poisson_matrix` refuses a non-2D run;
  `poisson_plot` and `poisson_resolution` already do (`FNOConfig::init`, their first load).
  Plan `docs/laplace3d/tasks/CL4.3.md`, runs `docs/laplace3d/results/cl4-3.md`.
- Tests: `nd_boundary_at_rank_two_matches_2d` now `to_bits` (was 1e-14), passing. Mac runs
  (metal): a two-epoch n = 33 run before (7a737b2) and after, configs byte-identical,
  `metrics.csv` losses identical, `costs.json` equal but for the times; a resume from the
  last checkpoint and `predict_poisson3d` exit 0, the same errors. The before run recorded a
  commit made during it, the drift fixed here.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo doc`, `cargo test` (647 passed), `cargo test --features datagen` (736 passed);
  example clippy and all-targets clippy again after the last code commit. Not run:
  `gpu_parity` (no backend-sensitive code).
- Decisions: none new (the placeholders: the author, 2026-12-02).
- Review: plan review PASS (advisories: the plan's wording on `common.rs`'s doc, root
  `CLAUDE.md` and `TIME_BUDGET_S`, fixed). Code quality APPROVE with findings, A−: G1 (the
  plot and resolution guards repeat `FNOConfig::init`'s check) fixed by removing them; G2
  and G3 to the roadmap; nits (an older over-long doc line in `common.rs`, `arg` in two
  examples) left.
- 2D: unchanged (no 2D test or oracle edited; `evaluate` builds the same record;
  `poisson_matrix` gains a check every 2D run passes).
- Follow-ups: CL4.3's roadmap line (G2, `Option<GnLiterals>`); CL5.1d's (G3, one 2D/3D
  choice in `evaluate_core`).

## 2026-12-02: CL5.1a Face boundary family
- Done: `pde/poisson/laplace3d` (behind `datagen`): `draw_xi` (six faces' K_MAX² normals on
  ChaCha8 stream 4, face-major, nested in K), `face_coeffs` (each face `grf::forcing_coeffs`:
  τ = 3, α = 2, unit mean square), `extension` (the exact harmonic u, the sinh profile as
  e^{κ(t − 2)}(1 − e^{−2κt})/(1 − e^{−4κ}), no overflow at any K), `eps_k_u` and `T_INF`.
  Faces x = −1, +1, y = −1, +1, z = −1, +1, coordinates the other two axes ascending.
  Plan `docs/laplace3d/tasks/CL5.1a.md`, measurements `docs/laplace3d/results/cl5-1a.md`.
- Tests: ten in `laplace3d::tests`: u = g on all six faces at n = 33, K = 16 (1.1e-15
  relative); Δu by CGL D² at n = 33, K = 4 (1.9e-13 relative) and by the stencil (2.0e-8,
  O(h²)); the fast evaluation against the plain sinh sum (6.9e-16); m(κ) against Simpson;
  draws (face-major order, nesting, stream 4 against streams 0 and 3); the ε_K table (g: the
  2D table, 1.86e-2 at n = 33, 4.92e-3 at n = 65; u: 1.72e-3, 2.32e-4).
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo doc`, `cargo test` (660 passed), `cargo test --features datagen` (759 passed). Not
  run: metal, `gpu_parity` (no backend code).
- Decisions: none new (D7 as signed off at the L4 gate).
- Review: plan review PASS (advisories: `T_INF` named in root `CLAUDE.md`, the full test
  path in the results file, fixed; the nesting test folded into `face_coeffs_are_the_2d_draws`,
  kept). Code quality APPROVE with findings, A−: F1 (one `face` helper, values written in
  (x, y, z) order), F2 (comment), F5 (`kappa`) fixed; F3 to CL5.1c's roadmap line; F4, F6,
  F7 nits left.
- 2D: not touched (new module; `grf` read, not edited; streams 0 and 3 unchanged).
- Follow-ups: CL5.1c's roadmap line (F3: the face order and draw order in its CONVENTIONS
  change). For CL5.1c also: ε_K of g at n = 33 is above 5e-3 (u's is within it); n = 33 is
  for tests and Mac runs only.

## 2026-12-03: CL5.1b Discrete-lifting solver
- Done: `CollocationSolver3d::solve_laplace` (`pde/poisson/collocation`): g read on the six
  faces, the boundary columns of D² at the interior rows (a private field, built in `new`)
  moved to the right-hand side, the interior solved by A3's unchanged `solve`; the faces
  returned bit for bit. Plan `docs/laplace3d/tasks/CL5.1b.md`, measurements
  `docs/laplace3d/results/cl5-1b.md`.
- Tests: `solver_3d_laplace_closed_form_reaches_floor` (CL5.1a's closed form, interior
  zeroed: ≤ 1e-12 max and CC L² from n = 33 for K ≤ (n − 1)/4; 3.2e-8 ≤ 1e-7 at n = 65,
  K = 32; decay in n), `solver_3d_laplace_keeps_boundary`,
  `solver_3d_laplace_residual_at_round_off` (≤ 1.5e-16 scaled),
  `solver_3d_laplace_non_cubic_grid` ([33, 41, 49], 2.0e-13), the wrong-shape panic.
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, datagen clippy,
  `cargo doc` (with and without `datagen`), `cargo test` (676 passed), `cargo test --features
  datagen` (780 passed). Not run: metal, `gpu_parity` (no backend code).
- Decisions: none taken; Q1 (CL5.1c's labels: closed form or A3) put to the author.
- Review: plan review FAIL on the docs only: the results file and CL5.1c's roadmap line
  said Poisson's label check is 1e-12 and that A3 reached the floor at Poisson's production
  K; it is CC-L² ≤ 1e-8 from n = 65, and A3 is 4e-10 there (`results/cl3-2.md`). Corrected,
  with Q1 restated (Laplace 9.7e-9 CC-L² at n = 65, at the edge of that check). Code quality
  APPROVE with findings, A−: F3 (a non-cubic Laplace test) and F1 (D² built once per axis
  in `new`, the 2D-shared `interior_d2` untouched) fixed; F4 (a shared Laplacian test
  helper), F2 (the column-to-face pairing, now commented) and the size note (move A3 to its
  own file before `collocation.rs` reaches 1,000 lines, now 889) left.
- 2D: not touched (`CollocationSolver` unedited; A3's `solve` and `solve_full` unedited, so
  the 3D Poisson labels are unchanged; the existing tests unedited).
- Follow-ups: CL5.1c's roadmap line (Q1, the label tolerance).

## 2026-12-09: CL5.1c Laplace datasets and loader
- Done: the 3D Laplace splits on the one generic split: `dataset::PoissonDim` is a split kind
  (`type Dim`, `sample` → a `Sample` of input, label and check, `INPUT` a `PoissonField`,
  `LABEL_CHECK_TOL`), `LabelCheckError` carries its bound; `pde/poisson/laplace_dataset3d`
  (`Laplace3d`, `generate_laplace_3d`, `write_laplace_split_3d`, `LAPLACE_LABEL_CHECK_TOL`
  1e-7); `laplace3d::blend` (D6's input); `catalogue::Laplace3dSet` (`PoissonDataset<3,
  true>`, `laplace3d_n{n}_K{K}_{split}`) and `GENERATED_LAPLACE_3D`; `PoissonField::G` and
  `load_laplace_uniform_3d` / `load_laplace_uniform_test_3d` (the shared loader with the
  input field as an argument); `examples/generate/laplace3d.rs`. The n = 33 splits written
  on the Mac (4 s; label check 4.6e-6 recorded, error 2 mean 5.6e-3), and on the author's go
  the n = 65 splits on the Mac too (43 s, 4.39 GB + 879 MB; label check max 1.6e-8, worst
  train seed 974, test seed 1,000,049, enforced at 1e-7; error 2 mean 1.8e-3).
  CONVENTIONS version 4 (§12's Laplace statements). Plan
  `docs/laplace3d/tasks/CL5.1c.md`, generation `docs/laplace3d/results/cl5-1c.md`.
- Tests: `laplace3d_names`; `blend_equals_g_on_the_faces` (≤ 1e-15) and
  `blend_is_linear_along_the_normal` (bit for bit, interior ignored);
  `laplace_loader_reads_g` (the Poisson loader's datasets and normalizers bit for bit on the
  same fields under `g`; each loader refuses the other's file by the missing field);
  `generate_laplace_3d_matches_its_parts`, `label_check_enforces_the_laplace_bound`,
  `write_and_load_round_trip`; `label_check_passes_at_n65` (ignored, release: 9.4e-9).
- Checks: ran fmt, the three CI clippy jobs, `cargo clippy --all-targets`, `cargo doc` with
  and without `datagen`, `cargo test` (803 passed), `cargo test --features datagen` (912
  passed); after the last review fixes fmt, both all-targets clippy jobs and the touched
  tests again; after the version bump the whole set again (below the PR). Not run: metal,
  `gpu_parity` (no backend code). Pending: none.
- Decisions: CL5.1b Q1 answered by the author 2026-12-09 (closed-form labels, A3's lifting
  as the check at 1e-7 from n = 65). CONVENTIONS version 4 signed off by the author
  2026-12-09 (as written, the max ratio included); n = 65 on the Mac (the author's go).
- Review: plan review FAIL on one blocker, `poisson_pod`'s exhaustive match on
  `PoissonField` (the datagen build), fixed with an unreachable `G` arm; advisories (the
  missing field named, raw read-back of `g` and `u`, `norms.y`, two docs) fixed. Code
  quality APPROVE with findings, A−: F1 (a named `Sample`, no mode flag) and F2 (`INPUT` a
  `PoissonField`) fixed, nits fixed; F3 (renames) and F4 (one generator driver) to CL5.1d's
  line; F5, F6 notes left.
- 2D: unchanged bit for bit: the 2D generator does the same operations in the same order
  (`Ix2::sample`), pinned by the unedited frozen D2 oracle tests; the oracle
  `label_check_frozen` gains only the `tolerance` line its struct literal needs. The 2D
  loader passes `PoissonField::F`. `poisson_pod` gains an unreachable arm. A new 2D sidecar
  records `convention_version` 4 (metadata, outside D2, as at version 3).
- Follow-ups: CL5.1d's line (F3, F4, `laplace_set_3d`); copying the n = 65 files to the VM
  (the orchestrator, for CL5.1e).

## 2026-12-09: CL5.1d Laplace training and prediction
- Done: `train_poisson3d` trains a Laplace run with `PROBLEM=laplace` (run name
  `laplace3d_fno_…`); a resumed run and `predict_poisson3d` take the problem from the run's
  split files (`PoissonConfig::set_3d`). `catalogue::Problem3d` and `Dataset3d` (a generated
  3D set of either problem). `metrics::poisson::laplace_errors_nd` (errors 2–4 as Poisson's;
  error 5 against g = u on ∂Ω, relative to g in the face CC norm, and the max ratio,
  CONVENTIONS §12) through the one per-sample loop and one face walk; `evaluate_laplace_3d`,
  error 1 quoted from CL5.1b/c. CL4.3 review G3: `evaluate_core` takes one private kind (2D
  with its plot directory, 3D, Laplace 3D), the `too_many_arguments` allow dropped. CL5.1c
  review F3 (`SplitKind`, `PoissonSplit::input`) and F4 (`examples/generate/split3d.rs`, one
  driver for both 3D generators; the wrappers `generate_3d`, `write_split_3d`,
  `generate_laplace_3d`, `write_laplace_split_3d` retired for `dataset::generate_split` and
  `write_split_files`). CONVENTIONS §12 "design §3.3's" (wording). The acceptance run: 2
  epochs at n = 33 on Metal, 1,843 s; test L² 0.400, error 2 5.57e-3 (the sidecar's,
  exactly), error 4 0.442, error 5 RMS 0.197, max ratio 0.312; both cross-checks pass. A
  1-epoch 3D Poisson run through the same examples, evaluated (cross-checks pass). Plan
  `docs/laplace3d/tasks/CL5.1d.md`, run `docs/laplace3d/results/cl5-1d.md`.
- Tests: `laplace_boundary_offset_is_measured` (closed form, 1e-12),
  `laplace_errors_2_to_4_are_poissons` (bit for bit), `evaluate_laplace_3d_differs_only_in_error1`,
  `dataset_3d_lookup_and_files`, `set_3d_follows_the_source`; the existing metrics tests
  unedited, the dataset tests on the generic functions.
- Checks: see the PR (fmt, the CI clippy jobs, `cargo clippy --all-targets`, `cargo doc`,
  `cargo test`, `cargo test --features datagen`). Not run: metal tests, `gpu_parity` (no
  backend code). Pending: none.
- Decisions: none.
- Review: plan review PASS, six advisories (the Poisson run and its record, the `set_3d`
  message, the grids' equality assert, the generator's kind–catalogue pairing fixed; the
  CONVENTIONS Verification line and the Laplace verdict left to follow-ups and CL5.1e). Code
  quality round 1 BLOCKED (the problem a bare `bool`; the wrappers duplicating the generic
  functions), both fixed with S1, P1, P2, T1, T2; round 2 BLOCKED on `catalogue::set_3d`, dead
  after `Dataset3d::lookup`, retired; round 3 APPROVED, advisories left (one fn-pointer
  `match` in `predict_poisson3d`, `generate_sets::<K>(problem)`, n checked in
  `PoissonConfig::set_3d`, the three `evaluate*` wrappers).
- 2D: unchanged bit for bit: `poisson_errors`, `evaluate` and the record keep their values
  (the D2 oracle tests and `nd_boundary_at_rank_two_matches_2d` unedited and passing); the
  renames change no value.
- Follow-ups: the roadmap's CL5.1d line (resume of a finished run; CONVENTIONS §12
  Verification; CL4.3 G2); the Laplace boundary verdict compares error 5 relative to g with
  error 4 relative to u (CL5.1e reads it).

## 2026-12-11: CL5.1e Laplace baseline
- Done: the 3D Laplace baseline on the VM (A100, GPU 0, the three seeds in sequence,
  2026-12-11 10:10–16:04 GMT, commit `20995cb`): n = 65, s = 32, p = 0 (Q1, signed off
  2026-12-10), D4's model, 500 epochs of Adam, seeds 42–44. Error 4 1.92e-2 [1.84e-2–1.99e-2],
  error 3 1.27e-2, error 2 1.376e-2, error 5 relative RMS 3.29e-2 and max ratio 5.19e-2
  (relative to g on ∂Ω), worst sample 140 on every seed; about 7,000 s a run (13.9 s per
  epoch on a shared GPU, against CL4.2's 11.4 s). A perfect learner (R u) on the Mac gives
  error 2 1.376e-2 and error 5 3.20e-2 at s = 32, 1.84e-3 and 1.07e-3 at s = 64: at s = 32 the
  transfer dominates both, and `predict_poisson3d`'s "ablation warranted" (ratio 1.67–1.78)
  is the transfer's. Against CL4.2's Poisson at s = 32: error 3 1.3×, error 4 2×. Plan
  `docs/laplace3d/tasks/CL5.1e.md`, results `docs/laplace3d/results/cl5-1e.md`.
- Tests: none (measurements). Per run: mean error 3 against `metrics.csv` (≤ 7.2e-8, tolerance
  1e-5); the sidecar's error 2 check skipped (s = 64 sidecar), both values reproduced by the
  perfect-learner measurement; `gpu_parity` 9/9 on cuda before the runs.
- Checks: docs only (the links). Pending: none.
- Decisions: Q1, p = 0 (2026-12-10). Q2, CL5.1f at s = 64: deferred to after the
  supervisors' meeting of 2026-12-14 (the author, 2026-12-11); CL5.1f stays proposed.
- Review: docs only; the results checked against `errors.json`, `costs.json`, `metrics.csv`
  and the logs.
- 2D: unchanged (no code).
- Follow-ups: CL5.1f (the roadmap line: s = 64, and the perfect learner's error 5 in
  `predict_poisson3d`).

## 2026-12-19: CL5.1f Laplace baseline at s = 64
- Done: `metrics::poisson::laplace_floor_errors` (a perfect learner's errors, prediction
  R u), and `predict_poisson3d` prints its error 5 after a Laplace run's report beside the
  run's (printed only; `errors.json` unchanged, its record shared with 2D). The baseline at
  s = 64 on the VM (A100, commit `e496078`; seeds 42, 44 on GPU 0 and 43 on GPU 1,
  2026-12-18 14:09 to 2026-12-19 08:09 UTC; the author's go 2026-12-16): n = 65, p = 0,
  D4's model, 500 epochs of Adam. Error 4 2.55e-2 [2.40e-2–2.69e-2], 1.33× s = 32's: error 2
  falls 7.5× to 1.84e-3 but error 3 nearly doubles (1.27e-2 to 2.41e-2; train MSE at the end
  3.7× s = 32's). Error 5 relative RMS 1.32e-2 (0.40× s = 32's), max ratio 4.09e-2; the floor's
  1.07e-3 is 7–9 % of it, so the "ablation warranted" verdict (0.47–0.56) is the model's at
  s = 64, where at s = 32 it was the transfer's. About 32,000 s a run (64 s per epoch), as
  CL4.2's s = 64 Poisson runs. Plan `docs/laplace3d/tasks/CL5.1f.md`, results
  `docs/laplace3d/results/cl5-1f.md`.
- Tests: `laplace_floor_is_the_round_trip_on_the_boundary` (P R u summed face by face with
  the CC weights, 1e-12; error 3 zero; error 4 equal to error 2 bit for bit). Per run: error 2
  against the sidecar (1.3e-14, tolerance 1e-12) and mean error 3 against `metrics.csv`
  (≤ 4.6e-8, tolerance 1e-5); `gpu_parity` 9/9 on cuda before the runs.
- Checks: see the PR (fmt, the CI clippy jobs, `cargo clippy --all-targets`, `cargo doc`,
  `cargo test` 898 passed, rerun 2026-12-18 in the worktree's own build folder;
  `cargo test --features datagen` 1,052 passed in the shared one, not rerun). Not run: metal
  tests, `gpu_parity` on the Mac (no backend code). Pending: none.
- Decisions: the author's go for s = 64, 2026-12-16 (CL5.1e Q2).
- Review: plan review PASS, advisories (the doc's "separates" against "read against";
  unguarded divisions in the printed line). Code quality APPROVE with F1 (a third switch on
  `set.problem` in `predict_poisson3d`'s main) and F2 (the floor line's last ratio divides by
  the run's error 4), left so that the code merged is the VM's binary.
- 2D: unchanged bit for bit: no existing function edited, no record changed; `main`'s and
  this branch's `predict_poisson3d` write byte-identical `errors.json` on CL5.1e's seed 42 run
  (each built in its own folder).
- Follow-ups: the roadmap's CL5.1f line (F1, F2; the L5 gate's questions: its learning grid,
  and a hard-constraint task).
