# CL5.1d Laplace training and prediction

Started 2026-12-09 on `laplace3d/cl5-1d` (the author's go, 2026-12-09). Roadmap: "CL5.1d
Laplace training and prediction. The Laplace errors with the ‖g‖ boundary norm, reusing
`train_poisson3d` / `predict_poisson3d`'s bodies (after CL4.3) rather than copying them."
With it: CL4.3 review G3, CL5.1c review F3 and F4, `laplace_set_3d`. Proposal: §1.4, §2,
§3.4 (D6, the boundary error), §3.5, §10; CONVENTIONS §12 (version 4).

## Goal
Train an `FNO<5>` on the Laplace splits and evaluate it with errors 2–5, error 5 relative to
g on ∂Ω, through the 3D Poisson examples.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"a short n = 33 run on the Mac is evaluated." Proposal §3.5: "For Laplace (L5) error 5 is
‖û − g‖ on ∂Ω in the same norm"; §3.4: "relative to ‖g‖ on ∂Ω in the face CC norm, not to
‖u‖". CONVENTIONS §12 (v4): e₅ = √(Σ_faces Σ w_a w_b (û − g)²) / √(Σ_faces Σ w_a w_b g²),
the max ratio max_∂Ω |û − g| / max_∂Ω |g| beside it.

## Read first
`examples/train/poisson3d.rs`, `examples/predict/poisson3d.rs`, `metrics/poisson/{mod,
tests}.rs`, `data/catalogue.rs`, `pde/poisson/{dataset, dataset3d, laplace_dataset3d}.rs`,
`examples/generate/{poisson3d, laplace3d}.rs`, CONVENTIONS §12.

## Changes
1. `metrics::poisson`: `laplace_errors_nd(pred, u, transfers)`, errors 2–4 as
   `poisson_errors_nd` (one per-sample loop, the boundary choice its only difference); error 5
   with g = u on ∂Ω (the label equals g there): the face CC norm of û − u over that of u, and
   max |û − u| over max |u| on the faces. The Poisson path keeps its code.
   `evaluate_laplace_3d` (error 1 quoted: closed-form labels, A3 lifting check), and G3:
   `evaluate_core` takes one private choice of kind (2D with the run directory for the plot
   hint, 3D, Laplace 3D) in place of `error1` and `plot_run_dir`, its `too_many_arguments`
   allow dropped. `PoissonErrors` and `PoissonErrorsRecord` docs name the Laplace meaning
   of the error 5 fields; no field added (a 2D `errors.json` unchanged).
2. `data::catalogue`: `laplace_set_3d(n)`; `Dataset3d`, the 3D set of either problem
   (`lookup(laplace, n)`, `of_file` from a split's file name, `k`, `npz`, `json`,
   `is_laplace`), so the examples name files through one value. `NoSet3d` names the problem.
3. `examples/train/poisson3d.rs`: `PROBLEM=laplace` (unset or `poisson`: today's) for a new
   run: the Laplace set, `load_laplace_uniform_3d`, run name `laplace3d_fno_…`; a resumed run
   takes the problem from its saved split file. `examples/predict/poisson3d.rs`: the problem
   from the run's data config; the Laplace loader, errors and evaluation. Docs of both.
4. F3: `dataset::PoissonDim` → `SplitKind`, `PoissonSplit::f` → `input` (the frozen 2D
   oracle's destructuring follows the field name, no logic edited). F4:
   `examples/generate/poisson3d.rs` and `laplace3d.rs` on one shared driver
   (`examples/generate/split3d.rs`, `#[path]`-included, as `poisson_score.rs`), through
   `generate_split` / `write_split_files` made public.
5. CONVENTIONS §12: "§3.3's 2D GRF" → "design §3.3's 2D GRF" (wording, no meaning change,
   the author 2026-12-09; no version bump).

## Tests that prove it
1. `laplace_boundary_offset_is_measured` (closed form): u_k = c_k (1 + xyz) on the n = 9 CGL
   cube, pred = R u + c. T_uc reproduces it, so û − g = c on ∂Ω: rel RMS =
   (c / c_k) √(24 · 9 / 240), max ratio c / (2 c_k), to 1e-12.
2. `laplace_errors_2_to_4_are_poissons`: on 3D fields, `laplace_errors_nd`'s transfer, model,
   total and u_norm equal `poisson_errors_nd`'s bit for bit.
3. `evaluate_laplace_3d_differs_only_in_error1`: as `evaluate_3d_differs_only_in_error1_and_the_plot_hint`.
4. The existing 2D and 3D metrics tests unedited (constraint 1, the frozen oracles).
5. `dataset_3d_lookup_and_files`: `Dataset3d` names the files of both sets, `of_file`
   inverts `npz`, `NoSet3d` messages; `GENERATED_LAPLACE_3D`'s n equal `GENERATED_3D`'s.
6. The renames and the driver: the existing `dataset`, `dataset3d`, `laplace_dataset3d`
   tests pass unedited but for the names.

## Checks
`/verify` (fmt, the CI clippy jobs, all-targets clippy, datagen clippy, `cargo doc`, `cargo
test`, `cargo test --features datagen`). The acceptance run on the Mac (metal):
`PROBLEM=laplace EPOCHS=2 cargo run --release --features metal --example train_poisson3d -- 4 33`,
then `predict_poisson3d -- runs/<dir>`; a resume of it; and a 2-epoch Poisson run's
`predict_poisson3d` unchanged in form. The touched tests with `--features metal` are not
needed (no backend code). Results: `docs/laplace3d/results/cl5-1d.md`.

## VM runs
None (CL5.1e is the baseline).

## Constraints and risks
- Constraint 1: the 2D `poisson_errors`, `evaluate` and their record are untouched in
  output; G3 changes only how `evaluate_core` receives its two kind-dependent inputs (the
  2D report and record pinned by the existing tests). The renames change no value.
- The boundary verdict for Laplace compares an error 5 relative to ‖g‖_∂Ω with error 4
  relative to ‖u‖_Ω; kept as is and noted in the report (CL5.1e reads it).

## Pending runs
None yet.

## Open questions
None.
