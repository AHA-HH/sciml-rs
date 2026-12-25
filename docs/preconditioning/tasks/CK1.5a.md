# CK1.5a The timing probe and C1's periodic form

Started 2026-12-23 on `preconditioning/ck1-5a` (the author's go of 2026-12-23). Roadmap: "CK1.5a
The timing probe and C1's periodic form. A probe first: 3 steps each of C0p, C0d and C4 at D20's
setting (`train_burgers`, `RECIPE=petscml`, `OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=0`,
`GN_SOLVE=dual`, `GN_OUTPUT_PRECONDITIONER=c4`) on Flex and Metal, seconds per step and per C4
build, which fixes the backend and D20's fallback. Then C1f (D21) …". Proposal
(`docs/design/ntk-preconditioning.md`, draft 0.4): §5.7 (the stage, C1f's algorithm and cost),
§10, §12 D19–D21; §1.4.

## Goal

Measure a Burgers Gauss–Newton step on the Mac (t, seconds a batch product), which fixes CK1.5b's
backend and N (D20: 1,000, or 200 if a C0d step takes over 120 s), and build C1f, C1 in the 1D
periodic real-Fourier form, so `train_burgers`'s `GN_OUTPUT_PRECONDITIONER=c1` runs.

## Acceptance (roadmap *Done when*, verbatim)

"the probe's table in the task's plan; C1f symmetric positive definite on random vectors and
equal to its dense definition on a small kernel; resume bit for bit; constraint 1 (the
`fno_bit_identity` dumps, every existing test unedited)."

Proposal §5.7, C1f: "*Build:* F, the s × s orthonormal real Fourier basis; q Rademacher probes z
(m entries); for each, K(F z) and then d̂ += (Fᵀ K F z) ⊙ z per sample; d̂ = the mean over probes
and samples, clamped at 0 (s values) … *Apply:* M⁻¹r = F diag(d̂ + c)⁻¹ Fᵀ r on each sample."

## Read first

- `optim/gauss_newton/output.rs` (C1 `SineDiagonal`, C4 `Nystrom`, `OutputPreconditionerConfig`,
  `OutputFactors`), `state.rs` (the output section's bytes), `output/tests.rs`.
- `examples/train/common/config.rs` (`GnLiterals::grid_side`, `output_space`, `option_tags`),
  `examples/train/burgers.rs`, and the other training examples that set `grid_side`.

## The probe

Release builds of `train_burgers`, nothing else computing on the Mac (M2 Pro), `RECIPE=petscml OPTIMIZER=gauss-newton
GN_WEIGHT_DECAY=0 EPOCHS=3`, per arm: C0p (as is: D12's Hutchinson diagonal), C0d
(`GN_SOLVE=dual`), C4 (`GN_SOLVE=dual GN_OUTPUT_PRECONDITIONER=c4`, ℓ = 200); on Flex, then on
Metal (`--features metal`). Seconds per step from `gn_steps.csv`, the C4 build from its first step
less its later ones (per product), t = a step's seconds over its batch products (passes / 4). Runs
in `runs/1d_burgers_ntk_probe/` of the main checkout. Results below.

Run 2026-12-23 at e0cf446 (C1f added, so the probe also smoke-tests `c1` on Burgers), M2 Pro,
nothing else computing, binaries built once and copied out (no rebuild between runs). A batch
product is a VJP and a finite-difference JVP, 4 passes (3 forward, 1 backward), so a step's
products are (forward + backward passes) / 4; t is a step's wall time over them.

| Backend | Arm | Step 0 (s; products) | Steps 1, 2 (s) | CG its (0, 1, 2) | t (s a product) |
| --- | --- | --- | --- | --- | --- |
| Flex | C0p | 12.6; 11.8 | 7.35, 9.46 | 5, 6, 8 | 0.95–0.98 |
| Flex | C0d | 5.64; 5.75 | 4.66, 4.61 | 3, 3, 3 | 0.97–0.98 |
| Flex | C1f | 26.1; 25.75 (20 probes) | 4.86, 4.84 | 3, 3, 3 | 1.01–1.02 |
| Flex | C4 | 197.0; 203.75 (200 columns) | 3.67, 3.70 | 1, 2, 2 | 0.97–0.99 |
| Metal | C0p | 32.7; 12.75 | 1.50, 1.19 | 6, 8, 7 | 0.136–0.153 (step 0: autotune) |
| Metal | C0d | 4.16; 5.75 | 0.64, 0.64 | 3, 3, 3 | 0.135 |
| Metal | C1f | 12.7; 25.75 | 0.65, 0.65 | 3, 3, 3 | 0.136 |
| Metal | C4 | 50.7; 203.75 | 0.55, 0.52 | 1, 2, 2 | 0.139–0.146 (the build 0.25) |

- **t ≈ 0.96 s on Flex and 0.135 s on Metal** (steady steps), the C4 build 0.97 s a product on
  Flex and 0.25 s on Metal (its first step also pays Metal's kernel autotune).
- **D20's fallback does not apply: N = 1,000, on Metal.** A G0 step of about 140 batch products
  (CP2.4) is about 19 s on Metal, under 120 s (about 135 s on Flex, over it). A Gauss–Newton arm
  to 1e-3 (about 6,000 t s, §5.7) is then about 14 min, up to 32 min at the 100-step cap; C4's
  builds 50 s each. `N_TRAIN` is not needed.
- These first steps take 1–8 CG iterations at λ ≈ 1; later steps take more (up to the cap of
  100), which t covers and these step times do not.
- Flex and Metal start from different weights (each backend's own initialisation RNG: Φ at
  step 0 is 0.5109 on Flex, 0.5003 on Metal) and take the same CG counts: CK1.5b compares its
  arms on one backend (Metal), and Metal's results can also differ between checkouts (its
  autotune cache), so its runs are compared with each other, not with Flex runs.

## Changes

- **`optim/gauss_newton/output.rs`:** `OutputPreconditionerConfig::FourierDiagonal { points,
  probes }` and `FourierDiagonal { basis: [s, s], diagonal: [s] }`: F the orthonormal real Fourier
  basis of s periodic points (the constant, cos and sin pairs, and the alternating mode at even
  s); `build` as §5.7 (q probes, K(F z), d̂ the mean of (Fᵀ K F z) ⊙ z over probes and samples,
  clamped at 0); `apply` M⁻¹r = F diag(d̂ + c)⁻¹ Fᵀ r per sample; `OutputFactors::FourierDiagonal`.
- **`state.rs`:** kind 2 in the output section (F and d̂ as `[1, s]`); kinds 0 and 1 and a state
  without the section read as before, so older checkpoints load.
- **`examples/train/common/config.rs`:** `GnLiterals::periodic_points: Option<usize>` beside
  `grid_side`, so `GN_OUTPUT_PRECONDITIONER=c1` builds C1 on a 2D grid and C1f on a periodic
  one; run-name tag `_dual_c1f` for C1f. `burgers.rs` passes `dataset_cfg.s()` (SUBSAMPLE's
  grid); the other examples `None`. (An enum `OutputGrid` was tried first: `common/` is compiled
  into every training example with no `dead_code` allows, and its variants are not all
  constructed in each.) `N_TRAIN` for Burgers only if the probe asks (D20): it does not.
- Conventions: none. Dependencies: none.

## Tests that prove it

- C1f's basis orthonormal (FᵀF = I to 1e-6) at even and odd s.
- C1f on a small dense kernel (B = 2, s = 16, the m = 32 of C1's tests, whose fixtures it
  reuses): K block-diagonal with each block diagonal in F's coordinates, so every probe recovers
  the mean diagonal exactly; d̂ equal to it to 1e-5, and `apply` equal to the dense (K + cI)⁻¹ to
  1e-4 at c = 1e-2 and 1 (f32, as C1's twin).
- SPD on random vectors: rᵀM⁻¹r > 0 and ⟨M⁻¹a, b⟩ = ⟨a, M⁻¹b⟩ to 1e-5.
- The state's bytes round-trip C1f bit for bit; C1 and C4 states read as before (the existing
  state tests unedited); a Gauss–Newton run with C1f resumed from its state takes the same next
  step bit for bit.
- Constraint 1: `tests/fno_bit_identity.rs` dumps `cmp`-equal to 8abe309's; every existing test
  passing unedited.

## Checks

`/verify`: fmt, the three clippys, `cargo test`, `cargo doc`, the dumps against 8abe309 (debug,
separate target folders). Datagen: no datagen code changed (CI runs it). Metal: the probe runs
on Metal; no backend-specific code changes.

## VM runs

None.

## Constraints and risks

- Constraint 1: C1 (2D) and C4 unchanged; a new enum variant and state kind only. The
  `grid_side` → `grid` change is example-side and keeps `train_poisson`'s `c1` the sine basis.
- The coordinate channel breaks translation equivariance, so the kernel is not circulant; C1f
  estimates only the batch's mean diagonal in F's basis (§5.7); CK1.5b measures whether it pays.

## Pending runs

None.

## Open questions

None yet.
