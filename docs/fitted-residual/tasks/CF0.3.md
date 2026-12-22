# CF0.3 The metric study

Started 2026-12-22 on `fitted-residual/cf0-3`. Roadmap: "CF0.3 The metric study" (F0b).
Proposal (`docs/design/fitted-residual-preconditioner.md`, draft 0.6): §15.8; §1.4,
§15.3–§15.7, §15.9; D11–D19 signed off 2026-12-21.

Split 2026-12-22 (roadmap): **CF0.3a** the program and its tests, **CF0.3b** the study, the
report and the verdicts. This plan covers both.

## Goal

Measure on dense kernels, before any trainer code, whether a metric built from the map f → u
helps Gauss–Newton's solve (HM1) or gradient descent (HM2) on the FNO's data loss.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

"`docs/fitted-residual/results/CF0.3.md` with HM1 and HM2 judged and the gate's branch named."

HM1 and HM2 as proposal §15.7 states them; the gate's branches as §15.8 lists them.

## Read first

- `docs/preconditioning/results/CK0.3.md` and `examples/predict/ntk_study/`: the kernels, the
  shift convention, the CG count.
- `hmatrix/{fit,peel,hodlr}.rs`; `chebyshev/transfer`; `pde/poisson/collocation.rs`.

## Changes

- `examples/predict/metric_study/` (new, `datagen`, `test = true`): `measure` writes one
  `<run>_s<s>.tsv` per run and grid and skips finished matrices; `tables` writes the Markdown
  and applies the rules below.
- `docs/fitted-residual/results/CF0.3.md`, the roadmap, the progress log,
  `docs/experiments.md`, root `CLAUDE.md` (Commands).
- `src/`: nothing (D18). `ntk_study` is run unchanged. Conventions and dependencies: none.

### Definitions, fixed before any measurement

- **Matrices.** s = 32: the 4-sample matrix. s = 64: the three 2-sample matrices with sample 0.
  Shift c = Bλ with B = 100, λ ∈ {1e-2, 1e-5, 1e-8}; the first is reported, not judged.
- **G** = (T_cu ⊗ T_cu) S (T_uc ⊗ T_uc), S the collocation solve at n = 129. The boundary rows
  of G are zero, so GGᵀ is singular there. Every null direction takes the smallest non-null
  eigenvalue: the metric is continued, not infinite.
- **Every arm** is M = V diag(m) Vᵀ on each sample's block, scaled so that φ₁₁ᵀMφ₁₁ = 1, φ₁₁
  the lowest unit sine mode.
- **Mspan.** U = QΣZᵀ cut at σ > τσ₁; W = F Z Σ⁻¹, so F U⁺ = W Qᵀ; M = Q(WᵀW)^{α/2}Qᵀ + tail.
  The tail c is M's largest on-span eigenvalue; the control is c = 1 after the scaling.
- **Mpod.** (C_u + δI)^{−α/2}, δ = τ λ₁(C_u), C_u = UUᵀ/N, uncentred.
- **Mfit.** (ĜĜᵀ + δI)^{−α/2}, δ = 1/λ₁(WᵀW) at the same τ: the square of the map's smallest
  gain on the span. Leaves of 64 points, rank 20 (CF0.2). The ridge ρ ∈ {1e-8, …, 1} is the one
  of least error on the last fifth of the run's pairs, fitted to the others; the map is then
  fitted to all of them.
- **Mprobe.** `peel` of (G + Gᵀ)/2 at rank 20, oversampling 10, damped as Mfit.
- **C1.** (d̂ + c)⁻¹ on K's mean sine diagonal over the matrix's samples, as CK0.3.
- **Mex, shifted** (reported, not judged): (d₁₁M_α⁻¹ + c)⁻¹, d₁₁ the first entry of d̂. It tells a
  wrong power law from a missing shift, which C1 has and M_α does not.
- **τ.** D14's rule, τ^(−α) below the exact metric's largest eigenvalue, about ((s − 2)²)^α,
  admits τ = 1e-2 only, at both grids. The judged τ is 1e-2; the others are the sweep.
- **CG counts,** to a relative residual of 1e-2, on two right-hand sides. *White*: random, in
  the symmetrised system, so with equal parts in every eigenvector in expectation; it stands
  for CK0.3's and is the judged one. *Own*: the run's error, stopped on the unpreconditioned
  residual. Every system stops at 5,000 iterations, CK0.3's cap; such a count is printed as
  "≥ 5000" and compared as 5,000. Where M0 is capped, (a) can then only fail wrongly, never
  hold wrongly; the report names any case that turns on it. At the unjudged τ only the
  preconditioner's white count is taken.
- **κ** of M^½(K + cI)M^½ by Lanczos on it and on its inverse.
- **V1's step.** e + JΔθ = c M^{−½}(M^½KM^½ + cI)⁻¹M^½e by Cholesky, at the judged τ.
- **Gradient descent.** e ← e − ηKMe, η = 1/λ₁(M^½KM^½), from the run's own error; the L² norm
  after 10, 100 and 1,000 steps. HM2 is judged at 1,000.
- **p** per sample: the least-squares slope of log diag(K) against log 1/μ_kl, over the interior
  modes with k, l ≤ 12 (those the FNO keeps) and over all.

### Rules for the verdicts

- **One α (the author's decision, 2026-12-22).** The verdict is judged at a single α for all
  runs, grids and λ. The best α of each case, the plan's earlier rule, is reported beside it and
  not judged.
- **How the one α is chosen.** Per arm, by the same rule for every arm: the α of least geometric
  mean, over the judged runs, grids and λ (1e-5 and 1e-8) with equal weight, of the arm's white
  count over M0's; at s = 64 a case is first averaged, geometrically, over its three matrices. A
  capped count enters as 5,000; the smaller α wins a tie. It is per arm because the arms' powers
  do not compare: C_u already carries the forcings' decay (§15.7). The table also gives every
  arm at each common α.
- **HM2** has its own one α per arm, by the same rule on the L² error after 1,000 steps over M0's.
  HM2 at HM1's α is read off the same table.
- **Confirmed by the author, 2026-12-22,** before the study ended: the one α is per arm, not
  shared by all arms, and HM2 has its own, each chosen on all the judged cases by the rule above.
- A limit the report states: each α is chosen on the cases it is judged on, which favours the
  arms somewhat.
- What was known when this rule was written: the discarded trial's tables (the Adam run at
  s = 32, every α), and from the study's log the counts of each family's first arm, α = 1/2. No
  other stored result had been looked at. The first version of this plan took each case's best α.
- A condition holds when it holds for every matrix of the three runs of CK0.3 at λ = 1e-5 and
  1e-8. The one-epoch run is reported, not judged.
- (b), (c) for Mfit and Mprobe, and "does as well as" are judged at s = 64 only. A bar arm does
  as well when its count is within 2× of Mfit's and of Mprobe's and below the cap.
- HM2 asks for Mex and Mfit both, on every judged run and grid.

### Changed after the trial, 2026-12-22

The trial (the Adam run at s = 32, 12 minutes) ran under two other definitions, which the plan
review found wrong; its numbers are discarded.
- The cap of an arm was M0's count. It hid V1's counts and C1's, and could fail (b) where the
  bar arm's true count lies above M0's.
- Mfit's ridge was picked on the 200 test pairs. §15.8 gives a data arm its run's training
  pairs only.

Of the proposal's list, two controls are not run: Mex as a DST power law (§15.7; Mex itself is
exact) and D14's Jacobi tail for Mspan (its c = 1 control is). The author's decision,
2026-12-22: both are left out and the study runs as planned; the report says that the verdict is
judged without them.

## Tests that prove it

- The block CG against a dense eigendecomposition: counts equal to CK0.3's `conditioning`
  recursion on a right-hand side with equal parts in every eigenvector, for both systems.
- κ, V1's step and the gradient-descent error against dense references on a small kernel.
- G applied to sampled forcings equals the solver with the transfers.
- Mspan with τ → 0 on pairs that span the space equals Mex; every arm has φ₁₁ᵀMφ₁₁ = 1.
- Ĝ + δI by the shifted `Hodlr::solve` against the dense solve.
- The verdict rules on made-up counts.

In the study: M0's and C1's counts at s = 32 against CK0.3's table (107, 474, 418 and 135,
1,050, 986 at λ = 1e-5), a different right-hand side with the same expectation.

## Checks

`/verify`: fmt, clippy (default, examples, all targets, `datagen` all targets), `cargo test`,
`cargo test --features datagen`, `cargo doc`; `git diff origin/main -- src` empty.

## VM runs

None. On the Mac: the one-epoch run and its kernels, about 25 minutes and 1.1 GB; the study,
estimated at 10 to 20 hours unattended beside other work, about 5 GB of memory and under 1 MB of output.

## Constraints and risks

Constraint 1: nothing in `src/` changes, so no existing output can. Four samples and two-sample
matrices are a feasibility study, not statistics (CK0.3).

## Pending runs

None. The study ran 2026-12-22, 10:27 to 22:09 UTC, on the Mac
(`runs/2d_poisson_metric_study/`, log `logs/study.log`): four runs at s = 32 and 64. Its binary is the code of `6fd4766`, built just
before that commit from the uncommitted tree; a rebuild of the commit from a clean checkout is
identical byte for byte (`PROVENANCE.md` there). What `measure` runs is the same at #332's head
`a104615`; the report's tables come from `99e2530`'s `tables`, with the later fixes and the one α.

## Open questions

For the author's sign-off, in `results/CF0.3.md`: the verdicts and the branch, D13, D15.
