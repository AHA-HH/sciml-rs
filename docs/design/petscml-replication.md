# Replicating PETScML's FNO results and explaining their plateau: design proposal

Draft 0.5, 2026-12-21 (the author's requests of 2026-12-21: P5, experiments on why the
Navier–Stokes stall happens; D14–D22 signed off or decided 2026-12-21 (the author), Section 12; Appendix A).
Draft 0.4, 2026-12-10 (P2's gate). Draft 0.1, 2026-12-03, was signed off by the
author 2026-12-03: D0–D8 as recommended (Section 12), so this proposal is the plan of record. No convention changes. It turns the author's supervisor meeting of 2026-12 and the author's
reading of Zampini, Zerbinati, Turkiyyah and Keyes (2024), "PETScML: Second-order solvers for
training regression problems in Scientific Machine Learning" (arXiv 2403.12188v1, PASC '24;
"PETScML" below), into an objective of its own. Section 12 lists the decisions it needs from
the author. Appendix A keeps the revision history.

> `docs/CONVENTIONS.md` takes precedence over this document. Nothing here changes a
> convention.

Recommendation in one paragraph: PETScML trains the FNO on 1D Burgers and on 2D
Navier–Stokes with a stochastic first-order reference (AdamW) and with second-order solvers
(L-BFGS, Newton line search and trust region, each also with a Gauss–Newton Hessian), and
reports that the second-order solvers reach test errors one to two orders of magnitude lower,
after "an initial plateau phase". It does not explain the plateau, reports no timings, and
counts cost in epochs and oracle calls. This objective first reruns their four FNO solvers
that matter here (REF, TR-GN, LS-GN, L-BFGS) **in their own library**, in f64 as published,
with every per-step quantity logged (P1); then tests named hypotheses for the plateau by
ablation in their code, and sets our matrix-free Levenberg–Marquardt Gauss–Newton beside
them on the same axes (P2); writes their trust-region and line-search Gauss–Newton in Rust
only for the questions P2 leaves open (P3); and repeats the replication on Navier–Stokes
(P4); then asks why the Navier–Stokes stall happens, by one-factor arms of our own
Gauss–Newton and AdamW against CP4.4b's runs (P5, added 2026-12-21). The output is a replication record and a list of the gaps in PETScML's evidence, for
the author's own paper.

## 1. Purpose, scope and non-goals

### 1.1 Purpose

The author is writing a paper on second-order training of the FNO. PETScML is the closest
published work, and its FNO results plateau before converging. The objective has two aims,
in this order:

1. **Replicate** PETScML's FNO results: Burgers 1D (§4.1.1, Figs. 1–2) and Navier–Stokes
   (§4.1.2, Fig. 3), for the reference solver, TR-GN, LS-GN and L-BFGS.
2. **Explain the plateau**: find what produces the second-order solvers' initial plateau,
   by testing named hypotheses (Section 5), and so find the gaps in PETScML's account that
   the author's paper can fill.

### 1.2 In scope

- **P0, setup:** PETScML's library installed on the VM; the Burgers and Navier–Stokes data;
  our drivers for their two FNO cases (their public repository has none, Section 2.3); the
  per-step logging.
- **P1, Burgers in their code:** REF, TR-GN, LS-GN and L-BFGS at their published settings,
  instrumented; the hybrid (Fig. 2) at their settings.
- **P2, the plateau:** the hypotheses of Section 5 tested by ablation in their code; every
  run on four axes (epochs, optimiser steps, oracle calls, wall clock); our Gauss–Newton
  (CO1.3's runs, and new ones where needed) beside theirs.
- **P3, their solvers in Rust (conditional):** TR-GN and LS-GN on our Gauss–Newton building
  blocks, only for the questions P2's gate names.
- **P4, Navier–Stokes:** P1 and the comparison on their 2D Navier–Stokes case, in their code
  and in ours.
- **P5, why the Navier–Stokes stall happens** (added 2026-12-21, the author): one-factor arms
  against CP4.4b's AdamW and Gauss–Newton runs (seeds 42–44, the baseline): plain Adam, the
  hybrid, damped against fixed-damping Gauss–Newton, the batch, and stochastic against
  deterministic (Sections 5.1 and 7.1). The author's f16 request moved to the library's M5
  (#320) with TF32, as cost comparisons (D20, 2026-12-21).

### 1.3 Non-goals

- PETScML's DeepONet and GreenLearning cases (§4.2–§4.4): sciml-rs has neither model (the
  author, 2026-12-03).
- The exact-Hessian variants TR and LS: the author named TR-GN, LS-GN and L-BFGS. Their
  Burgers legend values are quoted for context only.
- The preconditioned loss (an approximate inverse Laplacian in the loss, from the meeting):
  parked as optional extra work (the author, 2026-12-03), Section 11.
- Any change to the optimisers objective's arms or results; any 3D work (the 3D lane is
  paused, 2026-12-03).
- Tuning their solvers beyond the ablations Section 5 names.
- f16 and TF32 runs (the author, 2026-12-21, D20): cost comparisons for the library's M5
  (#320), not P5's. Gauss–Newton in f16 is a known limit, not a task: it needs an exact forward-mode J v (or a double backward), which Burn 0.23.0-pre.2 lacks; with central differences (step ∛ε, `default_rel_step`) the products' error is about ε^(2/3), about 1e-2 in f16 (about 2e-5 in f32); mixed precision also runs on the plain optimiser path only (`TrainingConfig::validate`).

### 1.4 Anti-goals

- A "replication" that only reruns our own solver in their setting. Draft 0.2 of the
  optimisers proposal did that (its O1, CO1.3); it cannot say whether the plateau is in
  their solver, because it never runs their solver.
- A plateau explanation that is not tested: every hypothesis in Section 5 has an ablation
  that would remove the plateau if it were the cause.
- Mixing up the final-accuracy gap with the plateau. Their loss reaches 1e-11, which f32 cannot;
  precision bears on the floor, not on the early phase, and the two are reported apart.

### 1.5 Guiding principle

**Constraint 1:** every existing output stays bit for bit identical, as in every objective:
the FNO, the Adam, AdamW, Gauss–Newton, L-BFGS and SOAP paths, their run files, and every
2D and 3D result. Python stays outside the crate and outside CI (as `tools/parity/`). New
Rust code is additive.

## 2. What PETScML reports, and what we have

### 2.1 Their FNO settings (§4, §4.1)

| | Burgers 1D (§4.1.1) | Navier–Stokes (§4.1.2) |
| --- | --- | --- |
| Data | Li et al.'s `burgers_data_R10.mat`, s = 128, 1,000 train, 100 test | Li et al.'s ν = 1e-3 vorticity data (`NavierStokes_V1e-3_N5000_T50.mat`), 64 × 64, 10 steps in, 40 out, 1,000 train, 200 test |
| Model | dense 64, 4 Fourier layers, 16 modes, width 64, dense 128, GELU; **549,569** parameters; DM-Haiku on JAX, complex arithmetic emulated | Li et al.'s `fourier_3d.py` (PyTorch), a space-time FNO with input normalisation; **6,558,537** parameters |
| Loss, metric | mean squared relative L² (eq. 6); mean relative L² (eq. 7), best so far | the same |
| REF | AdamW, weight decay 1e-4, batch 20, lr 1e-3 halved every 100 epochs (Optax) | the same, batch 10 |
| Second-order | full batch, **f64**; Armijo backtracking for L-BFGS and LS-GN; L-BFGS history 30; LS-GN forcing term from [1], ν₀ = 0.9; TR: accept if ρ > 0.001, δ₀ = 0.2, ×0.25 if ρ < 0.25, ×2 if ρ > 0.75, δ ≤ 10; CG ≤ 100 with an L-BFGS(5) preconditioner; stop when a line search fails, the radius cannot shrink further, or the iteration cap is reached (not stated) | the same; the exact-Hessian runs ran out of memory |
| Runs | one run per solver, one shared initialisation; A100 80 GB | the same |
| Axes | epochs and oracle calls (objective 1, gradient 2, GN product 2, exact Hessian product 4, scaled by batch fraction); "we will not discuss computational timings" | the same |

### 2.2 Their numbers (figure legends, the minimum over the run)

| | Burgers loss | Burgers test | Navier–Stokes loss | Navier–Stokes test |
| --- | --- | --- | --- | --- |
| REF | 7.2e-07 | **1.4e-03** | 1.9e-05 | **9.9e-03** |
| L-BFGS | 1.2e-10 | 9.0e-05 | 2.8e-06 | 5.5e-03 |
| LS-GN | 1.9e-11 | 4.8e-05 | 1.0e-05 | 6.9e-03 |
| TR-GN | 3.0e-11 | 3.2e-05 | 4.2e-06 | 4.5e-03 |

In the text: "all the other solvers exhibit an initial plateau phase before converging …
with L-BFGS and the exact Hessian variants of TR and LS experiencing longer plateaus." The
hybrid (Fig. 2): a few REF epochs before the second-order solver can improve
generalisation, too many make it worse.

**What the figures show** (Figs. 1 and 3, read 2026-12-03; the axes run to 10⁵, the curves
do not):

| | Burgers (Fig. 1) | Navier–Stokes (Fig. 3) |
| --- | --- | --- |
| Test metric at epoch 1 | about 2.5 | about 1 (re-read 2026-12-10, CP4.2b: the curves start at 0.568) |
| The plateau | every second-order solver falls to about **1.0** within 1–3 epochs and stays there: LS-GN about 5 epochs, TR-GN about 10, L-BFGS about 20, exact-Hessian LS about 60 | flat at about **1.0** from the start: LS-GN about 5 epochs, TR-GN about 15–20, L-BFGS about 30 (re-read 2026-12-10 from the figure's vectors, CP4.2b: at 0.56–0.568, the start's own level; at the top 4 epochs for LS-GN, 7 for TR-GN, 15 for L-BFGS, below 0.5 at 6, 14 and 30) |
| REF | no plateau: falls at once | no plateau |
| Where the curves end | REF about 500 epochs; TR-GN, LS-GN about 400–500; LS about 600; L-BFGS about 10⁴ | REF about 500; TR-GN about 150; LS-GN about 200; L-BFGS about 5 × 10³ |

A relative L² error of 1 is what the zero function scores. So the plateau is not a slow
start at the initial error but a stall at the **zero predictor's level**: the second-order
solvers first shrink the output towards zero, then sit there. That fixes the plateau's
definition (Section 4, D5) and adds H7 (Section 5). (Corrected in draft 0.5: that holds on
Burgers; Fig. 3's Navier–Stokes curves start at 0.568 and stall at that level, not the zero
predictor's, so on Navier–Stokes D5's plateau runs from the start to the first step below 0.5,
and CP4.2 counts the steps "at the top", at or above 0.56.) TR-GN's 400–500 Burgers steps at about
100 oracle calls each (Fig. 1 C, about 5 × 10⁴) mean full runs are hours, not days.

### 2.3 Their code

`gitlab.com/stefanozampini/petscml` (GPL v3; last commit 2024-11-04; unpinned
`pyproject.toml`: numpy, mpi4py, petsc4py, jax, torch, flax, optax; conda environments for
CPU and CUDA 11.8). Its `demo/` has the DeepONet, GreenLearning and MNIST drivers, **not**
the FNO ones; Zenodo 11391351 holds a 1.6 GB `data.tar.gz` whose contents are not listed.
So the Burgers and Navier–Stokes drivers are written here, to §4.1's description, on their
library's solver interface (`createSolver`).

### 2.4 What sciml-rs already has

- **CO1.3** (optimisers, merged 2026-12-03): their Burgers setting in Rust (data, model with
  GELU, eq. 6 loss, AdamW reference) and our Gauss–Newton at full batch, f32, five seeds.
  AdamW's A1 reproduces REF (1.05e-3 against 1.4e-3); our G0 is about 5× better at equal
  wall clock.
- **Our Gauss–Newton** (`optim/gauss_newton/`): matrix-free, Levenberg–Marquardt damping
  (λ₀ = 1, ×⅔ on a good step), preconditioned CG with Lanczos Ritz values, backtracking over
  CG iterates, a per-step log (`gn_steps.csv`: Φ, ‖g‖, ‖s‖, predicted and actual reduction,
  ρ, λ, CG iterations and stop, Ritz extremes, passes, time).
- **A short plateau of our own.** CO1.3's G0, seed 42: Φ goes 0.500, 0.496, 0.488, 0.454
  over steps 0–3 with ‖s‖ = 0.065, 0.10, 0.22, 0.64 while λ falls 1 → 0.30, then 0.106 at
  step 4. The first three steps are held short by the damping, as a trust region of radius
  0.2 would hold theirs.
- **`FNO<5>`** (3D CL4.1): an FNO with three grid axes, the shape a space-time
  Navier–Stokes model needs; and `tools/parity/`, the pattern for a locked Python
  environment outside CI.

## 3. Approaches

| | Approach | For | Against |
| --- | --- | --- | --- |
| A | Run PETScML's library on the VM, our drivers for their FNO cases, f64, instrumented | the only way to show the plateau is in their solver; their wall clock, which they never report | environment work (Section 9); their FNO drivers are not public |
| B | Write TR-GN and LS-GN in Rust on our Gauss–Newton | one framework, so TR against LM is the only difference; easy ablations | a reimplementation, not a replication; f32 on cuda (Burn's cuda f64 matmul is unsupported) |
| **C** | **A first; B only for what A leaves open** | A carries the replication and the hypothesis tests; B shrinks to the open questions | two code bases if B is needed |

**Chosen: C** (the author, 2026-12-03). P1–P2 are A; P3 is B, gated on P2.

## 4. Measurement

- **Four axes for every run:** epochs (their axis), optimiser steps, oracle calls (their
  rule, Section 2.1), and wall clock on one A100. Peak device memory beside them.
- **Per-step log, both code bases, the same columns as far as they exist:** loss, gradient
  norm, step norm, trust radius δ or damping λ, predicted and actual reduction, ρ,
  accepted, line-search step length and backtracks, forcing term ν, CG iterations and why it
  stopped, oracle calls, time; the test metric every step for full-batch solvers, every
  epoch for REF.
- **Plateau, defined:** the steps (and seconds) from the first step at which the test
  metric is at most 1.1 (the zero predictor's level, Section 2.2) to the first at which it
  falls below 0.5. One number per run, so plateaus can be compared across solvers, ablations
  and code bases; also the output norm ‖ŷ‖ / ‖y‖ on the test set per step, which shows
  whether the model sits near the zero output. Its thresholds are D5.
- **Best-so-far and final** test metric, as PETScML report the former.
- **Wall clock across the two code bases** (the author, 2026-12-21) is each code's time to a
  result, not a controlled comparison of the methods: the libraries (PETSc with PyTorch or JAX
  against Burn), the precision (f64 against f32) and the solvers' internals differ. Every
  report that sets the two side by side on wall clock says so. Within one code base, wall
  clock compares arms of that code.

## 5. The plateau: hypotheses and tests

Each hypothesis names what would show it is the cause. P2 runs the ablations in their code,
one factor at a time from the published setting, seed as P1 (D4).

| | Hypothesis | Evidence in the log | Ablation that should remove the plateau if it is the cause |
| --- | --- | --- | --- |
| H1 | **Trust-region ramp (TR-GN).** δ₀ = 0.2 caps ‖s‖ for 549,569 parameters; δ only doubles per very good step, so the early steps sit on the boundary and the plateau lasts about log₂(δ needed / 0.2) steps | ‖s‖ = δ (CG exits on the boundary) through the plateau; ρ > 0.75 | δ₀ ∈ {0.2, 2, 10}; cap 10 against 10³ |
| H2 | **Loose early solves (LS-GN).** ν₀ = 0.9 stops CG after few iterations; the direction is close to steepest descent until ν tightens | CG iterations small, ν near 0.9, Armijo backtracks | ν₀ ∈ {0.9, 0.1, 0.01} |
| H3 | **L-BFGS's cold start.** The first steps are scaled gradient steps until the history fills | step length α, history length, curvature pairs accepted | initial scaling; history 30 against 5 |
| H4 | **Epoch accounting.** A full-batch step is one epoch, REF's epoch is 50 updates; a plateau of N epochs is N steps | the plateau in steps and seconds against epochs | none: a re-plot of P1, with our CO1.3 runs on the same axes |
| H5 | **The landscape near the initialisation.** The Gauss–Newton model is poor there whatever the globalisation, so every second-order solver waits | ρ small or erratic early; the gradient's place in G's spectrum (gᵀGg / gᵀg against λ_max) small and H/G along it far from 1 (corrected at P2's gate: small Ritz values are everywhere and mark nothing, CP2.3); the plateau survives H1–H3's ablations | none; established by elimination, and by our LM showing the same phase |
| H7 | **The zero-output saddle.** Near ŷ ≈ 0 (small projection weights) the residual's Jacobian with respect to the inner layers is small, so the Gauss–Newton matrix is nearly singular there and every solver that first drives the output to zero stalls; REF's noise and momentum pass through | ‖ŷ‖ / ‖y‖ near 0 through the plateau; the smallest Ritz values and the projection layer's weight norm small; Burgers' drop from 2.5 to 1 before the stall | start from a larger projection scale; start with the output near zero (CP2.5, D11), where the solvers should stall and REF should not if this is the cause. (Draft 0.2 named the hybrid of Fig. 2 here; CP1.2 runs it as P1's replication and CP2.3's input.) |
| H6 | **Initialisation and precision.** Their single Haiku initialisation, f64 | the plateau's length across seeds; f32 against f64 | seeds 42–44; an f32 run of TR-GN |

H1 and our own damping (Section 2.4) are the same mechanism in two forms; P2 reports them
side by side. H4 needs no new runs. H7 was the leading hypothesis after reading the figures
(Section 2.2): the stall is at the zero predictor's level in both cases, and our G0 starts
there (test L² 0.996 at step 0, CO1.3) and stalls for three steps. (Superseded at P2's gate:
H7 is ruled out on Burgers; see below.)

Status after P2 (gate report `docs/replication/gates/P2.md`, signed off 2026-12-10, D13):
on Burgers the plateau we see lasts 1–6 steps. H5 is the **cause** of TR-GN's and LS-GN's
1–3 steps (CP2.3: near Haiku's start the gradient lies in G's flat directions, 3.6 % of
λ_max, and G misjudges the curvature along it, H/G 2.18 then 0.25; He's start and one REF
epoch start outside that state; L-BFGS, LS-H and TR-H not measured). H1 **contributes** at
most one step (δ₀ ∈ {2, 10}: 3 → 2 steps; the cap never binds), and H6 contributes through
the start (via H5), not the seed; H6's precision part is not tested (the f32 run dropped by
the author). H2, H3 and H4 are **ruled out**. H7 is **ruled out on Burgers**, Navier–Stokes
pending (CP4.2): a start with ‖ŷ‖ / ‖y‖ 0.03 (CP2.1) and `fc2` scaled down to 1e-4 (CP2.5)
both plateau 1–4 steps, as the published start. Fig. 1's long plateau (about 5–60 epochs) is
not reproduced from any start, seed or setting, and none of H1–H7 explains it on Burgers;
Navier–Stokes (CP4.2, with CP2.3's curvature in solver mode) is its test.

### 5.1 The Navier–Stokes stall (P5; the author's requests of 2026-12-21)

On Navier–Stokes, in their code (CP4.2), every second-order solver stays at the start's
level, 0.567, for a few steps where REF does not: LS-GN 4 steps (Fig. 3's 4), TR-GN 3
(Fig. 3's 7), L-BFGS 8 (Fig. 3's 15). TR-GN's are its radius's ramp from δ₀ 0.2 (H1: the
first four steps on the boundary, δ doubling), and δ₀ 10 shortens them by one step only
(CP4.2a). Our side is CP4.4b (draft #319): AdamW and our Gauss–Newton at seeds 42–44, to
D5's 24 h, ending about 2026-12-22. **Those six runs are P5's baseline** (the author,
2026-12-21): AdamW at weight decay 1e-4, batch 10, lr 1e-3 halved every 100 epochs (the
500-epoch schedule, stopped at 24 h); Gauss–Newton, Levenberg–Marquardt damped (λ₀ 1, ×1.5
when ρ < 0.25 or the step is rejected, ×⅔ when ρ > 0.75, λ in [1e-8, 1e8]), Tikhonov μ 1e-4
(Φ + ½μ‖θ‖²), CG at most 100 iterations with Hutchinson's diagonal (10 probes), the full
batch in chunks of 50 (D7; 25 if CP4.4b's memory check fell back, as `results/CP4.4.md` will
record), f32. "The stall" is measured as in CP4.2: steps at the top (test
metric ≥ 0.56) and D5's first step below 0.5; P5's questions are about our Gauss–Newton's
stall, or AdamW's absence of one, as CP4.4b finds them (D22).

The author's requests of 2026-12-21, each as one factor changed from the baseline:

| | Hypothesis (the author's request) | Arms (seed 42 first, D21) | What would show it |
| --- | --- | --- | --- |
| H8 | **The problem, not the method.** AdamW's decoupled weight decay is a Tikhonov-type regulariser, so AdamW solves a different problem from the second-order solvers (request 1). The decay step is ½wd‖θ‖²'s gradient, but taken outside Adam's per-coordinate scaling, so AdamW's fixed points do not minimise Φ + ½wd‖θ‖² (Loshchilov and Hutter's distinction); at wd 1e-4 and lr ≤ 1e-3 the decay is at most 1e-7 of θ a step, so Adam and AdamW are expected to coincide, and Adam's arm then confirms the first-order side rather than tests it. Our Gauss–Newton has its own explicit term, μ = 1e-4 (no regulariser is listed for PETScML's second-order solvers, Section 2.1) | **Adam**: the baseline AdamW at weight decay 0 (D15); **GN-μ0**: the baseline Gauss–Newton at μ = 0 (`GN_WEIGHT_DECAY=0`; D16) | Adam and AdamW alike (no stall in either) and GN-μ0's stall as the baseline's: H8 ruled out as the stall's cause. A stall in Adam, or none in GN-μ0: H8 contributes |
| H9 | **The start (the hybrid).** A few first-order epochs take the model out of the state where Gauss–Newton stalls, as one REF epoch ended H5's state on Burgers (CP1.2, CP2.3); on Burgers the hybrid had no plateau to remove (request 2; H7) | **Hybrid-k**: AdamW for k epochs, then the baseline Gauss–Newton from those weights, k ∈ {1, 10} (D18); code (CP5.3), as the existing `OPTIMIZER=hybrid` is Adam with coupled decay and the cosine, its Gauss–Newton at Adam's batch of 10. The prefix's epochs, oracle calls and seconds count on the four axes | no stall after k epochs, where the baseline Gauss–Newton stalls from the start: the stall is the start's (H5 or H7 on Navier–Stokes; CP5.9's curvature is their code's, so it bears on ours by analogy only) |
| H10 | **The damping.** Ours is Levenberg–Marquardt damped; on Burgers our λ ramp and their δ ramp are one mechanism (CP2.4b). Gauss–Newton without damping, or with a tiny fixed one, is expected to hit a ceiling near 1/κ while LM keeps converging (request 3) | **GN-fixed** and its pair **LM-200**, both at batch 200 (D17): GN-fixed with λ fixed for every step (λ₀ = λ_min = λ_max = λ_u, so ρ is computed and logged but never moves λ), λ_u = 1e-8 (λ_min's default; `GaussNewton` asserts only 0 < λ_min), μ = 1e-4 kept, so every solve is with G + (μ + 1e-8)I, in effect μ the only, fixed, shift; CG capped at 20 iterations in both (`GN_CG_MAX_ITERS=20`); a rejected step keeps θ and the next step takes a new batch. LM-200 is GN-200 (CP5.4) at the same cap. At the full batch a solve near μ = 1e-4 would likely run CG to its cap of 100, about 32 h a step (CP4.4b's plan), past D5's 24 h: hence batch 200, about 81 min a step at 20 iterations, about 17 steps in 24 h. LM's 3–4 iterations (CP4.4's probe) leave the cap of 20 unbinding for LM-200, so the pair differs in the damping alone; where the cap binds for LM-200, that is recorded. The cap of 20 is itself an implicit damping (a truncated CG solve regularises), so GN-fixed is not wholly undamped, and a missing ceiling is not conclusive under it. If CP5.4's GN-200 never takes more than 20 CG iterations, it is LM-200, and that run is not repeated | two readings, both measured: if the ramp is the stall, GN-fixed leaves the top sooner than LM-200; if the author's ceiling holds, GN-fixed's training loss then stops falling (or its steps are rejected, five in a row read as the ceiling) at a level set by κ of G + μI, while LM-200's keeps falling. `gn_steps.csv`'s Ritz extremes are of the Hutchinson-preconditioned G + (λ + μ)I, from CG's few iterations, so κ of G + μI is estimated apart by unpreconditioned `lanczos` (Phase 10 T6's, full reorthogonalisation) on a 200-sample batch at saved weights (CP5.3); after m iterations its extremes bound κ from below. The ceiling's statistic is fixed in CP5.6's plan before the run |
| H11 | **The batch.** Full batch (chunked, CP4.4a) against a batch of 200, our earlier setting (the optimisers objective's G0-200, its D12; there at μ = 0, here at the baseline's μ = 1e-4): whether the batch explains the stall (request 4) | **GN-200**: the baseline Gauss–Newton at `GN_BATCH_SIZE=200` (5 steps an epoch, each on its own batch, in the baseline's chunks; D19) | GN-200 without a stall, in steps or in epochs, where the full batch stalls: the batch contributes. GN-200 changes the batch and adds sampling noise at once, so it cannot tell H11 from H12 alone; a deterministic arm on one fixed batch of 200 would (a different problem), CP5.1's to recommend or not. Our test metric is per epoch (`metrics.csv`), so GN-200's stall in steps has a resolution of 5 steps; per step, `gn_steps.csv`'s batch Φ |
| H12 | **Stochastic against deterministic.** Adam is stochastic, our Gauss–Newton full-batch deterministic; the stall may be what a deterministic method does at this start (request 5) | a reading (CP5.1) on stochastic second-order methods; GN-200 is already a mini-batch Gauss–Newton arm (D19) | the reading's recommendation: whether GN-200 answers H12, or another stochastic arm belongs here (for example a full-batch gradient with sub-sampled curvature products) |

**f16 (request 6).** Decided 2026-12-21 (the author, D20): f16 and TF32 move to the library's
M5 (#320) as cost comparisons, and P5 stays on the stall. Gauss–Newton in f16 is a known limit, not a task: it needs an exact forward-mode J v (or a double backward), which Burn 0.23.0-pre.2 lacks; with central differences (step ∛ε, `default_rel_step`) the products' error is about ε^(2/3), about 1e-2 in f16 (about 2e-5 in f32); mixed precision also runs on the plain optimiser path only (`TrainingConfig::validate`).

Every arm is reported on the four axes of Section 4 (epochs, optimiser steps, oracle calls,
wall clock; the author kept them 2026-12-21) with peak memory, beside the baseline seeds'
spread, and through `replication_plots`.

## 6. Burgers (P1, P2)

- **P1:** REF (Optax AdamW as §4.1.1, epochs as their Fig. 1's REF curve), TR-GN, LS-GN and
  L-BFGS at Section 2.1's settings, f64, full batch, from one shared initialisation; then
  the hybrid of Fig. 2 at the REF epoch counts the figure shows. **Acceptance (D3):** each
  solver's best test metric within a factor 2 of Section 2.2's, and an initial plateau
  visible for the second-order solvers; since 2026-12-04 (the author) also for LS with the
  exact Hessian (LS-H, Fig. 1's cyan curve, CP1.4); since 2026-12-09 (the author) also for
  TR with the exact Hessian (TR-H, Fig. 1's pink curve, CP2.7). The factor 2 is read
  one-sided: a best metric better than the legend's passes (2026-12-09). A miss is reported, checked against data, model and settings first, and P2 goes
  on. **Added 2026-12-04 (the author, on CP1.1's evidence):** CP1.1 reproduced the
  accuracy but not the plateau, from a start at the zero predictor's level (test metric
  1.026) where Fig. 1 starts near 2.5; so CP1.3 first surveys initialisations for a start
  like Fig. 1's and reruns TR-GN, LS-GN and L-BFGS from it (H6, R4's response), before the
  hybrid (CP1.2) and P2; CP1.4 runs LS-H, independent of CP1.3. The hybrid (CP1.2) is Fig.
  2's replication and CP2.3's input, with LS-H added and the clause "the hybrid needs a
  plateau to avoid" dropped (the author, 2026-12-09); H7's test is CP2.5's (Section 5).
  **Outcome (P1's gate, `docs/replication/gates/P1.md`, 2026-12-10):** accuracy reproduced
  for REF, TR-GN, LS-GN, L-BFGS and LS-H (best test metric 0.59–1.12× the legends; TR-H
  0.77× from Haiku's start) and at every (solver, k) of the hybrid (15 of 20 cells within a
  factor 2, 5 better; the short warm start's gain reproduced, the long one's loss not).
  Fig. 1's plateau is not reproduced from any of our starts (2–6 steps from Haiku's, 1–3
  from He's, none from REF's weights, against Fig. 1's about 5–50), so D3's plateau clause
  is unmet: P2's question.
- **P2:** Section 5's ablations; seeds (D4); every run on the four axes; our G0 (CO1.3's
  runs, and longer runs of ours if equal-steps comparisons need them) on the same plots.
  The P2 gate writes the verdict per hypothesis and lists what only P3 can answer (for
  example: does TR-GN in f32 plateau the same; does LM's damping ramp end sooner than the
  trust-region ramp at matched starting step length). CP2.5 (the zero-output start, D11) and
  CP2.7 (TR-H) were added during P2; the f32 run and the larger-projection start were dropped
  by the author (2026-12-09), the evidence having settled them.
  **Outcome (P2's gate, `docs/replication/gates/P2.md`, 2026-12-10):** the verdicts of
  Section 5's "Status after P2"; our G0 beside theirs on the four axes (CP2.4b): both ramps
  last a few steps (G0 3–5, TR-GN 2–3), G0's best 3.3–4.4× TR-GN's, in 5× the time. Of the
  examples above, the matched-start ramps are answered without P3 and TR-GN in f32 is
  dropped; no Burgers question needs P3.

## 7. Navier–Stokes (P4)

- **Their side:** the same four solvers on `fourier_3d.py` through their library's PyTorch
  backend (REF batch 10), instrumented as P1; acceptance as D3 against Section 2.2.
- **Our side:** a loader for the Navier–Stokes `.mat` (input 10 steps, output 40, at 64 ×
  64, normalised as `fourier_3d.py`), the space-time model as `FNO<5>` with the parameter
  count asserted at 6,558,537 (any gap a decision, not silently accepted), AdamW at their
  setting, and our Gauss–Newton. Full batch is unlikely to fit in 80 GB at f32 (Darcy's
  2.4 M parameters at batch 1,000 peaked at 55.5 GB, CO1.4's probe): the batch is D7, from a
  memory probe.
- P4 starts after P2's gate, so that its runs carry P2's ablations that mattered.

### 7.1 P5: why the Navier–Stokes stall happens (added 2026-12-21)

P5 is a milestone of its own (D14): P4's gate closes on the replication (D3's verdicts, our
runs beside theirs), and P5 asks a new question of our own code, as P2 did of P1's runs.
Its tasks (roadmap, P5) and their cost on the VM's two A100s, a run capped at D5's 24 h:

| Task | What | Code | GPU-hours, seed 42 | Seeds 43–44, if D21 asks |
| --- | --- | --- | --- | --- |
| CP5.1 | The reading: stochastic and deterministic second-order methods (H12), `docs/replication/references.md` | none | 0 | – |
| CP5.10 | The runtime figure (the author, 2026-12-21): `replication_plots` draws `<stem>_time.png`, the best-so-far test metric and the training loss against wall clock in hours (linear), each run's plateau marked; the existing table and two figures unchanged; regenerated for every run set already reported and used by every P5 report. Numbered last, taken before P5's VM runs | Rust, one example | 0 | – |
| CP5.2 | Adam on Navier–Stokes, the named code task: `Arm::Adam` in `train_navier_stokes`'s `plain_arms`, with AdamW's step schedule and `TIME_BUDGET_S`. Needed only if D15 is (b); under (a), the recommendation, Adam runs as AdamW at `WEIGHT_DECAY=0` with no code, and CP5.2 closes unneeded | Rust, examples | 0 | – |
| CP5.3 | The fixed damping, the warm start and κ: `GN_LAMBDA_FIXED` (λ₀ = λ_min = λ_max); a run's weights saved at named epochs, a Gauss–Newton run started from them (D17, D18); an unpreconditioned `lanczos` of G + μI at saved weights on Navier–Stokes (H10's κ) | Rust, examples only | 0 | – |
| CP5.4 | H11, H12: GN-200 | none | 24 | 48 |
| CP5.5 | H8: Adam; GN-μ0 | none under D15 (a) | 48 | 96 |
| CP5.6 | H10: GN-fixed and LM-200 at batch 200, CG ≤ 20, and `lanczos` at about 3 saved points (about 2 h each at 30 iterations) | CP5.3 | 54 | 96 |
| CP5.7 | H9: the AdamW prefix to epoch 10 (about 10 min an epoch, CP4.4b's plan), then Hybrid-1 and Hybrid-10 | CP5.3 | 50 | 100 |
| CP5.8 | Removed 2026-12-21 (D20): AdamW in f16 moved to the library's M5 (#320) | – | 0 | – |
| CP5.9 | Their curvature (CP4.2c, parked 2026-12-14, folded in; D19): `curvature.py`'s solver mode at iterations 0–8 of TR-GN and LS-GN, f64, their code | none | about 10 (CP4.2c's 3–4 h a run, with Lanczos on top) | – |

So about 185 GPU-hours at seed 42, about four days on two GPUs, and up to about 340 more if
every arm takes seeds 43–44 (D21). A Gauss–Newton step at batch 200 is an estimate from
CP4.4's probe (about 56 s a pass at batch 200 by its 0.28 s a sample, so about 18 minutes a
step at three CG iterations, some 75 steps or 15 epochs in 24 h), to be measured by CP5.4.
The GPUs share one host, so a run's seconds depend on the other GPU's load (CP4.4b).

**Order (recommended; D21).** The arms that need no code first, on the day CP4.4b frees the
GPUs: **GN-200 (CP5.4) on one GPU, Adam (CP5.5) on the other.** GN-200 is first because it
needs no code, runs CP4.4b's exact build, answers H11 and H12's arm together, and its many
short steps show a stall within hours (per epoch on the test metric, per step on the batch Φ); Adam is beside it because AdamW's seeds are
the baseline it pairs with and it too needs no code. Meanwhile, on the Mac, CP5.10 (so every P5 report has the runtime figure from its first run), CP5.1 and CP5.3.
Then GN-fixed (CP5.6) and Hybrid-1 (CP5.7), then Hybrid-10 and GN-μ0, then their
curvature (CP5.9). Seeds 43–44 last, only for an arm whose stall differs
from the baseline's by more than the baseline's own spread across seeds 42–44.

## 8. Software

- **`tools/petscml/`** (new, as `tools/parity/`): a locked environment (D2), the two FNO
  drivers, the per-step monitor, and a writer of run directories in our layout (configs,
  `metrics.csv`, a step log, `costs.json` with oracle calls and time), so that one
  plotting example reads both code bases. PETScML is installed, not copied into the repo
  (GPL v3). Outside CI; the README states versions and how to run.
- **Plots:** one example over run directories from both code bases, the four axes,
  best-so-far curves as PETScML draws them; since CP5.10 (the author, 2026-12-21) also a
  runtime figure, the best-so-far test metric and the training loss against wall clock in
  hours, each run's plateau (D5) marked.
- **P3 (if needed):** trust-region and line-search globalisations for our Gauss–Newton
  step, beside the LM damping, as new configuration variants that leave today's path and
  its outputs unchanged; Steihaug–Toint CG on the existing `cg`. Their exact form is P3's
  plan, after P2's gate.
- **P4:** the Navier–Stokes loader and catalogue entry, a `train_navier_stokes` example.

## 9. Risks

| | Risk | Mitigation |
| --- | --- | --- |
| R1 | Their environment (JAX 0.4.8, CUDA 11.7, PETSc 3.21) on the VM's aarch64 | a newer JAX with CUDA 12 wheels, recorded; PETSc from conda-forge or the VM's Spack; Burgers on CPU as the fallback (549,569 parameters in f64 is small) |
| R2 | Our drivers differ from their unpublished ones (initialisation, normalisation, data split) | assert the parameter counts; check REF against 1.4e-3 first |
| R3 | Run length: L-BFGS runs to about 10⁴ epochs (Section 2.2) | measure seconds per step in P0; cap each run (D5) and report where it stopped |
| R4 | The plateau does not appear in our rerun | that is a finding: report it with the settings, then H6 (initialisation) first |
| R5 | Navier–Stokes data on a Google Drive link | download in CP4.1 (P4's first task); record the file's hash |
| R6 | Memory for our full-batch Gauss–Newton on Navier–Stokes | D7's probe; batch or gradient accumulation |
| R7 | P5's VM time (draft 0.5): about 185 GPU-hours at seed 42, up to about 525 with seeds, on the two A100s other objectives also use; D8 covers P1–P2 only | seed 42 first and seeds only where an arm separates (D21); the order of §7.1, so the no-code arms answer first; a run that cannot step within the cap redesigned before it runs (D17) |

Status after P0 (gate report `docs/replication/gates/P0.md`, signed off 2026-12-07): R1
retired (PETSc 3.25.6, JAX 0.12.1, CUDA 12, on the GPU in f64; no CPU fallback). R2 partly
mitigated (the parameter count asserted; REF within a factor 2 of its legend, CP1.1); the
initialisation and GELU remain assumptions. R3 measured: a Burgers run takes minutes (TR-GN
500 steps in 1,411 s), so D5's 24 h cap does not bind on Burgers; a 10-step probe
understates a Gauss–Newton step's cost 4–5× (CG grows per step), so CP4.1's probe records CG
iterations per step and projects the full-run cost. R4 happened (CP0.2's probe, CP1.1);
CP1.3 is its response. R5 moved to CP4.1, as the roadmap had it.

Status after P1 (gate report `docs/replication/gates/P1.md`, signed off 2026-12-10): R2's
initialisation and GELU remain assumptions, Burgers being replicated in accuracy. R3
measured for every solver: a Burgers run takes 10–30 minutes and at most 2.2 GB (LS-H). R4
stands: no plateau like Fig. 1's from Haiku's start (CP1.1, CP2.1), He's (CP1.3), a
zero-output start (CP2.5) or REF's weights (CP1.2); CP2.3 gives H5 as the mechanism of the
1–3-step plateau we do see. Measured, not a risk to any verdict: TR-GN, LS-GN and LS-H use
1.6–2.1× Fig. 1's oracle calls (TR-H within 10 %); P2's gate lists it among P3's candidate
questions (CG stopping, PETSc 3.21 against 3.25.6).

Status after P2 (gate report `docs/replication/gates/P2.md`, signed off 2026-12-10): R4
stands on Burgers and is explained in part: H5 gives the short plateau we see, and no
hypothesis gives Fig. 1's long one, so CP4.2 (Navier–Stokes, Fig. 3) is its test. The
oracle-call difference is recorded, with no task, and revisited at CP4.2 (D13, Q1).

## 10. Phased plan

Milestones P0–P4 (P0–P5 since draft 0.5, D14), tasks `CP<m>.<n>`, a roadmap at `docs/replication/roadmap.md` with a log
and task plans beside it, as the other objectives (D1).

```mermaid
flowchart LR
  P0["P0 setup"] --> P1["P1 Burgers, their code"]
  P1 --> P2["P2 the plateau"]
  P2 -->|gate names open questions| P3["P3 their solvers in Rust"]
  P2 --> P4["P4 Navier–Stokes"]
  P3 -.-> P4
  P4 -->|CP4.4b's runs| P5["P5 the Navier–Stokes stall"]
```

P5 (draft 0.5, 2026-12-21) needs CP4.4b's runs, not P4's gate: its baseline is CP4.4b's
six runs (Section 5.1). Whether CP3.1 then opens P3 (P2's gate, P3-e: a stall in their code
that ours does not show, "is it the trust region?") is unchanged; P5's GN-fixed arm is on
our Levenberg–Marquardt step and adds no trust region.

After P2's gate (D13, 2026-12-10), P3 stays open but waits for CP4.2 and CP4.4: on Burgers
no question needs it, and its one real case is a Navier–Stokes stall in their code that our
Gauss–Newton does not show (is it the trust region?).

P0 and P1 are Python and VM runs, so they run beside the library lane's Rust work. The
optimisers objective's CO1.4 (Darcy) is held while P1–P2 use the VM (D8).

## 11. Alternatives considered

- **B alone** (Section 3): rejected; it cannot show the plateau is theirs.
- **Amending the optimisers proposal** instead of a new one: rejected by the author
  (2026-12-03); this is a replication with its own question, not another optimiser arm.
- **The preconditioned loss now:** parked as optional extra work (the author, 2026-12-03);
  a later milestone if the author asks (P6 since draft 0.5, P5 being the stall's
  experiments).
- **Their DeepONet cases**, which have public drivers: out of scope (no DeepONet here).

## 12. Decisions needed

All signed off by the author 2026-12-03, as recommended; D11 added 2026-12-08. D9, D10 and
D12 (DM-Haiku's replacement, P0's and P1's gates) are in the roadmap's table.

| ID | Decision | Recommendation |
| --- | --- | --- |
| D0 | This proposal as the plan of record | draft 0.1, after the author's review |
| D1 | Objective name and IDs | objective "replication", milestones P0–P4, tasks `CP<m>.<n>`, docs in `docs/replication/` |
| D2 | Their environment | their library at its latest commit; the newest JAX and PETSc that install on the VM's aarch64 with CUDA, locked and recorded; CPU for Burgers if the GPU stack fails |
| D3 | Replication acceptance | each solver's best test metric within a factor 2 of their legend (Section 2.2), and a visible initial plateau for the second-order solvers. Amended 2026-12-04 (the author): also LS with the exact Hessian (LS-H, CP1.4); TR with the exact Hessian not added, superseded 2026-12-09 (the author): also TR-H (CP2.7). The factor 2 read one-sided (2026-12-09) |
| D4 | Seeds | P1 one shared initialisation (theirs was one run); P2's ablations at that seed; the published setting at seeds 42–44 for the plateau's spread (H6) |
| D5 | Plateau thresholds and run caps | the plateau runs from the first step with test metric ≤ 1.1 to the first below 0.5 (Section 4); each run capped at the epochs where its curve ends in their figure (Section 2.2) or 24 h, whichever comes first |
| D7 | Our Navier–Stokes Gauss–Newton batch | from a memory probe in P4; full batch if it fits |
| D8 | VM priority | P1–P2 before the optimisers objective's CO1.4 |
| D11 | The zero-output start (H7 by construction), added 2026-12-08 | CP2.5 in P2: the solvers started with the output near zero |

**Draft 0.5's decisions (2026-12-21).** D14–D19, D21 and D22 signed off 2026-12-21 (the
author), as recommended; D20 decided the same day (its row). The author decided on
2026-12-21: the six requests of Section 5.1 as P5's subject, CP4.4b's seeds 42–44 as their
baseline, every comparison on the four axes with wall clock, and a cost in GPU-hours and an
order for every task. The decisions (also in the roadmap's table):

| ID | Decision | Recommendation |
| --- | --- | --- |
| D14 | P5 as a new milestone, or tasks under P4 | extending D1's milestones to P0–P5 with a new milestone P5 (CP5.1–CP5.9): P4's gate is the replication's (D3, ours beside theirs) and closes on CP4.4b; P5 asks a new question of our own code, as P2 did of P1's runs, with its own gate (a verdict per H8–H12). The preconditioned loss, if ever asked for, becomes P6 |
| D15 | Plain Adam's arm | (a) the AdamW arm at `WEIGHT_DECAY=0`, no code: Burn's AdamW skips the decay when its rate is 0 and its update is then Adam's, m̂ / (√v̂ + ε), up to where ε is added in floating point, on the same step schedule and 24 h budget as the baseline; (b) CP5.2, `Arm::Adam` in `train_navier_stokes`, if an arm named Adam (Burn's `Adam`) is wanted. Recommended (a) |
| D16 | Our Gauss–Newton at μ = 0 (GN-μ0) in H8 | yes, at seed 42: the baseline's μ = 1e-4 is itself a Tikhonov term, so without GN-μ0 H8 compares two regularised problems; GN-μ0 is PETScML's unregularised one |
| D17 | GN-fixed's definition and cost | at batch 200 beside LM-200 (GN-200 at the same CG cap), both `GN_CG_MAX_ITERS=20`: λ fixed at λ_u = 1e-8 (λ₀ = λ_min = λ_max, `GN_LAMBDA_FIXED` in CP5.3; `GaussNewton::new` asserts 0 < λ_min, so 1e-8, λ_min's default, needs no crate change and is negligible beside μ), μ = 1e-4 kept, Hutchinson, backtracking over CG's iterates and the acceptance rule as the baseline; a rejected step keeps θ, the next step takes a new batch, five rejections in a row read as the ceiling. About 81 min a step (7 + 4 × 20 = 87 passes at about 56 s, CG at its cap), about 17 steps in 24 h; κ of G + μI by unpreconditioned `lanczos` at about 3 saved points. At the full batch it would cost about 32 h a step (CG at 100). A μ = 0 arm (G singular in its null directions) not run unless GN-fixed shows no ceiling |
| D18 | The hybrid | AdamW (the baseline's, on its 500-epoch schedule stopped after epoch 10, so its first k epochs are CP4.4b's up to GPU non-determinism; `EPOCHS=10` would halve the rate every 2 epochs; the existing `OPTIMIZER=hybrid` is Adam and Gauss–Newton at batch 10, so it cannot stand in) for k ∈ {1, 10} epochs, then the baseline Gauss–Newton from its weights to 24 h, through CP5.3's saved weights and start; Adam in place of AdamW only if CP5.5 separates them |
| D19 | GN-200, and CP4.2c | GN-200 at `GN_BATCH_SIZE=200`, `GN_CHUNK` as the baseline's, as P5's mini-batch Gauss–Newton arm; it moves the batch and the sampling noise together, so a deterministic fixed-batch arm, or any further stochastic arm, only if CP5.1 recommends one. CP4.2c folded into P5 as CP5.9, reduced to H5's curvature in their code: its H1 ablation is answered (CP4.2a's δ₀ 10, CP4.2's boundary log) and its H6 seeds dropped |
| D20 | AdamW-f16 | decided 2026-12-21 (the author): f16 and TF32 move to the library's M5 (#320) as cost comparisons; P5 stays on the stall. Gauss–Newton in f16 is a known limit, not a task: it needs an exact forward-mode J v (or a double backward), which Burn 0.23.0-pre.2 lacks; with central differences (step ∛ε, `default_rel_step`) the products' error is about ε^(2/3), about 1e-2 in f16 (about 2e-5 in f32); mixed precision also runs on the plain optimiser path only (`TrainingConfig::validate`) |
| D21 | Seeds, caps and order | every arm at seed 42 first, to D5's 24 h; seeds 43–44 only for an arm whose stall differs from the baseline's by more than the baseline's spread over 42–44; the order of Section 7.1, GN-200 and Adam first |
| D22 | P5's premise | P5's runs start once `results/CP4.4.md` reports CP4.4b's runs; if our Gauss–Newton shows no stall there (as on Burgers, 2–6 steps, CP2.4b), the author re-scopes P5 before its runs (H9–H11 then ask why theirs stalls and ours does not, P3-e) |

## 13. Left to the builder, and calls made in drafting

Calls made in drafting (the author may overrule any):

- **Our runs use our own initialisation** at their seeds, as CO1.3; a converter from their
  weights into Burn's layout is not built unless P3 needs a shared starting point.
- ~~**The Burgers model in DM-Haiku**~~, reversed by the author 2026-12-03 (D9, roadmap):
  the model is Flax (`flax.linen`), run through PETScML's `FlaxModel` (their library's JAX
  model class; it has no Haiku wrapper), with DM-Haiku's default initialisation reproduced
  per layer, so their initialisation scheme is still kept for H6 and H7. The parameter
  count stays asserted at 549,569.
- **VM work as in the other objectives:** the builder writes run scripts and the run
  matrix; each VM step runs at the author's go (no ssh without it); the Python stack is
  installed in its own environment under the VM's home, never inside the Spack
  environment `~/sciml-gpu.sh` activates.
- **`tools/petscml/` carries its own GPL-3.0 licence file**, since its drivers import
  PETScML (GPL v3); the crate stays MIT OR Apache-2.0 and imports nothing from it.

Left to the builder: the drivers' code structure; how the monitor reads each solver's state (PETSc TAO's
monitor and its getters); the run-directory writer; plotting details; the exact ablation
grid within Section 5's values; P0's timing probe; the Navier–Stokes loader's file reading.

## Appendix A. Revision history

- **Draft 0.1 (2026-12-03).** First draft, from the author's supervisor meeting and PETScML
  (arXiv 2403.12188v1): scope (their FNO cases, REF, TR-GN, LS-GN, L-BFGS; Burgers, then
  Navier–Stokes), approach C (their code first, ours where open), the plateau hypotheses
  H1–H7, milestones P0–P4, decisions D0–D8. After an independent builder check and a
  reading of Figs. 1 and 3: the plateau's shape and run lengths (Section 2.2), H7, the
  plateau's definition, and the drafting calls (Section 13). The author's choices of 2026-12-03: its own
  design document; replicate and explain the plateau; the preconditioned loss parked.
- **Signed off (2026-12-03).** D0–D8 as recommended, with the drafting calls of Section 13.
- **Amended (2026-12-03, CP0.2).** Section 13's Haiku call reversed by the author: a Flax
  model with Haiku's default initialisation per layer (D9 in the roadmap).
- **Amended (2026-12-07, P0's gate, C1).** Section 9: R5's download moved from P0 to CP4.1
  (as the roadmap had it), and the risks' status after P0 recorded below the table. Signed
  off by the author 2026-12-07; no change to the plan.
- **Draft 0.2 (2026-12-07, P0's gate, C3).** The author's changes of 2026-12-04 on CP1.1's
  PR brought in from the roadmap: D3 amended to cover LS-H (Sections 6 and 12); CP1.3 (a
  start like Fig. 1's, H6, before CP1.2 and P2) and CP1.4 (LS-H) named in Section 6. The
  milestones are unchanged. Signed off by the author 2026-12-07.
- **Draft 0.3 (2026-12-10, P1's gate, C1).** Section 6: P1's outcome, the hybrid's role
  (Fig. 2's replication and CP2.3's input; LS-H added; its plateau clause dropped
  2026-12-09), TR-H under D3 and the one-sided reading of its factor 2. Section 5: H7's
  second ablation is the zero-output start (CP2.5, D11), not the hybrid. Section 9: the
  risks' status after P1. Section 12: D3 for TR-H, D11. The milestones are
  unchanged; the roadmap adds CP4.5 (the driver's harness) after CP4.2. Signed off by the
  author 2026-12-10.
- **Draft 0.4 (2026-12-10, P2's gate, C1).** Section 5: a "Status after P2" paragraph with
  the verdict per hypothesis (H5 the cause of the short plateau, H1 and H6 contribute, H2–H4
  ruled out, H7 ruled out on Burgers with Navier–Stokes pending); the H7 sentence superseded;
  H5's evidence column corrected (the gradient's place in G's spectrum and H/G, not small
  Ritz values). Section 6: P2's outcome, CP2.5 and CP2.7 added, the f32 and larger-projection
  runs dropped. Section 9: R4's status after P2. Section 10: P3 waits for CP4.2 and CP4.4.
  The milestones are unchanged; the roadmap adds CP4.6 (our oracle rule and `CgStop` in one
  place) before CP4.4. Signed off by the author 2026-12-10.
- **Draft 0.5 (2026-12-21, the author's requests of 2026-12-21).** P5, why the Navier–Stokes
  stall happens: the recommendation paragraph, Section 1.2 (P5), Section 1.3, Section 5.1 (CP4.4b's six runs as the baseline; H8–H12, each one factor from
  it), Section 7.1 (the tasks CP5.1–CP5.9, their GPU-hours and order),
  Section 10 (P5 after CP4.4b), Section 11 (the preconditioned loss would be P6), Section 12
  (D14–D22). Section 2.2's Navier–Stokes column corrected to CP4.2b's re-read of Fig. 3
  (2026-12-10: the curves start at 0.568 and stall there, not at 1.0), as CP4.2b's
  plan asked of the next draft. CP4.2c folded into P5 as CP5.9 (D19). Then, the same day (the
  author's request on #322): CP5.10, the runtime figure (Sections 7.1 and 8), and Section 4's
  note that wall clock across the two code bases is each code's time to a result, not a
  controlled comparison. D14–D19, D21, D22 and CP5.10 signed off 2026-12-21 (the author), as
  recommended. D20 decided the same day (the author): f16 and TF32 move to the library's M5
  (#320) as cost comparisons, P5 stays on the stall; CP5.8 removed, the GPU-hours now about
  185 at seed 42 (about 340 more for seeds); Gauss–Newton in f16 recorded as a known limit
  (Sections 1.3, 5.1). Every draft 0.5 decision signed off.
