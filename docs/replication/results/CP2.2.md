# CP2.2 The globalisation ablations (H1–H3): results

Runs of 2026-12-08 on the VM (A100 80GB PCIe, f64), at the author's go (the orchestrator):
`tools/petscml/vm_cp2_2.sh` from `replication/cp2-2` at `e325e16`, queue a on GPU 0 and queue b
on GPU 1, each started after CP2.1's queue on that GPU had ended. Everything is at seed 42 from
CP1.1's initialisation (test metric 1.026), except B4, which starts from CP1.3's `he`
(2.973). Each run changes one option of `pasc.py`'s published setting (`--set`, recorded in
`train_cfg.json`'s `overrides`). Plan: `docs/replication/tasks/CP2.2.md`. Run directories and
logs: the main checkout's `runs/1d_burgers_petscml_globalisation_ablations/`.

- **Smoke** (5 runs of 5 steps, GPU 0): every run EXIT 0.
  - TR-GN's δ is 0.2 on the first row, and the trial log `petsc_info.log.0` is in the run
    directory.
  - With δ₀ = 1e-6, every step takes the Cauchy point (`cg_stop` `cauchy`), with δ equal to
    ‖s‖ (1e-6 against 1.0000000000018e-6).
  - PETSc left no option unused, except `pc_lmvm_mat_lmvm_hist_size` in that Cauchy-only
    run. This is expected: `PCSetFromOptions_LMVM` defers the option to `PCSetUp_LMVM`
    (`lmvmpc.c` lines 264, 239), and the KSP never solved.
- **Queues:** all 11 runs EXIT 0, each to its cap (SNES −5 at 500 or 650 steps, TAO −2 at
  10⁴).

## The table

Made by `replication_plots` (reproduce below; the plots are written beside the table and not
committed). Baselines at the same seed and start:
- CP1.1's runs, with L-BFGS from its 10⁴-step rerun;
- CP1.4's LS-H;
- CP2.1's seed-42 reruns of TR-GN, LS-GN and L-BFGS (`haiku`).

The plateau (D5) is counted from the initial point as step 0. Its seconds include the first
step's JIT compilation.

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN CP1.1 | 3 | 2.4 | 3.577e-5 | 3.589e-5 | 500 | 500 | 88636 | 88134 / 43817 | 1411.2 | 1299 MiB |
| TR-GN CP2.1 | 3 | 2.3 | 3.215e-5 | 3.226e-5 | 500 | 500 | 89733 | 89230 / 44365 | 1207.3 | 1299 MiB |
| A1 TR-GN published | 3 | 2.3 | 3.306e-5 | 3.341e-5 | 500 | 500 | 90046 | 89542 / 44521 | 1197.5 | 1299 MiB |
| A2 TR-GN delta0 2 | 2 | 2.3 | 4.255e-5 | 4.255e-5 | 500 | 500 | 89045 | 88538 / 44019 | 1185.0 | 1299 MiB |
| A3 TR-GN delta0 10 | 2 | 2.7 | 3.304e-5 | 3.305e-5 | 500 | 500 | 89044 | 88536 / 44018 | 1200.4 | 1302 MiB |
| A4 TR-GN cap 1e3 | 3 | 2.3 | 3.713e-5 | 3.713e-5 | 500 | 500 | 86856 | 86350 / 42925 | 1158.5 | 1300 MiB |
| LS-GN CP1.1 | 2 | 2.3 | 5.034e-5 | 5.035e-5 | 500 | 500 | 79877 | 79376 / 39429 | 1346.6 | 1300 MiB |
| LS-GN CP2.1 | 2 | 2.1 | 4.517e-5 | 4.596e-5 | 500 | 500 | 80657 | 80156 / 39821 | 1068.6 | 1299 MiB |
| B1 LS-GN nu0 0.1 | 2 | 2.2 | 3.873e-5 | 3.914e-5 | 500 | 500 | 84529 | 84028 / 41761 | 1127.8 | 1300 MiB |
| B2 LS-GN nu0 0.01 | 2 | 2.6 | 4.304e-5 | 4.422e-5 | 500 | 500 | 78841 | 78340 / 38911 | 1040.2 | 1299 MiB |
| LS-H CP1.4 | 6 | 4.3 | 1.319e-4 | 1.322e-4 | 650 | 650 | 166171 | 84016 / 82155 | 1812.1 | 2183 MiB |
| B3 LS-H nu0 0.1 | 6 | 4.3 | 1.380e-4 | 1.401e-4 | 650 | 650 | 143446 | 72673 / 70773 | 1239.4 | 2182 MiB |
| B4 LS-H he | 2 | 0.4 | 6.900e-4 | 6.900e-4 | 650 | 650 | 181590 | 91591 / 89999 | 1561.8 | 2182 MiB |
| L-BFGS CP1.1 rerun | 4 | 1.3 | 7.109e-5 | 7.123e-5 | 10000 | 10000 | 40394 | 30393 / 10001 | 623.4 | 1127 MiB |
| L-BFGS CP2.1 | 4 | 1.3 | 7.282e-5 | 7.311e-5 | 10000 | 10000 | 40384 | 30383 / 10001 | 622.6 | 1127 MiB |
| B5 L-BFGS hist 5 | 4 | 1.3 | 1.517e-4 | 1.518e-4 | 10000 | 10000 | 40339 | 30338 / 10001 | 602.5 | 1127 MiB |
| B6 L-BFGS scalar | 4 | 1.3 | 3.278e-4 | 3.283e-4 | 10000 | 10000 | 41207 | 31206 / 10001 | 620.6 | 1127 MiB |
| B7 L-BFGS none | 3 | 1.2 | 2.396e-4 | 2.396e-4 | 10000 | 10000 | 45704 | 35703 / 10001 | 655.6 | 1127 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp2-2_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_globalisation_ablations/plots/`. Wall clock across the two code bases
is each code's time to a result, not a controlled comparison of the methods: libraries,
precision and solver internals differ (proposal §4).

**Reruns are not deterministic** (CP2.1's finding), so the noise floor comes from reruns of
identical settings:
- Their φ trajectories agree exactly (relative 1e-12) until step 3–5: TR-GN (CP1.1, CP2.1, A1)
  part at step 3–4 and LS-GN (CP1.1, CP2.1) at step 5. L-BFGS reruns agree to step 44.
- After that, best test metrics spread by about ±10%: TR-GN 3.22–3.58e-5, LS-GN 4.52–5.03e-5,
  L-BFGS 7.11–7.28e-5.
- Every plateau here (2–6 steps) and LS-H's stall (steps 1–3) ends before or at the divergence
  point, so the plateau column is a deterministic comparison. The best and final columns
  differ meaningfully only beyond that noise.

## Per-step evidence (proposal §5)

From each run's `steps.csv`. TR-GN's δ, ρ and rejected trials come from PETSc's trial log
(CP2.2's Mac part). A *boundary step* has ‖s‖ = δ to `%g`'s precision (relative 1e-5).

### TR-GN (H1)

| run | δ, steps 0–9 | boundary, steps 0–9 | ρ, steps 0–4 | δ range (median) | boundary steps | rejected trials | first test < 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 published (δ₀ 0.2, cap 10) | 0.2 0.4 0.8 0.8 1.6 1.6 1.6 1.6 0.4 0.4 | `BB.BB....B` | 0.90 1.77 1.10 0.97 0.28 | 0.1–1.6 (0.4) | 17 / 500 | 3 | step 2 |
| A2 δ₀ 2 | 2 2 2 2 2 2 2 0.5 0.25 0.5 | `B......BBB` | 0.70 0.59 0.97 0.34 0.99 | 0.125–2 (0.5) | 16 / 500 | 6 | step 1 |
| A3 δ₀ 10 | 2.5 2.5 2.5 0.625 1.25 0.3125 0.625 0.3125 0.625 0.625 | `B..B.BBBBB` | 0.68 0.58 0.97 0.83 0.06 | 0.078–2.5 (0.31) | 22 / 500 | 7 | step 1 |
| A4 cap 10³ | 0.2 0.4 0.8 0.8 1.6 1.6 1.6 0.4 0.2 0.4 | `BB.BB..BBB` | 0.90 1.77 1.10 0.97 0.28 | 0.1–1.6 (0.2) | 31 / 500 | 5 | step 2 |

- **A1 shows the ramp.** δ doubles from 0.2 on boundary steps with ρ > 0.75 (steps 0, 1,
  3), to 1.6 by step 4.
- **The cap never binds.** δ never exceeds 1.6 in A1 and A4, or 2.5 in A3, against a cap of
  10.
  - So cap 10³ against 10 cannot act from this start.
  - A4 equals A1 exactly through step 2, and its later differences are the rerun noise
    above (they part at step 3, as A1 and CP2.1 do).
- **δ₀ trims the ramp.** δ₀ 2 or 10 removes it: δ₀ 10 is cut to 2.5 by one rejected trial
  at step 0.
  - The first step then goes further (‖s‖ 2 and 2.5 against 0.2).
  - The test metric falls below 0.5 one step sooner (step 1 against step 2), and D5's
    statistic falls from 3 steps to 2.
- **CG (all four runs):**
  - Negative curvature never occurs: Gauss–Newton is positive semidefinite, and no
    `CONVERGED_NEG_CURVE` was seen.
  - Radius stops are rare: `CONVERGED_STEP_LENGTH` in 16–30 of 500 steps.
  - Most steps stop at the 100-iteration cap (`CONVERGED_ITS` 362–393 of 500), the rest at
    `ksp_rtol` 1e-2.
- **A1's step 0 took the Cauchy point** (no KSP solve; `cg_stop` `cauchy`). CP2.1's rerun,
  written before the fix, reports `cg_iterations` 0 and `ITERATING` on that step, values
  from no solve at all: the stale value CP2.2 removed. CP1.1's TR-GN rows have the same
  flaw on such steps.

### LS-GN and LS-H (H2)

| run | ν, steps 0–4 | CG iterations, steps 0–4 | α, steps 0–4 | CG stops (RTOL / ITS / NEG_CURVE) | first test < 0.5 |
| --- | --- | --- | --- | --- | --- |
| LS-GN CP2.1 (ν₀ 0.9) | 0.9 0.45 0.45 0.225 0.113 | 2 1 1 4 5 | 1 1 1 1 1 | 132 / 368 / 0 | step 1 |
| B1 LS-GN ν₀ 0.1 | 0.1 0.05 0.8 0.4 0.2 | 3 2 1 4 8 | 1 1 1 1 1 | 112 / 388 / 0 | step 1 |
| B2 LS-GN ν₀ 0.01 | 0.01 0.005 0.004 0.004 0.002 | 12 7 28 9 17 | 0.5 1 1 1 1 | 145 / 355 / 0 | step 1 |
| LS-H CP1.4 (ν₀ 0.9) | 0.9 0.72 0.8 0.8 0.4 | 2 1 1 1 2 | 1, 9.09e-13 ×3, 0.25 | 185 / 349 / 116 | step 5 |
| B3 LS-H ν₀ 0.1 | 0.1 0.08 0.8 0.8 0.4 | 2 2 1 1 2 | 1, 9.09e-13 ×3, 0.25 | 244 / 291 / 115 | step 5 |
| B4 LS-H from `he` (ν₀ 0.9) | 0.9 0.45 0.225 0.8 0.4 | 1 1 4 1 1 | 1 1 1 1 1 | 188 / 405 / 57 | step 3 |

- **LS-GN never plateaus.** It leaves the zero level at step 1 at every ν₀, even though its
  early solves are as loose as H2 describes (1–5 CG iterations under ν ≥ 0.1).
  - Tightening ν₀ to 0.01 makes the first solves 12–28 iterations, and step 0 then
    backtracks once (α 0.5).
  - The plateau statistic is 2 steps in all three runs.
- **B3 repeats CP1.4's stall exactly.** LS-H's stall at steps 1–3 is identical in both runs
  (φ 0.682036 unchanged, ‖g‖ 2.078, α 9.09e-13, ‖s‖ 1.78e-12).
  - The forcing term is the same in both: at steps 2–3, Eisenstat–Walker's update sets
    ν = 0.8 whatever ν₀ was.
  - In both runs, step 0's direction comes from a CG stop on negative curvature
    (2 iterations).
- **The stall is a line-search failure, not a loose solve.** The backtracking line search
  shrinks to its floor without reducing φ, three times. It ends at step 4 with a
  2-iteration negative-curvature direction under ν 0.4 (α 0.25).
- **From CP1.3's start (B4) LS-H does not stall.** α is 1 on every step through step 7, the
  test metric falls 2.97 → 1.73 → 0.99 → 0.81 → 0.36, and the plateau statistic is 2 steps.
- Negative-curvature stops occur only with the exact Hessian (LS-H 57–116 of 650 steps),
  never with Gauss–Newton.

### L-BFGS (H3)

| run | α, steps 0–9 | α < 1 (of 10⁴) | first test < 0.5 | best test (× the rerun) |
| --- | --- | --- | --- | --- |
| L-BFGS rerun (history 30, scaling diagonal) | 0.5 1 1 1 0.25 1 1 1 1 1 | 348 | step 3 | 7.11e-5 |
| B5 history 5 | 0.5 1 1 1 0.25 1 1 1 1 1 | 327 | step 3 | 1.52e-4 (×2.1) |
| B6 scaling scalar | 0.5 1 1 1 1 1 1 1 1 1 | 876 | step 3 | 3.28e-4 (×4.6) |
| B7 scaling none | 1 0.0625 0.25 0.0312 0.125 0.125 0.5 0.25 1 0.5 | 3,401 | step 2 | 2.40e-4 (×3.4) |

- **The cold start is short.** With the default diagonal scaling the line search takes α = 1
  from step 1 on (one backtrack at step 0, one at step 4).
  - With no scaling (B7) the early steps are visibly unscaled gradient steps (α 0.03–0.5),
    yet B7 leaves the zero level a step sooner.
  - The plateau statistic is 3–4 steps in all four runs.
- **History and scaling cost accuracy, not plateau.** The best test metric worsens ×2.1 to
  ×4.6 against the rerun, well beyond the rerun spread of L-BFGS (about 2%).
- **Curvature pairs not logged.** H3's evidence column also names "curvature pairs
  accepted". petsc4py 3.25.6 wraps no `MatLMVMGetUpdateCount` or `MatLMVMGetRejectCount`,
  so this verdict rests on α and the plateau statistic.

## Verdicts

From CP1.1's initialisation none of the published solvers plateaus (D5: 2–6 steps, against
Fig. 1's 40–50), so these ablations could show a globalisation setting *creating* or
*lengthening* a plateau, not removing one. None does.

- **H1 (TR-GN's radius ramp): ruled out as the cause; contributes at most one step.**
  - The ramp is real: δ doubles from 0.2 on boundary steps with ρ > 0.75.
  - Starting at δ₀ 2 or 10 reaches the zero level's exit one step sooner (D5: 3 → 2).
  - The cap of 10 never binds (δ ≤ 2.5 in every run), so 10 against 10³ cannot matter.
  - A ramp of log₂(δ needed / 0.2) steps is about three steps here, not tens.
- **H2 (loose early solves): ruled out.**
  - LS-GN leaves the zero level at step 1 at every ν₀ ∈ {0.9, 0.1, 0.01}, with 1–5 CG
    iterations early at ν₀ ≥ 0.1.
  - LS-H's 4-step stall does not depend on ν₀ (B3 matches CP1.4 step for step). The
    roadmap's condition for its ν₀ ablation ("if the stall matters from CP1.3's start") is
    not met: from `he` LS-H takes full steps from the start (B4).
  - What the stall is: the backtracking line search failing three times on directions from
    one CG iteration under Eisenstat–Walker's ν = 0.8, after a negative-curvature first
    step.
  - Why those directions do not reduce φ even at α ≈ 1e-12 is not established. The
    LMVM(5) preconditioner after an indefinite first step remains the candidate. It is
    left as a note, since the stall does not occur from Fig. 1-like starts.
- **H3 (L-BFGS's cold start): ruled out as the cause.**
  - The plateau is 3–4 steps for history 30 or 5 and for diagonal, scalar or no initial
    scaling.
  - These settings change the final accuracy (×2–5), not the plateau.
  - Evidence: α and the plateau, without the curvature-pair counts.

For P2's gate this leaves H5–H7 (CP2.3) and H4 (CP2.4). With H1–H3 ruled out from this
start, H5's "the plateau survives H1–H3's ablations" holds vacuously: there is no plateau to
survive. CP2.1's seeds and CP2.3 carry that question.

## Reproduce

```sh
R=<main checkout>/runs; A=$R/vm-cp2-2/runs
cargo run --release --example replication_plots -- target/cp2-2.md \
  "TR-GN CP1.1=$R/vm-cp1-1/burgers_petscml_tr-gn_seed42_1796378185" \
  "TR-GN CP2.1=$R/vm-cp2-1/runs/burgers_petscml_tr-gn_seed42_1796730612" \
  "A1 TR-GN published=$A/burgers_petscml_tr-gn_seed42_1796739487" \
  "A2 TR-GN delta0 2=$A/burgers_petscml_tr-gn_snes_tr_delta0-2_seed42_1796740707" \
  "A3 TR-GN delta0 10=$A/burgers_petscml_tr-gn_snes_tr_delta0-10_seed42_1796741914" \
  "A4 TR-GN cap 1e3=$A/burgers_petscml_tr-gn_snes_tr_deltaM-1000_seed42_1796743136" \
  "LS-GN CP1.1=$R/vm-cp1-1/burgers_petscml_ls-gn_seed42_1796379624" \
  "LS-GN CP2.1=$R/vm-cp2-1/runs/burgers_petscml_ls-gn_seed42_1796731841" \
  "B1 LS-GN nu0 0.1=$A/burgers_petscml_ls-gn_snes_ksp_ew_rtol0-0.1_seed42_1796737927" \
  "B2 LS-GN nu0 0.01=$A/burgers_petscml_ls-gn_snes_ksp_ew_rtol0-0.01_seed42_1796739077" \
  "LS-H CP1.4=$R/vm-cp1-4/runs/burgers_petscml_ls-h_seed42_1796639330" \
  "B3 LS-H nu0 0.1=$A/burgers_petscml_ls-h_snes_ksp_ew_rtol0-0.1_seed42_1796740139" \
  "B4 LS-H he=$A/burgers_petscml_ls-h_he_seed42_1796741400" \
  "L-BFGS CP1.1 rerun=$R/vm-cp1-1/burgers_petscml_l-bfgs_seed42_1796638685" \
  "L-BFGS CP2.1=$R/vm-cp2-1/runs/burgers_petscml_l-bfgs_seed42_1796737515" \
  "B5 L-BFGS hist 5=$A/burgers_petscml_l-bfgs_tao_blmvm_mat_lmvm_hist_size-5_seed42_1796742984" \
  "B6 L-BFGS scalar=$A/burgers_petscml_l-bfgs_tao_blmvm_mat_lmvm_scale_type-scalar_seed42_1796743608" \
  "B7 L-BFGS none=$A/burgers_petscml_l-bfgs_tao_blmvm_mat_lmvm_scale_type-none_seed42_1796744250"
```

The per-step columns above come from each run's `steps.csv` (`delta`, `rho`, `backtracks`,
`step_norm`, `cg_iterations`, `cg_stop`, `nu`, `alpha`, `test_metric`, `phi_after`).
