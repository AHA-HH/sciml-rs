# CP2.3 The saddle and precision (H5–H7): results

Plan: `docs/replication/tasks/CP2.3.md`. The curvature that the second-order solvers see
near the initialisation and through their first steps, on Burgers. The measure is
`tools/petscml/curvature.py`: k = 100 Lanczos steps with full reorthogonalisation, in f64, on
the full batch. It works on two operators of eq. 6's loss:
- G, the Gauss–Newton matrix;
- H, the exact Hessian.

Each operator is run from two start vectors:
- **the gradient g.** This is the Krylov space CG works in from a zero guess, so it gives
  the curvature PETScML's TR-GN and LS-GN see.
- **a seeded random vector.** It finds negative curvature of H that g misses.

The verdicts H5–H7 use this evidence together with CP1.2's, CP2.1's and CP2.5's. The
f32 TR-GN run and the larger-projection runs are not in this report. The author dropped both
on 2026-12-09: f32 because f64 is the paper's setting and there is no stall for precision to
explain, the larger projection because CP2.5 had already weakened H7.

## The runs

| Where | What | When |
| --- | --- | --- |
| The Mac (M2 Pro CPU, JAX f64, file mode) | the `haiku` and `he` starts at seed 42; CP1.2's REF parameters after epochs 1, 10, 20, 80 (`runs/1d_burgers_petscml_hybrid/runs/burgers_petscml_ref_seed42_1796817518/ref-epoch{1,10,20,80}.npz`) | 2026-12-09 |
| The VM (A100 80GB PCIe, GPU 0, solver mode at `0f3ba6d`, by the orchestrator at the author's go) | the smoke (TR-GN 2 steps, k = 20), then queue a (TR-GN) and queue b (LS-GN), each 8 steps from `init:42` and `init:42:he`, measured at iterations 0–8 | 2026-12-09, done 16:11 |

The data are in the main checkout:
- `runs/1d_burgers_petscml_saddle_precision_mac/` (`mac-k100.jsonl`, `mac-ref-k100.jsonl`, with their logs);
- `runs/1d_burgers_petscml_saddle_precision/` (`cp2-3/*.jsonl`, `logs/`).

The VM logs end `ALL DONE (status 0)` and PETSc reports no unused options.

**Our products are PETScML's.** At iteration 0 of every solver-mode run, the gradient-start
Ritz values from PETScML's Hessian `Mat` and from `jax_products` agree to 2.6e-16–5.9e-16
of the largest (`ritz_diff_rel`, against the 1e-8 the run enforces). The GPU's values at
iteration 0 also equal the Mac's file-mode values. So the Mac measurements are measurements
of PETScML's operator.

**Measuring does not perturb the solvers.** Solver mode's loss per iteration repeats CP2.1's
seed-42 runs (`runs/1d_burgers_petscml_seeds/`) through and past the plateau. After that it drifts, as CP2.1
found the reruns do:

| Run | Agreement with CP2.1 | Drift after that |
| --- | --- | --- |
| TR-GN `haiku` | to 4e-12 through step 4 | 1e-4 at step 5 |
| LS-GN `haiku` | to 8e-15 through step 5 | 1e-6 at steps 6–7 |
| LS-GN `he` | to 1e-9 through step 5 | 2e-4 at step 6 |
| TR-GN `he` | to 8e-11 at step 1 | 8e-4 at step 2 (CP2.1: A100 reruns repeat only the first steps) |

**Reading the tables.**
- **H min** is the smaller of the two starts' values. Both starts agree to 3 digits at
  k = 100.
- **G min (grad)** is the smallest Ritz value in g's Krylov space. G itself is singular
  (rank ≤ 128,000 < 549,569), so its true λ_min is 0. From a random start G's smallest Ritz
  value is 1e-9 to 1e-6 at every point measured.
- **gᵀAg/gᵀg** is the curvature along the gradient, the first thing a Newton-type step uses.
  **H/G along g** is the exact curvature over the Gauss–Newton curvature along g: 1 means
  the Gauss–Newton model is right along the descent direction.

## Through the first steps

#### TR-GN from `haiku`

| step | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | gᵀHg/gᵀg | H/G along g | H min | H min / H max | H negative / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.03 | 1.22 | 31.1 | 6.1e-07 | 1.12 | 2.44 | 2.18 | -5.03 | -16.1 % | 49 |
| 1 | 0.922 | 1.22 | 31 | 6.5e-07 | 4.69 | 1.19 | 0.25 | -4.52 | -14.6 % | 50 |
| 2 | 0.527 | 2.44 | 46.1 | 4.8e-06 | 36.6 | 32.4 | 0.88 | -4.29 | -9.6 % | 49 |
| 3 | 0.442 | 2.05 | 58.1 | 7.9e-06 | 47.7 | 47 | 0.98 | -2.93 | -5.2 % | 49 |
| 4 | 0.194 | 0.524 | 50.5 | 7.8e-06 | 21.3 | 19.8 | 0.93 | -1.08 | -2.1 % | 47 |
| 5 | 0.167 | 0.81 | 40.3 | 1.1e-05 | 21 | 19.3 | 0.92 | -1.49 | -3.7 % | 47 |
| 6 | 0.0482 | 0.153 | 41 | 1.2e-05 | 19 | 18.6 | 0.98 | -0.273 | -0.7 % | 42 |
| 7 | 0.0292 | 0.0247 | 40.7 | 1.3e-05 | 34.2 | 34.2 | 1.00 | -0.037 | -0.1 % | 32 |
| 8 | 0.0232 | 0.028 | 40.4 | 1.3e-05 | 19.6 | 19.6 | 1.00 | -0.0512 | -0.1 % | 34 |

#### LS-GN from `haiku`

| step | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | gᵀHg/gᵀg | H/G along g | H min | H min / H max | H negative / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.03 | 1.22 | 31.1 | 6.1e-07 | 1.12 | 2.44 | 2.18 | -5.03 | -16.1 % | 49 |
| 1 | 0.653 | 3.43 | 70.1 | 1.2e-05 | 27.6 | 24.7 | 0.90 | -7.7 | -10.9 % | 48 |
| 2 | 0.478 | 3.03 | 116 | 2.9e-05 | 85 | 95.1 | 1.12 | -6.49 | -5.3 % | 47 |
| 3 | 0.419 | 1.46 | 89.7 | 2.2e-05 | 31.3 | 31.1 | 0.99 | -2 | -2.2 % | 46 |
| 4 | 0.241 | 0.447 | 70.5 | 1.7e-05 | 33.1 | 33.4 | 1.01 | -0.866 | -1.2 % | 44 |
| 5 | 0.129 | 0.215 | 67.6 | 1.6e-05 | 48.7 | 49.2 | 1.01 | -0.327 | -0.5 % | 41 |
| 6 | 0.0839 | 0.4 | 50.6 | 1.3e-05 | 33.3 | 32.5 | 0.98 | -0.805 | -1.6 % | 45 |
| 7 | 0.0489 | 0.0237 | 50.4 | 1.4e-05 | 11.4 | 11.4 | 1.00 | -0.0461 | -0.1 % | 31 |
| 8 | 0.0433 | 0.126 | 43.7 | 1.2e-05 | 31.7 | 31.4 | 0.99 | -0.205 | -0.5 % | 41 |

#### TR-GN from `he`

| step | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | gᵀHg/gᵀg | H/G along g | H min | H min / H max | H negative / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.97 | 169 | 3.54e+03 | 2.5e-03 | 2.4e+03 | 2.8e+03 | 1.17 | -809 | -22.1 % | 48 |
| 1 | 0.548 | 24.2 | 2.39e+03 | 1.6e-03 | 1.98e+03 | 1.98e+03 | 1.00 | -107 | -4.5 % | 44 |
| 2 | 0.109 | 2.44 | 2.38e+03 | 1.5e-03 | 2.25e+03 | 2.25e+03 | 1.00 | -8.89 | -0.4 % | 34 |
| 3 | 0.06 | 0.39 | 2.19e+03 | 1.3e-03 | 953 | 953 | 1.00 | -1.94 | -0.1 % | 23 |
| 4 | 0.0415 | 0.433 | 1.79e+03 | 1.0e-03 | 1.16e+03 | 1.16e+03 | 1.00 | -2.06 | -0.1 % | 26 |
| 5 | 0.0329 | 0.0939 | 1.63e+03 | 9.8e-04 | 409 | 409 | 1.00 | -0.327 | -0.0 % | 15 |
| 6 | 0.034 | 0.457 | 1.36e+03 | 8.4e-04 | 454 | 454 | 1.00 | -1.99 | -0.1 % | 28 |
| 7 | 0.0249 | 0.0377 | 1.31e+03 | 8.2e-04 | 546 | 546 | 1.00 | -0.129 | -0.0 % | 10 |
| 8 | 0.0227 | 0.117 | 1.21e+03 | 7.4e-04 | 872 | 872 | 1.00 | -0.504 | -0.0 % | 17 |

#### LS-GN from `he`

| step | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | gᵀHg/gᵀg | H/G along g | H min | H min / H max | H negative / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.97 | 169 | 3.54e+03 | 2.5e-03 | 2.4e+03 | 2.8e+03 | 1.17 | -809 | -22.1 % | 48 |
| 1 | 1.63 | 73.4 | 3.18e+03 | 2.1e-03 | 1.84e+03 | 1.97e+03 | 1.07 | -528 | -16.1 % | 50 |
| 2 | 0.979 | 28.7 | 2.62e+03 | 1.7e-03 | 1.4e+03 | 1.42e+03 | 1.01 | -155 | -6.0 % | 45 |
| 3 | 0.476 | 8.58 | 2.11e+03 | 1.5e-03 | 1.65e+03 | 1.65e+03 | 0.99 | -37.7 | -1.8 % | 41 |
| 4 | 0.191 | 5.1 | 1.98e+03 | 1.4e-03 | 1.79e+03 | 1.79e+03 | 1.00 | -21.1 | -1.1 % | 38 |
| 5 | 0.0993 | 0.584 | 1.88e+03 | 1.2e-03 | 950 | 950 | 1.00 | -2.3 | -0.1 % | 26 |
| 6 | 0.063 | 0.878 | 1.65e+03 | 1.1e-03 | 436 | 435 | 1.00 | -4.71 | -0.3 % | 31 |
| 7 | 0.0488 | 0.131 | 1.59e+03 | 1.1e-03 | 1.32e+03 | 1.32e+03 | 1.00 | -0.484 | -0.0 % | 16 |
| 8 | 0.0467 | 1.05 | 1.16e+03 | 8.6e-04 | 803 | 802 | 1.00 | -5.01 | -0.4 % | 33 |
CP2.1's plateau (D5) at seed 42, for reference:

| Run | Plateau |
| --- | --- |
| TR-GN `haiku` | 3 steps (window 0–3) |
| LS-GN `haiku` | 2 steps (window 0–2) |
| TR-GN `he` | 1 step |
| LS-GN `he` | 1 step |

## At CP1.2's REF checkpoints

| Point | loss | test | ‖g‖ | G max | G min (grad) | gᵀGg/gᵀg | gᵀHg/gᵀg | H min | H min / H max | H negative / 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `haiku` start | 1.053 | 1.026 | 1.22 | 31.1 | 6.1e-7 | 1.12 | 2.44 | −5.03 | −16.1 % | 49 |
| REF epoch 1 | 4.63e-3 | 0.0597 | 0.162 | 36.1 | 7.5e-6 | 30.3 | 30.4 | −0.218 | −0.6 % | 42 |
| REF epoch 10 | 1.85e-4 | 0.0126 | 0.0278 | 34.1 | 1.2e-5 | 25.4 | 25.4 | −0.041 | −0.1 % | 34 |
| REF epoch 20 | 8.49e-5 | 0.0087 | 0.0160 | 33.4 | 1.2e-5 | 21.7 | 21.7 | −0.025 | −0.1 % | 30 |
| REF epoch 80 | 4.90e-5 | 0.0070 | 0.0258 | 29.4 | 6.0e-6 | 17.7 | 17.8 | −0.035 | −0.1 % | 34 |

## What separates the plateau from the rest

Three features of the curvature could explain a plateau: where the gradient lies in G's
spectrum, how well G models the curvature along it, and negative curvature. Only the first
two line up with the plateau.

**Where the gradient lies.** The ratio (gᵀGg/gᵀg) / λ_max(G) says whether g points along
G's flat directions or its stiff ones:

| Point | Step | Ratio | Plateau |
| --- | --- | --- | --- |
| `haiku` start | 0 | 3.6 % (flat) | yes |
| TR-GN `haiku` | 1 | 15 % | yes |
| TR-GN `haiku` | 2 | 79 % | leaving it (CP2.1's window 0–3) |
| LS-GN `haiku` | 1 | 39 % | leaving it (window 0–2) |
| LS-GN `haiku` | 2 | 73 % | no |
| `he` start | 0 | 68 % (stiff) | no (1-step plateau) |
| REF epoch 1 | – | 84 % | no |

From the `haiku` start the gradient lies in the flat directions. The Gauss–Newton model's
minimiser along −g lies ‖g‖ / (gᵀGg/gᵀg) = 1.22 / 1.12 ≈ 1.1 away, more than five times
TR-GN's δ₀ of 0.2. So TR-GN's
first step is radius-limited, as CP2.2 and CP2.5 found from its trial log.

**How well G models the curvature along g.** H/G along g is 2.18 at the `haiku` start and
0.25 after TR-GN's first step: the Gauss–Newton model misjudges the curvature by a factor
2–4 in exactly the steps of the plateau. From TR-GN's step 2 and LS-GN's step 1 on, H/G is
0.88–1.12, and from step 6 (TR-GN) and step 3 (LS-GN) on it is 0.98–1.01. From `he` it is 1.17 at the start and
1.00–1.07 after.

**Negative curvature.** H is strongly indefinite at every start. Its most negative Ritz value
is 16 % of the largest at `haiku` and 22 % at `he`. About half of the 100 Ritz values are
negative, and the share falls as the loss falls, below 1 % by test metric about 0.05 for
both solvers and for REF. It does not separate the plateau: `he` has the most negative
curvature and the shortest plateau.

**The small Ritz values.** In the gradient's Krylov space G's smallest Ritz value is 6e-7
at `haiku` and 2.5e-3 at `he`. The spread in CG's space is therefore about 5 × 10⁷ and
1.4 × 10⁶. After the plateau it is 5e-6 to 3e-5 (`haiku` runs) and 7e-4 to 2e-3 (`he` runs),
and at REF's checkpoints 6e-6 to 1.2e-5. Small Ritz values are present throughout, so they
are not a mark of the plateau. G's largest Ritz value stays between 29 and 116 on the
`haiku` side and falls from 3,541 to 1,155 on the `he` side.

## Verdicts

**H5 (the landscape near the initialisation): supported, as the mechanism of the short
plateau we see on Burgers.** Near the `haiku` start, and only there:
- the gradient lies in G's flat directions (3.6 % of λ_max);
- G misjudges the curvature along it (H/G 2.18, then 0.25 after TR-GN's first step);
- so the first Gauss–Newton steps are radius- or line-search-limited and make little
  progress.

Both features end within the plateau's steps: two steps for TR-GN, one for LS-GN. The test
metric leaves the zero level at the same steps, in CP2.1's 3- and 2-step windows.

The other evidence agrees:
- **From `he`** the gradient starts in the stiff directions (68 %), G is right along it
  (H/G 1.17), and the plateau is 1 step (CP2.1).
- **One REF epoch** puts the gradient in the stiff directions (84 %) with H/G 1.00, so the
  hybrid (CP1.2) starts every second-order solver outside that region. That is why its
  plateau is 0 at every k ≥ 1.
- **CP2.2's ablations** (H1–H3 ruled out: the plateau survives every globalisation setting)
  match H5's "whatever the globalisation".

What H5 does not explain is a long plateau. On Burgers this region lasts 1–3 steps for every
start, seed and setting we ran, against Fig. 1's 10–60 epochs. Either their curves come from
a start whose gradient stays longer in G's flat directions, or the stall is Navier–Stokes'
(Fig. 3). The proposal's predicted signature, small Ritz values, holds only in the weak sense
of the flat gradient. The extreme small Ritz values are everywhere, so they mark nothing.

**H6 (initialisation and precision): the initialisation part works through H5; the
precision part is dropped.**
- The start sets the short plateau's length through where the gradient lies: `haiku` 2–3
  steps, `he` 1.
- The seeds do not set it: CP2.1 found 2–5 steps at seeds 42–44.
- The f32 run was dropped by the author (2026-12-09).
- Nothing here points to precision. Our products equal PETScML's to 6e-16 in f64, and the
  plateau's steps repeat CP2.1's to 1e-12.

**H7 (the zero-output saddle): not supported on Burgers.**
- **CP2.1:** the `haiku` start has ‖ŷ‖ / ‖y‖ = 0.03 with `fc2` at its drawn size.
- **CP2.5:** shrinking `fc2` to 1e-4 does not make any solver stall, because the first step
  rebuilds `fc2`.
- **Here:** G at the `haiku` start is not nearer singular than at REF's checkpoints, where
  nothing stalls. Its largest Ritz value is 31 against 29–36. Its smallest in g's space is
  6e-7 against 6e-6 to 1.2e-5, all tiny.

What the zero-output start does have is H5's state: the gradient in the flat directions and
a poor Gauss–Newton model along it. That state lasts 1–3 steps, not a long saddle. The
larger-projection test was skipped (the author, 2026-12-09).

**Pending: Navier–Stokes.** Fig. 3 shows the stall for TR-GN and L-BFGS there, so it is the
likelier place for a long H5 region. `curvature.py`'s solver mode measures through PETScML's
own `Mat`, which the PyTorch model also provides. The driver hook is a few lines once CP4.1
(#247) is on `main`, and is recorded in CP4.2's roadmap line.

## Reproduce

```sh
# The Mac (file mode; the CPU environment of CP1.3's plan, the lock's versions)
python tools/petscml/curvature.py --data datasets/burgers_data_R10.mat --out mac-k100.jsonl \
  --points init:42 init:42:he --k 100
python tools/petscml/curvature.py --data datasets/burgers_data_R10.mat --out mac-ref-k100.jsonl \
  --points runs/1d_burgers_petscml_hybrid/runs/burgers_petscml_ref_seed42_1796817518/ref-epoch{1,10,20,80}.npz --k 100
# The VM (solver mode): tools/petscml/vm_cp2_3.sh smoke|a|b, the commands in the PR
```
