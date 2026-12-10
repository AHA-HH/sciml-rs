# CP4.2a The first Navier–Stokes runs: results (draft)

Runs of 2026-12-09 and 2026-12-10 on the VM (2× A100 80GB PCIe, f64), at the author's go, by
the orchestrator, from `replication/cp4-1` at `ca6bd40` (CP4.1's driver,
`tools/petscml/navier_stokes_fno.py` through `vm_navier_stokes_probe.sh`; PETScML `a253a8bf`,
`pasc.py`'s options), seed 42, PyTorch's default initialisation (the same start in every run:
initial test metric 0.5661, CP4.1's probe), the N1200 file (CP4.1). Logs and run directories
on the Mac in `~/Code/sciml-rs/runs/vm-cp4-2/`. Plan: `docs/replication/tasks/CP4.2.md`.
Both GPUs ran at once, so the seconds share the host.

**Draft:** TR-GN at δ₀ 0.2 (25 steps, GPU 1) and LS-GN (20 steps, GPU 0) are still running;
their rows below are marked pending, and the TR-GN δ₀ 0.2 figures quoted come from the
orchestrator's message of 2026-12-10, not yet from the run files.

## The runs

| Run | GPU | Steps | Time | s a step | Oracle calls | Peak (`nvidia-smi`) | Test metric: first → last (best) |
|---|---|---|---|---|---|---|---|
| REF, batch 10 | 0 | 50 epochs (5,000 steps) | 2,192 s | 0.37 (44 s an epoch) | 150 | 33,785 MiB | 0.2296 after epoch 1 → 0.0284 (best, epoch 50, still falling) |
| L-BFGS, chunk 50 | 0 | 60 (the cap set) | 2,078 s | 30.1 | 262 | 53,237 MiB | 0.5661 → 0.1973 (best, step 60) |
| TR-GN δ₀ 10, chunk 20 | 0 | 14 (stopped) | 50,428 s (14.0 h) | 3,767 | 420 | 71,600 MiB | 0.5602 → 0.1264 (best, step 14) |
| TR-GN δ₀ 0.2, chunk 20 | 1 | 25 (pending) | | | | | 0.1848 at step 16 (orchestrator) |
| LS-GN, chunk 20 | 0 | 20 (pending) | | | | | |

The δ₀ 10 run was stopped by the orchestrator after 14 steps, on the author's go, to free GPU
0 for LS-GN; its log's `FAILED tr-gn`, `EXIT 1` and PETSc error 101 come from that stop.

## The plateau statistic (D5) and Fig. 3

Every run starts at test metric 0.5661, below D5's 1.1, so D5's plateau runs from step 0 to
the first step below 0.5. Fig. 3's curves start above its top edge (0.56), so its D5 plateau
is read as the first epoch below 0.5 (CP4.1's table); "at the top" counts the steps at or
above 0.56.

| Solver | Ours: first below 0.5 (D5 plateau) | Ours: steps at the top (≥ 0.56) | Fig. 3: first below 0.5 | Fig. 3: epochs at the top |
|---|---|---|---|---|
| REF | epoch 1 (< 1 epoch) | 0 epochs | 2 | 1 |
| L-BFGS | step 16 (15 steps), 0.4861 | 8 | 30 | 6 |
| TR-GN δ₀ 0.2 | step 6 (5 steps; orchestrator, pending the files) | pending | 15 | 5 |
| TR-GN δ₀ 10 | step 5 (4 steps), 0.4853 | 2 (0.56023, 0.56000) | – | – |
| LS-GN | pending | pending | 6 | 1 |

So on Navier–Stokes, unlike Burgers, our second-order solvers do sit at the top: L-BFGS 8
steps against Fig. 3's 6 epochs, and TR-GN 5 steps to fall below 0.5 at δ₀ 0.2 (pending the
files). They then fall faster than Fig. 3's curves: L-BFGS below 0.5 at step 16 against epoch
30, TR-GN at step 5–6 against 15.

## H4: epoch accounting

H4 (proposal §4): a full-batch step is one epoch, so a plateau of N epochs is N steps. Fig. 3's
x-axis is epochs. Two readings of a full-batch solver's epoch:
- **A step is an epoch** (H4): ours fall below 0.5 at L-BFGS step 16 and TR-GN step 5–6,
  against Fig. 3's 30 and 15: about 2–3× earlier, not later. The time at the top agrees
  (L-BFGS 8 against 6, TR-GN about 5 against 5).
- **An oracle call is an epoch** (each call is one full pass over the 1,000 samples): ours
  fall below 0.5 after 84 calls (L-BFGS) and 68 (TR-GN δ₀ 10), against 30 and 15: further
  from Fig. 3, not closer.

So the step reading fits Fig. 3's plateau at the top and the call reading fits nothing; with
H4's reading our solvers leave the plateau sooner than theirs. H4 does not make Fig. 3's
plateau longer than ours: a stall is reproduced on Navier–Stokes in steps, shorter in its
fall to 0.5.

## H1: the trust region's initial radius (TR-GN δ₀ 10)

H1 (proposal §4): δ₀ = 0.2 caps ‖s‖ and δ only doubles after very good steps, so the plateau
lasts about log₂(δ needed / 0.2) steps. `pasc.py`'s `snes_tr_deltaM` is 10, so δ₀ 10 starts at
the cap. From `petsc_info.log.0`:

| Step | δ tried | ‖s‖ | ρ | Outcome | Test after |
|---|---|---|---|---|---|
| 1 | 10 | 10 (boundary) | 0.624 | accepted, δ kept | 0.5602 |
| 2 | 10 | 5.67 (inside) | −4.72 | rejected, δ → 2.5 | |
| 2 | 2.5 | 2.5 | 0.163 | accepted, δ → 0.625 | 0.5600 |
| 3 | 0.625 | 0.625 | 0.875 | accepted, δ → 1.25 | 0.5374 |
| 4 | 1.25 | 1.25 | 1.23 | accepted, δ → 2.5 | 0.5220 |
| 5 | 2.5 | 0.795 | 1.03 | accepted | 0.4853 |

δ₀ 10 removes one flat step against δ₀ 0.2 (below 0.5 at step 5 against 6): the first step at
δ = 10 is a 50× longer step than δ₀ 0.2's and barely moves the test metric (0.5661 → 0.5602).
The second trial, CG's full solve inside the region (‖s‖ 5.67), raises φ (ρ −4.72), and the
region shrinks to 0.625 by step 3: from there the run repeats δ₀ 0.2's ramp. So the radius is
not what holds TR-GN at the top; the Gauss–Newton model is poor there (ρ 0.62, −4.72, 0.16 in
the first steps), which is H5's signature, and CP4.2c's curvature measurement (H5 on
Navier–Stokes) is the test. (The orchestrator's summary "ρ 0.16 at δ 10" is corrected here: ρ
0.16 is at δ 2.5, after the rejection at 10.)

## Cost

Measured per step (TR-GN δ₀ 10, GPU 0, both GPUs busy):

| Step | 1 | 3 | 5 | 6 | 7 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CG iterations | 3 | 1 | 2 | 7 | 9 | 9 | 14 | 18 | 18 | 29 | 34 |
| Seconds | 1,395 | 858 | 1,130 | 2,496 | 3,042 | 3,042 | 4,408 | 5,501 | 5,501 | 8,506 | 10,804 |

A step costs about 550 s plus about 300 s a CG iteration (one Gauss–Newton product over 50
chunks of 20); CG grew from 1–3 iterations to 34 in 14 steps, and a step from 15 min to 3.0 h.
CP4.1's projection (52 h for TR-GN's 150 steps, no growth) is far too low: at step 14's cost
alone 150 steps take 19 days. D5's 24 h ends a TR-GN run near step 14–16 (the δ₀ 10 run spent
14.0 h on 14 steps), and LS-GN's likewise if its CG grows the same way. L-BFGS (no CG) stays at
30 s a step: 24 h is about 2,900 steps of Fig. 3's 5,000. REF's 500 epochs take 6.1 h.

CP4.1's open check, whether a TR-GN oracle call stays near 80 s alone: not settled, since GPU
1's TR-GN ran throughout this run; the cheapest steps here (CG 1, 10 calls, 858 s) match the
probe's 86 s a call.

## D3

Not judged here (CP4.2c): no run reaches its legend's metric (REF 9.9e-3, TR-GN 4.5e-3,
LS-GN 6.9e-3, L-BFGS 5.5e-3) yet. The plateau half of D3 is above: visible for TR-GN and
L-BFGS at the top edge, as in Fig. 3.

## How the numbers were computed

From each run directory's `steps.csv` (`test_metric`, `cg_iterations`, `oracle_calls`,
`wall_time_s`), `metrics.csv` (REF's epochs) and `costs.json`; the trust-region table from
`petsc_info.log.0`; the 550 s + 300 s per CG iteration from the δ₀ 10 run's steps (a straight
line through its accepted steps). Fig. 3's numbers from CP4.1's plan.
