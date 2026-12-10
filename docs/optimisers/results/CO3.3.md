# CO3.3 SOAP pilot (D6)

The pilot of D6's grid at the fixed commit `23c787f` (the first basis by host f64 Jacobi, D9
amended; `EPOCHS` matched to the budget), run on the VM 2026-12-02 12:30–14:07 UTC. The
first pilot (2026-11-28, `3773f50`) and why it was rerun: `docs/optimisers/tasks/CO3.3.md`.

## Setting

2× A100, cuda, stage 3 (`0 129 64 42`: p 0, n 129, s 64, N 1,000), seed 42, batch 20 (50
steps an epoch), cosine from the cell's lr to 1e-5 over `EPOCHS` 269 = ⌊0.98 · B / 10.74 s⌋
(the first pilot's slower median epoch, 2 % kept for the start-up epoch and checkpoints),
`TIME_BUDGET_S` B = 2,952 s as the stop, decoupled weight decay 1e-4, β (0.95, 0.95); lr ∈
{1e-3, 3e-3} × f ∈ {10, 50}, two cells per GPU one after the other, both queues started
after one build. Driver: `docs/optimisers/co0_1_runs.sh`, specs
`soap:42:<lr>:<f>:2952:269`. Run directories and logs: the Mac's `runs/2d_poisson_soap_pilot/rerun/` in the
main checkout.

## Results

| cell (lr, f) | GPU | run directory | training time (s) | epochs | steps | first / median epoch (s) | final train L² | final test L² | error 4 mean / max | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| **1e-3, 10** | 0 | `poisson_fno_n129_s64_p0_soap_1796214623_1` | 2,921.7 | 269 | 13,450 | 29.8 / 10.77 | 1.723e-3 | 5.361e-3 | **5.364e-3** / 1.660e-2 | 1,130 MiB |
| 3e-3, 10 | 1 | `poisson_fno_n129_s64_p0_soap_1796214623` | 2,939.1 | 269 | 13,450 | 29.8 / 10.85 | 1.078e-3 | 6.047e-3 | 6.048e-3 / 2.028e-2 | 985 MiB |
| 1e-3, 50 | 0 | `poisson_fno_n129_s64_p0_soap_1796217550` | 2,853.4 | 269 | 13,450 | 26.1 / 10.53 | 1.382e-3 | 6.867e-3 | 6.868e-3 / 2.442e-2 | 1,130 MiB |
| 3e-3, 50 | 1 | `poisson_fno_n129_s64_p0_soap_1796217567` | 2,863.4 | 269 | 13,450 | 26.3 / 10.59 | 9.982e-4 | 7.862e-3 | 7.863e-3 / 3.323e-2 | 985 MiB |
| Adam (CO0.1, seed 42) | 0 | – | 3,064.9 | 500 | 25,000 | – / 5.97 | 3.108e-3 | 9.633e-3 | 9.637e-3 / 3.489e-2 | 3,048 MiB |

Passes: one forward and one backward per step (D7), 13,450 of each in every cell. Every cell
finished its 269 epochs inside B (lr 1.0e-5 at the last epoch, the cosine's floor); none
failed. `errors.json`'s error 3 agrees with `metrics.csv`'s final test L² to 1e-9 in each.

- **The best cell is lr 1e-3, f = 10** (5.364e-3), 44 % below Adam at equal time on seed 42
  and 11 % below the next cell (3e-3, f = 10). One seed only.
- **f = 10 beats f = 50 at both learning rates** (−22 % at 1e-3, −23 % at 3e-3) for 2–3 % more
  time per epoch (10.77–10.85 s against 10.53–10.59 s).
- **lr 3e-3 fits the training set closer and generalises worse**: its train L² is the lower
  at both f, its test L² the higher.
- **The completed cosine is what lr 1e-3 needed**: in the first pilot, at `EPOCHS` 500 cut by
  the budget at 52–55 % of the schedule, lr 3e-3 cells reached 8.650e-3 (f = 10) and
  8.370e-3 (f = 50); with the schedule completed they reach 6.048e-3 and 7.863e-3.
- **The first epoch** took 26–30 s (the first pilot's f = 10 cell, started during the other
  GPU's build, 159.5 s).

## The first refresh's spectra

`spectra.txt`, 328 lines (every factor of every parameter, four cells). Over the eigenvalues
above f32's floor (n·ε·λ_max) the largest λ_max/λ ratio per factor:

| factor (shape, dim) | size | largest ratio |
|---|---|---|
| [32, 32, 12, 12], dim 2 | 12 | 6.99e5 |
| [32, 32, 12, 12], dim 3 | 12 | 6.91e5 |
| [32, 32, 1], dim 0 · [32, 128], dim 0 | 32 | 2.61e5 |
| [32, 32, 12, 12], dims 0 and 1 · [3, 32], dim 1 · [32, 32, 1], dim 1 | 32 | 2.39e5–2.59e5 |
| [128, 1], dim 0 · [32, 128], dim 1 | 128 | 6.0e4–6.4e4 |
| [3, 32], dim 0 | 3 | 801 |

Everywhere below CO3.2's 1e7, as in the first pilot (6.9e5): f32 factors with the host f64
refresh stand (question 1, D9).

## D6 proposed

By the plan's rule (the cell with the lowest error 4; ties to the cheaper f): **lr 1e-3
cosine, f = 10**, with decoupled weight decay 1e-4 and β (0.95, 0.95), which is the
proposal's starting point unchanged; `EPOCHS` set so the cosine completes at the budget
(269 at B = 2,952 s on the A100s; the author, 2026-12-02, question 2). One seed; the margin
to the next cell is 11 %.
