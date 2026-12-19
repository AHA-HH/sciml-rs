# CL5.1f Laplace baseline at s = 64

Started 2026-12-16 on `laplace3d/cl5-1f` (the author's go, 2026-12-16: run it now). Roadmap:
"CL5.1f Laplace baseline at s = 64. n = 65, s = 64, p = 0, seeds 42–44, on the VM. […] Also
`predict_poisson3d` reports a perfect learner's error 5 (R u through P) beside the run's."
Proposal: §3.4, §3.5, §10 (L5); CONVENTIONS §12 (the Laplace error 5).

## Goal
CL5.1e's baseline at s = 64, where the transfer floor is 7.5× (error 2) and 30× (error 5)
lower, so that error 5 measures the model; and that floor printed by `predict_poisson3d`.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"the results table with errors 2–5 at s = 64 beside s = 32, and the hard-constraint verdict
read against the transfer floor." Proposal §3.5: "For Laplace (L5) error 5 is ‖û − g‖ on ∂Ω in
the same norm"; CONVENTIONS §12: relative to ‖g‖ on ∂Ω, the max ratio beside it.

## Read first
`docs/laplace3d/tasks/CL5.1e.md` and `results/cl5-1e.md` (the s = 32 runs, the floor's
values), `results/cl4-2.md` (the s = 64 Poisson runs and their cost),
`src/neural_operators/metrics/poisson/mod.rs`, `examples/predict/poisson3d.rs`.

## Changes
- `metrics/poisson`: `laplace_floor_errors(u, transfers)`, `laplace_errors_nd` of the
  prediction R u. No existing function is edited.
- `examples/predict/poisson3d.rs`: on a Laplace run, after the report, the floor's error 5
  (relative RMS and max ratio, mean and max), the run's mean relative RMS as a multiple of it,
  and the floor's own ratio to error 4 against the verdict's threshold. Printed only:
  `errors.json` keeps its fields, since its record is the 2D one too (constraint 1).
- `docs/laplace3d/results/cl5-1f.md`, the roadmap tick, the progress entry.

Conventions: none.

## Tests that prove it
- `laplace_floor_is_the_round_trip_on_the_boundary`: on data not resolved by s, error 5 of
  `laplace_floor_errors` against P R u − u summed over the six faces term by term
  (relative 1e-12); error 3 exactly 0, error 4 equal to error 2 bit for bit.
- On the Mac, a copy of CL5.1e's seed 42 run evaluated with `main`'s binary and the branch's
  (Flex): `errors.json` byte for byte equal, the report equal but for the new lines; the
  floor equal to CL5.1e's measured 3.200e-2 / 4.029e-2 and 5.072e-2 / 7.904e-2.
- The existing metrics tests unedited (the D2 oracle among them).
- Per VM run, by `predict_poisson3d`: error 2 equals the test sidecar's (1e-12; compared at
  s = 64), mean error 3 equals `metrics.csv`'s last test L² (1e-5); the floor at s = 64 equals
  CL5.1e's 1.066e-3 / 1.332e-3 and 4.775e-3 / 7.200e-3.

## Checks
`/verify`. On the VM: `gpu_parity` on cuda before the runs.

## VM runs
D4's model, n = 65, s = 64, p = 0, 500 epochs of Adam at batch 20, seeds 42, 43, 44; one run
per GPU (D8). Expected: 8.9 h a run from CL4.2's s = 64 Poisson runs (64 s per epoch), up to
about 11 h if the GPU is shared as in CL5.1e (22 % slower); about 27 GPU-h. With 42 then 44 on
GPU 0 and 43 on GPU 1, about 18–22 h wall. `predict_poisson3d` after each run (a minute or
two). The orchestrator runs two scripts (`target/vm/`, not committed; their commands):

```sh
# cl5-1f-setup.sh (GPU 0, minutes): the worktree, the data, cuda parity, the build
git -C ~/sciml-rs worktree add --detach ~/sciml-rs-wt/cl5-1f origin/laplace3d/cl5-1f
cd ~/sciml-rs-wt/cl5-1f
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/cl5-1f
cargo test --release --no-default-features --features cuda,flex --test gpu_parity
cargo build --release --no-default-features --features cuda --example train_poisson3d --example predict_poisson3d

# cl5-1f-run.sh <gpu> <seed> [<seed> ...]: each seed trained (resumed if interrupted), then evaluated
CUDA_VISIBLE_DEVICES=<gpu> PROBLEM=laplace train_poisson3d 0 65 64 <seed>
CUDA_VISIBLE_DEVICES=<gpu> predict_poisson3d runs/laplace3d_fno_n65_s64_p0[_seed<seed>]_<secs>
```

Runs go to the Mac's `runs/3d_laplace_baseline/`, beside the s = 32 ones: the same study, the
names differing by `s64`.

What it decides: L5's baseline at the s where the transfer does not dominate, and whether the
model's boundary error asks for the hard-constraint ablation.

## Constraints and risks
- Constraint 1: one new function and new printed lines for Laplace runs; no 2D path, record
  or file changes.
- An interrupted run resumes from its 25-epoch checkpoint; a finished one is never resumed
  (it panics saving the weights again, CL5.1d's follow-up).

## Pending runs
Started 2026-12-18 13:53 by the orchestrator at the author's go, worktree
`~/sciml-rs-wt/cl5-1f` at `e496078`, scripts `cl5-1f-setup.sh` and `cl5-1f-run.sh` (from this
checkout's `target/vm/`): tmux `cl5-g0`, setup then `cl5-1f-run.sh 0 42 44` (logs
`~/sciml-rs/logs/cl5-1f-{setup,g0}.log`); tmux `cl5-g1`, `cl5-1f-run.sh 1 43` once CP4.4's and
CO1.4's probes have left GPU 1 (log `cl5-1f-g1.log`). Rerunning a script resumes it. Runs and
logs come back to the Mac's `runs/3d_laplace_baseline/`. They decide the results table and
the boundary verdict (`results/cl5-1f.md`).

Done 2026-12-19: seed 42 on GPU 0 14:09–23:10 UTC (2026-12-18), seed 43 on GPU 1
15:38–00:32, seed 44 on GPU 0 23:10–08:09; setup "PARITY OK" (9/9), every seed "ALL OK", no
resume, every run's cross-checks passed. Runs and logs copied to the Mac's
`runs/3d_laplace_baseline/` (checksums matching the VM's); results `results/cl5-1f.md`.

## Open questions
For the L5 gate, not this task's acceptance (the PR's questions):
1. The gate's baseline grid: s = 32 (error 4 1.92e-2, the boundary error the transfer's) or
   s = 64 (error 4 2.55e-2, the boundary RMS 0.40× s = 32's and the model's, 4.6× the cost).
2. A hard-constraint task: at s = 64 the verdict holds against the transfer floor.
