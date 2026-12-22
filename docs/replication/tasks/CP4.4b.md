# CP4.4b The runs

Started 2026-12-19 on `replication/cp4-4b` (the author's go, 2026-12-19). Roadmap: CP4.4's
sub-task CP4.4b. Proposal: §7, R6; D5 (the 24 h cap), D7 (the batch).

## Goal
Our AdamW and Gauss–Newton on Navier–Stokes at seeds 42–44, set beside PETScML's four solvers
(CP4.2) on the four axes.

## Acceptance (roadmap *Done when*)
AdamW (the 500-epoch schedule, stopped at D5's 24 h; Q2, the author, 2026-12-18) and
Gauss–Newton (the full batch in chunks of 50, to D5's 24 h) at seeds 42–44, set beside CP4.2
on the four axes, in `results/CP4.4.md`.

## Read first
`results/CP4.2.md` (PETScML's runs and how their cap was read: LS-GN stopped in step 12,
TR-GN's steps "within 24 h" counted), `results/CP4.4.md` (the memory probe, D7),
`tasks/CP4.4a.md`, `examples/train/navier_stokes.rs`, `examples/train/common/`.

## Changes
- `examples/train/common/config.rs`: AdamW takes `TIME_BUDGET_S`. Its step schedule (the
  rate halved every `EPOCHS / 5`) is set by `EPOCHS` alone, so a budget stops it without
  reshaping it; Adam's cosine stays refused.
- `examples/train/common/run.rs`: `CHECKPOINT_EVERY` (default 25, as before): a Gauss–Newton
  step on the full batch takes hours, so these runs checkpoint every step (AdamW every 5
  epochs, about 50 min) and an interrupted run resumes with `--resume`.
- `docs/replication/cp4_4b_runs.sh`: the VM script (below).
- No crate file; every default unchanged.

## The stop at 24 h
`TIME_BUDGET_S=86400` stops a run after the first epoch (for Gauss–Newton, step) that ends at
or past 24 h of training, so its files are complete (weights, `costs.json`). As CP4.2 read
TR-GN, the comparison counts the steps that end within 24 h; the step that crosses is in the
files, marked past the cap. A guard stops a run at 30 h of wall time from its first launch,
across resumes (a step at CG's cap of 100 iterations is (7 + 4 · 100) × 280 s ≈ 32 h, longer
than the guard, so such a step never ends under it; PETScML's LS-GN step 11 took 9 h); its
record is complete to its last step's checkpoint, whose `checkpoint.bin` then holds its only
weights. The budget counts training time (`TrainingConfig::time_budget_s`: no data load, no
initial evaluation), CP4.2's cap wall time: minutes apart, said in `results/CP4.4.md`.

## The chunk
D7 signed off chunks of 50. The probe of CP4.4c (2026-12-19, set aside) ran out of memory in
its spike's Jᵀu at a chunk of 50 (6.7 GB requested at `param_vec.rs:70`, the sync that runs
the backward), after the spike had run four tracked forwards without a backward; the training
path never does that, and CP4.4's memory probe took batch-50 steps on the training path at a
51,494 MiB peak with the whole split uploaded. So the evidence supports 50. The script checks
it first on the training path: one Gauss–Newton step on the 1,000 / 200 split at batch 100 in
chunks of 50, to completion, the process's peak logged; if it fails, 25 (checked the same way).
The check misses what the full batch adds: its inputs held through the step (`[1000, 64, 64, 40,
10]`, 6.6 GB, against 0.66 GB at batch 100) and its whole-batch vectors (the residual, u and a
probe: about 0.66 GB each in f32), about 61 GB in all by estimate. So a Gauss–Newton run that
runs out of device memory at a chunk of 50 restarts the queue at 25 (`chunk50.failed`). A check
stopped at its limit (2 h) held its memory that long and passes. A fallback to 25 departs from D7's 50
and may leave the seeds at different chunks: `results/CP4.4.md` then records each run's chunk
(the chunk changes only the summation order, CP4.4a). The guard is wall time, so time the VM
spends stopped between an interruption and the rerun counts against its 6 h above 24 h.

## VM runs
`docs/replication/cp4_4b_runs.sh`, two queues, one per GPU, one arm per queue, each run up to
24 h (the guard 30 h):
- GPU 1 (free 2026-12-19): the chunk check (about 20–30 min), then `gn:42 gn:43 gn:44`;
- GPU 0 (after CM2.2e): `adamw:42 adamw:43 adamw:44`.
Each round is a matched pair (the same seed on both GPUs, within the hours between their
starts). About 3 days. Copy back `runs/2d_ns_adamw_gauss_newton_seeds/` (the run
directories without `checkpoint.bin` or `bin-*/`, the logs, `summary.csv`) and the tee logs,
as each round ends; a run stopped by the guard keeps its `checkpoint.bin`
(its only weights).

## Checks
`cargo fmt -- --check`, `cargo clippy --no-deps --examples -- -D warnings`, `cargo clippy
--all-targets -- -D warnings`, `cargo test` (the examples' change touches no test); `bash -n`
and the script's queue on stand-ins (the chunk check falling back to 25, an interrupted run
resumed, the guard, a done run skipped, mixed arms refused); the whole script on a stand-in VM
(a fake home, `origin`, cargo and `nvidia-smi`): seeds 42–44 of both arms found and resumed
under their names, the lock refusing a second queue on one GPU and keeping the held worktree. On the VM: the chunk check.

## Constraints and risks
- Constraint 1: unchanged: `CHECKPOINT_EVERY` unset is 25; `TIME_BUDGET_S` unset leaves AdamW
  as it was (a budget used to be refused).
- The two queues share one VM worktree and target directory; each finds a run's directory as
  the one of its arm that appeared since the run started (seed 42 is
  `navier_stokes_fno_gn_<secs>`, 43 `navier_stokes_fno_seed43_gn_<secs>`); a lock per GPU (the
  queue's PID) refuses a second queue on the same GPU, and the worktree moves to the branch's
  head only while the other queue does not hold it.
- The GPUs share the host: a run's seconds depend on the other GPU's load (as CP4.2's).

## Pending runs
None. Both queues done 2026-12-22, every run `ok` (`results/CP4.4.md`, the CP4.4b section).

## Found while reporting
`passes` in `examples/train/common/run.rs` counted AdamW's planned steps ("it takes no budget"),
which this task's `TIME_BUDGET_S` for AdamW made wrong: the three runs' `costs.json` record
50,000 steps and passes instead of 27,400, 26,500 and 27,000. Fixed: every plain arm counts the
epochs run, as SOAP did (the same number for a run that finishes its epochs). The runs' files are
left as written.

## Open questions
None.
