# CL5.1e Laplace baseline

Started 2026-12-09 on `laplace3d/cl5-1e` (the author's go, 2026-12-09: plan now, the VM runs
after the replication's CP4.2 overnight runs, both GPUs busy until about 08:00 on
2026-12-10). Roadmap: "CL5.1e Laplace baseline. n = 65, s = 32, seeds 42–44, on the VM.
*Done when:* the results table with errors 2–5. *Needs:* CL5.1d, D8. *Machines:* the VM."
Proposal: §3.4, §3.5, §10 (L5); CONVENTIONS §12 (version 4, the Laplace error 5).

## Goal
The 3D Laplace baseline: three seeds of D4's model on the n = 65 Laplace splits at s = 32,
evaluated with errors 2–5, beside CL4.2's 3D Poisson baseline at the same setting.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"the results table with errors 2–5." Proposal §3.5: "For Laplace (L5) error 5 is ‖û − g‖ on
∂Ω in the same norm"; CONVENTIONS §12: e₅ relative to ‖g‖ on ∂Ω, the max ratio beside it.

## Read first
`docs/laplace3d/tasks/CL4.2.md` (the VM commands this plan follows), `results/cl4-2.md` (the
Poisson baseline and its costs), `results/cl5-1d.md` (the short Laplace run),
`examples/train/poisson3d.rs` (`PROBLEM=laplace`), `examples/predict/poisson3d.rs`.

## Changes
None in code. `docs/laplace3d/results/cl5-1e.md` (the table), the roadmap tick, the progress
entry.

## Tests that prove it
No new tests: the runs are measurements. Their checks, per run, from `predict_poisson3d`:
error 2 equals the test sidecar's (1e-12), mean error 3 equals `metrics.csv`'s last test L²
(1e-5); the run directories distinct. As run: the error 2 check is skipped at s = 32 (the
sidecar's error 2 is at s = 64); a transfer-only measurement on the Mac reproduces both
(`results/cl5-1e.md`).

## Checks
`/verify` on the branch (docs only: the link check). On the VM: `gpu_parity` on cuda before
the runs (the CL4.2 guard; minutes).

## VM runs
At the author's go, after CP4.2 (`tmux ls` shows no CP4.2 session), from a worktree of this
branch (`/next-task` step 6). D4's model, n = 65, s = 32, padding p = 0 (as CL4.2's
baseline, so the two problems compare like for like; Q1, signed off 2026-12-10), 500 epochs
of Adam at batch 20, seeds 42, 43, 44, one run per GPU (D8). As run (the author, 2026-12-10):
only GPU 1 is free (GPU 0 runs CP4.2's LS-GN), so the three seeds run on GPU 1 one after
another, after CP4.2's TR-GN run ends.

Expected time, from CL4.2's s = 32 Poisson runs (same model, grid and data shapes:
5,773–5,892 s, 11.3–11.5 s per epoch on one A100): about 1.6 h per seed, so about 4.8 h
wall and 4.8 GPU-h with the three seeds in sequence on GPU 1 (the plan's two queues would
have taken about 3.3 h). On the Mac the Laplace and Poisson
epochs cost the same within the noise (CL5.1d: 900–940 s and 1,030 s on a busy Mac), so the
Laplace data add nothing. Plus `predict_poisson3d` (seconds per run) and the parity tests
(minutes).

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cl5-1e origin/laplace3d/cl5-1e
cd ~/sciml-rs-wt/cl5-1e
# As queued by the orchestrator (2026-12-10): tmux cl5-1e, script ~/sciml-rs/logs/q/cl5-1e.sh,
# the seeds 42, 43, 44 in sequence on GPU 1; logs cl5-1e-{queue,parity,g1,predict}.log.
# The two-queue form below is the plan as written.
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
ls -l datasets/poisson/laplace3d_n65_K32_{train,test}.{npz,json}   # all four must exist
source ~/sciml-gpu.sh
export CARGO_TARGET_DIR=~/sciml-rs-target/cl5-1e   # one build directory per task
F="--release --no-default-features --features cuda"

# 1. cuda parity first (flex too, the reference); stop here unless it prints PARITY OK
set -o pipefail
cargo test $F,flex --test gpu_parity 2>&1 | tee ~/sciml-rs/logs/cl5-1e-parity.log && echo PARITY OK

# 2. Build once, then one queue per GPU
cargo build $F --example train_poisson3d --example predict_poisson3d
T=$CARGO_TARGET_DIR/release/examples
tmux new -d -s cl5-1e-g0 "source ~/sciml-gpu.sh; export CUDA_VISIBLE_DEVICES=0 PROBLEM=laplace; for s in 42 43; do $T/train_poisson3d 0 65 32 \$s; done 2>&1 | tee ~/sciml-rs/logs/cl5-1e-g0.log"
sleep 120
tmux new -d -s cl5-1e-g1 "source ~/sciml-gpu.sh; export CUDA_VISIBLE_DEVICES=1 PROBLEM=laplace; $T/train_poisson3d 0 65 32 44 2>&1 | tee ~/sciml-rs/logs/cl5-1e-g1.log"

# 3. After both queues: every run directory distinct, then evaluate each
#    (from the worktree, so cubek.toml applies; predict finds the problem in data_cfg.json)
grep -h "run written to" ~/sciml-rs/logs/cl5-1e-g*.log | sort | uniq -d   # must print nothing
for d in runs/laplace3d_*; do $T/predict_poisson3d $d; done 2>&1 | tee ~/sciml-rs/logs/cl5-1e-predict.log
```

Check before step 2: each log's first lines say `problem: laplace` and name
`laplace3d_n65_K32_train.npz`. Run names: `laplace3d_fno_n65_s32_p0[_seed{seed}]`. An
interrupted run: `$T/train_poisson3d --resume runs/<dir>` (`PROBLEM` not needed: the run's
data config names its files). Do not `--resume` a run whose 500 epochs are done (it panics
saving the weights again; CL5.1d's follow-up). Afterwards copy the run directories to
`~/sciml-rs/runs/` and remove the worktree (`/next-task` step 1).

What it decides: L5's baseline (errors 2–5 over seeds) and whether the Laplace boundary error
asks for the hard-constraint ablation.

## Results to report
`results/cl5-1e.md`: CL4.2's table for Laplace (per seed and mean [min–max]: error 2, error
3 mean / max, error 4 mean / max, error 5 relative RMS and max ratio, worst sample, ln e4 vs
ln ‖u‖), the cost table, and CL4.2's s = 32 Poisson row beside it. The boundary verdict
compares error 5, relative to ‖g‖ on ∂Ω, with error 4, relative to ‖u‖ in Ω: report the ratio
and say so (CL5.1d's note); the two problems' error 5 measure different things and are not
compared.

## Constraints and risks
- Constraint 1: no code changes, so no 2D output can change.
- D8: one run per GPU; the CP4.2 runs first (the author's order); the three seeds share GPU 1
  in sequence.
- The n = 65 Laplace files: 4.39 GB + 879 MB, copied by the orchestrator (CL5.1c); a missing
  file fails the `ls` before step 1.
- The boundary verdict's meaning for Laplace (above).

## Pending runs
None. Queued 2026-12-10 by the orchestrator in tmux `cl5-1e` (`~/sciml-rs/logs/q/cl5-1e.sh`);
run 2026-12-11 10:10–16:04 GMT, the three seeds in sequence on GPU 0 (free once CP4.2's
LS-GN run was stopped), not GPU 1; `predict_poisson3d` on each. Logs
`cl5-1e-{queue,parity,g0,predict}.log`; runs and logs copied to the Mac's
`runs/3d_laplace_baseline/`. Results `results/cl5-1e.md`.

## Open questions
1. Padding p = 0, as CL4.2's baseline (like for like, and its timings), rather than
   `train_poisson3d`'s default p = 4 (CL5.1d's short run)? Recommendation: p = 0.
   **Signed off 2026-12-10: p = 0, as recommended.**
2. (2026-12-11, from the results) Error 2 and error 5 dominate error 4 at s = 32, almost
   all of it the transfer's (a perfect learner gives error 5 RMS 3.20e-2, the runs 3.29e-2),
   so L5's rule "s = 64 only if error 2 or error 5 dominates error 4" applies. Run CL5.1f,
   the same three seeds at s = 64 (about 8.9 h each from CL4.2's s = 64 Poisson runs,
   about 27 GPU-h), and read the hard-constraint verdict there? Recommendation: yes.
   **The author, 2026-12-11: deferred until after the supervisors' meeting (2026-12-14);
   CL5.1f stays proposed, not run.**
