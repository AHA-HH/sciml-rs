#!/usr/bin/env bash
# optimisers CO1.4: the Gauss-Newton timing probe (docs/optimisers/tasks/CO1.4.md). G0 at
# D12's full batch, seed 42, on GPU 1: up to 5 steps, the first with the kernel compilation,
# the others warm. It stops at the first of: 5 steps (EPOCHS=5); the step that ends at or over
# 2,400 s of training (TIME_BUDGET_S); 50 min of wall time (RUN_LIMIT, a kill: the finished
# steps are kept). On the VM, in tmux:
#   tmux new -d -s co14-timing "bash <this file> 2>&1 | tee -a ~/sciml-rs/logs/co1-4-timing.log"
# Safe to rerun: it reuses the worktree, and a probe done at this commit is skipped. Stops
# before building if GPU 1 is busy or the Darcy data is missing. Exit 0 if at least two steps
# finished (a warm one), else 1.
set -euo pipefail
GPU=1
SPEC=g0:42:2400:5
WT=$HOME/sciml-rs-wt/co1-4

busy=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
[ -z "$busy" ] || { echo "GPU $GPU is busy: $busy" >&2; exit 1; }

git -C "$HOME/sciml-rs" fetch origin optimisers/co1-4:refs/remotes/origin/optimisers/co1-4
[ -d "$WT" ] || git -C "$HOME/sciml-rs" worktree add --detach "$WT" origin/optimisers/co1-4
git -C "$WT" checkout --detach origin/optimisers/co1-4
cd "$WT"
find "$HOME/sciml-rs/datasets" -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -sfn {} datasets/ \;
ls -lL datasets/piececonst_r421_N1024_smooth{1,2}.mat

set +eu # the Spack setup is not written for -eu
source "$HOME/sciml-gpu.sh"
set -eu
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/co1-4
export LOGDIR=$HOME/sciml-rs/logs/co1-4/timing-$(git rev-parse --short HEAD)
GPU=$GPU RUN_LIMIT=50m bash docs/optimisers/co1_4_runs.sh "$SPEC"

echo "RESULT $(grep -E "^(done|FAILED) $SPEC " "$LOGDIR/progress.txt" | tail -1)"
tail -20 "$LOGDIR/${SPEC//:/_}.log"
# a killed run does not print its directory: the newest one is this run's
dir=$(ls -td runs/darcy_fno_gn_* | head -1)
echo "run directory $WT/$dir"
cat "$dir/gn_steps.csv"
awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) c[$i] = i; next }
  { f = $c["forward_passes"]; b = $c["backward_passes"]; t = $c["wall_time_s"]; n++
    printf "step %d: %.1f s, %d CG iterations (%s), %d forward + %d backward passes, %.2f s per pass\n",
      $c["step"], t, $c["cg_iterations"], $c["cg_stop"], f, b, t / (f + b) }
  END { exit n < 2 }' "$dir/gn_steps.csv"
