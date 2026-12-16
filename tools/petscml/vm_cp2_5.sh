#!/usr/bin/env bash
# Replication CP2.5: the zero-output start (docs/replication/tasks/CP2.5.md). TR-GN, LS-GN,
# L-BFGS and REF (the control) from `haiku` with fc2's kernel and bias times c, f64, D5's caps.
# Through vm_env.sh; run from a fresh login shell (env -i), in a worktree:
#   bash tools/petscml/vm_cp2_5.sh smoke|a|b|seeds <burgers_data_R10.mat> <runs dir> [<c>] \
#     2>&1 | tee <log>
# smoke: every solver 5 steps (REF 1 epoch) at c = 1e-4; a few minutes.
# a: seed 42 at c = 1e-1, 1e-2; b: seed 42 at c = 1e-3, 1e-4; about 2 h each.
# seeds <c>: seeds 43, 44 at that c (the second step); about 2 h.
# Ends "ALL DONE"; exit 1 if any run failed (the others still ran).
set -uo pipefail
usage='usage: vm_cp2_5.sh smoke|a|b|seeds <burgers_data_R10.mat> <runs dir> [<c>]'
[ $# -ge 3 ] || { echo "$usage" >&2; exit 2; }
QUEUE=$1 DATA=$2 RUNS=$3
source "$(dirname "$0")/vm_env.sh"
need "$DATA"
header

# scaled <c> <seeds> <solvers> <driver args>: each solver at each seed from `haiku` x c
scaled() {
  local c=$1 seeds=$2 solvers=$3 seed solver
  shift 3
  for seed in $seeds; do
    for solver in $solvers; do
      drive burgers_fno.py --solver "$solver" --seed "$seed" --start "init:$seed:haiku:$c" "$@" \
        --data "$DATA" --runs "$RUNS"
    done
  done
}

# run <c> <seeds> <gn steps> <l-bfgs steps> <ref epochs>
run() {
  local c=$1 seeds=$2 steps=$3 lbfgs=$4 epochs=$5
  echo "=== fc2 scale $c seeds $seeds steps $steps l-bfgs $lbfgs epochs $epochs"
  scaled "$c" "$seeds" 'tr-gn ls-gn' --steps "$steps"
  scaled "$c" "$seeds" l-bfgs --steps "$lbfgs"
  scaled "$c" "$seeds" ref --epochs "$epochs"
}

case $QUEUE in
  smoke) run 1e-4 42 5 5 1 ;;
  a) for c in 1e-1 1e-2; do run "$c" 42 500 10000 500; done ;;
  b) for c in 1e-3 1e-4; do run "$c" 42 500 10000 500; done ;;
  seeds)
    [ $# -eq 4 ] || { echo "$usage" >&2; exit 2; }
    run "$4" '43 44' 500 10000 500
    ;;
  *)
    echo "error: queue $QUEUE is not smoke, a, b or seeds" >&2
    exit 2
    ;;
esac
echo "ALL DONE (status $status)"
exit $status
