#!/usr/bin/env bash
# Replication CP2.5: the zero-output start (docs/replication/tasks/CP2.5.md). TR-GN, LS-GN,
# L-BFGS and REF (the control) from `haiku` with fc2's kernel and bias times c, f64, D5's caps,
# each through vm_burgers_probe.sh. Run from a fresh login shell (env -i), in a worktree:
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
PROBE="$(cd "$(dirname "$0")" && pwd)/vm_burgers_probe.sh"
status=0

# run <c> <seeds> <steps> <epochs>: the three second-order solvers at <steps>, REF at <epochs>
run() {
  local c=$1 seeds=$2 steps=$3 epochs=$4
  echo "=== fc2 scale $c seeds $seeds steps $steps epochs $epochs"
  FC2_SCALE=$c SEEDS=$seeds SOLVERS='tr-gn ls-gn' STEPS=$steps bash "$PROBE" "$DATA" "$RUNS" \
    || status=1
  FC2_SCALE=$c SEEDS=$seeds SOLVERS=l-bfgs STEPS=$((steps == 500 ? 10000 : steps)) \
    bash "$PROBE" "$DATA" "$RUNS" || status=1
  FC2_SCALE=$c SEEDS=$seeds SOLVERS=ref EPOCHS=$epochs bash "$PROBE" "$DATA" "$RUNS" || status=1
}

case $QUEUE in
  smoke) run 1e-4 42 5 1 ;;
  a) for c in 1e-1 1e-2; do run "$c" 42 500 500; done ;;
  b) for c in 1e-3 1e-4; do run "$c" 42 500 500; done ;;
  seeds)
    [ $# -eq 4 ] || { echo "$usage" >&2; exit 2; }
    run "$4" '43 44' 500 500
    ;;
  *)
    echo "error: queue $QUEUE is not smoke, a, b or seeds" >&2
    exit 2
    ;;
esac
echo "ALL DONE (status $status)"
exit $status
