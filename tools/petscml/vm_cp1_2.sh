#!/usr/bin/env bash
# Replication CP1.2: the hybrid of Fig. 2 (docs/replication/tasks/CP1.2.md). REF from seed 42's
# `haiku` draw, saving its parameters after epochs 1, 10, 20 and 80; then each second-order
# solver from each of them at D5's caps, through vm_burgers_probe.sh. Run from a fresh login
# shell (env -i), in a worktree:
#   bash tools/petscml/vm_cp1_2.sh smoke|ref <burgers_data_R10.mat> <runs dir> 2>&1 | tee <log>
#   bash tools/petscml/vm_cp1_2.sh a|b|c <burgers_data_R10.mat> <runs dir> <REF run dir> ...
# smoke: REF 2 epochs saving 1 and 2, then 3 steps of each solver from its epoch 1; 3 min.
# ref: REF 80 epochs saving 1, 10, 20, 80; 3 min. a: TR-GN and L-BFGS from k = 1, 10, 20, 80
# (2.4 h); b: LS-GN (1.7 h); c: LS-H (2 h). Ends "ALL DONE"; exit 1 if any run failed.
set -uo pipefail
usage='usage: vm_cp1_2.sh smoke|ref <data> <runs dir> | a|b|c <data> <runs dir> <REF run dir>'
[ $# -ge 3 ] || { echo "$usage" >&2; exit 2; }
QUEUE=$1 DATA=$2 RUNS=$3
PROBE="$(cd "$(dirname "$0")" && pwd)/vm_burgers_probe.sh"
status=0

# ref <epochs> <K ...>: REF saving those epochs
ref() {
  local epochs=$1
  shift
  echo "=== ref epochs=$epochs save=[$*]"
  SOLVERS=ref EPOCHS=$epochs SAVE_EPOCHS="$*" bash "$PROBE" "$DATA" "$RUNS" || status=1
}

# hybrid <REF run dir> <solver> <steps> <K ...>: the solver from each saved epoch
hybrid() {
  local dir=$1 solver=$2 steps=$3
  shift 3
  for k in "$@"; do
    echo "=== $solver steps=$steps from $dir/ref-epoch$k.npz"
    [ -f "$dir/ref-epoch$k.npz" ] || { echo "FAILED: no $dir/ref-epoch$k.npz"; status=1; continue; }
    SOLVERS=$solver STEPS=$steps START="$dir/ref-epoch$k.npz" bash "$PROBE" "$DATA" "$RUNS" \
      || status=1
  done
}

case $QUEUE in
  smoke)
    ref 2 1 2
    [ $status -eq 0 ] || { echo "ALL DONE (status 1): REF failed, no hybrids"; exit 1; }
    dir=$(ls -dt "$RUNS"/burgers_petscml_ref_seed42_* | head -n 1)
    for solver in tr-gn ls-gn l-bfgs ls-h; do hybrid "$dir" $solver 3 1; done
    ;;
  ref)
    ref 80 1 10 20 80
    ;;
  a | b | c)
    [ $# -eq 4 ] || { echo "$usage" >&2; exit 2; }
    REF=$4
    case $QUEUE in
      a) hybrid "$REF" tr-gn 500 1 10 20 80; hybrid "$REF" l-bfgs 10000 1 10 20 80 ;;
      b) hybrid "$REF" ls-gn 500 1 10 20 80 ;;
      c) hybrid "$REF" ls-h 650 1 10 20 80 ;;
    esac
    ;;
  *)
    echo "error: queue $QUEUE is not smoke, ref, a, b or c" >&2
    exit 2
    ;;
esac
echo "ALL DONE (status $status)"
exit $status
