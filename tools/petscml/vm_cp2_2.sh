#!/usr/bin/env bash
# Replication CP2.2: the globalisation ablations (docs/replication/tasks/CP2.2.md), one factor
# at a time from pasc.py's setting, seed 42, f64, D5's caps. Through vm_env.sh; run from a fresh
# login shell (env -i), in a worktree:
#   bash tools/petscml/vm_cp2_2.sh smoke|a|b <burgers_data_R10.mat> <runs dir> 2>&1 | tee <log>
# smoke: TR-GN 5 steps as published, then with δ₀ 1e-6 (Cauchy trials); 5 steps of each other
#   override (PETSc's -options_left must report none unused); about 5 min.
# a: TR-GN as published (for δ), δ₀ 2, δ₀ 10, the cap 1e3; about 1.7 h.
# b: LS-GN ν₀ 0.1, 0.01; LS-H ν₀ 0.1, and as published from the `he` draw; L-BFGS history 5,
#    initial scaling scalar and none; about 2.3 h.
# Ends "ALL DONE"; exit 1 if any run failed (the others still ran).
set -uo pipefail
usage='usage: vm_cp2_2.sh smoke|a|b <burgers_data_R10.mat> <runs dir>'
[ $# -eq 3 ] || { echo "$usage" >&2; exit 2; }
QUEUE=$1 DATA=$2 RUNS=$3
source "$(dirname "$0")/vm_env.sh"
need "$DATA"
header

# run <solver> <steps> <init> [KEY=VALUE ...]: seed 42's draw from <init>, those overrides
run() {
  local solver=$1 steps=$2 init=$3 kv sets=()
  shift 3
  for kv in "$@"; do sets+=(--set "$kv"); done
  echo "=== $solver steps=$steps init=$init set=[$*]"
  drive burgers_fno.py --solver "$solver" --steps "$steps" --start "init:42:$init" \
    ${sets[@]+"${sets[@]}"} --data "$DATA" --runs "$RUNS"
}

case $QUEUE in
  smoke)
    run tr-gn 5 haiku
    run tr-gn 5 haiku snes_tr_delta0=1e-6
    run tr-gn 5 haiku snes_tr_deltaM=1000
    run ls-gn 5 haiku snes_ksp_ew_rtol0=0.1
    run l-bfgs 5 haiku tao_blmvm_mat_lmvm_hist_size=5 tao_blmvm_mat_lmvm_scale_type=none
    ;;
  a)
    run tr-gn 500 haiku
    run tr-gn 500 haiku snes_tr_delta0=2
    run tr-gn 500 haiku snes_tr_delta0=10
    run tr-gn 500 haiku snes_tr_deltaM=1000
    ;;
  b)
    run ls-gn 500 haiku snes_ksp_ew_rtol0=0.1
    run ls-gn 500 haiku snes_ksp_ew_rtol0=0.01
    run ls-h 650 haiku snes_ksp_ew_rtol0=0.1
    run ls-h 650 he
    run l-bfgs 10000 haiku tao_blmvm_mat_lmvm_hist_size=5
    run l-bfgs 10000 haiku tao_blmvm_mat_lmvm_scale_type=scalar
    run l-bfgs 10000 haiku tao_blmvm_mat_lmvm_scale_type=none
    ;;
  *)
    echo "error: queue $QUEUE is not smoke, a or b" >&2
    exit 2
    ;;
esac
echo "ALL DONE (status $status)"
exit $status
