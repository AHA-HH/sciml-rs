#!/usr/bin/env bash
# Replication CP2.3: the curvature near the initialisation (docs/replication/tasks/CP2.3.md).
# curvature.py with ~/petscml's interpreter (CP0.1), f64, k = 100 unless said, seed 42. Run
# from a fresh login shell (env -i), in a worktree, one GPU (CUDA_VISIBLE_DEVICES):
#   bash tools/petscml/vm_cp2_3.sh smoke|a|b|ref|scale <burgers_data_R10.mat> <out dir> \
#     [<REF run dir>] 2>&1 | tee <log>
# smoke: solver mode, TR-GN 2 steps, k = 20, from init:42; a few minutes. It fails if
#   iteration 0's ritz_diff_rel > 1e-8 (our products not PETScML's); compare its
#   solver_loss per iteration with CP2.1's seed-42 steps.csv by eye (unperturbed run).
# a: solver mode, TR-GN 8 steps from init:42 and init:42:he; about 1-2 h.
# b: solver mode, LS-GN 8 steps from the same points; about 1-2 h.
# ref <REF run dir>: file mode at CP1.2's ref-epoch<K>.npz in that run directory; under 1 h.
# scale: TR-GN and LS-GN from fc2 x 10 (H7's other test), CP1.1's 500 steps, through
#   vm_burgers_probe.sh into <out dir>; about 40 min.
# JSON lines go to <out dir>/cp2-3-<queue>[-<solver>-<point>].jsonl (appended).
# Ends "ALL DONE"; exit 1 if any run failed (the others still ran).
set -uo pipefail
usage='usage: vm_cp2_3.sh smoke|a|b|ref|scale <burgers_data_R10.mat> <out dir> [<REF run dir>]'
[ $# -ge 3 ] || { echo "$usage" >&2; exit 2; }
QUEUE=$1 DATA=$2 OUT=$3
if [ -n "${SPACK_ENV:-}" ]; then
  echo "error: Spack environment $SPACK_ENV is active (~/sciml-gpu.sh); use a fresh shell" >&2
  exit 1
fi
unset LD_LIBRARY_PATH PYTHONPATH
[ -f "$DATA" ] || { echo "error: no $DATA" >&2; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PETSCML_ROOT:-$HOME/petscml}/.pixi/envs/default/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$OUT"
git -C "$HERE" rev-parse HEAD
status=0

# measure <jsonl name> <curvature.py arguments...>
measure() {
  local name=$1
  shift
  echo "== $name: $*"
  "$PY" "$HERE/curvature.py" --data "$DATA" --out "$OUT/$name.jsonl" "$@" || {
    echo "FAILED $name"
    status=1
  }
}

# steps <solver>: solver mode from both starts, 8 steps
steps() {
  for point in init:42 init:42:he; do
    measure "cp2-3-$QUEUE-$1-${point//:/-}" --solver "$1" --steps 8 --points "$point"
  done
}

case $QUEUE in
  smoke) measure cp2-3-smoke --solver tr-gn --steps 2 --k 20 --points init:42 ;;
  a) steps tr-gn ;;
  b) steps ls-gn ;;
  ref)
    [ $# -eq 4 ] || { echo "$usage" >&2; exit 2; }
    files=("$4"/ref-epoch*.npz)
    [ -f "${files[0]}" ] || { echo "error: no ref-epoch*.npz in $4" >&2; exit 1; }
    measure cp2-3-ref --points init:42 "${files[@]}"
    ;;
  scale)
    FC2_SCALE=10 SOLVERS='tr-gn ls-gn' STEPS=500 bash "$HERE/vm_burgers_probe.sh" "$DATA" "$OUT" \
      || status=1
    ;;
  *)
    echo "error: queue $QUEUE is not smoke, a, b, ref or scale" >&2
    exit 2
    ;;
esac
echo "ALL DONE (status $status)"
exit $status
