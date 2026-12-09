#!/usr/bin/env bash
# Replication CP0.2: the timing probe. Each solver of burgers_fno.py for a few steps (REF:
# epochs) on one GPU, with ~/petscml's interpreter (CP0.1), never in the Spack environment
# ~/sciml-gpu.sh activates. Run from a fresh login shell, in the repository or a worktree:
#   bash tools/petscml/vm_burgers_probe.sh <burgers_data_R10.mat> <runs dir> 2>&1 | tee <log>
# STEPS (10), EPOCHS (2), SEED (42), SEEDS ("$SEED"),
# SOLVERS ("tr-gn ls-gn l-bfgs ref"), INIT (haiku) override;
# CP1.1's full runs are this script with the caps of D5 (docs/replication/tasks/CP1.1.md), and
# CP1.3's with INIT=he (docs/replication/tasks/CP1.3.md), CP2.1's with SEEDS="42 43 44"
# (docs/replication/tasks/CP2.1.md): every solver at each seed, seed by seed.
# CP1.4's LS-H (exact Hessian) is SOLVERS=ls-h (docs/replication/tasks/CP1.4.md).
# CP2.7's TR-H (exact Hessian) is SOLVERS=tr-h (docs/replication/tasks/CP2.7.md).
# SET ("KEY=VALUE ...", none) overrides pasc.py's PETSc options (CP2.2's ablations).
# FC2_SCALE (1) scales fc2's initial kernel and bias (CP2.5's zero-output start).
# START (none: a full-batch solver starts from REF's ref-epoch<K>.npz) and SAVE_EPOCHS
# ("K ...", none: REF saves after those epochs) are CP1.2's hybrid.
# Exit 0: every solver finished; 1: at least one failed (the others still ran).
set -uo pipefail

if [ -n "${SPACK_ENV:-}" ]; then
  echo "error: Spack environment $SPACK_ENV is active (~/sciml-gpu.sh); use a fresh shell" >&2
  exit 1
fi
unset LD_LIBRARY_PATH PYTHONPATH
DATA=${1:?usage: vm_burgers_probe.sh <burgers_data_R10.mat> <runs dir>}
RUNS=${2:?usage: vm_burgers_probe.sh <burgers_data_R10.mat> <runs dir>}
[ -f "$DATA" ] || { echo "error: no $DATA (never downloaded here)" >&2; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PETSCML_ROOT:-$HOME/petscml}/.pixi/envs/default/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

git -C "$HERE" rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
sets=()
read -ra kvs <<< "${SET:-}"  # split on spaces, no globbing
for kv in ${kvs[@]+"${kvs[@]}"}; do sets+=(--set "$kv"); done
[ -n "${START:-}" ] && sets+=(--start "$START")
read -ra saves <<< "${SAVE_EPOCHS:-}"
[ ${#saves[@]} -gt 0 ] && sets+=(--save-epochs "${saves[@]}")
status=0
for seed in ${SEEDS:-${SEED:-42}}; do
  for solver in ${SOLVERS:-tr-gn ls-gn l-bfgs ref}; do
    echo "== $solver seed $seed"
    if ! "$PY" "$HERE/burgers_fno.py" --solver "$solver" --steps "${STEPS:-10}" \
      --epochs "${EPOCHS:-2}" --seed "$seed" --init "${INIT:-haiku}" \
      --fc2-scale "${FC2_SCALE:-1}" ${sets[@]+"${sets[@]}"} \
      --data "$DATA" --runs "$RUNS"; then
      echo "FAILED $solver seed $seed"
      status=1
    fi
  done
done
echo "EXIT $status"
exit $status
