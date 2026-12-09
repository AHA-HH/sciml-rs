#!/usr/bin/env bash
# Replication CP4.1: the Navier-Stokes probe. Each solver of navier_stokes_fno.py for a few
# steps (REF: epochs) on one GPU, with ~/petscml's interpreter (CP0.1), never in the Spack
# environment ~/sciml-gpu.sh activates. Run from a fresh login shell, in a worktree:
#   bash tools/petscml/vm_navier_stokes_probe.sh <MAT v5 file> <runs dir> 2>&1 | tee <log>
# The file: ns_V1e-3_N1200_T50.mat, MAT v5: the N5000 file's first 1,000 and last 200 samples
# (CP4.1's plan), fourier_3d.py's split.
# STEPS (5), EPOCHS (1), SEED (42), CHUNK (50), SOLVERS ("tr-gn ls-gn l-bfgs ref") override.
# SET ("KEY=VALUE ...", none) overrides pasc.py's PETSc options.
# Exit 0: every solver finished; 1: at least one failed (the others still ran).
set -uo pipefail

if [ -n "${SPACK_ENV:-}" ]; then
  echo "error: Spack environment $SPACK_ENV is active (~/sciml-gpu.sh); use a fresh shell" >&2
  exit 1
fi
unset LD_LIBRARY_PATH PYTHONPATH
DATA=${1:?usage: vm_navier_stokes_probe.sh <MAT v5 file> <runs dir>}
RUNS=${2:?usage: vm_navier_stokes_probe.sh <MAT v5 file> <runs dir>}
[ -f "$DATA" ] || { echo "error: no $DATA" >&2; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PETSCML_ROOT:-$HOME/petscml}/.pixi/envs/default/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

git -C "$HERE" rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
sets=()
read -ra kvs <<< "${SET:-}"  # split on spaces, no globbing
for kv in ${kvs[@]+"${kvs[@]}"}; do sets+=(--set "$kv"); done
status=0
GPU_ID=${CUDA_VISIBLE_DEVICES%%,*}
for solver in ${SOLVERS:-tr-gn ls-gn l-bfgs ref}; do
  echo "== $solver seed ${SEED:-42}"
  solver_sets=("${sets[@]+"${sets[@]}"}")
  [ "$solver" = ref ] && solver_sets=()  # --set is for the full-batch solvers
  # the device's whole use (torch, JAX's Optax buffers, PETSc's vectors), every 0.5 s
  samples=$(mktemp)
  nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$samples" &
  sampler=$!
  if ! "$PY" "$HERE/navier_stokes_fno.py" --solver "$solver" \
    --steps "${STEPS:-5}" --epochs "${EPOCHS:-1}" --seed "${SEED:-42}" --chunk "${CHUNK:-50}" \
    ${solver_sets[@]+"${solver_sets[@]}"} --data "$DATA" --runs "$RUNS"; then
    echo "FAILED $solver"
    status=1
  fi
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  echo "peak device memory (nvidia-smi, GPU $GPU_ID): $(sort -n "$samples" | tail -1) MiB"
  rm -f "$samples"
done
echo "EXIT $status"
exit $status
