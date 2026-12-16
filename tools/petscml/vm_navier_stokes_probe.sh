#!/usr/bin/env bash
# Replication CP4.1: the Navier-Stokes probe. Each solver of navier_stokes_fno.py for a few
# steps (REF: epochs) through vm_env.sh (~/petscml's interpreter, one GPU), with the device's
# peak memory. Run from a fresh login shell, in a worktree:
#   bash tools/petscml/vm_navier_stokes_probe.sh <MAT v5 file> <runs dir> [driver args] \
#     2>&1 | tee <log>
# The file: ns_V1e-3_N1200_T50.mat, MAT v5: the N5000 file's first 1,000 and last 200 samples
# (CP4.1's plan), fourier_3d.py's split.
# STEPS (5), EPOCHS (1), SEED (42), CHUNK (50), SOLVERS ("tr-gn ls-gn l-bfgs ref") override;
# any further arguments (`--set KEY=VALUE`, ...) go to the full-batch solvers, not REF.
# Exit 0: every solver finished; 1: at least one failed (the others still ran).
set -uo pipefail
usage='usage: vm_navier_stokes_probe.sh <MAT v5 file> <runs dir> [driver args]'
DATA=${1:?$usage}
RUNS=${2:?$usage}
shift 2
source "$(dirname "$0")/vm_env.sh"
need "$DATA"
header
GPU_ID=${CUDA_VISIBLE_DEVICES%%,*}
for solver in ${SOLVERS:-tr-gn ls-gn l-bfgs ref}; do
  echo "== $solver seed ${SEED:-42}"
  extra=("$@")
  [ "$solver" = ref ] && extra=()  # --set is for the full-batch solvers
  if [ -z "${DRY_RUN:-}" ]; then
    # the device's whole use (torch, JAX's Optax buffers, PETSc's vectors), every 0.5 s
    samples=$(mktemp)
    nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$samples" &
    sampler=$!
  fi
  drive navier_stokes_fno.py --solver "$solver" --steps "${STEPS:-5}" --epochs "${EPOCHS:-1}" \
    --seed "${SEED:-42}" --chunk "${CHUNK:-50}" ${extra[@]+"${extra[@]}"} \
    --data "$DATA" --runs "$RUNS"
  if [ -z "${DRY_RUN:-}" ]; then
    kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
    echo "peak device memory (nvidia-smi, GPU $GPU_ID): $(sort -n "$samples" | tail -1) MiB"
    rm -f "$samples"
  fi
done
echo "EXIT $status"
exit $status
