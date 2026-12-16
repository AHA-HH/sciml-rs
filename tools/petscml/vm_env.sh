# Replication CP4.5 (P1's gate, F3): what every VM queue shares, sourced by them (not run):
# ~/petscml's interpreter (CP0.1), never in the Spack environment ~/sciml-gpu.sh activates, one
# GPU (CUDA_VISIBLE_DEVICES, default 0), and `drive`, one driver run.
#   DRY_RUN=1 bash tools/petscml/<queue>.sh ...   # prints each driver command, runs none
# After sourcing: HERE (this folder), PY, status (0, or 1 once a run failed).

if [ -n "${SPACK_ENV:-}" ]; then
  echo "error: Spack environment $SPACK_ENV is active (~/sciml-gpu.sh); use a fresh shell" >&2
  exit 1
fi
unset LD_LIBRARY_PATH PYTHONPATH
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PETSCML_ROOT:-$HOME/petscml}/.pixi/envs/default/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
status=0

# need <file>: stop unless it exists (a dataset never downloaded here, a missing start)
need() {
  [ -f "$1" ] || { echo "error: no $1" >&2; exit 1; }
}

# header: the commit and the GPU, at the top of the log
header() {
  git -C "$HERE" rev-parse HEAD
  [ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
}

# drive <driver.py> <arguments...>: one run; "FAILED <driver> <arguments>" and status 1 if it fails
drive() {
  local driver=$1
  shift
  if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN $driver $*"
    return 0
  fi
  "$PY" "$HERE/$driver" "$@" || {
    echo "FAILED $driver $*"
    status=1
  }
}
