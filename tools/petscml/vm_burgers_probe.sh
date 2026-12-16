#!/usr/bin/env bash
# Replication CP0.2: the timing probe. Each solver of burgers_fno.py for a few steps (REF:
# epochs), seed by seed, through vm_env.sh (~/petscml's interpreter, one GPU). Run from a fresh
# login shell, in the repository or a worktree:
#   bash tools/petscml/vm_burgers_probe.sh <burgers_data_R10.mat> <runs dir> [driver args] \
#     2>&1 | tee <log>
# STEPS (10), EPOCHS (2), SEED (42), SEEDS ("$SEED"), SOLVERS ("tr-gn ls-gn l-bfgs ref")
# override; any further arguments go to every run (`--start init:42:he`, `--set KEY=VALUE`, ...;
# burgers_fno.py --help). D5's caps (CP1.1) are STEPS=500 EPOCHS=500 (docs/replication/tasks/).
# Exit 0: every solver finished; 1: at least one failed (the others still ran).
set -uo pipefail
usage='usage: vm_burgers_probe.sh <burgers_data_R10.mat> <runs dir> [driver args]'
DATA=${1:?$usage}
RUNS=${2:?$usage}
shift 2
source "$(dirname "$0")/vm_env.sh"
need "$DATA"
header
for seed in ${SEEDS:-${SEED:-42}}; do
  for solver in ${SOLVERS:-tr-gn ls-gn l-bfgs ref}; do
    echo "== $solver seed $seed"
    drive burgers_fno.py --solver "$solver" --steps "${STEPS:-10}" --epochs "${EPOCHS:-2}" \
      --seed "$seed" "$@" --data "$DATA" --runs "$RUNS"
  done
done
echo "EXIT $status"
exit $status
