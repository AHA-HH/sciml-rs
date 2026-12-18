#!/usr/bin/env bash
# Replication CP4.4: the memory probe of our Gauss-Newton step on Navier-Stokes (D7). For each
# batch size, ascending, train_navier_stokes with OPTIMIZER=gauss-newton on the 1,000 / 200
# split, stopped after STEPS steps or LIMIT seconds: the process's peak memory
# (nvidia-smi --query-compute-apps, every 0.5 s) and each step's time, CG iterations and passes.
# It stops at the first size that fails or takes no step within LIMIT.
#   tmux new -d -s cp4-4 "bash cp4_4_probe.sh 2>&1 | tee ~/sciml-rs/logs/cp4-4-probe.log"
# GPU (1), BATCHES, STEPS (3), LIMIT (600) override. Run again, it skips the sizes already in
# summary.csv. Exit 0 also when a size runs out of memory: that is the answer, not an error.
set -euo pipefail

GPU=${GPU:-1}
BATCHES=${BATCHES:-10 20 40 50 100 125 200}
STEPS=${STEPS:-3}
LIMIT=${LIMIT:-600}
BRANCH=origin/replication/cp4-4
WT=$HOME/sciml-rs-wt/cp4-4
DATA=ns_V1e-3_N1200_T50.mat
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/cp4-4

[ -f "$HOME/sciml-rs/datasets/$DATA" ] || { echo "error: no ~/sciml-rs/datasets/$DATA" >&2; exit 1; }

# this task's own worktree, at the pushed branch
git -C "$HOME/sciml-rs" fetch origin
if [ -d "$WT" ]; then
  git -C "$WT" checkout --detach "$BRANCH"
else
  git -C "$HOME/sciml-rs" worktree add --detach "$WT" "$BRANCH"
fi
cd "$WT" # cubek.toml (no TF32) is found from here
ln -sfn "$HOME/sciml-rs/datasets/$DATA" "datasets/$DATA"

set +eu # Spack's scripts are not written for it
source "$HOME/sciml-gpu.sh"
set -eu
: "${CUDA_PATH:?sciml-gpu.sh did not set it}"
cargo build --release --no-default-features --features cuda --example train_navier_stokes
BIN=$CARGO_TARGET_DIR/release/examples/train_navier_stokes

used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { echo "error: GPU $GPU already has $used MiB in use" >&2; exit 1; }
git rev-parse HEAD
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader

OUT=runs/2d_ns_gauss_newton_memory_probe
CSV=$OUT/summary.csv
mkdir -p "$OUT"
[ -f "$CSV" ] || echo "batch,status,peak_mib,steps,elapsed_s,run" > "$CSV"

source docs/optimisers/train_vars.sh # TRAIN_UNSET: no training variable leaks in from the shell
train_unset_args "$WT"
pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true' EXIT
latest() { ls -d runs/navier_stokes_fno_gn_* 2>/dev/null | tail -1 || true; }

# probe <batch>: one run; appends its line to summary.csv and sets `status`
probe() {
  local b=$1 log=$OUT/b$1.log before dir= peak=0 mib steps=0 start=$SECONDS code=0
  before=$(latest)
  # PCI order, so CUDA's device $GPU is nvidia-smi's
  env "${TRAIN_UNSET[@]}" OPTIMIZER=gauss-newton GN_BATCH_SIZE="$b" SEED=42 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" "$BIN" > "$log" 2>&1 &
  pid=$!
  status=failed # unless it is still running when stopped below
  while kill -0 "$pid" 2>/dev/null; do
    mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
      awk -F', *' -v p="$pid" '$1 == p && $2 + 0 > m { m = $2 + 0 } END { print m + 0 }' || true)
    [ "$mib" -le "$peak" ] || peak=$mib
    dir=$(latest)
    [ "$dir" != "$before" ] || dir=
    steps=0
    [ -z "$dir" ] || [ ! -f "$dir/gn_steps.csv" ] || steps=$(($(wc -l < "$dir/gn_steps.csv") - 1))
    if [ "$steps" -ge "$STEPS" ] || [ $((SECONDS - start)) -ge "$LIMIT" ]; then
      [ "$steps" -gt 0 ] && status=ok || status=no-step
      kill "$pid" 2>/dev/null || true
      break
    fi
    sleep 0.5
  done
  wait "$pid" || code=$?
  pid=
  echo "== batch $b: $status, peak $peak MiB, $steps steps, $((SECONDS - start)) s, exit $code"
  [ "$status" = ok ] || tail -15 "$log"
  [ "$steps" -eq 0 ] || cut -d, -f2,9,10,14,16,20-22 "$dir/gn_steps.csv"
  [ -z "$dir" ] || mv "$dir" "$OUT/"
  echo "$b,$status,$peak,$steps,$((SECONDS - start)),${dir##*/}" >> "$CSV"
}

for b in $BATCHES; do
  if line=$(grep "^$b," "$CSV"); then
    status=$(cut -d, -f2 <<< "$line")
    echo "== batch $b: already done ($line)"
  else
    probe "$b"
  fi
  [ "$status" = ok ] || break
done
echo "== summary"
cat "$CSV"
echo "EXIT 0"
