#!/usr/bin/env bash
# Library CM1.8d (docs/operators/tasks/CM1.8d.md): the peak memory per process of CM1.8b's two
# arms in both libraries, one seed (42), on one otherwise idle GPU, in turn:
#   crate_a_warm, crate_b_warm   2 epochs each: they fill Burn's autotune cache (cold in a new
#                                worktree), so its scratch memory stays out of the measured runs
#   crate_a, crate_b             train_poisson, 30 epochs
#   ref_a, ref_b                 neuraloperator 2.0.0, train_poisson.py, 100 epochs (up to 1 s each)
# About 15 min, plus about 10 min of build and environment on a first run.
#   git -C ~/sciml-rs fetch origin && git -C ~/sciml-rs show origin/operators/cm1-8d:docs/operators/cm1_8d_runs.sh > /tmp/cm1_8d_runs.sh
#   tmux new -d -s cm1-8d "GPU=0 bash /tmp/cm1_8d_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/cm1-8d.log"
# GPU (0), EPOCHS (30) and REF_EPOCHS (100) override. Twice a second <case>.samples.csv gets: seconds since the
# start, the run's own MiB (nvidia-smi --query-compute-apps, by PID), the other compute processes
# on the GPU, the whole GPU's MiB. Idempotent: a case with a .row at the same epochs is skipped, an
# interrupted one starts again. Copy back: runs/2d_poisson_neuralop_memory/ of the worktree (without
# checkpoint.bin, *.bpk and *.npz) and ~/sciml-rs/logs/cm1-8d.log.
set -euo pipefail

GPU=${GPU:-0}
EPOCHS=${EPOCHS:-30}
REF_EPOCHS=${REF_EPOCHS:-100}
BRANCH=origin/operators/cm1-8d
WT=$HOME/sciml-rs-wt/cm1-8d
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/cm1-8d
export PATH=$HOME/.local/bin:$PATH # uv

for f in poisson_n129_K64_train.npz poisson_n129_K64_test.npz; do
  [ -f "$HOME/sciml-rs/datasets/poisson/$f" ] || { echo "error: no ~/sciml-rs/datasets/poisson/$f" >&2; exit 1; }
done
command -v uv > /dev/null || { echo "error: no uv" >&2; exit 1; }
apps() { nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits; }
device() { nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits; }
idle_or_exit() {
  local busy
  busy=$(apps)
  [ -z "$busy" ] || { echo "error: GPU $GPU is not idle (pid, MiB): $busy" >&2; exit 1; }
}
idle_or_exit # before the build, and again before each case

# this task's own worktree, at the pushed branch
git -C "$HOME/sciml-rs" fetch origin
if [ -d "$WT" ]; then
  git -C "$WT" checkout --detach "$BRANCH"
else
  git -C "$HOME/sciml-rs" worktree add --detach "$WT" "$BRANCH"
fi
cd "$WT" # cubek.toml (no TF32) is found from here
ln -sfn "$HOME/sciml-rs/datasets/poisson" datasets/poisson

set +eu # Spack's scripts are not written for it
source "$HOME/sciml-gpu.sh"
set -eu
: "${CUDA_PATH:?sciml-gpu.sh did not set it}"
cargo build --release --no-default-features --features cuda --example train_poisson --example poisson_parity
BIN=$CARGO_TARGET_DIR/release/examples
(cd tools/parity/train && uv sync --locked)
PY=$WT/tools/parity/train/.venv/bin/python # not `uv run`: $! must be the training process

OUT=runs/2d_poisson_neuralop_memory
DATA=$OUT/cm1-8_data.npz
mkdir -p "$OUT"
source docs/optimisers/train_vars.sh # TRAIN_UNSET: no training variable leaks in from the shell
train_unset_args "$WT"
# PCI order, so CUDA's device $GPU is nvidia-smi's
RUN_ENV=(env "${TRAIN_UNSET[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU")

echo "== $(date +%FT%T) GPU $GPU at $(git rev-parse HEAD)"
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader
if [ ! -f "$DATA" ]; then
  "${RUN_ENV[@]}" "$BIN/poisson_parity" export "$OUT/partial.npz"
  mv "$OUT/partial.npz" "$DATA"
fi

mib() { awk -F'[:,]' -v k="\"$2\"" 'index($1, k) { printf "%.0f", $2 / 1048576 }' "$1"; }

pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true' EXIT

# measure <case> <epochs> <command...>: runs the command alone on $GPU, sampling it until it ends
measure() {
  local c=$1 epochs=$2 idle start code=0 samples=$OUT/$1.samples.csv torch=, run
  shift 2
  if grep -qs "^$c,$epochs," "$OUT/$c.row"; then echo "== $c: done"; return; fi
  idle_or_exit
  idle=$(device)
  # what an earlier attempt of this script left in its own worktree
  rm -rf "${OUT:?}/$c" "$OUT/$c.row" runs/poisson_fno_*
  echo "== $(date +%FT%T) $c, $epochs epochs"
  echo "elapsed_s,own_mib,other_processes,device_mib" > "$samples"
  start=$SECONDS
  "${RUN_ENV[@]}" EPOCHS="$epochs" "$@" > "$OUT/$c.log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    { apps || true; } | awk -F', *' -v p="$pid" -v t=$((SECONDS - start)) -v d="$(device || true)" \
      '$1 == p { own += $2 } $1 != p && NF { other++ } END { printf "%d,%d,%d,%d\n", t, own, other, d }' >> "$samples"
    sleep 0.5
  done
  wait "$pid" || code=$?
  pid=
  [ "$code" -eq 0 ] || { tail -20 "$OUT/$c.log"; echo "error: $c exited $code" >&2; exit 1; }
  if [ ! -d "$OUT/$c" ]; then # the crate names its own directory
    run=$(ls -d runs/poisson_fno_*)
    echo "$run" > "$OUT/$c.dir"
    mv "$run" "$OUT/$c"
  else
    torch=$(mib "$OUT/$c/costs.json" max_memory_allocated_bytes),$(mib "$OUT/$c/costs.json" max_memory_reserved_bytes)
  fi
  awk -F, -v c="$c,$epochs" -v idle="$idle" -v torch="$torch" '
    NR == 1 { next }
    { n++; if ($2 > peak) { peak = $2; at = $1; k = 0 } if ($2 == peak) k++
      if ($3 > 0) others++; if ($4 > dev) dev = $4; end = $1 }
    END { if (!peak) exit 1
      printf "%s,%d,%d,%d,%d,%d,%d,%d,%s,%d\n", c, n, peak, at, k, idle, dev, others, torch, end }' \
    "$samples" > "$OUT/$c.tmp" ||
    { echo "error: $c: no sample saw its PID on GPU $GPU" >&2; exit 1; }
  mv "$OUT/$c.tmp" "$OUT/$c.row"
}

CRATE_B=(FNO_PRESET=neuralop OPTIMIZER=neuralop-adamw)
ARGS=(0 129 64 42) # padding, n, s, seed: CM1.8's
measure crate_a_warm 2 "$BIN/train_poisson" "${ARGS[@]}"
measure crate_b_warm 2 "${CRATE_B[@]}" "$BIN/train_poisson" "${ARGS[@]}"
measure crate_a "$EPOCHS" "$BIN/train_poisson" "${ARGS[@]}"
measure crate_b "$EPOCHS" "${CRATE_B[@]}" "$BIN/train_poisson" "${ARGS[@]}"
for arm in a b; do
  measure "ref_$arm" "$REF_EPOCHS" "$PY" tools/parity/train/train_poisson.py --arm "$arm" --seed 42 \
    --epochs "$REF_EPOCHS" --device cuda --data "$DATA" --out "$OUT/ref_$arm"
done

{
  echo "case,epochs,samples,peak_mib,peak_at_s,samples_at_peak,device_idle_mib,device_peak_mib,samples_with_others,torch_allocated_mib,torch_reserved_mib,elapsed_s"
  for c in crate_a_warm crate_b_warm crate_a crate_b ref_a ref_b; do cat "$OUT/$c.row"; done
} > "$OUT/summary.csv"
cat "$OUT/summary.csv"
echo "== done; copy back $WT/$OUT (without checkpoint.bin, *.bpk, *.npz)"
echo "EXIT 0"
