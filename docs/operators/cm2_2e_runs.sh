#!/usr/bin/env bash
# Library CM2.2e (docs/operators/tasks/CM2.2e.md, "VM runs"): the UNO's benchmark run beside the
# FNO, both at the Phase 5 baseline (2D Poisson, n = 129, s = 64, p = 0, seed 42, 500 epochs,
# N = 1,000 / 200, Adam and the cosine), one after the other on one GPU, then predict_poisson on
# each. About 15 min for the FNO and 30-60 min for the UNO (estimate), plus the build.
#   tmux new -d -s cm2-2e "bash ~/sciml-rs-wt/cm2-2e/docs/operators/cm2_2e_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/cm2-2e.log"
# (on a first run the worktree does not exist yet: run the script from a copy, e.g.
#  git -C ~/sciml-rs fetch origin && git -C ~/sciml-rs show origin/operators/cm2-2e:docs/operators/cm2_2e_runs.sh > /tmp/cm2_2e_runs.sh)
# GPU (0) and ARMS ("fno uno") override. Idempotent: an arm whose run has errors.json is skipped;
# an arm whose last run stopped after a checkpoint is resumed (--resume); one that stopped before
# its first checkpoint (epoch 25) is left as it is and trained again.
# Copy back: runs/2d_poisson_uno_benchmark/ of the worktree (the two run directories, without
# checkpoint.bin, and the logs) to the Mac's runs/2d_poisson_uno_benchmark/.
set -euo pipefail

GPU=${GPU:-0}
ARMS=${ARMS:-fno uno}
BRANCH=origin/operators/cm2-2e
WT=$HOME/sciml-rs-wt/cm2-2e
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/cm2-2e
ARGS=(0 129 64 42) # padding, n, s, seed: the Phase 5 baseline

for f in poisson_n129_K64_train.npz poisson_n129_K64_test.npz; do
  [ -f "$HOME/sciml-rs/datasets/poisson/$f" ] || { echo "error: no ~/sciml-rs/datasets/poisson/$f" >&2; exit 1; }
done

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
FEATURES=(--release --no-default-features --features cuda)
cargo build "${FEATURES[@]}" --example train_poisson --example predict_poisson
BIN=$CARGO_TARGET_DIR/release/examples

used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { echo "error: GPU $GPU already has $used MiB in use" >&2; exit 1; }
git rev-parse HEAD
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader

OUT=runs/2d_poisson_uno_benchmark
mkdir -p "$OUT"
source docs/optimisers/train_vars.sh # TRAIN_UNSET: no training variable leaks in from the shell
train_unset_args "$WT"
# PCI order, so CUDA's device $GPU is nvidia-smi's
RUN_ENV=(env "${TRAIN_UNSET[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU")

# newest <arm>: the arm's newest run directory under runs/ or $OUT, or nothing
newest() {
  local d best=
  for d in runs/poisson_"$1"_n129_s64_* "$OUT"/poisson_"$1"_n129_s64_*; do
    [ -d "$d" ] || continue
    if [ -z "$best" ] || [ "$d" -nt "$best" ]; then best=$d; fi
  done
  printf '%s' "$best"
}

for arm in $ARMS; do
  case $arm in fno | uno) ;; *) echo "error: unknown arm $arm (fno, uno)" >&2; exit 1 ;; esac
  run=$(newest "$arm")
  if [ -n "$run" ] && [ -f "$run/errors.json" ]; then
    echo "== $arm: done ($run)"
    continue
  fi
  if [ -n "$run" ] && [ ! -f "$run/model_weights.bpk" ] && [ -f "$run/checkpoint.bin" ]; then
    echo "== $arm: resume $run"
    "${RUN_ENV[@]}" "$BIN/train_poisson" --resume "$run"
  elif [ -z "$run" ] || [ ! -f "$run/model_weights.bpk" ]; then
    echo "== $arm: train ${ARGS[*]}"
    "${RUN_ENV[@]}" MODEL="$arm" "$BIN/train_poisson" "${ARGS[@]}"
    run=$(newest "$arm")
  fi
  [ -f "$run/model_weights.bpk" ] || { echo "error: $arm: no weights in $run" >&2; exit 1; }
  case $run in "$OUT"/*) ;; *) mv "$run" "$OUT/" && run=$OUT/$(basename "$run") ;; esac
  echo "== $arm: predict_poisson $run"
  "${RUN_ENV[@]}" "$BIN/predict_poisson" "$run" 2>&1 | tee "$OUT/predict_$arm.log"
done
echo "== done; copy back $WT/$OUT (without checkpoint.bin)"
