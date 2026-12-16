#!/usr/bin/env bash
# optimisers CO1.4: the Darcy 2 x 2 (docs/optimisers/tasks/CO1.4.md).
# CO1.3's docs/optimisers/co1_3_runs.sh adapted to train_darcy (its setting: s = 85, padded
# to 94, modes 12 x 12, width 32, LpLoss on the Adam path; no RECIPE). Runs the given run
# specs one after another on one GPU:
#   a1:<seed>[:<epochs>]        AdamW, weight decay 1e-4 (D11)
#   a0:<seed>[:<epochs>]        AdamW, weight decay 0
#   g1:<seed>:<budget_s>        Gauss-Newton (D12), full batch, mu = 1e-4
#   g0:<seed>:<budget_s>        Gauss-Newton, full batch, mu = 0
#   g0b200:<seed>:<budget_s>    Gauss-Newton, batch 200, mu = 0 (G0-200)
#   g1b200:<seed>:<budget_s>    Gauss-Newton, batch 200, mu = 1e-4 (G1 if the full batch does
#                               not fit: the author's fallback, a departure from D12)
# The A cells run 500 epochs unless <epochs> is given (a multiple of 5). Gauss-Newton runs
# stop at the budget; EPOCHS is set far above what any budget reaches, since a run also
# stops at EPOCHS. A fourth field, <cell>:<seed>:<budget_s>:<epochs>, sets it (the timing
# probe: one epoch is one full-batch step). RUN_LIMIT (a `timeout` duration, unset for the
# cells) kills a run at that wall time; its finished steps stay in gn_steps.csv.
#
# From the run's worktree, inside tmux, with the Spack environment and CARGO_TARGET_DIR
# set in the same command (a running tmux server does not pass the client's environment):
#   tmux new -d -s co14-g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co1-4; \
#     cd ~/sciml-rs-wt/co1-4; GPU=0 bash docs/optimisers/co1_4_runs.sh a1:42 a0:42"
# GPU picks the device (default 0); it is also the device nvidia-smi samples.
#
# The script builds train_darcy, then runs a copy of it in $LOGDIR/bin-<commit>/, so
# another worktree building into the same CARGO_TARGET_DIR cannot swap the binary between
# specs. Every training variable is cleared before each run (train_vars.sh), so nothing in
# the environment changes a cell. Run directories never collide (CO0.4).
#
# Each run's peak GPU memory (its own process, sampled every second) replaces "unavailable"
# in its costs.json; the whole device's peak is logged beside it. Logs go to
# ~/sciml-rs/logs/co1-4/; progress.txt there gets one line per run, "done <spec> <run dir>
# <s>s peak <MiB> MiB (device <MiB> MiB)". A spec already marked done is skipped, so
# rerunning resumes; a failed run is logged and the list carries on.

set -u
GPU=${GPU:-0}
: "${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR as in the plan setup}"
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel) || exit 1
# every training variable, cleared before each run (CO1.7)
. "$REPO/docs/optimisers/train_vars.sh"
train_unset_args "$REPO"
LOGDIR=${LOGDIR:-$HOME/sciml-rs/logs/co1-4}
PROGRESS=$LOGDIR/progress.txt
mkdir -p "$LOGDIR"
touch "$PROGRESS"
cd "$REPO" || exit 1

cargo build --release --no-default-features --features cuda --example train_darcy || exit 1
BINDIR=$LOGDIR/bin-$(git rev-parse --short HEAD)
mkdir -p "$BINDIR"
# two instances start together (one per GPU) and the first may already run the copy:
# overwriting a running binary fails ("Text file busy"), so copy only when it differs, to a
# temporary name, and rename it into place (the running process keeps the old inode)
src=$CARGO_TARGET_DIR/release/examples/train_darcy
if ! cmp -s "$src" "$BINDIR/train_darcy"; then
  cp "$src" "$BINDIR/train_darcy.tmp.$$" && mv -f "$BINDIR/train_darcy.tmp.$$" "$BINDIR/train_darcy" || exit 1
fi
BIN=$BINDIR/train_darcy
echo "commit $(git rev-parse HEAD), GPU $GPU, started $(date -Is): $*" >> "$PROGRESS"

for spec in "$@"; do
  if grep -qF "done $spec " "$PROGRESS"; then
    echo "skip $spec (done)"
    continue
  fi
  IFS=: read -r cell seed a extra <<< "$spec"
  case $cell in
    a1|a0)
      [ -n "$seed" ] && [ -z "$extra" ] || { echo "FAILED $spec: $cell takes <seed>[:<epochs>]" | tee -a "$PROGRESS"; continue; }
      case $cell in a1) wd=1e-4 ;; a0) wd=0 ;; esac
      vars=(OPTIMIZER=adamw WEIGHT_DECAY=$wd ${a:+EPOCHS=$a}) ;;
    g1|g0|g0b200|g1b200)
      [ -n "$seed" ] && [ -n "$a" ] || { echo "FAILED $spec: $cell takes <seed>:<budget_s>[:<epochs>]" | tee -a "$PROGRESS"; continue; }
      case $cell in g1*) mu=1e-4 ;; *) mu=0 ;; esac
      vars=(OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=$mu TIME_BUDGET_S="$a" EPOCHS="${extra:-100000}")
      case $cell in *b200) vars+=(GN_BATCH_SIZE=200) ;; esac ;;
    *) echo "FAILED $spec: unknown cell" | tee -a "$PROGRESS"; continue ;;
  esac
  log=$LOGDIR/${spec//:/_}.log
  mem=$LOGDIR/${spec//:/_}.mem
  echo "start $spec $(date -Is)"

  nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -l 1 > "$mem" &
  smi=$!
  nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$mem.device" &
  smi_device=$!
  start=$(date +%s)
  # PCI order, so CUDA's device $GPU is the one nvidia-smi -i $GPU samples
  # sh writes its pid and becomes the run (exec), so the samples can be filtered to it
  env "${TRAIN_UNSET[@]}" SEED="$seed" "${vars[@]}" \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
    ${RUN_LIMIT:+timeout "$RUN_LIMIT"} sh -c 'echo $$ > "$1"; exec "$2"' sh "$mem.pid" "$BIN" > "$log" 2>&1
  status=$?
  kill "$smi" "$smi_device" 2>/dev/null
  wait "$smi" "$smi_device" 2>/dev/null
  secs=$(( $(date +%s) - start ))

  peak=$(awk -F', *' -v pid="$(cat "$mem.pid")" '$1 == pid { print $2 }' "$mem" | sort -n | tail -1)
  device="(device $(sort -n "$mem.device" | tail -1) MiB)"
  dir=$(sed -n 's/^run written to //p' "$log")
  if [ "$status" -ne 0 ] || [ -z "$dir" ]; then
    # out of memory: the log says so (the peak can sit below the device's 81,920 MiB, as
    # the allocator asks for large pages); exit 124: RUN_LIMIT
    echo "FAILED $spec exit $status after ${secs}s peak ${peak:-?} MiB $device, see $log" | tee -a "$PROGRESS"
    continue
  fi
  if [ -n "$peak" ]; then
    sed -i "s/\"peak_gpu_memory\": \"unavailable\"/\"peak_gpu_memory\": \"$peak MiB\"/" \
      "$dir/costs.json"
  fi
  echo "done $spec $dir ${secs}s peak ${peak:-?} MiB $device" | tee -a "$PROGRESS"
done
echo "finished $(date -Is)" >> "$PROGRESS"
grep "^FAILED" "$PROGRESS" || echo "no failures"
