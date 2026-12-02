#!/usr/bin/env bash
# optimisers CO0.1: the reference arms on Burn 0.23 (docs/optimisers/tasks/CO0.1.md); also
# CO2.2's, CO3.3's and CO4.1's runs.
# Runs the given run specs one after another on one GPU, stage 3, s = 64, p = 0, N = 1000:
#   lbfgs:<seed>:<history>:<max_iter>:<max_eval>:<budget_s>[:<mu>]  L-BFGS (optimisers
#                                 CO2.2's pilot): full batch, strong Wolfe, lr 1, mu <mu>
#                                 (default the literal, 0), stopped by the budget (EPOCHS
#                                 lifted as cap)
#   adam:<seed>[:<epochs>[:<wd>]] Adam (Phase 5 settings), 500 epochs or <epochs> (the long
#                                 budget), weight decay <wd> (default the literal, 1e-4)
#   gn:<seed>:<cap>:<budget_s>[:<mu>]  GN200-D at mu <mu> (default 0), CG cap <cap>,
#                                 stopped by the budget
#   soap:<seed>:<lr>:<f>:<budget_s>[:<epochs>[:<wd>]]  SOAP (optimisers CO3.3's pilot):
#                                 learning rate <lr>, refresh every <f> steps, decoupled
#                                 weight decay <wd> (default the literal, 1e-4), stopped by
#                                 the budget, first refresh's spectra logged; <epochs> sets
#                                 EPOCHS, so the cosine ends near the budget (the author,
#                                 2026-12-02)
# The optional weight-decay fields are optimisers CO4.1's (D13); absent, a spec means what
# it meant before them.
#
# From the run's worktree, inside tmux, with the Spack environment and CARGO_TARGET_DIR
# set in the same command (a running tmux server does not pass the client's environment):
#   tmux new -d -s co01-g0 "source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/optimisers; \
#     GPU=0 bash docs/optimisers/co0_1_runs.sh adam:42 gn:42:50:859.4"
# GPU picks the device (default 0); it is also the device nvidia-smi samples.
#
# The script builds train_poisson and predict_poisson, then runs copies of them in
# $LOGDIR/bin-<commit>/, so another worktree building into the same CARGO_TARGET_DIR
# cannot swap the binary between specs. Every optimiser variable the specs use is cleared
# before each run, so nothing in the environment changes an arm.
#
# Each run's peak GPU memory (whole device, sampled every second) replaces "unavailable"
# in its costs.json, as in Phase 5 T5 and Phase 7. Logs go to ~/sciml-rs/logs/co0-1/;
# progress.txt there gets one line per run, "done <spec> <run dir> <s>s peak <MiB> MiB".
# A spec already marked done is skipped, so rerunning resumes; a failed run is logged and
# the list carries on.

set -u
GPU=${GPU:-0}
: "${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR as in the plan setup}"
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel) || exit 1
LOGDIR=${LOGDIR:-$HOME/sciml-rs/logs/co0-1}
PROGRESS=$LOGDIR/progress.txt
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1

cargo build --release --no-default-features --features cuda \
  --example train_poisson --example predict_poisson || exit 1
BINDIR=$LOGDIR/bin-$(git rev-parse --short HEAD)
mkdir -p "$BINDIR"
# two instances start together (one per GPU) and the first may already run the copy:
# overwriting a running binary fails ("Text file busy"), so copy only when it differs, to a
# temporary name, and rename it into place (the running process keeps the old inode)
for b in train_poisson predict_poisson; do
  src=$CARGO_TARGET_DIR/release/examples/$b
  if ! cmp -s "$src" "$BINDIR/$b"; then
    cp "$src" "$BINDIR/$b.tmp.$$" && mv -f "$BINDIR/$b.tmp.$$" "$BINDIR/$b" || exit 1
  fi
done
BIN=$BINDIR/train_poisson
echo "commit $(git rev-parse HEAD), GPU $GPU, started $(date -Is): $*" >> "$PROGRESS"

for spec in "$@"; do
  if grep -qF "done $spec " "$PROGRESS"; then
    echo "skip $spec (done)"
    continue
  fi
  IFS=: read -r arm seed a b extra <<< "$spec"
  IFS=: read -r _ _ _ _ c d mu more <<< "$spec"   # lbfgs's further fields
  case $arm in
    lbfgs) [ -n "$d" ] && [ -z "$more" ] && [[ $spec != *: ]] || { echo "FAILED $spec: lbfgs takes <seed>:<history>:<max_iter>:<max_eval>:<budget_s>[:<mu>]" | tee -a "$PROGRESS"; continue; }
           # EPOCHS: a cap above any reachable count (the trainer sizes a Vec by it)
           vars=(OPTIMIZER=lbfgs LBFGS_HISTORY="$a" LBFGS_MAX_ITER="$b" LBFGS_MAX_EVAL="$c"
                 TIME_BUDGET_S="$d" EPOCHS=20000 ${mu:+LBFGS_WEIGHT_DECAY=$mu}) ;;
    adam) [ -z "$extra" ] && [[ $spec != *: ]] || { echo "FAILED $spec: adam takes <seed>[:<epochs>[:<wd>]]" | tee -a "$PROGRESS"; continue; }
          vars=(${a:+EPOCHS=$a} ${b:+WEIGHT_DECAY=$b}) ;;
    gn) [ -n "$b" ] && [[ $extra != *:* ]] && [[ $spec != *: ]] || { echo "FAILED $spec: gn takes <seed>:<cap>:<budget_s>[:<mu>]" | tee -a "$PROGRESS"; continue; }
        vars=(OPTIMIZER=gauss-newton GN_BATCH_SIZE=200 GN_PRECONDITIONER=hutchinson
              GN_WEIGHT_DECAY="${extra:-0}" GN_CG_MAX_ITERS="$a" TIME_BUDGET_S="$b") ;;
    soap) IFS=: read -r budget epochs wd more <<< "$extra"
          [ -n "$budget" ] && [ -z "$more" ] && [[ $extra != *: ]] \
            && { [ -z "$epochs" ] || [[ $epochs =~ ^[1-9][0-9]*$ ]]; } || { echo "FAILED $spec: soap takes <seed>:<lr>:<f>:<budget_s>[:<epochs>[:<wd>]]" | tee -a "$PROGRESS"; continue; }
          vars=(OPTIMIZER=soap LEARNING_RATE="$a" SOAP_FREQUENCY="$b" TIME_BUDGET_S="$budget"
                ${epochs:+EPOCHS=$epochs} ${wd:+WEIGHT_DECAY=$wd} SOAP_LOG_FIRST_REFRESH=1) ;;
    *) echo "FAILED $spec: unknown arm" | tee -a "$PROGRESS"; continue ;;
  esac
  log=$LOGDIR/${spec//:/_}.log
  mem=$LOGDIR/${spec//:/_}.mem
  echo "start $spec $(date -Is)"

  nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$mem" &
  smi=$!
  start=$(date +%s)
  env -u OPTIMIZER -u EPOCHS -u TIME_BUDGET_S -u WEIGHT_DECAY -u TRAIN_DEVICES \
    -u LBFGS_HISTORY -u LBFGS_MAX_ITER -u LBFGS_MAX_EVAL -u LBFGS_WEIGHT_DECAY \
    -u GN_BATCH_SIZE -u GN_PRECONDITIONER -u GN_WEIGHT_DECAY -u GN_CG_MAX_ITERS \
    -u LEARNING_RATE -u SOAP_FREQUENCY -u SOAP_LOG_FIRST_REFRESH -u MLFLOW_EXPERIMENT_NAME ${vars[@]+"${vars[@]}"} CUDA_VISIBLE_DEVICES="$GPU" \
    "$BIN" 0 129 64 "$seed" > "$log" 2>&1
  status=$?
  kill "$smi" 2>/dev/null
  wait "$smi" 2>/dev/null
  secs=$(( $(date +%s) - start ))

  dir=$(sed -n 's/^run written to //p' "$log")
  if [ "$status" -ne 0 ] || [ -z "$dir" ]; then
    echo "FAILED $spec exit $status after ${secs}s, see $log" | tee -a "$PROGRESS"
    continue
  fi
  peak=$(sort -n "$mem" | tail -1)
  if [ -n "$peak" ]; then
    sed -i "s/\"peak_gpu_memory\": \"unavailable\"/\"peak_gpu_memory\": \"$peak MiB\"/" \
      "$dir/costs.json"
  fi
  echo "done $spec $dir ${secs}s peak ${peak:-?} MiB" | tee -a "$PROGRESS"
done
echo "finished $(date -Is)" >> "$PROGRESS"
grep "^FAILED" "$PROGRESS" || echo "no failures"
