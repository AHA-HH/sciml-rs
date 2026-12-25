#!/usr/bin/env bash
# Replication P5: the Navier-Stokes arms that need no code (proposal section 7.1), each CP4.4b's
# run with one setting changed, all else the example's literals. One queue of runs per GPU, in turn:
#   adam:<seed>   AdamW at WEIGHT_DECAY=0 (CP5.5, D15 (a)); its pair is CP4.4b's AdamW
#   gn200:<seed>  Gauss-Newton at GN_BATCH_SIZE=200 (CP5.4, D19); its pair is CP4.4b's Gauss-Newton
#                 4 epochs, what seed 42 (run without that limit) finished in 24 h
#   gnmu0:<seed>  Gauss-Newton at GN_WEIGHT_DECAY=0, the full batch (CP5.5, D16); same pair
# Gauss-Newton in CP4.4b's chunks of 50. TIME_BUDGET_S stops a run after the epoch that ends past
# D5's 24 h; a checkpoint every epoch (adam: every 5). A run past GUARD seconds of wall time since
# its first launch (30 h) is stopped, and its checkpoint.bin then holds its only weights.
#   tmux new -d -s p5-g0 "GPU=0 RUNS='adam:42' bash p5_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/p5-g0.log"
#   tmux new -d -s p5-g1 "GPU=1 RUNS='gn200:42' bash p5_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/p5-g1.log"
# Everything to copy back lands in ~/sciml-rs/runs/2d_ns_stall_causes/: summary.csv, a log per
# run, and each finished run as <arm>_<seed>_<its name> (the name alone does not tell gn200 from
# gnmu0, or either from CP4.4b's). Run again after an interruption: finished runs are skipped,
# an interrupted one resumes from its checkpoint.
# Each GPU has its own worktree and build, so the one new directory in its runs/ is the run just
# started, and a binary never writes into the other queue's checkout. A worktree stays at the
# commit it was made at (a warning says if the branch has moved on). To run newer code, with no
# interrupted run in its runs/: git -C ~/sciml-rs worktree remove --force ~/sciml-rs-wt/cp5-4-g<GPU>
set -euo pipefail
{ # bash reads the whole block first, so replacing this file cannot break a running queue

GPU=${GPU:?GPU (0 or 1)}
RUNS=${RUNS:?RUNS, e.g. 'gn200:42'}
BUDGET=${BUDGET:-86400}
GUARD=${GUARD:-108000}
POLL=${POLL:-10}
BRANCH=${BRANCH:-origin/replication/cp5-4}
REPO=$HOME/sciml-rs
WT=$HOME/sciml-rs-wt/cp5-4-g$GPU
OUT=$REPO/runs/2d_ns_stall_causes
CSV=$OUT/summary.csv
DATA=ns_V1e-3_N1200_T50.mat
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/cp5-4-g$GPU

# arm_env <arm> <seed>: sets ENVS, the arm's whole environment
arm_env() {
  ENVS=(SEED="$2" TIME_BUDGET_S="$BUDGET")
  case $1 in
    adam) ENVS+=(OPTIMIZER=adamw WEIGHT_DECAY=0 CHECKPOINT_EVERY=5) ;;
    gn200) ENVS+=(OPTIMIZER=gauss-newton GN_CHUNK=50 GN_BATCH_SIZE=200 EPOCHS=4 CHECKPOINT_EVERY=1) ;;
    gnmu0) ENVS+=(OPTIMIZER=gauss-newton GN_CHUNK=50 GN_WEIGHT_DECAY=0 CHECKPOINT_EVERY=1) ;;
    *) echo "error: unknown arm '$1'" >&2; exit 1 ;;
  esac
}
for r in $RUNS; do # the whole queue is read before anything is built
  [[ $r =~ ^[a-z0-9]+:[0-9]+$ ]] || { echo "error: not <arm>:<seed>: '$r'" >&2; exit 1; }
  arm_env "${r%%:*}" "${r##*:}"
done
[ -f "$REPO/datasets/$DATA" ] || { echo "error: no $REPO/datasets/$DATA" >&2; exit 1; }

mkdir -p "$OUT" "$HOME/sciml-rs-wt"
# held by this script and the training process it starts, so a run that outlives a killed script
# still refuses a second queue
exec 9> "$WT.lock"
flock -n 9 || { echo "error: a queue on GPU $GPU is already running" >&2; exit 1; }
exec 8> "$HOME/sciml-rs-wt/cp5-4.setup.lock" # the two queues fetch in turn
flock 8
git -C "$REPO" fetch origin || [ -d "$WT" ] # a resume needs no network
[ -d "$WT" ] || git -C "$REPO" worktree add --detach "$WT" "$BRANCH"
exec 8>&-
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$REPO" rev-parse "$BRANCH")" ] ||
  echo "warning: $WT stays at $(git -C "$WT" rev-parse --short HEAD), $BRANCH has moved on" >&2
cd "$WT" # cubek.toml (no TF32) is found from here
mkdir -p runs
ln -sfn "$REPO/datasets/$DATA" "datasets/$DATA"

set +eu # Spack's scripts are not written for it
source "$HOME/sciml-gpu.sh"
set -eu
: "${CUDA_PATH:?sciml-gpu.sh did not set it}"
cargo build --release --no-default-features --features cuda --example train_navier_stokes
BIN=$CARGO_TARGET_DIR/release/examples/train_navier_stokes

used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { echo "error: GPU $GPU already has $used MiB in use" >&2; exit 1; }
echo "== $(date +%FT%T) GPU $GPU: $RUNS at $(git rev-parse HEAD)"
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader

[ -f "$CSV" ] || echo "case,gpu,status,peak_mib,elapsed_s,run" > "$CSV"
source docs/optimisers/train_vars.sh # TRAIN_UNSET: no training variable leaks in from the shell
train_unset_args "$WT"
pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true' EXIT
trap 'exit 1' HUP INT TERM
run_dirs() { ls -d "$WT"/runs/navier_stokes_fno_* 2>/dev/null | sort || true; }

# find_dir <case> <earlier dirs>: sets `dir`, if unset, to the run directory that has appeared
# since, and keeps it in $OUT/<case>.dir
find_dir() {
  [ -z "$dir" ] || return 0
  dir=$(comm -13 <(echo "$2") <(run_dirs) | head -1)
  [ -z "$dir" ] || echo "$dir" > "$OUT/$1.dir"
}

# launch <case> <limit_s> [--resume <dir>]: one training process on $GPU with $ENVS; sets
# `status` (ok, guard, failed), `dir`, `peak` (MiB) and `elapsed` (s)
launch() {
  local c=$1 limit=$2 before mib start=$SECONDS code=0
  shift 2
  dir=${2:-}
  before=$(run_dirs)
  env "${TRAIN_UNSET[@]}" "${ENVS[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
    "$BIN" "$@" >> "$OUT/$c.log" 2>&1 &
  pid=$!
  status=
  while kill -0 "$pid" 2>/dev/null; do
    mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
      awk -F', *' -v p="$pid" '$1 == p && $2 + 0 > m { m = $2 + 0 } END { print m + 0 }' || true)
    [ "${mib:-0}" -le "$peak" ] || peak=$mib
    find_dir "$c" "$before"
    if [ $((SECONDS - start)) -ge "$limit" ]; then
      status=guard
      kill "$pid" 2>/dev/null || true
      break
    fi
    sleep "$POLL" 7>&- 9>&- # it must not hold the locks after a kill
  done
  wait "$pid" || code=$?
  pid=
  find_dir "$c" "$before" # it may have ended before a poll saw its directory
  # stopped with no checkpoint there is nothing to keep
  [ "$status" != guard ] || [ -f "$dir/checkpoint.bin" ] || status=failed
  [ -n "$status" ] || { [ "$code" -eq 0 ] && status=ok || status=failed; }
  elapsed=$((SECONDS - start))
  echo "== $(date +%FT%T) $c: $status, exit $code, peak $peak MiB, $elapsed s, ${dir:-no run}"
}

for r in $RUNS; do
  c=${r/:/_}
  exec 7> "$OUT/$c.lock" # the same run queued on both GPUs
  flock -n 7 || { echo "error: $c is running in the other queue" >&2; exit 1; }
  if compgen -G "$OUT/${c}_navier_stokes_fno_*" > /dev/null; then echo "== $c: done"; continue; fi
  arm_env "${r%%:*}" "${r##*:}"
  prev=$(cat "$OUT/$c.dir" 2>/dev/null || true)
  peak=0 elapsed=0
  if [ -n "$prev" ] && [ -f "$prev/costs.json" ]; then # its last file
    echo "== $c: $prev finished after this script was stopped"
    status=ok dir=$prev
  elif [ -n "$prev" ] && [ -f "$prev/checkpoint.bin" ]; then
    # the guard counts wall time from the first launch, the second the run's name ends in
    left=$((GUARD - $(date +%s) + ${prev##*_}))
    if [ "$left" -le 0 ]; then
      echo "== $c: its guard ran out while it was stopped"
      status=guard dir=$prev
    else
      echo "== $c: resuming $prev"
      launch "$c" "$left" --resume "$prev"
    fi
  else
    [ -z "$prev" ] || echo "== $c: $prev has no checkpoint, starting again"
    rm -f "$OUT/$c.dir"
    launch "$c" "$GUARD"
  fi
  echo "$c,$GPU,$status,$peak,$elapsed,${dir##*/}" >> "$CSV"
  if [ "$status" = failed ]; then
    tail -20 "$OUT/$c.log"
    echo "error: $c failed; fix, then run this script again (it resumes if there is a checkpoint)" >&2
    exit 1
  fi
  mv "$dir" "$OUT/${c}_${dir##*/}" # what marks it done
  rm -f "$OUT/$c.dir"
done
echo "== summary"
cat "$CSV"
echo "EXIT 0"
exit 0
}
