#!/usr/bin/env bash
# Replication CP4.4b: our Navier-Stokes runs (the author's go, 2026-12-19). One queue of runs
# of one arm on one GPU, in turn:
#   gn:<seed>     Gauss-Newton, the full batch of 1,000 in chunks of $CHUNK (D7), stopped by
#                 TIME_BUDGET_S after the step that ends past D5's 24 h, a checkpoint every step
#   adamw:<seed>  AdamW, the 500-epoch schedule (lr halved every 100 epochs), stopped likewise,
#                 a checkpoint every 5 epochs (about 50 min)
# A queue with Gauss-Newton runs starts with a memory check on the real training path: one
# Gauss-Newton step on the 1,000 / 200 split at batch 100 in chunks of 50, to completion, the
# process's peak logged; if it fails, the chunk falls back to 25 (and the check repeats there).
# A Gauss-Newton run that runs out of device memory at a chunk of 50 (the check covers one
# chunk's graph, not the whole batch's inputs held through the step) restarts at 25. A run past
# GUARD seconds of wall time since its first launch (default 30 h: a step crossing 24 h at CG's
# cap of 100 could take a day more) is stopped; its record is complete to its last step's
# checkpoint, and its checkpoint.bin holds its only weights. Each run's
# peak memory (nvidia-smi --query-compute-apps, every 10 s) goes to summary.csv.
#   tmux new -d -s cp4-4b-g1 "GPU=1 RUNS='gn:42 gn:43 gn:44' bash cp4_4b_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/cp4-4b-g1.log"
#   tmux new -d -s cp4-4b-g0 "GPU=0 RUNS='adamw:42 adamw:43 adamw:44' bash cp4_4b_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/cp4-4b-g0.log"
# One queue per arm and GPU; each finds a run's directory as the one of its arm that appeared
# since the run started (seed 42 is named navier_stokes_fno_gn_<secs>, 43
# navier_stokes_fno_seed43_gn_<secs>). Run again after an interruption: finished runs are
# skipped, an interrupted one resumes from its checkpoint (--resume), and the chunk check is
# not repeated. The worktree moves to the branch's head only when no other queue holds it.
set -euo pipefail

SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0") # for the restart at chunks of 25
GPU=${GPU:?GPU (0 or 1)}
RUNS=${RUNS:?RUNS, e.g. 'gn:42 gn:43 gn:44'}
BUDGET=${BUDGET:-86400}
GUARD=${GUARD:-108000}
BRANCH=origin/replication/cp4-4b
WT=$HOME/sciml-rs-wt/cp4-4b
DATA=ns_V1e-3_N1200_T50.mat
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/cp4-4b

[ -f "$HOME/sciml-rs/datasets/$DATA" ] || { echo "error: no ~/sciml-rs/datasets/$DATA" >&2; exit 1; }
arms=$(tr ' ' '\n' <<< "$RUNS" | cut -d: -f1 | sort -u)
[ "$(wc -l <<< "$arms")" -eq 1 ] || { echo "error: one arm per queue, got: $arms" >&2; exit 1; }
case $arms in gn) tag=gn ;; adamw) tag=adamw ;; *) echo "error: unknown arm $arms" >&2; exit 1 ;; esac

# this task's own worktree, at the pushed branch; the other queue may already have made it,
# and it is moved only while no other queue holds it (a lock per GPU, with the queue's PID)
LOCKS=$HOME/sciml-rs-wt/cp4-4b.locks
mkdir -p "$LOCKS"
held() { local f p; for f in "$LOCKS"/gpu*; do
  [ -e "$f" ] && [ "$f" != "$LOCKS/gpu$GPU" ] || continue
  p=$(cat "$f"); kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
if [ -e "$LOCKS/gpu$GPU" ] && [ "$(cat "$LOCKS/gpu$GPU")" != $$ ] &&
  kill -0 "$(cat "$LOCKS/gpu$GPU")" 2>/dev/null; then
  echo "error: a queue on GPU $GPU is already running (PID $(cat "$LOCKS/gpu$GPU"))" >&2; exit 1
fi
echo $$ > "$LOCKS/gpu$GPU"
git -C "$HOME/sciml-rs" fetch origin
if [ ! -d "$WT" ]; then
  git -C "$HOME/sciml-rs" worktree add --detach "$WT" "$BRANCH" ||
    [ -d "$WT" ] # the other queue made it meanwhile
elif held; then
  [ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$WT" rev-parse "$BRANCH")" ] ||
    echo "warning: the other queue holds the worktree at $(git -C "$WT" rev-parse --short HEAD); not moved to $BRANCH" >&2
else
  git -C "$WT" checkout --detach "$BRANCH"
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
echo "== $(date +%FT%T) GPU $GPU: $RUNS at $(git rev-parse HEAD)"
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader

OUT=runs/2d_ns_adamw_gauss_newton_seeds
CSV=$OUT/summary.csv
mkdir -p "$OUT"
[ -f "$CSV" ] || echo "case,gpu,status,peak_mib,elapsed_s,run" > "$CSV"
source docs/optimisers/train_vars.sh # TRAIN_UNSET: no training variable leaks in from the shell
train_unset_args "$WT"
pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true; rm -f "$LOCKS/gpu$GPU"' EXIT
# this arm's run directories, any seed: navier_stokes_fno[_seed<n>]_<tag>_<secs>
arm_dirs() { ls -d runs/navier_stokes_fno_${tag}_* runs/navier_stokes_fno_seed*_${tag}_* 2>/dev/null | sort || true; }
steps() { [ -f "$1/gn_steps.csv" ] && echo $(($(wc -l < "$1/gn_steps.csv") - 1)) || echo 0; }

# launch <case> <stop_after_steps or 0> <limit_s> <args...>: runs $BIN on $GPU with the
# environment in $ENVS; records the run directory in $OUT/<case>.dir as soon as it appears;
# sets `status` (ok, check-ok, guard, failed) and `dir`
launch() {
  local c=$1 stop=$2 limit=$3 before peak=0 mib start=$SECONDS code=0
  shift 3
  before=$(arm_dirs)
  dir=${RESUME:-} # the run directory to resume, else found below
  env "${TRAIN_UNSET[@]}" "${ENVS[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
    "$BIN" "$@" >> "$OUT/$c.log" 2>&1 &
  pid=$!
  status=
  while kill -0 "$pid" 2>/dev/null; do
    mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
      awk -F', *' -v p="$pid" '$1 == p && $2 + 0 > m { m = $2 + 0 } END { print m + 0 }' || true)
    [ "$mib" -le "$peak" ] || peak=$mib
    if [ -z "$dir" ]; then
      dir=$(comm -13 <(echo "$before") <(arm_dirs) | head -1)
      [ -z "$dir" ] || echo "$dir" > "$OUT/$c.dir"
    fi
    if [ "$stop" -gt 0 ] && [ -n "$dir" ] && [ "$(steps "$dir")" -ge "$stop" ]; then
      status=check-ok
    elif [ $((SECONDS - start)) -ge "$limit" ]; then
      status=guard
    fi
    if [ -n "$status" ]; then kill "$pid" 2>/dev/null || true; break; fi
    sleep 10
  done
  wait "$pid" || code=$?
  pid=
  if [ -z "$dir" ]; then # it ended before a poll saw its directory
    dir=$(comm -13 <(echo "$before") <(arm_dirs) | head -1)
    [ -z "$dir" ] || echo "$dir" > "$OUT/$c.dir"
  fi
  [ -n "$status" ] || { [ "$code" -eq 0 ] && status=ok || status=failed; }
  echo "== $(date +%FT%T) $c: $status, exit $code, peak $peak MiB, $((SECONDS - start)) s, ${dir:-no run}"
  [ "$status" != failed ] || tail -20 "$OUT/$c.log"
  echo "$c,$GPU,$status,$peak,$((SECONDS - start)),${dir##*/}" >> "$CSV"
}

# the chunk: from an earlier check's result, else from a check now
chunk_check() {
  local c
  for c in 50 25; do
    if [ -f "$OUT/chunk$c.ok" ]; then CHUNK=$c; return; fi
    [ ! -f "$OUT/chunk$c.failed" ] || continue
    ENVS=(OPTIMIZER=gauss-newton SEED=42 GN_BATCH_SIZE=100 GN_CHUNK=$c EPOCHS=1)
    rm -f "$OUT/check_chunk$c.dir"
    RESUME= launch "check_chunk$c" 1 7200
    [ -z "$dir" ] || mv "$dir" "$OUT/check_chunk$c.run"
    rm -f "$OUT/check_chunk$c.dir"
    # a check stopped at its limit held its memory that long: slow, not out of memory
    case $status in check-ok | ok | guard) touch "$OUT/chunk$c.ok"; CHUNK=$c; return ;; esac
    touch "$OUT/chunk$c.failed"
  done
  echo "error: no chunk passed the memory check" >&2
  exit 1
}
[ "$tag" != gn ] || { chunk_check; echo "== Gauss-Newton in chunks of $CHUNK"; }

for r in $RUNS; do
  arm=${r%%:*} seed=${r##*:} c=${r/:/_}
  if [ -f "$OUT/$c.done" ]; then echo "== $c: done ($(cat "$OUT/$c.done"))"; continue; fi
  case $arm in
    gn) ENVS=(OPTIMIZER=gauss-newton SEED="$seed" GN_CHUNK="$CHUNK" TIME_BUDGET_S="$BUDGET"
          CHECKPOINT_EVERY=1) ;;
    adamw) ENVS=(OPTIMIZER=adamw SEED="$seed" TIME_BUDGET_S="$BUDGET" CHECKPOINT_EVERY=5) ;;
  esac
  # the guard counts wall time from the run's first launch, across resumes
  [ -f "$OUT/$c.first" ] || date +%s > "$OUT/$c.first"
  left=$((GUARD - $(date +%s) + $(cat "$OUT/$c.first")))
  prev=$(cat "$OUT/$c.dir" 2>/dev/null || true)
  if [ "$left" -le 0 ] && [ -n "$prev" ]; then
    echo "== $c: its guard ran out while it was stopped"
    status=guard dir=$prev
  elif [ -n "$prev" ] && [ -f "$prev/checkpoint.bin" ]; then
    echo "== $c: resuming $prev"
    RESUME=$prev launch "$c" 0 "$left" --resume "$prev"
  else
    if [ -n "$prev" ] || [ "$left" -le 0 ]; then
      echo "== $c: ${prev:-no run} has no checkpoint, starting again"
      rm -f "$OUT/$c.dir" "$OUT/$c.first"
      date +%s > "$OUT/$c.first"
      left=$GUARD
    fi
    RESUME= launch "$c" 0 "$left"
  fi
  if [ "$status" = failed ] && [ "$arm" = gn ] && [ "$CHUNK" = 50 ] &&
    grep -q "out of device memory" "$OUT/$c.log"; then
    echo "== $c: out of device memory at the full batch in chunks of 50; chunks of 25 from here"
    touch "$OUT/chunk50.failed" "$OUT/chunk25.ok"
    rm -f "$OUT/chunk50.ok" "$OUT/$c.dir" "$OUT/$c.first"
    [ -z "$dir" ] || mv "$dir" "$OUT/${c}_chunk50_oom.run"
    exec bash "$SELF" # again, from the top, with the same environment
  fi
  case $status in
    ok | guard)
      echo "$status ${dir##*/}" > "$OUT/$c.done" # first: a stop after it loses nothing
      mv "$dir" "$OUT/"
      rm -f "$OUT/$c.dir" ;;
    *) echo "error: $c failed; fix, then run this script again to resume it" >&2; exit 1 ;;
  esac
done
echo "== summary"
cat "$CSV"
echo "EXIT 0"
