#!/usr/bin/env bash
# Replication CP4.4c: where one Navier-Stokes training step's time goes, and what TF32 and
# mixed precision would buy, before CP4.4b's runs (the author's go, 2026-12-18). On one A100,
# train_navier_stokes at D7's setting (Gauss-Newton in chunks of 50), seven cases in turn:
#   spike_f32, spike_tf32  the parts of one chunk of 50 (spikes/ns_profile): forward, J^T u,
#                          J v, CG's vector work; 3 timed repetitions each
#   gn_f32, gn_tf32        two Gauss-Newton steps on 100 samples in chunks of 50 (step 0 with
#                          the Hutchinson probes and the adjoint check, step 1 a plain one)
#   adamw_f32, adamw_tf32, adamw_mixed
#                          five AdamW epochs on 100 samples, batch 10 (50 batches); five is
#                          the fewest, the rate halving every epochs / 5
# each with the GPU's utilisation sampled every 0.5 s (nvidia-smi), for its idle time.
# TF32 is cubek.toml's allow_tf32 = true in this task's VM worktree only, restored on exit;
# nothing committed changes. Gauss-Newton keeps rejecting mixed precision.
#   tmux new -d -s cp4-4c "bash cp4_4c_profile.sh 2>&1 | tee ~/sciml-rs/logs/cp4-4c-profile.log"
# GPU (1), CASES override. Run again, it skips the cases with a `.done` file. Every training
# case's settings are checked by the trainer itself before the first case runs.
set -euo pipefail

GPU=${GPU:-1}
CASES=${CASES:-spike_f32 spike_tf32 gn_f32 gn_tf32 adamw_f32 adamw_tf32 adamw_mixed}
BRANCH=origin/replication/cp4-4c
WT=$HOME/sciml-rs-wt/cp4-4c
DATA=ns_V1e-3_N1200_T50.mat
export CARGO_TARGET_DIR=$HOME/sciml-rs-target/cp4-4c

[ -f "$HOME/sciml-rs/datasets/$DATA" ] || { echo "error: no ~/sciml-rs/datasets/$DATA" >&2; exit 1; }

# this task's own worktree, at the pushed branch
git -C "$HOME/sciml-rs" fetch origin
if [ -d "$WT" ]; then
  git -C "$WT" checkout -- cubek.toml # a run stopped before its trap leaves TF32 on
  git -C "$WT" checkout --detach "$BRANCH"
else
  git -C "$HOME/sciml-rs" worktree add --detach "$WT" "$BRANCH"
fi
cd "$WT" # cubek.toml is found from here
ln -sfn "$HOME/sciml-rs/datasets/$DATA" "datasets/$DATA"

set +eu # Spack's scripts are not written for it
source "$HOME/sciml-gpu.sh"
set -eu
: "${CUDA_PATH:?sciml-gpu.sh did not set it}"
cargo build --release --no-default-features --features cuda --example train_navier_stokes
cargo build --release -p ns-profile-spike --features cuda --bin ns_profile
TRAIN=$CARGO_TARGET_DIR/release/examples/train_navier_stokes
SPIKE=$CARGO_TARGET_DIR/release/ns_profile

used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { echo "error: GPU $GPU already has $used MiB in use" >&2; exit 1; }
git rev-parse HEAD
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader

OUT=runs/2d_ns_profile
mkdir -p "$OUT"
source docs/optimisers/train_vars.sh # TRAIN_UNSET: no training variable leaks in from the shell
train_unset_args "$WT"
pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true; git checkout -- cubek.toml' EXIT

tf32() { # on | off
  git checkout -- cubek.toml
  [ "$1" = off ] || sed -i 's/^allow_tf32 = false$/allow_tf32 = true/' cubek.toml
  grep '^allow_tf32' cubek.toml
}
latest() { ls -d runs/navier_stokes_fno_* 2>/dev/null | tail -1 || true; }

# run <case> <command...>: runs it on $GPU, sampling utilisation; moves its run directory in
run() {
  local c=$1 before util=$OUT/$1.util.csv start=$SECONDS code=0 dir
  shift
  before=$(latest)
  echo "utilization_gpu_pct" > "$util"
  env "${TRAIN_UNSET[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" "$@" \
    > "$OUT/$c.log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits >> "$util" || true
    sleep 0.5
  done
  wait "$pid" || code=$?
  pid=
  dir=$(latest)
  if [ -n "$dir" ] && [ "$dir" != "$before" ]; then mv "$dir" "$OUT/$c.run"; fi
  awk -v c="$c" -v t=$((SECONDS - start)) -v e="$code" 'NR > 1 { n++; s += $1; z += ($1 == 0) }
    END { printf "== %s: exit %s, %d s, utilisation mean %.0f %%, idle %.0f %% of %d samples\n",
          c, e, t, s / n, 100 * z / n, n }' "$util"
  [ "$code" -eq 0 ] || { tail -20 "$OUT/$c.log"; return 1; }
  touch "$OUT/$c.done"
}

GN=(OPTIMIZER=gauss-newton SEED=42 N_TRAIN=100 N_TEST=50 GN_BATCH_SIZE=100 GN_CHUNK=50 EPOCHS=2)
ADAMW=(OPTIMIZER=adamw SEED=42 N_TRAIN=100 N_TEST=50 EPOCHS=5)

# check <case> <VAR=value...>: the trainer validates its settings, saves them in a new run
# directory, then looks for its data file; without one, good settings stop at the file.
check() {
  local c=$1 before out new
  shift
  before=$(ls runs)
  out=$(env "${TRAIN_UNSET[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" "$@" \
    NS_FILE=preflight-no-such-file "$TRAIN" 2>&1) || true
  for new in $(comm -13 <(echo "$before") <(ls runs) | grep '^navier_stokes_fno_'); do
    rm -r "runs/$new" # the check's own: only its configs
  done
  grep -q 'data not found at .*preflight-no-such-file' <<< "$out" ||
    { echo "error: $c: bad settings" >&2; echo "$out" >&2; exit 1; }
  echo "== $c: settings ok"
}
for c in $CASES; do
  [ ! -f "$OUT/$c.done" ] || continue
  case $c in
    spike_f32 | spike_tf32) ;; # no settings
    gn_f32 | gn_tf32) check "$c" "${GN[@]}" ;;
    adamw_f32 | adamw_tf32) check "$c" "${ADAMW[@]}" ;;
    adamw_mixed) check "$c" "${ADAMW[@]}" MIXED_PRECISION=1 ;;
    *) echo "error: unknown case $c" >&2; exit 1 ;;
  esac
done

for c in $CASES; do
  if [ -f "$OUT/$c.done" ]; then echo "== $c: already done"; continue; fi
  case $c in
    spike_f32) tf32 off; run "$c" env BURN_DEVICE=cuda "$SPIKE" "datasets/$DATA" 50 3 ;;
    spike_tf32) tf32 on; run "$c" env BURN_DEVICE=cuda "$SPIKE" "datasets/$DATA" 50 3 ;;
    gn_f32) tf32 off; run "$c" env "${GN[@]}" "$TRAIN" ;;
    gn_tf32) tf32 on; run "$c" env "${GN[@]}" "$TRAIN" ;;
    adamw_f32) tf32 off; run "$c" env "${ADAMW[@]}" "$TRAIN" ;;
    adamw_tf32) tf32 on; run "$c" env "${ADAMW[@]}" "$TRAIN" ;;
    adamw_mixed) tf32 off; run "$c" env "${ADAMW[@]}" MIXED_PRECISION=1 "$TRAIN" ;;
    *) echo "error: unknown case $c" >&2; exit 1 ;;
  esac
done
tf32 off

echo "== results"
for c in spike_f32 spike_tf32; do
  [ ! -f "$OUT/$c.log" ] || { echo "-- $c"; grep -E '^(#|part|residual|vjp|jvp|cg_vectors)' "$OUT/$c.log"; }
done
for c in gn_f32 gn_tf32; do
  [ ! -f "$OUT/$c.run/gn_steps.csv" ] ||
    { echo "-- $c"; cut -d, -f2,3,4,5,9,14,16,19-22 "$OUT/$c.run/gn_steps.csv"; cat "$OUT/$c.run/metrics.csv"; }
done
for c in adamw_f32 adamw_tf32 adamw_mixed; do
  [ ! -f "$OUT/$c.run/metrics.csv" ] || { echo "-- $c"; cat "$OUT/$c.run/metrics.csv"; }
done
echo "EXIT 0"
