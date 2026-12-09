#!/usr/bin/env bash
# Library CM1.7h's VM step (docs/operators/tasks/CM1.7h.md, "VM runs"): Poisson epochs timed
# on cuda, f32 against mixed precision (train_poisson's defaults: n = 65, s = 64, padding 4,
# seed 42; 5 epochs per arm, epoch 1 with the kernels' autotune), then CM1.7g's half-precision
# fixtures again with generate.py's sidecar fields.
# Run from the task's worktree on the VM, under `env -i` (the plan's "VM runs"):
#   env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=N \
#     bash ~/sciml-rs-wt/cm1-7h/tools/parity/vm_cm1_7h.sh 2>&1 | tee ~/sciml-rs/logs/cm1-7h.log
# ARMS picks the training arms (default all three: "f32 mixed mixed-1024"); the fixtures
# always run.
set -euo pipefail
cd ~/sciml-rs-wt/cm1-7h            # cubek.toml (TF32 off) is found from here
# .cargo/config.toml links with -fuse-ld=lld on aarch64 Linux: env -i's PATH has no ld.lld,
# so take the login shell's PATH, then LLVM's own directories (as spikes/half/vm.sh).
PATH="$PATH:$(bash -lc 'printf %s "$PATH"' 2>/dev/null || true)"
if ! command -v ld.lld >/dev/null; then
  for d in /usr/lib/llvm-*/bin /usr/local/opt/llvm/bin; do
    if [ -x "$d/ld.lld" ]; then PATH="$PATH:$d"; break; fi
  done
fi
set +u; source ~/sciml-gpu.sh; set -u
export PATH=~/.cargo/bin:~/.local/bin:$PATH   # cargo (rustup), uv: env -i leaves only the system PATH
export CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7h
command -v ld.lld >/dev/null || { echo "vm_cm1_7h.sh: no ld.lld; stop and ask" >&2; exit 1; }
echo "== $(git rev-parse --short HEAD), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name --format=csv,noheader
CARGO=(cargo run -q --release --no-default-features --features cuda --example train_poisson)
cargo build -q --release --no-default-features --features cuda --example train_poisson
# The newest run directory, by mtime (a glob loop: an `ls` of an unmatched glob under pipefail
# stopped the first VM run).
newest_run() {
  local d best=
  for d in runs/poisson_fno_p4_*/; do
    [ -d "$d" ] || continue
    if [ -z "$best" ] || [ "$d" -nt "$best" ]; then best=$d; fi
  done
  [ -n "$best" ] || { echo "vm_cm1_7h.sh: no run directory" >&2; return 1; }
  printf '%s\n' "${best%/}"
}
for arm in ${ARMS:-f32 mixed mixed-1024}; do
  echo "== train_poisson, $arm, 5 epochs"
  case $arm in
    f32) EPOCHS=5 "${CARGO[@]}" ;;
    mixed) EPOCHS=5 MIXED_PRECISION=1 "${CARGO[@]}" ;;
    mixed-1024) EPOCHS=5 MIXED_PRECISION=1 LOSS_SCALE=1024 "${CARGO[@]}" ;;
    *) echo "vm_cm1_7h.sh: unknown arm $arm (f32, mixed, mixed-1024)" >&2; exit 1 ;;
  esac
  run=$(newest_run)
  echo "== $run"
  cat "$run/metrics.csv"
done
echo "== generate_precision.py (neuraloperator 2.0.0, cuda)"
(cd tools/parity/train && uv sync --locked)
uv run --no-sync --project tools/parity/train python -W ignore tools/parity/generate_precision.py
git status --short tests/fixtures/parity   # expected: only the four .json sidecars modified
echo "== done"
