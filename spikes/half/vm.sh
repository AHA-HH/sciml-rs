#!/usr/bin/env bash
# Library CM1.7e, the cuda column of spikes/half/REPORT.md: the Rust spike on cuda, then
# neuraloperator 2.0.0's own half precision on cuda (tools/parity/probe_precision.py).
# Run from the task's worktree on the VM, under `env -i` (see the plan's "Pending runs"):
#   env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=N \
#     bash ~/sciml-rs-wt/cm1-7e/spikes/half/vm.sh 2>&1 | tee ~/sciml-rs/logs/cm1-7e.log
set -euo pipefail
cd ~/sciml-rs-wt/cm1-7e            # cubek.toml (TF32 off) is found from here
set +u; source ~/sciml-gpu.sh; set -u
export PATH=~/.cargo/bin:~/.local/bin:$PATH   # cargo (rustup), uv: env -i leaves only the system PATH
export CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7e
echo "== $(git rev-parse --short HEAD), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name --format=csv,noheader
echo "== Rust spike, cuda"
cargo run -q -p half-spike --release --no-default-features --features cuda
echo "== neuraloperator 2.0.0, cuda"
uv --version                       # absent: stop and ask (no install without the author)
(cd tools/parity/train && uv sync --locked)
uv run --no-sync --project tools/parity/train python -W ignore tools/parity/probe_precision.py
echo "== done"
