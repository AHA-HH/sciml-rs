#!/usr/bin/env bash
# Replication CP0.1: install PETScML's environment under ~/petscml (never in the Spack
# environment ~/sciml-gpu.sh activates) and run the smoke test on one GPU, then on the CPU
# if the GPU fails (D2's fallback). Run from a fresh login shell:
#   bash tools/petscml/vm_install_smoke.sh 2>&1 | tee ~/sciml-rs/logs/cp0-1.log
# Exit 0: GPU smoke passed; 3: GPU failed, CPU fallback passed; other: failed.
set -euo pipefail

if [ -n "${SPACK_ENV:-}" ]; then
  echo "error: Spack environment $SPACK_ENV is active (~/sciml-gpu.sh); use a fresh shell" >&2
  exit 1
fi
unset LD_LIBRARY_PATH PYTHONPATH

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${PETSCML_ROOT:-$HOME/petscml}
PETSCML_URL=https://gitlab.com/stefanozampini/petscml.git
PETSCML_REV=a253a8bf774814938311bb1d03e6840b26b26f59  # their latest commit, 2024-11-04
PIXI_VERSION=0.85.0
PIXI_SHA256=053b714663e5721d1362290279d66df98d3389f07cc4bb2782a9afa5a94d7ab3
PIXI="$ROOT/bin/pixi"
export PIXI_HOME="$ROOT/pixi-home" PIXI_CACHE_DIR="$ROOT/cache"

echo "== host"; uname -m; nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv || echo 'nvidia-smi failed'

mkdir -p "$ROOT/bin" "$ROOT/logs"
if ! "$PIXI" --version 2>/dev/null | grep -qF "$PIXI_VERSION"; then
  echo "== pixi $PIXI_VERSION"
  tarball="$ROOT/pixi-$PIXI_VERSION.tar.gz"
  curl -fsSL -o "$tarball" \
    "https://github.com/prefix-dev/pixi/releases/download/v$PIXI_VERSION/pixi-aarch64-unknown-linux-musl.tar.gz"
  echo "$PIXI_SHA256  $tarball" | sha256sum -c -
  tar -xzf "$tarball" -C "$ROOT/bin"
  rm "$tarball"
fi
"$PIXI" --version

echo "== environment"
cp "$HERE/pixi.toml" "$ROOT/pixi.toml"
if [ -f "$HERE/pixi.lock" ]; then
  cp "$HERE/pixi.lock" "$ROOT/pixi.lock"
  # --frozen: install exactly the lock. shortcut: no manifest-vs-lock check (the lock was
  # solved on the VM, then PETScML's PyPI entry removed by hand); re-lock after editing pixi.toml.
  "$PIXI" install --manifest-path "$ROOT/pixi.toml" --frozen
else
  rm -f "$ROOT/pixi.lock"  # first install: solve here, then commit the lock
  "$PIXI" install --manifest-path "$ROOT/pixi.toml"
  echo "new lock: $ROOT/pixi.lock (commit it as tools/petscml/pixi.lock)"
fi
"$PIXI" list --manifest-path "$ROOT/pixi.toml" > "$ROOT/logs/pixi-list.txt"
PY="$ROOT/.pixi/envs/default/bin/python"
# Nothing may come from PyPI: a PyPI wheel would shadow a locked conda-forge build (e.g. a
# CPU torch). PETScML is put on the path below, not installed.
"$PIXI" list --manifest-path "$ROOT/pixi.toml" --json | "$PY" -I -c '
import json, sys
try:
    pypi = sorted(p["name"] for p in json.load(sys.stdin) if p.get("kind") == "pypi")
except Exception as e:  # unknown pixi list format: check logs/pixi-list.txt by hand
    sys.exit(print("warning: could not check the PyPI packages:", repr(e)))
print("from PyPI:", pypi)
sys.exit(pypi != [])
'

echo "== PETScML $PETSCML_REV"
# A clone on the path, not a wheel: their setuptools config (namespaces = false) leaves out
# petsc/tao, petsc/pc and torch/models, which have no __init__.py.
SRC="$ROOT/src/petscml"
[ -d "$SRC/.git" ] || git clone -q "$PETSCML_URL" "$SRC"
git -C "$SRC" cat-file -e "$PETSCML_REV^{commit}" 2>/dev/null || git -C "$SRC" fetch -q origin
git -C "$SRC" checkout -q --detach "$PETSCML_REV"
test -z "$(git -C "$SRC" status --porcelain)" || { echo "error: $SRC has local changes" >&2; exit 1; }
SITE=$("$PY" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$SITE/petscml" "$SITE"/petscml-*.dist-info  # attempt 2's incomplete wheel, if left
echo "$SRC/src" > "$SITE/petscml.pth"
"$PY" -I -c "import petscml, sys; f = petscml.__file__; print(f); sys.exit(not f.startswith('$SRC/src/'))"

echo "== smoke (GPU ${CUDA_VISIBLE_DEVICES:-0})"
if CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PY" "$HERE/smoke.py" --out "$ROOT/logs/smoke-gpu.json"; then
  exit 0
fi
echo "== GPU smoke failed; CPU fallback (D2)"
"$PY" "$HERE/smoke.py" --cpu --out "$ROOT/logs/smoke-cpu.json"
exit 3
