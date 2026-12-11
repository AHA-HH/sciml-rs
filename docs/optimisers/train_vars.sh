# Sourced by the run scripts beside it (optimisers CO1.7, the O1 gate's F9): the training
# variables to clear before a run, read from the sources rather than kept by hand, so a
# variable added to an example is cleared without editing a script.
#
# train_unset_args <repo>: sets the array TRAIN_UNSET to `-u NAME` for every upper-case
# string literal in <repo>'s examples/train/ and src/ (a superset of the variables the
# examples and the library read: over-matching only unsets a variable nothing reads), but
# never the process's own (PATH: gnuplot; HOME, USER, TMPDIR, LD_*, DYLD_*, CUDA_*,
# LIBCLANG_PATH), and for Burn's own BURN_DEVICE.
# Use as: env "${TRAIN_UNSET[@]}" VAR=value ... "$BIN".
train_unset_args() {
  local v
  TRAIN_UNSET=()
  for v in $(grep -rhoE '"[A-Z][A-Z0-9_]+"' "$1/examples/train" "$1/src" | tr -d '"' | sort -u \
    | grep -vxE 'PATH|HOME|USER|TMPDIR|LIBCLANG_PATH|LD_.*|DYLD_.*|CUDA_.*') BURN_DEVICE; do
    TRAIN_UNSET+=(-u "$v")
  done
}
