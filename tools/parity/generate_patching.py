"""Write the multigrid patching parity fixtures from neuraloperator 2.0.0 (library CM1.7d).

`tests/fixtures/parity/patching_<dtype>.npz` with a `.json` sidecar: an input `x` and a
target `y`, and for each case of `CASES` 2.0.0's `MGPatchingDataProcessor` (wrapping
`MultigridPatching2D`) with `model = nn.Identity()`: `<case>.x` after `preprocess`, then
`postprocess` of the patched `x` as the model's output in evaluation mode
(`<case>.eval.{out, y}`). Without stitching also the patched `<case>.y` and the training
mode's `<case>.train.{out, y}`; with stitching those equal `y` and `<case>.eval.*`, which the
generator asserts rather than stores (D8's 1 MB). Also
`make_patches.out`, 2.0.0's `make_patches(x, n=MP_N, p=MP_P)`. Arrays are channels-first,
as 2.0.0's. Drawn in f32; the f64 fixture casts the draws.

    uv run python generate_patching.py            # write the fixtures
    uv run python generate_patching.py --check    # regenerate in memory, compare bit for bit
"""

import argparse
import sys
import warnings

import torch
from neuralop.data.transforms.data_processors import MGPatchingDataProcessor
from neuralop.training.patching import make_patches

from generate import DTYPES
from generate_losses import emit, finish, provenance

SEED = 13
X_SHAPE = (2, 1, 32, 40)
Y_SHAPE = (2, 1, 32, 40)
# name -> (levels, padding_fraction, stitching)
CASES = {
    "l1_pad": (1, 0.1, True),
    # no padding, no stitching: y is patched, and stitched back only in evaluation
    "l2": (2, 0.0, False),
    # the level-2 pad exceeds the subsampled extent: 2.0.0's two-step circular pad
    "l2_wrap": (2, 0.2, True),
}
MP_N = (2, 4)
MP_P = (1, 3)


def arrays(dtype):
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(X_SHAPE, generator=gen).to(dtype)
    y = torch.randn(Y_SHAPE, generator=gen).to(dtype)
    out = {"x": x, "y": y, "make_patches.out": make_patches(x, n=list(MP_N), p=list(MP_P))}
    for name, (levels, fraction, stitching) in CASES.items():
        proc = MGPatchingDataProcessor(
            torch.nn.Identity(), levels=levels, padding_fraction=fraction, stitching=stitching
        )
        data = proc.preprocess({"x": x.clone(), "y": y.clone()})
        post = {}
        for mode in ("train", "eval"):
            proc.train(mode == "train")
            post[mode] = proc.postprocess(data["x"].clone(), {"y": data["y"].clone()})
        out[f"{name}.x"] = data["x"]
        out[f"{name}.eval.out"], out[f"{name}.eval.y"] = post["eval"][0], post["eval"][1]["y"]
        if stitching:
            # D8's size: what stitching leaves equal is asserted, not stored
            assert torch.equal(data["y"], y) and torch.equal(post["eval"][1]["y"], y)
            assert torch.equal(post["train"][0], post["eval"][0])
            assert torch.equal(post["train"][1]["y"], y)
        else:
            out[f"{name}.y"] = data["y"]
            out[f"{name}.train.out"] = post["train"][0]
            out[f"{name}.train.y"] = post["train"][1]["y"]
    return finish(out, dtype)


def sidecar(dtype_name):
    return {
        "config": "patching",
        "dtype": dtype_name,
        "seed": SEED,
        "x_shape": list(X_SHAPE),
        "y_shape": list(Y_SHAPE),
        "processor": "neuralop.data.transforms.data_processors.MGPatchingDataProcessor("
        "nn.Identity(), levels, padding_fraction, stitching), no normalizers",
        "cases": {
            k: {"levels": l, "padding_fraction": f, "stitching": s}
            for k, (l, f, s) in CASES.items()
        },
        "make_patches": {"n": list(MP_N), "p": list(MP_P)},
        "layout": "channels-first (batch, channels, h, w)",
        "keys": "x, y; <case>.x (preprocess); <case>.eval.{out, y} (postprocess of the patched "
        "x); without stitching also <case>.y and <case>.train.{out, y}; make_patches.out",
        **provenance(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures")
    check = ap.parse_args().check
    torch.use_deterministic_algorithms(True)
    warnings.simplefilter("ignore", DeprecationWarning)
    failed = False
    for dtype_name, dtype in DTYPES.items():
        failed |= not emit(f"patching_{dtype_name}", arrays(dtype), sidecar(dtype_name), check)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
