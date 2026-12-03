"""Write the AdamW parity fixtures from neuraloperator 2.0.0 (library CM1.7a).

`tests/fixtures/parity/adamw_<dtype>.npz` with a `.json` sidecar: for each case of `CASES`,
an initial parameter and `STEPS` gradients, and 2.0.0's `AdamW` (without GaLore) run on them
with `correct_bias` on and off. Keys, each prefixed `<case>.`: `param0`, `grads` (`(STEPS,
*shape)`), and `bias_on.params`, `bias_off.params` (`(STEPS, *shape)`, the parameter after
each step).

The `complex` case is a `cfloat` parameter (2.0.0 shares |g|² between its real and imaginary
parts); `complex_split` is the same values as `torch.view_as_real`, a real parameter whose
parts get their own second moment. Complex arrays are stored as `torch.view_as_real` (a
trailing axis of 2). Everything is drawn in f32; the f64 fixture casts the draws.

    uv run python generate_adamw.py            # write the fixtures
    uv run python generate_adamw.py --check    # regenerate in memory, compare bit for bit
"""

import argparse
import sys
import warnings

import torch
from neuralop.training.adamw import AdamW

from generate import DTYPES, OUT
from generate_losses import emit, finish, provenance

SEED = 11
STEPS = 5
LR = 1e-2
WEIGHT_DECAY = 0.1
# name -> (shape, gradient scale); `small` puts |g| near ε, where ε's placement matters
CASES = {
    "matrix": ((6, 5), 1.0),
    "bias": ((5,), 1.0),
    "small": ((7,), 1e-6),
    "weight4": ((3, 4, 5, 3), 1.0),
    "complex": ((3, 4, 5, 3), 1.0),
}


def run(param0, grads, correct_bias):
    """2.0.0's AdamW on a copy of `param0`, fed `grads`; the parameter after each step."""
    p = torch.nn.Parameter(param0.clone())
    opt = AdamW([p], lr=LR, weight_decay=WEIGHT_DECAY, correct_bias=correct_bias)
    out = []
    for g in grads:
        p.grad = g.clone()
        opt.step()
        out.append(p.detach().clone())
    return torch.stack(out)


def real(t):
    return torch.view_as_real(t) if t.is_complex() else t


def arrays(dtype):
    gen = torch.Generator().manual_seed(SEED)
    out = {}
    for name, (shape, scale) in CASES.items():
        field = torch.cfloat if name == "complex" else torch.float32
        param0 = torch.randn(shape, generator=gen, dtype=field)
        grads = scale * torch.randn((STEPS, *shape), generator=gen, dtype=field)
        if dtype == torch.float64:
            cast = torch.cdouble if param0.is_complex() else torch.float64
            param0, grads = param0.to(cast), grads.to(cast)
        variants = {name: (param0, grads)}
        if name == "complex":
            variants["complex_split"] = (torch.view_as_real(param0), torch.view_as_real(grads))
        for key, (p0, gs) in variants.items():
            out[f"{key}.param0"] = real(p0)
            out[f"{key}.grads"] = real(gs)
            for flag, cb in (("bias_on", True), ("bias_off", False)):
                out[f"{key}.{flag}.params"] = real(run(p0, gs, cb))
    return finish(out, dtype)


def sidecar(dtype_name):
    return {
        "config": "adamw",
        "dtype": dtype_name,
        "seed": SEED,
        "steps": STEPS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "neuralop.training.adamw.AdamW(lr, weight_decay, correct_bias), defaults otherwise",
        "cases": {k: {"shape": list(s), "grad_scale": g} for k, (s, g) in CASES.items()},
        "complex_split": "the complex case as torch.view_as_real: a real parameter",
        "keys": "<case>.{param0, grads (steps, *shape), bias_on.params, bias_off.params (steps, *shape)}",
        "complex_params": ["complex"],
        **provenance(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures")
    check = ap.parse_args().check
    torch.use_deterministic_algorithms(True)
    warnings.simplefilter("ignore", DeprecationWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    failed = False
    for dtype_name, dtype in DTYPES.items():
        failed |= not emit(f"adamw_{dtype_name}", arrays(dtype), sidecar(dtype_name), check)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
