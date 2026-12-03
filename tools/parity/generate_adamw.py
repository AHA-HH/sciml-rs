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

`adamw_galore_<dtype>.npz` (library CM1.7b): 2.0.0's `AdamW` with the parameter in
`galore_params` (`galore_rank`, `galore_scale` per case; `galore_update_proj_gap` 50, the
default), `correct_bias` on, for each case of `GALORE_CASES`; the first gradient structured
(a Tucker tensor plus noise, as `generate_galore.py`'s) so the HOOI stops well inside
tolerance. Keys `<case>.{param0, grads, params}`. The f32 file also has `complex` (a
`cfloat` weight, 2.0.0's complex projector) and `complex_parts` (its re and im as two real
GaLore parameters, stacked on a trailing axis of 2); 2.0.0 fails on a `cdouble` projector,
so the f64 file has the real cases only.

    uv run python generate_adamw.py            # write the fixtures
    uv run python generate_adamw.py --check    # regenerate in memory, compare bit for bit
"""

import argparse
import sys
import warnings

import torch
from neuralop.training.adamw import AdamW

from generate import DTYPES, OUT
from generate_galore import structured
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


# name -> (shape, galore_rank, galore_scale, the first gradient's Tucker ranks)
GALORE_CASES = {
    # rank 2: this draw's σ₃ (0.247) and σ₄ (0.193) are too close for a rank-3 factor in f32
    "matrix": ((12, 7), 2, 0.25, (3, 3)),
    "tensor4": ((6, 5, 4, 3), [3, 2, 3, 2], 1.0, (3, 2, 3, 2)),
    "fraction": ((8, 6, 5), 0.5, 1.0, (5, 3, 3)),
}
COMPLEX_CASE = ((4, 4, 6, 4), [3, 3, 3, 3], 1.0, (3, 3, 3, 3))


def run(param0, grads, correct_bias, galore=None):
    """2.0.0's AdamW on a copy of `param0`, fed `grads`; the parameter after each step. With
    `galore` (rank, scale) the parameter is in `galore_params`."""
    p = torch.nn.Parameter(param0.clone())
    if galore is None:
        opt = AdamW([p], lr=LR, weight_decay=WEIGHT_DECAY, correct_bias=correct_bias)
    else:
        rank, scale = galore
        # torch needs a non-empty first group: a parameter without a gradient, which step skips
        opt = AdamW(
            [torch.nn.Parameter(torch.zeros(1))],
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            correct_bias=correct_bias,
            galore_params=[p],
            galore_rank=rank,
            galore_scale=scale,
        )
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


def galore_draw(case, gen, field):
    shape, _, _, ranks = case
    first = structured(shape, ranks, gen, field)
    rest = torch.randn((STEPS - 1, *shape), generator=gen, dtype=field)
    return torch.randn(shape, generator=gen, dtype=field), torch.cat([first[None], rest])


def galore_arrays(dtype):
    gen = torch.Generator().manual_seed(SEED)
    out = {}
    for name, case in GALORE_CASES.items():
        param0, grads = galore_draw(case, gen, torch.float32)
        param0, grads = param0.to(dtype), grads.to(dtype)
        out[f"{name}.param0"] = param0
        out[f"{name}.grads"] = grads
        out[f"{name}.params"] = run(param0, grads, True, galore=case[1:3])
    if dtype == torch.float32:
        param0, grads = galore_draw(COMPLEX_CASE, gen, torch.cfloat)
        galore = COMPLEX_CASE[1:3]
        out["complex.param0"] = torch.view_as_real(param0)
        out["complex.grads"] = torch.view_as_real(grads)
        out["complex.params"] = torch.view_as_real(run(param0, grads, True, galore=galore))
        parts = [run(f(param0), f(grads), True, galore=galore) for f in (torch.real, torch.imag)]
        out["complex_parts.params"] = torch.stack(parts, dim=-1)
    return finish(out, dtype)


def galore_sidecar(dtype_name):
    return {
        "config": "adamw_galore",
        "dtype": dtype_name,
        "seed": SEED,
        "steps": STEPS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "neuralop.training.adamw.AdamW([unused], lr, weight_decay, correct_bias=True, "
        "galore_params=[p], galore_rank, galore_scale), defaults otherwise (update_proj_gap 50)",
        "cases": {
            k: {"shape": list(s), "galore_rank": r, "galore_scale": sc, "first_grad_ranks": list(t)}
            for k, (s, r, sc, t) in GALORE_CASES.items()
        },
        "complex": "f32 only: a cfloat weight (complex.*), and complex_parts.params: its re and "
        "im as two real GaLore parameters, stacked on a trailing axis of 2"
        if dtype_name == "f32"
        else "none (2.0.0's projector fails on cdouble)",
        "keys": "<case>.{param0, grads (steps, *shape), params (steps, *shape)}",
        **provenance(),
    }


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
        data = galore_arrays(dtype)
        failed |= not emit(f"adamw_galore_{dtype_name}", data, galore_sidecar(dtype_name), check)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
