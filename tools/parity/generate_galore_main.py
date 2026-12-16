"""Write the GaLore parity fixtures from neuraloperator main (library CM2.0e).

Main's `TensorGRaDProjector` (`neuralop/training/tensorgrad.py`) is 2.0.0's
`TensorGaLoreProjector` with the factors recomputed at every `iter` that is a multiple of
`update_proj_gap` (and on the first call, whatever its `iter`), `tucker_n_iter_max` (10) in
effect, and `warm_restart` starting each recomputation from the previous factors.
`generate_galore.py`'s fixtures stay 2.0.0's (frozen, decision B of CM2.0a); these are main's.

The gradients are noise, not `fixtures.structured`'s: on those the HOOI of the higher-order
cases stops after 3 sweeps from either start, so neither the cap nor the warm start would show.
Noise often has nearly equal singular values, whose vectors no f32 run resolves to D3 (1e-5), so
each projector seed of `CASES` is, of 0 to 2999 where the cap of 10 sweeps stops a warm refresh,
the one with the least sum of (a) main's f32 run's error against double precision and (b) the
largest change of the double-precision outputs under 20 perturbations of the gradients by f32's
epsilon times their largest entry: an estimate of the most two f32 runs may differ by. It is at
most 4.9e-6 for the real cases and 1.5e-5 for the complex ones, where no seed or rank tried
reaches D3 (tensorly's phase rule amplifies rounding): their strict check is the f64 fixture.
`AdamW`'s seeds are the first from 0 where the cap stops a warm refresh and main's f32 run is
within 5e-6 of its f64 run (`matrix`: the cap only). The search itself is not kept here.

`galore_main_<dtype>.npz`: for each case of `CASES`, a gradient per entry of
`ITERS` and the projector run on them with `warm_restart` on (`warm`) and off (`fresh`). Keys
`<case>.grad<i>`, `<case>.<warm|fresh>.<i>.{factor<k>, low, back}`, i the index into `ITERS`.
`galore_main_complex_<dtype>.npz`: the same on complex gradients, complex arrays as
`torch.view_as_real` (a trailing axis of 2). Main casts a complex gradient to `cfloat` for the
factors and then fails to apply them to a `cdouble` one, as 2.0.0, so the f64 file is main's
projector with that cast lifted (`CdoubleProjector`).

`adamw_galore_main_<dtype>.npz`: main's `AdamW` with the parameter in `galore_params`,
`galore_update_proj_gap` `ADAMW_GAP`, over `ADAMW_STEPS` steps (refreshes at 0, 2 and 4), its
defaults otherwise (`warm_restart` on). Keys `<case>.{param0, grads, params}`. `matrix`
is in the f64 file only: in f32 main's own run is 6e-5 from its f64 one (CM1.7b's question 2).
The f32 file also has `complex_parts`: a complex weight's real and imaginary parts as two real GaLore
parameters (the crate's layout; CM1.7b), each array stacked on a trailing axis of 2.

    uv run python generate_galore_main.py            # write the fixtures
    uv run python generate_galore_main.py --check    # regenerate in memory, compare bit for bit
"""

import warnings

import torch
from neuralop.training.tensorgrad import TensorGRaDProjector
from tensorly.decomposition import tucker

import fixtures
from fixtures import DTYPES, finish, provenance
from generate_adamw import LR, WEIGHT_DECAY, real, run

GAP = 5
ITERS = (3, 4, 5, 10)  # first call off the gap, factors kept, two refreshes
# name -> (shape, rank, scale, the seeds of its runs). No complex matrix: its factors are
# defined only up to each column's phase (README, "GaLore fixtures").
CASES = {
    "matrix": ((12, 7), 3, 1.0, {"projector": 1169, "adamw": 0}),
    "tensor4": ((6, 5, 4, 3), [3, 2, 3, 2], 0.25, {"projector": 1927, "complex": 1249, "adamw": 2}),
    "fraction": ((8, 6, 5), 0.5, 1.0, {"projector": 1186, "complex": 442, "adamw": 0}),
}
COMPLEX = {torch.float32: torch.cfloat, torch.float64: torch.cdouble}
ADAMW_GAP = 2
ADAMW_STEPS = 6


def draw(shape, n, seed, field):
    """`n` noise gradients of `shape` in `field`, stacked."""
    return torch.randn((n, *shape), generator=torch.Generator().manual_seed(seed), dtype=field)


class CdoubleProjector(TensorGRaDProjector):
    """Main's projector without its cast of complex gradients to `cfloat`."""

    def get_projection_tensor(self, weights, rank):
        init = "svd"
        if self.warm_restart and self.proj_tensor is not None:
            init = (self.transform(self.proj_tensor, weights), list(self.proj_tensor))
        return tucker(weights, rank=rank, init=init, n_iter_max=self.tucker_n_iter_max)[1]


def project(grads, rank, scale, warm):
    """Main's projector on `grads` at `ITERS`: each step's factors, low and back."""
    projector = CdoubleProjector if grads.dtype == torch.cdouble else TensorGRaDProjector
    p = projector(rank, update_proj_gap=GAP, scale=scale, warm_restart=warm)
    steps = []
    for grad, it in zip(grads, ITERS):
        low = p.project(grad, it)
        steps.append({f"factor{k}": f for k, f in enumerate(p.proj_tensor)} | {"low": low, "back": p.project_back(low)})
    return steps


def projector_arrays(dtype, complex_=False):
    out = {}
    key, field, cast = ("complex", torch.cfloat, COMPLEX[dtype]) if complex_ else ("projector", torch.float32, dtype)
    for name, (shape, rank, scale, seeds) in CASES.items():
        if key not in seeds:
            continue
        grads = draw(shape, len(ITERS), seeds[key], field).to(cast)
        out |= {f"{name}.grad{i}": real(g) for i, g in enumerate(grads)}
        for mode, warm in (("warm", True), ("fresh", False)):
            for i, step in enumerate(project(grads, rank, scale, warm)):
                out |= {f"{name}.{mode}.{i}.{k}": real(v) for k, v in step.items()}
    return finish(out, dtype)


def adamw_arrays(dtype):
    out = {}
    for name, (shape, rank, scale, seeds) in CASES.items():
        if name == "matrix" and dtype == torch.float32:
            continue  # main's own f32 run is 6e-5 from its f64 one: Adam amplifies round-off there
        param0, *grads = draw(shape, ADAMW_STEPS + 1, seeds["adamw"], torch.float32).to(dtype)
        grads = torch.stack(grads)
        out |= {f"{name}.param0": param0, f"{name}.grads": grads, f"{name}.params": run(param0, grads, True, (rank, scale), ADAMW_GAP)}
    if dtype == torch.float32:
        shape, rank, scale, seeds = CASES["tensor4"]
        param0, *grads = draw(shape, ADAMW_STEPS + 1, seeds["adamw"], torch.cfloat)
        grads = torch.stack(grads)
        parts = [run(f(param0), f(grads), True, (rank, scale), ADAMW_GAP) for f in (torch.real, torch.imag)]
        out |= {
            "complex_parts.param0": real(param0),
            "complex_parts.grads": real(grads),
            "complex_parts.params": torch.stack(parts, dim=-1),
        }
    return finish(out, dtype)


def sidecar(config, dtype_name, **extra):
    return {
        "config": config,
        "dtype": dtype_name,
        "cases": {
            n: {"shape": list(s), "rank": r, "scale": c, "seeds": seeds}
            for n, (s, r, c, seeds) in CASES.items()
        },
        "inputs": "torch.randn, drawn in f32 (cfloat when complex), then cast",
        **extra,
        "mode": "CPU, deterministic algorithms",
        **provenance(),
    }


def fixtures_all():
    """Main's projector (real and complex) and its `AdamW` with GaLore."""
    projector = {
        "projector": "neuralop.training.tensorgrad.TensorGRaDProjector(rank, update_proj_gap, scale, warm_restart), defaults otherwise (tucker_n_iter_max 10)",
        "update_proj_gap": GAP,
        "iters": list(ITERS),
        "keys": "<case>.grad<i>, <case>.<warm|fresh>.<i>.{factor<k>,low,back}",
    }
    optimizer = {
        "optimizer": "neuralop.training.adamw.AdamW([unused], lr, weight_decay, galore_params=[p], galore_rank, galore_scale, galore_update_proj_gap), defaults otherwise (warm_restart True)",
        "update_proj_gap": ADAMW_GAP,
        "steps": ADAMW_STEPS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "keys": "<case>.{param0, grads (steps, *shape), params (steps, *shape)}; complex_parts (f32): tensor4's settings on the parts of a complex weight, a trailing axis of 2",
    }
    layout = {"complex_layout": "trailing axis of 2: (real, imag), torch.view_as_real", "cdouble": "f64: main's cfloat cast lifted (main fails on cdouble)"}
    for dtype_name, dtype in DTYPES.items():
        with torch.no_grad():
            real_, complex_ = projector_arrays(dtype), projector_arrays(dtype, complex_=True)
        yield f"galore_main_{dtype_name}", real_, sidecar("galore_main", dtype_name, **projector)
        yield f"galore_main_complex_{dtype_name}", complex_, sidecar("galore_main_complex", dtype_name, **layout, **projector)
        yield f"adamw_galore_main_{dtype_name}", adamw_arrays(dtype), sidecar("adamw_galore_main", dtype_name, **optimizer)


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    warnings.simplefilter("ignore")  # tensorly warns that one int rank is used for every mode
    fixtures.main(fixtures_all())
