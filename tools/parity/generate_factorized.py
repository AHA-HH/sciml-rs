"""Write the factorised spectral convolution fixtures from neuraloperator 2.0.0 (library CM2.1a),
and 2.0.0's whole `TFNO` (CM2.1b, `tfno2d`; CM1.9b3,
`tfno2d_max_modes`, `tfno2d_odd`), and main's `UNO` with Tucker weights (CM2.2c, `uno2d_tucker`).

2.0.0's centred `SpectralConv` with `factorization` Tucker, CP or TT (tltorch's factorised
tensors), under both `implementation`s: the output on the input, and the gradient of
`sum(probe * output)` with respect to every parameter, `grad.<2.0.0 name>` (complex as
`view_as_real`: the derivatives along the real and the imaginary part); `tfno2d` the same
for every parameter of 2.0.0's `TFNO` (its `FNO` with Tucker, rank 0.1). The rest of the
format is generate.py's (README.md); the f64 fixture casts the f32 model, as there.

`factorized_ranks_f64.npz` holds tensorly's ranks for a table of shapes and rank arguments,
the oracle of the crate's rank rule: per entry `i`, `<i>.shape`, `<i>.rank` (one element),
`<i>.tucker`, `<i>.cp` (one element) and `<i>.tt`, all f64 (NpzFileReader's types).

    uv run python generate_factorized.py            # write every fixture
    uv run python generate_factorized.py --check    # regenerate in memory, compare bit for bit
"""

import copy

import numpy as np
import tensorly as tl
import torch
import fixtures
from fixtures import MAX_PARAMS, PREFIX
from generate import INPUT_SEED, UNO_SMALL, WEIGHT_SEED
from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import TFNO, UNO
from neuralop.models.local_no import LocalNO

PROBE_SEED = 2

CONV2D = dict(in_channels=3, out_channels=4, n_modes=(8, 6))
GRID2D = (2, 3, 24, 21)

# name -> (kwargs, input shape)
CASES = {
    "factorized_tucker2d": (dict(CONV2D, factorization="tucker", rank=0.5, implementation="factorized"), GRID2D),
    "factorized_tucker2d_reconstructed": (dict(CONV2D, factorization="tucker", rank=0.5, implementation="reconstructed"), GRID2D),
    "factorized_cp2d": (dict(CONV2D, factorization="cp", rank=0.5, implementation="factorized"), GRID2D),
    "factorized_cp2d_reconstructed": (dict(CONV2D, factorization="cp", rank=0.5, implementation="reconstructed"), GRID2D),
    "factorized_tt2d": (dict(CONV2D, factorization="tt", rank=0.5, implementation="factorized"), GRID2D),
    "factorized_tt2d_reconstructed": (dict(CONV2D, factorization="tt", rank=0.5, implementation="reconstructed"), GRID2D),
    # An odd count on the shifted axis: the high corner's padded row.
    "factorized_tucker2d_odd": (dict(CONV2D, n_modes=(7, 6), factorization="tucker", rank=0.5, implementation="factorized"), GRID2D),
    # CM2.0c: an odd extent on the shifted axis (main's `ifftshift`, #688).
    "factorized_tucker2d_odd_extent": (dict(CONV2D, factorization="tucker", rank=0.5, implementation="factorized"), (2, 3, 23, 21)),
    "factorized_tucker3d": (
        dict(in_channels=2, out_channels=3, n_modes=(6, 4, 4), factorization="tucker", rank=0.5, implementation="factorized"),
        (2, 2, 12, 10, 9),
    ),
    "factorized_cp2d_max_modes": (
        dict(in_channels=3, out_channels=4, n_modes=(6, 6), max_n_modes=(10, 8), factorization="cp", rank=0.5, implementation="factorized"),
        GRID2D,
    ),
    # CM2.1b: 2.0.0's whole `TFNO` at its defaults (Tucker, rank 0.1), Darcy-shaped.
    "tfno2d": (dict(n_modes=(8, 8), in_channels=1, out_channels=1, hidden_channels=8, n_layers=2), (2, 1, 32, 32)),
    # CM1.9b3: counts under `max_n_modes`, so the whole model slices its stored weights
    # (`with_modes`): an odd stored count (9) on the centred axis, an odd kept count (9 // 2 +
    # 1 = 5) on the last.
    "tfno2d_max_modes": (dict(n_modes=(8, 9), max_n_modes=(9, 12), in_channels=1, out_channels=1, hidden_channels=8, n_layers=2), (2, 1, 32, 32)),
    # And an odd centred count (7) under them: 2.0.0 keeps frequencies -3..3, the crate's corners
    # -4..3, so the crate cannot load it (a limit, shown failing by the Rust test).
    "tfno2d_odd": (dict(n_modes=(7, 9), max_n_modes=(9, 12), in_channels=1, out_channels=1, hidden_channels=8, n_layers=2), (2, 1, 32, 32)),
    # CM2.2c: main's `UNO` with the default horizontal skips.
    "uno2d_tucker": (
        dict(UNO_SMALL, in_channels=1, out_channels=1, hidden_channels=4, n_layers=4, uno_out_channels=[4, 6, 6, 4], uno_n_modes=[[6, 4]] * 4, uno_scalings=[[1, 1], [0.5, 0.5], [1, 1], [2, 2]], factorization="tucker", rank=0.5),
        (2, 1, 16, 14),
    ),
    # CM2.3b2: main's `LocalNO` with Tucker weights, pre-activation with DISCO layers only, an
    # instance norm and the tanh stabiliser, on a non-square default grid.
    "localno2d_tucker": (
        dict(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=4, default_in_shape=(16, 14), n_layers=2, diff_layers=False, preactivation=True, norm="instance_norm", stabilizer="tanh", factorization="tucker", rank=0.5),
        (2, 1, 16, 14),
    ),
}
MODELS = {"tfno2d": TFNO, "tfno2d_max_modes": TFNO, "tfno2d_odd": TFNO, "uno2d_tucker": UNO, "localno2d_tucker": LocalNO}
# Gradients from main's f64 evaluation of the f32 model (`model.double()` after init: the f32
# weights and DISCO filters kept), stored in f32; the output stays the f32 one. The author's answer
# (a), 2026-12-18 (CM2.3b2): an f32 gradient can be ill-conditioned (a bias summed over every
# point), so two correct f32 implementations differ by twice main's own f32 error; the crate's f32
# gradients are held within D3 of the exact values instead. New gradient fixtures from CM2.3b2 on.
F64_GRADIENTS = {"localno2d_tucker"}
# f32 only: their tests read the f32 fixture alone.
F32_ONLY = {"tfno2d_odd", "factorized_tucker2d_odd_extent", "uno2d_tucker", "localno2d_tucker"}

# (shape, rank) for the rank table: the layer's weight shapes and the TFNO's.
RANK_SHAPES = [(3, 4, 8, 4), (8, 8, 4, 3), (2, 3, 6, 4, 3), (32, 32, 24, 13), (64, 64, 16, 16, 9), (1, 1, 2, 1)]
RANK_ARGS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]


def build(name, kwargs, shape, dtype):
    torch.manual_seed(WEIGHT_SEED)
    model = MODELS.get(name, SpectralConv)(**kwargs)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(INPUT_SEED))
    if dtype == torch.float64:
        for t in model.parameters():
            t.data = t.data.to(torch.complex128 if t.is_complex() else torch.float64)
        x = x.double()
    return model, x


def real(t):
    return torch.view_as_real(t) if t.is_complex() else t


def arrays(model, x, f64_gradients=False):
    """The fixture's arrays; with `f64_gradients` the gradients of an f64 copy of `model` (its
    parameters and buffers cast after init) on `x` and the probe, cast back to `model`'s dtype."""
    y = model(x)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(PROBE_SEED)).to(y.dtype)
    (g * y).sum().backward()
    data = {"input": x.numpy(), "output": y.detach().numpy(), "probe": g.numpy()}
    graded = model
    if f64_gradients:
        graded = copy.deepcopy(model).double()  # the real buffers (the DISCO filters) too
        for t in graded.parameters():
            t.data = t.data.to(torch.complex128 if t.is_complex() else torch.float64)
        graded.zero_grad()
        (g.double() * graded(x.double())).sum().backward()
    complex_names = []
    for (k, p), (_, q) in zip(model.named_parameters(), graded.named_parameters()):
        if p.is_complex():
            complex_names.append(k)
        data[PREFIX + k] = real(p.detach()).numpy()
        data["grad." + k] = real(q.grad).to(real(p).dtype).numpy()
    return data, complex_names


def ranks_of(model):
    """The factorised weight's ranks; for a model, a list of each layer's."""
    r = [list(m.weight.rank) if isinstance(m.weight.rank, tuple) else m.weight.rank for m in model.modules() if isinstance(m, SpectralConv)]
    return r if isinstance(model, (TFNO, UNO)) else r[0]


def ranks():
    table = {}
    for i, (shape, rank) in enumerate((s, r) for s in RANK_SHAPES for r in RANK_ARGS):
        f = lambda v: np.asarray(v, dtype=np.float64).reshape(-1)  # noqa: E731
        table[f"{i}.shape"] = f(shape)
        table[f"{i}.rank"] = f(rank)
        table[f"{i}.tucker"] = f(tl.tucker_tensor.validate_tucker_rank(shape, rank))
        table[f"{i}.cp"] = f(tl.cp_tensor.validate_cp_rank(shape, rank))
        table[f"{i}.tt"] = f(tl.tt_tensor.validate_tt_rank(shape, rank))
    return table


def fixtures_all():
    """Every case's fixture in both dtypes, then tensorly's rank table (no sidecar)."""
    for name, (kwargs, shape) in CASES.items():
        for dtype, dname in ((torch.float32, "f32"), (torch.float64, "f64")):
            if dname == "f64" and name in F32_ONLY:
                continue
            model, x = build(name, kwargs, shape, dtype)
            data, complex_names = arrays(model, x, f64_gradients=name in F64_GRADIENTS)
            want = np.dtype(np.float32 if dtype == torch.float32 else np.float64)
            bad = {k: a.dtype for k, a in data.items() if a.dtype != want}
            assert not bad, f"arrays not in {want}: {bad}"
            n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
            assert n_params <= MAX_PARAMS, n_params
            meta = {
                "config": name,
                "model": type(model).__name__,
                "kwargs": kwargs,
                "dtype": dname,
                "weight_seed": WEIGHT_SEED,
                "input_seed": INPUT_SEED,
                "probe_seed": PROBE_SEED,
                "input_shape": list(shape),
                "ranks": ranks_of(model),
                "n_params_real": n_params,
                "param_prefix": PREFIX,
                "grad_prefix": "grad.",
                "gradient": "d sum(probe * output) / d parameter, per real part (view_as_real)"
                + (", from the model cast to f64 after init, stored in f32" if name in F64_GRADIENTS else ""),
                "complex_params": complex_names,
                "complex_layout": "trailing axis of 2: (real, imag), torch.view_as_real",
                "mode": "train mode (no dropout or norm in the layer), CPU, deterministic algorithms",
                "versions": {"torch": torch.__version__, "tensorly": tl.__version__},
            }
            yield f"{name}_{dname}", data, meta
    yield "factorized_ranks_f64", ranks(), None


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    fixtures.main(fixtures_all())
