"""Write the local convolutions' parity fixtures from neuraloperator main (library CM2.3a).

`tests/fixtures/parity/<case>_<dtype>.npz` with a `.json` sidecar, for each case of `DIFF`
(main's `FiniteDifferenceConvolution`, its output at `GRID_WIDTH`) and `DISCO` (main's
`EquidistantDiscreteContinuousConv2d`, piecewise-linear basis): `input`, `output`, the layer's
parameters as `param.<name>`, and for DISCO `filter`, main's `get_local_filter_matrix()`.
Parameters by `named_parameters` (the differential layer's `weight` is its `conv.weight`). Built and drawn in f32; the f64 fixture casts both, and rebuilds DISCO's filter (a buffer main
computes in the default dtype at construction) under an f64 default dtype.

    uv run python generate_local_conv.py            # write the fixtures
    uv run python generate_local_conv.py --check    # regenerate in memory, compare bit for bit
"""

import torch
from neuralop.layers.differential_conv import FiniteDifferenceConvolution
from neuralop.layers.discrete_continuous_convolution import EquidistantDiscreteContinuousConv2d

import fixtures
from fixtures import DTYPES, finish, provenance

WEIGHT_SEED = 7
INPUT_SEED = 8
GRID_WIDTH = 0.1
# name -> (FiniteDifferenceConvolution kwargs, input shape)
DIFF = {
    "diff_conv1d_periodic": (dict(in_channels=3, out_channels=4, n_dim=1), (2, 3, 16)),
    "diff_conv2d_periodic": (dict(in_channels=2, out_channels=3, n_dim=2), (2, 2, 9, 11)),
    # mix_derivatives=False: groups = in_channels
    "diff_conv2d_reflect_groups": (
        dict(in_channels=4, out_channels=4, n_dim=2, kernel_size=5, groups=4, padding="reflect"),
        (2, 4, 12, 10),
    ),
    "diff_conv2d_zeros": (dict(in_channels=2, out_channels=3, n_dim=2, padding="zeros"), (2, 2, 9, 11)),
    "diff_conv3d_replicate": (
        dict(in_channels=2, out_channels=2, n_dim=3, groups=2, padding="replicate"),
        (1, 2, 6, 7, 8),
    ),
}
# name -> (EquidistantDiscreteContinuousConv2d kwargs, batch)
DISCO = {
    # LocalNO's default kernel [2, 4] (anisotropic, even radial count), default cutoff
    "disco_conv_aniso_even": (
        dict(in_channels=3, out_channels=4, in_shape=(16, 16), out_shape=(16, 16), kernel_shape=[2, 4],
             domain_length=[2, 2], periodic=True),
        2,
    ),
    # odd radial count, groups, no bias, a stride, a non-square local grid (psi 5 x 3)
    "disco_conv_aniso_odd_groups_stride": (
        dict(in_channels=4, out_channels=6, in_shape=(16, 20), out_shape=(8, 10), kernel_shape=[3, 4],
             domain_length=[2, 5], radius_cutoff=0.3, groups=2, bias=False),
        2,
    ),
    "disco_conv_iso_odd": (
        dict(in_channels=2, out_channels=3, in_shape=(12, 12), out_shape=(12, 12), kernel_shape=[3, 1],
             domain_length=[2, 2], radius_cutoff=0.4),
        2,
    ),
    "disco_conv_iso_even": (
        dict(in_channels=2, out_channels=2, in_shape=(10, 14), out_shape=(10, 14), kernel_shape=[4, 1],
             domain_length=[1, 1.4], radius_cutoff=0.5),
        1,
    ),
}


def disco_f32(kwargs):
    torch.manual_seed(WEIGHT_SEED)
    return EquidistantDiscreteContinuousConv2d(**kwargs)


def disco(kwargs, dtype):
    """The layer in `dtype`: weights drawn in f32, the f64 filter rebuilt in f64."""
    layer = disco_f32(kwargs).to(dtype)
    if dtype == torch.float64:
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            exact = EquidistantDiscreteContinuousConv2d(**kwargs)
        finally:
            torch.set_default_dtype(default)
        layer.local_filter_matrix = exact.local_filter_matrix
    return layer


def made():
    for dtype_name, dtype in DTYPES.items():
        for name, (kwargs, shape) in DIFF.items():
            torch.manual_seed(WEIGHT_SEED)
            layer = FiniteDifferenceConvolution(**kwargs).to(dtype)
            x = torch.randn(shape, generator=torch.Generator().manual_seed(INPUT_SEED)).to(dtype)
            with torch.no_grad():
                out = {"input": x, "output": layer(x, GRID_WIDTH)}
            out.update({f"param.{k}": v for k, v in layer.named_parameters()})
            meta = {"config": name, "dtype": dtype_name, "layer": "FiniteDifferenceConvolution",
                    "kwargs": kwargs, "grid_width": GRID_WIDTH, "input_shape": list(shape),
                    "seeds": {"weights": WEIGHT_SEED, "input": INPUT_SEED}, **provenance()}
            yield f"{name}_{dtype_name}", finish(out, dtype), meta
        for name, (kwargs, batch) in DISCO.items():
            layer = disco(kwargs, dtype)
            shape = (batch, kwargs["in_channels"], *kwargs["in_shape"])
            x = torch.randn(shape, generator=torch.Generator().manual_seed(INPUT_SEED)).to(dtype)
            with torch.no_grad():
                out = {"input": x, "output": layer(x), "filter": layer.get_local_filter_matrix()}
            out.update({f"param.{k}": v for k, v in layer.named_parameters()})
            meta = {"config": name, "dtype": dtype_name, "layer": "EquidistantDiscreteContinuousConv2d",
                    "kwargs": kwargs, "input_shape": list(shape),
                    "filter": "f32 as main builds it" if dtype == torch.float32 else "rebuilt in f64",
                    "seeds": {"weights": WEIGHT_SEED, "input": INPUT_SEED}, **provenance()}
            yield f"{name}_{dtype_name}", finish(out, dtype), meta


if __name__ == "__main__":
    fixtures.main(made())
