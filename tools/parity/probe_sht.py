"""Library CM3.1: torch_harmonics' scalar transforms, the reference of spikes/sht.

Writes one .npz per case into the directory given (uncommitted, e.g. target/sht): the input
grid's nodes and weights and the tables in f64, and inputs with their f64 outputs; `torch_f32` holds torch's own f32 errors
(D3's max|a - e| / max|e|) for the forward and inverse transforms and the gradient. With
`--time` it prints CPU timings instead.

    uv run --locked --project tools/parity python -I tools/parity/probe_sht.py target/sht [--time]
"""

import os
import sys
import time

import numpy as np
import torch
from torch_harmonics import InverseRealSHT, RealSHT
from torch_harmonics.quadrature import clenshaw_curtiss_weights, legendre_gauss_weights

EQ, GL = "equiangular", "legendre-gauss"
# name: input (nlat, nlon), its grid, (lmax, mmax), output (nlat, nlon), its grid
CASES = {
    "eq_32x64": ((32, 64), EQ, (32, 16), (32, 64), EQ),
    "gl_32x64_every_order": ((32, 64), GL, (32, 33), (32, 64), GL),
    "eq_33x64_odd": ((33, 64), EQ, (17, 17), (33, 64), EQ),
    "eq_64x128_to_gl_32x64": ((64, 128), EQ, (32, 16), (32, 64), GL),
    "eq_181x360": ((181, 360), EQ, (90, 90), (181, 360), EQ),  # not powers of two
    "eq_256x512": ((256, 512), EQ, (256, 128), (256, 512), EQ),  # main's shallow-water grid
}
# (nlat, nlon), (lmax, mmax); the Rust side's TIMINGS
TIMINGS = [((32, 64), (32, 16)), ((64, 128), (64, 32)), ((128, 256), (128, 64)),
           ((256, 512), (64, 32)), ((256, 512), (256, 128))]


def d3(a, e):
    return ((a.double() - e).abs().max() / e.abs().max()).item()


def run(sht, isht, x, c):
    """sht(x), isht(c) and the gradient of ½‖isht(sht(x))‖² with respect to x."""
    coef, y = sht(x), isht(c)
    x = x.clone().requires_grad_()
    (0.5 * isht(sht(x)).square().sum()).backward()
    return coef, y, x.grad


def write(out, name, case, rng):
    size, grid, modes, out_size, out_grid = case
    sht = RealSHT(*size, *modes, grid=grid)
    isht = InverseRealSHT(*out_size, *modes, grid=out_grid)
    x = torch.randn(2, 3, *size, dtype=torch.float64, generator=rng)
    # every entry random: the imaginary part at m = 0 and the entries with l < m must not count
    c = torch.randn(2, 3, *modes, dtype=torch.complex128, generator=rng)
    coef, y, grad = run(sht, isht, x, c)
    f32 = run(sht, isht, x.float(), c.to(torch.complex64))
    errs = [d3(torch.view_as_real(f32[0]), torch.view_as_real(coef)), d3(f32[1], y), d3(f32[2], grad)]
    # RealSHT's own nodes and weights, north first as its tables are
    cost, w = (legendre_gauss_weights if grid == GL else clenshaw_curtiss_weights)(size[0], -1, 1)
    np.savez(
        os.path.join(out, name + ".npz"),
        sizes=np.array([*size, grid == GL, *modes, *out_size, out_grid == GL], dtype=np.float64),
        cost=cost[::-1].copy(), w=w[::-1].copy(), weighted=sht.weights.numpy(), pct=isht.pct.numpy(),
        x=x.numpy(), coef_re=coef.real.numpy(), coef_im=coef.imag.numpy(),
        c_re=c.real.numpy(), c_im=c.imag.numpy(), y=y.numpy(), grad=grad.numpy(),
        torch_f32=np.array(errs),
    )


def best_ms(f, reps=20):
    for _ in range(3):
        f()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return 1e3 * min(times)


def timings():
    print(f"torch {torch.__version__}, CPU, {torch.get_num_threads()} threads, f32, batch 4, "
          f"32 channels; load average {os.getloadavg()[0]:.1f}\n")
    print("| grid | l × m | set-up ms | sht ms | isht ms | both, forward + backward ms |")
    print("|---|---|---|---|---|---|")
    for size, modes in TIMINGS:
        t = time.perf_counter()
        sht, isht = RealSHT(*size, *modes).float(), InverseRealSHT(*size, *modes).float()
        setup = 1e3 * (time.perf_counter() - t)
        x = torch.randn(4, 32, *size)
        with torch.no_grad():
            c = sht(x)
            a, b = best_ms(lambda: sht(x)), best_ms(lambda: isht(c))
        x.requires_grad_()
        g = best_ms(lambda: torch.autograd.grad(isht(sht(x)).sum(), x))
        print(f"| {size[0]}×{size[1]} | {modes[0]}×{modes[1]} | {setup:.0f} | {a:.2f} | {b:.2f} | {g:.2f} |")


def main():
    if "--time" in sys.argv:
        return timings()
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rng = torch.Generator().manual_seed(0)
    for name, case in CASES.items():
        write(out, name, case, rng)
        print("wrote", name)


if __name__ == "__main__":
    main()
