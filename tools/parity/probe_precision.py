"""Library CM1.7e: neuraloperator 2.0.0's own half precision against its f32, on cuda.

The yardstick for the crate's `half` and `mixed` blocks (spikes/half/REPORT.md): the same
FNO as the Rust spike (2D, 16 channels, 4 layers, 8x8 modes), its f32 weights shared by
every arm, D3's error max|a - e| / max|e| against the f32 output. torch runs neither
`half` nor `mixed` on the CPU (2026-12-07: "Unsupported dtype Half"), so this needs cuda.
Run on the VM with tools/parity/train's environment (spikes/half/vm.sh).
"""

import copy
import os

import torch
from neuralop.models import FNO
from neuralop.layers.spectral_convolution import SpectralConv

# torch.autocast's default dtype per device type.
AUTOCAST = {"cuda": "fp16", "cpu": "bf16", "mps": "fp16"}


def d3(a, e):
    a, e = a.detach().cpu().double(), e.detach().cpu().double()
    return ((a - e).abs().max() / e.abs().max()).item()


def fno(precision):
    return FNO(n_modes=(8, 8), in_channels=1, out_channels=1, hidden_channels=16,
               n_layers=4, fno_block_precision=precision)


def row(name, f):
    try:
        print(f"| {name} | {f():.2e} |")
    except Exception as err:  # each probe's failure is a finding
        print(f"| {name} | error: {str(err).splitlines()[0][:120]} |")


def main():
    dev = torch.device(os.environ.get("DEVICE", "cuda"))  # DEVICE=mps: a local smoke run
    torch.manual_seed(7)
    full = fno("full").to(dev)
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev}\n")
    print("| probe | D3 error vs f32 |")
    print("|---|---|")
    for s in (32, 64):
        x = torch.randn(4, 1, s, s, device=dev)
        e = full(x)
        for p in ("half", "mixed"):
            def f(p=p, x=x, e=e):
                m = fno(p).to(dev)
                m.load_state_dict(full.state_dict())
                return d3(m(x).float(), e)
            row(f"FNO 2D forward `{p}`, {s}^2", f)
        row(f"FNO 2D forward under autocast ({AUTOCAST[dev.type]}), {s}^2",
            lambda x=x, e=e: d3(_autocast(full, x, dev).float(), e))

    sc = SpectralConv(8, 8, n_modes=(16,)).to(dev)
    x = torch.randn(4, 8, 64, device=dev)
    e = sc(x)
    for p in ("half", "mixed"):
        def f(p=p):
            m = SpectralConv(8, 8, n_modes=(16,), fno_block_precision=p).to(dev)
            m.load_state_dict(sc.state_dict())
            return d3(m(x).float(), e)
        row(f"SpectralConv 1D `{p}`", f)

    # One SGD step (linear in the gradient; Adam's first step is close to lr * sign(g)),
    # with 2.0.0's Trainer(mixed_precision=True)'s autocast on the forward and the loss, no
    # GradScaler: the loss decrease, evaluated in f32, against f32's step.
    x, y = torch.randn(4, 1, 32, 32, device=dev), torch.randn(4, 1, 32, 32, device=dev)

    def step(autocast):
        m = copy.deepcopy(full)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        with torch.autocast(dev.type, enabled=autocast):
            loss = ((m(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            l0 = ((full(x) - y) ** 2).mean().item()
            return l0 - ((m(x) - y) ** 2).mean().item()

    e = step(False)
    print(f"\nf32's one-step loss decrease: {e:.3e}\n")
    row(f"one SGD step under autocast ({AUTOCAST[dev.type]}): loss decrease", lambda: abs(step(True) - e) / abs(e))


def _autocast(m, x, dev):
    with torch.autocast(dev.type):
        return m(x)


if __name__ == "__main__":
    main()
