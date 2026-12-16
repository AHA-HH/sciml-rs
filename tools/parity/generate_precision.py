"""Write the half-precision parity fixtures from neuraloperator main (library CM1.7g; at main's
a6648ee since CM2.0b2).

Main's `fno_block_precision` `"half"` and `"mixed"`, which torch runs only on cuda: the
centred `SpectralConv` in 1D and the `FNO` in 2D. Each model is built and its input drawn on
the CPU with generate.py's seeds (f32 weights, as `"full"`), then run on cuda in eval under
`torch.no_grad`; the output is cast to f32. `output_full` is the same model in `"full"` on
cuda, for the record (main's own half error). The format is generate.py's (README.md).
Run on the VM, from the repository's root, in this directory's locked environment with torch's
cu128 build (docs/operators/tasks/CM2.0b2.md; `train/`'s cuda environment is 2.0.0's):

    uv export -q --locked --project tools/parity --no-hashes --no-emit-package torch -o target/req.txt
    uv venv --python 3.12 target/parity-cuda
    uv pip install --python target/parity-cuda --torch-backend cu128 -r target/req.txt torch==2.9.0
    target/parity-cuda/bin/python tools/parity/generate_precision.py [--check]
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import copy  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import fixtures  # noqa: E402  (this directory is on sys.path when run as a script)
from fixtures import MAX_PARAMS, PREFIX, platform_name, versions  # noqa: E402
from generate import CONFIGS, INPUT_SEED, WEIGHT_SEED  # noqa: E402
from neuralop.layers.spectral_convolution import SpectralConv  # noqa: E402

# name -> (model class, kwargs, input shape). Power-of-two grids: cuFFT runs half only there.
MODELS = {
    "spectral_conv1d": (SpectralConv, dict(in_channels=4, out_channels=4, n_modes=(16,)), (2, 4, 64)),
    "fno2d": CONFIGS["fno2d"],
}
PRECISIONS = ("half", "mixed")


def build(cls, kwargs, shape, precision):
    """The seeded model in `precision` and the input, on the CPU (generate.py's draws)."""
    torch.manual_seed(WEIGHT_SEED)
    model = cls(**kwargs, fno_block_precision=precision).eval()
    x = torch.randn(shape, generator=torch.Generator().manual_seed(INPUT_SEED))
    return model, x


def forward(model, x, dev):
    with torch.no_grad():
        return copy.deepcopy(model).to(dev)(x.to(dev)).float().cpu()


def fixtures_all(dev):
    """The half and mixed fixtures of each model, run on `dev`."""
    for stem, (cls, kwargs, shape) in MODELS.items():
        full, _ = build(cls, kwargs, shape, "full")
        for precision in PRECISIONS:
            model, x = build(cls, kwargs, shape, precision)
            # The same draws: the precision changes no weight.
            for (k, a), b in zip(full.state_dict().items(), model.state_dict().values()):
                assert not torch.is_tensor(a) or torch.equal(a, b), k
            y = forward(model, x, dev)
            assert torch.equal(y, forward(model, x, dev)), "cuda rerun differs"
            data = {"input": x.numpy(), "output": y.numpy(), "output_full": forward(full, x, dev).numpy()}
            complex_names = []
            for k, v in model.state_dict().items():
                if not torch.is_tensor(v):
                    continue  # `_metadata`
                if v.is_complex():
                    complex_names.append(k)
                    v = torch.view_as_real(v)
                data[PREFIX + k] = v.detach().numpy()
            bad = {k: a.dtype for k, a in data.items() if a.dtype != np.float32}
            assert not bad, f"arrays not f32: {bad}"
            n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
            assert n_params <= MAX_PARAMS, n_params
            name = f"{stem}_{precision}"
            meta = {
                "config": name,
                "model": cls.__name__,
                "kwargs": {**kwargs, "fno_block_precision": precision},
                "dtype": "f32",
                "weight_seed": WEIGHT_SEED,
                "input_seed": INPUT_SEED,
                "input_shape": list(shape),
                "n_params_real": n_params,
                "param_prefix": PREFIX,
                "complex_params": complex_names,
                "complex_layout": "trailing axis of 2: (real, imag), torch.view_as_real",
                "mode": f"eval, torch.no_grad, {torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev}; output cast to f32",
                "output_full": "the same model in fno_block_precision='full', on the same device",
                "versions": {**versions(), "cuda": torch.version.cuda},
                "platform": platform_name(),
            }
            e = data["output_full"]
            err = np.abs(data["output"] - e).max() / np.abs(e).max()
            print(f"{name}_f32: P = {n_params}; neuralop's {precision} {err:.2e} from its f32")
            yield f"{name}_f32", data, meta


if __name__ == "__main__":
    # Warn only: a cuFFT op without a flagged deterministic version must not stop the run; the
    # rerun in `fixtures_all` asserts the bits.
    torch.use_deterministic_algorithms(True, warn_only=True)
    fixtures.main(fixtures_all(torch.device(os.environ.get("DEVICE", "cuda"))))  # DEVICE=mps: a local smoke of `mixed`
