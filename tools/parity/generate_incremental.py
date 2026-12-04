"""Write the incremental-schedule parity fixture from neuraloperator 2.0.0 (library CM1.7c).

`tests/fixtures/parity/incremental_f32.npz` with a `.json` sidecar. For each mode case of
`MODE_CASES`, a real 2.0.0 `FNO` and `IncrementalFNOTrainer` driven epoch by epoch on fixed
inputs: layer 0's weight set from a fixed draw (`<case>.weight`, (epochs, in, out, *max,
2), centred, the trailing axis (re, im); gradient cases only), then
`incremental_update(loss)` with `<case>.loss[e]`; `<case>.n_modes` (epochs, d) is layer 0's
stored `n_modes` after each epoch, and `<case>.ratio` (decisions · d,) the explained-variance
ratios of the gradient decisions, in order: 2.0.0 computes each decision once per axis, the
same value d times. `resolution.*`: 2.0.0's
`IncrementalDataProcessor` in training mode, `BATCHES` `preprocess` calls per epoch;
`resolution.schedule` (epochs, 2) the rate and resolution after each epoch,
`resolution.{x,y}.<e>` the last batch's tensors after `preprocess` (channels-first).
Integers are stored as f32 (`NpzFileReader` reads f32/f64 only). f32 only: the schedules
are integer decisions, and 2.0.0's weights are complex64.

    uv run python generate_incremental.py            # write the fixture
    uv run python generate_incremental.py --check    # regenerate in memory, compare bit for bit
"""

import argparse
import sys
import warnings

import torch
import neuralop.training.incremental as incremental
from neuralop.data.transforms.data_processors import IncrementalDataProcessor
from neuralop.models import FNO
from neuralop.training.incremental import IncrementalFNOTrainer

from generate_losses import emit, finish, provenance

EXPLAINED_VARIANCE = incremental.compute_explained_variance
SEED = 17
EPOCHS = 12
# name -> (n_modes, max_n_modes, hidden, trainer kwargs); the loss cases' losses are LOSSES
MODE_CASES = {
    "loss_gap_2d": ((4, 4), (8, 8), 4, dict(incremental_loss_gap=True, incremental_loss_eps=1e-3)),
    # 2.0.0 halves the stored last axis again on each update: the modes shrink
    "loss_gap_1d": ((16,), (24,), 4, dict(incremental_loss_gap=True, incremental_loss_eps=1e-3)),
    "grad_2d": (
        (4, 4),
        (8, 8),
        6,
        dict(
            incremental_grad=True,
            incremental_grad_eps=0.1,
            incremental_buffer=2,
            incremental_grad_max_iter=2,
        ),
    ),
    # buffer above the modes: compute_explained_variance's negative slice
    "grad_1d": (
        (8,),
        (12,),
        4,
        dict(
            incremental_grad=True,
            incremental_grad_eps=0.9,
            incremental_buffer=5,
            incremental_grad_max_iter=1,
        ),
    ),
}
# Dyadic, so f32 stores them exactly: gaps 0.5, 2^-11 (≤ ε), 0.25, 2^-10 (≤ ε), 0, 0.25, ...
LOSSES = [1.0, 0.5, 0.5 - 2**-11, 0.25, 0.25 - 2**-10, 0.25 - 2**-10, 0.0, 0.5, 0.5 + 2**-11,
          0.375, 0.375, 0.3125]
RATES = [4, 2, 1]
RESOLUTION = 17
EPOCH_GAP = 3
BATCHES = 2
X_SHAPE = (2, 1, 17, 17)


def mode_case(name, n_modes, max_n_modes, hidden, kwargs, gen):
    model = FNO(
        n_modes=n_modes,
        max_n_modes=max_n_modes,
        in_channels=1,
        out_channels=1,
        hidden_channels=hidden,
        n_layers=2,
    )
    trainer = IncrementalFNOTrainer(model, n_epochs=EPOCHS, **kwargs)
    conv = model.fno_blocks.convs[0]
    grad = kwargs.get("incremental_grad", False)
    ratios = []
    if grad:
        # recorded through the module global grad_explained calls
        def record(frequency_max, s):
            r = EXPLAINED_VARIANCE(frequency_max, s)
            ratios.append(r)
            return r

        incremental.compute_explained_variance = record
    weights, modes = [], []
    try:
        # per-output-channel scales that change every epoch, so decisions go both ways
        for e in range(EPOCHS):
            if grad:
                scale = torch.rand(hidden, generator=gen) ** 3 * 4
                w = torch.randn(conv.weight.shape, dtype=torch.cfloat, generator=gen)
                w = w * scale.view(1, hidden, *([1] * len(n_modes)))
                with torch.no_grad():
                    conv.weight.tensor.copy_(w)
                weights.append(torch.view_as_real(w))
            trainer.incremental_update(LOSSES[e])
            modes.append(list(conv.n_modes))
    finally:
        incremental.compute_explained_variance = EXPLAINED_VARIANCE
    out = {f"{name}.n_modes": torch.tensor(modes, dtype=torch.float32)}
    if not grad:
        losses = torch.tensor(LOSSES, dtype=torch.float64)
        assert torch.equal(losses.float().double(), losses), "the losses must be exact in f32"
        out[f"{name}.loss"] = losses.float()
    else:
        out[f"{name}.weight"] = torch.stack(weights)
        out[f"{name}.ratio"] = torch.stack([torch.as_tensor(r) for r in ratios]).float()
    return out


def resolution_case(gen):
    x = torch.randn(X_SHAPE, generator=gen)
    y = torch.randn(X_SHAPE, generator=gen)
    proc = IncrementalDataProcessor(
        subsampling_rates=RATES,
        dataset_resolution=RESOLUTION,
        dataset_indices=[2, 3],
        epoch_gap=EPOCH_GAP,
    )
    proc.train()
    out = {"resolution.x": x, "resolution.y": y}
    schedule = []
    for e in range(EPOCHS):
        proc.epoch = e
        for _ in range(BATCHES):
            data = proc.preprocess({"x": x.clone(), "y": y.clone()})
        schedule.append([proc.current_sub, proc.current_res])
        out[f"resolution.x.{e}"] = data["x"]
        out[f"resolution.y.{e}"] = data["y"]
    out["resolution.schedule"] = torch.tensor(schedule, dtype=torch.float32)
    return out


def arrays():
    gen = torch.Generator().manual_seed(SEED)
    out = {}
    for name, (n_modes, max_n_modes, hidden, kwargs) in MODE_CASES.items():
        out.update(mode_case(name, n_modes, max_n_modes, hidden, kwargs, gen))
    out.update(resolution_case(gen))
    return finish(out, torch.float32)


def sidecar():
    return {
        "config": "incremental",
        "dtype": "f32",
        "seed": SEED,
        "epochs": EPOCHS,
        "losses": LOSSES,
        "mode_cases": {
            k: {"n_modes": list(n), "max_n_modes": list(m), "hidden_channels": h, **kw}
            for k, (n, m, h, kw) in MODE_CASES.items()
        },
        "model": "neuralop.models.FNO(n_modes, max_n_modes, in_channels=1, out_channels=1, "
        "hidden_channels, n_layers=2); IncrementalFNOTrainer(model, n_epochs, **kwargs)",
        "resolution": {
            "subsampling_rates": RATES,
            "dataset_resolution": RESOLUTION,
            "dataset_indices": [2, 3],
            "epoch_gap": EPOCH_GAP,
            "batches_per_epoch": BATCHES,
            "x_shape": list(X_SHAPE),
        },
        "keys": "<case>.n_modes (epochs, d); loss cases <case>.loss; gradient cases "
        "<case>.weight (epochs, in, out, *max, 2), <case>.ratio (decisions · d,); resolution.{x,y}, "
        "resolution.schedule (epochs, 2: rate, resolution), resolution.{x,y}.<epoch>",
        **provenance(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed fixture")
    check = ap.parse_args().check
    torch.use_deterministic_algorithms(True)
    warnings.simplefilter("ignore")
    ok = emit("incremental_f32", arrays(), sidecar(), check)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
