"""Train neuraloperator 2.0.0's side of CM1.8's training parity on the 2D Poisson baseline.

Reads only the file `poisson_parity export` writes (the crate's encoded inputs, physical
targets and target normaliser), and trains one arm with one seed:

- arm a: the crate's FNO (`generate.py`'s `CrateFNO`: modes 12 × 12 per corner, width 32,
  4 layers) from the crate's initial distributions, with torch's Adam (lr 1e-3, coupled
  L2 decay 1e-4);
- arm b: 2.0.0's `FNO(n_modes=(24, 22), in_channels=1, out_channels=1,
  hidden_channels=32)` at its defaults and its own initialisation, with 2.0.0's `AdamW`
  (lr 1e-3, decay 1e-4, eps 1e-6, `correct_bias`).

Both as the crate's trainer: batch 20 shuffled each epoch, the loss the batch sum of the
relative L² of the decoded output against the physical target, Burn's cosine per step
from 1e-3 to 1e-5 over every step of the run (the rate set before each step), and each
epoch ending with the test pass (the per-sample mean relative L²). The run directory gets
`metrics.csv` (the crate's columns), `predictions.npz` (the decoded test predictions,
f64), `costs.json` and `config.json`.

    uv run --project tools/parity/train python tools/parity/train/train_poisson.py \\
        --arm a --seed 42 --epochs 500 --data runs/cm1-8_data.npz --out runs/neuralop_a_s42
"""

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import neuralop
import numpy as np
import torch
from neuralop.models import FNO
from neuralop.training import AdamW

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import CrateFNO  # noqa: E402  (arm A's model, tested by the fno2d_crate fixture)

BATCH_SIZE = 20
LEARNING_RATE = 1e-3
MIN_LR = 1e-5
WEIGHT_DECAY = 1e-4
HEADER = "epoch,train_mse,train_l2,test_l2,current_lr,epoch_time_s\n"


def cosine(step, total):
    """Burn's `CosineAnnealingLrScheduler`: the rate of the `step`-th call (from 0)."""
    return MIN_LR + 0.5 * (LEARNING_RATE - MIN_LR) * (1.0 + math.cos(step / total * math.pi))


def model_and_optimiser(arm):
    """The arm's model (seeded by the caller) and optimiser."""
    if arm == "a":
        model = CrateFNO(modes=(12, 12), in_channels=1, out_channels=1, hidden_channels=32, n_layers=4)
        # the crate's spectral init, Li et al.'s U(0, 1/(I·O)) per part; torch's Linear and
        # Conv1d defaults are Burn's, U(±1/√fan_in)
        with torch.no_grad():
            for conv in model.convs:
                for w in conv.weight:
                    t = w.tensor
                    torch.view_as_real(t).uniform_(0.0, 1.0 / (t.shape[0] * t.shape[1]))
        return model, lambda p: torch.optim.Adam(p, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model = FNO(n_modes=(24, 22), in_channels=1, out_channels=1, hidden_channels=32)
    return model, lambda p: AdamW(p, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def rel_l2(pred, target):
    """Per-sample relative L² over the flattened grid, `[batch]`."""
    diff = (pred - target).flatten(1).norm(dim=1)
    return diff / target.flatten(1).norm(dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["a", "b"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    with np.load(args.data) as f:
        x_train, y_train, x_test, y_test = (
            torch.from_numpy(f[k]).to(device) for k in ("x_train", "y_train", "x_test", "y_test")
        )
        y_mean, y_std, y_eps = f["y_mean"], f["y_std"], float(f["y_eps"][0])
    x_train, x_test = x_train.unsqueeze(1), x_test.unsqueeze(1)
    # the crate's `FlatDecoder`: mean and std cast to f32, eps added on the device
    mean32 = torch.from_numpy(y_mean).float().to(device)
    scale32 = torch.from_numpy(y_std).float().to(device) + y_eps

    def decode(out):
        return out[:, 0] * scale32 + mean32

    torch.manual_seed(args.seed)
    model, make_optimiser = model_and_optimiser(args.arm)
    model = model.to(device)
    optimiser = make_optimiser(model.parameters())
    shuffle = torch.Generator().manual_seed(args.seed)
    n_train = x_train.shape[0]
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    total = args.epochs * steps_per_epoch

    args.out.mkdir(parents=True, exist_ok=False)
    n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    config = {
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "n_params_real": n_params,
        "device": f"{device} ({torch.cuda.get_device_name(device) if cuda else platform.processor()})",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "neuraloperator": neuralop.__version__,
            "numpy": np.__version__,
        },
        "data": str(args.data),
        "started_unix": time.time(),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics = (args.out / "metrics.csv").open("w")
    metrics.write(HEADER)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    step = 0
    train_start = time.perf_counter()
    for epoch in range(args.epochs):
        sync()
        epoch_start = time.perf_counter()
        model.train()
        # summed on the device, as the crate's trainer, so no step waits for the host
        mse_sum, l2_sum = torch.zeros((), device=device), torch.zeros((), device=device)
        for idx in torch.randperm(n_train, generator=shuffle).split(BATCH_SIZE):
            idx = idx.to(device)
            lr = cosine(step, total)
            for group in optimiser.param_groups:
                group["lr"] = lr
            out = decode(model(x_train[idx]))
            loss = rel_l2(out, y_train[idx]).sum()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            step += 1
            mse_sum += ((out.detach() - y_train[idx]) ** 2).mean()
            l2_sum += loss.detach()
        mse_sum, l2_sum = mse_sum.item(), l2_sum.item()
        model.eval()
        with torch.no_grad():
            test_l2 = sum(
                rel_l2(decode(model(x)), y).sum().item()
                for x, y in zip(x_test.split(BATCH_SIZE), y_test.split(BATCH_SIZE))
            ) / x_test.shape[0]
        sync()
        epoch_time = time.perf_counter() - epoch_start
        metrics.write(
            f"{epoch},{mse_sum / steps_per_epoch},{l2_sum / n_train},{test_l2},{lr},{epoch_time}\n"
        )
        metrics.flush()
        print(f"epoch {epoch}: train_l2 {l2_sum / n_train:.4e}, test_l2 {test_l2:.4e}, {epoch_time:.2f} s")
    training_time = time.perf_counter() - train_start
    metrics.close()

    with torch.no_grad():
        out = torch.cat([model(x) for x in x_test.split(BATCH_SIZE)])[:, 0]
    # the crate's `predict_poisson`: the f32 output decoded in f64
    pred = out.double().cpu().numpy() * (y_std + y_eps) + y_mean
    np.savez(args.out / "predictions.npz", predictions=pred)
    costs = {
        "training_time_s": training_time,
        "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        "optimisation_steps": step,
    }
    (args.out / "costs.json").write_text(json.dumps(costs, indent=2) + "\n")
    print(f"run written to {args.out}")


if __name__ == "__main__":
    main()
