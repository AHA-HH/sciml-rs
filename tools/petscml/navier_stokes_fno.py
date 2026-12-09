"""Replication CP4.1: PETScML's Navier-Stokes FNO case (Zampini et al. 2024, §4.1.2) in their library.

Li et al.'s nu = 1e-3 vorticity `u` `[N, 64, 64, 50]`, `fourier_3d.py`'s split (the first 1,000
samples train, the last 200 test; steps 0-9 in, 10-49 out); `fourier_3d.py`'s `FNO3d` (commit
fd7b0ded5370, 2021-08-16; modes 8, width 20; 6,558,537 parameters as built) through PETScML's
PyTorch backend (`TorchModel`), with PyTorch's default initialisation (`torch.manual_seed`, f32
on the CPU as Li's script, then f64); eq. 6's loss, eq. 7's metric; one solver per run, f64:

- `ref`: Optax AdamW (weight decay 1e-4), batch 10, lr 1e-3 halved every 100 epochs;
- `tr-gn`, `ls-gn` (SNES on PETScML's Gauss-Newton product) and `l-bfgs` (TAO `blmvm`), full
  batch in `--chunk`-sized minibatches that PETScML's `Model` averages, with the paper's options
  (`demo/options/pasc.py`). No exact-Hessian solver: the paper's ran out of memory.

Two changes to `fourier_3d.py`, neither to its function or initial values (CP4.1's plan):
the spectral weights are stored as their real views (`TorchFunction` flattens real parameters
only), and the four `BatchNorm3d(20)` that `forward` never calls are removed before PETScML
sees the model (an unused parameter has no gradient, which `TorchModel` cannot flatten), so
6,558,377 parameters train.

    python navier_stokes_fno.py --solver tr-gn --steps 5 --data <file.mat> --runs <dir>
    python navier_stokes_fno.py --smoke --data <file.mat> --n-train 20 --n-test 10   # no PETSc

Every step is written in the shared run layout through `burgers_fno.py`'s writer and monitor.
Everything but `main` runs without PETSc (`test_navier_stokes_fno.py`).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from torch import nn

import burgers_fno as bf

N_TRAIN, N_TEST, S, T_IN, T_OUT = 1000, 200, 64, 10, 40
MODES, WIDTH, LAYERS = 8, 20, 4
# The paper's count: `fourier_3d.py`'s model as built, its four unused BatchNorm3d(20) included
PARAM_COUNT = 6_558_537
TRAINED_PARAM_COUNT = PARAM_COUNT - LAYERS * 2 * WIDTH  # without them: 6,558,377 (CP4.3)
REF_BATCH = 10
CHUNK = 50  # the full-batch solvers' minibatch: memory only, the mean is the full batch's
SOLVERS = ('ref', 'tr-gn', 'ls-gn', 'l-bfgs')
PROJECTION_LAYERS = ('fno.fc1.weight', 'fno.fc2.weight')
EPS = 1e-5  # utilities3.UnitGaussianNormalizer's


# --- fourier_3d.py's model (fd7b0ded5370), as written but for the two changes above ----------


class SpectralConv3d(nn.Module):
    """Li's `SpectralConv3d`; each complex weight stored as its real view `[..., 2]`."""

    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        self.scale = 1 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2, modes3)
        # Li's four cfloat draws in Li's order, kept as real views
        self.weights1 = nn.Parameter(self._draw(shape))
        self.weights2 = nn.Parameter(self._draw(shape))
        self.weights3 = nn.Parameter(self._draw(shape))
        self.weights4 = nn.Parameter(self._draw(shape))

    def _draw(self, shape):
        return torch.view_as_real(self.scale * torch.rand(*shape, dtype=torch.cfloat)).clone()

    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x,y,t ), (in_channel, out_channel, x,y,t) -> (batch, out_channel, x,y,t)
        return torch.einsum('bixyz,ioxyz->boxyz', input, torch.view_as_complex(weights))

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        # Li's `dtype=torch.cfloat`, here the transform's (complex128 in f64)
        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            x.size(-3),
            x.size(-2),
            x.size(-1) // 2 + 1,
            dtype=x_ft.dtype,
            device=x.device,
        )
        m1, m2, m3 = self.modes1, self.modes2, self.modes3
        out_ft[:, :, :m1, :m2, :m3] = self.compl_mul3d(x_ft[:, :, :m1, :m2, :m3], self.weights1)
        out_ft[:, :, -m1:, :m2, :m3] = self.compl_mul3d(x_ft[:, :, -m1:, :m2, :m3], self.weights2)
        out_ft[:, :, :m1, -m2:, :m3] = self.compl_mul3d(x_ft[:, :, :m1, -m2:, :m3], self.weights3)
        out_ft[:, :, -m1:, -m2:, :m3] = self.compl_mul3d(x_ft[:, :, -m1:, -m2:, :m3], self.weights4)

        return torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))


class FNO3d(nn.Module):
    """Li's `FNO3d`, as written (the bn layers included): input `(batch, x, y, t=40, c=10)`,
    output `(batch, x, y, t, 1)`."""

    def __init__(self, modes1, modes2, modes3, width):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.padding = 6  # pad the domain if input is non-periodic
        self.fc0 = nn.Linear(13, self.width)

        self.conv0 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv1 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv2 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv3 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)
        self.bn0 = torch.nn.BatchNorm3d(self.width)
        self.bn1 = torch.nn.BatchNorm3d(self.width)
        self.bn2 = torch.nn.BatchNorm3d(self.width)
        self.bn3 = torch.nn.BatchNorm3d(self.width)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)
        x = x.permute(0, 4, 1, 2, 3)
        x = F.pad(x, [0, self.padding])  # pad the domain if input is non-periodic

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x[..., : -self.padding]
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    def get_grid(self, shape, device):
        # f32 as Li's (`dtype=torch.float`), promoted by the cat in an f64 model
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(np.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)


def build_fno(seed):
    """`FNO3d(8, 8, 8, 20)` as `fourier_3d.py` builds it: `torch.manual_seed(seed)` (its 0 is
    Li's), f32 on the CPU, then cast to f64; the bn layers still in."""
    torch.manual_seed(seed)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)  # PETScML sets f64; Li's draws are f32
    try:
        fno = FNO3d(MODES, MODES, MODES, WIDTH)
    finally:
        torch.set_default_dtype(default)
    return fno.double()


def drop_unused_batch_norms(fno):
    """Removes `bn0`-`bn3`, which `forward` never calls (CP4.1's plan, question 1)."""
    for i in range(LAYERS):
        delattr(fno, f'bn{i}')
    return fno


def count_params(model):
    """`utilities3.count_params`: every parameter's entries, a complex one counted as 2."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


# --- Data ----------------------------------------------------------------------------------


class UnitGaussianNormalizer:
    """`utilities3.UnitGaussianNormalizer`: pointwise mean and unbiased std over the samples,
    `eps` added to the std; f64."""

    def __init__(self, x, eps=EPS):
        self.mean = x.mean(0)
        self.std = x.std(0, ddof=1)
        self.eps = eps

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x):
        return x * (self.std + self.eps) + self.mean


def load_navier_stokes(path, n_train=N_TRAIN, n_test=N_TEST):
    """`fourier_3d.py`'s split of `u` `[N, S, S, >= 50]` (a MAT v5 file): train the first
    `n_train` samples, test the last `n_test`. Returns `((a_train, y_train), (a_test, y_test),
    y_normalizer)`: inputs the first 10 steps encoded by the train inputs' normaliser,
    `[n, S, S, 10]`; targets the next 40 physical, flattened to `[n, S·S·40]`; f64."""
    u = scipy.io.loadmat(path, variable_names=['u'])['u']
    if u.ndim != 4 or u.shape[3] < T_IN + T_OUT:
        raise ValueError(f'{path}: u is {u.shape}, not [N, S, S, >= {T_IN + T_OUT}]')
    if n_train < 2 or n_test < 1 or n_train + n_test > u.shape[0]:
        raise ValueError(f'{n_train} + {n_test} samples asked, {path} has {u.shape[0]}')
    train, test = u[:n_train], u[u.shape[0] - n_test :]

    def split(v):
        a = np.asarray(v[..., :T_IN], np.float64)
        y = np.asarray(v[..., T_IN : T_IN + T_OUT], np.float64)
        return a, y

    (a_tr, y_tr), (a_te, y_te) = split(train), split(test)
    a_normalizer = UnitGaussianNormalizer(a_tr)
    y_normalizer = UnitGaussianNormalizer(y_tr)
    return (
        (a_normalizer.encode(a_tr), y_tr.reshape(n_train, -1)),
        (a_normalizer.encode(a_te), y_te.reshape(n_test, -1)),
        y_normalizer,
    )


class NavierStokesFNO(nn.Module):
    """The model PETScML trains: encoded inputs `[n, S, S, 10]` repeated over the 40 output
    times (`fourier_3d.py`'s `repeat`, done here so the 40x copy is never stored), `fno`, then
    the target normaliser's decode, flattened: `[n, S·S·40]` in physical units, as
    `fourier_3d.py`'s loss sees it. The normaliser is buffers, not parameters."""

    def __init__(self, fno, y_normalizer):
        super().__init__()
        self.fno = fno
        self.register_buffer('y_mean', torch.as_tensor(y_normalizer.mean))
        self.register_buffer('y_scale', torch.as_tensor(y_normalizer.std + y_normalizer.eps))

    def forward(self, a):
        n, s1, s2, t_in = a.shape
        t_out = self.y_mean.shape[-1]
        x = a.reshape(n, s1, s2, 1, t_in).expand(n, s1, s2, t_out, t_in)
        out = self.fno(x).reshape(n, s1, s2, t_out)
        return (out * self.y_scale + self.y_mean).reshape(n, -1)


def build_model(seed, y_normalizer):
    """`NavierStokesFNO` around `build_fno(seed)` without its bn layers; the counts asserted."""
    fno = build_fno(seed)
    assert count_params(fno) == PARAM_COUNT, count_params(fno)
    model = NavierStokesFNO(drop_unused_batch_norms(fno), y_normalizer)
    assert count_params(model) == TRAINED_PARAM_COUNT, count_params(model)
    return model


def params_sha256(model):
    """SHA-256 of every trained parameter's name and f64 bytes, in name order."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().to(torch.float64).contiguous().numpy().tobytes())
    return h.hexdigest()


def flat_params(params):
    """A PETScML parameter dict (torch tensors, the model's order) as one host f64 vector:
    `burgers_fno.Monitor`'s `flatten`."""
    return torch.cat([p.detach().reshape(-1) for p in params.values()]).cpu().numpy()


# --- Loss and metric (eq. 6, eq. 7) on [n, S·S·40] -------------------------------------------


def _rel_sq(pred, y):
    return torch.sum((pred - y) ** 2, dim=-1) / torch.sum(y**2, dim=-1)


def loss_eq6(pred, y):
    """PETScML's eq. 6: the batch mean of the squared relative L² error."""
    return torch.mean(_rel_sq(pred, y))


def metric_eq7(pred, y):
    """PETScML's eq. 7: the mean relative L² error."""
    return torch.mean(torch.sqrt(_rel_sq(pred, y)))


def evaluator(model, data, chunk):
    """`evaluate(params)` for the monitor: `burgers_fno`'s keys (train loss and metric, test
    metric, the output norm ratio, fc1's and fc2's weight norms), the forwards in chunks."""
    (a_tr, y_tr), (a_te, y_te) = data

    def predict(params, a):
        # functional: the model PETScML trains keeps its own parameters
        return torch.cat(
            [
                torch.func.functional_call(model, params, (a[i : i + chunk],))
                for i in range(0, len(a), chunk)
            ]
        )

    def evaluate(params):
        with torch.no_grad():
            p_tr, p_te = predict(params, a_tr), predict(params, a_te)
            ratio = torch.linalg.norm(p_te, dim=-1) / torch.linalg.norm(y_te, dim=-1)
            out = {
                'train_loss': loss_eq6(p_tr, y_tr),
                'train_metric': metric_eq7(p_tr, y_tr),
                'test_metric': metric_eq7(p_te, y_te),
                'output_norm_ratio': torch.mean(ratio),
            }
            for name, col in zip(PROJECTION_LAYERS, bf.PROJECTION_NORM_COLUMNS, strict=True):
                out[col] = torch.linalg.norm(params[name])
        return {k: float(v) for k, v in out.items()}

    return evaluate


# --- The run ---------------------------------------------------------------------------------


def protocol_dlpack(optax_module):
    """Points PETScML's OPTAX wrapper (`petscml.petsc.tao.optax`, its torch branch) at
    DLPack's protocol form. Its `jdl.from_dlpack(tdl.to_dlpack(x))` and
    `tdl.from_dlpack(jdl.to_dlpack(x))` are the legacy capsule calls: jax 0.12.1 refuses a
    capsule and has no `to_dlpack`. With `to_dlpack` the identity, each `from_dlpack` takes
    the tensor itself, the same zero-copy exchange. Only the module's two names change, not
    PETScML's code (CP4.1's plan, question 3)."""

    def identity(x):
        return x

    optax_module.jdl = SimpleNamespace(from_dlpack=jax.dlpack.from_dlpack, to_dlpack=identity)
    optax_module.tdl = SimpleNamespace(
        from_dlpack=torch.utils.dlpack.from_dlpack, to_dlpack=identity
    )


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--solver', choices=SOLVERS)
    p.add_argument('--smoke', action='store_true', help='plain PyTorch AdamW steps, no PETSc')
    p.add_argument('--steps', type=int, default=5, help='full-batch solvers (and --smoke): steps')
    p.add_argument('--epochs', type=int, default=1, help='ref: epochs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--chunk', type=int, default=CHUNK, help='full-batch minibatch (memory)')
    p.add_argument('--n-train', type=int, default=N_TRAIN, help='train samples (fewer: the smoke)')
    p.add_argument('--n-test', type=int, default=N_TEST, help='test samples (fewer: the smoke)')
    p.add_argument(
        '--data', type=Path, required=True, help="Li's nu = 1e-3 u, MAT v5 (ns_V1e-3_N1200_T50.mat)"
    )
    p.add_argument('--runs', type=Path, help='parent of the run directory')
    p.add_argument(
        '--set',
        action='append',
        default=[],
        type=bf.petsc_option,
        metavar='KEY=VALUE',
        help="a PETSc option over pasc.py's (full-batch solvers)",
    )
    p.set_defaults(save_epochs=[])  # burgers_fno.ref_run's option, not offered here
    args = p.parse_args(argv)
    if args.smoke == (args.solver is not None):
        p.error('give --solver or --smoke')
    if args.solver and args.runs is None:
        p.error('--runs is needed with --solver')
    if args.set and args.solver == 'ref':
        p.error('--set is for the full-batch solvers')
    if args.n_train % REF_BATCH:
        p.error(f'--n-train must be a multiple of {REF_BATCH}')
    if args.solver not in (None, 'ref') and args.n_train % args.chunk:
        p.error('--n-train must be a multiple of --chunk (equal minibatches: the full mean)')
    return args


def run_name(args, unix_secs):
    """The run directory's name: solver, the overrides, a non-default chunk, seed."""
    tags = [f'{k}-{v}' for k, v in args.set]
    tags += [] if args.chunk == CHUNK or args.solver == 'ref' else [f'chunk{args.chunk}']
    return '_'.join(
        ['navier_stokes_petscml', args.solver, *tags, f'seed{args.seed}', str(unix_secs)]
    )


def _tensor_dataset(a, y):
    return torch.utils.data.TensorDataset(torch.from_numpy(a), torch.from_numpy(y))


def build_ref(pl, args, model, a, y):
    """REF: `burgers_fno.ref_run` on a `TorchModel` over minibatches of 10, reshuffled per
    epoch by PETScML's seeded `DataLoader`."""
    loader = pl.PreloadLoader(
        pl.DataLoader(_tensor_dataset(a, y), batch_size=REF_BATCH, shuffle=True, seed=args.seed),
        randomized=True,
        to_device='torch',
    )
    tmodel = pl.TorchModel(model, loss_eq6, loader, stochastic=True, batches_per_step=1)
    return bf.ref_run(pl, args, tmodel, len(a), REF_BATCH)


def build_second_order(pl, args, model, a, y, trial_log=None):
    """TR-GN, LS-GN or L-BFGS: `burgers_fno.second_order_run` on a `TorchModel` whose full
    batch is `len(a) / chunk` equal minibatches (PETScML averages them: the full-batch mean)."""
    loader = pl.PreloadLoader(
        pl.DataLoader(_tensor_dataset(a, y), batch_size=args.chunk, shuffle=False),
        randomized=False,
        to_device='torch',
    )
    tmodel = pl.TorchModel(model, loss_eq6, loader, stochastic=False)
    run = bf.second_order_run(pl, args, tmodel, trial_log)
    run.settings['chunk'] = args.chunk
    return run


def smoke(args):
    """The Mac's CPU smoke: the data, the model, eq. 6 and `--steps` steps of plain PyTorch
    AdamW (lr 1e-3, weight decay 1e-4) on minibatches of 10; prints loss and test metric."""
    torch.set_default_dtype(torch.float64)
    (a_tr, y_tr), (a_te, y_te), y_norm = load_navier_stokes(args.data, args.n_train, args.n_test)
    model = build_model(args.seed, y_norm)
    print(f'parameters: {count_params(model)} trained, sha256 {params_sha256(model)}')
    data = tuple(
        (torch.from_numpy(a), torch.from_numpy(y)) for a, y in ((a_tr, y_tr), (a_te, y_te))
    )
    evaluate = evaluator(model, data, REF_BATCH)
    print('initial', json.dumps(evaluate(dict(model.named_parameters()))))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(args.seed)
    for step in range(args.steps):
        idx = torch.randperm(len(a_tr), generator=g)[:REF_BATCH]
        model.train()
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = loss_eq6(model(torch.from_numpy(a_tr[idx])), torch.from_numpy(y_tr[idx]))
        loss.backward()
        opt.step()
        dt = time.perf_counter() - t0
        test = evaluate(dict(model.named_parameters()))['test_metric']
        print(f'step {step}: loss {loss.item():.6g}, test metric {test:.6g}, {dt:.2f} s')
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        return smoke(args)
    # Before any PETScML import: PETSc reads its arguments and picks the device then.
    from petscml import rc

    rc.seed = args.seed
    rc.petsc_args = [sys.argv[0], '-use_gpu_aware_mpi', '0', '-options_left']
    run_dir = args.runs / run_name(args, int(time.time()))
    run_dir.mkdir(parents=True)
    trial_log = bf.TrialLog(run_dir) if args.solver == 'tr-gn' else None
    if trial_log is not None:
        rc.petsc_args += trial_log.petsc_args

    import optax
    import petscml
    import petscml.petsc.tao.optax as petscml_optax
    from petscml.petsc import PETSc, petsc_backend
    from petscml.petsc.solver import create_solver
    from petscml.torch import torch_backend
    from petscml.torch.model import TorchModel
    from petscml.utils.loader import DataLoader, PreloadLoader

    pl = SimpleNamespace(
        optax=optax,
        petscml=petscml,
        TorchModel=TorchModel,
        PETSc=PETSc,
        create_solver=create_solver,
        torch=torch,
        DataLoader=DataLoader,
        PreloadLoader=PreloadLoader,
    )
    assert str(petsc_backend.dtype) == 'float64' and torch_backend.dtype == torch.float64
    protocol_dlpack(petscml_optax)
    device = torch_backend.device
    (a_tr, y_tr), (a_te, y_te), y_norm = load_navier_stokes(args.data, args.n_train, args.n_test)
    model = build_model(args.seed, y_norm).to(device)
    init_sha = params_sha256(model)
    dev = tuple(
        (torch.from_numpy(a).to(device), torch.from_numpy(y).to(device))
        for a, y in ((a_tr, y_tr), (a_te, y_te))
    )
    evaluate = evaluator(model, dev, args.chunk)
    initial = evaluate(dict(model.named_parameters()))

    if args.solver == 'ref':
        run = build_ref(pl, args, model, a_tr, y_tr)
    else:
        run = build_second_order(pl, args, model, a_tr, y_tr, trial_log)
    petsc_solver = run.solver.petsc_solver
    run.settings['petsc_type'] = petsc_solver.getType()
    config = {
        'solver': args.solver,
        'seed': args.seed,
        'data': {
            'file': str(args.data),
            'n_train': args.n_train,
            'n_test': args.n_test,
            's': S,
            't_in': T_IN,
            't_out': T_OUT,
            'split': 'first n_train, last n_test of u (fourier_3d.py); inputs encoded, targets '
            'physical; normalisers fitted in f64',
        },
        'model': {
            'layout': "fourier_3d.py's FNO3d (fd7b0ded5370): fc0 13 -> 20, 4 x (spectral 8 x 8 x 8 "
            'modes + Conv3d 1x1), time padded by 6, fc1 128, fc2 1, exact GELU',
            'library': 'torch through petscml.torch.model.TorchModel',
            'param_count': PARAM_COUNT,
            'trained_param_count': TRAINED_PARAM_COUNT,
            'changes': 'spectral weights as real views; bn0-bn3 (never called) removed; '
            "PETScML's OPTAX DLPack calls in the protocol form (jax 0.12)",
            'init': f'PyTorch default: torch.manual_seed({args.seed}), f32 on the CPU, cast to f64',
            'init_sha256': init_sha,
        },
        'loss': "PETScML's eq. 6 (mean squared relative L2)",
        'metric': "PETScML's eq. 7 (mean relative L2)",
        'settings': run.settings,
        'oracle_rule': bf.oracle_rule(run.product),
        'initial': initial,
        'device': str(device),
        'versions': bf._versions(petscml, PETSc),
    }
    writer = bf.RunWriter(run_dir, config)
    monitor = bf.Monitor(
        writer,
        evaluate,
        run.fraction,
        run.steps_per_epoch,
        product=run.product,
        flatten=flat_params,
    )

    def hook(_solver, it, p, loss, grad_norm):
        info = run.step_info() if it > 0 else {}
        monitor(it, p, loss, grad_norm, info, run.solver.dm.oracle_log)

    run.solver.set_monitor(hook, with_solver=True, with_params=True, with_loss=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    run.solver.train(x0=dict(model.named_parameters()))

    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    monitor.finish(peak)
    if trial_log is not None:
        trial_log.close()
    reason = petsc_solver.getConvergedReason()
    print(f'{args.solver}: {monitor.steps} steps, reason {reason}, {writer.path}')
    print(json.dumps(monitor.costs(peak), indent=2))
    run.solver.destroy()
    if monitor.steps != run.expected_steps:
        print(f'warning: {monitor.steps} steps, {run.expected_steps} asked', file=sys.stderr)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    sys.exit(main())
