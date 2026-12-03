"""Replication CP0.2: PETScML's Burgers FNO case (Zampini et al. 2024, §4.1.1) in their library.

Li et al.'s `burgers_data_R10.mat` at s = 128 (stride 64), the first 1,000 samples for
training and the last 100 for testing; the FNO of §4.1.1 (dense 64, 4 Fourier layers, 16
modes, width 64, dense 128, GELU; 549,569 parameters) as a Flax model with DM-Haiku's default
initialisation per layer (D9); eq. 6's loss, eq. 7's metric; one solver per run, f64, from
the seed's initialisation:

- `ref`: Optax AdamW (weight decay 1e-4), batch 20, lr 1e-3 halved every 100 epochs;
- `tr-gn`, `ls-gn`: SNES `newtontr` and `newtonls` on PETScML's Gauss-Newton product, and
  `l-bfgs`: TAO `blmvm`, all full batch, with the paper's options (`demo/options/pasc.py` of
  the pinned PETScML clone, loaded from it).

Every step is written in the shared run layout (`docs/replication/roadmap.md`): a run
directory with `train_cfg.json`, `metrics.csv`, `steps.csv` and `costs.json`.

    python burgers_fno.py --solver tr-gn --steps 10 --data <burgers_data_R10.mat> --runs <dir>
    python burgers_fno.py --solver ref --epochs 2 ...

Everything but `main` runs without PETSc (`test_burgers_fno.py`).
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import scipy.io
from jax.flatten_util import ravel_pytree

# PETScML switches this on too; the parts used without it (the tests) need f64 as well.
jax.config.update('jax_enable_x64', True)

N_TRAIN, N_TEST, STRIDE, S = 1000, 100, 64, 128
WIDTH, MODES, LAYERS, PROJ = 64, 16, 4, 128
PARAM_COUNT = 549_569
# JAX's default GELU (tanh form), as a JAX model of theirs would have used (question 2).
GELU_APPROXIMATE = True
REF_BATCH, REF_LR, REF_WEIGHT_DECAY, REF_HALVING_EPOCHS = 20, 1e-3, 1e-4, 100

# The shared layout's exact columns (docs/replication/roadmap.md; RunCurve's docs).
METRICS_COLUMNS = ['epoch', 'train_loss', 'train_metric', 'test_metric', 'epoch_time_s']
GN_STEPS_COLUMNS = (
    'epoch,step,phi_before,phi_after,grad_norm,step_norm,predicted_reduction,'
    'actual_reduction,rho,lambda,lambda_next,accepted,accepted_iteration,cg_iterations,'
    'cg_rel_residual,cg_stop,ritz_min,ritz_max,adjoint_error,forward_passes,'
    'backward_passes,wall_time_s'
).split(',')
STEPS_COLUMNS = GN_STEPS_COLUMNS + [
    'delta',
    'nu',
    'alpha',
    'backtracks',
    'oracle_calls',
    'test_metric',
    'output_norm_ratio',
    # the step's raw counts (an addition recorded in the roadmap)
    'objective_evals',
    'gradient_evals',
    'gn_products',
]
# PETScML's rule (§4): objective 1, gradient 2, Gauss-Newton product 2.
ORACLE_WEIGHTS = {'o': 1, 'g': 2, 'h': 2}


# --- DM-Haiku 0.0.17's default initialisers -------------------------------------------------


def haiku_truncated_normal(stddev):
    """`hk.initializers.TruncatedNormal(stddev)`: σ times N(0, 1) cut at ±2, no correction."""

    def init(key, shape, dtype=jnp.float64):
        unscaled = jax.random.truncated_normal(key, -2.0, 2.0, shape, dtype)
        return stddev * unscaled + jax.lax.convert_element_type(0.0, dtype)

    return init


def haiku_linear_init(key, shape, dtype=jnp.float64):
    """`hk.Linear`'s default weights (and `hk.Conv1D`'s at kernel 1): σ = 1 / sqrt(fan_in)."""
    return haiku_truncated_normal(1.0 / np.sqrt(shape[0]))(key, shape, dtype)


def haiku_uniform(maxval):
    """`hk.initializers.RandomUniform(0, maxval)`."""

    def init(key, shape, dtype=jnp.float64):
        return jax.random.uniform(key, shape, dtype, 0.0, maxval)

    return init


# --- The model --------------------------------------------------------------------------------


def _dense(features, name):
    return nn.Dense(
        features,
        kernel_init=haiku_linear_init,
        bias_init=nn.initializers.zeros,
        dtype=jnp.float64,
        param_dtype=jnp.float64,
        name=name,
    )


class SpectralConv1d(nn.Module):
    """Li et al.'s `SpectralConv1d`, channels last; the complex weights as two real
    parameters, each part U[0, 1/(c_in c_out)) (Li's initialisation, question 1)."""

    channels: int = WIDTH
    modes: int = MODES

    @nn.compact
    def __call__(self, x):  # (batch, s, c_in) -> (batch, s, channels)
        shape = (x.shape[-1], self.channels, self.modes)
        init = haiku_uniform(1.0 / (x.shape[-1] * self.channels))
        w = self.param('weights_re', init, shape, jnp.float64) + 1j * self.param(
            'weights_im', init, shape, jnp.float64
        )
        s = x.shape[1]
        out = jnp.einsum('bxi,iox->bxo', jnp.fft.rfft(x, axis=1)[:, : self.modes], w)
        out = jnp.pad(out, ((0, 0), (0, s // 2 + 1 - self.modes), (0, 0)))
        return jnp.fft.irfft(out, n=s, axis=1)


class FNO1d(nn.Module):
    """§4.1.1's FNO, laid out as Li et al.'s `FNO1d` with GELU: input (a(x), x)."""

    @nn.compact
    def __call__(self, x, train=False):  # (batch, s, 2) -> (batch, s); `train` for FlaxModel
        del train

        def gelu(v):
            return jax.nn.gelu(v, approximate=GELU_APPROXIMATE)

        h = _dense(WIDTH, 'fc0')(x)
        for i in range(LAYERS):
            h = SpectralConv1d(name=f'spectral_{i}')(h) + _dense(WIDTH, f'w_{i}')(h)
            if i < LAYERS - 1:
                h = gelu(h)
        return _dense(1, 'fc2')(gelu(_dense(PROJ, 'fc1')(h)))[..., 0]


def init_params(seed):
    """The run's initial parameters, from `jax.random.PRNGKey(seed)`, the same for every
    solver."""
    sample = jnp.zeros((1, S, 2), jnp.float64)
    return FNO1d().init(jax.random.PRNGKey(seed), sample, train=False)['params']


def flat_params(params):
    """`[('fc0/kernel', array), ...]` in Flax's leaf order."""
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    return [('/'.join(k.key for k in path), leaf) for path, leaf in leaves]


def param_count(params):
    return sum(int(np.size(p)) for _, p in flat_params(params))


def params_sha256(params):
    """SHA-256 of every parameter's name and f64 bytes, in name order."""
    h = hashlib.sha256()
    for name, p in sorted(flat_params(params)):
        h.update(name.encode())
        h.update(np.ascontiguousarray(np.asarray(p, np.float64)).tobytes())
    return h.hexdigest()


# --- Loss, metric, data -------------------------------------------------------------------------


def _rel_sq(pred, y):
    return jnp.sum((pred - y) ** 2, axis=-1) / jnp.sum(y**2, axis=-1)


def loss_eq6(pred, y):
    """PETScML's eq. 6: the batch mean of the squared relative L² error."""
    return jnp.mean(_rel_sq(pred, y))


def metric_eq7(pred, y):
    """PETScML's eq. 7: the mean relative L² error."""
    return jnp.mean(jnp.sqrt(_rel_sq(pred, y)))


def output_norm_ratio(pred, y):
    """The mean over samples of ‖ŷ‖ / ‖y‖ (0 at the zero predictor, H7)."""
    return jnp.mean(jnp.linalg.norm(pred, axis=-1) / jnp.linalg.norm(y, axis=-1))


def with_grid(a):
    """(n, s) -> (n, s, 2): a(x) and x = linspace(0, 1, s), as Li's `fourier_1d.py`."""
    grid = np.broadcast_to(np.linspace(0, 1, a.shape[1]), a.shape)
    return np.stack([a, grid], axis=-1)


def load_burgers(path, n_train=N_TRAIN, n_test=N_TEST, stride=STRIDE):
    """((x_train, y_train), (x_test, y_test)): the first `n_train` and last `n_test`
    samples of `a` and `u`, every `stride`-th grid point, f64."""
    mat = scipy.io.loadmat(path, variable_names=['a', 'u'])
    a, u = (np.asarray(mat[k], np.float64) for k in ('a', 'u'))
    if n_train + n_test > a.shape[0]:
        raise ValueError(f'{n_train} + {n_test} samples asked, {path} has {a.shape[0]}')
    a, u = a[:, ::stride], u[:, ::stride]
    return (with_grid(a[:n_train]), u[:n_train]), (with_grid(a[-n_test:]), u[-n_test:])


# --- Oracle calls and the run layout ---------------------------------------------------------


def oracle_calls(raw, fraction):
    """PETScML's oracle calls for raw counts `{'o', 'g', 'h'}`, scaled by the batch
    fraction B / N."""
    return fraction * sum(ORACLE_WEIGHTS[k] * raw[k] for k in ORACLE_WEIGHTS)


class OracleCounter:
    """The calls PETScML's `dm.oracle_log` ({'o'|'g'|'h': {step: n}}) gained since the last
    call. Their log books a step's Gauss-Newton products one monitor late, so at each
    monitor this is exactly the work of the step just closed."""

    def __init__(self, fraction):
        self.fraction = fraction
        self._seen = dict.fromkeys(ORACLE_WEIGHTS, 0)

    def since_last(self, log):
        total = {k: sum(log[k].values()) for k in ORACLE_WEIGHTS}
        raw = {k: total[k] - self._seen[k] for k in ORACLE_WEIGHTS}
        self._seen = total
        return raw


def _field(v):
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'true' if v else 'false'
    return repr(float(v)) if isinstance(v, float | np.floating) else str(v)


class RunWriter:
    """A run directory in the shared layout; rows are flushed as they are written."""

    def __init__(self, path, config):
        self.path = Path(path)
        self.path.mkdir(parents=True)
        (self.path / 'train_cfg.json').write_text(json.dumps(config, indent=2) + '\n')
        self._files = {}
        for name, cols in (
            ('metrics.csv', METRICS_COLUMNS),
            ('steps.csv', STEPS_COLUMNS),
        ):
            f = open(self.path / name, 'w', newline='')  # noqa: SIM115 (closed by close())
            f.write(','.join(cols) + '\n')
            self._files[name] = (f, cols)

    def _row(self, name, row):
        f, cols = self._files[name]
        assert set(row) <= set(cols), set(row) - set(cols)
        f.write(','.join(_field(row.get(c)) for c in cols) + '\n')
        f.flush()

    def step(self, row):
        self._row('steps.csv', row)

    def epoch(self, row):
        self._row('metrics.csv', row)

    def costs(self, costs):
        (self.path / 'costs.json').write_text(json.dumps(costs, indent=2) + '\n')

    def close(self):
        for f, _ in self._files.values():
            f.close()


class Monitor:
    """Turns the solver's monitor calls into the layout's rows.

    The call at iteration m ≥ 1 closes step m − 1; `epoch` is the step's epoch
    (`steps_per_epoch` 1 for full batch, 50 for REF), whose last step also writes the epoch's
    `metrics.csv` row with `evaluate(params)` (train loss and metric, test metric, output norm
    ratio). `loss` and `grad_norm` are the solver's own values at the call's parameters
    (`phi_after`; the next row's `phi_before` and `grad_norm`, at the step's incoming
    parameters, as `gn_steps.csv`). `info` carries the solver's quantities for the step
    (layout columns, and `direction_norm` and `cg_residual`, which become `alpha` and
    `cg_rel_residual`)."""

    def __init__(self, writer, evaluate, fraction, steps_per_epoch, clock=time.perf_counter):
        self.writer, self.evaluate, self.clock = writer, evaluate, clock
        self.fraction, self.steps_per_epoch = fraction, steps_per_epoch
        self.counter = OracleCounter(fraction)
        self.totals = {'oracle_calls': 0.0, 'o': 0, 'g': 0, 'h': 0}
        self.step_times, self.epoch_times = [], []
        self.steps = 0

    def __call__(self, it, params, loss, grad_norm, info, log):
        t_in = self.clock()
        flat = ravel_pytree(params)[0]
        if it == 0:
            self._prev = (flat, loss, grad_norm)
            self._t_last = self._t_epoch = self.clock()
            return
        prev_flat, prev_loss, prev_grad = self._prev
        step = it - 1
        epoch = step // self.steps_per_epoch
        raw = self.counter.since_last(log)
        calls = oracle_calls(raw, self.fraction)
        step_norm = float(jnp.linalg.norm(flat - prev_flat))
        info = dict(info)
        direction_norm = info.pop('direction_norm', None)
        cg_residual = info.pop('cg_residual', None)
        row = {
            'epoch': epoch,
            'step': step,
            'phi_before': prev_loss,
            'phi_after': loss,
            'grad_norm': prev_grad,
            'step_norm': step_norm,
            'actual_reduction': loss - prev_loss,
            'accepted': step_norm > 0,
            'oracle_calls': calls,
            'objective_evals': raw['o'],
            'gradient_evals': raw['g'],
            'gn_products': raw['h'],
            'forward_passes': raw['o'] + raw['g'] + 2 * raw['h'],
            'backward_passes': raw['g'] + raw['h'],
            'wall_time_s': t_in - self._t_last,
            **info,
        }
        if direction_norm:
            row['alpha'] = step_norm / direction_norm
        if cg_residual is not None and prev_grad:
            row['cg_rel_residual'] = cg_residual / prev_grad
        self.step_times.append(row['wall_time_s'])
        self.totals['oracle_calls'] += calls
        for k in ('o', 'g', 'h'):
            self.totals[k] += raw[k]
        self.steps += 1
        if it % self.steps_per_epoch == 0:
            ev = self.evaluate(params)
            row['test_metric'] = ev['test_metric']
            row['output_norm_ratio'] = ev['output_norm_ratio']
            t_out = self.clock()
            self.epoch_times.append(t_out - self._t_epoch)
            self.writer.epoch(
                {
                    'epoch': epoch,
                    'train_loss': ev['train_loss'],
                    'train_metric': ev['train_metric'],
                    'test_metric': ev['test_metric'],
                    'epoch_time_s': self.epoch_times[-1],
                }
            )
            self._t_epoch = t_out
        self.writer.step(row)
        self._prev = (flat, loss, grad_norm)
        self._t_last = self.clock()
        if it % self.steps_per_epoch == 0:
            self.writer.costs(self.costs())

    def costs(self, peak_bytes=None):
        t = self.totals
        later = self.step_times[1:]
        costs = {
            'training_time_s': sum(self.epoch_times),
            'oracle_calls': t['oracle_calls'],
            'forward_passes': t['o'] + t['g'] + 2 * t['h'],
            'backward_passes': t['g'] + t['h'],
            'optimisation_steps': self.steps,
            # the timing probe (R3): the first step includes JIT compilation
            'seconds_per_step': sum(later) / len(later) if later else None,
            'first_step_s': self.step_times[0] if self.step_times else None,
        }
        if peak_bytes is not None:
            costs['peak_gpu_memory'] = f'{math.ceil(peak_bytes / 2**20)} MiB'
        return costs

    def finish(self, peak_bytes=None):
        self.writer.costs(self.costs(peak_bytes))
        self.writer.close()


# --- The PETScML run ---------------------------------------------------------------------------

SOLVERS = ('ref', 'tr-gn', 'ls-gn', 'l-bfgs')


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--solver', required=True, choices=SOLVERS)
    p.add_argument('--steps', type=int, default=10, help='full-batch solvers: optimiser steps')
    p.add_argument('--epochs', type=int, default=2, help='ref: epochs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', type=Path, required=True, help='burgers_data_R10.mat')
    p.add_argument('--runs', type=Path, required=True, help='parent of the run directory')
    return p.parse_args(argv)


def _versions(petscml, petsc):
    out = {
        'python': sys.version.split()[0],
        'petsc': '.'.join(map(str, petsc.Sys.getVersion())),
    }
    for dist in (
        'petsc4py',
        'jax',
        'jaxlib',
        'flax',
        'optax',
        'numpy',
        'scipy',
        'torch',
    ):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    pkg = Path(petscml.__file__).parent
    out['petscml_commit'] = subprocess.run(
        ['git', '-C', str(pkg), 'rev-parse', 'HEAD'], capture_output=True, text=True
    ).stdout.strip()
    return out


def _pasc_options(petscml):
    """The paper's option sets, `demo/options/pasc.py` of the pinned clone."""
    root = Path(petscml.__file__).parents[2]
    spec = importlib.util.spec_from_file_location('pasc', root / 'demo/options/pasc.py')
    pasc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pasc)
    return pasc.solver_options


def main(argv=None):
    args = parse_args(argv)
    # Before any PETScML import: PETSc reads its arguments and picks the device then.
    from petscml import rc

    rc.seed = args.seed
    rc.petsc_args = [sys.argv[0], '-use_gpu_aware_mpi', '0', '-options_left']

    import optax
    import petscml
    from petscml.jax import jax_backend
    from petscml.jax.flax import FlaxModel
    from petscml.petsc import PETSc, petsc_backend
    from petscml.petsc.solver import create_solver
    from petscml.torch import torch
    from petscml.utils.loader import DataLoader, PreloadLoader

    assert str(petsc_backend.dtype) == 'float64' and jax_backend.dtype == 'float64'
    device = jax_backend.device
    (xtr, ytr), (xte, yte) = load_burgers(args.data)
    assert xtr.shape == (N_TRAIN, S, 2) and xte.shape == (N_TEST, S, 2)
    dev = jax.device_put(dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte), device)

    params = jax.device_put(init_params(args.seed), device)
    assert param_count(params) == PARAM_COUNT, param_count(params)
    model_def = FNO1d()

    @jax.jit
    def _evaluate(p, dev):
        ptr = model_def.apply({'params': p}, dev['xtr'])
        pte = model_def.apply({'params': p}, dev['xte'])
        return {
            'train_loss': loss_eq6(ptr, dev['ytr']),
            'train_metric': metric_eq7(ptr, dev['ytr']),
            'test_metric': metric_eq7(pte, dev['yte']),
            'output_norm_ratio': output_norm_ratio(pte, dev['yte']),
        }

    def evaluate(p):
        return {k: float(v) for k, v in _evaluate(p, dev).items()}

    opts, settings = {}, {}
    if args.solver == 'ref':
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr))
        loader = PreloadLoader(
            DataLoader(dataset, batch_size=REF_BATCH, shuffle=True, seed=args.seed),
            randomized=True,
            to_device='jax',
        )
        model = FlaxModel(model_def, loss_eq6, loader, stochastic=True, batches_per_step=1)
        steps_per_epoch = model.epochsize
        assert steps_per_epoch == N_TRAIN // REF_BATCH, steps_per_epoch
        schedule = optax.exponential_decay(
            REF_LR, REF_HALVING_EPOCHS * steps_per_epoch, 0.5, staircase=True
        )
        optimizer = optax.adamw(schedule, weight_decay=REF_WEIGHT_DECAY)
        # epochsize 1: the Optax wrapper monitors every step (the layout's steps.csv)
        solver = create_solver(
            model,
            optax_optimizer=optimizer,
            max_steps=args.epochs * steps_per_epoch,
            epochsize=1,
        )
        fraction = REF_BATCH / N_TRAIN
        settings = {
            'optimizer': 'optax.adamw (b1 0.9, b2 0.999, eps 1e-8)',
            'weight_decay': REF_WEIGHT_DECAY,
            'batch_size': REF_BATCH,
            'lr': f'optax.exponential_decay({REF_LR}, {REF_HALVING_EPOCHS} epochs, 0.5, staircase)',
            'epochs': args.epochs,
            'loader': 'petscml DataLoader(shuffle, seed) in a PreloadLoader',
        }
    else:
        full = PreloadLoader([(xtr, ytr)], randomized=False, to_device='jax')
        model = FlaxModel(model_def, loss_eq6, full, stochastic=False)
        model.gauss_newton = True
        steps_per_epoch, fraction = 1, 1.0
        key = {'tr-gn': 'tr', 'ls-gn': 'ls', 'l-bfgs': 'l-bfgs'}[args.solver]
        opts = _pasc_options(petscml)[key]
        option_db = PETSc.Options()
        for k, v in opts.items():
            option_db[k] = v
        kind = 'tao' if args.solver == 'l-bfgs' else 'snes'
        solver = create_solver(model, solver_type=kind, max_steps=args.steps)
        settings = {
            'max_steps': args.steps,
            'petsc_options': opts,
            'gauss_newton': True,
        }
        if args.solver == 'tr-gn':
            names = ('eta1', 'eta2', 'eta3', 't1', 't2')
            settings['tr_update'] = dict(zip(names, solver.snes.getTRUpdateParameters()))
            names = ('delta_min', 'delta_max', 'delta_0')
            settings['tr_tolerances'] = dict(zip(names, solver.snes.getTRTolerances()))

    petsc_solver = solver.petsc_solver
    settings['petsc_type'] = petsc_solver.getType()
    ksp = petsc_solver.getKSP() if args.solver in ('tr-gn', 'ls-gn') else None
    reasons = {v: k for k, v in vars(PETSc.KSP.ConvergedReason).items() if isinstance(v, int)}

    def step_info():
        if args.solver == 'l-bfgs':
            return {'alpha': petsc_solver.getSolutionStatus()[4]}
        if ksp is None:
            return {}
        info = {
            'cg_iterations': ksp.getIterationNumber(),
            'cg_stop': reasons.get(int(ksp.getConvergedReason()), ksp.getConvergedReason()),
            'cg_residual': ksp.getResidualNorm(),
            'nu': ksp.getTolerances()[0],
        }
        if args.solver == 'ls-gn':
            info['direction_norm'] = ksp.getSolution().norm()
        return info

    initial = evaluate(params)
    config = {
        'solver': args.solver,
        'seed': args.seed,
        'data': {
            'file': str(args.data),
            'n_train': N_TRAIN,
            'n_test': N_TEST,
            'stride': STRIDE,
            's': S,
            'split': 'first n_train, last n_test (Li et al.)',
        },
        'model': {
            'layout': "Li et al.'s FNO1d with GELU: fc0 64, 4 x (spectral 16 modes + 1x1), "
            'fc1 128, fc2 1',
            'library': 'flax.linen through petscml.jax.flax.FlaxModel (D9)',
            'gelu_approximate': GELU_APPROXIMATE,
            'param_count': PARAM_COUNT,
            'init': 'dense: Haiku Linear default, TruncatedNormal(1/sqrt(fan_in)) cut at '
            '±2, zero bias; spectral: Haiku RandomUniform(0, 1/(c_in c_out)) per part; '
            'jax.random.PRNGKey(seed)',
            'init_sha256': params_sha256(params),
        },
        'loss': "PETScML's eq. 6 (mean squared relative L2)",
        'metric': "PETScML's eq. 7 (mean relative L2)",
        'settings': settings,
        'oracle_rule': 'objective 1, gradient 2, GN product 2, x B/N',
        'initial': initial,
        'device': str(device),
        'versions': _versions(petscml, PETSc),
    }
    name = f'burgers_petscml_{args.solver}_seed{args.seed}_{int(time.time())}'
    writer = RunWriter(args.runs / name, config)
    monitor = Monitor(writer, evaluate, fraction, steps_per_epoch)

    def hook(_solver, it, p, loss, grad_norm):
        info = step_info() if it > 0 else {}
        monitor(it, p, loss, grad_norm, info, solver.dm.oracle_log)

    solver.set_monitor(hook, with_solver=True, with_params=True, with_loss=True)
    solver.train(x0=params)

    stats = device.memory_stats() or {}
    monitor.finish(stats.get('peak_bytes_in_use'))
    reason = petsc_solver.getConvergedReason()
    print(f'{args.solver}: {monitor.steps} steps, reason {reason}, {writer.path}')
    print(json.dumps(monitor.costs(stats.get('peak_bytes_in_use')), indent=2))
    solver.destroy()
    expected = args.epochs * steps_per_epoch if args.solver == 'ref' else args.steps
    if monitor.steps != expected:
        print(f'warning: {monitor.steps} steps written, {expected} asked', file=sys.stderr)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    sys.exit(main())
