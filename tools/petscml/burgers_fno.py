"""Replication CP0.2: PETScML's Burgers FNO case (Zampini et al. 2024, §4.1.1) in their library.

Li et al.'s `burgers_data_R10.mat` at s = 128 (stride 64), the first 1,000 samples for
training and the last 100 for testing; the FNO of §4.1.1 (dense 64, 4 Fourier layers, 16
modes, width 64, dense 128, GELU; 549,569 parameters) as a Flax model with DM-Haiku's default
initialisation per layer (D9); eq. 6's loss, eq. 7's metric; one solver per run, f64, from
the seed's initialisation:

- `ref`: Optax AdamW (weight decay 1e-4), batch 20, lr 1e-3 halved every 100 epochs;
- `tr-gn`, `ls-gn`: SNES `newtontr` and `newtonls` on PETScML's Gauss-Newton product,
  `ls-h` (CP1.4) and `tr-h` (CP2.7): `newtonls` and `newtontr` on the exact Hessian product,
  and `l-bfgs`: TAO `blmvm`, all full batch, with the paper's options (`demo/options/pasc.py`
  of the pinned PETScML clone, loaded from it).

Every step is written in the shared run layout (`docs/replication/roadmap.md`) by
`petscml_run.py`'s writer and monitor: a run directory with `train_cfg.json`, `metrics.csv`,
`steps.csv` and `costs.json`. A run starts from `--start` (CP4.5, B1): the seed's draw
`init:<seed>[:<init>[:<fc2 scale>]]` (default `init:<--seed>`) or saved parameters
`<file>.npz`.

    python burgers_fno.py --solver tr-gn --steps 10 --data <burgers_data_R10.mat> --runs <dir>
    python burgers_fno.py --solver ref --epochs 2 --start init:42:he ...

Everything but `main` runs without PETSc (`test_burgers_fno.py`).
"""

import argparse
import hashlib
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import scipy.io
from jax.flatten_util import ravel_pytree

import petscml_run as pr

# PETScML switches this on too; the parts used without it (the tests) need f64 as well.
jax.config.update('jax_enable_x64', True)

N_TRAIN, N_TEST, STRIDE, S = 1000, 100, 64, 128
WIDTH, MODES, LAYERS, PROJ = 64, 16, 4, 128
PARAM_COUNT = 549_569
# JAX's default GELU (tanh form), as a JAX model of theirs would have used; Li et al. use
# the exact (erf) form (CP0.2 plan, question 2).
GELU_APPROXIMATE = True
REF_BATCH = 20

PROJECTION_LAYERS = ('fc1', 'fc2')  # `pr.PROJECTION_NORM_COLUMNS`' layers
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


def haiku_spectral_init(c_in, c_out):
    """The spectral weights' default: each part U[0, 1/(c_in c_out)) (Li's scale, D9)."""
    return haiku_uniform(1.0 / (c_in * c_out))


class Init(NamedTuple):
    """An initialisation: `FNO1d`'s initialiser arguments and `model.init`'s text."""

    kwargs: dict
    description: str


# The initialisations a start offers: 'haiku' is D9's (the default); 'he' starts near Fig. 1's
# initial test metric of about 2.5 (CP1.3's survey, `init_survey.py`).
INITS = {
    'haiku': Init(
        {},
        'dense: Haiku Linear default, TruncatedNormal(1/sqrt(fan_in)) cut at ±2, zero bias; '
        'spectral: Haiku RandomUniform(0, 1/(c_in c_out)) per part; jax.random.PRNGKey(seed)',
    ),
    'he': Init(
        {'dense_init': jax.nn.initializers.he_normal()},
        'dense: jax.nn.initializers.he_normal, Haiku VarianceScaling(2.0) (fan_in, truncated '
        'normal), zero bias; spectral: Haiku RandomUniform(0, 1/(c_in c_out)) per part; '
        'jax.random.PRNGKey(seed) (CP1.3)',
    ),
}


def _dense(features, name, kernel_init):
    return nn.Dense(
        features,
        kernel_init=kernel_init,
        bias_init=nn.initializers.zeros,
        dtype=jnp.float64,
        param_dtype=jnp.float64,
        name=name,
    )


class SpectralConv1d(nn.Module):
    """Li et al.'s `SpectralConv1d`, channels last; the complex weights as two real
    parameters, each part U[0, 1/(c_in c_out)) (Li's initialisation, question 1) unless
    `weight_init(c_in, c_out)` gives another initialiser."""

    channels: int = WIDTH
    modes: int = MODES
    weight_init: Callable = haiku_spectral_init  # not `init`: that is nn.Module.init

    @nn.compact
    def __call__(self, x):  # (batch, s, c_in) -> (batch, s, channels)
        shape = (x.shape[-1], self.channels, self.modes)
        init = self.weight_init(x.shape[-1], self.channels)
        w = self.param('weights_re', init, shape, jnp.float64) + 1j * self.param(
            'weights_im', init, shape, jnp.float64
        )
        s = x.shape[1]
        out = jnp.einsum('bxi,iox->bxo', jnp.fft.rfft(x, axis=1)[:, : self.modes], w)
        out = jnp.pad(out, ((0, 0), (0, s // 2 + 1 - self.modes), (0, 0)))
        return jnp.fft.irfft(out, n=s, axis=1)


class FNO1d(nn.Module):
    """§4.1.1's FNO, laid out as Li et al.'s `FNO1d` with GELU: input (a(x), x). The
    initialisers default to Haiku's (D9); `INITS` names the alternatives (CP1.3)."""

    dense_init: Callable = haiku_linear_init
    spectral_init: Callable = haiku_spectral_init

    @nn.compact
    def __call__(self, x, train=False):  # (batch, s, 2) -> (batch, s); `train` for FlaxModel
        del train

        def gelu(v):
            return jax.nn.gelu(v, approximate=GELU_APPROXIMATE)

        def dense(features, name):
            return _dense(features, name, self.dense_init)

        h = dense(WIDTH, 'fc0')(x)
        for i in range(LAYERS):
            spectral = SpectralConv1d(weight_init=self.spectral_init, name=f'spectral_{i}')
            h = spectral(h) + dense(WIDTH, f'w_{i}')(h)
            if i < LAYERS - 1:
                h = gelu(h)
        return dense(1, 'fc2')(gelu(dense(PROJ, 'fc1')(h)))[..., 0]


def init_params(seed, init='haiku', fc2_scale=1.0):
    """The run's initial parameters, from `jax.random.PRNGKey(seed)` and the initialisation
    `INITS[init]`, the same for every solver; `fc2`'s kernel and bias times `fc2_scale`
    (CP2.5's zero-output start), untouched at 1."""
    sample = jnp.zeros((1, S, 2), jnp.float64)
    params = FNO1d(**INITS[init].kwargs).init(jax.random.PRNGKey(seed), sample, train=False)[
        'params'
    ]
    if fc2_scale != 1:
        params = {**params, 'fc2': jax.tree_util.tree_map(lambda p: fc2_scale * p, params['fc2'])}
    return params


def init_description(init, fc2_scale):
    """`model.init`'s text: `INITS[init]`'s description, and the scale when not 1."""
    text = INITS[init].description
    return text if fc2_scale == 1 else f'{text}; fc2 kernel and bias x {fc2_scale:g} (CP2.5)'


def flat_params(params):
    """`[('fc0/kernel', array), ...]` in Flax's leaf order."""
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    return [('/'.join(k.key for k in path), leaf) for path, leaf in leaves]


def param_count(params):
    return sum(int(np.size(p)) for _, p in flat_params(params))


def save_params(path, params):
    """Every leaf of `params` under its `flat_params` name, f64, in an `.npz` (CP1.2)."""
    np.savez(path, **{n: np.asarray(p, np.float64) for n, p in flat_params(params)})


def load_params(path, like):
    """Parameters saved by `save_params`, in `like`'s tree; `ValueError` unless the names and
    shapes are `like`'s, so a file of another model cannot start a run."""
    with np.load(path, allow_pickle=False) as f:
        saved = {n: f[n] for n in f.files}
    want = flat_params(like)
    shapes = {n: np.shape(p) for n, p in want}
    if {n: a.shape for n, a in saved.items()} != shapes:
        raise ValueError(f'{path}: not the parameters of this model')
    return jax.tree_util.tree_unflatten(
        jax.tree_util.tree_structure(like), [jnp.asarray(saved[n]) for n, _ in want]
    )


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


def projection_norms(params):
    """The Frobenius norms of the projection's kernels, fc1 and fc2 (small near the
    zero-output saddle, H7)."""
    return {
        col: jnp.linalg.norm(params[name]['kernel'])
        for name, col in zip(PROJECTION_LAYERS, pr.PROJECTION_NORM_COLUMNS, strict=True)
    }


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


# --- Where a run starts (CP4.5, B1) -----------------------------------------------------------


def positive_float(text):
    """A start's fc2 scale: finite and > 0 (0 zeroes every inner gradient)."""
    error = argparse.ArgumentTypeError(f'a finite number > 0, not {text!r}')
    try:
        value = float(text)
    except ValueError:
        raise error from None
    if not (math.isfinite(value) and value > 0):
        raise error
    return value


class Start(NamedTuple):
    """A run's starting parameters, from `spec`: the seed's draw
    `init:<seed>[:<init>[:<fc2 scale>]]` (`INITS`, CP1.3; fc2's kernel and bias times the
    scale, CP2.5) or saved parameters `<file>.npz` (CP1.2's `ref-epoch<K>.npz`)."""

    spec: str
    seed: int | None = None
    init: str = 'haiku'
    fc2_scale: float = 1.0
    file: Path | None = None

    @classmethod
    def parse(cls, spec):
        """The `Start` `spec` names; `ValueError` if it names none."""
        if spec.endswith('.npz'):
            return cls(spec, file=Path(spec))
        head, *rest = spec.split(':')
        if head != 'init' or not 1 <= len(rest) <= 3:
            raise ValueError(f'not init:<seed>[:<init>[:<fc2 scale>]] or <file>.npz: {spec!r}')
        try:
            seed = int(rest[0])
        except ValueError:
            raise ValueError(f'{spec!r}: seed {rest[0]!r} not an integer') from None
        init = rest[1] if len(rest) > 1 else 'haiku'
        if init not in INITS:
            raise ValueError(f'{spec!r}: init {init!r} not one of {list(INITS)}')
        try:
            scale = positive_float(rest[2]) if len(rest) > 2 else 1.0
        except argparse.ArgumentTypeError as e:
            raise ValueError(f'{spec!r}: fc2 scale {e}') from None
        return cls(spec, seed, init, scale)

    def params(self):
        """The parameters there: the draw, or the file's, in the model's tree."""
        if self.file is not None:
            return load_params(self.file, init_params(0))
        return init_params(self.seed, self.init, self.fc2_scale)

    def description(self):
        """`model.init`'s text."""
        if self.file is not None:
            return f'from {self.file}'
        return init_description(self.init, self.fc2_scale)


def start_arg(spec):
    try:
        return Start.parse(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


# --- The command line and the run --------------------------------------------------------------

SOLVERS = ('ref', *pr.SECOND_ORDER)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--solver', required=True, choices=SOLVERS)
    p.add_argument('--steps', type=int, default=10, help='full-batch solvers: optimiser steps')
    p.add_argument('--epochs', type=int, default=2, help='ref: epochs')
    p.add_argument('--seed', type=int, default=42, help="PETScML's rc.seed, REF's shuffle")
    p.add_argument(
        '--start',
        type=start_arg,
        metavar='SPEC',
        help='init:<seed>[:<init>[:<fc2 scale>]] (default init:<--seed>; init haiku or he, '
        "CP1.3; fc2's kernel and bias times the scale, CP2.5) or <file>.npz (full-batch "
        "solvers: REF's saved parameters, CP1.2's hybrid)",
    )
    p.add_argument('--data', type=Path, required=True, help='burgers_data_R10.mat')
    p.add_argument('--runs', type=Path, required=True, help='parent of the run directory')
    p.add_argument(
        '--set',
        action='append',
        default=[],
        type=pr.petsc_option,
        metavar='KEY=VALUE',
        help="a PETSc option over pasc.py's (full-batch solvers; CP2.2's ablations)",
    )
    p.add_argument(
        '--save-epochs',
        nargs='+',
        type=pr.positive_int,
        default=[],
        metavar='K',
        help='ref: save the parameters after epoch K as ref-epoch<K>.npz (CP1.2)',
    )
    args = p.parse_args(argv)
    args.start = args.start or Start.parse(f'init:{args.seed}')
    ref = args.solver == 'ref'
    if args.set and ref:
        p.error('--set is for the full-batch solvers')
    if args.start.file is not None and ref:
        p.error('a file --start is for the full-batch solvers')
    if args.start.file is not None and not args.start.file.is_file():
        p.error(f'--start: no file {args.start.file}')
    if args.start.file is None and args.start.seed != args.seed:
        p.error(f'--start {args.start.spec}: its seed is not --seed {args.seed}')
    if args.save_epochs and not ref:
        p.error('--save-epochs is for ref')
    if any(k > args.epochs for k in args.save_epochs):
        p.error(f'--save-epochs past --epochs {args.epochs}')
    return args


def run_name(args, unix_secs):
    """The run directory's name: solver, a draw's non-default initialisation and fc2 scale,
    the overrides, a start file, seed."""
    start = args.start
    tags = [] if start.init == 'haiku' else [start.init]
    tags += [] if start.fc2_scale == 1 else [f'fc2-{start.fc2_scale:g}']
    tags += [f'{k}-{v}' for k, v in args.set]
    if start.file is not None:
        tags.append(f'from-{start.file.stem}')
    return '_'.join(['burgers_petscml', args.solver, *tags, f'seed{args.seed}', str(unix_secs)])


def build_ref(pl, args, model_def, xtr, ytr):
    """REF: Optax AdamW through PETScML's OPTAX wrapper, minibatches of 20, reshuffled per
    epoch by PETScML's seeded `DataLoader`."""
    torch = pl.torch
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr))
    loader = pl.PreloadLoader(
        pl.DataLoader(dataset, batch_size=REF_BATCH, shuffle=True, seed=args.seed),
        randomized=True,
        to_device='jax',
    )
    model = pl.FlaxModel(model_def, loss_eq6, loader, stochastic=True, batches_per_step=1)
    return pr.ref_run(pl, model, N_TRAIN, REF_BATCH, args.epochs, args.save_epochs)


def build_second_order(pl, solver, steps, sets, model_def, xtr, ytr, trial_log=None):
    """A full-batch solver (`pr.SECOND_ORDER[solver]`) for `steps` steps with the `--set`
    overrides `sets`; `trial_log`: a trust region's `TrialLog`."""
    full = pl.PreloadLoader([(xtr, ytr)], randomized=False, to_device='jax')
    model = pl.FlaxModel(model_def, loss_eq6, full, stochastic=False)
    return pr.second_order_run(pl, model, solver, steps, sets, trial_log)


def flatten(params):
    """The monitor's flat parameters: JAX's `ravel_pytree`."""
    return ravel_pytree(params)[0]


def main(argv=None):
    args = parse_args(argv)
    # made now: a trust region's trial log opens in it when PETSc starts
    run_dir = args.runs / run_name(args, int(time.time()))
    run_dir.mkdir(parents=True)
    trial_log = pr.TrialLog(run_dir) if pr.uses_trial_log(args.solver) else None
    pl = pr.start_petscml(args.seed, trial_log)
    from petscml.jax import jax_backend
    from petscml.jax.flax import FlaxModel

    pl.FlaxModel = FlaxModel
    assert jax_backend.dtype == 'float64'
    device = jax_backend.device
    (xtr, ytr), (xte, yte) = load_burgers(args.data)
    assert xtr.shape == (N_TRAIN, S, 2) and xte.shape == (N_TEST, S, 2)
    dev = jax.device_put(dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte), device)

    params = jax.device_put(args.start.params(), device)
    assert param_count(params) == PARAM_COUNT, param_count(params)
    model_def = FNO1d(**INITS[args.start.init].kwargs)

    @jax.jit
    def _evaluate(p, dev):
        ptr = model_def.apply({'params': p}, dev['xtr'])
        pte = model_def.apply({'params': p}, dev['xte'])
        return {
            'train_loss': loss_eq6(ptr, dev['ytr']),
            'train_metric': metric_eq7(ptr, dev['ytr']),
            'test_metric': metric_eq7(pte, dev['yte']),
            'output_norm_ratio': output_norm_ratio(pte, dev['yte']),
            **projection_norms(p),
        }

    def evaluate(p):
        return {k: float(v) for k, v in _evaluate(p, dev).items()}

    if args.solver == 'ref':
        run = build_ref(pl, args, model_def, xtr, ytr)
    else:
        run = build_second_order(
            pl, args.solver, args.steps, args.set, model_def, xtr, ytr, trial_log
        )
    file = args.start.file
    head = {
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
            'init': args.start.description(),
            'init_sha256': params_sha256(params),
            **({'start': str(file)} if file is not None else {}),
        },
        'loss': "PETScML's eq. 6 (mean squared relative L2)",
        'metric': "PETScML's eq. 7 (mean relative L2)",
    }
    tail = {'initial': evaluate(params), 'device': str(device)}
    return pr.train(
        pl,
        run,
        run_dir,
        head,
        tail,
        evaluate,
        params,
        flatten,
        save=save_params,
        trial_log=trial_log,
        peak_bytes=lambda: (device.memory_stats() or {}).get('peak_bytes_in_use'),
    )


if __name__ == '__main__':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    sys.exit(main())
