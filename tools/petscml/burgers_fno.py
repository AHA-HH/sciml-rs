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
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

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
# JAX's default GELU (tanh form), as a JAX model of theirs would have used; Li et al. use
# the exact (erf) form (CP0.2 plan, question 2).
GELU_APPROXIMATE = True
REF_BATCH, REF_LR, REF_WEIGHT_DECAY, REF_HALVING_EPOCHS = 20, 1e-3, 1e-4, 100

PROJECTION_LAYERS = ('fc1', 'fc2')
PROJECTION_NORM_COLUMNS = [f'{name}_weight_norm' for name in PROJECTION_LAYERS]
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
    # the projection's kernels' Frobenius norms (CP2.1, H7), with test_metric
    *PROJECTION_NORM_COLUMNS,
]
# `evaluate`'s values that also go in the step row at an epoch's end
STEP_EVAL_COLUMNS = ['test_metric', 'output_norm_ratio', *PROJECTION_NORM_COLUMNS]
# PETScML's rule (§4): objective 1, gradient 2, Hessian product as the solver's `Product`.
ORACLE_WEIGHTS = {'o': 1, 'g': 2, 'h': 2}


@dataclass(frozen=True)
class Product:
    """A Hessian-vector product's cost: oracle calls by PETScML's rule (§4) and its forward
    and backward passes."""

    name: str
    oracle_calls: int
    forward: int
    backward: int


GN_PRODUCT = Product('GN product', 2, 2, 1)  # FlaxModel's jvp, then vjp
EXACT_PRODUCT = Product('exact Hessian product', 4, 2, 2)  # the jvp of the gradient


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


# The initialisations `--init` offers: 'haiku' is D9's (the default); 'he' starts near Fig. 1's
# initial test metric of about 2.5 (CP1.3's survey, `init_survey.py`).
INITS = {
    'haiku': {},
    'he': {'dense_init': jax.nn.initializers.he_normal()},
}
INIT_DESCRIPTIONS = {
    'haiku': 'dense: Haiku Linear default, TruncatedNormal(1/sqrt(fan_in)) cut at ±2, zero '
    'bias; spectral: Haiku RandomUniform(0, 1/(c_in c_out)) per part; jax.random.PRNGKey(seed)',
    'he': 'dense: jax.nn.initializers.he_normal, Haiku VarianceScaling(2.0) (fan_in, truncated '
    'normal), zero bias; spectral: Haiku RandomUniform(0, 1/(c_in c_out)) per part; '
    'jax.random.PRNGKey(seed) (CP1.3)',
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
    params = FNO1d(**INITS[init]).init(jax.random.PRNGKey(seed), sample, train=False)['params']
    if fc2_scale != 1:
        params = {**params, 'fc2': jax.tree_util.tree_map(lambda p: fc2_scale * p, params['fc2'])}
    return params


def init_description(init, fc2_scale):
    """`model.init`'s text: `INIT_DESCRIPTIONS[init]`, and the scale when not 1."""
    text = INIT_DESCRIPTIONS[init]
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
        for name, col in zip(PROJECTION_LAYERS, PROJECTION_NORM_COLUMNS, strict=True)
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


# --- Oracle calls and the run layout ---------------------------------------------------------


def oracle_calls(raw, fraction, product=GN_PRODUCT):
    """PETScML's oracle calls for raw counts `{'o', 'g', 'h'}` (`'h'` the solver's
    `product`), scaled by the batch fraction B / N."""
    weights = {**ORACLE_WEIGHTS, 'h': product.oracle_calls}
    return fraction * sum(w * raw[k] for k, w in weights.items())


def oracle_rule(product=GN_PRODUCT):
    """`train_cfg.json`'s `oracle_rule`."""
    return f'objective 1, gradient 2, {product.name} {product.oracle_calls}, x B/N'


def passes(raw, product=GN_PRODUCT):
    """Forward and backward passes (minibatch evaluations) for raw oracle counts: an
    objective 1 forward, a gradient 1 + 1, a Hessian product as `product`."""
    return {
        'forward_passes': raw['o'] + raw['g'] + product.forward * raw['h'],
        'backward_passes': raw['g'] + product.backward * raw['h'],
    }


class OracleCounter:
    """The calls PETScML's `dm.oracle_log` ({'o'|'g'|'h': {step: n}}) gained since the last
    call. Their log books a step's Gauss-Newton products one monitor late, so at each
    monitor this is exactly the work of the step just closed."""

    def __init__(self):
        self._seen = dict.fromkeys(ORACLE_WEIGHTS, 0)

    def since_last(self, log):
        total = {k: sum(log[k].values()) for k in ORACLE_WEIGHTS}
        raw = {k: total[k] - self._seen[k] for k in ORACLE_WEIGHTS}
        self._seen = total
        return raw


# --- The trust regions' trials (CP2.2) ---------------------------------------------------------

# PETSc 3.25.6 keeps newtontr's radius private (no getter in C or petsc4py), but prints it:
# every trial of SNESSolve_NEWTONTR, accepted or rejected, ends with this message (tr.c line
# 782), and a Cauchy trial (no KSPSolve) printed "CP evaluated on boundary" (line 702) before
# it. A rejected trial loops without calling the monitor, so only this log shows it.
_TRIAL_END = re.compile(r'rho=([^,]+), delta=([^,]+),')


@dataclass(frozen=True)
class Trial:
    """One trust-region trial: its ρ and the radius δ it was taken in (before the update),
    and `cauchy`, whether it took the Cauchy point without a KSP solve (tr.c's `use_cauchy`).
    A trial that falls back to the Cauchy point after a solve counts as solved: under
    pasc.py's fallback (PETSc's default, `newton`) only a zero-length solve does."""

    rho: float
    delta: float
    cauchy: bool


def tr_trials(lines):
    """The trials in PETSc's `-info` lines (`%g`: six significant digits)."""
    trials, cauchy = [], False
    for line in lines:
        if 'CP evaluated on boundary' in line:
            cauchy = True
        elif m := _TRIAL_END.search(line):
            trials.append(Trial(float(m[1]), float(m[2]), cauchy))
            cauchy = False
    return trials


def tr_step(trials, solves, cg):
    """A trust-region step's row values from its trials (the last accepted, the others rejected) and
    the KSP solves counted in it: δ and ρ of the accepted trial, the rejected trials as
    `backtracks`, and `cg`, the KSP's values after the step, which are the accepted trial's
    when it solved (its solve is the step's last); at the Cauchy point no CG values."""
    solving = sum(not t.cauchy for t in trials)
    if not trials or solving != solves:
        raise RuntimeError(
            f'{len(trials)} TR trials ({solving} with a KSP solve) against {solves} solves '
            'counted: the trial log was misread'
        )
    last = trials[-1]
    row = {'delta': last.delta, 'rho': last.rho, 'backtracks': len(trials) - 1}
    return {**row, **({'cg_stop': 'cauchy'} if last.cauchy else cg)}


class TrialLog:
    """A trust region's trial log, `petsc_info.log.0` in the run directory (PETSc's `-info`, SNES
    messages only, opened at PetscInitialize), and the KSP solves counted beside it: each
    step's `tr_step` values."""

    def __init__(self, run_dir):
        assert ':' not in str(run_dir), run_dir  # -info's separator
        self.petsc_args = ['-info', f'{run_dir / "petsc_info.log"}:snes']
        self.path = run_dir / 'petsc_info.log.0'  # PETSc appends the rank
        self._solves = 0
        self._file = None

    def attach(self, ksp):
        """Counts `ksp`'s solves (KSPSolve_CG monitors iteration 0 of each, cg.c) and opens
        the log. A monitor, not KSP.setPostSolve: SNES's Eisenstat-Walker owns the pre- and
        post-solve slots (snes.c, KSPPostSolve_SNESEW)."""
        ksp.setMonitor(self._count)
        self._file = open(self.path)  # noqa: SIM115 (read to the end of the run; close())

    def _count(self, _ksp, it, _rnorm):
        self._solves += it == 0

    def step(self, cg):
        """`tr_step` for the step just closed: PETSc flushed its trials before the monitor."""
        solves, self._solves = self._solves, 0
        return tr_step(tr_trials(self._file.readlines()), solves, cg)

    def close(self):
        if self._file is not None:
            self._file.close()


def _field(v):
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'true' if v else 'false'
    return repr(float(v)) if isinstance(v, float | np.floating) else str(v)


class RunWriter:
    """A run directory in the shared layout; rows are flushed as they are written."""

    def __init__(self, path, config):
        self.path = Path(path)  # made by the caller (main: before PETSc starts)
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
    ratio, projection norms; `STEP_EVAL_COLUMNS` of them also go in the step row). `loss`
    and `grad_norm` are the solver's own values at the call's parameters (`phi_after`;
    the next row's `phi_before` and `grad_norm`, at the step's incoming parameters, as
    `gn_steps.csv`). `info` carries the solver's quantities for the step
    (layout columns, and `direction_norm`, the search direction's norm, which makes `alpha`
    ‖Δθ‖ / ‖d‖). `product`: the solver's Hessian product, for its cost. `flatten`: the
    parameters as one vector (JAX's `ravel_pytree` by default; the Navier-Stokes driver's
    torch parameters pass their own)."""

    def __init__(
        self,
        writer,
        evaluate,
        fraction,
        steps_per_epoch,
        clock=time.perf_counter,
        product=GN_PRODUCT,
        flatten=None,
    ):
        self.writer, self.evaluate, self.clock = writer, evaluate, clock
        self.flatten = flatten or (lambda p: ravel_pytree(p)[0])
        self.fraction, self.steps_per_epoch = fraction, steps_per_epoch
        self.product = product
        self.counter = OracleCounter()
        self.totals = {'oracle_calls': 0.0, 'o': 0, 'g': 0, 'h': 0}
        self.step_times, self.epoch_times = [], []
        self.steps = 0
        self._prev = None  # (flat parameters, loss, grad_norm) at the last call
        self._t_last = self._t_epoch = None

    def __call__(self, it, params, loss, grad_norm, info, log):
        t_in = self.clock()
        flat = self.flatten(params)
        if it == 0:
            self._prev = (flat, loss, grad_norm)
            self._t_last = self._t_epoch = self.clock()
            return
        prev_flat, prev_loss, prev_grad = self._prev
        step = it - 1
        epoch = step // self.steps_per_epoch
        raw = self.counter.since_last(log)
        calls = oracle_calls(raw, self.fraction, self.product)
        step_norm = float(jnp.linalg.norm(flat - prev_flat))
        info = dict(info)
        direction_norm = info.pop('direction_norm', None)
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
            **passes(raw, self.product),
            'wall_time_s': t_in - self._t_last,
            **info,
        }
        if direction_norm:
            row['alpha'] = step_norm / direction_norm
        self.step_times.append(row['wall_time_s'])
        self.totals['oracle_calls'] += calls
        for k in ('o', 'g', 'h'):
            self.totals[k] += raw[k]
        self.steps += 1
        epoch_end = it % self.steps_per_epoch == 0
        if epoch_end:
            ev = self.evaluate(params)
            row.update({k: ev[k] for k in STEP_EVAL_COLUMNS})
            t_out = self.clock()
            self.epoch_times.append(t_out - self._t_epoch)
            self._t_epoch = t_out
            self.writer.epoch(
                {
                    'epoch': epoch,
                    'train_loss': ev['train_loss'],
                    'train_metric': ev['train_metric'],
                    'test_metric': ev['test_metric'],
                    'epoch_time_s': self.epoch_times[-1],
                }
            )
        self.writer.step(row)
        if epoch_end:
            self.writer.costs(self.costs())
        self._prev = (flat, loss, grad_norm)
        self._t_last = self.clock()

    def costs(self, peak_bytes=None):
        t = self.totals
        later = self.step_times[1:]
        costs = {
            'training_time_s': sum(self.epoch_times),
            'oracle_calls': t['oracle_calls'],
            **passes(t, self.product),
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

# The full-batch solvers: `pasc.py`'s option set and the Hessian product (LS-H is LS-GN's
# options on the exact product, as PETScML's demos run `ls`, TR-H TR-GN's as their `tr`;
# L-BFGS books none).
SECOND_ORDER = {
    'tr-gn': ('tr', GN_PRODUCT),
    'ls-gn': ('ls', GN_PRODUCT),
    'ls-h': ('ls', EXACT_PRODUCT),
    'tr-h': ('tr', EXACT_PRODUCT),
    'l-bfgs': ('l-bfgs', GN_PRODUCT),
}
SOLVERS = ('ref', *SECOND_ORDER)


def uses_trial_log(solver):
    """Whether `solver` is a trust region (TR-GN, TR-H): its δ and ρ come from `TrialLog`."""
    return solver in SECOND_ORDER and SECOND_ORDER[solver][0] == 'tr'


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--solver', required=True, choices=SOLVERS)
    p.add_argument('--steps', type=int, default=10, help='full-batch solvers: optimiser steps')
    p.add_argument('--epochs', type=int, default=2, help='ref: epochs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--init', choices=INITS, default='haiku', help='initialisation (CP1.3)')
    p.add_argument(
        '--fc2-scale',
        type=positive_float,
        default=1.0,
        help="fc2's initial kernel and bias times this (CP2.5's zero-output start)",
    )
    p.add_argument('--data', type=Path, required=True, help='burgers_data_R10.mat')
    p.add_argument('--runs', type=Path, required=True, help='parent of the run directory')
    p.add_argument(
        '--set',
        action='append',
        default=[],
        type=petsc_option,
        metavar='KEY=VALUE',
        help="a PETSc option over pasc.py's (full-batch solvers; CP2.2's ablations)",
    )
    p.add_argument(
        '--start',
        type=Path,
        help="full-batch solvers: start from REF's saved parameters (CP1.2's hybrid)",
    )
    p.add_argument(
        '--save-epochs',
        nargs='+',
        type=positive_int,
        default=[],
        metavar='K',
        help='ref: save the parameters after epoch K as ref-epoch<K>.npz (CP1.2)',
    )
    args = p.parse_args(argv)
    if args.set and args.solver == 'ref':
        p.error('--set is for the full-batch solvers')
    if args.start and args.solver == 'ref':
        p.error('--start is for the full-batch solvers')
    if args.start and not args.start.is_file():
        p.error(f'--start: no file {args.start}')
    if args.start and args.init != 'haiku':
        p.error("--init with --start: the start file is the parameters (REF's are from haiku)")
    if args.start and args.fc2_scale != 1:
        p.error('--fc2-scale with --start: the start file is the parameters')
    if args.save_epochs and args.solver != 'ref':
        p.error('--save-epochs is for ref')
    if any(k > args.epochs for k in args.save_epochs):
        p.error(f'--save-epochs past --epochs {args.epochs}')
    return args


def positive_float(text):
    """`--fc2-scale`'s value: finite and > 0 (0 zeroes every inner gradient)."""
    error = argparse.ArgumentTypeError(f'a finite number > 0, not {text!r}')
    try:
        value = float(text)
    except ValueError:
        raise error from None
    if not (math.isfinite(value) and value > 0):
        raise error
    return value


def positive_int(s):
    k = int(s)
    if k < 1:
        raise argparse.ArgumentTypeError(f'a positive integer, not {s}')
    return k


def save_files(epochs, steps_per_epoch):
    """REF's `--save-epochs` as {monitor iteration: file name}: the call at iteration
    K × `steps_per_epoch` holds the parameters after epoch K."""
    return {k * steps_per_epoch: f'ref-epoch{k}.npz' for k in epochs}


def petsc_option(kv):
    """`--set`'s KEY=VALUE as (key, value); no `/` or `:`, which would break the run
    directory's name or `-info`."""
    key, sep, value = kv.partition('=')
    if not (key and sep) or any(c in kv for c in '/:'):
        raise argparse.ArgumentTypeError(f'KEY=VALUE without / or :, not {kv!r}')
    return key, value


def with_overrides(opts, sets):
    """(`opts` with the `--set` options over them, the overrides as a dict)."""
    overrides = dict(sets)
    return {**opts, **overrides}, overrides


def run_name(args, unix_secs):
    """The run directory's name: solver, a non-default initialisation and fc2 scale, the
    overrides, the start file, seed."""
    tags = [] if args.init == 'haiku' else [args.init]
    tags += [] if args.fc2_scale == 1 else [f'fc2-{args.fc2_scale:g}']
    tags += [f'{k}-{v}' for k, v in args.set]
    if args.start:
        tags.append(f'from-{args.start.stem}')
    return '_'.join(['burgers_petscml', args.solver, *tags, f'seed{args.seed}', str(unix_secs)])


def _versions(petscml, petsc):
    out = {
        'python': sys.version.split()[0],
        'petsc': '.'.join(map(str, petsc.Sys.getVersion())),
    }
    for dist in ('petsc4py', 'mpi4py', 'jax', 'jaxlib', 'flax', 'optax', 'dm-haiku', 'numpy',
                 'scipy', 'torch', 'cupy'):  # fmt: skip
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    pkg = Path(petscml.__file__).parent
    git = ['git', '-C', str(pkg), 'rev-parse', 'HEAD']
    out['petscml_commit'] = subprocess.run(git, capture_output=True, text=True).stdout.strip()
    if not out['petscml_commit']:
        raise RuntimeError(f'no git commit for PETScML at {pkg} (CP0.1 installs a clone)')
    return out


def _pasc_options(petscml):
    """The paper's option sets, `demo/options/pasc.py` of the pinned clone."""
    root = Path(petscml.__file__).parents[2]
    spec = importlib.util.spec_from_file_location('pasc', root / 'demo/options/pasc.py')
    pasc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pasc)
    return pasc.solver_options


@dataclass
class Run:
    """A solver ready to train: what the shared tail of `main` needs from each builder."""

    solver: object  # PETScML's TAOSolver or SNESSolver
    steps_per_epoch: int
    fraction: float  # B / N
    expected_steps: int
    settings: dict
    step_info: Callable[[], dict]  # the solver's quantities for the step just closed
    product: Product = GN_PRODUCT  # the Hessian product, for oracle calls and passes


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
    return ref_run(pl, args, model, N_TRAIN, REF_BATCH)


def ref_run(pl, args, model, n_train, batch):
    """REF's solver on a built PETScML `model` whose loader gives minibatches of `batch` of
    `n_train` samples: Optax AdamW, lr 1e-3 halved every 100 epochs, weight decay 1e-4."""
    steps_per_epoch = model.epochsize
    assert steps_per_epoch == n_train // batch, steps_per_epoch
    schedule = pl.optax.exponential_decay(
        REF_LR, REF_HALVING_EPOCHS * steps_per_epoch, 0.5, staircase=True
    )
    optimizer = pl.optax.adamw(schedule, weight_decay=REF_WEIGHT_DECAY)
    steps = args.epochs * steps_per_epoch
    # epochsize 1: the wrapper monitors every step (a steps.csv row each)
    solver = pl.create_solver(model, optax_optimizer=optimizer, max_steps=steps, epochsize=1)
    settings = {
        'optimizer': 'optax.adamw (b1 0.9, b2 0.999, eps 1e-8)',
        'weight_decay': REF_WEIGHT_DECAY,
        'batch_size': batch,
        'lr': f'optax.exponential_decay({REF_LR}, {REF_HALVING_EPOCHS} epochs, 0.5, staircase)',
        'epochs': args.epochs,
        'loader': 'petscml DataLoader(shuffle, seed) in a PreloadLoader',
    }
    if args.save_epochs:
        settings['saved'] = list(save_files(args.save_epochs, steps_per_epoch).values())
    return Run(solver, steps_per_epoch, batch / n_train, steps, settings, dict)


def build_second_order(pl, args, model_def, xtr, ytr, trial_log=None):
    """TR-GN, LS-GN, LS-H, TR-H (SNES) or L-BFGS (TAO), full batch, as `SECOND_ORDER`, with
    the `--set` overrides; `trial_log`: a trust region's `TrialLog`."""
    full = pl.PreloadLoader([(xtr, ytr)], randomized=False, to_device='jax')
    model = pl.FlaxModel(model_def, loss_eq6, full, stochastic=False)
    return second_order_run(pl, args, model, trial_log)


def second_order_run(pl, args, model, trial_log=None):
    """A full-batch solver (`SECOND_ORDER[args.solver]`) on a built PETScML `model`, with
    `pasc.py`'s options and the `--set` overrides; `trial_log`: a trust region's `TrialLog`."""
    key, product = SECOND_ORDER[args.solver]
    model.gauss_newton = product is GN_PRODUCT  # Flax/TorchModel's default True
    opts, overrides = with_overrides(_pasc_options(pl.petscml)[key], args.set)
    option_db = pl.PETSc.Options()
    for k, v in opts.items():
        option_db[k] = v
    kind = 'tao' if key == 'l-bfgs' else 'snes'
    solver = pl.create_solver(model, solver_type=kind, max_steps=args.steps)
    settings = {'max_steps': args.steps, 'petsc_options': opts, 'overrides': overrides}

    if kind == 'tao':
        # PETScML's setMaximumFunctionEvaluations(-1) meant "unlimited" up to PETSc 3.21; in
        # 3.25.6, -1 is PETSC_DETERMINE, blmvm's default 4,000, which stopped CP1.1's first L-BFGS
        # run at step 1,918. Any other negative is PETSC_UNLIMITED (-3; petsc4py exports no
        # name for it), as in their PETSc.
        solver.tao.setMaximumFunctionEvaluations(-3)
        max_funcs = solver.tao.getMaximumFunctionEvaluations()
        assert max_funcs < 0, max_funcs
        settings['tao_max_funcs'] = max_funcs  # PETSC_UNLIMITED

        def lbfgs_info():
            _its, _f, _gnorm, _cnorm, step, _reason = solver.tao.getSolutionStatus()
            return {'alpha': step}

        return Run(solver, 1, 1.0, args.steps, settings, lbfgs_info, product)

    snes = solver.snes
    settings['gauss_newton'] = model.gauss_newton
    if key == 'tr':
        names = ('eta1', 'eta2', 'eta3', 't1', 't2')
        settings['tr_update'] = dict(zip(names, snes.getTRUpdateParameters()))
        names = ('delta_min', 'delta_max', 'delta_0')
        settings['tr_tolerances'] = dict(zip(names, snes.getTRTolerances()))
    ksp = snes.getKSP()
    ksp.setConvergenceHistory(reset=True)  # one solve's residuals, in the KSP's own norm
    settings['ksp_norm_type'] = str(ksp.getNormType())
    reasons = {v: k for k, v in vars(pl.PETSc.KSP.ConvergedReason).items() if isinstance(v, int)}
    direction = {}
    if key == 'ls':
        # the search direction before the line search scales it in place
        def precheck(_x, y):
            direction['norm'] = y.norm()
            return False

        snes.setLineSearchPreCheck(precheck)

    if trial_log is not None:
        trial_log.attach(ksp)
        settings['trial_log'] = trial_log.path.name

    def snes_info():
        history = ksp.getConvergenceHistory()
        info = {
            'cg_iterations': ksp.getIterationNumber(),
            'cg_stop': reasons.get(int(ksp.getConvergedReason()), ksp.getConvergedReason()),
            'cg_rel_residual': history[-1] / history[0] if len(history) and history[0] else None,
            'nu': ksp.getTolerances()[0],  # the rtol Eisenstat-Walker set for this solve
        }
        if trial_log is not None:
            info = trial_log.step(info)
        if 'norm' in direction:
            info['direction_norm'] = direction.pop('norm')
        return info

    return Run(solver, 1, 1.0, args.steps, settings, snes_info, product)


def main(argv=None):
    args = parse_args(argv)
    # Before any PETScML import: PETSc reads its arguments and picks the device then.
    from petscml import rc

    rc.seed = args.seed
    rc.petsc_args = [sys.argv[0], '-use_gpu_aware_mpi', '0', '-options_left']
    # made now: a trust region's trial log opens in it when PETSc starts
    run_dir = args.runs / run_name(args, int(time.time()))
    run_dir.mkdir(parents=True)
    trial_log = TrialLog(run_dir) if uses_trial_log(args.solver) else None
    if trial_log is not None:
        rc.petsc_args += trial_log.petsc_args

    import optax
    import petscml
    from petscml.jax import jax_backend
    from petscml.jax.flax import FlaxModel
    from petscml.petsc import PETSc, petsc_backend
    from petscml.petsc.solver import create_solver
    from petscml.torch import torch
    from petscml.utils.loader import DataLoader, PreloadLoader

    # PETScML and the modules it initialised, for the builders
    pl = SimpleNamespace(
        optax=optax,
        petscml=petscml,
        FlaxModel=FlaxModel,
        PETSc=PETSc,
        create_solver=create_solver,
        torch=torch,
        DataLoader=DataLoader,
        PreloadLoader=PreloadLoader,
    )
    assert str(petsc_backend.dtype) == 'float64' and jax_backend.dtype == 'float64'
    device = jax_backend.device
    (xtr, ytr), (xte, yte) = load_burgers(args.data)
    assert xtr.shape == (N_TRAIN, S, 2) and xte.shape == (N_TEST, S, 2)
    dev = jax.device_put(dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte), device)

    params = init_params(args.seed, args.init, args.fc2_scale)
    if args.start:
        params = load_params(args.start, params)
    params = jax.device_put(params, device)
    assert param_count(params) == PARAM_COUNT, param_count(params)
    model_def = FNO1d(**INITS[args.init])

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
        run = build_second_order(pl, args, model_def, xtr, ytr, trial_log)
    petsc_solver = run.solver.petsc_solver
    run.settings['petsc_type'] = petsc_solver.getType()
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
            'init': f'from {args.start}'
            if args.start
            else init_description(args.init, args.fc2_scale),
            'init_sha256': params_sha256(params),
            **({'start': str(args.start)} if args.start else {}),
        },
        'loss': "PETScML's eq. 6 (mean squared relative L2)",
        'metric': "PETScML's eq. 7 (mean relative L2)",
        'settings': run.settings,
        'oracle_rule': oracle_rule(run.product),
        'initial': evaluate(params),
        'device': str(device),
        'versions': _versions(petscml, PETSc),
    }
    writer = RunWriter(run_dir, config)
    monitor = Monitor(writer, evaluate, run.fraction, run.steps_per_epoch, product=run.product)

    def hook(_solver, it, p, loss, grad_norm):
        info = run.step_info() if it > 0 else {}
        monitor(it, p, loss, grad_norm, info, run.solver.dm.oracle_log)
        if it in saves:
            save_params(run_dir / saves[it], p)

    saves = save_files(args.save_epochs, run.steps_per_epoch)
    run.solver.set_monitor(hook, with_solver=True, with_params=True, with_loss=True)
    run.solver.train(x0=params)

    peak = (device.memory_stats() or {}).get('peak_bytes_in_use')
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
