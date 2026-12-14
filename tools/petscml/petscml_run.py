"""Replication CP4.5: the drivers' shared harness (P1's gate, F2; CP4.1's F2; CP2.3's F1-F2).

What `burgers_fno.py`, `navier_stokes_fno.py` and `curvature.py` share, with no model in it:
the shared run layout's writer (`RunWriter`), the monitor that turns PETScML's calls into its
rows (`Monitor`), PETScML's oracle rule, the trust region's trial log (`TrialLog`, PETSc's
`-info`), the solver table (`SECOND_ORDER`) and the solvers' builders (`ref_run`,
`second_order_run`), PETScML's start-up (`start_petscml`) and the tail of a run (`train`).

It imports neither JAX nor PETScML at module level: PETSc reads its arguments when PETScML is
first imported, so `start_petscml` imports it, and the Navier-Stokes driver stays free of JAX.
Everything but `start_petscml`, the builders and `train` runs without PETSc
(`test_burgers_fno.py`, `test_navier_stokes_fno.py`).
"""

import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REF_LR, REF_WEIGHT_DECAY, REF_HALVING_EPOCHS = 1e-3, 1e-4, 100

PROJECTION_NORM_COLUMNS = ['fc1_weight_norm', 'fc2_weight_norm']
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


# --- Oracle calls -------------------------------------------------------------------------------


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
    and `no_solve`, whether it took the Cauchy point without a KSP solve (tr.c's
    `use_cauchy`). A trial that falls back to the Cauchy point after a solve counts as solved:
    under pasc.py's fallback (PETSc's default, `newton`) only a zero-length solve does."""

    rho: float
    delta: float
    no_solve: bool


def tr_trials(lines):
    """The trials in PETSc's `-info` lines (`%g`: six significant digits)."""
    trials, no_solve = [], False
    for line in lines:
        if 'CP evaluated on boundary' in line:
            no_solve = True
        elif m := _TRIAL_END.search(line):
            trials.append(Trial(float(m[1]), float(m[2]), no_solve))
            no_solve = False
    return trials


def tr_step(trials, solves, cg):
    """A trust-region step's row values from its trials (the last accepted, the others rejected) and
    the KSP solves counted in it: δ and ρ of the accepted trial, the rejected trials as
    `backtracks`, and `cg`, the KSP's values after the step, which are the accepted trial's
    when it solved (its solve is the step's last); at the Cauchy point no CG values."""
    solving = sum(not t.no_solve for t in trials)
    if not trials or solving != solves:
        raise RuntimeError(
            f'{len(trials)} TR trials ({solving} with a KSP solve) against {solves} solves '
            'counted: the trial log was misread'
        )
    last = trials[-1]
    row = {'delta': last.delta, 'rho': last.rho, 'backtracks': len(trials) - 1}
    return {**row, **({'cg_stop': 'cauchy'} if last.no_solve else cg)}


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


# --- The run layout ------------------------------------------------------------------------------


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


def _jax_norm(v):
    """‖v‖ by JAX, as every run so far has computed the step norm (bit for bit); imported here
    so this module loads without JAX. PETScML's import has switched f64 on by now."""
    import jax
    import jax.numpy as jnp

    assert jax.config.read('jax_enable_x64'), 'f32 step norms: import PETScML (or JAX x64) first'
    return jnp.linalg.norm(v)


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
    parameters as one vector (the driver's: JAX's `ravel_pytree` for Flax, a concatenation
    for torch)."""

    def __init__(
        self,
        writer,
        evaluate,
        fraction,
        steps_per_epoch,
        flatten,
        clock=time.perf_counter,
        product=GN_PRODUCT,
    ):
        self.writer, self.evaluate, self.clock = writer, evaluate, clock
        self.flatten = flatten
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
        step_norm = float(_jax_norm(flat - prev_flat))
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


# --- The command line ---------------------------------------------------------------------------


def positive_int(s):
    k = int(s)
    if k < 1:
        raise argparse.ArgumentTypeError(f'a positive integer, not {s}')
    return k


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


# --- The solvers ---------------------------------------------------------------------------------


@dataclass
class Run:
    """A solver ready to train: what `train` needs from each builder."""

    solver: object  # PETScML's TAOSolver or SNESSolver
    model: object  # the PETScML model it trains (FlaxModel, TorchModel)
    steps_per_epoch: int
    fraction: float  # B / N
    expected_steps: int
    settings: dict
    step_info: Callable[[], dict]  # the solver's quantities for the step just closed
    product: Product = GN_PRODUCT  # the Hessian product, for oracle calls and passes
    saves: dict = field(default_factory=dict)  # {monitor iteration: file name} (REF, CP1.2)


def save_files(epochs, steps_per_epoch):
    """REF's `--save-epochs` as {monitor iteration: file name}: the call at iteration
    K × `steps_per_epoch` holds the parameters after epoch K."""
    return {k * steps_per_epoch: f'ref-epoch{k}.npz' for k in epochs}


def ref_run(pl, model, n_train, batch, epochs, save_epochs=()):
    """REF's solver on a built PETScML `model` whose loader gives minibatches of `batch` of
    `n_train` samples: Optax AdamW, lr 1e-3 halved every 100 epochs, weight decay 1e-4, for
    `epochs`; the parameters saved after each of `save_epochs` (`Run.saves`)."""
    steps_per_epoch = model.epochsize
    assert steps_per_epoch == n_train // batch, steps_per_epoch
    schedule = pl.optax.exponential_decay(
        REF_LR, REF_HALVING_EPOCHS * steps_per_epoch, 0.5, staircase=True
    )
    optimizer = pl.optax.adamw(schedule, weight_decay=REF_WEIGHT_DECAY)
    steps = epochs * steps_per_epoch
    # epochsize 1: the wrapper monitors every step (a steps.csv row each)
    solver = pl.create_solver(model, optax_optimizer=optimizer, max_steps=steps, epochsize=1)
    settings = {
        'optimizer': 'optax.adamw (b1 0.9, b2 0.999, eps 1e-8)',
        'weight_decay': REF_WEIGHT_DECAY,
        'batch_size': batch,
        'lr': f'optax.exponential_decay({REF_LR}, {REF_HALVING_EPOCHS} epochs, 0.5, staircase)',
        'epochs': epochs,
        'loader': 'petscml DataLoader(shuffle, seed) in a PreloadLoader',
    }
    saves = save_files(save_epochs, steps_per_epoch)
    if saves:
        settings['saved'] = list(saves.values())
    return Run(solver, model, steps_per_epoch, batch / n_train, steps, settings, dict, saves=saves)


def _lbfgs(pl, solver, model, settings, trial_log):
    """L-BFGS (TAO `blmvm`): the evaluation cap PETSc 3.21 had; α each step."""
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

    return lbfgs_info


def _krylov(pl, snes, settings):
    """The SNES solvers' KSP: its residual history and norm; per step its iterations, stop
    reason, relative residual and Eisenstat-Walker's rtol."""
    ksp = snes.getKSP()
    ksp.setConvergenceHistory(reset=True)  # one solve's residuals, in the KSP's own norm
    settings['ksp_norm_type'] = str(ksp.getNormType())
    reasons = {v: k for k, v in vars(pl.PETSc.KSP.ConvergedReason).items() if isinstance(v, int)}

    def snes_info():
        history = ksp.getConvergenceHistory()
        info = {
            'cg_iterations': ksp.getIterationNumber(),
            'cg_stop': reasons.get(int(ksp.getConvergedReason()), ksp.getConvergedReason()),
            'cg_rel_residual': history[-1] / history[0] if len(history) and history[0] else None,
            'nu': ksp.getTolerances()[0],  # the rtol Eisenstat-Walker set for this solve
        }
        return info

    return snes_info


def _trust_region(pl, solver, model, settings, trial_log):
    """TR (`newtontr`): its update parameters and tolerances; δ and ρ from `trial_log` if given
    (`curvature.py` runs without one)."""
    snes = solver.snes
    settings['gauss_newton'] = model.gauss_newton
    names = ('eta1', 'eta2', 'eta3', 't1', 't2')
    settings['tr_update'] = dict(zip(names, snes.getTRUpdateParameters()))
    names = ('delta_min', 'delta_max', 'delta_0')
    settings['tr_tolerances'] = dict(zip(names, snes.getTRTolerances()))
    snes_info = _krylov(pl, snes, settings)
    if trial_log is None:
        return snes_info
    trial_log.attach(snes.getKSP())
    settings['trial_log'] = trial_log.path.name
    return lambda: trial_log.step(snes_info())


def _line_search(pl, solver, model, settings, trial_log):
    """LS (`newtonls`): the search direction's norm, for α."""
    snes = solver.snes
    settings['gauss_newton'] = model.gauss_newton
    snes_info = _krylov(pl, snes, settings)
    direction = {}

    # the search direction before the line search scales it in place
    def precheck(_x, y):
        direction['norm'] = y.norm()
        return False

    snes.setLineSearchPreCheck(precheck)

    def ls_info():
        info = snes_info()
        if 'norm' in direction:
            info['direction_norm'] = direction.pop('norm')
        return info

    return ls_info


@dataclass(frozen=True)
class SecondOrder:
    """A full-batch solver: `pasc.py`'s option set, the PETSc object (`snes` or `tao`), the
    Hessian product (L-BFGS books none) and `configure(pl, solver, model, settings,
    trial_log)`, which sets it up and returns its `step_info`."""

    options: str
    kind: str
    product: Product
    configure: Callable

    @property
    def trust_region(self):
        """Whether δ and ρ come from a `TrialLog` (TR-GN, TR-H)."""
        return self.configure is _trust_region


# LS-H is LS-GN's options on the exact product, as PETScML's demos run `ls`; TR-H TR-GN's, as
# their `tr`.
SECOND_ORDER = {
    'tr-gn': SecondOrder('tr', 'snes', GN_PRODUCT, _trust_region),
    'ls-gn': SecondOrder('ls', 'snes', GN_PRODUCT, _line_search),
    'ls-h': SecondOrder('ls', 'snes', EXACT_PRODUCT, _line_search),
    'tr-h': SecondOrder('tr', 'snes', EXACT_PRODUCT, _trust_region),
    'l-bfgs': SecondOrder('l-bfgs', 'tao', GN_PRODUCT, _lbfgs),
}


def uses_trial_log(solver):
    """Whether `solver` is a trust region (TR-GN, TR-H): its δ and ρ come from `TrialLog`."""
    return solver in SECOND_ORDER and SECOND_ORDER[solver].trust_region


def _pasc_options(petscml):
    """The paper's option sets, `demo/options/pasc.py` of the pinned clone."""
    root = Path(petscml.__file__).parents[2]
    spec = importlib.util.spec_from_file_location('pasc', root / 'demo/options/pasc.py')
    pasc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pasc)
    return pasc.solver_options


def second_order_run(pl, model, solver, steps, sets=(), trial_log=None):
    """`SECOND_ORDER[solver]` on a built PETScML `model` for `steps` steps, with `pasc.py`'s
    options and the `--set` overrides `sets`; `trial_log`: a trust region's `TrialLog` (its δ
    and ρ in each step's row; `curvature.py` runs without one)."""
    entry = SECOND_ORDER[solver]
    assert trial_log is None or entry.trust_region, f'{solver} has no trust region to log'
    model.gauss_newton = entry.product is GN_PRODUCT  # Flax/TorchModel's default True
    opts, overrides = with_overrides(_pasc_options(pl.petscml)[entry.options], sets)
    option_db = pl.PETSc.Options()
    for k, v in opts.items():
        option_db[k] = v
    petscml_solver = pl.create_solver(model, solver_type=entry.kind, max_steps=steps)
    settings = {'max_steps': steps, 'petsc_options': opts, 'overrides': overrides}
    step_info = entry.configure(pl, petscml_solver, model, settings, trial_log)
    return Run(petscml_solver, model, 1, 1.0, steps, settings, step_info, entry.product)


# --- PETScML's start-up and the run ---------------------------------------------------------------


def start_petscml(seed, trial_log=None):
    """PETScML started with `seed` (`rc.seed`) and its PETSc arguments (one process, no
    GPU-aware MPI, unused options listed at the end, and a trust region's `-info` log),
    then the modules every driver uses, as a namespace for the builders. It must come before
    any other PETScML import: PETSc reads its arguments and picks the device then."""
    from petscml import rc

    rc.seed = seed
    rc.petsc_args = [sys.argv[0], '-use_gpu_aware_mpi', '0', '-options_left']
    if trial_log is not None:
        rc.petsc_args += trial_log.petsc_args

    import optax
    import petscml
    from petscml.petsc import PETSc, petsc_backend
    from petscml.petsc.solver import create_solver
    from petscml.torch import torch
    from petscml.utils.loader import DataLoader, PreloadLoader

    assert str(petsc_backend.dtype) == 'float64'
    return SimpleNamespace(
        optax=optax,
        petscml=petscml,
        PETSc=PETSc,
        create_solver=create_solver,
        torch=torch,
        DataLoader=DataLoader,
        PreloadLoader=PreloadLoader,
    )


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


def train(pl, run, run_dir, head, tail, evaluate, x0, flatten, save=None, trial_log=None,
          peak_bytes=lambda: None):  # fmt: skip
    """A built `run` trained from `x0` into `run_dir`, the shared tail of each driver's `main`
    (`head` and `tail` apart so `train_cfg.json` keeps its key order):
    `train_cfg.json` (`head`, the run's settings and oracle rule, `tail`, the versions), a
    row per step, `save(path, params)` at `run.saves`, the costs with `peak_bytes()`, then the
    summary on stdout. Returns 0."""
    petsc_solver = run.solver.petsc_solver
    run.settings['petsc_type'] = petsc_solver.getType()
    config = {
        **head,
        'settings': run.settings,
        'oracle_rule': oracle_rule(run.product),
        **tail,
        'versions': _versions(pl.petscml, pl.PETSc),
    }
    writer = RunWriter(run_dir, config)
    monitor = Monitor(
        writer, evaluate, run.fraction, run.steps_per_epoch, flatten, product=run.product
    )

    def hook(_solver, it, p, loss, grad_norm):
        info = run.step_info() if it > 0 else {}
        monitor(it, p, loss, grad_norm, info, run.solver.dm.oracle_log)
        if it in run.saves:
            save(run_dir / run.saves[it], p)

    run.solver.set_monitor(hook, with_solver=True, with_params=True, with_loss=True)
    run.solver.train(x0=x0)

    peak = peak_bytes()
    monitor.finish(peak)
    if trial_log is not None:
        trial_log.close()
    reason = petsc_solver.getConvergedReason()
    print(f'{head["solver"]}: {monitor.steps} steps, reason {reason}, {writer.path}')
    print(json.dumps(monitor.costs(peak), indent=2))
    run.solver.destroy()
    if monitor.steps != run.expected_steps:
        print(f'warning: {monitor.steps} steps, {run.expected_steps} asked', file=sys.stderr)
    return 0
