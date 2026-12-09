"""Replication CP2.3: the curvature near the initialisation (H5, H7), by Lanczos.

The extreme Ritz values of the Gauss-Newton matrix G and of the exact Hessian H of eq. 6's
loss, on the full batch, in f64: k Lanczos steps with full reorthogonalisation, from the
gradient (the Krylov space CG works in from a zero guess, so its smallest Ritz value is the
smallest curvature CG sees; G itself is singular, rank <= N s) and from a seeded random
vector (which finds negative curvature of H that the gradient misses). The products are
PETScML's (`flax.py`'s `_minibatch_hessian_mult_gn` and `_full`):

- file mode, any CPU or GPU, no PETSc: Burgers at a point, the driver's draw
  (`init:<seed>[:<init>[:<fc2 scale>]]`) or saved parameters (`<file>.npz`, CP1.2's
  `ref-epoch<K>.npz`), with the products written in JAX (`jax_products`);

      python curvature.py --data <burgers_data_R10.mat> --out <file.jsonl> \\
          --points init:42 init:42:he

- solver mode, the VM: `--solver tr-gn|ls-gn --steps n` trains from the point with the
  driver's PETScML solver and measures at iterations 0..n through PETScML's own Hessian
  `Mat` (`petscml_products`, any PETScML model, so Navier-Stokes' PyTorch one too); at
  iteration 0 it also records how far `jax_products`' Ritz values are from PETScML's.

One JSON record per line: the point (and iteration), loss, gradient norm, test metric,
operator, start, every Ritz value and their summary.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.linalg import eigh_tridiagonal

import burgers_fno as bf

OPERATORS = ('gn', 'hessian')
STARTS = ('grad', 'random')
# Ritz values within this fraction of the largest |value| of 0 count as 0, not as negative
# or positive curvature (round-off: G is PSD and singular).
ZERO_FRACTION = 1e-10


# --- Lanczos ------------------------------------------------------------------------------------


def lanczos(matvec, v0, k, tol=1e-10):
    """k Lanczos steps on the symmetric operator `matvec` from `v0`, with full
    reorthogonalisation (classical Gram-Schmidt twice), in f64 on the host: the tridiagonal's
    diagonal α (length m <= k) and off-diagonal β (length m - 1). Stops at m < k when the
    Krylov space is invariant (β below `tol` times the largest |α| or β so far)."""
    v0 = np.asarray(v0, np.float64)
    basis = np.empty((k, v0.size))
    basis[0] = v0 / np.linalg.norm(v0)
    alpha, beta = [], []
    for j in range(k):
        w = np.array(matvec(basis[j]), np.float64)  # a writable copy
        alpha.append(float(basis[j] @ w))
        if j == k - 1:
            break
        q = basis[: j + 1]
        for _ in range(2):
            w -= q.T @ (q @ w)
        b = float(np.linalg.norm(w))
        if b <= tol * max(np.abs(alpha).max(), *beta, 0.0):
            break
        beta.append(b)
        basis[j + 1] = w / b
    return np.array(alpha), np.array(beta)


def ritz(alpha, beta):
    """The Ritz values, ascending: the eigenvalues of the tridiagonal (α, β)."""
    return eigh_tridiagonal(alpha, beta, eigvals_only=True) if len(beta) else np.array(alpha)


def summary(values, rayleigh):
    """The smallest and largest Ritz values, the smallest positive one and the count of
    negative ones (both beyond `ZERO_FRACTION`), and the start vector's Rayleigh quotient."""
    zero = ZERO_FRACTION * np.abs(values).max()
    positive = values[values > zero]
    return {
        'ritz_min': float(values.min()),
        'ritz_max': float(values.max()),
        'ritz_min_positive': float(positive.min()) if positive.size else None,
        'negative_count': int((values < -zero).sum()),
        'rayleigh_start': float(rayleigh),
    }


# --- The products -------------------------------------------------------------------------------


@dataclass
class Products:
    """An operator family at one point: the flat gradient and {'gn', 'hessian'}: v -> A v on
    flat f64 host vectors, in one vector space."""

    grad: np.ndarray
    ops: dict[str, Callable[[np.ndarray], np.ndarray]]
    close: Callable[[], None] = lambda: None  # frees what the products hold (PETSc objects)


def jax_products(apply, params, x, y, loss=bf.loss_eq6):
    """G and H of `loss(apply({'params': θ}, x), y)` at `params`, as PETScML's `flax.py`
    computes them: G v by the forward's jvp, the loss's second derivative at the prediction
    (jvp of its gradient) and the forward's vjp; H v by the jvp of the gradient (forward over
    reverse). On `ravel_pytree`'s flat vectors."""
    theta, unravel = ravel_pytree(params)

    def forward(t):
        return apply({'params': unravel(t)}, x)

    def objective(t):
        return loss(forward(t), y)

    @jax.jit
    def gn(v):
        pred, jv = jax.jvp(forward, (theta,), (v,))
        _, d2l_jv = jax.jvp(jax.grad(lambda p: loss(p, y)), (pred,), (jv,))
        return jax.vjp(forward, theta)[1](d2l_jv)[0]

    @jax.jit
    def hessian(v):
        return jax.jvp(jax.grad(objective), (theta,), (v,))[1]

    def host(f):
        return lambda v: np.asarray(f(jnp.asarray(v, jnp.float64)), np.float64)

    return Products(
        np.asarray(jax.grad(objective)(theta), np.float64),
        {'gn': host(gn), 'hessian': host(hessian)},
    )


def petscml_products(model, dm, params):
    """G and H through PETScML's own Hessian `Mat` (`dm.create_hessian`) at `params`, for any
    PETScML model (checked with `FlaxModel`; `TorchModel` reads its parameters through
    `_training_mode`, to be checked with Navier-Stokes): `model.gauss_newton` picks the
    product for each multiplication and is restored after it. In PETSc's vector space (the
    gradient from `dm.compute_gradient`), copied to and from the host. On CUDA PETSc pads the
    vector (`align_size`), so a random start differs from file mode's; the gradient start
    does not (its padding is 0)."""
    x = dm.vector_from_params(params=params)
    g = dm.compute_gradient(x, cache_vec=False)
    grad = g.getArray(readonly=True).copy()
    mat = dm.create_hessian(x)
    vin, vout = x.duplicate(), x.duplicate()

    def product(gauss_newton):
        def mv(v):
            saved, model.gauss_newton = model.gauss_newton, gauss_newton
            try:
                vin.setArray(v)
                mat.mult(vin, vout)
            finally:
                model.gauss_newton = saved
            return vout.getArray(readonly=True).copy()

        return mv

    def close():
        for obj in (x, g, mat, vin, vout):
            obj.destroy()

    return Products(grad, {'gn': product(True), 'hessian': product(False)}, close)


def measure(products, k, operators=OPERATORS, starts=STARTS, seed=0):
    """Lanczos on each operator from each start (`grad`, or `random`: one seeded standard
    Gaussian shared by the operators); a record each with every Ritz value."""
    vectors = {
        'grad': products.grad,
        'random': np.random.default_rng(seed).standard_normal(products.grad.size),
    }
    records = []
    for op in operators:
        for start in starts:
            t = time.perf_counter()
            alpha, beta = lanczos(products.ops[op], vectors[start], k)
            values = ritz(alpha, beta)
            records.append(
                {
                    'operator': op,
                    'start': start,
                    'k': len(alpha),
                    'seconds': time.perf_counter() - t,
                    **summary(values, alpha[0]),
                    'ritz': values.tolist(),
                }
            )
    return records


def check_against(records, reference):
    """Adds to each gradient-start record `ritz_diff_rel`: the largest difference of its Ritz
    values from the `reference` record of the same operator (gradient start; that start is
    the same vector in any parameter ordering), over its largest Ritz value; inf when the
    two stopped at different k."""
    ref = {r['operator']: r['ritz'] for r in reference if r['start'] == 'grad'}
    for r in records:
        if r['start'] == 'grad' and r['operator'] in ref:
            a, b = np.array(r['ritz']), np.array(ref[r['operator']])
            diff = np.abs(a - b).max() if a.shape == b.shape else np.inf
            r['ritz_diff_rel'] = float(diff / max(abs(r['ritz_max']), np.finfo(float).tiny))


# --- Points -------------------------------------------------------------------------------------


class Point(NamedTuple):
    """Where to measure: its spec, and `load()`, the parameters there."""

    label: str
    load: Callable[[], dict]


def parse_point(spec):
    """`init:<seed>[:<init>[:<fc2 scale>]]` (the driver's draw) or `<file>.npz`;
    `ValueError` otherwise."""
    if spec.endswith('.npz'):
        return Point(spec, lambda: load_npz(spec, bf.init_params(0)))
    head, *rest = spec.split(':')
    if head != 'init' or not 1 <= len(rest) <= 3:
        raise ValueError(f'not init:<seed>[:<init>[:<fc2 scale>]] or <file>.npz: {spec!r}')
    seed = int(rest[0])
    init = rest[1] if len(rest) > 1 else 'haiku'
    if init not in bf.INITS:
        raise ValueError(f'{spec!r}: init {init!r} not one of {list(bf.INITS)}')
    try:
        scale = bf.positive_float(rest[2]) if len(rest) > 2 else 1.0
    except argparse.ArgumentTypeError as e:
        raise ValueError(f'{spec!r}: fc2 scale {e}') from None
    return Point(spec, lambda: bf.init_params(seed, init, scale))


def load_npz(path, like):
    """Parameters saved as CP1.2's `save_params` (#245) does, in `like`'s tree; `ValueError`
    unless the names and shapes are `like`'s.
    shortcut: #245's `load_params` written again; call `bf.load_params` once #245 merges."""
    with np.load(path, allow_pickle=False) as f:
        saved = {n: f[n] for n in f.files}
    want = bf.flat_params(like)
    if {n: a.shape for n, a in saved.items()} != {n: np.shape(p) for n, p in want}:
        raise ValueError(f'{path}: not the parameters of this model')
    return jax.tree_util.tree_unflatten(
        jax.tree_util.tree_structure(like), [jnp.asarray(saved[n]) for n, _ in want]
    )


# --- The runs -----------------------------------------------------------------------------------


def evaluator(model_def, xtr, ytr, xte, yte):
    """params -> {'loss' (eq. 6, train), 'test_metric' (eq. 7)}."""

    @jax.jit
    def ev(p):
        return {
            'loss': bf.loss_eq6(model_def.apply({'params': p}, xtr), ytr),
            'test_metric': bf.metric_eq7(model_def.apply({'params': p}, xte), yte),
        }

    return lambda p: {k: float(v) for k, v in ev(p).items()}


class Sink:
    """Records as JSON lines in `path` (flushed each), and a line each on stdout."""

    def __init__(self, path):
        self._file = open(path, 'a')  # noqa: SIM115 (closed by close())

    def __call__(self, context, records):
        for r in records:
            self._file.write(json.dumps({**context, **r}) + '\n')
            print(
                f'{context["point"]} it={context.get("iteration", "-")} {r["operator"]:>7} '
                f'{r["start"]:>6} k={r["k"]:3d} min={r["ritz_min"]:+.3e} '
                f'max={r["ritz_max"]:.3e} neg={r["negative_count"]} '
                f'rayleigh={r["rayleigh_start"]:+.3e} ({r["seconds"]:.0f} s)',
                flush=True,
            )
        self._file.flush()

    def close(self):
        self._file.close()


def file_mode(args, data, sink):
    (xtr, ytr), (xte, yte) = data
    model_def = bf.FNO1d()  # the initialisation changes the draw only, not the forward
    ev = evaluator(model_def, xtr, ytr, xte, yte)
    for point in args.points:
        params = point.load()
        prods = jax_products(model_def.apply, params, xtr, ytr)
        context = {
            'point': point.label,
            **ev(params),
            'grad_norm': float(np.linalg.norm(prods.grad)),
        }
        sink(context, measure(prods, args.k, args.operators, args.starts, args.lanczos_seed))


def solver_mode(args, data, sink):
    """The driver's PETScML solver from `args.points[0]` for `args.steps` steps, measured at
    each monitor call (VM; PETSc)."""
    from petscml import rc

    rc.seed = args.seed
    rc.petsc_args = [sys.argv[0], '-use_gpu_aware_mpi', '0', '-options_left']
    import petscml
    from petscml.jax import jax_backend
    from petscml.jax.flax import FlaxModel
    from petscml.petsc import PETSc
    from petscml.petsc.solver import create_solver
    from petscml.utils.loader import PreloadLoader

    pl = SimpleNamespace(
        petscml=petscml,
        FlaxModel=FlaxModel,
        PETSc=PETSc,
        create_solver=create_solver,
        PreloadLoader=PreloadLoader,
    )
    from petscml.petsc import petsc_backend

    assert str(petsc_backend.dtype) == 'float64' and jax_backend.dtype == 'float64'
    device = jax_backend.device
    (xtr, ytr), (xte, yte) = data
    point = args.points[0]
    params = jax.device_put(point.load(), device)
    model_def = bf.FNO1d()
    dev = jax.device_put((xtr, ytr, xte, yte), device)
    ev = evaluator(model_def, *dev)
    run = bf.build_second_order(pl, args, model_def, xtr, ytr)
    model, dm = run.solver.dm._petscml_f, run.solver.dm

    def hook(_solver, it, p, loss, grad_norm):
        prods = petscml_products(model, dm, p)
        context = {
            'point': point.label,
            'solver': args.solver,
            'iteration': it,
            'solver_loss': float(loss),
            'solver_grad_norm': float(grad_norm),
            **ev(p),
            'grad_norm': float(np.linalg.norm(prods.grad)),
        }
        records = measure(prods, args.k, args.operators, args.starts, args.lanczos_seed)
        prods.close()
        if it == 0:  # our products against PETScML's
            ours = jax_products(model_def.apply, p, dev[0], dev[1])
            check_against(records, measure(ours, args.k, args.operators, ('grad',)))
            worst[0] = max(r.get('ritz_diff_rel', 0.0) for r in records)
        sink(context, records)

    worst = [0.0]  # iteration 0's largest ritz_diff_rel

    run.solver.set_monitor(hook, with_solver=True, with_params=True, with_loss=True)
    run.solver.train(x0=params)
    run.solver.destroy()
    if not worst[0] <= args.max_diff:
        print(f'FAILED: our products differ from PETScML\'s, ritz_diff_rel {worst[0]:.2e} > '
              f'{args.max_diff:g}', file=sys.stderr)  # fmt: skip
        return 1
    return 0


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', type=Path, required=True, help='burgers_data_R10.mat')
    p.add_argument('--out', type=Path, required=True, help='JSON lines, appended')
    p.add_argument(
        '--points',
        nargs='+',
        type=point_arg,
        required=True,
        help='init:<seed>[:<init>[:<fc2 scale>]] or <file>.npz (solver mode: one)',
    )
    p.add_argument('--k', type=int, default=100, help="Lanczos steps (pasc.py's CG cap)")
    p.add_argument('--operators', nargs='+', choices=OPERATORS, default=list(OPERATORS))
    p.add_argument('--starts', nargs='+', choices=STARTS, default=list(STARTS))
    p.add_argument('--lanczos-seed', type=int, default=0, help="the random start's seed")
    p.add_argument('--solver', choices=('tr-gn', 'ls-gn'), help='solver mode (PETSc)')
    p.add_argument('--steps', type=int, default=8, help='solver mode: steps to measure')
    p.add_argument('--seed', type=int, default=42, help="solver mode: PETScML's rc.seed")
    p.add_argument(
        '--max-diff',
        type=float,
        default=1e-8,
        help="solver mode: exit 1 if iteration 0's ritz_diff_rel exceeds it",
    )
    args = p.parse_args(argv)
    if args.solver and len(args.points) != 1:
        p.error('solver mode measures from one point')
    args.set = []  # build_second_order's overrides: none
    return args


def point_arg(spec):
    try:
        return parse_point(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def main(argv=None):
    args = parse_args(argv)
    data = bf.load_burgers(args.data)
    sink = Sink(args.out)
    try:
        return (solver_mode if args.solver else file_mode)(args, data, sink) or 0
    finally:
        sink.close()


if __name__ == '__main__':
    sys.exit(main())
