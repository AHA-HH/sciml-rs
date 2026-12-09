"""Replication CP2.3: the parts of `curvature.py` that run without PETSc, against explicit
matrices. Run as `test_burgers_fno.py` (its docstring):

    python -m pytest tools/petscml/test_curvature.py
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

import burgers_fno as bf
import curvature as cv


def symmetric(eigenvalues, seed=0):
    """Q diag(λ) Qᵀ with a random orthogonal Q, and Q."""
    n = len(eigenvalues)
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return (q * eigenvalues) @ q.T, q


def test_lanczos_full_space_gives_the_spectrum():
    lam = np.linspace(-3.0, 5.0, 30)
    a, _ = symmetric(lam)
    v0 = np.random.default_rng(1).standard_normal(30)
    values = cv.ritz(*cv.lanczos(lambda v: a @ v, v0, 30))
    np.testing.assert_allclose(values, np.linalg.eigvalsh(a), rtol=1e-10, atol=1e-10)


def test_lanczos_partial_ritz_values_interlace():
    lam = np.concatenate([np.linspace(0.0, 1.0, 199), [10.0]])  # a gap below λ_max
    a, _ = symmetric(lam, seed=2)
    v0 = np.random.default_rng(3).standard_normal(200)
    values = cv.ritz(*cv.lanczos(lambda v: a @ v, v0, 8))
    assert len(values) == 8
    assert values.min() >= lam.min() - 1e-12 and values.max() <= lam.max() + 1e-12
    assert abs(values.max() - 10.0) < 1e-6


def test_lanczos_stops_on_an_invariant_subspace():
    lam = np.arange(1.0, 21.0)
    a, q = symmetric(lam, seed=4)
    v0 = q[:, [2, 7, 15]] @ np.array([1.0, -2.0, 0.5])
    alpha, beta = cv.lanczos(lambda v: a @ v, v0, 20)
    assert len(alpha) == 3 and len(beta) == 2
    np.testing.assert_allclose(cv.ritz(alpha, beta), [3.0, 8.0, 16.0], rtol=1e-10)


def test_summary_of_ritz_values():
    s = cv.summary(np.array([-2.0, -0.5, 0.0, 1e-3, 4.0]), rayleigh=0.25)
    assert s == {
        'ritz_min': -2.0,
        'ritz_max': 4.0,
        'ritz_min_positive': 1e-3,
        'negative_count': 2,
        'rayleigh_start': 0.25,
    }
    assert cv.summary(np.array([-1.0]), rayleigh=-1.0)['ritz_min_positive'] is None


class Tiny(nn.Module):
    """Two dense layers with GELU, 4 -> 5 -> 3: 43 parameters."""

    @nn.compact
    def __call__(self, x):
        return nn.Dense(3, param_dtype=jnp.float64)(
            jax.nn.gelu(nn.Dense(5, param_dtype=jnp.float64)(x))
        )


def tiny_problem(seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = jax.random.normal(k[0], (6, 4), jnp.float64)
    y = jax.random.normal(k[1], (6, 3), jnp.float64)
    model = Tiny()
    params = model.init(k[2], x)['params']
    return model, params, x, y


def explicit_matrices(model, params, x, y):
    """G = Jᵀ ∇²ℓ J and H = ∇²_θ ℓ, by `jax.jacfwd` and `jax.hessian`."""
    theta, unravel = ravel_pytree(params)

    def out(t):
        return model.apply({'params': unravel(t)}, x)

    pred = out(theta)
    jac = jax.jacfwd(lambda t: out(t).ravel())(theta)
    hl = jax.hessian(lambda p: bf.loss_eq6(p.reshape(pred.shape), y))(pred.ravel())
    hess = jax.hessian(lambda t: bf.loss_eq6(out(t), y))(theta)
    return np.asarray(jac.T @ hl @ jac), np.asarray(hess)


def test_products_match_explicit_matrices():
    model, params, x, y = tiny_problem()
    g, h = explicit_matrices(model, params, x, y)
    prods = cv.jax_products(model.apply, params, x, y)
    theta = ravel_pytree(params)[0]
    np.testing.assert_allclose(
        prods.grad,
        jax.grad(lambda t: bf.loss_eq6(model.apply({'params': ravel_pytree(params)[1](t)}, x), y))(
            theta
        ),
        rtol=1e-12,
        atol=1e-14,
    )
    for v in np.random.default_rng(5).standard_normal((3, theta.size)):
        np.testing.assert_allclose(prods.ops['gn'](v), g @ v, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(prods.ops['hessian'](v), h @ v, rtol=1e-12, atol=1e-13)


def test_gn_is_psd_and_hessian_finds_negative_curvature():
    model, params, x, y = tiny_problem(seed=3)
    g, h = explicit_matrices(model, params, x, y)
    lam_h = np.linalg.eigvalsh(h)
    assert lam_h[0] < 0  # the test's premise: H has negative curvature here
    prods = cv.jax_products(model.apply, params, x, y)
    n = prods.grad.size
    records = cv.measure(prods, k=n, operators=('gn', 'hessian'), starts=('random',), seed=0)
    by_op = {r['operator']: r for r in records}
    gn = by_op['gn']
    assert gn['ritz_min'] >= -1e-12 * gn['ritz_max']
    np.testing.assert_allclose(gn['ritz_max'], np.linalg.eigvalsh(g)[-1], rtol=1e-8)
    np.testing.assert_allclose(by_op['hessian']['ritz_min'], lam_h[0], rtol=1e-8)
    assert by_op['hessian']['negative_count'] == int((lam_h < 0).sum())


def test_measure_records():
    model, params, x, y = tiny_problem()
    prods = cv.jax_products(model.apply, params, x, y)
    records = cv.measure(prods, k=5, operators=('gn', 'hessian'), starts=('grad', 'random'))
    assert [(r['operator'], r['start']) for r in records] == [
        ('gn', 'grad'),
        ('gn', 'random'),
        ('hessian', 'grad'),
        ('hessian', 'random'),
    ]
    for r in records:
        assert r['k'] == 5 == len(r['ritz'])
    # the gradient start's Rayleigh quotient is gᵀAg / gᵀg
    g = prods.grad
    want = g @ prods.ops['gn'](g) / (g @ g)
    np.testing.assert_allclose(records[0]['rayleigh_start'], want, rtol=1e-12)


def test_point_spec_parses(tmp_path):
    for spec, want in (
        ('init:42', bf.init_params(42)),
        ('init:42:he', bf.init_params(42, 'he')),
        ('init:7:haiku:0.01', bf.init_params(7, 'haiku', 0.01)),
    ):
        point = cv.parse_point(spec)
        assert point.label == spec
        assert bf.params_sha256(point.load()) == bf.params_sha256(want)
    f = tmp_path / 'ref-epoch1.npz'
    np.savez(f, **{n: np.asarray(p, np.float64) for n, p in bf.flat_params(bf.init_params(3))})
    point = cv.parse_point(str(f))
    assert point.label == str(f)
    assert bf.params_sha256(point.load()) == bf.params_sha256(bf.init_params(3))
    for bad in ('init', 'init:x', 'init:42:xavier', 'init:42:haiku:0', 'init:1:he:1:2', 'p.pt'):
        with pytest.raises(ValueError):
            cv.parse_point(bad)


def test_npz_round_trip(tmp_path):
    params = bf.init_params(42)
    f = tmp_path / 'p.npz'
    # #245's save_params format: every leaf under its flat_params name, f64
    np.savez(f, **{n: np.asarray(p, np.float64) for n, p in bf.flat_params(params)})
    back = cv.load_npz(f, bf.init_params(0))
    assert bf.params_sha256(back) == bf.params_sha256(params)
    np.savez(f, **{'fc0/kernel': np.zeros((3, 3))})
    with pytest.raises(ValueError):
        cv.load_npz(f, params)


def test_check_against_the_reference():
    model, params, x, y = tiny_problem()
    prods = cv.jax_products(model.apply, params, x, y)
    records = cv.measure(prods, k=6, operators=('gn', 'hessian'))
    # the same operator in a permuted parameter order: the gradient start's Ritz values agree
    perm = np.random.default_rng(9).permutation(prods.grad.size)
    inv = np.argsort(perm)

    def permute(f):
        return lambda v: f(v[inv])[perm]

    permuted = cv.Products(prods.grad[perm], {k: permute(f) for k, f in prods.ops.items()})
    cv.check_against(
        records, cv.measure(permuted, k=6, operators=('gn', 'hessian'), starts=('grad',))
    )
    for r in records:
        if r['start'] == 'grad':
            assert r['ritz_diff_rel'] < 1e-12
        else:
            assert 'ritz_diff_rel' not in r
    cv.check_against(records, cv.measure(prods, k=3, operators=('gn',), starts=('grad',)))
    assert records[0]['ritz_diff_rel'] == np.inf


def test_parse_args():
    args = cv.parse_args(['--data', 'd.mat', '--out', 'o.jsonl', '--points', 'init:42', 'a.npz'])
    assert [p.label for p in args.points] == ['init:42', 'a.npz']
    assert (args.k, args.operators, args.starts, args.solver) == (
        100,
        ['gn', 'hessian'],
        ['grad', 'random'],
        None,
    )
    args = cv.parse_args(
        ['--data', 'd', '--out', 'o', '--points', 'init:42:he', '--solver', 'tr-gn']
    )
    assert (args.solver, args.steps, args.set) == ('tr-gn', 8, [])  # build_second_order's fields
    for bad in (['--points', 'init:42', 'init:43', '--solver', 'ls-gn'], ['--points', 'init:x']):
        with pytest.raises(SystemExit):
            cv.parse_args(['--data', 'd', '--out', 'o', *bad])
