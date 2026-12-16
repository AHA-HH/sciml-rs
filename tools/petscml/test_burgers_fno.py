"""Replication CP0.2: the parts of `burgers_fno.py` and `petscml_run.py` that run without PETSc.

Run with the pixi pins (or a venv with jax 0.12.1, flax 0.12.12, dm-haiku 0.0.17, optax
0.2.9, numpy, scipy, pytest):

    python -m pytest tools/petscml/test_burgers_fno.py

`test_replication_plots_reads_the_layout` also runs the crate's `replication_plots` example
(cargo, from the repository root); it is skipped when cargo is missing.
"""

import csv
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.io

import burgers_fno as bf
import petscml_run as pr

REPO = Path(__file__).resolve().parents[2]
KEY = jax.random.PRNGKey(7)


def test_parameter_count_is_the_papers():
    params = bf.init_params(42)
    assert bf.param_count(params) == 549_569
    sizes = {name: int(np.size(p)) for name, p in bf.flat_params(params)}
    assert sizes['fc0/kernel'] + sizes['fc0/bias'] == 192
    for i in range(4):
        assert sizes[f'spectral_{i}/weights_re'] + sizes[f'spectral_{i}/weights_im'] == 131_072
        assert sizes[f'w_{i}/kernel'] + sizes[f'w_{i}/bias'] == 4_160
    assert sizes['fc1/kernel'] + sizes['fc1/bias'] == 8_320
    assert sizes['fc2/kernel'] + sizes['fc2/bias'] == 129


def _haiku_draw(make):
    """Haiku's initialiser `make()` drawn inside a transform, and the key it drew from."""

    def key_only():
        return hk.next_rng_key()

    def draw():
        return make()

    rng = jax.random.PRNGKey(3)
    key = hk.transform(key_only).apply({}, rng)
    return key, hk.transform(draw).apply({}, rng)


@pytest.mark.parametrize('stddev', [1 / np.sqrt(2), 1 / np.sqrt(64), 1 / np.sqrt(128)])
def test_truncated_normal_is_haikus_bit_for_bit(stddev):
    shape = (64, 128)
    key, want = _haiku_draw(lambda: hk.initializers.TruncatedNormal(stddev)(shape, jnp.float64))
    got = bf.haiku_truncated_normal(stddev)(key, shape, jnp.float64)
    assert want.dtype == got.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_linear_init_is_haikus_linear_bit_for_bit():
    def linear():
        return hk.Linear(128)(jnp.zeros((1, 64), jnp.float64))

    rng = jax.random.PRNGKey(5)
    want = hk.transform(linear).init(rng)['linear']

    def key_only():
        return hk.next_rng_key()

    key = hk.transform(key_only).apply({}, rng)
    got = bf.haiku_linear_init(key, (64, 128), jnp.float64)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want['w']))
    assert not np.any(np.asarray(want['b']))


def test_uniform_is_haikus_bit_for_bit():
    shape = (64, 64, 16)
    scale = 1 / (64 * 64)
    key, want = _haiku_draw(lambda: hk.initializers.RandomUniform(0.0, scale)(shape, jnp.float64))
    got = bf.haiku_uniform(scale)(key, shape, jnp.float64)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_every_layer_has_haikus_distribution():
    flat = dict(bf.flat_params(bf.init_params(42)))
    # σ of N(0, 1) truncated to ±2
    trunc = 0.8796256610342398
    for name, p in flat.items():
        p = np.asarray(p)
        assert p.dtype == np.float64, name
        if name.endswith('/bias'):
            assert not np.any(p), name
        elif name.endswith('/kernel'):
            stddev = 1 / np.sqrt(p.shape[0])
            assert np.all(np.abs(p) <= 2 * stddev), name
            assert abs(p.std() / (stddev * trunc) - 1) < (0.3 if p.size < 200 else 0.05), name
        else:
            assert np.all(p >= 0) and np.all(p < 1 / 4096), name
            assert abs(p.mean() * 4096 * 2 - 1) < 0.02, name


def test_the_initialisation_is_the_seeds():
    a, b, c = bf.init_params(42), bf.init_params(42), bf.init_params(43)
    assert bf.params_sha256(a) == bf.params_sha256(b)
    assert bf.params_sha256(a) != bf.params_sha256(c)
    for (_, x), (_, y) in zip(bf.flat_params(a), bf.flat_params(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


# The default draw at seed 42 before CP1.3, per JAX backend: the GPU's from CP0.2's and CP1.1's
# runs on the VM (`train_cfg.json`'s `init_sha256`), the CPU's from `main` at 1fced52 on the
# Mac (aarch64). XLA's truncated normal differs between the two in the last bits.
# shortcut: one CPU (aarch64) recorded; another CPU architecture or backend may need its own
# hash, add it here if the test fails there.
INIT_SHA256_SEED42 = {
    'gpu': 'ee364c503971cfcf2f1bc4d61f875fb1865af8bf3ae751593a798a8baf648534',
    'cpu': '582cad03b025c22fd425bd2d431dd036efbccf55aef6f5c259b21e1d35ab151d',
}


def test_the_default_initialisation_is_unchanged():
    start = bf.parse_args(['--solver', 'tr-gn', '--data', 'd', '--runs', 'r']).start
    assert start == bf.Start('init:42', 42, 'haiku', 1.0, None) == bf.Start.parse('init:42')
    want = INIT_SHA256_SEED42[jax.default_backend()]
    assert bf.params_sha256(start.params()) == want
    assert bf.params_sha256(bf.init_params(42)) == want
    assert bf.params_sha256(bf.init_params(42, 'haiku')) == want
    assert bf.params_sha256(bf.init_params(42, 'haiku', 1.0)) == want
    assert start.description() == bf.init_description('haiku', 1.0) == bf.INITS['haiku'].description
    assert bf.INITS['haiku'].description == (
        'dense: Haiku Linear default, TruncatedNormal(1/sqrt(fan_in)) cut at '
        '±2, zero bias; spectral: Haiku RandomUniform(0, 1/(c_in c_out)) per part; '
        'jax.random.PRNGKey(seed)'
    )


def test_he_is_haikus_variance_scaling_bit_for_bit():
    shape = (64, 128)
    key, want = _haiku_draw(lambda: hk.initializers.VarianceScaling(2.0)(shape, jnp.float64))
    got = bf.INITS['he'].kwargs['dense_init'](key, shape, jnp.float64)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_he_changes_only_the_dense_kernels():
    he = dict(bf.flat_params(bf.init_params(42, 'he')))
    haiku = dict(bf.flat_params(bf.init_params(42)))
    assert he.keys() == haiku.keys()
    for name, p in he.items():
        p, q = np.asarray(p), np.asarray(haiku[name])
        if name.endswith('/kernel'):
            # VarianceScaling(2.0): N(0, 2 / fan_in) truncated at ±2σ, σ corrected
            stddev = np.sqrt(2 / p.shape[0]) / 0.8796256610342398
            assert np.all(np.abs(p) <= 2 * stddev), name
            assert abs(p.std() / np.sqrt(2 / p.shape[0]) - 1) < (0.3 if p.size < 200 else 0.05)
        else:
            np.testing.assert_array_equal(p, q, err_msg=name)


@pytest.mark.parametrize('init', ['haiku', 'he'])
def test_fc2_scale_scales_only_fc2(init):
    c = 1e-3
    scaled = dict(bf.flat_params(bf.init_params(42, init, c)))
    plain = dict(bf.flat_params(bf.init_params(42, init)))
    assert scaled.keys() == plain.keys()
    for name, p in scaled.items():
        q = np.asarray(plain[name])
        want = c * q if name.startswith('fc2/') else q
        np.testing.assert_array_equal(np.asarray(p), want, err_msg=name)
    assert bf.init_description(init, c) == bf.INITS[init].description + (
        '; fc2 kernel and bias x 0.001 (CP2.5)'
    )


def test_fc2_scale_shrinks_the_output():
    c = 1e-3
    x = jnp.asarray(bf.with_grid(np.random.default_rng(2).standard_normal((3, 128))))
    plain = bf.FNO1d().apply({'params': bf.init_params(42)}, x)
    scaled = bf.FNO1d().apply({'params': bf.init_params(42, 'haiku', c)}, x)
    np.testing.assert_allclose(np.asarray(scaled), c * np.asarray(plain), rtol=1e-12, atol=0)


def test_fc2_scale_name_and_refusals():
    def args(*extra):
        return bf.parse_args(['--solver', 'ref', *extra, '--data', 'd', '--runs', 'r'])

    # the names of CP2.5's runs (then `--fc2-scale 1e-3`, `--init he --fc2-scale 1e-4`)
    assert bf.run_name(args(), 7) == 'burgers_petscml_ref_seed42_7'
    assert bf.run_name(args('--start', 'init:42:haiku:1e-3'), 7) == (
        'burgers_petscml_ref_fc2-0.001_seed42_7'
    )
    assert bf.run_name(args('--start', 'init:42:he:1e-4'), 7) == (
        'burgers_petscml_ref_he_fc2-0.0001_seed42_7'
    )
    assert bf.run_name(args('--seed', '43', '--start', 'init:43:he:0.01'), 7) == (
        'burgers_petscml_ref_he_fc2-0.01_seed43_7'
    )
    for bad in ('0', '-1e-3', 'nan', 'inf', 'x'):
        with pytest.raises(SystemExit):
            args('--start', f'init:42:haiku:{bad}')


def _li_forward(flat, x):
    """Li et al.'s FNO1d (`fourier_1d.py`) in NumPy, GELU for ReLU, channels last."""

    def gelu(v):
        return np.asarray(jax.nn.gelu(jnp.asarray(v), approximate=bf.GELU_APPROXIMATE))

    def dense(v, name):
        return v @ np.asarray(flat[f'{name}/kernel']) + np.asarray(flat[f'{name}/bias'])

    h = dense(x, 'fc0')
    s = h.shape[1]
    for i in range(4):
        w = np.asarray(flat[f'spectral_{i}/weights_re']) + 1j * np.asarray(
            flat[f'spectral_{i}/weights_im']
        )
        h_ft = np.fft.rfft(h, axis=1)
        out_ft = np.zeros((h.shape[0], s // 2 + 1, w.shape[1]), complex)
        out_ft[:, :16] = np.einsum('bxi,iox->bxo', h_ft[:, :16], w)
        h = np.fft.irfft(out_ft, n=s, axis=1) + dense(h, f'w_{i}')
        if i < 3:
            h = gelu(h)
    return dense(gelu(dense(h, 'fc1')), 'fc2')[..., 0]


def test_forward_is_lis_fno1d():
    params = bf.init_params(42)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 128))
    x = bf.with_grid(a)
    got = np.asarray(bf.FNO1d().apply({'params': params}, jnp.asarray(x), train=False))
    want = _li_forward(dict(bf.flat_params(params)), x)
    assert got.shape == (3, 128)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())


def test_loss_metric_and_output_ratio_closed_forms():
    y = jnp.asarray(np.random.default_rng(1).standard_normal((5, 128)))
    zero = jnp.zeros_like(y)
    assert float(bf.loss_eq6(zero, y)) == pytest.approx(1.0, abs=1e-15)
    assert float(bf.metric_eq7(zero, y)) == pytest.approx(1.0, abs=1e-15)
    assert float(bf.loss_eq6(2 * y, y)) == pytest.approx(1.0, abs=1e-15)
    assert float(bf.metric_eq7(2 * y, y)) == pytest.approx(1.0, abs=1e-15)
    assert float(bf.loss_eq6(y, y)) == 0.0
    assert float(bf.metric_eq7(3 * y, y)) == pytest.approx(2.0, abs=1e-15)
    assert float(bf.loss_eq6(3 * y, y)) == pytest.approx(4.0, abs=1e-14)
    assert float(bf.output_norm_ratio(0.5 * y, y)) == pytest.approx(0.5, abs=1e-15)
    # mean over samples of the per-sample ratio
    pred = y.at[0].multiply(3.0)
    assert float(bf.metric_eq7(pred, y)) == pytest.approx(2.0 / 5, abs=1e-15)


def test_load_burgers_splits_and_strides(tmp_path):
    n, raw = 12, 8192
    a = np.arange(n * raw, dtype=np.float64).reshape(n, raw)
    path = tmp_path / 'burgers_data_R10.mat'
    scipy.io.savemat(path, {'a': a, 'u': -a})
    data = bf.load_burgers(path, n_train=7, n_test=3)
    (xtr, ytr), (xte, yte) = data
    assert xtr.shape == (7, 128, 2) and ytr.shape == (7, 128)
    assert xte.shape == (3, 128, 2) and yte.shape == (3, 128)
    np.testing.assert_array_equal(xtr[..., 0], a[:7, ::64])
    np.testing.assert_array_equal(xte[..., 0], a[-3:, ::64])
    np.testing.assert_array_equal(yte, -a[-3:, ::64])
    np.testing.assert_array_equal(xtr[0, :, 1], np.linspace(0, 1, 128))
    with pytest.raises(ValueError):
        bf.load_burgers(path, n_train=10, n_test=3)


def test_oracle_calls_by_petscmls_rule():
    counter = pr.OracleCounter()
    log = {'o': {0: 1}, 'g': {0: 1}, 'h': {}}
    assert counter.since_last(log) == {'o': 1, 'g': 1, 'h': 0}
    log = {'o': {0: 3}, 'g': {0: 1}, 'h': {0: 7}}
    raw = counter.since_last(log)
    assert raw == {'o': 2, 'g': 0, 'h': 7}
    assert pr.oracle_calls(raw, 1.0) == 2 * 1 + 7 * 2
    assert pr.oracle_calls({'o': 1, 'g': 1, 'h': 0}, 20 / 1000) == pytest.approx(3 * 0.02)


def test_exact_hessian_products_cost_four_oracle_calls():
    raw = {'o': 2, 'g': 1, 'h': 7}
    assert pr.oracle_calls(raw, 1.0) == 2 + 2 + 7 * 2
    assert pr.oracle_calls(raw, 1.0, pr.EXACT_PRODUCT) == 2 + 2 + 7 * 4
    assert pr.passes(raw) == {'forward_passes': 2 + 1 + 14, 'backward_passes': 1 + 7}
    assert pr.passes(raw, pr.EXACT_PRODUCT) == {
        'forward_passes': 2 + 1 + 14,
        'backward_passes': 1 + 14,
    }


def test_oracle_rule_text():
    # the existing solvers' train_cfg.json text, unchanged since CP0.2
    assert pr.oracle_rule() == 'objective 1, gradient 2, GN product 2, x B/N'
    assert pr.oracle_rule(pr.EXACT_PRODUCT) == (
        'objective 1, gradient 2, exact Hessian product 4, x B/N'
    )
    assert pr.SECOND_ORDER['ls-h'].product is pr.EXACT_PRODUCT
    assert all(pr.SECOND_ORDER[s].product is pr.GN_PRODUCT for s in ('tr-gn', 'ls-gn', 'l-bfgs'))


def test_ls_h_is_a_solver():
    assert bf.parse_args(['--solver', 'ls-h', '--data', 'd', '--runs', 'r']).solver == 'ls-h'
    with pytest.raises(SystemExit):
        bf.parse_args(['--solver', 'ls', '--data', 'd', '--runs', 'r'])


def test_tr_h_is_tr_gn_with_the_exact_product():
    # CP2.7: pasc.py's `tr` on FlaxModel's exact product (PETScML's demos' `tr`)
    assert bf.parse_args(['--solver', 'tr-h', '--data', 'd', '--runs', 'r']).solver == 'tr-h'
    with pytest.raises(SystemExit):
        bf.parse_args(['--solver', 'tr', '--data', 'd', '--runs', 'r'])
    # CP4.5 (F4): one entry per solver, its pasc.py option set, PETSc object and product
    table = {s: (e.options, e.kind, e.product) for s, e in pr.SECOND_ORDER.items()}
    assert table == {
        'tr-gn': ('tr', 'snes', pr.GN_PRODUCT),
        'ls-gn': ('ls', 'snes', pr.GN_PRODUCT),
        'ls-h': ('ls', 'snes', pr.EXACT_PRODUCT),
        'tr-h': ('tr', 'snes', pr.EXACT_PRODUCT),
        'l-bfgs': ('l-bfgs', 'tao', pr.GN_PRODUCT),
    }
    assert bf.SOLVERS == ('ref', *table)
    # the trust regions are the `tr` option sets, the only ones a trial log may serve
    assert [s for s in bf.SOLVERS if pr.uses_trial_log(s)] == ['tr-gn', 'tr-h']
    assert all(e.trust_region == (e.options == 'tr') for e in pr.SECOND_ORDER.values())


# Replication CP2.2: TR-GN's trials from PETSc 3.25.6's `-info` lines, in the formats of
# src/snes/impls/tr/tr.c (lines 67, 689–702, 715, 782, 805) and verboseinfo.c's prefix. A
# rejected Cauchy trial, then an accepted KSP trial scaled back to the radius.
TR_LOG = """\
[0] <sys> PetscInfoSetFile(): Opened PetscInfo file runs/x/petsc_info.log.0
[0] <snes:newtontr> SNESSolve_NEWTONTR(): Using Krylov convergence test SNESTR_KSPConverged_Private
[0] <snes:newtontr> SNESSolve_NEWTONTR(): CP evaluated on boundary. delta: 0.2, ycnorm: 0.2, gTBg: 12.5
[0] <snes:newtontr> SNESSolve_NEWTONTR(): rho=-0.5, delta=0.2, fk=1.05, fkp1=1.2, deltaqm=0.3, gTy=0.4, yTHy=0.2, ynormk=0.2, gnorm=3
[0] <snes:newtontr> SNESSolve_NEWTONTR(): Trying again in smaller region
[0] <snes:newtontr> SNESTR_KSPConverged_Private(): Ending linear iteration early due to exiting trust region, delta=0.05, length=0.0512
[0] <snes:newtontr> SNESSolve_NEWTONTR(): iter=0, linear solve iterations=4
[0] <snes:newtontr> SNESSolve_NEWTONTR(): SN evaluated. delta: 0.05, ynorm: 0.0512
[0] <snes:newtontr> SNESSolve_NEWTONTR(): rho=0.8, delta=0.05, fk=1.05, fkp1=1, deltaqm=0.0625, gTy=0.07, yTHy=0.02, ynormk=0.05, gnorm=2.5
"""
CG = {'cg_iterations': 4, 'cg_stop': 'CONVERGED_STEP_LENGTH', 'cg_rel_residual': 0.3, 'nu': 0.01}


def test_tr_trials_reads_petscs_messages():
    trials = pr.tr_trials(TR_LOG.splitlines())
    assert trials == [pr.Trial(rho=-0.5, delta=0.2, no_solve=True), pr.Trial(0.8, 0.05, False)]
    assert pr.tr_trials(TR_LOG.splitlines()[:3]) == []
    nan = '[0] <snes:newtontr> SNESSolve_NEWTONTR(): rho=-nan, delta=10, fk=1, fkp1=inf, ...'
    (t,) = pr.tr_trials([nan])
    assert math.isnan(t.rho) and t.delta == 10.0 and not t.no_solve


def test_tr_step_takes_the_accepted_trial():
    row = pr.tr_step(pr.tr_trials(TR_LOG.splitlines()), solves=1, cg=CG)
    assert row == {'delta': 0.05, 'rho': 0.8, 'backtracks': 1, **CG}


def test_tr_step_at_the_cauchy_point_has_no_cg_values():
    trials = [pr.Trial(0.0, 0.2, False), pr.Trial(0.9, 0.05, True)]
    # the KSP's getters hold the rejected trial's solve: not this step's
    row = pr.tr_step(trials, solves=1, cg=CG)
    assert row == {'delta': 0.05, 'rho': 0.9, 'backtracks': 1, 'cg_stop': 'cauchy'}


def test_tr_step_refuses_a_mismatch():
    trials = [pr.Trial(0.0, 0.2, False), pr.Trial(0.9, 0.05, False)]
    with pytest.raises(RuntimeError, match='2 with a KSP solve.*1 solve'):
        pr.tr_step(trials, solves=1, cg=CG)
    with pytest.raises(RuntimeError):
        pr.tr_step([], solves=0, cg=CG)


def test_trial_log_reads_each_steps_trials_as_petsc_appends_them(tmp_path):
    class Ksp:  # petsc4py's setMonitor: the callback gets (ksp, it, rnorm) per iteration
        def setMonitor(self, f):
            self.monitor = f

    log, ksp = pr.TrialLog(tmp_path), Ksp()
    assert log.petsc_args == ['-info', f'{tmp_path / "petsc_info.log"}:snes']
    lines = TR_LOG.splitlines(keepends=True)
    log.path.write_text(''.join(lines[:4]))  # PETSc opened it; step 0: one Cauchy trial
    log.attach(ksp)
    assert log.step(CG) == {'delta': 0.2, 'rho': -0.5, 'backtracks': 0, 'cg_stop': 'cauchy'}
    with open(log.path, 'a') as f:  # step 1: the KSP trial, a 4-iteration solve
        f.writelines(lines[4:])
    for it in range(5):
        ksp.monitor(ksp, it, 1.0)
    assert log.step(CG) == {'delta': 0.05, 'rho': 0.8, 'backtracks': 0, **CG}
    log.close()


def test_set_overrides_pascs_options():
    pasc = {'snes_type': 'newtontr', 'snes_tr_delta0': 0.2, 'snes_tr_deltaM': 10}
    args = bf.parse_args(
        ['--solver', 'tr-gn', '--set', 'snes_tr_delta0=2', '--set', 'snes_tr_deltaM=1000',
         '--data', 'd', '--runs', 'r']
    )  # fmt: skip
    opts, overrides = pr.with_overrides(pasc, args.set)
    assert overrides == {'snes_tr_delta0': '2', 'snes_tr_deltaM': '1000'}
    assert opts == {'snes_type': 'newtontr', 'snes_tr_delta0': '2', 'snes_tr_deltaM': '1000'}
    assert pasc['snes_tr_delta0'] == 0.2  # pasc.py's dict untouched
    assert bf.run_name(args, 7) == (
        'burgers_petscml_tr-gn_snes_tr_delta0-2_snes_tr_deltaM-1000_seed42_7'
    )
    plain = bf.parse_args(['--solver', 'tr-gn', '--data', 'd', '--runs', 'r'])
    assert pr.with_overrides(pasc, plain.set) == (pasc, {})
    assert bf.run_name(plain, 7) == 'burgers_petscml_tr-gn_seed42_7'
    he = bf.parse_args(['--solver', 'ls-h', '--start', 'init:42:he', '--data', 'd', '--runs', 'r'])
    assert bf.run_name(he, 7) == 'burgers_petscml_ls-h_he_seed42_7'
    bad_sets = (
        ['ref', 'a=1'],
        ['tr-gn', 'a'],
        ['tr-gn', '=1'],
        ['tr-gn', 'a=x/y'],
        ['tr-gn', 'a=1:2'],
    )
    for solver, kv in bad_sets:
        with pytest.raises(SystemExit):
            bf.parse_args(['--solver', solver, '--set', kv, '--data', 'd', '--runs', 'r'])


def test_saved_params_load_bit_for_bit(tmp_path):
    params = bf.init_params(43)
    path = tmp_path / 'ref-epoch1.npz'
    bf.save_params(path, params)
    loaded = bf.load_params(path, bf.init_params(42))
    assert bf.params_sha256(loaded) == bf.params_sha256(params)
    assert jax.tree_util.tree_structure(loaded) == jax.tree_util.tree_structure(params)
    for (n, x), (m, y) in zip(bf.flat_params(params), bf.flat_params(loaded)):
        assert n == m
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_load_params_refuses_another_model(tmp_path):
    like = bf.init_params(42)
    flat = {n: np.asarray(p) for n, p in bf.flat_params(like)}
    wrong = {
        'missing': {k: v for k, v in flat.items() if k != 'fc2/bias'},
        'extra': {**flat, 'fc3/kernel': np.zeros(1)},
        'reshaped': {**flat, 'fc2/bias': np.zeros(2)},
    }
    for name, arrays in wrong.items():
        path = tmp_path / f'{name}.npz'
        np.savez(path, **arrays)
        with pytest.raises(ValueError):
            bf.load_params(path, like)


def test_start_and_save_epochs_names_and_refusals(tmp_path):
    npz = tmp_path / 'ref-epoch10.npz'
    npz.touch()
    start = bf.parse_args(['--solver', 'tr-gn', '--start', str(npz), '--data', 'd', '--runs', 'r'])
    assert start.start.file == npz and start.start.description() == f'from {npz}'
    assert bf.run_name(start, 7) == 'burgers_petscml_tr-gn_from-ref-epoch10_seed42_7'
    hybrid_ablation = bf.parse_args(
        ['--solver', 'ls-gn', '--start', str(npz), '--set', 'snes_ksp_ew_rtol0=0.1', '--data', 'd',
         '--runs', 'r']
    )  # fmt: skip
    assert bf.run_name(hybrid_ablation, 7) == (
        'burgers_petscml_ls-gn_snes_ksp_ew_rtol0-0.1_from-ref-epoch10_seed42_7'
    )
    ref = bf.parse_args(
        [
            '--solver',
            'ref',
            '--epochs',
            '80',
            '--save-epochs',
            '1',
            '10',
            '--data',
            'd',
            '--runs',
            'r',
        ]
    )
    assert ref.save_epochs == [1, 10]
    assert bf.run_name(ref, 7) == 'burgers_petscml_ref_seed42_7'
    plain = bf.parse_args(['--solver', 'ref', '--data', 'd', '--runs', 'r'])
    assert plain.start == bf.Start.parse('init:42') and plain.save_epochs == []
    bad = (
        ['--solver', 'ref', '--start', 'a.npz'],
        ['--solver', 'ls-gn', '--save-epochs', '1'],
        ['--solver', 'ref', '--save-epochs', '0'],
        ['--solver', 'ref', '--epochs', '2', '--save-epochs', '3'],
        ['--solver', 'tr-gn', '--start', 'init:43'],  # not --seed's: the name has one seed
        ['--solver', 'tr-gn', '--seed', '43', '--start', 'init:42:he'],
        ['--solver', 'tr-gn', '--start', 'init:42:xavier'],
        ['--solver', 'tr-gn', '--start', 'ref-epoch10.pt'],
        ['--solver', 'tr-gn', '--start', str(tmp_path / 'missing.npz')],
    )
    for argv in bad:
        with pytest.raises(SystemExit):
            bf.parse_args([*argv, '--data', 'd', '--runs', 'r'])


def test_ref_saves_the_epochs_asked():
    assert pr.save_files([1, 10], 50) == {50: 'ref-epoch1.npz', 500: 'ref-epoch10.npz'}
    assert pr.save_files([], 50) == {}


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _fake_run(
    root,
    fraction,
    steps_per_epoch,
    n_steps,
    config=None,
    name='fake',
    stopped=False,
    product=pr.GN_PRODUCT,
):
    """A run through `Monitor` with made-up solver values: what the PETSc monitor feeds it;
    `stopped`, killed after its last step (no `finish`)."""
    (root / name).mkdir(parents=True)
    writer = pr.RunWriter(root / name, config or {'solver': 'fake'})
    t = iter(float(k) for k in range(1000))
    evals = iter(
        {
            'train_loss': 1.0 / (k + 1),
            'train_metric': 0.9 / (k + 1),
            'test_metric': 1.2 / (k + 1),
            'output_norm_ratio': 0.1 * k,
            'fc1_weight_norm': 2.0 + k,
            'fc2_weight_norm': 0.5 + k,
        }
        for k in range(100)
    )
    monitor = pr.Monitor(
        writer,
        evaluate=lambda _: next(evals),
        fraction=fraction,
        steps_per_epoch=steps_per_epoch,
        flatten=bf.flatten,
        clock=lambda: next(t),
        product=product,
    )
    log = {'o': {}, 'g': {}, 'h': {}}
    for it in range(n_steps + 1):
        if it > 0:
            log['o'][it - 1] = 2
            log['g'][it - 1] = 1
            log['h'][it - 1] = 5
        flat = jnp.full(4, float(it))
        monitor(
            it,
            flat,
            loss=0.5 / (it + 1),
            grad_norm=3.0 / (it + 1),
            info={'nu': 0.9},
            log=log,
        )
    if stopped:
        writer.close()
    else:
        monitor.finish(peak_bytes=3 * 2**20)
    return writer.path


# Replication CP1.5 (P0 gate, finding 1): the layout across languages. A fixture this writer
# makes, committed; `runs/curve.rs`'s `reads_the_writers_fixture` reads it in `cargo test`.
WRITER_FIXTURE = REPO / 'tests' / 'fixtures' / 'replication' / 'writer'


def _writer_fixture(root):
    """REF-like (B/N 20/1000, 3 steps an epoch), `train_cfg.json` with `initial`, stopped
    after 7 steps: epochs 0 and 1 complete, epoch 2 one step without its `metrics.csv` row
    (a run killed mid-epoch, finding 5)."""
    initial = {
        'train_loss': 1.5,
        'train_metric': 1.25,
        'test_metric': 1.75,
        'output_norm_ratio': 0.0,
    }
    config = {'solver': 'ref', 'seed': 42, 'initial': initial}
    return _fake_run(root, 20 / 1000, 3, 7, config=config, name='writer', stopped=True)


def regenerate_writer_fixture():
    """Rewrites the committed fixture, after a change to the writer: from `tools/petscml/`,
    `python -c 'import test_burgers_fno as t; t.regenerate_writer_fixture()'`."""
    shutil.rmtree(WRITER_FIXTURE, ignore_errors=True)
    _writer_fixture(WRITER_FIXTURE.parent)


def test_writer_fixture_is_current(tmp_path):
    made = _writer_fixture(tmp_path)
    names = sorted(p.name for p in made.iterdir())
    assert names == sorted(p.name for p in WRITER_FIXTURE.iterdir())
    for name in names:
        assert (made / name).read_bytes() == (WRITER_FIXTURE / name).read_bytes(), name


def test_run_writer_columns_and_rows(tmp_path):
    path = _fake_run(tmp_path, fraction=1.0, steps_per_epoch=1, n_steps=3)
    with open(path / 'metrics.csv') as f:
        assert f.readline().strip() == 'epoch,train_loss,train_metric,test_metric,epoch_time_s'
    with open(path / 'steps.csv') as f:
        header = f.readline().strip().split(',')
    assert header == pr.STEPS_COLUMNS
    # every column of our gn_steps.csv, as the Rust writer spells them (roadmap: the shared
    # layout has gn_steps.csv's columns)
    rust = (REPO / 'src/neural_operators/runs/gn_steps.rs').read_text()
    rust_header = re.search(r'const HEADER: &str = "(.*?)";', rust, re.S).group(1)
    gn_columns = re.sub(r'\\\s*', '', rust_header).split(',')
    assert gn_columns == pr.GN_STEPS_COLUMNS
    for col in ('delta', 'nu', 'alpha', 'backtracks', 'oracle_calls', 'test_metric'):
        assert col in header
    assert 'output_norm_ratio' in header
    steps, metrics = _read_csv(path / 'steps.csv'), _read_csv(path / 'metrics.csv')
    assert [r['epoch'] for r in steps] == ['0', '1', '2']
    assert [r['epoch'] for r in metrics] == ['0', '1', '2']
    assert float(steps[0]['oracle_calls']) == 2 + 2 + 10
    assert float(steps[0]['phi_before']) == 0.5 and float(steps[0]['grad_norm']) == 3.0
    assert float(steps[0]['actual_reduction']) == pytest.approx(0.25 - 0.5)
    assert float(steps[1]['step_norm']) == pytest.approx(2.0)  # ‖(2,2,2,2) − (1,1,1,1)‖
    assert steps[0]['delta'] == '' and steps[0]['nu'] == '0.9'
    # CP2.1: the projection's norms from `evaluate`, on every full-batch step
    assert [float(r['fc1_weight_norm']) for r in steps] == [2.0, 3.0, 4.0]
    assert [float(r['fc2_weight_norm']) for r in steps] == [0.5, 1.5, 2.5]
    costs = json.loads((path / 'costs.json').read_text())
    assert costs['oracle_calls'] == 3 * 14
    assert costs['optimisation_steps'] == 3
    assert costs['peak_gpu_memory'] == '3 MiB'
    assert costs['forward_passes'] == 3 * (2 + 1 + 10) and costs['backward_passes'] == 3 * 6
    cfg = json.loads((path / 'train_cfg.json').read_text())
    assert cfg['solver'] == 'fake'


def test_projection_norms():
    # CP2.1 (H7): the Frobenius norms of the projection's kernels, fc1 and fc2
    params = bf.init_params(42)
    norms = bf.projection_norms(params)
    assert list(norms) == pr.PROJECTION_NORM_COLUMNS
    for name in ('fc1', 'fc2'):
        expected = np.linalg.norm(np.asarray(params[name]['kernel']))
        assert float(norms[f'{name}_weight_norm']) == pytest.approx(expected, rel=1e-12)


def test_monitor_books_exact_hessian_products_at_four(tmp_path):
    path = _fake_run(tmp_path, fraction=1.0, steps_per_epoch=1, n_steps=3, product=pr.EXACT_PRODUCT)
    steps = _read_csv(path / 'steps.csv')
    assert [float(r['oracle_calls']) for r in steps] == [2 + 2 + 20] * 3
    costs = json.loads((path / 'costs.json').read_text())
    assert costs['oracle_calls'] == 3 * 24
    assert costs['forward_passes'] == 3 * (2 + 1 + 10) and costs['backward_passes'] == 3 * 11


def test_stochastic_rows_close_an_epoch_every_steps_per_epoch(tmp_path):
    path = _fake_run(tmp_path, fraction=20 / 1000, steps_per_epoch=3, n_steps=6)
    steps, metrics = _read_csv(path / 'steps.csv'), _read_csv(path / 'metrics.csv')
    assert [r['epoch'] for r in steps] == ['0', '0', '0', '1', '1', '1']
    assert [r['test_metric'] != '' for r in steps] == [False, False, True] * 2
    assert len(metrics) == 2
    assert float(metrics[1]['epoch_time_s']) > 0


@pytest.mark.skipif(shutil.which('cargo') is None, reason='no cargo')
def test_replication_plots_reads_the_layout(tmp_path):
    path = _fake_run(tmp_path, fraction=1.0, steps_per_epoch=1, n_steps=4)
    out = tmp_path / 'table.md'
    subprocess.run(
        [
            'cargo',
            'run',
            '--release',
            '--example',
            'replication_plots',
            '--',
            str(out),
            str(path),
        ],
        cwd=REPO,
        check=True,
    )
    table = out.read_text()
    assert 'fake' in table
