"""Replication CP4.1: the parts of `navier_stokes_fno.py` that run without PETSc.

Run with the pixi pins (or a venv with torch 2.14.1, jax 0.12.1, flax 0.12.12, dm-haiku 0.0.17,
optax 0.2.9, numpy, scipy, pytest):

    python -m pytest tools/petscml/test_navier_stokes_fno.py
"""

import ast
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import scipy.io
import torch
import torch.nn.functional as F
from torch import nn

import navier_stokes_fno as ns
import petscml_run as pr

# JAX in f64, as PETScML's import sets it in a run (the step norm, REF's DLPack round trip); the
# driver itself no longer imports JAX (and with it burgers_fno's switch)
jax.config.update('jax_enable_x64', True)

torch.set_default_dtype(torch.float64)  # as PETScML's f64 backend


# --- The oracle: fourier_3d.py's two classes at fd7b0ded5370, verbatim ------------------------
# (github.com/zongyi-li/fourier_neural_operator, MIT; sha256 of the file d780ef1a...aa27, CP4.3)


class LiSpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(LiSpectralConv3d, self).__init__()  # noqa: UP008 (verbatim)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))  # fmt: skip
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))  # fmt: skip
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))  # fmt: skip
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))  # fmt: skip

    def compl_mul3d(self, input, weights):
        return torch.einsum('bixyz,ioxyz->boxyz', input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
        # the one change for an f64 copy: Li's `dtype=torch.cfloat`
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1)//2 + 1, dtype=x_ft.dtype, device=x.device)  # fmt: skip
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)  # fmt: skip
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)  # fmt: skip
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)  # fmt: skip
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)  # fmt: skip
        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        return x


class LiFNO3d(nn.Module):
    def __init__(self, modes1, modes2, modes3, width):
        super(LiFNO3d, self).__init__()  # noqa: UP008 (verbatim)
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.padding = 6
        self.fc0 = nn.Linear(13, self.width)
        self.conv0 = LiSpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv1 = LiSpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv2 = LiSpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv3 = LiSpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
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
        x = F.pad(x, [0, self.padding])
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
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(np.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)


def li_count_params(model):
    """`utilities3.count_params` at the same commit."""
    c = 0
    for p in list(model.parameters()):
        c += np.prod(list(p.size() + (2,) if p.is_complex() else p.size()))
    return int(c)


def li_model_f64(seed):
    """`li_model` in f64: `.double()` leaves complex parameters complex64, so those by hand."""
    li = li_model(seed).double()
    for m in li.modules():
        if isinstance(m, LiSpectralConv3d):
            for i in range(1, 5):
                w = getattr(m, f'weights{i}')
                setattr(m, f'weights{i}', nn.Parameter(w.detach().to(torch.complex128)))
    return li


def li_model(seed):
    """`fourier_3d.py`'s construction: `torch.manual_seed`, default dtype f32 (Li's script)."""
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    try:
        return LiFNO3d(8, 8, 8, 20)
    finally:
        torch.set_default_dtype(torch.float64)


# --- The model -------------------------------------------------------------------------------


def test_the_parameters_are_lis_bit_for_bit():
    li, ours = li_model(42), ns.build_fno(42)
    li_params, our_params = dict(li.named_parameters()), dict(ours.named_parameters())
    assert list(li_params) == list(our_params)  # the bn layers included, in Li's order
    for name, p in li_params.items():
        want = torch.view_as_real(p.detach()) if p.is_complex() else p.detach()
        got = our_params[name].detach()
        assert got.dtype == torch.float64, name
        assert torch.equal(got, want.to(torch.float64)), name


def test_the_forward_is_lis():
    li, ours = li_model_f64(42), ns.build_fno(42)
    x = torch.randn(2, 16, 16, 40, 10, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want, got = li(x), ours(x)
    assert got.shape == (2, 16, 16, 40, 1)
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


def test_the_counts():
    assert li_count_params(li_model(0)) == ns.PARAM_COUNT == 6_558_537
    fno = ns.build_fno(0)
    assert ns.count_params(fno) == ns.PARAM_COUNT
    ns.drop_unused_batch_norms(fno)
    assert ns.count_params(fno) == ns.TRAINED_PARAM_COUNT == 6_558_537 - 4 * 2 * 20
    assert not any(name.startswith('bn') for name, _ in fno.named_parameters())


def _tiny_model(seed=0, s=16, t_out=8):
    """A `NavierStokesFNO` with Li's layers on an s × s grid and t_out output times (8 modes:
    s >= 16 keeps the four corner blocks apart, t_out + 6 >= 14 fills the time modes), random
    encoded inputs and targets."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((4, s, s, ns.T_IN))
    y = rng.standard_normal((4, s, s, t_out)) + 3
    model = ns.build_model(seed, ns.UnitGaussianNormalizer(y))
    return model, torch.from_numpy(a), torch.from_numpy(y.reshape(4, -1))


def test_the_initialisation_is_the_seeds():
    (a, _, _), (b, _, _), (c, _, _) = (_tiny_model(s) for s in (42, 42, 43))
    assert ns.params_sha256(a) == ns.params_sha256(b) != ns.params_sha256(c)


def test_every_trained_parameter_gets_a_gradient():
    # TorchModel flattens every parameter's .grad: a None (an unused parameter) breaks it
    model, a, y = _tiny_model()
    ns.loss_eq6(model(a), y).backward()
    for name, p in model.named_parameters():
        assert p.dtype == torch.float64 and not p.is_complex(), name
        assert p.grad is not None and torch.any(p.grad != 0), name


def test_li_models_unused_batch_norms_break_torchmodels_products():
    # the reason for drop_unused_batch_norms (CP4.1's plan): _minibatch_hessian_mult_gn's
    # first autograd.grad over every named parameter
    fno = ns.build_fno(0)
    x = torch.randn(1, 16, 16, 8, 10)
    y = fno(x)
    u = torch.zeros_like(y, requires_grad=True)
    with pytest.raises(RuntimeError, match='not have been used in the graph'):
        torch.autograd.grad(y, list(fno.parameters()), grad_outputs=u, create_graph=True)


def test_the_gauss_newton_product_runs_as_torchmodels():
    # TorchModel._minibatch_hessian_mult_gn's steps (PETScML a253a8bf) on the trained model:
    # J^T (d2l) J v, checked against v^T G v = ||J v||^2_{d2l} >= 0 and finite
    model, a, y = _tiny_model()
    p = list(model.parameters())
    v = [torch.randn_like(q) for q in p]
    out = model(a)
    u = torch.zeros_like(out, requires_grad=True)
    tu = torch.autograd.grad(out, p, grad_outputs=u, create_graph=True)
    jv = torch.autograd.grad(tu, u, grad_outputs=v, retain_graph=True)[0]
    _, d2l_jv = torch.autograd.functional.hvp(lambda o: ns.loss_eq6(o, y), out, v=jv)
    gv = torch.autograd.grad(out, p, grad_outputs=d2l_jv)
    vgv = sum(torch.sum(g * w) for g, w in zip(gv, v, strict=True))
    assert torch.isfinite(vgv) and vgv > 0


def test_the_wrapper_repeats_runs_li_and_decodes():
    model, a, _ = _tiny_model()
    n, s, t_out = a.shape[0], a.shape[1], model.y_mean.shape[-1]
    with torch.no_grad():
        got = model(a)
        x = a.reshape(n, s, s, 1, ns.T_IN).repeat([1, 1, 1, t_out, 1])  # fourier_3d.py's
        want = (model.fno(x).reshape(n, s, s, t_out) * model.y_scale + model.y_mean).reshape(n, -1)
    assert got.shape == (n, s * s * t_out)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert not any('y_' in name for name, _ in model.named_parameters())  # buffers


def test_loss_and_metric_closed_forms():
    y = torch.tensor([[3.0, 4.0], [1.0, 0.0]])
    pred = torch.tensor([[3.0, 4.0 + 5.0], [0.0, 0.0]])
    assert ns.loss_eq6(pred, y).item() == pytest.approx((1.0 + 1.0) / 2)
    assert ns.metric_eq7(pred, y).item() == pytest.approx((1.0 + 1.0) / 2)
    pred = torch.tensor([[3.0, 4.0 + 10.0], [1.0, 0.0]])
    assert ns.loss_eq6(pred, y).item() == pytest.approx(4.0 / 2)
    assert ns.metric_eq7(pred, y).item() == pytest.approx(2.0 / 2)


def test_flat_params_is_the_dict_in_order():
    params = {'a': torch.tensor([[1.0, 2.0]]), 'b': torch.tensor([3.0])}
    np.testing.assert_array_equal(ns.flat_params(params), [1.0, 2.0, 3.0])


# --- The data --------------------------------------------------------------------------------


def _field(n, s, t_total=50):
    """u[i, x, y, t] = i + x/100 + y/10^4 + t/10^6 (+ a sample-dependent wiggle, so the std
    over samples varies by point), f32 as Li's files."""
    i, x, y, t = np.meshgrid(
        np.arange(n), np.arange(s), np.arange(s), np.arange(t_total), indexing='ij'
    )
    return (i + x / 1e2 + y / 1e4 + t / 1e6 + 0.1 * np.sin(i * (x + 1))).astype(np.float32)


def _load(u, n_train, n_test):
    """`load_navier_stokes` on `u` written as a v5 `.mat`."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'u.mat'
        scipy.io.savemat(path, {'u': u})
        return ns.load_navier_stokes(path, n_train, n_test)


def test_load_splits_as_fourier_3d():
    u = _field(9, 4)
    (a_tr, y_tr), (a_te, y_te), y_norm = _load(u, 5, 3)
    u64 = u.astype(np.float64)
    tr, te = u64[:5], u64[-3:]  # first 5 train, last 3 test (sample 5 in neither)
    mean, std = tr[..., :10].mean(0), tr[..., :10].std(0, ddof=1)
    np.testing.assert_array_equal(a_tr, (tr[..., :10] - mean) / (std + 1e-5))
    np.testing.assert_array_equal(a_te, (te[..., :10] - mean) / (std + 1e-5))
    np.testing.assert_array_equal(y_tr, tr[..., 10:50].reshape(5, -1))
    np.testing.assert_array_equal(y_te, te[..., 10:50].reshape(3, -1))
    assert a_tr.shape == (5, 4, 4, 10) and y_te.shape == (3, 4 * 4 * 40)
    np.testing.assert_array_equal(y_norm.mean, tr[..., 10:50].mean(0))
    np.testing.assert_array_equal(y_norm.std, tr[..., 10:50].std(0, ddof=1))
    np.testing.assert_allclose(
        y_norm.decode(y_norm.encode(tr[..., 10:50])), tr[..., 10:50], rtol=1e-12
    )


def test_load_refuses_bad_files():
    with pytest.raises(ValueError, match='samples asked'):
        _load(_field(5, 4), 3, 3)
    with pytest.raises(ValueError, match='samples asked'):
        _load(_field(5, 4), 3, 0)  # u[-0:] would be every sample
    with pytest.raises(ValueError, match='not \\[N, S, S'):
        _load(_field(5, 4, t_total=49), 3, 2)


# --- The run ---------------------------------------------------------------------------------


def test_parse_args_and_run_name():
    args = ns.parse_args(['--solver', 'tr-gn', '--data', 'd', '--runs', 'r', '--set', 'a=1'])
    assert (args.steps, args.chunk, args.n_train, args.n_test) == (5, 50, 1000, 200)
    assert ns.run_name(args, 7) == 'navier_stokes_petscml_tr-gn_a-1_seed42_7'
    args = ns.parse_args(['--solver', 'ls-gn', '--data', 'd', '--runs', 'r', '--chunk', '25'])
    assert ns.run_name(args, 7) == 'navier_stokes_petscml_ls-gn_chunk25_seed42_7'
    assert ns.parse_args(['--smoke', '--data', 'd', '--n-train', '20', '--n-test', '10']).smoke
    for bad in (
        ['--data', 'd'],  # neither
        ['--smoke', '--solver', 'ref', '--data', 'd'],
        ['--solver', 'ref', '--data', 'd'],  # no --runs
        ['--solver', 'ref', '--data', 'd', '--runs', 'r', '--set', 'a=1'],
        ['--solver', 'ls-h', '--data', 'd', '--runs', 'r'],  # the paper's ran out of memory
        ['--solver', 'tr-gn', '--data', 'd', '--runs', 'r', '--chunk', '30'],  # 1000 % 30
    ):
        with pytest.raises(SystemExit):
            ns.parse_args(bad)


def test_ref_rows_close_an_epoch_every_100_steps(tmp_path):
    # the harness's monitor and writer with the torch flatten, REF's B/N 10/1000
    writer = pr.RunWriter(tmp_path, {'solver': 'ref'})
    evals = {'train_loss': 1.0, 'train_metric': 1.0, 'test_metric': 0.5, 'output_norm_ratio': 0.1}
    evals |= dict.fromkeys(pr.PROJECTION_NORM_COLUMNS, 2.0)
    steps_per_epoch = ns.N_TRAIN // ns.REF_BATCH
    monitor = pr.Monitor(
        writer, lambda p: evals, ns.REF_BATCH / ns.N_TRAIN, steps_per_epoch, flatten=ns.flat_params
    )
    log = {'o': {}, 'g': {}, 'h': {}}
    for it in range(2 * steps_per_epoch + 1):
        if it:
            log['o'][it - 1] = log['g'][it - 1] = 1
        monitor(it, {'w': torch.full((3,), float(it))}, 1.0 / (it + 1), 1.0, {}, log)
    monitor.finish()
    with open(tmp_path / 'steps.csv') as f:
        steps = list(csv.DictReader(f))
    with open(tmp_path / 'metrics.csv') as f:
        metrics = list(csv.DictReader(f))
    assert len(steps) == 200 and [m['epoch'] for m in metrics] == ['0', '1']
    assert float(steps[1]['step_norm']) == pytest.approx(3**0.5)
    assert float(steps[0]['oracle_calls']) == pytest.approx(3 * 10 / 1000)
    assert json.loads((tmp_path / 'costs.json').read_text())['optimisation_steps'] == 200


def test_evaluate_leaves_the_trained_model_alone():
    # the monitor's parameters go through functional_call, not into the model PETScML holds
    model, a, y = _tiny_model()
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    shifted = {k: v.detach() + 1 for k, v in model.named_parameters()}
    evaluate = ns.evaluator(model, ((a, y), (a, y)), 2)
    got, at_model = evaluate(shifted), evaluate(dict(model.named_parameters()))
    assert got['test_metric'] != at_model['test_metric']
    assert got['fc2_weight_norm'] == pytest.approx(
        float(torch.linalg.norm(shifted['fno.fc2.weight']))
    )
    for k, v in model.named_parameters():
        assert torch.equal(v, before[k]), k


def test_protocol_dlpack_makes_optaxs_torch_conversions_work():
    # petscml/petsc/tao/optax.py's two conversions (a253a8bf), as written, on a module
    # namespace patched by protocol_dlpack; jax 0.12.1 refuses the legacy capsule form
    import jax.dlpack
    import torch.utils.dlpack

    jax.config.update('jax_enable_x64', True)
    with pytest.raises((TypeError, AttributeError)):
        jax.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(torch.ones(2)))
    mod = SimpleNamespace(jdl=jax.dlpack, tdl=torch.utils.dlpack)
    ns.protocol_dlpack(mod)
    jdl, tdl = mod.jdl, mod.tdl
    t = torch.arange(5, dtype=torch.float64)
    j = jdl.from_dlpack(tdl.to_dlpack(t))  # _from_torch
    back = tdl.from_dlpack(jdl.to_dlpack(j * 2))  # _to_torch
    assert j.dtype == jax.numpy.float64 and back.dtype == torch.float64
    assert back.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0]


def test_the_driver_imports_no_jax():
    # CP4.5 (CP4.1's F2): the harness, not burgers_fno, so neither JAX nor Flax is loaded
    code = 'import sys, navier_stokes_fno; print(sorted({m.split(".")[0] for m in sys.modules}))'
    out = subprocess.run(
        [sys.executable, '-c', code],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    loaded = set(ast.literal_eval(out))
    assert {'torch', 'petscml_run'} <= loaded
    assert not loaded & {'jax', 'jaxlib', 'flax', 'burgers_fno', 'petscml'}
