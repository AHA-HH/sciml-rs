"""Replication CP0.1 smoke test: PETScML's TAO solvers in f64 on the GPU.

Fits y = a exp(b x) to exact data (a = 2.1, b = -1.5) through PETScML's `FlaxModel` with
TAO's trust-region Newton (`bntr`) and line-search Newton (`bnls`), both on PETScML's
Gauss-Newton Hessian product, and L-BFGS (`lmvm`); then L-BFGS on a quadratic through the
PyTorch backend. Each must reach the known minimiser to 1e-8, which f32 cannot. Asserts
the devices and the precision, records every version, and writes the results as JSON.

    python smoke.py --out smoke-gpu.json          # one GPU (CUDA_VISIBLE_DEVICES)
    python smoke.py --cpu --out smoke-cpu.json    # D2's CPU fallback
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--cpu', action='store_true', help='hide the GPUs (D2 fallback)')
parser.add_argument('--out', required=True, help='JSON file for versions and results')
# Parsed before any PETScML import: PETSc picks its device when petscml.petsc is imported.
args = parser.parse_args()
if args.cpu:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import petscml  # noqa: E402
from petscml import rc  # noqa: E402

# Fail early if the install lost PETScML's subpackages without __init__.py (a wheel built
# from their pyproject leaves them out; vm_install_smoke.sh puts the clone on the path).
PETSCML_DIR = Path(petscml.__file__).parent
MISSING = [
    m
    for m in ('petsc/tao/optax.py', 'petsc/pc/martens.py', 'torch/models/resnet.py')
    if not (PETSCML_DIR / m).is_file()
]
if MISSING:
    sys.exit(f'error: PETScML at {PETSCML_DIR} lacks {MISSING}; install it from a clone')

# This script's flags stay away from PETSc's options. One process, and conda-forge's MPICH
# is not CUDA-aware, so PETSc's CUDA build must be told not to expect it (else MPI_Abort 76).
rc.petsc_args = [sys.argv[0], '-use_gpu_aware_mpi', '0']

import numpy as np  # noqa: E402
from petscml.petsc import PETSc, petsc_backend  # noqa: E402
from petscml.petsc.solver import create_solver  # noqa: E402
from petscml.jax import jax_backend  # noqa: E402
from petscml.jax.flax import FlaxModel  # noqa: E402
from petscml.torch import torch, torch_backend  # noqa: E402
from petscml.torch.function import TorchFunction  # noqa: E402
import flax.linen as nn  # noqa: E402
import jax.numpy as jnp  # noqa: E402

TOL = 1e-8  # on the parameters; f32 rounds a = 2.1 by about 9.5e-8
LOSS_TOL = 1e-16
A, B = 2.1, -1.5  # a off f32's grid, so reaching it to TOL needs f64
OPTIONS = {'tao_gatol': 1e-11, 'tao_grtol': 0.0, 'tao_gttol': 0.0}
MAX_STEPS = 500


def versions():
    out = {'python': platform.python_version(), 'machine': platform.machine()}
    out['petsc'] = '.'.join(map(str, PETSc.Sys.getVersion()))
    for dist in [
        'petsc4py',
        'mpi4py',
        'numpy',
        'scipy',
        'jax',
        'jaxlib',
        'flax',
        'optax',
        'dm-haiku',
        'dm-tree',
        'torch',
        'cupy',
    ]:
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    out['petscml'] = petscml.__version__
    out['petscml_path'] = str(PETSCML_DIR)
    out['petscml_commit'] = (
        subprocess.run(
            ['git', '-C', str(PETSCML_DIR), 'rev-parse', 'HEAD'], capture_output=True, text=True
        ).stdout.strip()
        or None
    )
    out['torch_cuda'] = torch.version.cuda
    try:
        out['nvidia_smi'] = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out['nvidia_smi'] = None
    try:
        import haiku  # noqa: F401  (installed for CP0.2)

        out['haiku_import'] = 'ok'
    except Exception as e:  # recorded, not fatal: CP0.2 may use Flax
        out['haiku_import'] = repr(e)
    return out


def backends():
    return {
        'petsc_device': petsc_backend.device_type,
        'petsc_scalar': str(petsc_backend.dtype),
        'jax_device': str(jax_backend.device),
        'jax_device_type': jax_backend.device_type,
        'jax_dtype': jax_backend.dtype,
        'torch_device': str(torch_backend.device),
        'torch_device_type': torch_backend.device_type,
        'torch_dtype': str(torch_backend.dtype),
    }


class Exponential(nn.Module):
    @nn.compact
    def __call__(self, x, train=False):
        a = self.param('a', lambda _: jnp.array(1.0, jnp.float64))
        b = self.param('b', lambda _: jnp.array(0.0, jnp.float64))
        return a * jnp.exp(b * x)


def solve(func, x0, tao_type, name):
    opts = PETSc.Options()
    for key, value in OPTIONS.items():
        opts[f'{name}_{key}'] = value
    solver = create_solver(
        func, solver_type='tao', tao_type=tao_type, max_steps=MAX_STEPS, prefix=f'{name}_'
    )
    solver.train(x0=x0)
    tao = solver.tao
    x = tao.getSolution()
    params = solver.dm.params_from_vector(x)
    result = {
        'tao_type': tao.getType(),
        'ksp_type': tao.getKSP().getType() if tao.getKSP() else None,
        'vec_type': x.getType(),
        'iterations': tao.getIterationNumber(),
        'reason': int(tao.getConvergedReason()),
        'loss': solver.dm.compute_objective(x),
        'oracle_calls': {k: sum(v.values()) for k, v in solver.dm.oracle_log.items()},
        'params': {k: np.asarray(func.to_numpy(v)).tolist() for k, v in params.items()},
        'param_dtypes': sorted({str(v.dtype).removeprefix('torch.') for v in params.values()}),
    }
    solver.destroy()
    return result


def exponential_case(tao_type):
    x = np.linspace(0.0, 2.0, 64)
    loader = [(x, A * np.exp(B * x))]
    model = FlaxModel(Exponential(), lambda p, t: jnp.mean((p - t) ** 2), loader, stochastic=False)
    result = solve(model, None, tao_type, f'exp_{tao_type}')
    result['gauss_newton'] = model.gauss_newton
    result['error'] = max(abs(result['params']['a'] - A), abs(result['params']['b'] - B))
    return result


def torch_case():
    c = torch.linspace(-1.0, 1.0, 10, device=torch_backend.device)
    params = {'p': torch.zeros(10, device=torch_backend.device)}
    func = TorchFunction(lambda q: ((q['p'] - c) ** 2).sum(), params)
    result = solve(func, params, 'lmvm', 'torch_lmvm')
    result['error'] = float(np.max(np.abs(np.array(result['params']['p']) - c.cpu().numpy())))
    return result


def main():
    report = {'mode': 'cpu' if args.cpu else 'gpu', 'versions': versions()}
    report['backends'] = backends()
    report['cases'] = {t: exponential_case(t) for t in ('bntr', 'bnls', 'lmvm')}
    report['cases']['torch_lmvm'] = torch_case()

    device = 'host' if args.cpu else 'cuda'
    failures = []
    b = report['backends']
    if b['petsc_device'] != device:
        failures.append(f'PETSc device {b["petsc_device"]}, expected {device}')
    if b['jax_device_type'] != ('cpu' if args.cpu else 'cuda'):
        failures.append(f'JAX device {b["jax_device"]}')
    if b['torch_device_type'] != ('cpu' if args.cpu else 'cuda'):
        failures.append(f'PyTorch device {b["torch_device"]}')
    if b['petsc_scalar'] != 'float64' or b['jax_dtype'] != 'float64':
        failures.append(f'precision {b["petsc_scalar"]}, {b["jax_dtype"]}')
    for name, case in report['cases'].items():
        if case['param_dtypes'] != ['float64']:
            failures.append(f'{name}: parameters {case["param_dtypes"]}')
        if not args.cpu and 'cuda' not in case['vec_type']:
            failures.append(f'{name}: PETSc vector {case["vec_type"]}')
        if not case['error'] <= TOL:
            failures.append(f'{name}: |θ - θ*| = {case["error"]:.3e} > {TOL}')
        if not case['reason'] > 0:
            failures.append(f'{name}: TAO did not converge (reason {case["reason"]})')
        if name.startswith('torch'):
            continue
        if not case['loss'] <= LOSS_TOL:
            failures.append(f'{name}: loss {case["loss"]:.3e} > {LOSS_TOL}')
        if name in ('bntr', 'bnls') and not (
            case['gauss_newton'] and case['oracle_calls']['h'] > 0
        ):
            failures.append(f'{name}: no Gauss-Newton products ({case["oracle_calls"]})')
    report['failures'] = failures

    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print('SMOKE', 'FAILED' if failures else 'PASSED', report['mode'])
    for line in failures:
        print('  -', line)
    sys.exit(1 if failures else 0)


main()
