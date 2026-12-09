"""Replication CP4.1: a one-off conversion of Li et al.'s MAT v7.3 Navier-Stokes file to MAT v5.

`NavierStokes_V1e-3_N5000_T50.mat`'s `u` (4.1 GB) is above MAT v5's 2 GB per variable, so the
file is v7.3 (HDF5), which neither `scipy.io.loadmat` nor the crate's `MatFileReader` reads.
This reads its `u` with h5py (MATLAB stores column-major, so the axes come reversed, as Li's
`MatReader` undoes) and writes the samples `fourier_3d.py`'s split uses, the first `n_train`
and the last `n_test` in order, as MAT v5 `u` `[n_train + n_test, 64, 64, 50]` in the file's
dtype: the N1200 file's layout, which both readers take unchanged (the same split from it). A
JSON sidecar beside the output records both files' SHA-256 and sizes.

    uv run --with h5py --with scipy --with numpy python -I convert_ns_mat.py <in.mat> <out.mat>
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.io


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def read_u(path, n_train, n_test):
    """`(u[:n_train], u[-n_test:], N)` of a v7.3 file's `u`, each `[n, S, S, T]` (h5py sees
    MATLAB's `[T, S, S, N]`); only those samples are read."""
    with h5py.File(path, 'r') as f:
        u = f['u']
        n = u.shape[-1]
        if n_train + n_test > n:
            raise ValueError(f'{n_train} + {n_test} samples asked, {path} has {n}')
        first, last = u[..., :n_train], u[..., n - n_test :]
    return first.transpose(3, 2, 1, 0), last.transpose(3, 2, 1, 0), n


def convert(src, dst, n_train=1000, n_test=200):
    """Writes `dst` (MAT v5) and `dst` + `.json`; returns the sidecar's record."""
    first, last, n = read_u(src, n_train, n_test)
    kept = np.ascontiguousarray(np.concatenate([first, last]))
    scipy.io.savemat(dst, {'u': kept}, format='5', do_compression=False)
    record = {
        'source': {
            'file': Path(src).name,
            'sha256': sha256(src),
            'bytes': Path(src).stat().st_size,
        },
        'source_samples': n,
        'output': {
            'file': Path(dst).name,
            'sha256': sha256(dst),
            'bytes': Path(dst).stat().st_size,
        },
        'output_u_shape': list(kept.shape),
        'dtype': str(kept.dtype),
        'samples': f'the first {n_train} and the last {n_test} of the source, in order',
        'by': 'tools/petscml/convert_ns_mat.py (replication CP4.1)',
    }
    Path(f'{dst}.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('src', type=Path, help='the v7.3 file')
    p.add_argument('dst', type=Path, help='the MAT v5 file to write')
    p.add_argument('--n-train', type=int, default=1000)
    p.add_argument('--n-test', type=int, default=200)
    args = p.parse_args(argv)
    if args.dst.exists():
        p.error(f'{args.dst} exists')
    print(json.dumps(convert(args.src, args.dst, args.n_train, args.n_test), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
