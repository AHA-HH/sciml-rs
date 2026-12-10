"""The parity fixtures' format and their one writer (library CM0.9).

Every generator builds its fixtures as `(name, data, meta)`: the file stem under
`tests/fixtures/parity/`, the `.npz` arrays and the `.json` sidecar (`None`: no sidecar). It
passes them to `main`, which writes them all or, with `--check`, compares them all with the
committed files; the generator never writes itself. See README.md for the format.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import neuralop
import numpy as np
import tensorly
import tltorch
import torch
import torch_harmonics

OUT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "parity"
MAX_PARAMS = 10_000  # D8 as recommended: P ≲ 10⁴
MAX_BYTES = 1_000_000  # D8 as recommended: under about 1 MB
DTYPES = {"f32": torch.float32, "f64": torch.float64}
PREFIX = "param."


def json_text(meta):
    """The sidecar's text; a function argument (`non_linearity`) is named by `__name__`."""
    return json.dumps(meta, indent=2, default=lambda f: f.__name__) + "\n"


def versions():
    """The model fixtures' `versions`: Python and the libraries that make a fixture."""
    return {
        "python": platform.python_version(),
        "neuraloperator": neuralop.__version__,
        "torch": torch.__version__,
        "tensorly": tensorly.__version__,
        "tensorly-torch": tltorch.__version__,
        "torch-harmonics": torch_harmonics.__version__,
        "numpy": np.__version__,
    }


def platform_name():
    """The sidecars' `platform`."""
    return f"{platform.system()} {platform.machine()}"


def provenance():
    """The other sidecars' `versions` and `platform` entries."""
    return {
        "versions": {
            "python": platform.python_version(),
            "neuraloperator": neuralop.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "platform": platform_name(),
    }


def finish(out, dtype):
    """Named tensors as the fixture's arrays, all in `dtype`."""
    # Scalars as shape (1,): the Rust losses return [1].
    # C order: einsum's outputs are strided views, which np.savez would store in Fortran order.
    data = {k: np.ascontiguousarray(np.atleast_1d(t.detach().numpy())) for k, t in out.items()}
    want = np.dtype(np.float32 if dtype == torch.float32 else np.float64)
    bad = {k: a.dtype for k, a in data.items() if a.dtype != want}
    assert not bad, f"arrays not in {want} (NpzFileReader reads f32/f64 only): {bad}"
    return data


def write(name, data, meta):
    """Write fixture `name` and its sidecar; assert D8's size bound. Its path."""
    path = OUT / f"{name}.npz"
    np.savez(path, **data)
    if meta is not None:
        path.with_suffix(".json").write_text(json_text(meta))
    size = path.stat().st_size
    assert size <= MAX_BYTES, f"{path.name}: {size} bytes"
    print(f"{path.name}: {len(data)} arrays, {size} bytes")
    return path


def same_as_committed(name, data, meta):
    """Whether the committed fixture `name` and its sidecar equal `data` and `meta`, bit for bit."""
    path = OUT / f"{name}.npz"
    with np.load(path) as f:
        same = set(f.files) == set(data) and all(
            np.array_equal(f[k], v) and f[k].dtype == v.dtype for k, v in data.items()
        )
    if meta is not None:
        same &= path.with_suffix(".json").read_text() == json_text(meta)
    print(f"{path.name}: {'same' if same else 'DIFFERS'}")
    return same


def main(fixtures, after_write=None):
    """Write every `(name, data, meta)` of `fixtures`, then call `after_write(path, data, meta)`
    on it if given; with `--check`, compare each with the committed files instead, and exit 1
    if any differs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures")
    check = ap.parse_args().check
    OUT.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, data, meta in fixtures:
        if check:
            failed |= not same_as_committed(name, data, meta)
        else:
            path = write(name, data, meta)
            if after_write is not None:
                after_write(path, data, meta)
    sys.exit(1 if failed else 0)
