"""The parity fixtures' format and their one writer (library CM0.9), the 2.0.0-only list and
the helpers shared by generators (`structured`, since CM2.0b).

Every generator builds its fixtures as `(name, data, meta)`: the file stem under
`tests/fixtures/parity/`, the `.npz` arrays and the `.json` sidecar (`None`: no sidecar). It
passes them to `main`, which writes them all or, with `--check`, compares them all with the
committed files; no generator writes a file itself. See README.md for the format.
"""

import argparse
import importlib.metadata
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
from tensorly import tenalg

OUT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "parity"
MAX_PARAMS = 10_000  # D8 as recommended: P ≲ 10⁴
MAX_BYTES = 1_000_000  # D8 as recommended: under about 1 MB
DTYPES = {"f32": torch.float32, "f64": torch.float64}
PREFIX = "param."
NOISE = 0.05  # `structured`'s noise level
MAIN = "a6648eeeb60fe0837f2d7d021517a945a159a0c8"  # the pinned main (pyproject.toml), D1
# The 2.0.0-only list (CM2.0b; CM2.0a question 3 and decision B, the author 2026-12-14): files
# kept as 2.0.0 wrote them, never written or compared at main. Main cannot build the linear
# lifting (`lifting_channel_ratio=0`): `generate.py` skips and names those. The galore names are
# listed for the record: `generate_galore.py` imports the projector module main deleted, so at
# main it fails on import and is not run. Name -> why it is kept, as printed when skipped.
NOT_AT_MAIN = "frozen at 2.0.0"
UNTIL_CM2_0C = "kept at 2.0.0, regenerated at main in CM2.0c"
FROZEN = {
    "fno_lift_project2d_linear_f32": NOT_AT_MAIN,
    "fno_lift_project2d_linear_f64": NOT_AT_MAIN,
    "fno1d_group_skips_f32": NOT_AT_MAIN,
    "galore_f32": NOT_AT_MAIN,
    "galore_f64": NOT_AT_MAIN,
    "galore_complex_f32": NOT_AT_MAIN,
    "galore_complex_f64": NOT_AT_MAIN,
    # Changed at main (results/cm2-0b.md); kept until CM2.0c edits their tests, so CI stays
    # green (the author's request of 2026-12-14, CM2.0b question 1 (c)).
    "spectral_conv2d_odd_extent_f32": UNTIL_CM2_0C,
    "spectral_conv2d_odd_extent_f64": UNTIL_CM2_0C,
    "fno3d_scaling_f32": UNTIL_CM2_0C,
}


def json_text(meta):
    """The sidecar's text; a function argument (`non_linearity`) is named by `__name__`."""
    return json.dumps(meta, indent=2, default=lambda f: f.__name__) + "\n"


def neuralop_commit():
    """The installed `neuraloperator`'s git commit, `None` for a release (2.0.0 from PyPI)."""
    url = json.loads(importlib.metadata.distribution("neuraloperator").read_text("direct_url.json") or "{}")
    return url.get("vcs_info", {}).get("commit_id")


def neuralop_version():
    """`neuralop.__version__`, and the commit when installed from git (main's still reads 2.0.0)."""
    commit = neuralop_commit()
    return f"{neuralop.__version__} (git {commit})" if commit else neuralop.__version__


def frozen(name):
    """Whether fixture `name` is on `FROZEN` and the installed `neuraloperator` is the pinned
    main (`MAIN`), so it is skipped; with any other install every file is written and checked."""
    return name in FROZEN and neuralop_commit() == MAIN


def versions():
    """The model fixtures' `versions`: Python and the libraries that make a fixture."""
    return {
        "python": platform.python_version(),
        "neuraloperator": neuralop_version(),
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
    short = ("python", "neuraloperator", "torch", "numpy")
    return {"versions": {k: v for k, v in versions().items() if k in short}, "platform": platform_name()}


def structured(shape, ranks, gen, field=torch.float32):
    """A Tucker tensor of `ranks` with decaying core entries, plus noise, drawn in `field`
    (f32 or cfloat): its leading singular values are separated, so the HOOI stops well inside
    tolerance."""
    decay = torch.tensor([2.0 ** -i for i in range(max(ranks))])
    core = torch.randn(ranks, generator=gen, dtype=field)
    for k, r in enumerate(ranks):
        view = [1] * len(ranks)
        view[k] = r
        core = core * decay[:r].reshape(view)
    factors = [torch.randn(s, r, generator=gen, dtype=field) for s, r in zip(shape, ranks)]
    noise = torch.randn(shape, generator=gen, dtype=field)
    return tenalg.multi_mode_dot(core, factors) + NOISE * noise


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
    if not path.exists():
        print(f"{path.name}: MISSING")
        return False
    with np.load(path) as f:
        same = set(f.files) == set(data) and all(
            np.array_equal(f[k], v) and f[k].dtype == v.dtype for k, v in data.items()
        )
    if meta is not None:
        same &= path.with_suffix(".json").read_text() == json_text(meta)
    print(f"{path.name}: {'same' if same else 'DIFFERS'}")
    return same


def main(made, after_write=None):
    """Write every `(name, data, meta)` of `made`, then call `after_write(path, data, meta)`
    on it if given; with `--check`, compare each with the committed files instead, and exit 1
    if any differs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures")
    check = ap.parse_args().check
    OUT.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, data, meta in made:
        if check:
            failed |= not same_as_committed(name, data, meta)
        else:
            path = write(name, data, meta)
            if after_write is not None:
                after_write(path, data, meta)
    sys.exit(1 if failed else 0)
