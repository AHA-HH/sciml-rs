"""Replication CP1.3: the initial test metric of candidate initialisations, by a forward pass.

Fig. 1 of PETScML (Zampini et al. 2024) starts at a test metric of about 2.5; our default
(Haiku's, D9) starts at 1.026, the zero predictor's level. For each candidate this draws the
FNO of `burgers_fno.py` at seeds 42..51 and prints, as a Markdown table, eq. 7's test metric
and ‖ŷ‖ / ‖y‖ on the 100 test pairs at seed 42 (D4's shared seed) and over the ten seeds.
No PETSc: run it with the lock's versions on any CPU,

    uv run --no-project --python 3.12 --with jax==0.12.1 --with jaxlib==0.12.1 \\
        --with flax==0.12.12 --with numpy==2.5.5 --with scipy==1.17.1 \\
        python tools/petscml/init_survey.py <burgers_data_R10.mat>
"""

import sys
from importlib import metadata

import jax
import jax.numpy as jnp
import numpy as np

import burgers_fno as bf

TARGET = 2.5  # Fig. 1's first test metric, read from the figure
SEEDS = range(42, 52)
init = jax.nn.initializers


def torch_linear(key, shape, dtype=jnp.float64):
    """PyTorch's `nn.Linear` default weights (Li's code): U(±1/sqrt(fan_in))."""
    bound = 1.0 / np.sqrt(shape[0])
    return jax.random.uniform(key, shape, dtype, -bound, bound)


def neuralop_spectral(c_in, c_out):
    """neuraloperator 2.0.0's `init_std='auto'`: complex N(0, 2/(c_in + c_out)), so each part
    N(0, 1/(c_in + c_out)) (the crate's `SpectralInit::NeuralopAuto`)."""
    std = np.sqrt(1.0 / (c_in + c_out))
    return lambda key, shape, dtype=jnp.float64: std * jax.random.normal(key, shape, dtype)


def uniform(scale):
    return lambda c_in, c_out: bf.haiku_uniform(scale(c_in, c_out))


# name -> FNO1d's initialiser fields (none: the default, Haiku's)
CANDIDATES = {
    'haiku (default, D9)': {},
    'dense lecun_normal (Flax default)': {'dense_init': init.lecun_normal()},
    'dense glorot_uniform': {'dense_init': init.glorot_uniform()},
    "dense PyTorch U(±1/sqrt(fan_in)) (Li's code)": {'dense_init': torch_linear},
    'dense he_normal, Haiku VarianceScaling(2.0) (`--init he`)': bf.INITS['he'],
    'spectral U[0, 1) (no 1/(c_in c_out))': {'spectral_init': uniform(lambda i, o: 1.0)},
    'spectral U[0, 1/c_in)': {'spectral_init': uniform(lambda i, o: 1.0 / i)},
    'spectral U[0, 1/sqrt(c_in))': {'spectral_init': uniform(lambda i, o: 1.0 / np.sqrt(i))},
    "spectral neuraloperator 'auto'": {'spectral_init': neuralop_spectral},
    'dense he_normal + spectral U[0, 1/c_in)': {
        'dense_init': init.he_normal(),
        'spectral_init': uniform(lambda i, o: 1.0 / i),
    },
    "dense he_normal + spectral neuraloperator 'auto'": {
        'dense_init': init.he_normal(),
        'spectral_init': neuralop_spectral,
    },
}


def survey(xte, yte):
    """{name: array (len(SEEDS), 2) of (test metric, output norm ratio)}."""
    sample = jnp.zeros((1, bf.S, 2), jnp.float64)
    out = {}
    for name, fields in CANDIDATES.items():
        model = bf.FNO1d(**fields)

        @jax.jit
        def stats(p, model=model):
            pred = model.apply({'params': p}, xte)
            return bf.metric_eq7(pred, yte), bf.output_norm_ratio(pred, yte)

        rows = []
        for seed in SEEDS:
            p = model.init(jax.random.PRNGKey(seed), sample)['params']
            rows.append([float(v) for v in stats(p)])
        out[name] = np.array(rows)
    return out


def main(path):
    _, (xte, yte) = bf.load_burgers(path)
    results = survey(jnp.asarray(xte), jnp.asarray(yte))
    versions = {d: metadata.version(d) for d in ('jax', 'jaxlib', 'flax', 'numpy', 'scipy')}
    print(f'Versions: {versions}; device {jax.devices()[0]}.\n')
    print(
        '| Candidate | test metric, seed 42 | ‖ŷ‖/‖y‖, seed 42 | test metric, seeds 42–51: '
        'mean (min–max) | ‖ŷ‖/‖y‖ mean |'
    )
    print('| --- | ---: | ---: | ---: | ---: |')
    for name, a in results.items():
        m = a[:, 0]
        print(
            f'| {name} | {a[0, 0]:.4g} | {a[0, 1]:.3g} | {m.mean():.4g} '
            f'({m.min():.4g}–{m.max():.4g}) | {a[:, 1].mean():.3g} |'
        )
    best = min(results, key=lambda n: abs(np.log(results[n][0, 0] / TARGET)))
    print(f'\nClosest to {TARGET} at seed 42 (by |log ratio|): {best}')


if __name__ == '__main__':
    main(sys.argv[1])
