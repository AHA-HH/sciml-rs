# CP1.3 A start like Fig. 1's (H6): results

Plan: `docs/replication/tasks/CP1.3.md`. Part 1 (the Mac, 2026-12-04): the forward-pass
survey and the chosen draw. Part 2 (the VM: TR-GN, LS-GN and L-BFGS from it at CP1.1's caps)
is pending the author's go.

## The survey

`tools/petscml/init_survey.py` on the Mac (Apple M2 Pro, CPU, f64), no PETSc, in a
throwaway environment with the lock's versions (Python 3.12):

```sh
uv run --no-project --python 3.12 --with jax==0.12.1 --with jaxlib==0.12.1 \
    --with flax==0.12.12 --with numpy==2.5.5 --with scipy==1.17.1 \
    python tools/petscml/init_survey.py ~/Code/sciml-rs/datasets/burgers_data_R10.mat
```

Each candidate is `burgers_fno.py`'s FNO (549,569 parameters, the same keys per layer) with
other initialisers; the test metric is eq. 7 on the 100 test pairs (s = 128), the ratio the
mean ‖ŷ‖ / ‖y‖. Fig. 1 starts at about 2.5 (read from the figure). Biases are zero in every
candidate (Haiku's and Flax's default).

| Candidate | test metric, seed 42 | ‖ŷ‖/‖y‖, seed 42 | test metric, seeds 42–51: mean (min–max) | ‖ŷ‖/‖y‖ mean |
| --- | ---: | ---: | ---: | ---: |
| haiku (default, D9) | 1.026 | 0.0303 | 1.005 (0.9649–1.026) | 0.0341 |
| dense lecun_normal (Flax default) | 1.059 | 0.0696 | 1.012 (0.8947–1.088) | 0.0963 |
| dense glorot_uniform | 1.018 | 0.0204 | 1.005 (0.9915–1.021) | 0.0193 |
| dense PyTorch U(±1/sqrt(fan_in)) (Li's code) | 1.001 | 0.00158 | 1 (0.9992–1.002) | 0.00151 |
| dense he_normal, Haiku VarianceScaling(2.0) (`--init he`) | 2.973 | 2.51 | 2.529 (1.347–4.475) | 2.21 |
| spectral U[0, 1) (no 1/(c_in c_out)) | 1.063e+05 | 1.06e+05 | 1.147e+05 (3.991e+04–3.553e+05) | 1.15e+05 |
| spectral U[0, 1/c_in) | 1.034 | 0.0371 | 1.004 (0.9501–1.034) | 0.0461 |
| spectral U[0, 1/sqrt(c_in)) | 22.01 | 21.5 | 23.02 (7.013–83.19) | 22.9 |
| spectral neuraloperator 'auto' | 0.9602 | 0.189 | 0.9823 (0.8662–1.134) | 0.182 |
| dense he_normal + spectral U[0, 1/c_in) | 4.322 | 3.89 | 3.418 (1.44–7.963) | 3.16 |
| dense he_normal + spectral neuraloperator 'auto' | 6.793 | 6.6 | 5.007 (3.365–7.564) | 5.05 |

Closest to 2.5 at seed 42 (by |log ratio|): dense he_normal, Haiku VarianceScaling(2.0) (`--init he`)

The default row's seed-42 values are CP1.1's `initial` (1.026, 0.030) drawn on the VM's
GPU, so the survey's CPU forward passes agree with the runs to the digits shown. They are
not bit for bit the same draw: XLA's truncated normal differs between the VM's GPU and the
Mac's CPU in the last bits (the default's `init_sha256` at seed 42 is `ee364c50…` on the
GPU, `582cad03…` on the CPU, on `main` and on this branch alike), so an `init_sha256`
identifies a draw together with its device.

What the table shows: the initial output grows geometrically with the gain of the layers
(four Fourier layers and a GELU projection), so the candidates fall into "the zero
predictor's level" (metric ≈ 1, ‖ŷ‖ / ‖y‖ ≤ 0.2: Haiku's, Flax's and PyTorch's dense
defaults, Glorot, spectral 1/c_in, neuraloperator's `auto`) and "large outputs" (metric ≈
‖ŷ‖ / ‖y‖ ≫ 1). Li's spectral scale 1/(c_in c_out) is what keeps the spectral path small;
dropping it, or using 1/sqrt(c_in), gives outputs 20 to 10⁵ times the target's. Between
the two groups only He's gain of √2 on the dense layers lands near 2.5.

## The chosen draw

**`--init he`**: the dense layers' kernels from `jax.nn.initializers.he_normal()`, which is
Haiku's `VarianceScaling(2.0)` (fan in, truncated normal; bit for bit, tested), zero bias;
the spectral weights as the default (Haiku's U[0, 1/(c_in c_out)) per part, the same values,
tested). At seed 42: test metric 2.973, ‖ŷ‖ / ‖y‖ 2.51, the candidate nearest 2.5 by |log
ratio|. Over seeds 42–51 it spreads from 1.35 to 4.48 (mean 2.53), so the match is the
seed's, not the scheme's; CP2.1's seeds would see that spread. The default stays `haiku`
(D9), bit for bit (`test_the_default_initialisation_is_unchanged`: CP1.1's `init_sha256`).

## The runs from it

Pending (the plan's "Pending runs"): TR-GN and LS-GN 500 steps, L-BFGS 10⁴ steps, `INIT=he`,
seed 42, GPU 0. Their table, the four axes beside CP1.1's, and the verdicts on H6 (does
the plateau appear) and H7 (at which ‖ŷ‖ / ‖y‖) go here.
