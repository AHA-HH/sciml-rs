# CP1.3 A start like Fig. 1's (H6): results

Plan: `docs/replication/tasks/CP1.3.md`. Part 1 (the Mac, 2026-12-04): the forward-pass
survey and the chosen draw. Part 2 (the VM, 2026-12-07): TR-GN, LS-GN and L-BFGS from it at
CP1.1's caps.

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

Runs of 2026-12-07 on the VM (A100 80GB PCIe, f64), at the author's go, by the orchestrator
from the plan's "Pending runs": a worktree at `ce640c5` (this branch before `c799205`, which
changed docs only), `INIT=he`, seed 42, TR-GN and LS-GN at 500 steps, L-BFGS at 10⁴, PETSc
3.25.6 with `tao_max_funcs` unlimited (CP1.1's fix). **On GPU 1, not GPU 0** as the plan
said: GPU 0 ran CP1.1's L-BFGS rerun and CP1.4 at the same time, on the same host CPU, so
the seconds here may be perturbed. Every run EXIT 0, PETSc reported no unused options. Every
`train_cfg.json`'s `initial` is test metric **2.97350**, ‖ŷ‖ / ‖y‖ 2.51008: the survey's
CPU values (2.973, 2.51) to the digits shown. Run directories and the log `cp1-3.log` in the
main checkout's `runs/1d_burgers_petscml_fig1_start/`.

Made by `replication_plots` (Reproduce, below) beside CP1.1's runs (TR-GN, LS-GN, and
L-BFGS's rerun to 10⁴ steps); the plateau (D5) is counted from the initial point.

| Run | Stop | Plateau (D5), steps (s) | Best test | Final test | Steps | Oracle calls | Time (s) | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN-he | SNES 3, ‖F‖ rtol (step 498) | 1 (0.5) | 9.84e-5 (step 444) | 9.94e-5 | 498 | 86,859 | 1,303 | 1,304 MiB |
| LS-GN-he | SNES 3, ‖F‖ rtol (step 349) | 1 (0.2) | 1.82e-4 (step 340) | 1.82e-4 | 349 | 56,645 | 953 | 1,299 MiB |
| L-BFGS-he | cap (TAO −2) | 3 (0.2) | 2.47e-4 (step 10,000, still falling) | 2.47e-4 | 10,000 | 40,395 | 874 | 1,126 MiB |
| TR-GN (CP1.1) | cap (SNES −5) | 3 (2.4) | 3.58e-5 | 3.59e-5 | 500 | 88,636 | 1,411 | 1,299 MiB |
| LS-GN (CP1.1) | cap (SNES −5) | 2 (2.3) | 5.03e-5 | 5.04e-5 | 500 | 79,877 | 1,347 | 1,300 MiB |
| L-BFGS (CP1.1 rerun) | cap (TAO −2) | 4 (1.3) | 7.11e-5 | 7.12e-5 | 10,000 | 40,394 | 623 | 1,127 MiB |

**Runtime figure** (CP5.10, 2026-12-27): `cp1-3_time.png`, the best test metric and the
training loss (for the runs that record it) against wall clock in hours, each run's plateau
marked, drawn by `replication_plots` from the same runs; not committed, in
`runs/1d_burgers_petscml_fig1_start/plots/`. Wall clock across the two code bases is each
code's time to a result, not a controlled comparison of the methods: libraries, precision and
solver internals differ (proposal §4).

Minimum training loss: TR-GN-he 1.89e-11, LS-GN-he 3.95e-11, L-BFGS-he 1.88e-10 (CP1.1:
1.03e-11, 1.82e-11, 1.14e-10).

**Why the GN runs stopped early.** SNES reason 3 is `SNES_CONVERGED_FNORM_RELATIVE`: ‖F‖ ≤
`snes_rtol` · ‖F₀‖ with `snes_rtol` 1e-10 (`pasc.py`'s), F the gradient. From `he` the first
gradient norm is 169, against 1.22 from Haiku's start, so the relative stop is about 140
times looser in absolute terms and both runs reach it before the cap. Their best test
metrics are 2.8 and 3.6 times CP1.1's; how much of that is the earlier stop and how much the
start is not separated here (the last logged gradient norm, before the last step, is about
7e-8: the stop then needed 1.7e-8, where CP1.1's start would need 1.2e-10).

### The curves

Test metric after each step (step 0 is the initial point), and ‖ŷ‖ / ‖y‖:

| Step | 0 | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 50 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TR-GN-he | 2.973 | 0.548 | 0.109 | 0.060 | 0.046 | 0.039 | 0.019 | 5.5e-3 | 1.0e-3 | 3.3e-4 |
| LS-GN-he | 2.973 | 1.627 | 0.979 | 0.476 | 0.191 | 0.099 | 0.021 | 4.2e-3 | 9.8e-4 | 3.1e-4 |
| L-BFGS-he | 2.973 | 1.508 | 0.993 | 0.869 | 0.651 | 0.487 | 0.238 | 0.137 | 0.057 | 0.031 |
| ‖ŷ‖ / ‖y‖, TR-GN-he | 2.51 | 0.889 | 0.998 | 0.983 | 0.996 | 0.995 | 1.00 | 1.00 | 1.00 | 1.00 |
| ‖ŷ‖ / ‖y‖, LS-GN-he | 2.51 | 1.28 | 1.31 | 0.916 | 1.04 | 0.991 | 0.996 | 0.999 | 1.00 | 1.00 |
| ‖ŷ‖ / ‖y‖, L-BFGS-he | 2.51 | 1.36 | 1.20 | 1.21 | 1.10 | 0.871 | 0.964 | 0.990 | 0.998 | 0.998 |

Steps, oracle calls and seconds (the sum of the steps' `wall_time_s`) to each level:

| Run | < 1e-2 | < 1e-3 | < 1e-4 |
| --- | --- | --- | --- |
| TR-GN-he | 15, 1,063, 15 s | 52, 5,239, 70 s | 378, 63,509, 903 s |
| LS-GN-he | 14, 1,015, 19 s | 50, 4,595, 79 s | – |
| L-BFGS-he | 283, 1,151, 21 s | 1,740, 7,115, 131 s | – |
| TR-GN (CP1.1) | 13, 553, 9 s | 37, 2,942, 40 s | 137, 18,912, 251 s |
| LS-GN (CP1.1) | 21, 734, 14 s | 51, 2,923, 51 s | 142, 15,967, 274 s |
| L-BFGS (CP1.1 rerun) | 145, 589, 8 s | 1,129, 4,594, 61 s | 5,756, 23,373, 309 s |

On all four axes (`replication_plots`' `_test.png`) the `he` curves fall from the first step
with no flat stretch, like CP1.1's; to 1e-3 they take about as many steps (LS-GN, 50 against 51)
or about 1.4 and 1.5 times as many (TR-GN, L-BFGS) as from Haiku's start, and then flatten earlier.

## H6 and H7

**H6 (the initialisation causes the plateau): not supported by this draw.** From a start
like Fig. 1's (2.97 against about 2.5), no solver plateaus: D5's statistic is 1, 1 and 3
steps (0.2–0.5 s), at or below CP1.1's. A large initial test metric is not enough to give
Fig. 1's plateau. What this does not rule out is a large start of another kind (another
layer large, say the spectral weights, which the survey shows can also start large) or
PETScML's own initialisation (unpublished, R2); one seed of one scheme.

**H7 (the plateau sits at the zero-output saddle): not reached, so not tested.** From
‖ŷ‖ / ‖y‖ 2.51 every solver brings the output to the target's scale directly: the smallest
ratio along each run is 0.889 (TR-GN-he, step 1), 0.916 (LS-GN-he, step 3) and 0.871
(L-BFGS-he, step 5), and the test metric passes the zero predictor's level (1.0) on the way
down without stopping there. None comes near ŷ ≈ 0 (CP1.1's runs, by contrast, start at
0.03), so the path "shrink a large output to zero, then stall" that CP1.1's H6 section
anticipated does not occur from this start, and H7 is neither confirmed nor refuted.

## Reproduce

```sh
cargo run --release --example replication_plots -- target/cp1-3.md \
  TR-GN-he=runs/1d_burgers_petscml_fig1_start/runs/burgers_petscml_tr-gn_he_seed42_1796638741 \
  LS-GN-he=runs/1d_burgers_petscml_fig1_start/runs/burgers_petscml_ls-gn_he_seed42_1796640067 \
  L-BFGS-he=runs/1d_burgers_petscml_fig1_start/runs/burgers_petscml_l-bfgs_he_seed42_1796641041 \
  TR-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_tr-gn_seed42_1796378185 \
  LS-GN=runs/1d_burgers_petscml_four_solvers/burgers_petscml_ls-gn_seed42_1796379624 \
  L-BFGS=runs/1d_burgers_petscml_four_solvers/burgers_petscml_l-bfgs_seed42_1796638685
```
(the main checkout's `runs/`). The curves' tables are from the runs' `steps.csv`
(`test_metric`, `output_norm_ratio`, `oracle_calls`, `wall_time_s`).
