# CM1.7a AdamW as 2.0.0's

Started 2026-12-02 on `operators/cm1-7a`. Roadmap: "CM1.7a AdamW as 2.0.0's.
`neuralop/training/adamw.py` without GaLore: ε 1e-6, `correct_bias`, the decay applied
after the update to the updated weights, as Burn's per-parameter `Optimizer`; offered to the
trainer as an `OptimizerConfig` variant. *Done when:* several steps on fixed parameters and
gradients match a 2.0.0 fixture within D3 (f32 and f64; `correct_bias` on and off; weight
decay on); the trainer trains an epoch with it; the FNO dumps (Adam, Gauss–Newton, L-BFGS)
unchanged bit for bit. *Needs:* CM0.3, CM0.5." CM1.7 split 2026-12-02 into CM1.7a–e (this
PR). Proposal: §10; §1.2 ("training features (… AdamW …)"), §1.4, §2, §3 (Training row),
§5. D1, D2, D3, D8.

## Goal

2.0.0's `AdamW` (`neuralop/training/adamw.py`, the optimiser of its training scripts)
without GaLore, as a crate optimiser the trainer can use, matching 2.0.0 step for step.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "several steps on fixed parameters and gradients match a 2.0.0 fixture within D3 (f32 and
  f64; `correct_bias` on and off; weight decay on)".
- "the trainer trains an epoch with it".
- "the FNO dumps (Adam, Gauss–Newton, L-BFGS) unchanged bit for bit" (proposal §1.4,
  constraint 1; `tests/fno_bit_identity.rs` compared against `main` by `/verify`).
- D3: relative max error ≤ 1e-5 (f32), ≤ 1e-12 (f64), CPU. No FFT is involved, so the f64
  test runs (not `#[ignore]`d).

## Why not Burn's `AdamWConfig`

Read from `burn-optim-0.23.0-pre.2/src/optim/adamw.rs` and 2.0.0's `adamw.py`:

| | 2.0.0 | Burn |
| --- | --- | --- |
| ε | 1e-6, added to √v (uncorrected) with the step scaled by √(1 − β₂ᵗ) / (1 − β₁ᵗ) | added to √v̂ (bias-corrected) |
| decay | after the update, on the updated weights: θ ← θ' − lr·wd·θ' | before the update, on the old weights |
| `correct_bias=False` | yes | no |

Each changes the trajectory, so `OptimizerConfig::AdamW` (Burn's, PETScML's reference
solver, optimisers CO1.1) stays as it is, and 2.0.0's is a new optimiser.

## Read first

- 2.0.0's `neuralop/training/adamw.py` (`step`; the GaLore branches are CM1.7b's).
- `src/neural_operators/optim/soap/mod.rs`: the crate's per-parameter `Optimizer`, its
  config's `build` / `init` and its hand-written `RecordState`.
- `src/neural_operators/training/{config.rs,trainer.rs}`: `OptimizerConfig`,
  `build_components`' optimiser match.
- `tools/parity/generate_galore.py`, `generate_losses.py` (`emit`, `finish`, `provenance`).
- `tests/parity_common/`, `tests/flex_f64/`, `tests/gauss_newton_common/` (`tiny_fno`:
  deterministic weights, as Burn initialises lazily from Flex's process-wide RNG).

## Changes

- `src/neural_operators/optim/adamw.rs` (new): `NeuralopAdamWConfig` (`beta_1` 0.9,
  `beta_2` 0.999, `epsilon` 1e-6, `weight_decay` 0, `correct_bias` true: 2.0.0's
  defaults; the learning rate is Burn's per step, the trainer's schedule), `build`, `init`
  (a `ModuleOptimizer`); `NeuralopAdamW` implementing Burn's `Optimizer`;
  `NeuralopAdamWState<D>` (`step`, `exp_avg`, `exp_avg_sq`) with `RecordState` by hand
  (checkpoints and resume). Arithmetic in 2.0.0's order: m ← β₁m + (1 − β₁)g;
  v ← β₂v + (1 − β₂)g²; denom = √v + ε; step = lr · √(1 − β₂ᵗ)/(1 − β₁ᵗ) (or lr); θ ← θ −
  step · m/denom; then θ ← θ − lr·wd·θ when wd > 0. Names: Burn already exports
  `AdamW`/`AdamWConfig`, so the crate's carry the library's name.
- `optim/mod.rs`: the module's line.
- `training/config.rs`: `OptimizerConfig::NeuralopAdamW(NeuralopAdamWConfig)`, on Adam's
  path (the run's learning rate and schedule; its own weight decay, as SOAP's;
  `TrainingConfig::weight_decay` unused). `training/trainer.rs`: one match arm. Nothing
  else in `training/` (CM1.8 picks the example settings).
- `tools/parity/generate_adamw.py` (new) and `tests/fixtures/parity/adamw_{f32,f64}.npz`
  (+ `.json`): for each case (a matrix, a bias vector, a rank-4 tensor shaped like a
  spectral weight; `correct_bias` true and false; weight decay 0.1; lr 1e-2; 5 steps) the
  initial parameter, each step's gradient and the parameter after each step, from 2.0.0's
  `AdamW` on the CPU. README rows.
- Conventions: none.
- CLAUDE.md "Layout": the `optim/adamw.rs` entry and the `OptimizerConfig` variant.
- `feature-matrix.md`: the `AdamW` row (still partial until CM1.7b's GaLore).

## Tests that prove it

1. `tests/parity_adamw.rs` (f32) and `tests/parity_adamw_f64.rs` (Flex in f64): each case
   driven through `Optimizer::step` with the fixture's gradients; every step's parameter
   within D3 of 2.0.0's. Trusted path: 2.0.0's `AdamW`.
2. Unit tests in `optim/adamw.rs`: the first step from zero state against the closed form
   (m = (1 − β₁)g, v = (1 − β₂)g², so with `correct_bias` the step is lr · g/(|g| +
   ε/√(1 − β₂)) before the decay); without `correct_bias`, at weight decay 0, the first step
   against its closed form; a `RecordState` round trip continues identically (bit for bit).
   (The planned "weight decay 0 bit for bit as without the branch" was dropped at the plan
   review: it would restate the same ops; the decay branch is skipped at 0 by `if`.)
3. `training/trainer/tests.rs`: one epoch with `OptimizerConfig::NeuralopAdamW` on a tiny
   FNO with deterministic weights (`gauss_newton::params`/`with_params`) runs, its loss is
   finite, and its weights equal those from applying the same optimiser by hand to the same
   batches (bit for bit: the same code path, so this proves the wiring, not the maths).
4. Constraint 1: `tests/fno_bit_identity.rs` dumps compared against `main` by `/verify`.

## Checks

`/verify` (fmt, clippy all targets, `cargo test`, `cargo doc`, `--features datagen`, the
bit-identity comparison against `main`), with `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7`.
`uv run python generate_adamw.py --check` in `tools/parity/`. No backend-sensitive code
(elementwise ops only), so metal is not required; run `parity_adamw` on metal if available.

## VM runs

None.

## Constraints and risks

- Constraint 1: a new variant and a new module; `Adam`, `AdamW`, Gauss–Newton, L-BFGS and
  SOAP paths unchanged. The default is untouched.
- **Complex parameters (open question 1).** 2.0.0's AdamW takes the second moment of a
  complex parameter as |g|² = g·ḡ, shared by its real and imaginary parts. This crate's
  spectral weights are two real parameters (`weights_re`, `weights_im`), and Burn's
  per-parameter `Optimizer` sees each alone, so v is taken per component (g_re², g_im²):
  what 2.0.0's AdamW does on `torch.view_as_real` of the weight, and what torch's own Adam
  does on complex parameters. The FNO trained with it therefore differs from 2.0.0's on
  the spectral weights' trajectory (not on any output for given weights). The fixture
  carries a complex case both ways, so the size of the difference is recorded.
- Risk: f32 accumulation order differs from torch's fused ops; D3 is relative to the max
  over the tensor, with margin expected at 5 steps.

## Pending runs

None.

## Open questions

Question 1 signed off 2026-12-02: (A), per-part second moments for `weights_re` and `weights_im`, as implemented (2.0.0's shared |g|² differs by rel. max 0.4 % after 1 step, 1.3 % after 5, 5.7 % without `correct_bias`); flagged for CM1.8: if training parity misses, (B) becomes its own task.


1. Complex parameters: (A, recommended) per component, as above; the departure recorded in
   the feature matrix and CM1.8's protocol. (B) 2.0.0's shared |g|²: needs an optimiser
   that sees `weights_re` and `weights_im` together, which Burn's per-parameter
   `Optimizer` and `ModuleOptimizer` cannot; a module-level optimiser and a second training
   path, its own task (and CM1.7b's complex GaLore would follow it).
