# CM1.7b AdamW's GaLore options

Started 2026-12-03 on `operators/cm1-7b`. Roadmap: "CM1.7b AdamW's GaLore options.
`galore_params`, `galore_rank`, `galore_update_proj_gap`, `galore_scale` on CM1.7a's AdamW
with CM3.6's projector; its refresh (CM3.6c's `with_refresh`) moves into the config the
optimiser holds (CM3.6c F4). First one Adam core shared by `NeuralopAdamW` and SOAP
(moments, bias-corrected step, √v + ε, decay), each optimiser's outputs unchanged bit for
bit (CM1.7a code-quality review, F1). *Done when:* steps with GaLore match a 2.0.0 fixture
within D3. *Needs:* CM1.7a, CM3.6c." Proposal: §10; §1.2, §1.4, §2, §5. D1, D2, D3, D8;
CM1.7a's question 1 (complex weights per part, signed off 2026-12-02).

## Goal

2.0.0's GaLore options of `AdamW` (`neuralop/training/adamw.py`): the chosen parameters'
gradients projected by the Tensor GaLore projector, Adam's moments kept in the low-rank
space, the normalised step projected back, matching 2.0.0 step for step.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "steps with GaLore match a 2.0.0 fixture within D3" (f32 1e-5; f64 1e-12, no FFT, so the
  f64 test runs).
- F1: one Adam core shared by `NeuralopAdamW` and SOAP, each optimiser's outputs unchanged
  bit for bit (see "F1" below for how far that can go).
- CM3.6c F4: the refresh is a field of the projector's config.
- Constraint 1 (§1.4): the FNO dumps (Adam, Gauss–Newton, L-BFGS) unchanged bit for bit;
  SOAP's and `NeuralopAdamW`'s outputs without GaLore unchanged bit for bit (their existing
  tests, unedited, and the CM1.7a parity fixture at 0 error difference: the same bits).

## 2.0.0's GaLore path (read from the tag)

Per GaLore parameter, at state step s (0 on the first call): `grad = projector.project(grad,
s)`; the moments are `zeros_like` the low-rank gradient; m, v, denom and the step size as
without GaLore; `norm_grad = projector.project_back(exp_avg / denom)` (× `galore_scale`);
θ ← θ − step_size · norm_grad; then the decay. The projector is 2.0.0's
`TensorGaLoreProjector(rank=galore_rank, update_proj_gap=galore_update_proj_gap,
scale=galore_scale, warm_restart=True)`: its factors are computed on the first call and never
again (CM3.6a), so `update_proj_gap` (AdamW's default 50) only gates step 0 and
`warm_restart` never acts. `galore_params` is a second parameter group.

## F1: the shared core

SOAP and `NeuralopAdamW` round three things differently: the step size (SOAP `lr ·
√(1 − β₂ᵗ) / (1 − β₁ᵗ)` left to right, which is also 2.0.0's order; `NeuralopAdamW`
`lr · (√(1 − β₂ᵗ) / (1 − β₁ᵗ))` since CM1.7a, an f64 rounding from 2.0.0's: corrected at
the plan review; switched to 2.0.0's order in this task at the author's request, 2026-12-03,
see Findings), the second moment's input (SOAP `g²`, 2.0.0 `addcmul`'s
`(1 − β₂) g · g`) and the decay (SOAP `θ (1 − lr·wd)`, 2.0.0 `θ + (−lr·wd) θ`). Unifying any
of them changes one optimiser's bits, which F1 rules out. So the shared core is what is the
same bit for bit in both: the moving average `x β + new (1 − β)` (both first moments,
SOAP's second) and the bias correction factor (`(1 − β₂ᵗ)`, `(1 − β₁ᵗ)` at step t, with the
step count's conversion). The duplication F1 feared most, a third copy for GaLore, is avoided
by building GaLore into `NeuralopAdamW` itself: one step, with an identity projection when
the parameter has no projector.

## Read first

- 2.0.0's `adamw.py` and `tensor_galore_projector.py`.
- `src/neural_operators/optim/{adamw.rs,galore.rs,soap/mod.rs}`; `galore/tests.rs`
  (`with_refresh`'s test).
- Burn: `ModuleOptimizer::with_group`, `ParamGroup::from_any_predicates` (path matching).
- `tools/parity/{generate_adamw.py,generate_galore.py}` (`structured`).

## Changes

- `optim/mod.rs`: `pub(crate) fn ema` and `bias_corrections` (F1), used by `adamw.rs` and
  `soap/mod.rs` where the bits stay.
- `optim/galore.rs`: `TensorGaLoreConfig` gains `refresh` (default false) and derives
  Burn's `Config` (with `GaLoreRank`) so it serialises in a run's config; the projector's
  `with_refresh` is removed (F4), its test sets the config's field instead (a call-site
  change, assertions unchanged); `TensorGaLoreConfig::init_with` (a projector from saved
  factors) and `TensorGaLoreProjector::into_factors`, for the optimiser's state.
- `optim/adamw.rs` (as built: the five options in `galore: Option<AdamWGaLoreConfig>`, so a
  CM1.7a config without them loads; Burn's `Config` gives a missing non-`Option` field no
  default): `NeuralopAdamWConfig` gains 2.0.0's `galore_params` (here: path
  predicates, a parameter whose Burn path contains any of them gets GaLore; empty, the
  default, none), `galore_rank` (default `Fraction(1.0)`), `galore_update_proj_gap` (50),
  `galore_scale` (1.0) and `galore_refresh` (false); `init` adds a second group
  (`with_group`) for the matching parameters. `NeuralopAdamWState` gains `factors` (the
  projector's, or `None`), saved in `RecordState`, so a resumed run keeps its projection.
- `training/`: nothing (the variant takes the config; CM1.8 picks the settings).
- `tools/parity/generate_adamw.py`: `adamw_galore_{f32,f64}`: 2.0.0's `AdamW` with
  `galore_params`, 5 steps; the first gradient structured (as CM3.6a's) so the HOOI stops
  well inside tolerance in f32; cases matrix (12 × 7, rank 2 as built, see Findings; scale 0.25), tensor4
  (6 × 5 × 4 × 3, ranks [3, 2, 3, 2]), fraction (8 × 6 × 5, 0.5); and a complex weight both
  ways (2.0.0's complex Tucker; its re and im as two real GaLore parameters) to record their
  difference. README section.
- Docs: CLAUDE.md layout, feature matrix (`AdamW`, `TensorGaLoreProjector` rows).

## Tests that prove it

1. `tests/parity_adamw_galore{,_f64}.rs` (harness `tests/parity_adamw_common/`): each real
   case, every step's parameter within D3 of 2.0.0's. Control: the complex weight's parts
   against 2.0.0's complex run miss (recorded size).
2. Unit, `optim/adamw.rs`: a GaLore step equals project → Adam → project_back by hand with
   the projector (bit for bit); a parameter outside `galore_params` steps exactly as without
   GaLore (bit for bit); with `galore_refresh` the factors change at step
   `galore_update_proj_gap`, without it they do not; the record round trip (5 steps, bytes,
   5 more) continues bit for bit with factors (a module of `Param::from_tensor`s, no lazy
   init).
3. F1: the CM1.7a parity tests and SOAP's tests, unedited, pass; plus a bit-for-bit
   comparison of `NeuralopAdamW` and SOAP outputs before and after on fixed inputs (dumped
   on `main` and on the branch, as `fno_bit_identity`).
4. Constraint 1: the `fno_bit_identity` dumps against `main`.

## Checks

`/verify` with `CARGO_TARGET_DIR=~/sciml-rs-target/cm1-7`; the generator's `--check`; the
parity tests with `--features metal` (host SVD, elementwise ops).

## VM runs

None.

## Constraints and risks

- Constraint 1: GaLore is opt-in (empty `galore_params`); the default paths unchanged.
- **Complex weights (open question 1).** Under CM1.7a's (A), `weights_re` and `weights_im`
  are separate parameters, so each gets its own real Tucker projector. 2.0.0's GaLore
  targets the complex spectral weight as one complex tensor (CM3.6b built that projector).
  The two subspaces differ, so a GaLore FNO here does not train as 2.0.0's; the fixture
  records by how much.
- Risk: f32 rounding changing the HOOI's stop on the first gradient (CM3.6a's risk); the
  structured first gradient avoids it.

## Findings while implementing

- **The matrix case in f32.** The factors are the first gradient's own singular vectors, so
  step 1's projected gradient is the Tucker core, which for a matrix is diagonal; its
  off-diagonal zeros are round-off (~1e-7 in f32), and Adam's m / (√v + ε) turns round-off
  near ε into O(0.1) normalised steps. 2.0.0's own f32 run is 1.4e-5 from its f64 run on
  that case, above D3; ours 8.3e-6 (flex), 1.3e-5 (metal). So the f32 matrix test compares
  with 2.0.0's f64 run (the inputs are the same values), bounded by 2.0.0's own f32 error
  (question 2); the f64 test and the higher-order cases
  (non-diagonal cores, ≤ 1.2e-7) compare as planned. The first draw at rank 3 also had
  σ₃ = 0.247 against σ₄ = 0.193, a third factor defined only to ~2e-5 in f32; the case uses
  rank 2.
- **F1** shared `ema` and `bias_corrections`; SOAP's and `NeuralopAdamW`'s trajectories
  (SOAP 8 steps across two refreshes; AdamW both `correct_bias`) dumped on `main` and the
  branch: identical bytes (a throwaway probe, not committed), before the step-size switch.
- **Step size in 2.0.0's order** (the author, 2026-12-03, the plan review's follow-up):
  `NeuralopAdamW` now rounds `(lr · √(1 − β₂ᵗ)) / (1 − β₁ᵗ)` left to right, as 2.0.0 and
  SOAP. The f64 step size differs by one rounding on about 6 % of steps (117 of the first
  2,000 at lr 1e-2), so f64 parameters can move by an ulp; the probe's f32 trajectories
  (`correct_bias` on and off) and SOAP's stay identical bytes to `main`, and the CM1.7a
  parity errors are unchanged. No stored run or dump uses `NeuralopAdamW`.

## Pending runs

None.

## Open questions

Both signed off 2026-12-03 by the author: question 1, (A) each part projected separately,
2.0.0's complex projector left as its own task; question 2, the implemented bound accepted
(ours no further from 2.0.0's f64 run than 2.0.0's own f32 run), recorded like CM1.6c's
ridge case.

2. **The `matrix` case in f32** (Findings): D3 cannot hold in f32 for any implementation
   (2.0.0's own f32 run is 1.4e-5 from its f64 run). Ours against 2.0.0's f64 run: 8.3e-6 on
   flex, 1.3e-5 on metal. Projected at rank 2 rather than the first draw's rank 3 (σ₃ and σ₄
   too close in f32). Recommended, as implemented: our f32 run no further from 2.0.0's f64
   run than 2.0.0's own f32 run is (the bound read from the fixtures; CM1.6c's ridge case
   compared f32 with 2.0.0's f64 the same way, signed off 2026-11-26). Alternatives: D3
   against 2.0.0's f64 (passes on flex, fails on metal); or the matrix case in f64 only
   (2.5e-14).

1. Complex weights under GaLore: (A, recommended, consistent with CM1.7a's (A)) per part,
   each its own real projector, the difference recorded; (B) 2.0.0's complex projector on
   (re, im) together, which needs the module-level pairing CM1.7a's (B) described, its own
   task, before CM1.8 if CM1.8 uses GaLore.
