# CM2.0e GaLore at main

Started 2026-12-15 on `operators/cm2-0e`. Roadmap: "CM2.0e GaLore at main". Proposal: §10;
§1.4, §2; D1 (amended 2026-12-11 and 2026-12-14), D3, D8. Spec: `tasks/CM2.0a.md` (the
`training/` table; question 1 (a) and decision B, the author 2026-12-14).

## Goal

Offer main's GaLore schedule (factors recomputed every `update_proj_gap` steps, warm-started,
at most 10 sweeps) as option values, checked against main, with 2.0.0's behaviour the default.

## Acceptance (roadmap *Done when*, verbatim)

1. "`NeuralopAdamW` with GaLore over more steps than one gap within D3 of main's `AdamW`, f32
   and f64 (real), f32 (complex)";
2. "new fixtures at main for main's refresh (refresh, warm start and the 10-sweep cap on),
   within D3";
3. "the 2.0.0 behaviour (the default) still checked against the frozen 2.0.0
   `generate_galore.py` fixtures (CM2.0b, decision B), the parity tests unchanged";
4. "FNO outputs unchanged bit for bit";
5. question 1 (a): "main's behaviour as option values, the defaults 2.0.0's, every saved config
   unchanged".

"f32 (complex)" as CM1.7b reads it: the crate holds a complex weight as two real parameters,
so `NeuralopAdamW` is compared with main's `AdamW` on the two parts; the complex projector
itself is compared directly (2), in f64 with main's `cfloat` cast lifted (main fails on
`cdouble`, as 2.0.0).

## Read first

- Main's `neuralop/training/{tensorgrad,adamw}.py` at `a6648ee`; tensorly 0.9.0's
  `decomposition/_tucker.py` (`initialize_tucker` with a given `(core, factors)`: the core is
  unused without a mask, and each sweep starts from the factors).
- `optim/galore.rs`, `optim/adamw.rs`, `tests/parity_galore*`, `tests/parity_adamw*`,
  `tasks/CM1.7b.md`, `tasks/CM3.6c.md`.

## Changes

- `optim/galore.rs`:
  - `TensorGaLoreConfig`: `warm_restart: Option<bool>` (`None`: off) and `tucker_n_iter_max:
    Option<usize>` (`None`: tensorly's 100), main's names. `Option`s, because Burn's `Config`
    gives a missing field no default (the FNO config's convention).
  - `project`: factors computed on the first call and, with `refresh`, at every multiple of the
    gap; with `refresh` the first call may be at any `iter` (a panic until now); with
    `warm_restart` a recomputation starts from the previous factors.
  - `warm_restart` without `refresh` panics (`TensorGaLoreConfig::validate`, with the gap's
    check, also when `NeuralopAdamW` is built): it could never take effect.
  - `tucker_factors` unchanged; its body becomes the private `hooi` (start, sweep cap).
- `optim/adamw.rs`: the same two options on `AdamWGaLoreConfig`, passed to the projector.
- `tools/parity/generate_galore_main.py` (new), its fixtures `galore_main_{f32,f64}`,
  `galore_main_complex_{f32,f64}`, `adamw_galore_main_{f32,f64}`; `README.md`'s GaLore section.
  `fixtures.py` untouched.
- Conventions: none. Not offered: `activation_checkpoint` (memory only, no output).

## Tests that prove it

- `tests/parity_galore_main.rs`, `tests/parity_galore_main_f64.rs` (shared
  `tests/parity_galore_main_common/`): per case, main's projector at iters 3 (first call, off
  the gap), 4 (kept), 5 and 10 (refreshed), warm and fresh: every factor, `low` and `back`
  within D3; `NeuralopAdamW` over 6 steps at gap 2, every step within D3.
- The comparison can fail: without the cap, and without the warm start, the same run misses
  the fixture by far more than D3. The existing generator's structured gradients could not
  show this (the higher-order cases' HOOI stops after 3 sweeps from either start), so the new gradients are noise,
  each seed chosen of 3000 by a rule that does not involve the
  crate (the generator's docstring): the cap stops a warm refresh, and two f32 runs may differ
  by the least. That is under D3 for the real cases; for the complex ones no seed reaches it
  (1.5e-5), so f64 is their strict check.
- The matrix case of `AdamW` in f64 only: in f32 main's own run is 6e-5 from its f64 run
  (CM1.7b's question 2).
- Unit tests: a first call off the gap with `refresh`; `warm_restart` without `refresh`
  panics; a GaLore config saved before this task loads with both options `None`.
- Unedited: `galore/tests.rs`' schedule tests, `parity_galore*`, `parity_adamw*`, but for the two fields added to their
  `TensorGaLoreConfig` literals (question 1).

## Checks

`/verify`; `generate_galore_main.py --check`; `CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Constraints and risks

Constraint 1: no code the FNO runs is touched (`optim/` only, opt-in). The existing FNO and
GaLore tests guard it. Risk: factors near-degenerate in f32; the seeds avoid it.

## Pending runs

None.

## Open questions

1. `tests/parity_galore_common/mod.rs` builds `TensorGaLoreConfig` by a full struct literal, so
   a new field there stops it compiling, while the roadmap says "the parity tests unchanged".
   (a, recommended) fields of the config, the literal gaining `warm_restart: None,
   tucker_n_iter_max: None`, no assertion, tolerance, case or fixture changed (as CM1.7b did
   for `refresh`); (b) builder methods on the projector, the file untouched. Answered by the
   author 2026-12-15: (a), that literal the parity tests' only edit.
