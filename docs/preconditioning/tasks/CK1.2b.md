# CK1.2b The trainer, the run files and the Mac runs

Started 2026-12-21 on `preconditioning/ck1-2b`, the second half of CK1.2 (roadmap: CK1.2b;
CK1.2a merged as 99d2077). Proposal (`docs/design/ntk-preconditioning.md`, draft 0.3): §10
(K1); §5.1, §5.5, §6, §9, §1.4; D3a, D4a, D9; the author's go 2026-12-21.

## Goal

Dual-solve Gauss–Newton runs from `train_poisson` with C0d, C1 or C4: their steps recorded
with the solve and the preconditioner's age and rebuilds, their oracle calls recovered by a
rule of their own, their construction counted in `costs.json`; every existing run file and
output unchanged; one short Mac run per arm.

## Acceptance (roadmap *Done when*, verbatim)

CK1.2b: "CK1.2's *Done when* below", which reads: "each preconditioner symmetric positive
definite on random vectors; the construction's products in `costs.json` with the step's; a
short Mac run per arm, with CG iterations logged against the preconditioner's age and λ."
The first clause is CK1.2a's (merged). CK1.2b's line adds: the step record and
`ObjectiveEvaluations`' rule for a dual step, `train_poisson`'s `GN_SOLVE`,
`GN_OUTPUT_PRECONDITIONER`, `GN_PRECOND_REFRESH`, run names `_dual_<arm>`, existing run files
unchanged, and the mini-batch question for C4.

## Read first

- CK1.1's and CK1.2a's plans; `optim/gauss_newton/{step.rs, dual.rs, output.rs}`
  (`OutputStep`, `Refresh`, `OutputPreconditionerConfig`, the dual step's passes).
- `runs/{gn_steps.rs, curve.rs, costs.rs, csv.rs}`; `training/{gn.rs, trainer.rs}`
  (`train_epoch_gn`, `build_components`'s loader); `examples/train/common/{config.rs, run.rs}`,
  `examples/train/poisson.rs`.

## Changes

- **`optim/gauss_newton/step.rs`:** `dual_oracle_calls(passes, rhs_jvp, construction_products)
  -> Option<StepOracleCalls>`, the dual step's rule beside `ObjectiveEvaluations` (stateless:
  the dual has no warm start). CG's products are its iterations, one more on a
  `NegativeCurvature` stop; each tried candidate costs a VJP (1, 1) and a Φ (1, 0); the judged
  one a J p (2, 0); Jθ (2, 0) when `rhs_jvp` (μ > 0); each construction product (3, 1); the
  adjoint check (3, 1). So forward − backward − 2·rhs_jvp − 2·(products + construction +
  adjoint) = tried + 2·[tried > 0]: objective evaluations = that less 2, or 0 when it is 0
  (`None` for 1 or 2, a record the rule cannot explain); gradient-like calls = backward less
  the adjoint check's.
- **`runs/gn_steps.rs`:** `GnStepRecord::dual: Option<DualStepRecord>` (`rhs_jvp`, `output:
  Option<OutputStep>`). A file whose first row is dual gets five more columns before
  `wall_time_s`, which stays last: `solve` (`dual`), `rhs_jvp`, `precond_age`, `precond_rebuilt`,
  `construction_products` (the last three empty without a preconditioner). A primal file's
  header and rows are unchanged. The reader takes `rhs_jvp` and `construction_products` when
  the header has `solve`. `RunDir::gn_construction_products()`: their sum, `None` without
  the column.
- **`runs/curve.rs`:** a dual row's oracle calls by `dual_oracle_calls`, a primal row's by
  `ObjectiveEvaluations` as now.
- **`runs/costs.rs`:** `RunCosts::construction_products: Option<usize>` (`None` in older
  files and for runs without an output preconditioner); new runs' `costs.json` gain the key.
- **`training/gn.rs`:** the record's `dual` from the config and `GaussNewton::output_step`.
- **`training/trainer.rs` (`build_components`):** with C4 the batch must cover the training
  set (as L-BFGS's), and the training loader is unshuffled (question 1, decided (a)).
- **`examples/train/common/config.rs`:** `GN_SOLVE=primal|dual` (unset: primal),
  `GN_OUTPUT_PRECONDITIONER=none|c1|c4` (needs dual; c1 needs a 2D grid side),
  `GN_PRECOND_REFRESH=rule|<T>` (unset: D4a), `GN_PRECOND_PROBES` (C1, default 20, the
  proposal's 10–30) and `GN_PRECOND_COLUMNS` (C4, default 200, D3a's ℓ ≤ 200); `GnLiterals`
  gains `grid_side: Option<usize>` (`train_poisson` the learning grid s, the others `None`);
  run-name tag `_dual_c0d|_dual_c1|_dual_c4`. **`run.rs`:** `construction_products` into
  `costs.json`.
- **Docs:** `CLAUDE.md` (Layout, Commands), `docs/experiments.md`, the results file.
- Conventions: none. Dependencies: none.

## Tests that prove it

- **The dual rule against real steps** (`step/tests/dual.rs`): dual steps of the tiny linear
  problem at μ = 0 and μ > 0, with and without C4's construction, with the adjoint check on
  and off, accepted and rejected: `dual_oracle_calls` gives the Φ evaluations counted in the
  step's `phi_at` and backward − adjoint, exactly; scripted records it cannot explain give
  `None`.
- **The record round trip** (`runs/gn_steps.rs`): a primal file's header and rows are
  byte-identical to today's (a literal of today's header); a dual file has the five columns,
  reads back `rhs_jvp` and `construction_products`, and sums them.
- **`curve` on a dual run** (`runs/curve.rs`): oracle calls from the dual rule.
- **The trainer** (`training/`): a dual epoch's records carry `dual` with the preconditioner's
  age and rebuilds; C4 with a batch below the training set panics; C4's loader yields the
  samples in order in every epoch.
- **The example**: `GN_*` parsing by `cargo clippy --examples` and the Mac runs; panics on
  `GN_OUTPUT_PRECONDITIONER` without `GN_SOLVE=dual`, and on `c1` without a grid side.
- **Constraint 1:** `fno_bit_identity`'s dumps `cmp`-equal to 99d2077's; every existing test
  unedited; a primal `gn_steps.csv` unchanged (the round-trip test).

## Checks

`/verify` (fmt, clippy default/examples/all targets, `cargo test`, `cargo doc`, the dumps
against main, debug on both sides for disk). Datagen and metal: not needed (no datagen or
backend-specific code; CI's datagen job runs it).

## Mac runs

Stage 3 (n = 129, K = 64), s = 32 for time (s = 64 is CK1.3's, on the VM), Phase 7's N = 100
subset 0, full batch (`GN_BATCH_SIZE=100`), μ = 1e-4, CG cap 50 (GN-D's setting otherwise),
seed 42, 25 epochs (one step each, GN-D's count): C0p (primal), C0d, C1 (20 probes), C4
(ℓ = 200: a step took about 14 s, so the default fitted). Flex. Run folder
`/Users/aneeshussain/Code/sciml-rs/runs/2d_poisson_preconditioner_smoke/` (the main
checkout's `runs/`, as a worktree's is removed after the merge). What they show: per step the
CG iterations, λ, the preconditioner's age and rebuilds, and the construction's products, in
`docs/preconditioning/results/CK1.2b.md`. A smoke test of the wiring, not a comparison (that
is CK1.3's). Each run's time is measured on its first step before the rest; any run over an
hour is announced first.

## VM runs

None (CK1.3 is the first VM run with a preconditioner).

## Constraints and risks

- Constraint 1: the dual solve and the preconditioners are opt-in; a primal run's
  `gn_steps.csv` is unchanged; `costs.json` gains one key, `null` without a preconditioner, as
  each earlier field did; the loader changes only for C4 configs.
- C4's construction is ℓ batch products per build (CK1.2a's note), so C4 at ℓ = 200 costs
  about 200 CG iterations a build at full batch.

## Pending runs

None: the four Mac runs finished 2026-12-22 (1,367–2,429 s each), results in
`docs/preconditioning/results/CK1.2b.md`.

## Open questions

1. C4 and the batch (CK1.2a's question, broader than framed): C4's columns are positions in
   one batch's residual, and the training loader reshuffles every epoch, at full batch too, so
   a C4 built in one epoch would precondition a permuted batch in the next (still SPD, so the
   step stays right, but the preconditioner stops working and D4a's rule rebuilds it at ℓ
   batch products). Alternatives put: (a) a C4 run trains at full batch, unshuffled; (b) allow
   C4 under shuffle and mini-batch and let D4a rebuild it; (c) a permutation-aware C4.
   **Decided 2026-12-21 (the author): (a).** A C4 run trains at full batch with an unshuffled
   training loader; `build_components` refuses a batch below the training set with C4, as for
   L-BFGS; C1 is unrestricted; existing runs and configs are unchanged. For CK1.3: C4 trains on
   a fixed sample order while C0p and C0d keep the shuffled one; at full batch only the
   summation order differs. (b) and (c) not taken; (c) is noted in the roadmap as a possible
   later task should C4 be wanted with mini-batches.
