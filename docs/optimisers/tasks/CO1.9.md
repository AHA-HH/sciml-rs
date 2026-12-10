# CO1.9 The examples' common, second pass

Started 2026-12-10 on `optimisers/co1-9`. Roadmap: CO1.9 (from CO1.7's code-quality review,
`docs/code-quality/thermo-nuclear-review-2026-12-10-optimisers-co1-7.md`, git-ignored).
Proposal: §2 (constraint 1). Scope widened by the author (2026-12-10): CO2.5's
"`Literals::lbfgs` a named struct" (its item 6) moves here; CO2.5's PR amends the roadmap.

## Goal
`examples/train/common` with one way to hand a run's configs over, `costs.json` built in one
place, split by concern, and `train_poisson`'s one-device check settled.

## Acceptance (roadmap *Done when*, verbatim)
"the four items; constraint 1 shown as CO1.7 did." Items: (1) F1 `new_run`, `create_run` and
`reopen` hand the configs over as a struct, not 4- and 5-tuples repacked into `Session`;
(2) F2 `Measured` retired: `run_costs` split into the passes and the initial evaluation's
time, `RunCosts` built once in `train_and_save`; (3) F5 `common.rs` split into
`common/{mod,config,run}.rs`, after (1) and (2); (4) F3, the author's call on
`train_poisson`'s one-device assert. Plus (5) `Literals::lbfgs` a named struct.

## Read first
`examples/train/common.rs`; the five training examples; `training/config.rs`
(`validate`, `one_device_only`); `training/data_parallel.rs` (`replicas`).

## Changes
- (1) `create_run` and `reopen` each return a whole `Session` (each reads the commit first,
  before any data loads, CO0.4); `session` picks one; the examples' `new_run` return a
  `Session`. No tuples.
- (2) `run_costs` and `Measured` replaced by `passes` (steps, forward, backward) and
  `initial_eval_time_s`; `train_and_save` builds the one `RunCosts`.
- (3) `common/mod.rs` (module docs, `env_var`, re-exports), `common/config.rs` (literals,
  `Arm`, `training_config` and its helpers, `incremental`), `common/run.rs` (`create_run`,
  `Session`, `session`, `reopen`, `Data`, `train_and_save`, the costs).
- (4) The author's rule: delete the assert if `TrainingConfig::validate` (in `create_run`)
  calls `one_device_only` before the data loads; else keep it, derived from `Arm`. It does
  not (`one_device_only` runs only in `replicas` and `build_components`, after the data
  loads), so the assert stays; Q1 below on its body.
- (5) `Literals::lbfgs: Option<LbfgsLiterals>` (`arm`, `batch_size`).
- No `src/` change. Conventions: none.

## Tests that prove it
Examples carry no tests. Constraint 1 as CO1.7: against `origin/main` (`32cc477`) in a second
worktree, debug builds, `datasets/` linked: every example and every `OPTIMIZER` it takes
(and unset, presets, subsets, mixed precision, incremental), the three configs byte for byte
and the run name equal but for the stamp; refusals identical; one short Burgers or Poisson
run (`EPOCHS=1`) `costs.json` equal but times and commit, and a resume. `fno_bit_identity`:
not run, as no `src/` or `tests/` file changes and the examples are not linked into it.

Done 2026-12-10: 42 cells against `32cc477` (30 with configs byte for byte and names equal,
12 refusals equal; none of them the two-device refusal, which needs cuda), every example and every `OPTIMIZER` it takes, seeds, presets, subsets,
the `GN_*`, `LBFGS_*`, `SOAP_*` variables, mixed precision, incremental, `PROBLEM=laplace`.
Burgers `EPOCHS=1` (release, flex): `costs.json` equal but times and commit, `metrics.csv`'s
values equal; a resume (weights deleted first: both checkouts refuse to resume a finished
run whose weights exist, `main`'s behaviour) gives `costs.json` equal, `resumes` 1. The
two-device refusal cannot run on the Mac (`TRAIN_DEVICES` needs cuda): compiled only.

The second-order arms (option A, the author, 2026-12-10, after full-N L-BFGS runs on both
checkouts at once took about 14 GB): one `train_poisson` at a time, release, flex, base
then branch per arm, `EPOCHS=1 target/release/examples/train_poisson 0 65 64 42 50 0`
(N = 50, subset seed 0) with `OPTIMIZER=lbfgs LBFGS_MAX_ITER=4`, `OPTIMIZER=gauss-newton
GN_CG_MAX_ITERS=5` and `OPTIMIZER=soap`, the run scripts' variables cleared
(`train_vars.sh`). Each run 5–19 s, peak 0.44–0.95 GB. The three configs, `normalizers`,
`plots.png` byte for byte equal; `costs.json` equal but times and commit; `metrics.csv`,
`initial.json`, `lbfgs_steps.csv`, `gn_steps.csv` equal but their time columns.
`model_weights.bpk` differs only in its header (about 240 of its first 2,408 bytes) and the
checkpoints differ: `main` against itself (SOAP, run twice) shows the same header difference and its
checkpoints differ from each other too, so not this change; Burn's random `ParamId`s are the likely
cause (not checked). The run directories were deleted afterwards.

## Checks
`/verify` (fmt, clippy lib/examples/all targets/`mlflow`/`datagen`, `cargo test`, `cargo
doc`). Metal: not backend-sensitive.

## VM runs
None.

## Constraints and risks
Constraint 1: configs, names and `costs.json` unchanged. Runs beside CO2.5 (`training/`) and
CM1.9b2 (`models/fno/`, `layers/`): no file shared.

## Pending runs
None.

## Item 6 (added by CO2.5's merge, 2026-12-10)
CO2.5's PR gave this task item (6): `common` on `StepFilePasses::with_metrics_forwards`,
then `runs::GnPasses` and `training::gn::training_passes` deleted. Done in `run.rs`: the
two calls of `training_passes` replaced by `with_metrics_forwards`, which `training_passes`
only forwarded to, so the counts are unchanged by construction. The two deletions are in
`src/`: Q2, answered yes; both aliases deleted (and `gn.rs`'s import of `StepFilePasses`).

## Open questions
- Q2 (to the orchestrator, 2026-12-10): delete the aliases `runs::GnPasses` and
  `training::gn::training_passes` (`src/`, a few lines each, no user left after item 6),
  as item 6 asks, or leave them for a later task? Answered 2026-12-10 (the orchestrator, for
  the author): delete them, as the change stays small. Done.
- Q1 (to the orchestrator, 2026-12-10): item (4)'s body. "Derived from `Arm`" cannot see
  incremental training (nor mixed precision, the squared loss). (a) recommended: the
  library's own `one_device_only()`, checked before the data loads; (b) `Arm` plus
  `incremental`. Answered 2026-12-10 (the author, through the orchestrator): (a). The
  "derived from `Arm`" variant was dropped because `Arm` does not cover incremental
  training, mixed precision or the squared loss. The one intended difference from `main`:
  the refusal reads the library's reason and ": unset TRAIN_DEVICES", and squared-loss and
  mixed-precision runs with `TRAIN_DEVICES` are refused before the data loads, not after
  (cuda only; not run on the Mac).
