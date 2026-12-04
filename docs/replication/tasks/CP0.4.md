# CP0.4 The initial point

Started 2026-12-04 on `replication/cp0-4`. Roadmap: P0, CP0.4 (split here into CP0.4a, the
reader, and CP0.4b, the trainer). Proposal: §4 (the plateau, measured from the first step),
§8 (the shared layout); §12 D5.

## Goal
`RunCurve` starts at the run's state before its first step, for both code bases, so D5's
plateau and PETScML's four axes can start at step 0.

## Acceptance (roadmap *Done when*, verbatim)
"the reader's fixture test with and without an initial point; the plateau statistic's test
for a run that starts at or below 1.1; CP0.3's table unchanged for our runs."

The author's sign-off (2026-12-04): "yes, our runs get the same point, from a pre-training
evaluation written to a new, separate file (or other additive form you propose), so every
existing file and output stays byte-identical (constraint 1; prove it with the
fno_bit_identity dumps and a metrics.csv byte comparison of a short run). RunCurve reads
train_cfg.json's 'initial' for the shared layout and our new file for our runs;
replication_plots' plateau and plots use it." Sequencing: CP0.4a now; CP0.4b's code in
`training/` only once the author says PR #217 (CM1.7c, which holds `training/`) has merged.

## Read first
`src/neural_operators/runs/{mod,curve}.rs`; `examples/predict/replication_plots.rs`;
`src/neural_operators/training/trainer.rs` (`train_components`);
`tools/petscml/burgers_fno.py` (`initial`: `train_loss`, `train_metric`, `test_metric`,
`output_norm_ratio` at the initial parameters); `tests/fno_bit_identity.rs`.

## Changes

### CP0.4a: the reader (`runs/`, `replication_plots`)
- `runs/curve.rs`: `CurvePoint::epoch` becomes `Option<usize>`, `None` for the initial
  point (steps 0, oracle calls 0, time 0), which is then `points[0]`. The plateau, best so
  far and plots then use it without code of their own. New `InitialPoint` (a Burn `Config`:
  `train_loss: Option<f64>`, eq. 6, and `test_metric: f64`, eq. 7), public.
  - Shared layout: `train_cfg.json`'s `initial` (other keys ignored), if present.
  - Our runs: `initial.json` (new constant `INITIAL_JSON` in `runs/mod.rs`), if present;
    absent in every run before CP0.4b, so their curves are unchanged.
- `runs/mod.rs`: `INITIAL_JSON`, `RunDir::save_initial(&InitialPoint)` (the writer
  CP0.4b calls) and the module docs' file list. `artifacts()` unchanged (the MLflow export
  of every run stays as is).
- `replication_plots`: the table's `epochs` counts the epochs only (so the table of runs
  without the point is unchanged). The plots stay log–log and leave the initial point
  out (signed off 2026-12-04, "Open questions" below).
- Fixtures: `tests/fixtures/replication/shared_initial/` (the `shared` fixture with
  `train_cfg.json` holding `initial`), `ours_gn_initial/` (`ours_gn` with
  `initial.json`).

### CP0.4b: the trainer (`training/trainer.rs`; after #217 merges)
- `train_components`: on a fresh run (no `resume`), before `run_loop_with` (so before the
  loop's clock: not in epoch 0's `epoch_time_s` or the time budget), `evaluate` the initial
  model on the **test** loader and write `initial.json` (`RunDir::save_initial`; a failed
  write warns, as `metrics.csv` does). Never the training loader: each `iter()` draws an
  epoch's shuffle, so touching it would change every later epoch. Test metric only: our
  `metrics.csv` loss is the MSE, not eq. 6, and eq. 6 on the train split would need the
  training loader. `training_loop` is unchanged (its callers get no file). (First written
  as a sink in `run_loop_with`'s `StepSinks`; moved here by the code review, finding F2.)
- Timing (signed off 2026-12-04, the author: "costs.json's training_time_s must keep its
  meaning, so time the pre-training evaluation outside it (record its own duration
  separately if useful, e.g. in initial.json)"): `initial.json` holds the evaluation's
  seconds (`InitialPoint::eval_time_s`, `None` in the shared layout); the examples'
  `run_costs` subtracts them from `training_time_s` on a fresh run (a resumed session
  evaluates nothing, and its checkpoint's time is the loop's); the trainer's printed total
  starts after the evaluation.
- Additive: one new file per run, no existing file's content changed.

## Tests that prove it
- CP0.4a (`runs/curve.rs`): `shared_initial` gives the initial point first (epoch `None`,
  0, 0, 0, its loss and test metric) and then `shared`'s points unchanged; `ours_gn_initial`
  likewise with loss `None`; `shared`, `ours_gn`, `ours_adam` unchanged (the existing tests,
  with `epoch: Some(k)`).
- CP0.4a (`replication_plots`): the plateau of a run whose initial point is ≤ 1.1 starts at
  step 0 (curve 1.03 (initial), 0.99, 0.98, 0.45 → closed, 3 steps, its seconds from 0);
  the table of a run without the point equals CP0.3's for the same curve (`epochs` counts
  epochs only).
- CP0.4a: CP0.3's table regenerated for CO1.3's A1 and G0 seed-42 runs and compared with
  `docs/replication/results/CP0.3.md` (byte for byte).
- CP0.4b (trainer tests): a `train_components` run on the tiny fixtures writes
  `initial.json` equal to `evaluate` on the initial model (at f32 precision: serde_json
  may read the f64 back an ulp off) with its `eval_time_s`, and its metrics, returned and in `metrics.csv`, and
  weights equal a `training_loop` run's from the same model (wall times aside); a resumed
  run writes no second point.
- CP0.4b, constraint 1: `fno_bit_identity` dumps on this branch and on `main` `cmp`-equal;
  `train_burgers` with `EPOCHS=2` on `main` and on the branch, `metrics.csv` compared byte
  for byte with the `epoch_time_s` column removed (wall time differs between any two runs,
  `main` against itself included), plus `initial.json` present only on the branch.

## Checks
`/verify` (fmt, clippy lib, examples, all targets, `cargo test`, `cargo doc`; for CP0.4b the
dump comparison against `main`). `CARGO_TARGET_DIR=~/sciml-rs-target/cp0-4`. No metal: the
change is flex-tested; CP0.4b's extra forward pass on a GPU is outside constraint 1's
flex proof (GPU autotune is timing-based and never bit-reproducible run to run).

## VM runs
None.

## Constraints and risks
Constraint 1 (proposal §1.5): CP0.4a changes no writer and no file of any existing run;
CP0.4b adds one file and one evaluation before training, which draws no random numbers and
leaves the training loader untouched. Risk: the test loader not being a plain sequential
loader (checked in CP0.4b: built without shuffle in `build_components`).

## Pending runs
None.

## Open questions
1. Linear x axes in `replication_plots` (to draw step 0), or log x without the point drawn.
   Signed off 2026-12-04 (the author): "keep log-log x axes (as Fig. 1), with the existing
   step+1 offset so step 0 can show at x = 1 on the step/epoch axes; the initial point goes
   into the plateau statistic and the table only, not as a forced linear axis." Done: the
   axes are CP0.3's (epochs completed, steps, oracle calls, time, log–log); the plots start
   at the first epoch (epochs completed 1), and the initial point is in the plateau and the
   table only.
