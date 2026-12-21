# CM2.2e The UNO's benchmark run

Started 2026-12-19 on `operators/cm2-2e`. Roadmap: "CM2.2e The UNO's benchmark run (proposal
§6.4)". Proposal: §10; §1.4, §2, §6.4, §9. The author's go, 2026-12-19.

## Goal

Train main's UNO (`MODEL=uno`, CM2.2d's preset) and the FNO on 2D Poisson at the Phase 5
baseline, one after the other on one A100 at this commit, and report both models' five errors,
parameters and seconds per epoch.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the report gives both models' five errors, parameters and seconds per epoch."
- Proposal §6.4: "one benchmark run; its feature-matrix row".

## Read first

- `examples/train/poisson.rs` (`MODEL=uno`, the `UNO_*` literals), `examples/predict/poisson.rs`.
- `docs/poisson2d/phase5/results.md` (the baseline: n = 129, s = 64, p = 0, seeds 42–46).
- `tasks/CM2.2d.md`, `tasks/CM2.2f.md` (the resize matrices rebuilt per call: this run measures
  their cost).

## Changes

- No library or example change (the author, 2026-12-19: if one turns out needed, stop and ask).
- `docs/operators/cm2_2e_runs.sh`: the VM script.
- `docs/operators/results/cm2-2e.md`: the report. `poisson_matrix` reads only FNO configs, so the
  report's tables are taken from each run's `errors.json`, `costs.json` and `metrics.csv`, and
  checked against those files by an independent agent.
- Roadmap tick, progress entry, feature matrix's UNO row (the benchmark).

## The runs

- **Data, epochs, seed:** the Phase 5 baseline, `train_poisson -- 0 129 64 42`: stage 129
  (K = 64), learning grid s = 64, no cell padding (the UNO takes none), N = 1,000 / 200, seed 42,
  500 epochs, Adam and the cosine, batch 20. One seed per model: the roadmap's "seed".
- **The FNO is rerun on the VM at this commit (decision of this plan), not quoted from Phase 5.**
  Phase 5 ran on the Burn fork before #119 (upstream 0.23.0-pre.2, TF32 off), so its 1.7 s/epoch
  is another code base's; the same GPU, build and commit make the two models' seconds per epoch
  comparable. Phase 5's seed-42 run (error 4 mean 1.095e-2, 1.7 s/epoch) is quoted beside it as a
  check, not as the comparison.
- Seconds per epoch: the median of `metrics.csv`'s `epoch_time_s` over the epochs after the first
  (Phase 5's definition); parameters from `costs.json`; errors 2–5 from `predict_poisson`'s
  `errors.json` (error 1 is the solver's, quoted).

## Tests that prove it

None new: no code changes. The runs are the evidence; `predict_poisson`'s cross-checks
(`cross_checks_passed`) must hold for both.

## Checks

`/verify` (a docs-and-script change: the CI's `changes` job skips; `bash -n` on the script).

## VM runs

`docs/operators/cm2_2e_runs.sh` on GPU 0 (CP4.4b holds GPU 1), cuda build. It makes the worktree
`~/sciml-rs-wt/cm2-2e` at `origin/operators/cm2-2e` (detached), `CARGO_TARGET_DIR`
`~/sciml-rs-target/cm2-2e`, links `~/sciml-rs/datasets/poisson`, refuses a GPU with ≥ 1000 MiB in
use, trains the FNO then the UNO, scores each with `predict_poisson`, and leaves both under the
worktree's `runs/2d_poisson_uno_benchmark/`. Expected: build about 10 min, FNO about 15 min, UNO
30–60 min (estimate; its resizes rebuild their matrices each call). It decides nothing beyond the
report's numbers.

## Constraints and risks

- Constraint 1: no code changes, so every FNO output is unchanged.
- Risk: the UNO's epoch is slower than the estimate (host-built resize matrices); the run then
  measures it, and caching them is a follow-up (CM2.2f's note).
- One seed per model: the report gives Phase 5's spread over seeds 42–46 (error 4 1.041e-2 to
  1.127e-2) for scale.

## Pending runs

None. `cm2_2e_runs.sh` ran on the VM, GPU 0, from 2026-12-19 13:22 (tmux `cm2-2e`, log
`~/sciml-rs/logs/cm2-2e.log`); both runs, the predict logs and the log were copied to the Mac's
`runs/2d_poisson_uno_benchmark/` without `checkpoint.bin` (checksums matched). Report
`docs/operators/results/cm2-2e.md`.

## Open questions

None.
