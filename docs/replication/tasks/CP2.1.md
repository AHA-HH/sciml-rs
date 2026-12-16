# CP2.1 Seeds and the zero-output level

Started 2026-12-07 on `replication/cp2-1`. Roadmap: "CP2.1 Seeds and the zero-output
level" (P2). Proposal: §10; §2.2, §5 (H6, H7), §6, D4, D5.

## Goal
Run TR-GN, LS-GN and L-BFGS at the published setting at seeds 42–44 (D4), logging per step
‖ŷ‖ / ‖y‖ and the projection layer's weight norms, and report the plateau's spread across
seeds (H6) and whether any plateau sits near ‖ŷ‖ / ‖y‖ = 0 (H7).

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"the plateau's spread across seeds (H6's initialisation part) and whether every plateau sits
at ‖ŷ‖ / ‖y‖ near 0 (H7's evidence), in `docs/replication/results/CP2.1.md`. LS-H (CP1.4)
joins the seeds if CP1.4, done by the time CP2.1 runs, shows a plateau."

Proposal §5, H7's evidence: "‖ŷ‖ / ‖y‖ near 0 through the plateau; the smallest Ritz values
and the projection layer's weight norm small" (the Ritz values are CP2.3's). H6: "the
plateau's length across seeds".

The Mac part (this PR now): the logging, its tests, the queue. The VM part (the runs, the
results file) waits for the author's go ("Pending runs"); the PR stays a draft until then.

## Read first
- `docs/replication/results/CP1.1.md`, `CP1.3.md` (seed 42 from both starts: no plateau).
- `tools/petscml/burgers_fno.py` (`Monitor`, `evaluate`, `STEPS_COLUMNS`),
  `test_burgers_fno.py` (the writer fixture), `vm_burgers_probe.sh`.

## Decision: which initialisation (asked of me in the task)
**Both, `haiku` (D9's default) and `--init he` (CP1.3), at seeds 42–44 each.** Reasons:
- They test different hypotheses. `haiku` starts at the zero predictor's level (‖ŷ‖ / ‖y‖
  0.03 at seed 42): H7's saddle is where the run *starts*, so a plateau there across seeds
  is direct H7 evidence, and its absence across three seeds weighs against H7. `he` starts
  large like Fig. 1 (2.97 at seed 42) but its initial metric spreads 1.35–4.48 over seeds
  42–51 (CP1.3's survey), so seeds 43–44 are the cheapest new look at H6's "large start"
  path, including the "shrink to zero, then stall" route CP1.3 never saw.
- The cost is small: about 1 h per (init, seed) for the three solvers (CP1.1's and CP1.3's
  rates), so about 3 h per initialisation, the two on two GPUs in parallel.
- Seed 42 is rerun from both starts, not reused: CP1.1's and CP1.3's runs lack the
  projection norms, and the rerun shows whether the VM's runs repeat (reported, not
  asserted: GPU reductions need not be deterministic).

LS-H (CP1.4) does not join: CP1.4's run showed no plateau (6 steps against Fig. 1's 40–50;
`docs/replication/results/CP1.4.md`, #225).

## Changes
- `tools/petscml/burgers_fno.py`: `evaluate` adds `fc1_weight_norm` and `fc2_weight_norm`
  (Frobenius norms of the projection's two kernels, Q = fc2 ∘ GELU ∘ fc1); `Monitor` copies
  them into the step row with `test_metric` and `output_norm_ratio` at each epoch's end
  (every step for the full-batch solvers); `STEPS_COLUMNS` gains the two columns (a layout
  addition, recorded in the roadmap's layout paragraph). They also land in
  `train_cfg.json`'s `initial`. Nothing else changes in a run.
- `tools/petscml/vm_burgers_probe.sh`: `SEEDS` (default `$SEED`, default 42) loops the
  solvers over seeds; one seed is today's behaviour.
- `tests/fixtures/replication/writer/` regenerated (the roadmap's rule for a layout change;
  outside the two folders, but required: pytest compares it byte for byte). The Rust reader
  reads by column name, so `reads_the_writers_fixture` is unchanged and still passes.
- `tools/petscml/README.md`: the columns and `SEEDS`.
- `docs/replication/results/CP2.1.md` after the runs. No Rust; conventions: none.

## Tests that prove it
- `test_projection_norms`: on `init_params(42)`, `evaluate`'s helper returns
  `‖fc1/kernel‖_F`, `‖fc2/kernel‖_F` equal to NumPy's on the same arrays.
- `test_run_writer_columns_and_rows` (existing, extended): the step rows of a full-batch
  fake run carry the two norms from `evaluate`.
- `test_writer_fixture_is_current` with the regenerated fixture; `cargo test`'s
  `reads_the_writers_fixture` on it unchanged.
- The existing tests (default draw's hash, `he`, layout, parameter count) unchanged.

## Checks
pytest in the throwaway environment of CP1.3's plan (the lock's versions, CPU); `ruff check`,
`ruff format --check` on `tools/petscml/`; `bash -n`; `cargo test
neural_operators::runs::curve` for the fixture (with `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-1`);
a one-step-per-solver run is the VM's (PETSc is not on the Mac).

## VM runs
Two queues, one per initialisation, each TR-GN and LS-GN at 500 steps then L-BFGS at 10⁴,
seeds 42, 43, 44, f64, CP1.1's caps (D5). About 3 h each (CP1.3's `he` runs stopped earlier
by SNES's relative ‖F‖ stop, so less). Decides H6's seed part and H7's evidence. Commands
under "Pending runs"; run by the orchestrator at the author's go.

## Constraints and risks
- Constraint 1: existing outputs untouched; a new run's existing columns compute the same
  values (the norms are read from the parameters, after the solver's step). The default
  command line is unchanged (`SEEDS` unset = one seed).
- Python stays in `tools/petscml/`; `pixi.toml`, `pixi.lock` untouched.
- `he` runs may again stop at SNES reason 3 (relative gradient stop) before the cap: that is
  the published setting's `snes_rtol`, kept; reported per run.
- If the two queues share the host CPU with other work, seconds may be perturbed
  (as CP1.3); steps and oracle calls are not.

## Pending runs
At the author's go (run by the orchestrator; never from this session). One worktree, two
tmux sessions; `env -i` as CP1.1 and CP1.3, not `~/sciml-gpu.sh`:

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp2-1 origin/replication/cp2-1
tmux new -d -s cp2-1-haiku 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-1 && { INIT=haiku SEEDS=\"42 43 44\" SOLVERS=\"tr-gn ls-gn\" STEPS=500 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; INIT=haiku SEEDS=\"42 43 44\" SOLVERS=l-bfgs STEPS=10000 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp2-1-haiku.log"'
tmux new -d -s cp2-1-he 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=1 bash -c "cd ~/sciml-rs-wt/cp2-1 && { INIT=he SEEDS=\"42 43 44\" SOLVERS=\"tr-gn ls-gn\" STEPS=500 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; INIT=he SEEDS=\"42 43 44\" SOLVERS=l-bfgs STEPS=10000 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp2-1-he.log"'
```

**Ran 2026-12-08** at the author's go, by the orchestrator, as above (GPU 0 `haiku`, GPU 1
`he`); both queues `ALL DONE`, every call `EXIT 0`; the network dropped 13:15–15:15, the VM
and the runs did not. Seed 42's `initial` 1.0258 and 2.9735 as expected. The worktree is
removed; results in `docs/replication/results/CP2.1.md`. As planned:

Returns: the two logs and 18 run directories
`runs/burgers_petscml_{tr-gn,ls-gn,l-bfgs}{,_he}_seed{42,43,44}_*/` (copied to the main
checkout's `runs/1d_burgers_petscml_seeds/`); then the worktree is removed. Check first: every log ends
`ALL DONE` with `EXIT 0` per call; seed 42's `initial.test_metric` is 1.026 (`haiku`) and
2.9735 (`he`). Then on the Mac, `replication_plots` over the 18 runs (plateau per run, D5),
and the per-step `output_norm_ratio`, `fc1_weight_norm`, `fc2_weight_norm` through each
plateau from `steps.csv`.

## Review notes
- The results must confirm that `train_cfg.json`'s `initial` carries `fc1_weight_norm` and
  `fc2_weight_norm` (right by reading `main()`; no Mac test, it needs PETSc).
- Three seeds per start: a "no plateau" across them is weak evidence against H6 and H7;
  say so in the results.

## Open questions
None for the plan.
