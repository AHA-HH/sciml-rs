# CP1.1 The four solvers at the published setting

Started 2026-12-04 on `replication/cp1-1`. Roadmap: "CP1.1 The four solvers at the
published setting" (P1). Proposal: §10; §2.1, §2.2, §4, §5 (H4, H6, H7), §6, §9 (R2, R4).

## Goal
Run REF, TR-GN, LS-GN and L-BFGS once each at PETScML's Burgers setting through
`tools/petscml/burgers_fno.py` (CP0.2), to the end of their curves in Fig. 1, and report
D3's verdict, the plateau (D5) and the four axes.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"`docs/replication/results/CP1.1.md`: best and final test metric against proposal §2.2
(D3's verdict per solver), the plateau statistic, steps, oracle calls, time and memory; the
four-axis plots; on a miss, data, model and settings checked first and the gap reported."

D3 (signed off): each solver's best test metric within a factor 2 of their legend (REF
1.4e-3, L-BFGS 9.0e-5, LS-GN 4.8e-5, TR-GN 3.2e-5); a visible initial plateau for the
second-order solvers. D4: one shared initialisation (seed 42, as CP0.2). D5: plateau from
the first step with test metric ≤ 1.1 to the first below 0.5; each run capped where its
curve ends in Fig. 1 (REF 500 epochs, TR-GN and LS-GN 500 steps, L-BFGS 10⁴) or 24 h.

Also asked for this task (the orchestrator's brief, 2026-12-04): every curve against steps,
oracle calls, epochs as their figure counts them, and wall clock; what CP0.2's probe (no
plateau in 10 steps; initial test metric 1.026 against Fig. 1's about 2.5) means for H4
(epoch accounting) and H6 (initialisation).

## Read first
- `docs/replication/tasks/CP0.2.md` (the probe, its "Pending runs"), `tools/petscml/README.md`,
  `vm_burgers_probe.sh`, `burgers_fno.py`.
- The probe's runs: the main checkout's `runs/1d_burgers_petscml_driver_smoke/` (`train_cfg.json`'s `initial`).
- PETScML `a253a8bf` (cloned read-only to the scratchpad): `src/petscml/model.py`,
  `src/petscml/petsc/solver.py`, `demo/mnist.py`, `demo/deeponet_ic.py`.

**How PETScML counts an epoch** (from their source at `a253a8bf`):
- `Model.__init__`: `epochsize = floor(len(loader) / batches_per_step)` when the gradient
  is stochastic, **1 otherwise**. Full-batch TR-GN, LS-GN and L-BFGS have `epochsize` 1.
- Their demos run `max_steps = epochs * model.epochsize` and log one row per monitor call;
  the monitor is the solver's own (SNES `setMonitor`, TAO `setMonitor`), called at
  iteration 0 (the initial parameters, before any step) and after each iteration. The
  saved logs carry `esize`, and the full-batch demos (`deeponet_ic.py`) save `'esize': 1`.
  So **one epoch of TR-GN, LS-GN or L-BFGS is one solver iteration** (one SNES or TAO
  step, with its CG solve, rejected trial steps or line-search trials inside it), and
  REF's epoch is `epochsize` = 1,000 / 20 = 50 minibatch steps.
- Our driver uses the same monitors, so a row of our `steps.csv` (full batch) is their
  epoch by construction, and `metrics.csv`'s `epoch` k is the state after step k + 1
  (`replication_plots` draws it at epoch k + 1, as a log axis must). Their row 0, the
  initial state, is our `train_cfg.json`'s `initial`.
- Not settled by their code: whether Fig. 1 draws row i at x = i (row 0 dropped on the log
  axis) or at x = i + 1 (row 0 at "epoch 1"). Either way their first plotted point is
  about 2.5, and ours is 1.026 (initial) or 0.92 / 0.65 / 0.77 (after TR-GN's, LS-GN's,
  L-BFGS's first step).

## Changes
- `tools/petscml/burgers_fno.py`: after the first runs, L-BFGS without `blmvm`'s
  4,000-evaluation cap (`d9219e9`, `e798b6d`; "Pending runs"). Otherwise no code:
  `tools/petscml/vm_burgers_probe.sh` already takes `SOLVERS`, `STEPS`, `EPOCHS`
  and `SEED`: CP1.1 runs it three times with the caps of D5. Its header comment and the
  README gain one line each naming this use.
- `docs/replication/results/CP1.1.md`: the table (D3's verdict, plateau, best and final,
  steps, oracle calls, time, memory, stop reason), the initial point from `train_cfg.json`
  (CP0.4, the reader's initial point, is not merged), the four-axis plots made by
  `replication_plots` beside it (not committed, as CP0.3), and the H4 and H6 discussion.
- Conventions: none. Crate: untouched.

## Tests that prove it
No new code, so no new tests. The evidence is the runs: complete run directories with the
stop reason in the log; the table from `replication_plots` (CP0.3's tested reader and
plateau statistic); best-so-far test metrics against §2.2's legend values.

On a miss (D3), checked on the Mac before the gap is reported: data (stride 64 to s = 128,
first 1,000 / last 100, the grid channel, no normalisation, as Li's `fourier_1d.py`), model
(parameter count, layer shapes, GELU), settings (`train_cfg.json`'s applied options against
`pasc.py` and §2.1).

## Checks
- `bash -n tools/petscml/vm_burgers_probe.sh`; `ruff check` and `ruff format --check` on `tools/petscml/`; no Rust changed, so
  `/verify` has nothing to run beyond the docs (CI's `changes` filter skips the Rust jobs).
- `cargo run --release --example replication_plots -- docs/replication/results/CP1.1-table.md
  <the four run directories>` on the Mac.

## VM runs
At the author's go, GPU 0 only (`CUDA_VISIBLE_DEVICES=0`; GPU 1 runs CM1.8b), a fresh
worktree `~/sciml-rs-wt/cp1-1` on `origin/replication/cp1-1`, from `env -i` with an
explicit `PATH` and `bash -c` (not `~/sciml-gpu.sh`), in tmux, tee log
`~/sciml-rs/logs/cp1-1.log`. Seed 42. Expected from CP0.2's rates: TR-GN 500 steps
about 6 min, LS-GN 500 about 5 min, L-BFGS 10⁴ about 9 min, REF 500 epochs about 12 min;
under 45 min in all (24 h cap never near). A solver may stop sooner (line search fails,
radius at its minimum): the stop reason is in the log. Decides D3's verdicts and the
plateau. Returns: `~/sciml-rs/logs/cp1-1.log` and the four run directories.

## Constraints and risks
- Constraint 1: no Rust, no existing output touched.
- Python stays in `tools/petscml/` (GPL-3.0), outside CI.
- R4 is the expected outcome after CP0.2's probe: no plateau from our initialisation. CP1.1
  reports it with the checks above; H6's seed spread is CP2.1's and a larger projection
  scale CP2.3's, so an initialisation that reproduces Fig. 1's start is a question for the
  author here, not a run.
- Their Fig. 1 was made with PETSc 3.21; ours is 3.25.6 (CP0.1). SNES `newtontr` changed
  between them (not checked against their sources), so a TR-GN iteration's contents may differ; the iteration count is
  still their epoch.

## Pending runs
- **Done 2026-12-04** (`17ca9ba`, run by the orchestrator at the author's go; log and run
  directories in the main checkout's `runs/1d_burgers_petscml_four_solvers/`): TR-GN and LS-GN 500 steps (SNES −5,
  the cap), REF 500 epochs, all EXIT 0, no unused options. Results in
  `docs/replication/results/CP1.1.md`.
- **L-BFGS stopped at step 1,918 of 10⁴** (TAO −5, `TAO_DIVERGED_MAXFCN`). Cause: PETScML
  calls `setMaximumFunctionEvaluations(-1)`, unlimited in PETSc 3.21 and `PETSC_DETERMINE`
  (blmvm's default 4,000) in 3.25.6. Fixed in the driver (`d9219e9`: `PETSC_UNLIMITED`,
  asserted, recorded). **The L-BFGS-only rerun** (`SOLVERS=l-bfgs STEPS=10000`, log
  `~/sciml-rs/logs/cp1-1-lbfgs.log`, tmux `cp1-1`): started 2026-12-04 and stopped by the
  author before its first step (GPU 0 not to be used then). **The author, 2026-12-04:**
  CP1.1 merges (#220) with L-BFGS capped; this rerun is a small follow-up PR. **Done
  2026-12-07** (run by the orchestrator at the author's go, from `main` `44f8bb5`, the
  worktree on `origin/main` rather than this branch, which had merged): 10⁴ steps, TAO −2
  (the cap), EXIT 0, no unused options, 623 s; best test metric 7.11e-5. Log and run
  directory in the main checkout's `runs/1d_burgers_petscml_four_solvers/`; results in
  `docs/replication/results/CP1.1.md`; follow-up branch `replication/cp1-1-lbfgs`. The
  commands as planned:

  ```sh
  cd ~/sciml-rs && git fetch origin
  git worktree add --detach ~/sciml-rs-wt/cp1-1 origin/replication/cp1-1   # if not there
  tmux new -d -s cp1-1 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp1-1 && { SOLVERS=l-bfgs STEPS=10000 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp1-1-lbfgs.log"'
  ```
  Returns: the log and `runs/burgers_petscml_l-bfgs_seed42_*/`; then the worktree is
  removed.

## Open questions
1. **H6: a start like Fig. 1's.** Our runs start at test metric 1.026 (‖ŷ‖ / ‖y‖ 0.03) and
   show no plateau; Fig. 1 starts at about 2.5, a large output. Recommended: a task CP1.3
   before P2 (P2's ablations need a plateau to ablate): on the Mac, candidate
   initialisations' initial test metric by a forward pass (no PETSc), the one nearest 2.5
   chosen; then TR-GN, LS-GN and L-BFGS from it on the VM (about 1.5 h). Alternatives: fold
   it into CP2.1 (H6's seed spread); or wait for the authors' answer (D6) before any run.
   **Signed off 2026-12-04 (the author):** yes, a new task CP1.3 before P2, and before CP1.2
   (the hybrid needs a plateau to avoid); the author sends the D6 email.
2. **D3's verdict** for TR-GN and LS-GN (and L-BFGS after its rerun): the best test metric
   met (1.12× and 1.05× theirs), the plateau missed. Proposed: recorded as "accuracy
   reproduced, plateau not reproduced from our initialisation", P1 goes on (CP1.2).
   **Signed off 2026-12-04 (the author):** "accuracy reproduced; plateau not reproduced
   from our initialisation".
