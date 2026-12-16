# CP2.2 The globalisation ablations (H1–H3)

Started 2026-12-08 on `replication/cp2-2`. Roadmap: "CP2.2 The globalisation ablations
(H1–H3)" (P2). Proposal: §10; §5 (H1–H3, their evidence), D4, D5.

## Goal
Log TR-GN's radius δ and reliable CG values on every step, then run the one-factor ablations
of TR-GN, LS-GN, LS-H and L-BFGS from the published setting at seed 42 and give H1–H3 their
verdicts.

## Acceptance (roadmap *Done when*, verbatim)
"the plateau statistic per ablation, the per-step evidence named in proposal §5 (boundary
hits, CG iterations and ν, step lengths), and the verdicts H1–H3, in
`docs/replication/results/CP2.2.md`. First, TR-GN's radius δ per step in `steps.csv`'s
`delta` (CP0.2 leaves it empty: petsc4py 3.25.6 has no getter for SNES `newtontr`'s radius;
CG's stop at the radius and ‖s‖ show boundary steps meanwhile), and CG's per-step values
made reliable on a TR step taken at the Cauchy point (KSP not solved). LS-H's 4-epoch stall
(CP1.4: one CG iteration under ν ≈ 0.7–0.8, the line search to α ≈ 9e-13 three times) is
H2's evidence too: its ν₀ ablation, or a note on why that direction does not descend, if the
stall matters from CP1.3's start."

The Mac part (this PR now): the logging, its tests, the ablation option and the VM queue.
The VM part (the runs, the results file) waits for the author's go ("Pending runs"); the PR
stays a draft until then.

## How δ is read (no getter): PETSc's own trial log
PETSc 3.25.6's `SNESSolve_NEWTONTR` (`src/snes/impls/tr/tr.c`, read at tag `v3.25.6`) keeps δ
in its private struct; no C or petsc4py function returns it (`SNESNewtonTRGetTolerances`
gives δ₀, δ_min, δ_max only), and petsc4py wraps neither the TR pre- nor post-check. Two
facts of that source decide the route:
- **Every trial prints δ.** Each pass of the loop, accepted or rejected, ends with
  `PetscInfo(snes, "rho=%g, delta=%g, fk=…")` (line 782) with the radius the trial was taken
  in, before the update. A Cauchy trial also prints `"CP evaluated on boundary. delta: …"`.
  A rejected trial (ρ ≤ η₁) loops again *without* calling `SNESMonitor`, so the monitor
  alone cannot see it.
- **PetscInfo flushes each message** (`src/sys/info/verboseinfo.c`: `PetscFFlush` after
  every line), and runs in the solver's thread before the monitor, so the monitor can read
  the file up to the step it closes.

So `tr-gn` runs with `-info <run dir>/petsc_info.log:snes` (SNES messages only; PETSc names
the file `petsc_info.log.0`, kept in the run directory as the trial log). At each monitor
call the driver reads the lines since the last call: the trials of the step just closed.
`delta` is the accepted (last) trial's radius, `rho` its ρ, `backtracks` the rejected trials
before it (TR's analogue of a backtrack: each shrinks δ by t₁ = 0.25). Precision: `%g`, six
significant digits, enough for δ ∈ {δ₀ · 2ᵃ · 4⁻ᵇ} capped at δ_max.

Not chosen: the step norm against the cap (‖s‖ = δ only on boundary steps; an interior CG
step bounds δ from below and a rejected trial is invisible), or replaying the update rule
(needs ρ of rejected trials, which only the log has). The step norm stays a cross-check:
on a boundary step `step_norm` equals `delta` to `%g`'s precision.

## How CG's values are made reliable
Today `snes_info` reads the KSP after the step, so a step whose accepted trial took the
Cauchy point (`use_cauchy`: τ = 1 with an objective, which PETScML sets; no `KSPSolve`)
repeats the previous solve's values, and a step with rejected trials reports the last solve,
which may be a rejected trial's. Now a KSP monitor counts the solves (petsc4py's
`KSP.setMonitor` adds to `KSPMonitorSet`'s list; `KSPSolve_CG` calls `KSPMonitor` at
iteration 0 of every solve, `cg.c` line 201). Not `KSP.setPostSolve`: SNES's
Eisenstat–Walker owns the pre- and post-solve slots (`KSPPreSolve_SNESEW`,
`KSPPostSolve_SNESEW`, `snes.c` line 5760), so a hook there would change LS-GN's forcing
term. The trial log says which trials solved; the accepted trial is the last, so when it
solved, its solve is the step's last and the KSP's getters are its values; at the Cauchy
point `cg_stop` is `cauchy` and the CG columns are empty. Check: the trials that are not
Cauchy equal the solves counted, else the run stops with the step's numbers (the source makes
them equal; a mismatch means the log was misread). LS-GN and LS-H (one solve a step, no trial log) take the same hook; their values do not
change. `cg_stop` already names the reason, so negative-curvature stops
(`CONVERGED_NEG_CURVE`, `ksp_converged_neg_curve 1` in `pasc.py`) and radius stops
(`CONVERGED_STEP_LENGTH`) are counted from it in the results.

## Changes
- `tools/petscml/burgers_fno.py`:
  - `--set KEY=VALUE` (repeatable): a PETSc option over `pasc.py`'s for the full-batch
    solvers (refused for `ref`); `train_cfg.json` records the merged options and the
    overrides; the run directory is named with them
    (`burgers_petscml_tr-gn_snes_tr_delta0-2_seed42_…`). Without `--set` nothing changes.
  - `tr_trials(lines)` (the trial log's parser), `tr_step(trials, solves, cg)` (the
    row's TR and CG values) and `TrialLog` (the `-info` file, the KSP monitor counting solves, for `tr-gn` only).
  - The run directory is made before PETSc starts (the trial log opens at
    `PetscInitialize`); `RunWriter` accepts it existing.
- `tools/petscml/vm_burgers_probe.sh`: `SET` (space-separated `KEY=VALUE`s, passed as
  `--set`).
- `tools/petscml/vm_cp2_2.sh`: the smoke and the two ablation queues (below).
- `tools/petscml/README.md`: `--set`, the trial log, the columns' TR meaning.
- `docs/replication/roadmap.md`'s layout paragraph: `delta`, `rho`, `backtracks` and
  `cg_stop = cauchy` for TR-GN (no new column, so the writer fixture is unchanged).
- `docs/replication/results/CP2.2.md` after the runs. No Rust; conventions: none.

## Tests that prove it
Against PETSc's source (the message formats of `tr.c` copied verbatim) and closed cases:
- `test_tr_trials_reads_petscs_messages`: lines in `tr.c`'s formats (a rejected KSP trial,
  a Cauchy trial, an accepted KSP trial, the KSP and "Trying again" lines between) give three
  trials with their ρ, δ and Cauchy flags; a log with no trial gives none.
- `test_tr_step_takes_the_accepted_trial`: rejected Cauchy, then accepted KSP → δ, ρ of the
  last trial, `backtracks` 1, the CG values of the one solve.
- `test_tr_step_at_the_cauchy_point_has_no_cg_values`: rejected KSP trial, accepted Cauchy →
  `cg_stop` `cauchy`, CG columns empty (not the rejected trial's).
- `test_tr_step_refuses_a_mismatch`: two KSP trials, one solve → error.
- `test_set_overrides_pascs_options`: the merge, the recorded overrides, the run name; `ref`
  with `--set` refused; no `--set` gives `pasc.py`'s options and today's name.
- The existing tests unchanged (fixture byte for byte, the default draw's hash, layout).

## Checks
pytest in a throwaway `uv` environment with the lock's versions (CPU), as CP1.3; `ruff
format --check`, `ruff check` on `tools/petscml/` (new code clean; the 18 existing findings
compared with `main`); `bash -n` on the scripts. `cargo test` only if the fixture changes
(it should not). The PETSc path (the hook, `-info`) runs only on the VM: the smoke checks it.

## VM runs
All at seed 42, `haiku` start (CP1.1's), f64, D5's caps, one factor at a time. Baselines
reused where the driver's output for them is unchanged: LS-GN and L-BFGS (CP1.1, the L-BFGS
rerun), LS-H (CP1.4). TR-GN's published setting is rerun, for δ.

| Run | Solver | `--set` | Steps | About |
| --- | --- | --- | --- | --- |
| smoke 1 | tr-gn | – | 5 | 1 min |
| smoke 2 | tr-gn | `snes_tr_delta0=1e-6` (forces Cauchy trials) | 5 | 1 min |
| smoke 3–5 | tr-gn, ls-gn, l-bfgs | each other override key once (the cap; ν₀; history and scaling together) | 5 | 3 min |
| A1 | tr-gn | – (published: δ₀ 0.2, cap 10) | 500 | 25 min |
| A2 | tr-gn | `snes_tr_delta0=2` | 500 | 25 min |
| A3 | tr-gn | `snes_tr_delta0=10` | 500 | 25 min |
| A4 | tr-gn | `snes_tr_deltaM=1000` | 500 | 25 min |
| B1 | ls-gn | `snes_ksp_ew_rtol0=0.1` | 500 | 25 min |
| B2 | ls-gn | `snes_ksp_ew_rtol0=0.01` | 500 | 25 min |
| B3 | ls-h | `snes_ksp_ew_rtol0=0.1` | 650 | 30 min |
| B4 | ls-h, `--init he` | – (published; does the stall appear from CP1.3's start?) | 650 | 30 min |
| B5 | l-bfgs | `tao_blmvm_mat_lmvm_hist_size=5` | 10⁴ | 10 min |
| B6 | l-bfgs | `tao_blmvm_mat_lmvm_scale_type=scalar` | 10⁴ | 10 min |
| B7 | l-bfgs | `tao_blmvm_mat_lmvm_scale_type=none` | 10⁴ | 10 min |

`snes_tr_deltaM` is `pasc.py`'s own key (deprecated for `deltamax` since 3.22, still read),
so the override replaces it rather than setting both. L-BFGS's initial scaling: 3.25.6's
`MATLMVMBFGS` default `decide` resolves to `diagonal` (`symbrdnrescale.c`), so `scalar`
(Shanno's) and `none` (the identity) are the two departures. Queue A about 1.7 h, queue B
about 2.3 h, on two GPUs. Decides H1 (TR's radius), H2 (LS's forcing term, LS-H's stall),
H3 (L-BFGS's memory and scaling). H3's evidence in proposal §5 also names "curvature pairs
accepted": petsc4py 3.25.6 wraps no `MatLMVMGetUpdateCount` or `MatLMVMGetRejectCount`, so
the L-BFGS rows carry α only, and H3's verdict rests on α and the plateau statistic (said in
the results; a ctypes call into libpetsc would be a follow-up if the verdict needs it).

## Constraints and risks
- Constraint 1: every existing output untouched; runs without `--set` compute the same
  values. TR-GN's rows gain `delta`, `rho`, `backtracks` and lose stale CG values on Cauchy
  steps (a fix: CP1.1's TR-GN rows may hold stale CG values on such steps, noted in the
  results). LS rows are unchanged. No Rust; the fixture unchanged.
- The TR's trial log is PETSc's informational output: its wording is 3.25.6's, which the
  lock pins; a PETSc upgrade must recheck the parser (the test names the source lines).
- CP2.1 (#231) edits `burgers_fno.py`, its tests, the probe script and the fixture: merge
  `origin/main` after it lands, both sides kept (its columns, this task's values).
- Plateaus: from CP1.1's start none of these solvers plateaus (D5: 1–4 steps), so an
  ablation can show a plateau appearing, not one disappearing; H1–H3's verdicts say which.

## Pending runs
None. The queues ran 2026-12-08 after CP2.1's (queue a GPU 0, queue b GPU 1, `e325e16`):
all 11 EXIT 0 to their caps; files in the main checkout's `runs/1d_burgers_petscml_globalisation_ablations/`, the VM worktree
removed. Results `docs/replication/results/CP2.2.md`. The smoke and the commands as run:

**Smoke done 2026-12-08** (the orchestrator, at the author's go; `e325e16`, GPU 0): EXIT 0
five times; smoke 1 `delta` 0.2 on row 0, `petsc_info.log.0` present; smoke 2 `cauchy` rows
with `delta` = `step_norm` (1e-6 against 1.0000000000018e-6, 2e-6 against
1.9999999999995e-6). `-options_left`: none unused in smokes 1, 3, 4, 5; smoke 2 left
`pc_lmvm_mat_lmvm_hist_size`, as the source says it must: `PCSetFromOptions_LMVM` defers the
matrix's options to `PCSetUp_LMVM` (`lmvmpc.c` lines 264, 239), which runs at the first KSP
setup, and every step of smoke 2 took the Cauchy point. The queues wait for CP2.1's to end
(queue b on GPU 1 after `cp2-1-he`, queue a on GPU 0 after `cp2-1-haiku`), so CP2.1's timings
stay clean.

At the author's go (run by the orchestrator; never from this session). Python only, no cargo
on the VM. One worktree; the smoke first, then the two queues in tmux:

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp2-2 origin/replication/cp2-2
# (1) smoke, about 5 min: the trial log, the CG hook and every override key on real PETSc
env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-2 && bash tools/petscml/vm_cp2_2.sh smoke ~/sciml-rs/datasets/burgers_data_R10.mat runs-smoke 2>&1 | tee ~/sciml-rs/logs/cp2-2-smoke.log"
# (2) the queues, about 1.7 h and 2.3 h
tmux new -d -s cp2-2-a 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-2 && bash tools/petscml/vm_cp2_2.sh a ~/sciml-rs/datasets/burgers_data_R10.mat runs 2>&1 | tee ~/sciml-rs/logs/cp2-2-a.log"'
tmux new -d -s cp2-2-b 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=1 bash -c "cd ~/sciml-rs-wt/cp2-2 && bash tools/petscml/vm_cp2_2.sh b ~/sciml-rs/datasets/burgers_data_R10.mat runs 2>&1 | tee ~/sciml-rs/logs/cp2-2-b.log"'
```

Check the smoke before the queues: `EXIT 0` five times and, after each run, PETSc's
`-options_left` report with no unused option (an ignored key would waste a queue run); smoke 1's `steps.csv` has `delta` 0.2 on
its first row and a `petsc_info.log.0`; smoke 2's has `cg_stop` `cauchy` on at least one row
with `delta` equal to `step_norm` there to `%g`'s precision (relative 1e-5). Returns: the three logs and the run directories
(`runs-smoke/` and `runs/burgers_petscml_*_seed42_*/`), copied to `~/sciml-rs/runs/vm-cp2-2/`
before the worktree is removed (`runs-smoke/` is not git-ignored). On the Mac:
`replication_plots` over the eleven runs and the four baselines (the plateau per run, D5),
and the per-step evidence from `steps.csv` (δ and boundary steps, rejected trials, CG
iterations and stops, ν, α, step lengths) into `docs/replication/results/CP2.2.md`.

## Review notes
Plan review PASS (HEAD `f1071ac`); its advisories: the monitor on LS runs (fixed by
`TrialLog`, TR-GN only), the source line cited for "Trying again" (805, fixed), the smoke's
δ = ‖s‖ check at `%g`'s precision (fixed above), H3's pairs (above), overrides recorded as
strings beside `pasc.py`'s numbers (PETSc reads both alike; left). Code quality APPROVE with
findings 1–3 and 5–8 fixed (`TrialLog`, `--set` parsed once by `petsc_option`, the writer no
longer makes the directory, `read -ra`, one usage line, `cauchy` documented as "no KSP
solve"); finding 4 (the parser in its own module) left.

## Open questions
None for the plan. (LS-H's ν₀ point: B3 is the ablation; B4 tells whether the stall matters
from CP1.3's start, the roadmap's condition, so both run.)
