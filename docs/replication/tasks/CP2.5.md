# CP2.5 The zero-output start (H7 by construction)

Started 2026-12-08 on `replication/cp2-5`. Roadmap: "CP2.5 The zero-output start (H7; added
2026-12-08, the author, D11)". Proposal: §5 (H7's row: "start from a larger projection
scale"; REF's noise and momentum should pass through), §4 (D5's plateau statistic).

## Goal
Put the network on H7's saddle on purpose, ŷ ≈ 0 through a small projection (`fc2`'s
weights and bias times c), and see whether TR-GN, LS-GN and L-BFGS stall there while REF
passes.

## Acceptance (roadmap *Done when*, verbatim)
"the plateau statistic (D5) per (solver, c), the level it sits at, and the per-step norms
through it, in `docs/replication/results/CP2.5.md`, with H7's evidence for CP2.3: a plateau
at a test metric near 1 that REF passes and the second-order solvers do not supports H7;
none at any c weakens it."

This PR's Mac part: the flag and its tests, the queue. The results file follows the VM runs
on this branch (the PR stays a draft until then).

## Read first
- `docs/replication/results/CP2.1.md`: the baseline. The `haiku` start is already at
  ‖ŷ‖ / ‖y‖ 0.03–0.09 with ‖fc2‖ at its drawn size 0.81–0.94; plateaus 2–5 steps; A100
  reruns repeat only the first few steps bit for bit.
- `docs/replication/results/CP2.2.md`: H1–H3 ruled out; LS-H's stall is a line-search
  failure after a negative-curvature first step.
- `tools/petscml/burgers_fno.py` (`init_params`, `run_name`, `main`'s config),
  `vm_burgers_probe.sh`, `vm_cp2_2.sh`.

## Changes
- `burgers_fno.py`: `--fc2-scale c` (float > 0, default 1; c = 0 refused, it zeroes every
  inner gradient). `init_params(seed, init, fc2_scale=1.0)` multiplies `fc2`'s kernel and
  bias by c after the draw, every other leaf untouched; at c = 1 nothing is multiplied, so
  the draw, its `init_sha256` and the `model.init` text are the old ones. At c ≠ 1 the text
  gains `; fc2 kernel and bias x <c> (CP2.5)` and the run name the tag `fc2-<c>`
  (`%g`, so `fc2-0.001`). Any solver, REF included.
- `vm_burgers_probe.sh`: `FC2_SCALE` (default 1) passed as `--fc2-scale`.
- `vm_cp2_5.sh`: the queues (below), as `vm_cp2_2.sh`.
- No Rust, no conventions, no dependency.

## Tests that prove it
In `test_burgers_fno.py`:
- `test_the_default_initialisation_is_unchanged` extended: `--fc2-scale` defaults to 1, and
  `init_params(42, 'haiku', 1.0)` hashes to the recorded draw (constraint 1).
- `test_fc2_scale_scales_only_fc2`: at c = 1e-3, `fc2`'s kernel and bias equal c times the
  default's, bit for bit; every other leaf equal to the default's bit for bit; `he` too.
- `test_fc2_scale_shrinks_the_output`: the forward pass at c = 1e-3 equals c times the
  default's (fc2 is linear and last), to 1e-12 relative.
- `test_fc2_scale_name_and_refusals`: the run name tag, none at 1; c ≤ 0 refused by the parser.

## Checks
pytest in the throwaway CPU environment of CP1.3's plan (the lock's versions), with
`CARGO_TARGET_DIR=~/sciml-rs-target/cp2-5` for the `replication_plots` test; `ruff format
--check`, `ruff check` (no new findings against `main`); `bash -n` on both scripts and a
dry run of the queue on a fake interpreter. No Rust changes, so no cargo checks beyond that
test.

## VM runs
Seed 42, f64, CP1.1's caps (TR-GN, LS-GN 500 steps, L-BFGS 10⁴, REF 500 epochs), at
c ∈ {1e-1, 1e-2, 1e-3, 1e-4}: 16 runs. About 1 h per c (CP2.1's 1,200 + 1,070 + 640 s and
CP1.1's REF 780 s), so two queues of about 2 h, one per GPU. A smoke first (each solver
5 steps at c = 1e-4, a few minutes). Then a second step after reading queue a and b: seeds
43–44 at the c whose plateau is longest (all four solvers, about 2 h), only if any plateaus
longer than CP2.1's baseline. Decides H7's evidence for CP2.3.

Python only on the VM: no cargo build there (the plots are made on the Mac), so no login
PATH for `ld.lld` is needed.

## Constraints and risks
- Constraint 1: at c = 1 the driver's draw, hash, description, run name and command line
  are the old ones (the test above); nothing in the crate changes.
- At small c the first steps are where A100 nondeterminism is smallest (CP2.1), so the
  plateau statistic is repeatable; the best test metrics carry about ±10 % noise.
- SNES's relative ‖F‖ stop (`snes_rtol` 1e-10) is relative to the first gradient, which is
  about c times smaller at small c: GN runs may stop early (as `he`'s did, CP2.1). Read
  the stop reason before comparing best metrics.

## Pending runs
At the author's go, by the orchestrator (never from this session). One worktree;
`env -i` as CP2.1 and CP2.2, not `~/sciml-gpu.sh`:

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp2-5 origin/replication/cp2-5
# smoke, about 5 min, GPU 0; check every "EXIT 0", "ALL DONE (status 0)", no unused PETSc option
env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-5 && bash tools/petscml/vm_cp2_5.sh smoke ~/sciml-rs/datasets/burgers_data_R10.mat runs-smoke 2>&1 | tee ~/sciml-rs/logs/cp2-5-smoke.log"
# then the two queues, about 2 h each
tmux new -d -s cp2-5-a 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-5 && bash tools/petscml/vm_cp2_5.sh a ~/sciml-rs/datasets/burgers_data_R10.mat runs 2>&1 | tee ~/sciml-rs/logs/cp2-5-a.log"'
tmux new -d -s cp2-5-b 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=1 bash -c "cd ~/sciml-rs-wt/cp2-5 && bash tools/petscml/vm_cp2_5.sh b ~/sciml-rs/datasets/burgers_data_R10.mat runs 2>&1 | tee ~/sciml-rs/logs/cp2-5-b.log"'
# second step, only if a c plateaus longer than CP2.1's baseline: seeds 43, 44 at that c
tmux new -d -s cp2-5-seeds 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp2-5 && bash tools/petscml/vm_cp2_5.sh seeds ~/sciml-rs/datasets/burgers_data_R10.mat runs <c> 2>&1 | tee ~/sciml-rs/logs/cp2-5-seeds.log"'
```

**Ran 2026-12-08** at the author's go, by the orchestrator, as above: the smoke, then
queues a (GPU 0) and b (GPU 1), all `ALL DONE (status 0)`, every call `EXIT 0`, no unused
PETSc option; every run at its cap. The worktree is removed; the runs are in the main
checkout's `runs/1d_burgers_petscml_zero_output_start/`; results in `docs/replication/results/CP2.5.md`. The seeds step
was not taken: TR-GN's 4 steps at c ≤ 1e-2 against 3 is its first radius-limited Cauchy
step, deterministic and seed-independent, not a stall (reasons in the results). The
author accepted this 2026-12-09 (sign-off question 1): the seeds step is not run. As planned:

Returns: the logs and the 16 (then 8 more) run directories
`runs/burgers_petscml_{tr-gn,ls-gn,l-bfgs,ref}_fc2-<c>_seed42_*/`, copied to the main
checkout's `runs/1d_burgers_petscml_zero_output_start/`; then the worktree is removed. Check first: every log ends
`ALL DONE (status 0)`; each run's `initial.fc2_weight_norm` is c times 0.875 (seed 42's)
and `initial.output_norm_ratio` about c times 0.030. Then on the Mac, `replication_plots`
over the runs (plateau per run, D5) and the per-step `test_metric`, `output_norm_ratio`,
`fc1_weight_norm`, `fc2_weight_norm` through each plateau from `steps.csv`, beside CP2.1's
seed-42 `haiku` runs (c = 1) and CP1.1's REF.

## Review notes
- Plan review PASS. Advisories: the probe now always passes `--fc2-scale` (1 by default; the
  Python command line is not recorded and PETSc's options are unchanged); c reaches
  `train_cfg.json` only through `model.init` and the run name, so read c from those (or
  check `initial.fc2_weight_norm`).
- Code quality APPROVE with findings, no blockers. F1 fixed (L-BFGS's cap an explicit
  argument of `vm_cp2_5.sh`'s `run`, not derived from the GN steps); F3 fixed
  (`positive_float` raises directly). Left: F2 (the `fc2_scale == 1` test in three places,
  each needed for the unchanged default; fold `(init, fc2_scale)` into one value if a second
  start setting comes), F4 (`seeds <c>` does not check c; a bad c fails in seconds).

## Open questions
None for the plan.
