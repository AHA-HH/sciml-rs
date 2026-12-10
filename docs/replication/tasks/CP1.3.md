# CP1.3 A start like Fig. 1's (H6)

Started 2026-12-04 on `replication/cp1-3`. Roadmap: "CP1.3 A start like Fig. 1's (H6; added
on CP1.1's PR, the author, 2026-12-04; runs before CP1.2 and before P2)" (P1). Proposal:
§10; §2.1, §2.2, §5 (H6, H7), §6.

## Goal
Find, by forward passes alone, an initialisation whose initial test metric is near Fig. 1's
first value (about 2.5), offer it in `burgers_fno.py` as an option (the default unchanged),
and plan TR-GN, LS-GN and L-BFGS from it on the VM at CP1.1's caps.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"`docs/replication/results/CP1.3.md`: the survey table, the chosen draw, and per solver the
plateau statistic, best and final test metric and the four axes beside CP1.1's; whether the
plateau appears (H6) and at which ‖ŷ‖ / ‖y‖ (H7)."

The Mac part (this PR now): the survey table and the chosen draw. The VM part (per solver
rows, plots, H6 and H7) waits for the author's go ("Pending runs"); the PR stays a draft
until it is in.

## Read first
- `docs/replication/results/CP1.1.md` (initial test metric 1.026, ‖ŷ‖ / ‖y‖ 0.030; no
  plateau), `docs/replication/tasks/CP1.1.md` (the run commands, the caps).
- `tools/petscml/burgers_fno.py` (the model and its Haiku initialisers, D9),
  `test_burgers_fno.py`, `vm_burgers_probe.sh`, `README.md`.

## Changes
- `tools/petscml/burgers_fno.py`: `FNO1d` and `SpectralConv1d` take their initialisers as
  fields (defaults: today's Haiku ones, so the default draw is bit for bit the same);
  `INITS` / `INIT_DESCRIPTIONS` name the options, `haiku` (default) and the survey's choice;
  `init_params(seed, init='haiku')`; CLI `--init`; a non-default initialisation is named in
  the run directory and described in `train_cfg.json`'s `model.init`. Nothing else (CP1.4
  edits the solver side of this file in parallel).
- `tools/petscml/vm_burgers_probe.sh`: `INIT` (default `haiku`) passed as `--init`.
- `tools/petscml/init_survey.py` (new): the survey, no PETSc: the candidates' test metric
  and ‖ŷ‖ / ‖y‖ at seed 42 (D4) and over seeds 42–51, as a Markdown table, and the one
  nearest 2.5 at seed 42 by |log ratio|.
- `tools/petscml/README.md`: `--init` and the survey.
- `docs/replication/results/CP1.3.md`: the survey table, the environment, the choice; the
  VM rows when they come.
- The model code already imports without PETSc (only `main` imports PETScML), so no
  factoring out was needed. Conventions: none. Crate: untouched.

## Tests that prove it
In `test_burgers_fno.py` (run in the throwaway environment below):
- `test_the_default_initialisation_is_unchanged`: `--init` defaults to `haiku`;
  `init_params(42)` and `init_params(42, 'haiku')` hash to the pre-CP1.3 draw of the same
  JAX backend (GPU: CP0.2's and CP1.1's recorded `init_sha256`, `ee364c50…`; CPU: `main`'s
  at `1fced52` on the Mac, `582cad03…`), and the default's `model.init` text is the old
  literal (constraint 1). Also checked once: `main`'s module and the branch's, loaded side
  by side on the Mac, give equal hashes at seeds 0, 42 and 43.
- `test_he_is_haikus_variance_scaling_bit_for_bit`: the option's dense initialiser equals
  `hk.initializers.VarianceScaling(2.0)` drawn from the same key.
- `test_he_changes_only_the_dense_kernels`: every bias and spectral weight equal to the
  default's at seed 42, bit for bit; the kernels' spread that of N(0, 2 / fan_in).
- The existing tests (parameter count, Haiku's distributions, Li's forward, the layout and
  `replication_plots`) still pass.

## Checks
- Throwaway CPU environment with the lock's versions (jax 0.12.1, jaxlib 0.12.1, flax
  0.12.12, dm-haiku 0.0.17, optax 0.2.9, numpy 2.5.5, scipy 1.17.1, Python 3.12):
  `uv run --no-project --python 3.12 --with jax==0.12.1 --with jaxlib==0.12.1 --with
  flax==0.12.12 --with dm-haiku==0.0.17 --with optax==0.2.9 --with numpy==2.5.5 --with
  scipy==1.17.1 --with pytest python -m pytest tools/petscml/test_burgers_fno.py`, and the
  survey (`init_survey.py`'s docstring).
- `ruff check`, `ruff format --check` on `tools/petscml/`; `bash -n` on the script. With
  ruff 0.17.6 (`uvx ruff@latest`), `ruff check .` reports 18 findings, all in lines this task
  does not touch and the same at `1fced52` (`smoke.py` 14, `burgers_fno.py` 3,
  `test_burgers_fno.py` 1); `init_survey.py` and the changed lines are clean. No
  Rust, so `/verify` has nothing beyond that (CI's `changes` filter skips the Rust jobs).

## VM runs
TR-GN and LS-GN 500 steps, L-BFGS 10⁴ steps, `INIT=he`, seed 42, f64, GPU 0, as CP1.1
(about 25, 23 and 13 min from CP1.1's rates; about 1 h in all). Decides H6 (does a large
initial output give the plateau) and H7 (at which ‖ŷ‖ / ‖y‖ the second-order solvers
escape). Commands under "Pending runs"; run by the orchestrator at the author's go.

## Constraints and risks
- Constraint 1: the default draw is bit for bit CP1.1's (test above), and the default
  command line and run directory name are unchanged (`--init haiku` is the default; the
  name gains a tag only for another initialisation).
- Python stays in `tools/petscml/` (GPL-3.0), outside CI; `pixi.toml` and `pixi.lock`
  untouched. The survey ran on the Mac's CPU, not the VM's GPU: a forward pass in f64 on
  either should agree to many digits (the default's seed-42 metric, 1.026, matches CP1.1's
  `initial` from the GPU).
- The initial test metric is very sensitive to the dense layers' gain (a deep GELU stack:
  he_normal's spread over seeds 42–51 is 1.35–4.48), so "near 2.5" holds at seed 42, not
  for every seed; CP2.1's seed spread is where that matters.
- Found on the way: the same seed's draw differs between the VM's GPU and the Mac's CPU in
  the last bits (XLA's truncated normal; `init_sha256` `ee364c50…` against `582cad03…`), so
  `init_sha256` identifies a draw only with its device. The runs draw on the GPU, as before.
- Fig. 1's 2.5 is read from the figure; its ‖ŷ‖ / ‖y‖ is not known. A plateau needs more
  than a large first value (H7: the zero-output saddle may be where it sits), so "no plateau
  from `he` either" is a possible result, reported as such.

## Pending runs
At the author's go, on GPU 0, a fresh worktree on the VM (run by the orchestrator; never
from this session). Same environment and form as CP1.1's (`env -i`, not `~/sciml-gpu.sh`):

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp1-3 origin/replication/cp1-3
tmux new -d -s cp1-3 'env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0 bash -c "cd ~/sciml-rs-wt/cp1-3 && { INIT=he SOLVERS=\"tr-gn ls-gn\" STEPS=500 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; INIT=he SOLVERS=l-bfgs STEPS=10000 bash tools/petscml/vm_burgers_probe.sh ~/sciml-rs/datasets/burgers_data_R10.mat runs; echo ALL DONE; } 2>&1 | tee ~/sciml-rs/logs/cp1-3.log"'
```

**Ran 2026-12-07** at the author's go, by the orchestrator, on **GPU 1**
(`CUDA_VISIBLE_DEVICES=1`; GPU 0 was running CP1.1's L-BFGS rerun and CP1.4), from `ce640c5`;
all EXIT 0, no unused options; initial test metric 2.97350 in every run. Results in
`docs/replication/results/CP1.3.md`. As planned:

About 1 h. Returns: `~/sciml-rs/logs/cp1-3.log` and
`runs/burgers_petscml_{tr-gn,ls-gn,l-bfgs}_he_seed42_*/` (copied to the main checkout's
`runs/1d_burgers_petscml_fig1_start/`); then the worktree is removed. Check first that each `train_cfg.json`'s
`initial.test_metric` is the survey's 2.973 (to about four digits: the GPU's draw differs
from the CPU's in the last bits). Then on the Mac:
`cargo run --release --example replication_plots -- docs/replication/results/CP1.3-table.md
TR-GN-he=… LS-GN-he=… L-BFGS-he=… TR-GN=runs/1d_burgers_petscml_four_solvers/… LS-GN=runs/1d_burgers_petscml_four_solvers/…`.

## Open questions
1. **The choice.** `he` (Haiku's `VarianceScaling(2.0)` for the dense kernels, the spectral
   weights unchanged): 2.973 at seed 42 (‖ŷ‖ / ‖y‖ 2.51), nearest 2.5 of the eleven
   candidates; a single standard scheme. Alternatives: a dense gain tuned to hit 2.5 at seed
   42 exactly (ad hoc, about 1.55 × Haiku's σ); or He with neuraloperator's spectral `auto`
   (6.79, further off). Recommended: `he`.
   **Signed off 2026-12-07 (the author):** `--init he` as CP1.3's start.
