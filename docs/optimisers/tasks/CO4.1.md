# CO4.1 The matrix

Started 2026-12-02 on `optimisers/co4-1`. Plan approved by the author 2026-12-02 with D14
taken (reduced form); code written the same day; runs pending (below). Roadmap:
"**CO4.1 The matrix.** Adam, GN (D1), L-BFGS (D5), SOAP (D6), seeds 42–46 at equal time and
42–44 at 5,400 s (D2) (reusing CO0.1's Adam and GN runs); `poisson_matrix --by-optimizer`
extended to the new arms, and its arm labels to the CG cap and the budget …; each arm at
weight decay 0 and 1e-4 if D13 is taken, and the four arms on Burgers at equal time if D14
is." Proposal: §10; §1.4, §2, §3 (protocol), §7 (cost), §8 (R4, R5), §12 (D1, D2, D5, D6,
D13, D14).

## Goal
Compare the four arms on 2D Poisson, each at weight decay 0 and 1e-4, over five seeds at
equal time and three at 5,400 s, and (if D14 is taken) L-BFGS and SOAP beside CO1.3's Adam
and Gauss–Newton cells on Burgers at equal time.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"`docs/optimisers/results/CO4.1.md` with error 4 against time and passes per arm, and the
equal-time verdict with its spread; with D13, whether weight decay's effect splits by
whether the arm reaches the penalised minimiser (full-batch GN and L-BFGS) or is stochastic
first-order (Adam, SOAP); per run a stability table as CO0.1's: NaN and inf (non-finite
trial losses) reported separately, and a step counted wild at |ρ| > 1e3, non-finite ρ
included (the author, 2026-11-27, CO0.1 audit #179). SOAP's `EPOCHS` set so its cosine
completes at the budget (the author, 2026-12-02, CO3.3's question 2)."

Proposal §3: reported per run: error 4 and error 3, final train and test L² and the gap,
updates, forward and backward passes, training time, peak memory, the optimiser's own
diagnostics. §8 R4: the tuning budget (pilots for L-BFGS and SOAP, none for Adam and GN)
stated as a limitation; R5: the equal-time verdict reported with its spread, unsettled if
it is.

## The settings (signed off)

Problem (§3): stage 3, n = 129, K = 64, s = 64, p = 0, modes [12, 12], width 32, 4 layers,
N = 1,000, the 200 test samples; `train_poisson -- 0 129 64 <seed>`; one A100 per run,
cuda, f32, TF32 off. Budgets (D2, CO0.1): **B = 2,952 s**, seeds 42–46; **5,400 s**, seeds
42–44.

| arm | settings | weight decay 1e-4 | weight decay 0 | at B | at 5,400 s |
| --- | --- | --- | --- | --- | --- |
| Adam | Phase 5: batch 20, lr 1e-3 cosine to 1e-5, coupled L2 | `WEIGHT_DECAY` 1e-4 (the literal) | `WEIGHT_DECAY=0` | 500 epochs | `EPOCHS=915` (CO0.1's E) |
| GN (D1) | GN200-D: batch 200, Hutchinson, CG cap 150 | `GN_WEIGHT_DECAY=1e-4` (μ) | `GN_WEIGHT_DECAY=0` | `TIME_BUDGET_S` | `TIME_BUDGET_S` |
| L-BFGS (D5) | full batch, strong Wolfe, lr 1, history 10, `max_iter` 20, `max_eval` 25 | `LBFGS_WEIGHT_DECAY=1e-4` (μ) | 0 (the literal) | `TIME_BUDGET_S` | `TIME_BUDGET_S` |
| SOAP (D6) | batch 20, lr 1e-3 cosine, f = 10, β (0.95, 0.95) | `WEIGHT_DECAY` 1e-4 (decoupled; the literal) | `WEIGHT_DECAY=0` | `EPOCHS=269`, `TIME_BUDGET_S` as the stop | `EPOCHS=491`, the same |

SOAP's 491 = ⌊0.98 · 5,400 / 10.77⌋, CO3.3's rule with its D6 cell's median epoch (10.77 s);
its 269 is CO3.3's. Only the budget stops a GN or L-BFGS run: the script sets L-BFGS's
`EPOCHS` cap to 20,000, and GN keeps the 500-epoch literal, which CO0.1's GN runs never
reached at either budget (cap 150 made 115–135 steps at B).

## The run matrix

64 runs in all: 4 arms × 2 weight decays × (5 seeds at B + 3 at 5,400 s). **18 reused, 46
new.**

| arm, weight decay | at B (42–46) | at 5,400 s (42–44) |
| --- | --- | --- |
| Adam, 1e-4 | **reused**: CO0.1 stage 1 (5) | **reused**: CO0.1 stages 2–3 (3) |
| Adam, 0 | new (5) | new (3) |
| GN, μ = 0 | **reused**: CO0.1 cap 150 (5) | **reused**: CO0.1 cap 150 (3) |
| GN, μ = 1e-4 | new (5) | new (3) |
| L-BFGS, μ = 0 | seed 42 **reused** (CO2.2's H10-I20, `_lbfgs_1795884789`), 43–46 new (4) | new (3) |
| L-BFGS, μ = 1e-4 | new (5) | new (3) |
| SOAP, 1e-4 | seed 42 **reused** (CO3.3's lr 1e-3, f = 10, `_soap_1796214623_1`), 43–46 new (4) | new (3) |
| SOAP, 0 | new (5) | new (3) |

The reused pilot cells ran exactly the matrix's settings (CO2.2 at `b223ca0`, CO3.3 at
`23c787f`). Constraint 1 holds for every merge since, so the code path is the same; the
plan checks it anyway with `git diff b223ca0 <matrix commit> --
src/neural_operators/training/{lbfgs,trainer}.rs src/neural_operators/optim/` (and from
`23c787f` for `optim/soap/` and `trainer.rs`), and reruns the cell if anything on its path
changed other than by a bit-identity-tested refactor. Since `b223ca0`, `optim/mod.rs`,
`optim/soap/` and eight lines of `trainer.rs` have changed (to be read); since `23c787f`,
nothing on SOAP's path. The SOAP pilot logged the first refresh's
spectra (`SOAP_LOG_FIRST_REFRESH=1`, one extra host f64 Jacobi pass at step 10); the new
SOAP runs keep it on, as the script does, so every SOAP run carries the same cost.

### Burgers (D14, only if taken)

PETScML's setting (`RECIPE=petscml`: n_train 1,000, s = 128, GELU, the squared relative L²
on the Adam path; L-BFGS's Φ is the same objective, eq. 6, up to the ½), **T = 1,198.9 s**
(CO1.3's A1 mean), seeds 42–46, equal time only (§12, D14). The Adam and Gauss–Newton arms
are **reused from CO1.3's stages 1–2**: C1 and C0 (our Adam: coupled L2, cosine, 1e-4 and
0, the Poisson Adam's settings), G0 and G1 (D12: full batch, CG cap 100, Hutchinson; μ 0
and 1e-4), with A1 (PETScML's AdamW reference) and G0-200 quoted beside them. New: 20 runs.

| cell | settings | seeds | runs |
| --- | --- | --- | --- |
| L0 | L-BFGS, D5's settings, full batch (1,000), μ = 0, `TIME_BUDGET_S=1199` | 42–46 | 5 |
| L1 | the same at μ = 1e-4 | 42–46 | 5 |
| S1 | SOAP, D6's settings, batch 20, decoupled 1e-4, `EPOCHS=E_b`, `TIME_BUDGET_S=1199` | 42–46 | 5 |
| S0 | the same at weight decay 0 | 42–46 | 5 |

E_b = ⌊0.98 · 1,198.9 / m⌋, m the median epoch of a 10-epoch SOAP calibration run on
Burgers (seed 42, alone, not counted; estimated about 4.4 s from CO3.3's SOAP/Adam epoch
ratio of 1.8 and CO1.3's Adam epoch of 2.43 s, so E_b ≈ 267). D5 and D6 were piloted on
Poisson only: on Burgers both arms run untuned (R4), which the results say. PETScML's own
L-BFGS (30 vectors, Armijo backtracking) is not run: Burn's L-BFGS has strong Wolfe or no
line search, so L0 is a comparison point, not a replication point (§12, D14).

## Cost on the VM (2× A100)

Per run, from the measured runs: a run at B takes 2,814–3,136 s of training (SOAP
2,853–2,939; L-BFGS 2,960–2,970; GN 2,977–3,136, stopping after the step that crosses B;
Adam 2,814–3,065) plus about 1 min of start-up, about **0.85 h**; at 5,400 s about **1.52
h** (Adam's 915 epochs took 5,322–5,537 s, GN 5,494 s on average). Burgers runs at T, about
**0.35 h**.

| stage | what | runs | GPU-h | wall on both A100s |
| --- | --- | --- | --- | --- |
| 1 | Poisson at B, seeds 42–46 | 28 | ≈ 23.8 | ≈ 12 h |
| 2 | Poisson at 5,400 s, seeds 42–44 | 18 | ≈ 27.4 | ≈ 13.7 h |
| 3 | Burgers at T (D14), with the calibration run | 20 + 1 | ≈ 7.0 | ≈ 3.6 h |
| eval | `predict_poisson` on the 46 new runs (not timed) | – | ≈ 1 | ≈ 1 h |
| **total** | with D14 | 67 | **≈ 59** | **≈ 30 h** |
| | without D14 | 46 | ≈ 52 | ≈ 27 h |

A cheaper stage 2, as CO1.3 did for G1 and C1: if GN at μ = 1e-4 and L-BFGS at μ = 1e-4 sit
on their penalised minimiser's plateau at B (Phase 10's trap, CO1.3's G1), drop them at
5,400 s: 12 runs, ≈ 18.3 GPU-h, ≈ 9.1 h wall (saves ≈ 9 GPU-h, ≈ 4.6 h). Put to the author
after stage 1 with its curves (question 2), as CO1.3's question 2 was.

Proposal §7 estimated 10 h and 36 h of A100 time with D13, at a 900 s budget; B is 3.3×
that on Burn 0.23 (CO0.1) and half the cells are reused, so the Poisson part comes to about
51 GPU-h.

VM queue: CO1.3's stage 3 holds both GPUs until about 06:30 UTC 2026-12-03 (the orchestrator's estimate), and CO1.4's
Darcy cells (#195, draft) also wait for the VM. Nothing of CO4.1 starts beside another job;
the order of CO1.4 and CO4.1 on the VM is the author's (question 3).

## Changes

All in `examples/` and `docs/`; **no change to `training/`** (library CM1.7 holds it) or
any other library module. Checked: every new cell is reachable through variables and
literals that exist (`WEIGHT_DECAY`, `GN_WEIGHT_DECAY`, `LBFGS_WEIGHT_DECAY`, `EPOCHS`,
`TIME_BUDGET_S`), and `train_epoch_lbfgs` and the SOAP path (`ModuleOptimizer` through
`train_epoch_with_loss`, the squared loss included) are generic over the rank R, so Burgers
(R = 3) needs only the example.

1. **`examples/train/poisson.rs`**: the L-BFGS literals to D5 (`LBFGS_HISTORY` 100 → 10,
   `LBFGS_MAX_EVAL` `None` → `Some(25)`; `LBFGS_MAX_ITER` stays 20), and the comment above
   them; D5's record says these are CO4.1's to set. The run script passes them explicitly
   as well, so the runs do not depend on the literals.
2. **`examples/predict/poisson_matrix.rs`** (`--by-optimizer`): `optimizer_arm` labels
   L-BFGS and SOAP runs (today both fall through to "Adam", since only `gauss_newton()` is
   checked), the CG cap, the weight decay and the budget: e.g. `Adam wd0.0001 E500`, `Adam
   wd0 E915`, `GN200-D c150 wd0 2952s`, `L-BFGS H10-I20 wd0.0001 5400s`, `SOAP lr0.001
   f10 wd0 5400s`. The budget is `time_budget_s` when set (GN, L-BFGS, SOAP), else the
   epochs (Adam), so CO0.1's runs group without separate calls. Its
   `optimizer_arms` test extended with each new label. The table and the plots of error 4
   against time, updates and passes are otherwise the existing ones.
3. **`docs/optimisers/co0_1_runs.sh`**: an optional last field per spec for the weight
   decay, absent meaning today's value (so CO0.1's, CO2.2's and CO3.3's specs mean what
   they meant): `adam:<seed>[:<epochs>[:<wd>]]`, `gn:<seed>:<cap>:<budget_s>[:<mu>]`,
   `lbfgs:<seed>:<history>:<max_iter>:<max_eval>:<budget_s>[:<mu>]`,
   `soap:<seed>:<lr>:<f>:<budget_s>[:<epochs>[:<wd>]]`.
4. **Only with D14:** `examples/train/burgers.rs` takes `lbfgs` and `soap` (the allowed
   list, `Literals.lbfgs` with D5's settings at the full batch `data_cfg.n_train`,
   `Literals.soap` with D6's, the run-name tags `_lbfgs` and `_soap` as in
   `train_poisson`); `docs/optimisers/co1_3_runs.sh` gains the cells `l0`, `l1`, `s1`,
   `s0` on this branch after #169 merges (the author, question 4), so stage 3 waits for
   that merge.
5. **`docs/optimisers/results/CO4.1.md`**, from the runs: the matrix tables (by
   `poisson_matrix --by-optimizer`), the verdicts, the stability table (below), the D13
   split, and (D14) the Burgers table.

No public API, no conventions, no dependency.

**Stability table** (per run, as CO0.1's): GN from `gn_steps.csv` (NaN and inf trial φ
counted separately, wild steps at |ρ| > 1e3 or non-finite ρ); L-BFGS from
`lbfgs_steps.csv` (non-finite `phi_after`, NaN and inf apart, and steps with `phi_after` >
`phi_before`; Burn's L-BFGS exposes neither trial losses nor ρ, so those columns are "–");
Adam and SOAP from `metrics.csv` (non-finite epoch losses). Written by a short script over
the run directories, as CO0.1's audit was; not a `poisson_matrix` feature.

## Tests that prove it
- `poisson_matrix`'s `optimizer_arms` test: each arm's label from a `TrainingConfig` built
  as the run's would be (Adam at 500 and 915 epochs and both weight decays; GN200-D at cap
  150, both μ, both budgets; L-BFGS H10-I20; SOAP f10), and CO0.1's existing labels'
  grouping kept apart by cap and budget.
- Constraint 1: `train_poisson` with nothing set saves the same `train_cfg.json`,
  `model_cfg.json` and `data_cfg.json` as on `origin/main` (flex, stage 3, `-- 0 129 64`,
  stopped after the configs are written), as CO0.1 checked. `OPTIMIZER=lbfgs` with nothing
  else set changes `train_cfg.json` (history 10, `max_eval` 25): intended, D5. With D14,
  the same for `train_burgers` with nothing set and with `RECIPE=petscml`.
- The run script: `bash -n`, and a dry run on the Mac with a stub binary and a stub
  `nvidia-smi` (as CO1.3's): each spec's variables reach the binary, the absent weight-decay
  field leaves today's values, a malformed spec is FAILED.
- With D14: a flex smoke run of `train_burgers` at `RECIPE=petscml OPTIMIZER=lbfgs
  EPOCHS=2` and `OPTIMIZER=soap EPOCHS=2`, each writing its run directory (`lbfgs_steps.csv`
  for L-BFGS), and a `--resume` of one.
- The runs are the measurement; no timing is asserted.

## Checks
`/verify` (fmt, clippy with examples and all targets, `cargo test`, docs); `bash -n` and the
dry run of the script; `CARGO_TARGET_DIR=~/sciml-rs-target/co4-1` locally and on the VM.

## VM runs

The orchestrator runs these, each stage at the author's go. Timed runs one per GPU, and
nothing else on the VM while they run (no build, no evaluation, no other task's runs).

Setup (once, after the code is pushed to `optimisers/co4-1`):
```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/co4-1 origin/optimisers/co4-1
cd ~/sciml-rs-wt/co4-1
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
mkdir -p ~/sciml-rs/logs/co4-1
```
Both GPU queues build the same binaries at the start; the second waits on cargo's lock and
then finds them built (the script copies the binaries to `logs/co4-1/bin-<commit>/`, so
another worktree's build cannot swap them). Run directories are collision-safe since
CO0.4 (named `<name>_<k>_<secs>` since CO0.5). Every queue is seed-major, so a stopped stage leaves every arm
with the same seeds done; rerunning a queue skips the specs `progress.txt` marks done.

Common prefix (`$P` below):
```sh
P='source ~/sciml-gpu.sh; export CARGO_TARGET_DIR=~/sciml-rs-target/co4-1 LOGDIR=~/sciml-rs/logs/co4-1; cd ~/sciml-rs-wt/co4-1;'
```

**Stage 1, Poisson at B = 2,952 s** (28 runs, ≈ 23.8 GPU-h, ≈ 12 h wall; GPU 0 ≈ 42,700 s,
GPU 1 ≈ 42,000 s with start-up):
```sh
tmux new -d -s co41-s1g0 "$P GPU=0 bash docs/optimisers/co0_1_runs.sh \
  adam:42:500:0 gn:42:150:2952:1e-4 \
  adam:43:500:0 gn:43:150:2952:1e-4 lbfgs:43:10:20:25:2952:0 \
  adam:44:500:0 gn:44:150:2952:1e-4 lbfgs:44:10:20:25:2952:0 \
  adam:45:500:0 gn:45:150:2952:1e-4 lbfgs:45:10:20:25:2952:0 \
  adam:46:500:0 gn:46:150:2952:1e-4 lbfgs:46:10:20:25:2952:0 2>&1 | tee -a ~/sciml-rs/logs/co4-1/s1g0.log"
tmux new -d -s co41-s1g1 "$P GPU=1 bash docs/optimisers/co0_1_runs.sh \
  lbfgs:42:10:20:25:2952:1e-4 soap:42:1e-3:10:2952:269:0 \
  lbfgs:43:10:20:25:2952:1e-4 soap:43:1e-3:10:2952:269:0 soap:43:1e-3:10:2952:269:1e-4 \
  lbfgs:44:10:20:25:2952:1e-4 soap:44:1e-3:10:2952:269:0 soap:44:1e-3:10:2952:269:1e-4 \
  lbfgs:45:10:20:25:2952:1e-4 soap:45:1e-3:10:2952:269:0 soap:45:1e-3:10:2952:269:1e-4 \
  lbfgs:46:10:20:25:2952:1e-4 soap:46:1e-3:10:2952:269:0 soap:46:1e-3:10:2952:269:1e-4 2>&1 | tee -a ~/sciml-rs/logs/co4-1/s1g1.log"
```
(`$P` is expanded by the calling shell into the tmux command. L-BFGS's μ = 0 and SOAP's
1e-4 are written out where they equal a literal, so a spec says its cell.)

**Stop:** the stage 1 tables and curves to the author; question 2 (stage 2 with or without
the μ = 1e-4 full-batch cells).

**Stage 2, Poisson at 5,400 s** (18 runs, ≈ 27.4 GPU-h, ≈ 13.7 h wall; without GN and
L-BFGS at μ = 1e-4: drop the `gn:…:1e-4` and `lbfgs:…:1e-4` specs, 12 runs, ≈ 9.1 h):
```sh
tmux new -d -s co41-s2g0 "$P GPU=0 bash docs/optimisers/co0_1_runs.sh \
  adam:42:915:0 gn:42:150:5400:1e-4 lbfgs:42:10:20:25:5400:0 \
  adam:43:915:0 gn:43:150:5400:1e-4 lbfgs:43:10:20:25:5400:0 \
  adam:44:915:0 gn:44:150:5400:1e-4 lbfgs:44:10:20:25:5400:0 2>&1 | tee -a ~/sciml-rs/logs/co4-1/s2g0.log"
tmux new -d -s co41-s2g1 "$P GPU=1 bash docs/optimisers/co0_1_runs.sh \
  lbfgs:42:10:20:25:5400:1e-4 soap:42:1e-3:10:5400:491:0 soap:42:1e-3:10:5400:491:1e-4 \
  lbfgs:43:10:20:25:5400:1e-4 soap:43:1e-3:10:5400:491:0 soap:43:1e-3:10:5400:491:1e-4 \
  lbfgs:44:10:20:25:5400:1e-4 soap:44:1e-3:10:5400:491:0 soap:44:1e-3:10:5400:491:1e-4 2>&1 | tee -a ~/sciml-rs/logs/co4-1/s2g1.log"
```
In the trimmed form GPU 0 runs Adam and L-BFGS at μ = 0 (≈ 9.0 h) and GPU 1 both SOAP
cells (≈ 8.8 h).

**Stage 3, Burgers at T = 1,198.9 s (D14 only)**, from the same worktree once the Burgers
change is on the branch (≈ 7 GPU-h, ≈ 3.6 h wall). Calibration first, alone, not timed
against anything:
```sh
tmux new -d -s co41-cal "$P LOGDIR=~/sciml-rs/logs/co4-1/burgers-cal GPU=0 bash docs/optimisers/co1_3_runs.sh s1:42:10"
```
then E_b from its `metrics.csv` (median `epoch_time_s` from epoch 4: E_b = ⌊0.98 · 1,198.9
/ m⌋), and:
```sh
tmux new -d -s co41-s3g0 "$P LOGDIR=~/sciml-rs/logs/co4-1/burgers GPU=0 bash docs/optimisers/co1_3_runs.sh \
  l0:42:1199 l1:42:1199 l0:43:1199 l1:43:1199 l0:44:1199 l1:44:1199 l0:45:1199 l1:45:1199 l0:46:1199 l1:46:1199"
tmux new -d -s co41-s3g1 "$P LOGDIR=~/sciml-rs/logs/co4-1/burgers GPU=1 bash docs/optimisers/co1_3_runs.sh \
  s0:42:<E_b>:1199 s1:42:<E_b>:1199 s0:43:<E_b>:1199 s1:43:<E_b>:1199 s0:44:<E_b>:1199 s1:44:<E_b>:1199 \
  s0:45:<E_b>:1199 s1:45:<E_b>:1199 s0:46:<E_b>:1199 s1:46:<E_b>:1199"
```
(The cells' spec format is fixed when item 4 of "Changes" is written; the form above,
`l<μ>:<seed>:<budget_s>` and `s<wd>:<seed>:<epochs>[:<budget_s>]`, is the intent.)

**Evaluation**, after the timed runs of a stage end (not timed):
```sh
cd ~/sciml-rs-wt/co4-1; source ~/sciml-gpu.sh
E=$(ls -d ~/sciml-rs/logs/co4-1/bin-* | tail -1)/predict_poisson
for d in $(awk '/^done /{print $3}' ~/sciml-rs/logs/co4-1/progress.txt); do [ -f "$d/errors.json" ] || "$E" "$d"; done
mkdir -p ~/sciml-rs/runs/co4-1
for d in $(awk '/^done /{print $3}' ~/sciml-rs/logs/co4-1/progress.txt); do cp -rn "$d" ~/sciml-rs/runs/co4-1/; done
```
Then `runs/co4-1/` goes to the Mac (`scp -r cricket:sciml-rs/runs/co4-1 runs/`), beside
`runs/co0-1/` and the two pilot directories, and the tables are made there with one call:
`poisson_matrix -- --by-optimizer docs/optimisers/results/CO4.1.md runs/co0-1/<the 16 runs> runs/<the 2 pilot runs> runs/co4-1/*`.
The Burgers runs are tabulated as CO1.3's are (its results file's method), beside CO1.3's
C0, C1, G0, G1, A1 and G0-200.

What it decides: the equal-time verdict among the four arms (R5: with its spread); the
long-budget ranking; D13's split; with D14, whether the Poisson ranking carries to Burgers;
which arms O5 keeps (the author, after O4's gate).

## Constraints and risks
- Constraint 1: only examples and docs change. Unset, `train_poisson`'s configs are
  identical (test above); the L-BFGS literal change alters only an `OPTIMIZER=lbfgs` run
  with no `LBFGS_*` set; CO2.2's pilot, the only recorded L-BFGS runs, set all three. `training/` untouched: if a cell turned out to
  need a trainer change, the task stops and reports (the orchestrator's rule; CM1.7 holds
  `training/`).
- Pairing: two runs at once, one per GPU, as CO0.1 (accepted 2026-11-26), CO2.2 and CO3.3
  ran. Each run's median epoch (or step) time is reported beside its arm's earlier runs;
  the lone Adam runs themselves spread 10 % (CO0.1), so no band is asserted.
- Reused runs are on earlier commits of the same Burn; GPU runs are not bit-reproducible
  in any case. The pilots' seed 42 cells were chosen as the best of their grids (R4: a
  selection effect on seed 42 for L-BFGS and SOAP); the results report the seed 43–46 mean
  beside the five-seed mean for those two arms.
- L-BFGS peak memory: 17,187 MiB at history 10 (CO2.2); μ adds no tensor. Fits an A100.
- R4 tuning: Adam and GN untuned (Phase 5, Phase 10), L-BFGS and SOAP piloted on one seed;
  on Burgers all four untuned for that problem.
- The 2D objective: no effect (examples' defaults and the library unchanged).

## Outcome so far (2026-12-02)
- Changes 1–4 written, but for `co1_3_runs.sh`'s Burgers cells, which wait for #169.
- `poisson_matrix`'s `optimizer_arms` test passes with every new label.
- The run script: `bash -n` and the dry run (stub `cargo`, binary and `nvidia-smi`) pass. Every spec's
  variables reached the binary; `WEIGHT_DECAY`, `GN_CG_MAX_ITERS` and `LBFGS_WEIGHT_DECAY`
  set in the calling shell did not; absent weight-decay fields left today's values; five
  malformed specs were FAILED.
- Constraint 1: release builds of this branch and `origin/main` (`683a248`) save
  byte-identical `train_cfg.json`, `model_cfg.json` and `data_cfg.json` for
  `train_poisson -- 0 129 64` with nothing set, `train_burgers` with nothing set and with
  `RECIPE=petscml`. `OPTIMIZER=lbfgs` differs only in `history_size` 10 and `max_eval` 25 (D5).
- Burgers flex smoke runs, `RECIPE=petscml EPOCHS=2`: L-BFGS (two steps, 25 and 22 closure
  evaluations, Φ 0.511 → 0.0067, `lbfgs_steps.csv` written) and SOAP; a SOAP run (seed 43,
  `EPOCHS=30`) stopped after its epoch-25 checkpoint and resumed to epoch 30.

## Pending runs
Stage 1 (Poisson at B), at the author's go; per the author, after CO1.4's stages 1–2 on the
VM. Then stage 2 (question 2 first), then stage 3 once #169 is merged and its cells are
added.

## Open questions
Answered by the author 2026-12-02 (through the orchestrator): (1) D14 taken in the reduced
form (roadmap D14); (2) the stage 2 trim is asked after stage 1; (3) CO1.4's stages 1–2 run
on the VM first, then CO4.1; (4) the Burgers cells go on this branch after #169 merges;
(5) the two pilot cells are reused. The author also asked for a follow-up line in the
roadmap (CO0.6: `--resume` of a finished run panics at `save_weights`). The questions as
put:

1. **D14, Burgers in O4.** Recommendation: **take it, in the reduced form above**: L-BFGS
   and SOAP at μ / weight decay 0 and 1e-4, seeds 42–46, at T only, the Adam and GN arms
   reused from CO1.3's equal-time cells (C0, C1, G0, G1). Why: it costs about 7 GPU-h and
   3.6 h wall (12 % of the matrix), needs no `training/` change, and CO1.3 already shows
   Burgers separates the arms far more sharply than Poisson (G0 4.9× below A1, G1 trapped
   at 1.02e-2, C0 13× below C1); whether L-BFGS (2× Adam on Poisson, CO2.2) and SOAP (44 %
   below Adam on Poisson, one seed) keep their order on a problem where full-batch GN wins
   by 5× is the question O4 can answer cheaply. It does not need CO1.3's stage 3 (the long
   budget): D14 is equal time only, and T is known. Against: both new arms run untuned on
   Burgers (R4), and L0 is not PETScML's L-BFGS (Armijo, 30 vectors). Alternative: decline
   D14 (the matrix is 46 runs, ≈ 52 GPU-h, ≈ 27 h wall) and leave Burgers to O1's verdict.
2. **Stage 2 with or without GN and L-BFGS at μ = 1e-4** (asked after stage 1, with its
   curves; ≈ 9 GPU-h and ≈ 4.6 h wall at stake). Recommendation: drop them if both plateau
   at B as CO1.3's G1 did, keeping their equal-time cells for D13's split.
3. **VM order against CO1.4** (Darcy, #195, also waiting for the VM after CO1.3's stage 3).
   CO4.1's stage 1 is about 12 h, CO1.4's equal-time cells are the author's to size.
4. **With D14, where `co1_3_runs.sh`'s new cells go:** on this branch after #169 merges
   (recommended; stage 3 then waits for that merge), or on #169's branch now.
5. **Reuse of the two pilot cells** (CO2.2's L-BFGS and CO3.3's SOAP, seed 42 at B) as
   planned, with the path check above; the alternative is rerunning them at the matrix
   commit (≈ 1.7 GPU-h), which removes the selection effect of reusing a grid's best cell.
