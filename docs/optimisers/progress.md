# Optimiser benchmarks progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- Adam and Gauss–Newton: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-11-24: Planning
- Done: reading notes on SOAP, Shampoo and Khodakarami et al. 2026
  (`docs/optimisers/references.md`); the proposal, draft 0.1, in `docs/design/optimisers.md`;
  its Section 10 as `docs/optimisers/roadmap.md`.
- Tests: none.
- Checks: none run; the proposal's cost figures are estimates for O0–O2 to measure.
- Decisions: none yet; D0 (the proposal as the plan) comes first.
- Adam and Gauss–Newton: not touched.
- Follow-ups: review the draft; D0, D2; then CO0.1, CO1.1 and CO2.1, which can run in
  parallel.

## 2026-11-24: Draft 0.2 (the Burgers replication)
- Done: the proposal's draft 0.2. A new milestone O1 replicates Zampini et al. 2024
  (PETScML, arXiv 2403.12188, §4.1.1): their FNO Burgers setting as a 2 × 2 of {AdamW,
  Gauss–Newton} × {weight decay 0, 1e-4}, then Darcy as an extension (proposal §3.1). The
  former O1–O4 are now O2–O5, and their tasks CO1.x–CO4.x are CO2.x–CO5.x; the entry above
  uses the old numbers. New decisions D10–D14 (D13: weight decay as a factor in O4; D14:
  Burgers in O4); risks R7–R8. The library objective's CM0.3 recorded as a need of CO1.1
  and CO2.1 (`training/` changes serial, the author's sequencing of 2026-11-24).
- Tests: none.
- Checks: none run (documents only).
- Decisions: none yet; D0 now covers draft 0.2.
- Adam and Gauss–Newton: not touched.
- Follow-ups: the author's review of draft 0.2; D0, D2, D10–D12; then CO0.1, CO0.2 and CO3.1
  at once, CO3.2 after CO3.1, and CO1.1 after CM0.3 (CO1.1 before CO2.1).

## 2026-11-24: Draft 0.2 corrections
- Done: draft 0.2 checked by an independent agent against PETScML (arXiv 2403.12188), the
  code and Burn 0.23; nine corrections applied (proposal Appendix A, "Draft 0.2,
  corrections").
- Tests: none.
- Checks: none (docs).
- Decisions: none signed off; D0 on draft 0.2 next.
- Adam and Gauss–Newton: not touched.
- Follow-ups: D0, D2; then CO0.1, CO0.2 and CO3.1.

## 2026-11-24: D0 and D2
- Done: D0 signed off by the author: draft 0.2 of `docs/design/optimisers.md`, with the
  corrections of #128, as the plan of record. D2 signed off as recommended: seeds 42–46;
  the equal-time budget (CO0.1's Adam mean) and 5,400 s, every arm at both.
- Tests: none.
- Checks: none (docs).
- Decisions: D0 and D2 signed off 2026-11-24.
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO0.1 and CO0.2 (the VM, at the author's go per run) and CO3.1; CO3.2 after
  CO3.1; the tasks that change `training/` after the library's CM0.3.

## 2026-11-25: D2 amended
- Done: D2 amended by the author: seeds 42–44 (three) at the 5,400 s budget, 42–46 (five)
  at the equal-time budget, for every arm. CO0.1, CO1.3, CO4.1 and the O1 and O4 gates
  updated; proposal Sections 3, 3.1, 7, 12 and Appendix A.
- Tests: none.
- Checks: none (docs).
- Decisions: D2 amended 2026-11-25.
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO0.1 at about 13 GPU-hours instead of 19; its plan checks that two timed runs
  side by side keep a lone run's epoch times.

## 2026-11-24: CO3.1 Burn linear algebra for SOAP
- Done: Burn's `linalg` feature enabled in the workspace `burn` dependency (pin unchanged).
  Spike `spikes/linalg/` (`REPORT.md`): `linalg_check` measures `qr` (device) and `svd`
  (host) at n = 12, 32, 128, 144 in f32 against f64 host references; `fingerprint` hashes a
  seeded FNO forward, Adam and hybrid Gauss–Newton runs. Both correct on flex and metal;
  device `qr` 18–23× slower than a host QR (round trip included) on metal at n ≥ 128 and
  95–240× on cuda (2026-11-25, A100).
- Tests: no new crate test (spike only); the existing suite unedited with the feature on.
- Checks: ran fmt, the three clippy lines and `--all-targets`, `cargo test`, `cargo doc`,
  datagen clippy and tests, metal `gpu_parity`, the spike's clippy (flex, metal) and runs
  (flex, metal; cuda on the VM 2026-11-25), the fingerprint on this branch and on
  `origin/main`.
- Decisions: D9 signed off 2026-11-25: host `svd` for the first basis and host QR for the
  refreshes, on every backend.
- Review: plan review PASS (wording fixes applied); code quality APPROVE, no blockers
  (plan amended for the svd metrics, like-for-like host timing, comments).
- Adam and Gauss–Newton: unchanged bit for bit: equal fingerprints with `linalg` off
  (`origin/main` 4d681d0) and on, flex; the feature adds no code the crate uses (REPORT).
- Follow-ups: CO3.2 (needs D8).

## 2026-11-25: D8, D10 and D11
- Done: signed off by the author as recommended. D8: SOAP preconditions each tensor with one
  Kronecker factor per dimension, re and im separately, biases on Adam. D10: O1 takes
  PETScML's data, model (a GELU option), loss (eq. 6) and metric, with our Levenberg–Marquardt
  Gauss–Newton in f32; their reference counts as reproduced when A1's mean is within a factor
  2 of 0.0014. D11: AdamW, lr 1e-3 halved every 100 epochs, batch 20, 500 epochs, ε 1e-8,
  at weight decay 1e-4 (A1) and 0 (A0), plus our coupled Adam at both.
- Tests: none.
- Checks: none (docs).
- Decisions: D8, D10, D11 signed off 2026-11-25.
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO3.2 (SOAP) and CO1.1 (the Burgers recipe) are runnable; both change
  different modules, but CO1.1 changes `training/`, so no other `training/` task beside it.

## 2026-11-25: D3, D4, D7, D12 and D13
- Done: signed off by the author, all as recommended. D3: L-BFGS minimises Φ, Gauss–Newton's
  objective, at μ ∈ {0, 1e-4} as D13 widens it. D4: full batch, one batch of 1,000,
  accumulation only if memory requires. D7: one forward and one backward per SOAP step and
  per L-BFGS closure evaluation, SOAP's preconditioner work reported as time. D12: O1's
  Gauss–Newton arm full batch, CG cap 100, Phase 10's damping and backtracking, the
  Hutchinson diagonal, μ = 0 (G0) and 1e-4 (G1), and G0-200. D13: every arm of O4 at weight
  decay 0 and 1e-4 (the long budget's cost about 18 h → 36 h).
- Tests: none.
- Checks: none (docs).
- Decisions: D3, D4, D7, D12, D13 signed off 2026-11-25.
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO1.2 after CO1.1; CO3.3 after CO3.2 and CO0.1; CO2.1 after CO1.1. They all
  change `training/`, so one at a time (with CM0.6).

## 2026-11-25: CO3.2 The SOAP optimiser
- Done: `optim/soap/` (new; imports nothing from `models/` or `training/`): `SoapConfig`
  (the reference defaults; `precondition_frequency` 0 refused), `Soap`, Burn's
  per-parameter `Optimizer` for any rank, `SoapState` with `RecordState` written by hand
  (Burn's derive works only inside `burn-optim`), `Factor`. Follows nikhilvyas/SOAP @a1e5535:
  first call builds the factors and bases and moves nothing; bias correction, ε on √V,
  decoupled decay after the step, factor EMA after it, refresh every f steps (sort by
  diag(QᵀLQ), V permuted, one power step, QR). D8: one factor per dimension, rank 1 on Adam.
  D9: first basis by Burn's host `svd`, refreshes by a host f64 Householder QR (ndarray).
  Departure, declared: M kept in the original space (the paper's Algorithm 3; three
  projections per step against the reference's four).
- Tests: seven in `optim/soap/tests.rs`: identity bases (`max_precond_dim` 0) equal Burn's
  Adam over 20 steps (1e-6); the Kronecker quadratic (first factors to 1e-5; SOAP 1.6e-7
  against Adam 5.1e-2 from 2.0e2 at lr 0.05 · 0.98ⁱ, 400 steps, κ = 10 per factor; at
  κ = 100 the factors are past f32 and the result depends on the backend); ranks 1–5 (factor EMA,
  orthonormal bases, one step against host f64 at 3–7e-6 of the update); the refresh against
  host f64 (first bases against the exact eigenvectors, refreshed bases against a
  Gram–Schmidt QR, V permuted); the record round trip bit for bit across refreshes (flex;
  on metal it fails about one run in six, see the plan's Outcome); a zero
  first gradient; the frequency check. Mutations (Q for Qᵀ in the back-projection, V not
  permuted, decay before the step) each fail a test.
- Checks: see the PR (fmt, the clippy lines, `cargo test`, `cargo doc`, datagen clippy and
  tests, the soap tests on metal).
- Decisions: none new; D8, D9 applied. The author's answers to the PR's questions
  (2026-11-25): no reference fixtures; resume bit for bit on flex, drift recorded on the
  GPU; f32 kept, CO3.3 logs the factors' conditioning (CO3.3's roadmap line).
- Review: plan review FAIL → fixed (`clippy::needless_range_loop` in the tests; advisories
  taken: decay order now tested, zero-gradient test, frequency 0 refused, f64 host read);
  code quality APPROVE, no blockers (F1 ndarray for the host QR, F4, F5, F6, F8 fixed; F2,
  F3, F7 left, PR text).
- Adam and Gauss–Newton: not touched (nothing calls the module; the existing suite unedited).
- Follow-ups: CO3.3 (the arm, resume bit for bit on flex with the GPU drift recorded, the
  factors' conditioning logged at the pilot; its roadmap line).

## 2026-11-25: CO0.2 Cost profile of a Gauss–Newton step
- Done: `gn_profile` (`examples/profile/gn_profile.rs`): from a Gauss–Newton run's
  checkpoint, the unit costs of a step's parts (synced medians), CG in place with its
  products timed, and real steps at each CG cap with predicted against measured time and
  the profile table; no library code. Report `docs/optimisers/results/CO0.2.md`: one
  GN200-D step on Burn 0.23 (A100, cuda) at cap 50 takes 15.3 s, 13.7 passes per second,
  against the fork's 11.88 s and 17.4 (1.29× slower per step); CG's curvature products are
  98 % of it (JVPs 41 %, VJPs 40 %, CG's own work 21 %); predicted and measured agree to
  −3.8 % (cap 50) and −0.6 % (cap 150) on the mean. Plan `docs/optimisers/tasks/CO0.2.md`
  (amended: the fork's passes per second by `awk` over `gn_steps.csv`).
- Tests: the example's 6 unit tests (the step decomposition on three Phase 10 rows, an
  adjoint step without refresh and a negative-curvature stop, no preconditioner,
  unexplained passes rejected, the phases by hand, the output's directories created).
- Checks: ran fmt, the three clippy runs, `cargo test`, `cargo doc` (all pass); metal smoke
  runs; the VM run (cuda, alone, 2026-11-25 13:58–14:06 UTC, `f893620`). Attempt 1
  (12:05 UTC) measured but failed to write its report (missing directory; fixed).
- Decisions: none.
- Review: plan review FAIL → fixed (the `gn_steps.csv` reader replaced by the plan's
  amendment); code quality APPROVE with findings (fixed: exact warm start, the
  negative-curvature product, phases once per step, source comments, the approximations
  documented, the metric row and gap flag).
- Adam and Gauss–Newton: not touched (no library file changed).
- Follow-ups: the savings list of the report (for later work, nothing changed here); the
  1.29× per-step slowdown against the fork goes with CO0.1's bisect of Adam's 3.5×.

## 2026-11-25: CO1.1 The reference recipe
- Done: `OptimizerConfig::AdamW` (Burn's `AdamWConfig`, ε 1e-8); `TrainingConfig.lr_schedule`
  (`LrSchedule::Step`, Burn's `StepLrSchedulerConfig`, γ 0.5) and `.loss`
  (`TrainLoss::SquaredRelL2`, PETScML's eq. 6, the Adam path only, metrics unchanged);
  `FNOConfig.activation` (`Activation::Gelu`, erf form); `train_burgers`: `RECIPE=petscml`
  (n_train 1,000, s = 128, GELU, the squared loss; the author's choice of a preset,
  2026-11-25), `OPTIMIZER=adamw` (with the step schedule every 100 epochs), `WEIGHT_DECAY`,
  `SUBSAMPLE`, and `costs.json`. Source check: s = 128 and the 1,000/100 split confirmed
  (PETScML's text, Lu et al.'s and Li et al.'s code; PETScML's repository has no Burgers
  script). A1, seed 42, metal: test L² 7.11e-4 final, 7.07e-4 best so far, against 1.4e-3
  (`docs/optimisers/results/CO1.1.md`).
- Tests: parameter count 549,569; GELU against a hand-written forward; `Relu` and `None` bit
  for bit; old configs load; AdamW at weight decay 0 equal to Adam (1e-6), different at 0.1;
  the step schedule's rate at every step, bit for bit; the squared loss's closed form, a
  trainer step against one taken by hand on it, and the unsquared metric; the replica guard.
- Checks: see the PR (`/verify`); the constraint 1 runs below.
- Decisions: the GELU form answered by the author 2026-11-25: keep erf.
- Review: plan review PASS with findings (docs, two tests tightened; fixed); code quality
  APPROVE with findings, no blockers (F2–F4, F7 fixed; F1 declined: `train_epoch`'s public
  signature and the existing tests stay unchanged; F5 into CO1.2, F6 as CO1.5; F8 accepted).
- Adam and Gauss–Newton: unchanged bit for bit: `spikes/linalg`'s fingerprint
  `84e63f28a21024db` on `origin/main` and the branch; `train_burgers` and `train_darcy` with
  nothing set, two epochs each, equal `metrics.csv` rows (flex).
- Follow-ups: CO1.2 (the `SEED` and `TIME_BUDGET_S` variables and the shared example
  helpers, added to its line); CO1.5 (split `trainer.rs`'s tests).

## 2026-11-25: CO0.1 Reference arms on Burn 0.23 (code and run plan; runs pending)
- Done: the run plan (`docs/optimisers/tasks/CO0.1.md`): Adam on seeds 42–46 at 500
  epochs (giving the equal-time budget B), Adam on 42–44 at the long budget, GN200-D at
  μ = 0 with CG caps 50 and 150 on seed 42 at both budgets, then the chosen cap on 43–46
  and 43–44; about 13.2 GPU-hours, 8 h wall on two A100s if the side-by-side checks hold.
  `EPOCHS` in `train_poisson` for Adam runs only: Adam's long budget is E = round(5,400 ×
  500 / B) epochs, the cosine schedule spanning them, since a time budget would cut the
  schedule. The run script `docs/optimisers/co0_1_runs.sh` (Phase 7's pattern).
- Tests: with `EPOCHS` unset, `train_cfg.json`, `model_cfg.json` and `data_cfg.json` byte
  for byte equal to `origin/main`'s binary (flex, `-- 0 129 64`); `EPOCHS=3` saved as
  `epochs: 3`; with `OPTIMIZER=gauss-newton` it panics.
- Checks: ran fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc`, `bash -n`
  on the script; pending: every VM run (stages 1–3 of the plan).
- Decisions: none signed off; D1 is proposed after stage 2.
- Review: plan review FAIL → fixed (the shared build cache could swap the binary between
  specs: the script now runs its own copies); code quality APPROVE, findings 4.1, 4.2, 7.1,
  7.2 fixed, the rest in the PR.
- Adam and Gauss–Newton: unchanged bit for bit (configs identical with `EPOCHS` unset; the
  example's configs are its only input to training).
- Follow-ups: `poisson_matrix --by-optimizer` labels arms by batch and preconditioner only
  (cap and budget merge); CO4.1's extension of the tool covers it.

## 2026-11-26: CO0.1 stage 1 (Adam at equal time)
- Done: Adam on seeds 42–46, 500 epochs, on the VM; `docs/optimisers/results/CO0.1.md`.
  Error 4 1.029e-2 [9.637e-3–1.105e-2] (seeds 42–44: 1.055e-2 against the fork's 1.061e-2);
  training 2,949 s against the fork's 859 s, 3.4× slower, which a bisect puts on the move
  to Burn 0.23 (#119). B = 2,952 s, E = 915. Seed 46 data-parallel on both GPUs: 2.09× the
  one-GPU time.
- Tests: none new.
- Checks: ran `poisson_matrix --by-optimizer` on the five runs (the table); pending stages
  2 and 3.
- Decisions: D2 amended 2026-11-25 by the author (keep 5,400 s); pairing accepted
  2026-11-26 by the author; D1 after stage 2.
- Review: –
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO0.3 (the Adam step profile); `git_commit()` reads HEAD at the end of a run,
  so a checkout moved mid-run records the wrong commit (seeds 42 and 44): a question for the
  PR.

## 2026-11-26: CO0.1 stage 2 (Gauss–Newton on seed 42; Adam at the long budget)
- Done: GN200-D at μ = 0, seed 42, caps 50 and 150, at B and at 5,400 s; Adam at 915
  epochs on seeds 42 and 43; `docs/optimisers/results/CO0.1.md`. Error 4 on seed 42:
  at equal time Adam 9.637e-3, GN cap 50 6.129e-3, cap 150 5.846e-3; at the long budget
  Adam 8.585e-3, cap 50 4.579e-3, cap 150 2.469e-3. The first long GN pair shared a run
  directory (same name, same second) and was void; rerun at the author's go.
- Tests: none new.
- Checks: after merging `origin/main` (CO1.2's `common::training_config`; `EPOCHS` moved
  into `Literals`): fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc` pass.
- Decisions: D1 proposed (cap 150); the long GN rerun, the author, 2026-11-26.
- Review: –
- Adam and Gauss–Newton: not touched (the merge keeps main's code with `EPOCHS` unset).
- Follow-ups: CO0.4 (the commit read at run start; one directory per run).

## 2026-11-27: CO0.1 stage 3; CO0.1 done
- Done: GN200-D at μ = 0, cap 150 (D1) on seeds 43–46 at B and 43–44 at 5,400 s; Adam
  seed 44 at 915 epochs; the final tables in `docs/optimisers/results/CO0.1.md`. Error 4,
  mean [min–max]: at equal time Adam 1.029e-2 [9.64e-3–1.105e-2], GN 6.341e-3
  [4.48e-3–1.008e-2] (GN lower on 4 of 5 seeds, level on 45); at 5,400 s Adam 9.160e-3,
  GN 4.044e-3 (lower on all three). No NaN in any valid run; three GN runs (cap 50 on
  seed 42 at both budgets, cap 150 on seed 43 at 5,400 s) have trial points whose φ
  overflowed to inf (1, 33 and 24 steps), all rejected (audit of 2026-11-27, results
  "Stability, every run"). Same-seed GN runs on cuda
  agree only to f32's last digits after the first step, and diverge from there (seed 43's
  long run ended above its equal-time run).
- Tests: none new.
- Checks: none since the merge (docs only).
- Decisions: D1 signed off 2026-11-26, cap 150 (given with stage 3's go through the
  coordinating session; the PR asks the author to confirm); GN pairing accepted with it.
- Review: –
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO0.3, CO0.4 (roadmap lines); for CO4.1, GN's run-to-run spread on cuda
  (results, stage 3).

## 2026-11-26: CO1.2 Gauss–Newton on Burgers and Darcy
- Done: `train_burgers` and `train_darcy` take `OPTIMIZER=adam|adamw|gauss-newton`, the
  `GN_*` variables with D12's literals (full batch, CG cap 100, the Hutchinson diagonal, 10
  probes, μ = 1e-4 for G1, `GN_WEIGHT_DECAY=0` for G0, `GN_BATCH_SIZE=200` for G0-200),
  `WEIGHT_DECAY`, `SEED`, `EPOCHS` (AdamW halving every `EPOCHS / 5`; the author,
  2026-11-26) and `TIME_BUDGET_S`; checkpoints every 25 epochs and `--resume`; `costs.json`
  with steps and passes (new for Darcy), `gn_steps.csv`. `examples/train/common.rs`, shared
  by the three examples (CO1.1's F5): `training_config`, `session`, `run_costs`;
  `train_poisson`'s copies replaced. `train_darcy` also gains `adamw`, which CO1.4 needs.
- Tests: `FnoResidual` on a rank-3 batch (½‖r‖² = (1/2B) Σ eᵢ², relative 1e-5).
- Checks: fmt, the three clippy runs, datagen clippy, `cargo test`, `cargo doc` pass, after
  the merge of `origin/main` too. Smoke (flex): Burgers G0 and G1, `RECIPE=petscml`, full
  batch, `TIME_BUDGET_S=1`: one step each, accepted (ρ 0.99), adjoint error 8e-7,
  `costs.json` 1 step, 31 forward, 17 backward passes. Darcy G0 (batch 100, CG cap 10; full
  batch does not fit flex on 16 GB): 10 steps, all accepted, test L² 0.162, 10 steps, 208
  forward, 76 backward passes. Resume (`5f5fa3e`): Burgers G0, `EPOCHS=27`, CG cap 5, killed
  after its epoch-25 checkpoint and resumed with no variable set, against the run
  uninterrupted: `metrics.csv` and `gn_steps.csv` bit for bit, weights' tensor data equal,
  `costs.json` equal but `resumes` (1). The final binary writes the smoke runs' configs (the
  merge's seven `None` `FNOConfig` fields aside).
- Decisions: `EPOCHS` added (the author, 2026-11-26).
- Review: plan review PASS (advisories: plan text amended, probe count fixed, CO1.3/CO1.4
  notes added to their lines, weights compared in constraint 1); code quality APPROVE with
  findings (F2, F3, F5, the minor ones and part of F1 fixed; F1's rest and F4 in the PR).
- Adam and Gauss–Newton: unchanged bit for bit: `train_burgers`, `train_darcy`,
  `train_poisson` (Adam) and `train_poisson OPTIMIZER=gauss-newton` (N = 20), two epochs on
  flex at `6ea636b` and `a87bf41`: `metrics.csv`, `gn_steps.csv`, configs and `costs.json`
  counts equal; `model_weights.bpk` equal but for Burn's random `param_id`s in its header.
- Follow-ups: CO1.3 (long-budget `EPOCHS`, G0-200's `EPOCHS` cap, grouping by config) and
  CO1.4 (full-batch Darcy on one A100), in their roadmap lines.

## 2026-11-27: CO0.4 Run provenance: the commit at the start, one directory per run
- Done: `train_burgers`, `train_darcy` and `train_poisson` read the commit first thing in
  `main` (before the session, new or `--resume`) and carry it in `common::Measured` to
  `costs.json`; a resumed run records the resuming session's commit, as before.
  `RunDir::create` makes `<name>_<unix_secs>` with `create_dir` and on `AlreadyExists`
  takes `<name>_<unix_secs>_<k>`, k = 1, 2, …; names are unchanged unless two collide.
- Tests: `runs::tests::create_twice_in_one_second_gives_two_directories` (three creates
  at one second: `run_100`, `run_100_1`, `run_100_2`).
- Checks: fmt, clippy (lib, examples, all targets, datagen all targets), `cargo test` (533
  passed), `cargo test --features datagen` (620 passed), `cargo doc` pass.
- Decisions: none; question for sign-off: the collided name's form (CO0.5 (1)).
- Review: plan review PASS with advisories (resume records the resuming commit, in the
  PR; `start_ms` follow-up, CO0.5); code quality APPROVE with findings (F1 `start_ms`,
  CO0.5 and the PR's question; F2 the full path to `git_commit` kept to leave
  `poisson.rs`'s imports to CO2.1; F3 as the plan review's advisory; F4 CO0.5 (2)).
- Adam and Gauss–Newton: unchanged bit for bit: `EPOCHS=2 train_burgers` on flex at
  `655fabc` and `fd05eb9`: configs and `plots.png` equal, `metrics.csv` equal but
  `epoch_time_s`, `costs.json` equal but the times and the commit, `model_weights.bpk`
  equal but Burn's random `param_id`s in its header (bytes 97–1710).
- Follow-ups: CO0.5 (`start_ms` on a collided name; `train_poisson3d`'s commit).

## 2026-11-27: CO2.1 The L-BFGS arm
- Done: `OptimizerConfig::Lbfgs(LbfgsArm)` (Burn's `LBFGSConfig`, lr 1, μ);
  `training/lbfgs.rs`, `train_epoch_lbfgs`: one `LBFGS::step` per epoch on the full batch
  (D4, more than one batch panics), its closure `FnoResidual`'s Φ plus ½μ‖θ‖² when μ > 0
  (D3, D13); `lbfgs_steps.csv` (Φ before and after, passes = closure evaluations, D7);
  the checkpoint's fifth section (Adam and Gauss–Newton files unchanged); `OPTIMIZER=lbfgs`
  in `train_poisson` (strong Wolfe, history 100, `max_iter` 20, μ 0; `LBFGS_HISTORY`,
  `LBFGS_MAX_ITER`, `LBFGS_MAX_EVAL`, `LBFGS_WEIGHT_DECAY`, `TIME_BUDGET_S`; run name
  `_lbfgs`); `costs.json` steps and passes. Results in `docs/optimisers/tasks/CO2.1.md`.
- Tests: eight new (convergence, pass counts, the μ term, mini-batch and replica refusals,
  config round trip, step-file sums, a bit-exact resume through the training loop).
- Checks: fmt, the three clippy runs, `cargo test`, `cargo doc`, datagen clippy and tests
  pass; the new tests and `gpu_parity` with `--features metal` pass. Flex smoke run (Φ 0.54 →
  0.019 in 3 epochs) and a `kill -9` resume of a 27-epoch run, bit for bit.
- Decisions: none taken; questions for D5/CO2.2: `max_eval` (Burn's default stalls strong
  Wolfe at `max_iter` ≤ 2) and the uncounted inner iterations.
- Review: plan review PASS (advisories fixed: a doc line, the plan's record of the runs, the
  constraint-1 comparison re-run on the final code); code quality APPROVE with findings
  (F2, F5's shadowing, F6, F7, F9 fixed; F1, F3, F4, F8 deferred; F10 kept, as a named
  struct would be dead code in two examples).
- Adam and Gauss–Newton: unchanged bit for bit: `train_poisson` Adam and Gauss–Newton runs on
  flex at `655fabc` and `bc1b290`, every run file compared (checkpoints decoded, `ParamId`s
  aside).
- Follow-ups: CO2.2's line (`max_eval` per cell; whether updates are needed); CO3.3's line
  (the code-quality review's F1, F3, F4, F8).

## 2026-11-27: CO1.5 Split `trainer.rs`'s tests
- Done: `training/trainer.rs`'s inline `mod tests` moved to `training/trainer/tests.rs`
  (`#[cfg(test)] mod tests;` left behind); `trainer.rs` 2,181 → 756 lines. The body is
  unchanged but for the dedent and rustfmt's rejoined lines; the raw JSON string's bytes kept.
- Tests: the 26 `training::trainer::tests` names, with and without `datagen`, equal before
  and after (list in `docs/optimisers/tasks/CO1.5.md`); all 26 pass.
- Checks: fmt, clippy (lib, examples, all targets, datagen all targets), `cargo test` (556
  passed), `cargo test --features datagen` (643 passed), `cargo doc` pass; metal not run (no
  backend-sensitive code).
- Decisions: none.
- Review: plan review PASS, no findings; code quality APPROVE, no blockers (F1–F3,
  test-content changes outside "unchanged", in CO1.6).
- Adam and Gauss–Newton: not touched (no code outside `#[cfg(test)]` changed).
- Follow-ups: CO1.6 (optional: the tests' submodules, `train_built` into the tests,
  shared fixtures).

## 2026-11-27: CO0.3 Cost profile of an Adam step; CO0.3 done
- Done: `examples/profile/adam_profile.rs`: CO0.1's Adam setting (stage 3, s = 64, p = 0,
  batch 20), the library's `train_epoch`, `evaluate` and `save_checkpoint` timed, then a
  copy of `train_epoch`'s loop timed by phase (loader, forward and loss, metrics, backward,
  scheduler, optimiser update, the epoch's host reads), unsynced (host) and synced
  (device). Its `bc26896` version builds on `main` and at `4541f02` (the fork); the fork
  build copies it in on the VM (plan, "VM runs"); since CM0.6 the branch calls
  `build_components`. VM runs A, B, C (alone, GPU 0): epoch 6.051 s on Burn 0.23 against
  1.699 s on the fork (3.56×); no host–device overlap on either (host-bound, or blocking
  per phase); forward 3.36×, backward 3.32×, update
  4.13×, evaluation 2.97×, checkpoint 1.02×; TF32 on 5.766 s against 5.705 s off.
  `docs/optimisers/results/CO0.3.md`.
- Tests: `rows_by_hand` (the per-phase table), `create_output_makes_missing_parents`.
- Checks: fmt, the three clippy runs, `cargo test`, `cargo doc` pass. Smoke on the Mac
  (metal; not results): runs to its report on both builds; inline copy −5.3 % (Burn 0.23)
  and −0.0 % (fork) against `train_epoch`.
- Decisions: none.
- Review: plan review FAIL on the VM commands (environment outside tmux; run C's
  `cubek.toml` restored before the run), fixed; code quality APPROVE with findings (the
  faithful line made conditional, phase arrays sized by `N_PHASES`, `Library` built once,
  a comment; named phase indices and a shared `examples/profile/common.rs` left, the
  latter because the fork build would need two files).
- Adam and Gauss–Newton: not touched (no library code).
- Follow-ups: the candidate fixes in `docs/optimisers/results/CO0.3.md` (kernel launch
  counts, fusion settings, a fused Adam, upstream report), none taken; each would move
  CO0.1's equal-time budget, so a new task needs the author's go.

## 2026-11-27: CO3.3 The SOAP arm and pilot (code; the pilot pending)
- Done: `OptimizerConfig::Soap(SoapConfig)` and `TrainingConfig::soap()`; `build_components`
  builds `SoapConfig::init()` where Adam's `ModuleOptimizer` is built, so SOAP runs Adam's
  loop, checkpoint and resume unchanged; SOAP with replicas panics (one device).
  `SoapConfig::log_first_refresh`: each factor's eigenvalues at the first refresh (f64
  Jacobi), with the count above f32's floor. `OPTIMIZER=soap` in `train_poisson` (D6's
  start: lr 1e-3 cosine, decoupled weight decay 1e-4, β (0.95, 0.95), f 10; run name
  `_soap`); `LEARNING_RATE`, `SOAP_FREQUENCY`, `SOAP_LOG_FIRST_REFRESH`, `WEIGHT_DECAY`
  (SOAP's, D13), `TIME_BUDGET_S`; `costs.json` steps from `metrics.csv`, one forward and one
  backward each (D7). `co0_1_runs.sh` takes `soap:<seed>:<lr>:<f>:<budget_s>`.
- Tests: five new (config round trip; a SOAP run with f = 2 killed and resumed equals the
  uninterrupted one bit for bit and differs from Adam's; replicas refused; Jacobi eigenvalues
  against a known spectrum; the floor count).
- Checks: fmt, clippy (lib, examples, all targets, datagen all targets), `cargo test` (629),
  `cargo test --features datagen` (717), `cargo doc` pass. Flex smoke run (3 epochs) and a
  `kill -9` resume of a 27-epoch run, bit for bit (weights but the `param_id` header).
- Decisions: none taken; questions: the first-refresh criterion for rank-deficient factors,
  and SOAP's cosine under the equal-time budget.
- Review: plan review PASS (advisories: doc wording, fixed); code quality APPROVE with
  findings (F1 SOAP's decay patched after the fact, fixed; F6 and doc wording fixed; F2, F3,
  F4, F8 follow-ups; F5, F7, F9 left).
- Adam, Gauss–Newton and L-BFGS: unchanged bit for bit: `tests/fno_bit_identity.rs`'s four
  dumps equal on `9b0337d` and `4d1a1bc`.
- Follow-ups: CO3.3's line (F2, F3, F4) and CO1.6's (F8); the pilot (VM).

## 2026-11-29: CO2.2 L-BFGS pilot
- Done: `docs/optimisers/co0_1_runs.sh` takes `lbfgs:<seed>:<history>:<max_iter>:<max_eval>:<budget_s>`
  (merges cleanly with CO3.3's `soap` arm); the four cells (history {10, 100} × `max_iter`
  {1, 20}, `max_eval` 10 and 25) ran on the VM 2026-11-28 at `b223ca0`, seed 42, B = 2,952 s.
  Error 4: H10-I1 2.560e-2, H100-I1 2.257e-2, H10-I20 1.932e-2, H100-I20 1.845e-2, against
  Adam 9.637e-3 and GN200-D 5.846e-3 at B. No stalls; Φ still falling at B everywhere.
  `docs/optimisers/results/CO2.2.md`. No Rust changes.
- Tests: none (no code); the script's parsing checked by hand, `bash -n`.
- Checks: `bash -n`, `cargo fmt -- --check`; the four VM cells and `predict_poisson` on each.
- Decisions: D5 signed off 2026-12-02: history 10, `max_iter` 20, `max_eval` 25 (H10-I20),
  strong Wolfe, lr 1, as proposed by the plan's rule, with the one-seed caveat recorded (the
  4.7 % to history 100 is unresolved).
- Review: plan review PASS (five advisories fixed); code quality skipped (docs and a run script).
- Adam and Gauss–Newton: not touched (the script's `adam` and `gn` arms unchanged).
- Follow-ups: CO4.1 sets `train_poisson`'s L-BFGS literals to D5 (D5's row). H100-I1 lost 24 % of B to checkpoints
  (1.9 GB every 25 epochs), recorded in the results; not a task unless D5 picks `max_iter` 1.

## 2026-12-02: CO0.5 Provenance leftovers of CO0.4
- Done: part (1). `RunDir::create` names a collided directory `<name>_<k>_<secs>` (the
  author's choice, 2026-11-27), replacing CO0.4's `<name>_<secs>_<k>`, so the last `_`
  segment is always the start second and `tracking::builder::start_ms` reads it unchanged;
  `create_at` is `pub(crate)`. Part (2), `train_poisson3d` reading the commit at the start,
  moved to laplace3d's CL4.3 (the author, 2026-12-02, at the L4 gate).
- Tests: `tracking::builder::tests::collided_run_exports_its_true_start_time` (new; on the
  old naming the start was 1,000 ms); `runs::tests::create_twice_in_one_second_gives_two_directories`
  now expects `run_100`, `run_1_100`, `run_2_100`.
- Checks: fmt, clippy (lib, examples, all targets, mlflow all targets, datagen all targets),
  `cargo doc`, `cargo test` (635 passed), `cargo test --features mlflow` (648 passed),
  `cargo test --features datagen` (724 passed); metal not run (no backend code).
- Decisions: none.
- Review: plan review PASS; code quality APPROVE with findings, no blockers (one owner for
  the start-second rule, e.g. `RunDir::start_secs`, left in the PR text).
- Adam and Gauss–Newton: not touched (directory names change only on a collision).
- Follow-ups: none. Directories named `<name>_<secs>_<k>` between CO0.4 and this task keep
  their names and still export a wrong start; none is known.

## 2026-12-02: CO3.3 The SOAP arm and pilot; CO3.3 done
- Done: the pilot (2026-11-28, `3773f50`) lost both lr 1e-3 cells to Burn's host `svd`
  (no convergence on rank-deficient first factors with exact zero rows). The author's answers
  (2026-12-02): the first-refresh criterion over the eigenvalues above f32's floor; SOAP's
  `EPOCHS` matched to the budget (269 = ⌊0.98 · 2,952 / 10.74⌋); the first basis by a host f64
  cyclic Jacobi eigendecomposition, sorted descending (D9 amended). `co0_1_runs.sh` takes
  `soap:<seed>:<lr>:<f>:<budget_s>[:<epochs>]`. The rerun at `23c787f` (VM, 2026-12-02):
  every cell 269 epochs inside B, none failed; error 4 5.364e-3 (1e-3, f 10), 6.048e-3
  (3e-3, 10), 6.868e-3 (1e-3, 50), 7.863e-3 (3e-3, 50), Adam 9.637e-3; largest ratio above
  f32's floor 6.99e5. `docs/optimisers/results/CO3.3.md`.
- Tests: `eigenbasis_of_rank_deficient_factors_with_zero_rows` (eight Grams on which Burn's
  `svd` failed), `eigen_of_a_known_spectrum` (replacing the eigenvalue-only test).
- Checks: fmt, clippy (lib, examples, all targets), `cargo doc`, `cargo test` (637) at
  `23c787f`; after merging `origin/main` (`8387943`), fmt, clippy all targets and `cargo test` (653) again;
  the four VM cells and `predict_poisson` on each. `--features datagen` not rerun (no
  `datagen` code changed).
- Decisions: D9 amended 2026-12-02 (the first basis by host f64 Jacobi); D6 proposed (lr 1e-3
  cosine, f 10, wd 1e-4, β (0.95, 0.95), `EPOCHS` matched to the budget), for sign-off.
- Review: plan review PASS (advisories fixed); code quality r2 APPROVE with findings, all
  fixed.
- Adam, Gauss–Newton and L-BFGS: unchanged bit for bit: `tests/fno_bit_identity.rs`'s four
  release dumps equal on `6eec53c` (main) and the branch.
- Follow-ups: CO4.1's line (SOAP's `EPOCHS` matched to the budget); CO3.3's line (F2, F3,
  F4: `log_first_refresh` removed once D6 is signed off).

## 2026-12-02: D6 signed off
- Done: D6 signed off by the author 2026-12-02 as proposed in #189 (CO3.3): lr 1e-3 cosine,
  f = 10, decoupled weight decay 1e-4, β (0.95, 0.95), `EPOCHS` matched to the budget (269 at
  B = 2,952 s). Caveat: one seed (42); the margin to lr 3e-3, f = 10 is 11 % (error 4
  5.364e-3 against 6.048e-3). Recorded in the roadmap's D6 row and status line (in CO2.3's PR).
- Decisions: D6 signed off. CO4.1 now waits only for D14.
- Follow-ups: CO3.3's F4 (`log_first_refresh` removed once D6 and D9 are settled) is
  unblocked.

## 2026-12-02: CO2.3 A deterministic L-BFGS resume test
- Done: the cause. Burn's `Linear` and `Conv1d` initialise their parameters lazily, at the
  first forward, from Flex's one process-wide RNG; parallel tests reseed it and draw from it,
  so `build_components`' seed does not fix the model. The resume equality never failed (the
  clones of a lazy parameter share one init); the check that three L-BFGS epochs lower the
  train L² fails for 9 of 40 forced inits, and failed once in 9 full parallel runs of the
  unchanged lib tests. The test's model now gets deterministic weights 0.3 sin(0.37 i + 0.2)
  (`params`/`with_params`, as `tiny_fno`). Plan and evidence `docs/optimisers/tasks/CO2.3.md`.
- Tests: `lbfgs_smoke_run_resumes_exactly` unchanged but for its start (no assertion
  weakened); 0 of 40 forced inits fail.
- Checks: fmt, clippy (lib, examples, all targets), `cargo doc` pass; 50 consecutive full
  `cargo test` runs at `df24659`, all passed (653 tests each); after F1, 5 more (653 each),
  fmt and clippy all targets. `--features datagen` and metal not run (test-only change, no
  `datagen` or backend code).
- Decisions: none.
- Review: plan review PASS with advisories (the tick after the 50 runs, done; `inner()`
  simplified; `grid_controls_1d` named in the PR); code quality APPROVE with findings, no
  blockers (F1 applied; F2–F5 notes, left).
- Adam, Gauss–Newton, L-BFGS and SOAP: not touched (no code outside `#[cfg(test)]`).
- Follow-ups: `models::fno::tests::grid::grid_controls_1d` (seen failing once) seeds the same
  RNG before a lazy init and checks the init's effect, so it likely shares the cause; the
  FNO's, for the library objective (CO2.3's roadmap line). Other tests that seed Flex's RNG
  and assert on an init's quality may share it.

## 2026-12-03: CO1.3 The Burgers 2 × 2; CO1.3 done
- Done: the plan and `docs/optimisers/co1_3_runs.sh` (#169); 50 runs on the VM at
  `9290193`, no failures: stages 1 and 2 (2026-11-27), the seven cells at equal time, seeds
  42–46, T = 1,198.9 s (A1's mean); stage 3 (2026-12-02/03), the long budget 6T for A1, A0,
  C0, G0 and G0-200 on seeds 42–44. Results `docs/optimisers/results/CO1.3.md`: D10
  reproduced (A1 1.05e-3, ratio 0.75); PETScML's gap A1 → G0 4.9× at T and 5.0× at 6T
  (3.4× on the best so far), of which the weight decay (A1 → A0) none and the optimiser
  (A0 → G0) all; G0 reaches A1's 6T error 8.1× sooner; G1 (μ = 1e-4) trapped at 1.02e-2 and
  C1 (coupled L2) at 8.38e-3; G0-200 ≈ G0 at a fifth of the oracle calls; C0 beats A at T
  (1.6×), level at 6T.
- Tests: none (no code); the script dry run with stubs; every run's configs checked
  against its cell.
- Checks: `bash -n` on the script; the side-by-side check 0.12 % (3 % allowed).
- Decisions: stage 3 without G1 and C1 (the author, 2026-12-02; a departure from D2 and
  §3.1, recorded in the roadmap's CO1.3 line), on their plateaus at equal time.
- Review: plan review PASS with findings (fixed but two, in the PR); no code-quality
  review (no code).
- Adam and Gauss–Newton: not touched (no library or example code).
- Follow-ups: the verdict's wording against §3.1's "an order of magnitude" (the plan's open
  question 3, for sign-off with the PR); the whole-device peak-memory sampling most likely
  caught other processes in 16 of the 50 runs, so CO1.4 samples the run's own process
  (the roadmap's CO1.4 line).

## 2026-12-04: CO1.6 Tidy `trainer/tests.rs`; CO1.6 done
- Done: `training/trainer/tests.rs` (1,613 lines) became `trainer/tests/mod.rs` (helpers,
  `train_built`, the fixtures `temp_root`, `tiny_components`, `PoissonFixture`,
  `save_tiny_configs`) and the modules `components`, `train_paths`, `poisson`, `resume`,
  `replicas`, `gauss_newton`, `lbfgs`, `optimizers`, `schedule_and_loss` beside
  `incremental`; `save_configs` given a real data config (six sites); the `M = FNO<R>`
  default dropped from `TrainingComponents`; `train_fno_none_matches_identity_path` named
  `train_none_matches_identity_path`.
- Tests: the same 36 by name (but the rename), every assertion line unchanged; all pass.
- Checks: fmt, clippy (lib, examples, all targets, datagen), `cargo test` (749 passed),
  `cargo test --features datagen`, `cargo doc`.
- Review: plan review PASS (two advisories applied); code quality APPROVE with findings, no
  blockers (F1, F3, F4 applied; F2, two explicit `build_components` calls that reuse
  `n_test`, left).
- Adam, Gauss–Newton, L-BFGS: unchanged bit for bit: `tests/fno_bit_identity.rs`'s four
  release dumps equal on `3485606` (main) and the branch.
- Follow-ups: none.

## 2026-12-07: Follow-up from replication's P0 gate (flaky test)
- `training::lbfgs::tests::strong_wolfe_converges_on_a_small_problem` (CO2.1) failed once
  in `cargo test` while a release build ran in parallel (replication CP0.4a, 2026-12-04);
  it passed alone three times and in the rerun. Cause not checked. Passed to this objective
  by the author's sign-off of replication's P0 gate (D10, Q3, 2026-12-07), for the next
  task that touches `training/lbfgs`.

## 2026-12-09: O0 gate
- Done: gate report `docs/optimisers/gates/O0.md`, from existing results (no new runs):
  every condition met (CO0.1's five-seed reference arms, B = 2,952 s and E = 915, D1, CO0.2's
  step profile). Thermo-nuclear review of O0's PRs: BLOCKED on duplication in the two
  profiling examples (B1–B3) and four findings (F1–F4); report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O0-gate.md` (git-ignored).
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: signed off by the author 2026-12-09, all four as recommended: Q1 gate closed,
  D1 (cap 150) confirmed; Q2 the proposal's three corrections (O4 at about 69 GPU-h with
  D13, Adam about 17 passes per second, same-seed GN runs on cuda independent draws), draft
  0.2 with an Appendix A line; Q3 no fix for Burn 0.23's Adam slowdown before O4, revisit
  after O4, an upstream report only at the author's go; Q4 the profilers frozen as CO0.2's
  and CO0.3's tools, CO0.6 added, no `build.rs` stamp, the run-script advice as advice.
- Review: thermo-nuclear BLOCKED → questions for sign-off (no code in a gate PR).
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO0.6.

## 2026-12-09: O1 gate
- Done: gate report `docs/optimisers/gates/O1.md`, from existing results (no new runs):
  met on Burgers (D10 reproduced, A1 1.05e-3; the 2 × 2 at both budgets, G1 and C1 not at
  6T; the weight decay none of PETScML's 4.9–5.0× gap), not on Darcy (CO1.4 not run).
  Thermo-nuclear review of O1's PRs: BLOCKED on the run lifecycle copied in the five
  training examples (B1) and the optimiser decided in each place (B2), and findings F1–F9;
  report `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O1-gate.md`
  (git-ignored).
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: signed off by the author 2026-12-09, all five as recommended: Q1 O1 closed,
  CO1.4 outside the gate (runs when the VM is free, stage 0 first); Q2 the verdict "the gap
  is the optimiser's, about 5×, not an order of magnitude", in §3.1; Q3 the four
  corrections, draft 0.2 with an Appendix A line; Q4 D14 at equal time, seeds 42–46,
  weight decay 0 only; Q5 CO1.7 after CO0.6, an optimiser tag on new run names, CO1.8 with
  the ignored settings cleared, not asserted, AdamW's step schedule kept, the duplicate
  activation enums (F7) passed to the library objective.
- Review: thermo-nuclear BLOCKED → questions for sign-off (no code in a gate PR).
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO1.4, CO1.7, CO1.8; F7 for the library objective's next tidy.

## 2026-12-09: O2 gate
- Done: gate report `docs/optimisers/gates/O2.md`, from existing results (no new runs):
  every condition met (CO2.1's arm trains, resumes bit for bit and counts its passes; CO2.2's
  pilot and D5). Thermo-nuclear review of O2's PRs: BLOCKED on three findings deferred since
  CO2.1 (two `Option`s for the second-order arm, the `run_loop` pass-through, the copied
  metrics forward); the flaky strong-Wolfe test read as CO2.3's cause; report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O2-gate.md` (git-ignored).
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: signed off by the author 2026-12-09, all four as recommended: Q1 O2 closed; Q2
  the proposal's three corrections (§7's L-BFGS line, R1, R2), draft 0.2 with an Appendix A
  line; Q3 CO2.4, first among the `training/` tidies; Q4 CO2.5 after CO2.4, CO4.1 sets
  `LBFGS_HISTORY=10` and `LBFGS_MAX_EVAL=25` explicitly, `RunDir::curve` refusing L-BFGS
  runs passed to the replication objective, the run script's double read as advice.
- Review: thermo-nuclear BLOCKED → questions for sign-off (no code in a gate PR).
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO2.4, CO2.5; for the replication objective, `RunDir::curve` and L-BFGS runs.

## 2026-12-09: O3 gate
- Done: gate report `docs/optimisers/gates/O3.md`, from existing results (no new runs):
  every condition met (CO3.2's SOAP passes §9's tests; CO3.3's arm trains the FNO and
  resumes bit for bit; its pilot and D6). Thermo-nuclear review of O3's PRs: APPROVE with
  findings, no blockers (no SOAP bit-identity case; `log_first_refresh` removable; the
  mode-product kernel twice, in soap and galore; stale text; the spike's dead fingerprint);
  report `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O3-gate.md`
  (git-ignored).
- Tests: none (docs only).
- Checks: none (docs only).
- Decisions: signed off by the author 2026-12-09, all three as recommended: Q1 O3 closed; Q2
  the proposal's three corrections (§7's SOAP line, R3, §5.4's D9 as taken), draft 0.2 with
  an Appendix A line; Q3 CO3.4 (the `soap_epoch` bit-identity case first), O4 logs no
  spectra, the shared mode-product kernel, galore's stale doc and `SVD_SWEEPS`' home, a
  zero-row rank-deficient test for galore's `svd` and a `NeuralopAdamW` bit-identity case
  passed to the library objective, SOAP's device refusal with CO1.7. CO4.1's line records
  what #202 must take in before it runs, and CO2.4 before any other `training/` change.
- Review: thermo-nuclear APPROVE with findings.
- Adam and Gauss–Newton: not touched.
- Follow-ups: CO3.4; the library objective's items above. With this gate O0–O3 are closed.

## 2026-12-09: CO2.4 A deterministic strong-Wolfe test
- Done: the cause. Not reproduced: 200 forced inits of the unchanged test (the RNG reseeded
  between `init` and the first forward) all pass, far from every threshold. The test does
  fail when its five strong-Wolfe steps reach the tiny model's f32 floor, where no step can
  lower Φ: CO2.3's weights (scale 0.3) do so after two steps, every time; at scale 1 none of
  ten phases does. Read as a rare init under parallel load (not a contiguous stream from any
  seed); not proven, and the fix removes the RNG either way. The L-BFGS tests' `run` now
  starts from `deterministic_weights` at scale 1, without `device.seed(7)` (which also
  reseeded the RNG other tests share). One in-crate helper, `training/fixtures`, generic
  over `Module`, with a `scale` (CO2.3's callers pass 0.3, their weights unchanged).
  `tests/gauss_newton_common::tiny_fno` stays (another crate), naming its twin. Plan and
  evidence `docs/optimisers/tasks/CO2.4.md`.
- Tests: no assertion changed; the five L-BFGS tests passed in all 50 full runs.
- Checks: fmt, clippy all targets, `cargo doc` pass; 50 consecutive full `cargo test` runs
  (debug, flex, this Mac, `6d889b6`): 44 clean, 6 failed only
  `training::trainer::tests::mixed_precision::mixed_losses_track_f32` (4) or
  `training::incremental::tests::step_changes_layer_0_only` (3), both pre-existing (`main`'s
  CI runs 48341992158, 47378672713). `fno_bit_identity` (release) dumps `cmp`-equal
  to `main`'s (`427f0c3`), 4 of 4. `--features datagen` and metal not run (test-only change).
- Decisions: the acceptance amended, signed off 2026-12-09 by the author: "the strong-Wolfe
  and L-BFGS tests pass in all 50 full runs; the other failures (`mixed_losses_track_f32`,
  `step_changes_layer_0_only`) are pre-existing"; a separate library task makes those two
  deterministic.
- Review: plan review PASS with advisories (all applied); code quality APPROVE with findings,
  no blockers (2.1, the helper's two `optim/` copies, with 4.1 and 6.1: CO2.5 item 7; 7.2
  applied).
- Adam, Gauss–Newton, L-BFGS and SOAP: not touched (no code outside `#[cfg(test)]`).
- Follow-ups: CO2.5 item (7); the two library flakes (the library objective's task).

## 2026-12-10: CO0.6 The O0 tidy
- Done: the O0 gate review's four items. (1) B1: `gn_profile`'s `counts` adds the warm-start
  product only when CG does not stop on `ZeroRhs`, `ObjectiveEvaluations`' rule (the old
  rule panicked on such a step); the profiler otherwise frozen. (2) F1:
  `RunDir::start_secs` reads the `<name>[_<k>]_<secs>` rule `create` writes;
  `tracking::builder::start_ms` calls it; `create_at` private again. (3) F2: `EPOCHS` read
  once in `common::training_config` (the five examples pass their literal); the guard
  in the `hybrid` arm only, so `train_poisson`'s Gauss–Newton takes `EPOCHS` as its cap
  (Q1 below); `poisson.rs`'s and `common.rs`'s docs say which arms read it. (4) F3: the
  commit read once, first in `common::session`, returned with the session. Plan
  `docs/optimisers/tasks/CO0.6.md`.
- Tests: `gn_profile`'s `counts_warm_zero_rhs_makes_no_product` (failed on the old rule);
  `runs`' collision test checks `start_secs`, and `start_secs_is_none_without_a_stamp`;
  `tracking`'s collided-export test unchanged in its assertions.
- Checks: fmt, clippy (lib, examples, all targets, `mlflow` and `datagen` all targets),
  `cargo doc`, `cargo test`, `cargo test --features mlflow --lib`, `cargo test --features
  datagen`: all pass (this Mac, flex). Metal not run (no tensor code changed).
- Decisions: Q1 (the guard's home) signed off 2026-12-10: (a), as recommended: the EPOCHS guard stays in the hybrid arm only; plain Gauss-Newton in train_poisson takes EPOCHS as its cap like every other example.
- Review: plan review PASS with advisories (all applied); code quality APPROVE with
  findings, no blockers (F-2, F-3, F-4 applied; F-1, `Session` a struct, is CO1.7 item 6).
- Adam and Gauss–Newton: unchanged bit for bit: `fno_bit_identity` (release) dumps
  `cmp`-equal to `main`'s (`5323068`), 4 of 4; the three configs and the run name of every
  training example byte for byte equal to `main`'s with no variable set, with `EPOCHS=2`,
  and for Gauss–Newton, hybrid, L-BFGS, SOAP and AdamW cells (21 cells; 4 more refused on
  both, hybrid with `EPOCHS` by the moved guard); the one
  difference by design, `train_poisson` Gauss–Newton with `EPOCHS=7`, refused on `main`,
  now 7 epochs. `costs.json`'s `git_commit` is HEAD (`train_burgers`, `EPOCHS=1`).
- Follow-ups: CO1.7 item 6 (`Session` a struct).

## 2026-12-10: CO3.4 The SOAP tidy
- Done: the O3 gate review's five items, in order. (1) F1: `soap_epoch` in
  `tests/fno_bit_identity.rs` (the tiny model, three batches of 2, refresh frequency 2: the
  first basis, two steps, one refresh). (2) F2: `SoapConfig::log_first_refresh`,
  `log_spectra`, `host::spectrum_summary` and its test removed, with `SOAP_LOG_FIRST_REFRESH`
  in `examples/train/common.rs`, its docs, `training/config.rs`'s assert and
  `co0_1_runs.sh`'s setting. (3) F4: `Cargo.toml`'s `linalg` comment (GaLore's `svd` now),
  `spikes/linalg/REPORT.md`'s D9 amendment, `poisson.rs`'s "until CO3.3's pilot" and "D6's
  starting point". (4) F5: `spikes/linalg/src/bin/fingerprint.rs` deleted, with the spike's
  description, its now unused `ndarray` and the CLAUDE.md line. (5) F6: `host::EIGEN_SWEEPS`,
  the stop at the limit stated against GaLore's panicking `JACOBI_SWEEPS`. Also the review's
  §4 note: `SoapConfig`'s f32 fields documented as frozen. Scope widened beyond `optim/soap/`
  by the author (answer (a), 2026-12-10) to the lines in `training/config.rs`'s test and the
  examples; no trainer logic changed. Plan `docs/optimisers/tasks/CO3.4.md`.
- Tests: `soap::tests::co3_3_config_with_log_first_refresh_loads` (an old config loads);
  `spectrum_summary_counts_the_resolved_eigenvalues` removed with its function.
- Checks: fmt, clippy (lib, examples, all targets; `datagen` all targets in the plan
  review), `cargo test`, `cargo test --features datagen` (plan review), `cargo doc`,
  `cargo check -p linalg-spike --bins`: all pass (this Mac, flex). Metal not run (no tensor
  code changed).
- Decisions: none; the scope question answered (a) by the author.
- Review: plan review PASS (advisories: the plan's wording of the load test, fixed; the GaLore
  items are the library objective's, O3 gate Q3 (c)); code quality APPROVE with findings, no
  blockers (F1 the spike's unused `ndarray`, F2 the `EIGEN_SWEEPS` doc, F3 the case's comment:
  all fixed).
- Adam, Gauss–Newton, L-BFGS and SOAP: unchanged bit for bit: `fno_bit_identity` (release)
  dumps `cmp`-equal to `main`'s (`e3f89aa`, with this branch's test file), 8 of 8,
  `soap_epoch` included; checked again by the plan review.
- Follow-ups: none new.

## 2026-12-10: CO1.7 The examples' run lifecycle
- Done: the O1 gate review's B1, B2, F1, F9 and CO0.6's F-1, in `examples/train/` and
  `docs/optimisers/` only. (1) `common::create_run` (name, directory, configs), `Data` and
  `Data::load`, `train_and_save` (the timed replicas, `build_components` and
  `train_components`, the upload bytes, `costs.json`, the save tail); the five examples keep
  their data, model literals and name stems. (2) `common::Arm`, the optimiser, parsed once
  from `OPTIMIZER` and recovered from a saved config (`Arm::of`), behind `training_config`,
  `run_costs`, `reopen` and the run-name tag (`_adamw` new; `_gn`, `_hybrid`, `_lbfgs`,
  `_soap`, `_nadamw` as before). (3) `Literals::gn` an `Option` (`poisson3d`'s placeholders
  gone), `Literals::plain_arms`, the allowed arms derived from both. (5)
  `docs/optimisers/train_vars.sh`: `co0_1_runs.sh` and `co1_3_runs.sh` unset every
  upper-case literal of `examples/train/` and `src/` (the old lists missed
  `MIXED_PRECISION`, `LOSS_SCALE`, `INCREMENTAL*`, `FNO_PRESET`, `PROBLEM`). (6) `Session`
  a struct. Item 4 (F8, `training/` tests) moved to CO2.5 (Q1). Plan
  `docs/optimisers/tasks/CO1.7.md`.
- Tests: none new (examples carry none); the comparisons below.
- Checks: fmt, clippy (lib, examples, all targets, `mlflow` all targets, `datagen` all
  targets), `cargo doc`, `cargo test` (819 passed), `cargo test --features datagen` (928
  passed, the plan review), `bash -n` on both scripts: all pass (this Mac, flex). Metal not
  run (no tensor code changed).
- Decisions: Q1 signed off 2026-12-10: (a), item 4 to CO2.5.
- Review: plan review PASS with advisories (the stdout order before MLflow's `finish`;
  `reopen` truncating only its arm's step file; `plain_arms` silently ignoring others, now
  asserted; this entry). Code quality APPROVE with findings, no blockers: F4 (the assert)
  and F6 (`train_vars.sh` never clears `PATH`, `HOME`, `LD_*`, `CUDA_*` …) fixed; F1, F2,
  F3, F5 are CO1.9; F7 (the copies `mod common;` forces) and F8 (`Data`'s sidecar times by
  struct update; a method would be dead code in three examples) left as they are.
- Adam, Gauss–Newton, L-BFGS and SOAP: unchanged bit for bit: no `src/` or `tests/` change;
  `fno_bit_identity` (release) dumps `cmp`-equal to `main`'s (`fee93a8`), 8 of 8; the three
  configs of every training example byte for byte equal to `main`'s in 30 cells (no
  variable, every `OPTIMIZER` each takes, seeds, presets, subsets, mixed precision,
  incremental; refusals identical, 7 cells), run names equal but for `_adamw` on AdamW;
  `EPOCHS=1` Burgers and Poisson n = 65 runs: `metrics.csv` equal but `epoch_time_s`,
  normalisers equal, `costs.json` equal but times and commit; a Burgers resume equal.
- Follow-ups: CO1.9 (F1, F2, F3, F5); CO2.5 item 8 (F8 of the O1 gate); `co1_4_runs.sh`
  (#195's branch) keeps its own `env -u` list until it sources `train_vars.sh`.

## 2026-12-10: CO2.5 The second-order arms tidy
- Done: the O2 gate review's B1–B3, F2, F3, F5, CO2.4's 2.1 and the O1 gate's F8, in
  `training/`, `runs/` and `optim/gauss_newton/`'s tests. (1) `trainer::SecondOrder`
  (`GaussNewton`, `Lbfgs` with its arm), `TrainingComponents::second_order`; `runs::SecondOrderState`,
  `OperatorCheckpoint::second_order`, `CheckpointExtras::second_order`, the tail's positions
  kept; one resume match (`resume_second_order`), one epoch dispatch match. (2) After
  CM1.9b1's removal of `run_loop_with`, `StepSinks` replaced by one sink over
  `runs::StepRow`, `RunDir::append_step`; `training_loop` the public wrapper that drops the
  rows. (3) `step::batch_metrics`. (4) `runs::StepFilePasses` (was `GnPasses`) and
  `sum_passes` in `runs/csv.rs`, `with_metrics_forwards` the rule once. (5)
  `second_order_resumes_exactly`, the resume tests' one driver; `interrupt_at` writes step
  rows. (6) D4 asserted in `build_components`; the docs name both step files. (7)
  `optim::gauss_newton::deterministic_weights` and `TINY_WEIGHT_SCALE`. (8) One generic
  half-residual helper; `assert_weights_within`. Scope change (the author, 2026-12-10):
  `Literals::lbfgs` to CO1.9, no change in `examples/train/`. Plan `docs/optimisers/tasks/CO2.5.md`.
- Tests: `second_order_state_keeps_its_tail_position` (the tail against `GaussNewtonState::to_bytes`
  and Burn's `LBFGS::into_bytes`; a file with both refused), `resume_second_order_needs_one_kind`,
  `lbfgs_mini_batches_panic_at_build`; the two replica panics now build L-BFGS with a full
  batch (D4 fires first otherwise; what they test unchanged).
- Checks: fmt, clippy (lib, examples, all targets, `datagen` all targets), `cargo doc` (no
  warnings), `cargo test` (830 passed), `cargo test --features datagen`: all pass (this Mac,
  flex). Metal not run (no tensor operation changed).
- Decisions: Q1 and Q2 answered (a) by the author 2026-12-10: `runs::GnPasses` (unused, kept
  as the author chose) and `gn::training_passes` until CO1.9; the fixtures wrapper until CO1.8.
- Review: plan review PASS with advisories (the rustdoc links, the D4 doc's wording, the
  changed mismatch message: fixed or recorded); code quality APPROVE with findings, no
  blockers (the first-order arm's catch-all, the wrapper's follow-up, the pass rule's link,
  `encode`'s match, doc reflow: fixed; `GnPasses` unused: kept by the author's answer; the
  rule's home in `runs/`, the repeated names, the step-file literals: left).
- Adam, Gauss–Newton, L-BFGS and SOAP: unchanged bit for bit: `fno_bit_identity` (release)
  dumps of this branch `cmp`-equal to `main`'s (`32cc477`, its own file), 8 of 8,
  `gauss_newton_epoch` and `lbfgs_epoch` included; checkpoint bytes by the layout test.
- Follow-ups: CO1.9 items 5 and 6 (`Literals::lbfgs`; the old pass names); CO1.8's sentence
  (the fixtures wrapper).

## 2026-12-10: CO1.9 The examples' common, second pass
- Done: CO1.7's code-quality review F1, F2, F3, F5, and CO2.5's item 6 (moved here by the
  author, 2026-12-10), in `examples/train/` and `docs/optimisers/` only (and CLAUDE.md's
  Layout line). (1) `create_run` and `reopen` each return a whole `Session`, the commit read
  first in each; `session` picks one; the examples' `new_run` return a `Session`. (2)
  `Measured` and `run_costs` retired for `passes` and `initial_eval_time_s`; `RunCosts`
  built once in `train_and_save`, `metrics.csv` read once. (3) `examples/train/common/` as
  `mod.rs` (docs, `env_var`), `config.rs` (literals, `Arm`, `training_config`,
  `incremental`), `run.rs` (the lifecycle, the costs). (4) The author's rule: `validate`
  does not call `one_device_only` (only `replicas` and `build_components` do, after the data
  loads), so `train_poisson`'s assert stays before the data loads, its body
  `one_device_only()` (Q1 (a)). (5) `LbfgsLiterals`; `lbfgs` and `soap` take their own
  literals, as `gauss_newton`. (6) After CO2.5 merged: `passes` through
  `StepFilePasses::with_metrics_forwards`, and the aliases `runs::GnPasses` and
  `training::gn::training_passes` deleted (Q2, 2026-12-10). Plan `docs/optimisers/tasks/CO1.9.md`.
- Tests: none new (examples carry none); the comparisons below.
- Checks: fmt, clippy (lib, examples, all targets, `mlflow` all targets, `datagen` all
  targets), `cargo doc`, `cargo test` (827 passed), `cargo test --features datagen` (936
  passed, the plan review): all pass (this Mac, flex); after merging `main` and item 6, fmt,
  clippy (lib, examples, all targets), `cargo doc`, `cargo test` (830 passed, `fno_bit_identity`
  among them). Metal not run (no tensor code).
- Decisions: Q1 signed off 2026-12-10: (a), the library's `one_device_only()`; "derived
  from `Arm`" dropped, as `Arm` does not cover incremental training, mixed precision or the
  squared loss.
- Review: plan review PASS (advisories: the refusal's new text, recorded in the plan; a long
  doc line, fixed; the commit now read in `create_run`, still before any data loads; this
  entry). Code quality APPROVE with findings, no blockers: F1 (`lbfgs` and `soap` helpers
  and the batch-size match) and F4 (`metrics.csv` read twice, `initial_eval_time_s`'s bool,
  doc lines) fixed; F2 (`hybrid_adam_epochs` beside `gn`) is CO1.10; F3 recorded in the
  plan; F5 (the roadmap's item count) fixed.
- Adam, Gauss–Newton, L-BFGS and SOAP: unchanged bit for bit: `src/` only loses two aliases;
  42 cells against `32cc477` (30 with the three configs byte for byte and run names equal,
  12 refusals equal); Burgers `EPOCHS=1` and its resume: `costs.json` equal but times and
  commit, `metrics.csv`'s values equal; L-BFGS, Gauss–Newton and SOAP `train_poisson` at
  N = 50, `EPOCHS=1`, small caps (the plan): configs, `costs.json` and the step files equal
  but times. The one intended difference: `train_poisson`'s two-device refusal (cuda only,
  not run).
- Follow-ups: CO1.10 (`hybrid_adam_epochs` into the Gauss–Newton literals).

## 2026-12-10: CO1.8 The training config tidy
- Done: the O1 gate review's F2–F5 and CO2.5's Q2 (a). (1) `TrainLoss::objective`, an
  exhaustive match; `BatchObjective` carries the `&TrainLoss`; `TrainingConfig::squared_loss()`
  deleted. (2) `StepLoss::rel`, the per-sample relative L², computed once: `l2_sum` is its
  `sum()`, what `Reduction::Sum` applies, and the squared loss its squares' mean;
  `squared_rel_l2` kept as the tests' oracle only. (3) The decay's owner: Adam and AdamW take `weight_decay`, every other arm its
  config's, and new Gauss–Newton and L-BFGS runs record 0 in `weight_decay` (Q1 (c));
  `gauss_newton()`, `lbfgs()` and `soap()` exhaustive. (4) `loss` and `lr_schedule` documented as the Adam path's;
  `without_unused_adam_settings()` clears them for a run with no Adam epochs (Gauss–Newton
  without `adam_epochs`, L-BFGS), applied by `common::create_run` before `save_configs`.
  (5) Every caller on `optim::gauss_newton::deterministic_weights` with `TINY_WEIGHT_PHASE`;
  the `training::fixtures` wrapper and re-export deleted. Plan `docs/optimisers/tasks/CO1.8.md`.
- Tests: `train_loss_objective_is_each_loss_bit_for_bit`, `forward_loss`'s oracle on `rel`,
  `without_unused_adam_settings_clears_only_off_the_adam_path`; the existing
  `squared_loss_steps_on_the_squared_objective` (bit for bit against the recomputed loss).
- Checks: fmt, clippy (lib, examples, all targets, `datagen` all targets), `cargo doc`,
  `cargo test` (832 passed), `cargo test --features datagen` (941 passed): all pass (this
  Mac, flex). Metal not run (no new tensor operation: the same ops in the same order).
- Decisions: question 1 signed off 2026-12-11: option (c) (record 0 in new Gauss–Newton
  and L-BFGS configs, no accessor), after checking that no reader groups or labels runs by
  `train_cfg.weight_decay`.
- Review: plan review PASS (advisories fixed, one is question 1). Code quality APPROVE with
  findings, no blockers: F4, F6, F8 fixed; F1/F2 question 1; F2's other half and F3 declined
  with reasons (the plan's Outcome).
- Adam, Gauss–Newton, L-BFGS and SOAP: unchanged bit for bit: `fno_bit_identity`'s 8 dumps
  (release) `cmp`-equal to `ae7ca89`'s. The intended differences, run files of new runs only: a new
  Gauss–Newton or L-BFGS run saves `weight_decay: 0`, and of `train_navier_stokes` or
  `RECIPE=petscml train_burgers` also `loss: null`; old runs load unchanged.
- Follow-ups: none.

## 2026-12-14: CO1.10 The Gauss–Newton literals
- Done: CO1.9's code-quality review F2 (CO1.7's F4): `hybrid_adam_epochs` moved from
  `Literals` into `GnLiterals` (`None`: no `hybrid`), so an example cannot name a hybrid
  run's Adam epochs without Gauss–Newton's literals; `Arm::allowed` and `training_config`
  read it there; the five examples updated. `examples/train/` only. Plan
  `docs/optimisers/tasks/CO1.10.md`.
- Tests: none new (examples carry none); the comparison below.
- Checks: fmt, clippy (lib, examples, all targets, `datagen` all targets), `cargo doc`,
  `cargo test` (844 passed): all pass (this Mac, flex). `cargo test --features datagen` not
  run (no `src/` or `tests/` change). Metal not run (no tensor code).
- Decisions: none.
- Review: plan review PASS (advisories: this entry and the tick). Code quality APPROVE, no
  blockers: N1 (a `matches!` for the hybrid check) declined, as rustfmt spreads it over more
  lines than the original; N2 (an `Option` `allowed` guarantees is `Some`) no action, the
  same contract as `gn_lit()`.
- Adam, Gauss–Newton, L-BFGS and SOAP: unchanged bit for bit: no `src/` change; 49 cells
  against `2358909` (debug, the run scripts' variables cleared, each run stopped once its
  configs are written): every example × every `OPTIMIZER` (unset, the seven arms, an unknown
  one), hybrid with `EPOCHS` or another `GN_BATCH_SIZE`, the `GN_*` variables, Burgers'
  `RECIPE=petscml`: 21 with the three configs byte for byte and run names equal, 28 refusals
  equal. No training run or resume: `run.rs` untouched and the configs fix the training.
- Follow-ups: none.

## 2026-12-21: Amendment: O6, second-order optimisers across GPUs (draft 0.3)
- Done: the author's request of 2026-12-21. Proposal draft 0.3: Section 14 (Gauss–Newton's
  batch products over the VM's two A100s on replication CP4.4a's chunks, a host thread per
  device, parameter-sized vectors the only traffic, CG and the state on the first device;
  L-BFGS's closure if D18 is taken; SOAP out of scope), Sections 1.2, 1.3, 6–10 and 12,
  risks R9–R11. Roadmap: milestone O6, tasks CO6.1, CO6.2a, CO6.2b, CO6.3 and CO6.4,
  decisions D15–D19. Docs only.
- Tests: none (docs).
- Checks: none run (no code); numbers and file references checked by an independent agent.
- Decisions: D15–D19 open.
- Review: an independent reviewer read the amendment (rounds and fixes in the PR).
- Follow-ups: none.

## 2026-12-21: D15–D19 signed off
- Decisions: D15–D19 signed off 2026-12-21 (the author), as recommended (proposal §12 and
  §14): O6 a milestone of its own; a host thread per device; parameter-sized vectors the
  only traffic, CG and the state on the first device, every device a whole copy of the
  split; CO6.4 by CO6.3's 1.2× rule, SOAP out of scope; §14.4's measurements. Next for O6,
  CO6.1 (the Mac).

## 2026-12-21: CO6.1 The sharded Gauss–Newton step
- Done: `GaussNewton::step_sharded(model, problems, shards, devices)`
  (`optim/gauss_newton/step/sharded.rs`): the model and a replica forked onto each other
  device, one problem and one chunk list per replica; each product's per-replica work (the
  residual and gradient, J_d v then J_dᵀ(J_d v), the Hutchinson probes, Φ's trials, the
  adjoint check) on a scoped host thread of its own (D16); one ε; the probes drawn at the
  full residual length and split by replica, Σ_d J_dᵀ z_d summed before squaring; CG, λ,
  backtracking and the state with the model (D17); no other device is `step_chunked`,
  unchanged (§14.5). `products.rs` gains `fd_step`, `jvp_chunks_at` and `adjoint_ratio`,
  which `jvp`, `jvp_chunks` and `adjoint_error_chunks` call (the same operations). Plan
  `docs/optimisers/tasks/CO6.1.md`; results `docs/optimisers/results/CO6.1.md`.
- Tests: `step/tests.rs`: `sharded_products_equal_the_chunked_ones_bit_for_bit` (g, J v,
  the Hutchinson diagonal, every CG iterate), `a_sharded_step_equals_the_chunked_step`
  (three steps: θ, the norms, CG, the passes and the state bit for bit; Φ 6.3e-8 relative,
  ρ 1.5e-7, the adjoint error 5.4e-8), `three_chunks_on_two_replicas_match_the_chunked_step`,
  `one_replica_is_step_chunked`, `step_sharded_needs_a_chunk_list_per_replica`;
  `tests/gauss_newton_fno.rs`: `a_sharded_fno_step_equals_the_chunked_step` and the
  `#[ignore]`d timing `sharded_step_host_time`.
- Checks: fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc` (this Mac,
  flex); the timing in release, four runs: threaded 1.17–2.12× faster than serial, θ bit
  for bit, so the threads do not serialise on Burn's autodiff locks (R11), not a speed-up
  estimate (one CPU, load 32–55). `datagen` not run (no `datagen` code); metal on the
  author's go at `5f468d1`: the `optim::gauss_newton` tests, `tests/gauss_newton_fno.rs` and
  `gpu_parity` passed, bit for bit as on flex (both replicas on Metal's one device).
- Decisions: none.
- Review: plan review (in the PR); code quality APPROVE with findings, no blockers: one
  model in and out (the step forks its replicas), the products' pieces shared, the Φ bound
  the plan's, `RelResidual` for chunks, fixed; the repeated step body and `step.rs`'s
  helpers to CO6.5.
- Adam and Gauss–Newton: unchanged bit for bit: `fno_bit_identity`'s 8 dumps (release) on
  `10a7fc6` `cmp`-equal to `main`'s (`877ba10`); the existing suite unedited but for
  `RelResidual`, which reads its sizes from the batch (the same for the existing batches).
- Follow-ups: CO6.5 (the sharded step on preconditioning CK1.1's shared step parts); CO6.2a
  takes a `GridResidual` per replica (its line amended).

## 2026-12-27: CO6.5 The sharded step on the shared step parts
- Done: one step body, `GaussNewton::step_on`, over a crate-private `StepProducts`
  (`step/chunks.rs`: the trait and `Chunks`, one device's chunks; `Replicas` in
  `step/sharded.rs`, across devices): the gradient and Φ(θ), the solve as a closure (primal or
  dual for `step_chunked_with`, primal for `step_sharded`), the shared tail (ρ, λ, the adjoint
  check, the report, the state). `step_sharded`'s repeated body and preconditioner rule are
  gone; it now also clears `output_step` and records the output refresh as the one-device
  step does (both inert for it). The output-space solve (and the output preconditioners)
  stays refused by `step_sharded`: its vectors are output-sized (D17; §14.6). Plan
  `docs/optimisers/tasks/CO6.5.md`.
- Tests: CO6.1's tests unedited and passing (the sharded step bit for bit against
  `step_chunked`, Φ 6.3e-8, ρ 1.5e-7, adjoint 5.4e-8 as before; the refusal); the dual and
  output-preconditioner tests (CK1.1, CK1.2a, CK1.5a) unedited and passing.
- Checks: fmt, clippy (lib, examples, all targets), `cargo test` (50 binaries), `cargo doc`
  (this Mac, flex). `datagen` and metal not run (no `datagen` code; no new tensor operation).
- Decisions: none; the dual solve's refusal recorded in the roadmap as the author's to reopen.
- Review: plan review PASS (advisories: the trait's name in the plan, fixed; this entry).
  Code quality BLOCKED (step.rs over 1,000 lines) → fixed (the products in `step/chunks.rs`,
  `curvature` counted by the solve) → APPROVE with findings (r2), follow-ups in the PR.
- Adam and Gauss–Newton: unchanged bit for bit: `fno_bit_identity`'s 8 dumps (release) on
  `6820ad5` `cmp`-equal to `main`'s (`cf8a99f`).
- Follow-ups: none in the roadmap; code-quality findings listed in the PR.

## 2026-12-27: CO6.2a Gauss–Newton across devices in the trainer
- Done: plain Gauss–Newton trains on Phase 9 T2's replicas. `one_device_only` drops it and
  names the Hybrid arm (switching from Adam across devices is out of scope) and the
  output-space solve (`step_sharded` refuses it). `train_epoch_gn` takes the replicas: each
  device draws the batch from its own loader, keeps its rows by `data_parallel::shard`, in
  chunks of `chunk_size`, with a `GridResidual` of its own (its decoder on its device), and
  `step_sharded` takes the step; a device with an empty shard sits the step out; the metrics
  forward, evaluation and checkpoints stay on the first device. `run_loop` builds Adam's
  `Peers` only without a second-order arm. `GridOperator` gains a `Sync` supertrait
  (`models/operator.rs`, the one line outside `training/`: the step shares a model with its
  device's thread; every model is `Sync`). Plan `docs/optimisers/tasks/CO6.2a.md`.
- Tests: `resumed_gauss_newton_parallel_run_matches_uninterrupted_run` (two replicas on one
  flex device, killed and resumed: metrics, weights and `gn_steps.csv` bit for bit),
  `gauss_newton_on_two_replicas_trains_as_one_device` (one step, within 1e-4),
  `chunked_shards_and_an_empty_shard_train_as_one_device` (bit for bit: the grouping of the
  sum is the one device's), `hybrid_with_replicas_panics`, `dual_solve_with_replicas_panics`;
  `gauss_newton_with_replicas_panics` replaced and `one_device_only_names_the_option`'s plain
  Gauss–Newton case changed, as plain Gauss–Newton on replicas is now allowed.
- Checks: fmt, clippy (lib, examples, all targets), `cargo test` (50 binaries), `cargo doc`
  (this Mac, flex). `datagen`, metal not run (no `datagen` code; no new tensor operation).
  cuda pending: a two-device step on the VM is CO6.2b's check (the VM unreachable).
- Decisions: none.
- Review: plan review PASS (advisories: the plan's bound wording, fixed; the poisson example's
  "one device" comment, CO6.2b's). Code quality APPROVE with findings: the chunked-shard test,
  the Hybrid message and the plan fixed; the shared per-device plumbing to CO6.2c.
- Adam and Gauss–Newton: unchanged bit for bit: `fno_bit_identity`'s 8 dumps (release) on
  `62f2303` `cmp`-equal to `main`'s (`cf8a99f`).
- Follow-ups: CO6.2c (the per-device plumbing shared).
