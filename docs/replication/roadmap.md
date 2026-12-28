# PETScML replication roadmap

The tasks of `docs/design/petscml-replication.md` (draft 0.5), Section 10, in the order they
are taken. The proposal is the full record: where a task's *Done when* and the proposal
differ, the proposal wins. Progress is logged in `docs/replication/progress.md`; each task's
plan is `docs/replication/tasks/<ID>.md`, written when it starts; each milestone's gate
report is `docs/replication/gates/<milestone>.md`; results in `docs/replication/results/`.

Status: **P0 runnable.** Draft 0.1 written 2026-12-03 and signed off the same day (D0–D8 as
recommended, the author). CP0.1 and CP0.3 can start at once (CP0.1 on the VM at the author's
go, CP0.3 on the Mac). CP0.3 done 2026-12-03 (`replication_plots`, the plateau
statistic; G0 seed 42 stalls 3 steps at the zero level, A1 none). CP0.1 done 2026-12-03
(`tools/petscml/`: PETScML `a253a8bf`, PETSc 3.25.6, JAX 0.12.1, PyTorch 2.14.1, locked;
smoke passed on the VM's GPU in f64, no fallback). CP0.2 done 2026-12-03 (`burgers_fno.py`,
D9; the VM probe: 10 steps each, 0.029–0.73 s a step, at most 1.3 GB; no plateau in 10
steps, R4). CP0.4 signed off 2026-12-04 and split; CP0.4a done 2026-12-04 (the initial
point in `RunCurve` and `replication_plots`: CP0.2's runs now plateau from step 0). CP0.4b done
2026-12-04 (`train_components` writes `initial.json` on a fresh run; constraint 1 shown by
the dumps and a short run). CP1.1 done 2026-12-04 (REF, TR-GN, LS-GN at D5's caps: best
test metric within a factor 2 of Fig. 1's legend, no plateau from our initialisation; an
epoch of a full-batch solver is one iteration, so not H4; H6 the lead; L-BFGS capped at
1,918 steps by PETSc 3.25.6's evaluation default). **P0 closed
2026-12-07** (`gates/P0.md`; D10; the proposal at draft 0.2). The L-BFGS rerun 2026-12-07:
10⁴ steps, best 7.11e-5 against the legend's 9.0e-5, no plateau; D3's verdict signed off
2026-12-07 as the other three's. CP1.3 done 2026-12-07
(`--init he`, a start at 2.97 like Fig. 1's: no plateau for TR-GN, LS-GN or L-BFGS, so H6
not supported by this draw; the outputs never near zero, so H7 not tested). CP1.5 done
2026-12-07 (one CSV-by-column reader in `runs/`, a run stopped mid-epoch reads, the layout
checked across languages by a writer-made fixture; no output change; the Metal check of
CP0.4b equal). CP1.4 done 2026-12-07 (`burgers_fno.py --solver ls-h`,
PETScML's exact-Hessian line search; 650 steps from CP1.1's initialisation: best 1.32e-4
against the legend's 1.2e-4, no plateau, a 4-epoch line-search stall; D3's verdict signed off
2026-12-07 as the other four's). CP2.5 (the zero-output start, D11) added 2026-12-08.
CP2.4a done 2026-12-08 (our oracle calls by PETScML's whole rule, objective evaluations
recovered from `gn_steps.csv`'s passes; CP2.4 split, CP2.4b from CO1.3's existing runs, the
author). CP2.4b done 2026-12-08 (`results/CP2.4.md`: H4 ruled out; our G0 tracks their
Gauss–Newton solvers step for step to 1e-3, plateaus of 2–6 steps in both code bases, our λ
ramp and their δ ramp the same mechanism). CP2.1 done 2026-12-08 (seeds 42–44 from `haiku`
and `he`, 18 runs: plateau 2–5 steps from `haiku`, 0–4 from `he`, the same at every seed and
shorter than Fig. 1's (from `haiku` in its order); the `haiku` start sits at ‖ŷ‖ / ‖y‖
0.03–0.09 with ‖fc2‖ at its drawn size, so H7's small projection never occurs; H6's seed
part not supported; GPU reruns not bit for bit). CP2.2 done 2026-12-08 (TR-GN's δ from PETSc's `-info` trial log, CG values per
accepted trial; 11 one-factor ablations, plateau 2–6 steps in every one: H1–H3 ruled
out from CP1.1's start). CP2.6 added and done 2026-12-08 (`runs/` tidied, the pass rule
beside the step; no output change). CP2.5 done 2026-12-08 (`--fc2-scale`; 16 runs at c =
1e-1 to 1e-4: plateau 1–4 steps, no stall at any c, the first step rebuilds `fc2`; H7
weakened). CP4.3 done 2026-12-08 (CP4.1 waived for the Rust code: the
Navier–Stokes loader, `fourier_3d.py` as `FNO<5>`, 6,558,377 parameters, its four unused
batch norms signed off; `train_navier_stokes`, a 5-epoch smoke on Flex, Metal's watchdog
killed it; the N5000 file's MAT format left to CP4.1). CP1.2 done 2026-12-09 (the hybrid of Fig. 2: best metric
within a factor 2 or better at every (solver, k); the short warm start's gain for LS-GN and
LS-H reproduced, the long one's loss not; D3's verdict signed off). CP2.3 done 2026-12-09
on Burgers (`results/CP2.3.md`: H5 supported as the mechanism of the 1–3-step plateau, the
gradient in G's flat directions with G misjudging its curvature, ended by the solvers' first
steps or one REF epoch; H6 through H5, f32 dropped; H7 not supported; Navier–Stokes' curvature
moved to CP4.2). CP2.7 (TR-H, Fig. 1's pink curve) added 2026-12-09 by the author and done
2026-12-09 (`--solver tr-h`; from Haiku's start best 4.09e-5 against the legend's 5.3e-5,
plateau 4 steps; from He's 2.60e-4, 4.9×, outside D3's factor 2; no exact-Hessian stall from
either start; D3's verdict signed off). CP4.1 started 2026-12-09, its *Needs: P2's gate* waived by the author (Navier–Stokes now the main test of the stall; CP2.3 and P2's gate in parallel): done 2026-12-09 (`navier_stokes_fno.py`; Fig. 3 read: TR-GN and L-BFGS stall 5–6 epochs at the top where REF and LS-GN do not (re-read 2026-12-10, CP4.2b: TR-GN 7, LS-GN 4, L-BFGS 15, REF 0); the N1200 file is the N5000 file's split, no conversion; the probe: REF one epoch, 0.37 s a step; L-BFGS 5 steps, 30–38 s a step; TR-GN and LS-GN 5 steps at chunk 20, about 1,000–1,250 s a step, about 69 GiB; so D5's 24 h cap binds for all but REF). **P1 closed 2026-12-10** (`gates/P1.md`; D12; the proposal at draft 0.3; CP4.5, the driver's harness, added after CP4.2). **P2 closed 2026-12-10** (`gates/P2.md`; D13; the proposal at draft 0.4: H5 the cause of TR-GN's and LS-GN's 1–3-step plateau, H1 and H6 contribute, H2–H4 ruled out, H7 ruled out on Burgers with Navier–Stokes pending; Fig. 1's long plateau not reproduced on Burgers, so CP4.2 carries it; P3 stays open, CP3.1 after CP4.2 and CP4.4; CP4.6 added before CP4.4). CP4.2 split 2026-12-10 (the author): CP4.2a, the first runs, done 2026-12-10 (`results/CP4.2a.md`: REF 50 epochs, L-BFGS 60 steps, TR-GN δ₀ 10 14 steps; H4's L-BFGS time at the top 8 steps against 6 epochs (15 re-read, CP4.2b); δ₀ 10 shortens TR-GN's plateau by one step; a TR-GN step 3.0 h at step 14, CG 34); CP4.2b, the runs to D5's 24 h cap, started 2026-12-10 (`tasks/CP4.2b.md`; Fig. 3 re-read from its vectors: the curves start at 0.568, x is epoch + 1, and the second-order curves stay at the top 4 (LS-GN), 7 (TR-GN) and 15 (L-BFGS) epochs, about twice ours; LS-GN to the cap, its D3 verdict signed off 2026-12-11; TR-GN δ₀ 0.2 all 25 steps, done 2026-12-12; REF to 500 epochs and L-BFGS to 24 h cancelled 2026-12-11; `results/CP4.2.md`, TR-GN's, REF's and L-BFGS's verdicts signed off 2026-12-14); CP4.2b done 2026-12-14; P2's ablations and H5 on Navier–Stokes moved to CP4.2c, parked (the author, 2026-12-14); the shared harness folded into CP4.5. CP4.6 done 2026-12-10 (`tasks/CP4.6.md`: the oracle-call rule beside the pass costs, `CgStop`'s `FromStr`, `cg_stop`'s two vocabularies in `RunCurve`'s docs; every output unchanged). CP4.5 done 2026-12-16 (`tasks/CP4.5.md`: `petscml_run.py`, the drivers' harness; one `--start <spec>`; `vm_env.sh`; the run names, every queue's driver calls, Burgers, `curvature.py` and Navier–Stokes REF unchanged on the Mac; Navier–Stokes TR-GN, LS-GN and L-BFGS on the VM equal to `main` but for TR-GN's `step_norm`, 1 ulp at two steps, accepted by the author 2026-12-16). CP4.4 started 2026-12-16 (`tasks/CP4.4.md`): the memory probe ran 2026-12-18 (`results/CP4.4.md`: batch 50 fits at 51,494 MiB, the full batch does not fit in one pass); D7 signed off 2026-12-18, the full batch accumulated over chunks of 50; CP4.4 split into CP4.4a and CP4.4b. CP4.4a done 2026-12-18 (`tasks/CP4.4a.md`: the chunked step, `GN_CHUNK`; every existing output unchanged). CP4.4b done 2026-12-22 (`results/CP4.4.md`: our Gauss–Newton stalls at 0.56 for all 13 steps within 24 h at seeds 42–44, AdamW does not; D22's re-scoping condition not met), and CP4.4 with it. CP4.4c done 2026-12-22 (`results/CP4.4.md`: about 90 % of a Gauss–Newton step is forward passes; TF32 and f16 save no time). **P5 added 2026-12-21** (the author's requests: why the Navier–Stokes stall happens; the proposal at draft 0.5, §5.1 and §7.1): CP5.1–CP5.10 below; D14–D19, D21, D22 and CP5.10 signed off 2026-12-21 (the author), as recommended; D20 decided the same day (f16 and TF32 to the library's M5, #320; CP5.8 removed); CP4.2c folded into P5 as CP5.9 (D19); CP5.2 closed unneeded (D15 (a)). CP5.3 done 2026-12-21 (`tasks/CP5.3.md`: `GN_LAMBDA_FIXED`, `SAVE_EPOCHS`, `INIT_WEIGHTS` and `navier_stokes_conditioning`, the code of CP5.6 and CP5.7; its PR merged `origin/main` after #319; every existing output unchanged). CP5.10 done 2026-12-27 (`tasks/CP5.10.md`: `replication_plots`' runtime figure, `<stem>_time.png`, in the twelve results files; the table and the two older figures unchanged). Next: P4's gate; P5's first arms (GN-200 and Adam, D21; reported in #337, which will add this figure), and CP5.1 on the Mac.

## How to read this file

- `- [ ]` is open, `- [x]` done. The tick is part of the task's own pull request, so a task
  counts as done once that PR is merged into `main`.
- A task is **runnable** when it is open, has no branch or open PR, and everything in its
  *Needs* is done: the tasks ticked on `main`, the decisions signed off in the table below.
  Every task also needs **D0**.
- `/next-task` (`.claude/skills/next-task`) takes the first runnable task in the order of
  this file unless the author names one; `/milestone-gate` closes a milestone by writing
  its gate report and changing its `**Gate:**` line to `**Gate (closed <YYYY-MM-DD>):**`.
- A task too big for one reviewable PR is split here into lettered sub-tasks (CP0.2a,
  CP0.2b), each with its own *Done when* and *Needs*, before it starts.
- Task IDs are `CP<milestone>.<n>`; milestones are P0–P5 (P5 since 2026-12-21); branches `replication/<id>`.
  Always name the objective with the number in prose elsewhere ("replication CP1.1").
- *Needs* may name another objective's task by its ID (`CO1.3` is the optimisers
  objective's); it is met when ticked on `main` in that objective's roadmap.
- *Machines* names what a task's runs need besides the Mac. Every VM step runs at the
  author's go. *Sign-off* marks a task whose PR ends with questions for the author.
- **Constraint 1** applies to every task: every existing output stays bit for bit
  identical (proposal §1.5). Python lives in `tools/petscml/`, outside the crate and CI,
  with its own GPL-3.0 licence file; the crate imports nothing from it.
- **The shared run layout** (proposal §4, §8): every run of `tools/petscml/` is a run
  directory with `train_cfg.json` (solver and settings), `metrics.csv` (one row per epoch:
  epoch, train loss, test metric, time), `steps.csv` (one row per optimiser step, the
  columns of `gn_steps.csv` where they exist, plus `delta`, `nu`, `alpha`, `backtracks`,
  `oracle_calls`, `test_metric`, `output_norm_ratio`; empty where a solver has no such
  quantity) and `costs.json` (time, peak device memory, oracle calls by PETScML's rule,
  passes). CP0.2 writes it from Python; CP0.3 reads it in Rust. A change to it is made in
  both and recorded here. **Exact columns** (CP0.3, 2026-12-03; `RunCurve`'s docs):
  `metrics.csv` is `epoch,train_loss,train_metric,test_metric,epoch_time_s` (loss eq. 6,
  metrics eq. 7; a full-batch step is an epoch); `steps.csv` is read by column name and
  needs `epoch` and `oracle_calls` (that step's), the other columns as listed above, empty
  where none; `costs.json` has `training_time_s`, `peak_gpu_memory` (`"<n> MiB"`),
  `oracle_calls`, `forward_passes`, `backward_passes`, `optimisation_steps`. A run with
  `steps.csv` is read as this layout; our runs write no `steps.csv` and are read from their
  own files (`metrics.csv`, `gn_steps.csv`, `costs.json`, `initial.json`; `RunCurve`'s
  docs), into the same four axes (corrected in CP1.5). Our runs' oracle calls followed
  CO1.3's rule (objective evaluations not counted) until CP2.4a added them (the author,
  2026-12-03): each Gauss–Newton step's objective evaluations are recovered from
  `gn_steps.csv`'s pass counts (`RunCurve`'s docs).
  **Additions (CP0.2, 2026-12-03; the reader ignores them):** `steps.csv` also has
  `objective_evals`, `gradient_evals` and `gn_products` (the step's raw counts in PETScML's
  log, before the weights and the batch fraction); `phi_before`, `phi_after` are their
  objective (eq. 6), `actual_reduction` is after − before and `grad_norm` is at the step's
  incoming parameters, as `gn_steps.csv`; `train_cfg.json` has `initial` (train loss, train
  and test metric, output norm ratio at the initial parameters, since the first row is after
  the first step); `costs.json` has `seconds_per_step` (mean after the first step) and
  `first_step_s` (with JIT compilation). A row's oracle calls are those booked since the
  previous row, so the first includes the initial evaluation.
  **Stopped runs (CP1.5, 2026-12-07):** the writer flushes a `steps.csv` row per step and a
  `metrics.csv` row per epoch, so a run killed mid-epoch has steps for the epoch after its
  last `metrics.csv` row; the reader drops that epoch's steps, and any other epoch missing
  from either file is still an error. **Checked across languages (CP1.5):**
  `tests/fixtures/replication/writer/` is made by the writer (`RunWriter`, `Monitor`;
  `initial`, a stopped REF-like run); pytest regenerates it and compares it byte for byte
  (`test_writer_fixture_is_current`), and `cargo test` reads it
  (`reads_the_writers_fixture`). A change to the layout regenerates it
  (`regenerate_writer_fixture()`).
  **Addition (CP2.1, 2026-12-07; the reader ignores it):** `steps.csv` ends with
  `fc1_weight_norm` and `fc2_weight_norm`, the Frobenius norms of the projection's kernels,
  written with `test_metric` at each epoch's end; `train_cfg.json`'s `initial` has them too.
  **TR-GN's values (CP2.2, 2026-12-08; no new column):** `delta` is the radius the step's
  accepted trial was taken in, `rho` its ρ, `backtracks` the rejected trials before it, read
  from PETSc's `-info` trial log (`petsc_info.log.0` in the run directory); at the Cauchy
  point `cg_stop` is `cauchy` and the other CG columns are empty. TR-GN rows written before
  CP2.2 may repeat a previous solve's CG values on such steps.
  **`cg_stop`'s values (P2's gate, F2, 2026-12-10; no new column):** the name is shared, the
  vocabulary is not. Ours holds `CgStop`'s names (`Converged`, `ZeroRhs`, …); the shared
  layout's holds PETSc's `KSP.ConvergedReason` names, and `cauchy`. So `gn_steps`' reader,
  which accepts only `CgStop` names, does not read a shared run's `steps.csv`.

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | This proposal as the plan of record | draft 0.1 | – | every task | signed off 2026-12-03: as recommended |
| D1 | Objective name and IDs | "replication", P0–P4, `CP<m>.<n>`, `docs/replication/` | – | every task | signed off 2026-12-03: as recommended |
| D2 | Their environment | their latest commit; newest JAX and PETSc that install on the VM's aarch64 with CUDA, locked; CPU for Burgers if the GPU stack fails | – | CP0.1 | signed off 2026-12-03: as recommended |
| D3 | Replication acceptance | each solver's best test metric within a factor 2 of their legend; a visible initial plateau for the second-order solvers | – | CP1.1, CP1.4, CP4.2 | signed off 2026-12-03: as recommended. Amended 2026-12-04 (the author): D3's acceptance also covers LS with the exact Hessian (LS-H, Fig. 1's cyan curve; CP1.4); TR with the exact Hessian is not added (superseded 2026-12-09, the author: D3's measures apply to TR-H, CP2.7, as to LS-H: the factor-2 band around 5.3e-5, the plateau reported separately). Verdicts (the author): REF, TR-GN, LS-GN 2026-12-04, L-BFGS (rerun) and LS-H 2026-12-07, each "accuracy reproduced; plateau not reproduced from our initialisation" (REF: met); the hybrid (CP1.2) 2026-12-09, "accuracy reproduced at every (solver, k); plateau not applicable at k ≥ 1; the short warm start's gain reproduced (LS-GN, LS-H), the long one's loss not (k = 80 hurts only LS-GN, by 20 %)"; TR-H (CP2.7) 2026-12-09, "Haiku start, accuracy reproduced (4.09e-5, 0.77x of 5.3e-5), plateau not reproduced from our initialisation (4 steps against about 6, no long stall); He start, accuracy not reproduced (2.60e-4, 4.9x; a generalisation miss, the training loss as TR-GN-he's), plateau 1 step"; LS-GN on Navier–Stokes (CP4.2b) 2026-12-11, "accuracy not reached within the cap (0.2466 at step 11, Fig. 3 0.2711 at epoch 11); plateau reproduced (4 steps at the top and below 0.5 at step 6, as Fig. 3)"; TR-GN on Navier–Stokes (CP4.2b) 2026-12-14, "accuracy not reached within the cap (0.1309 at step 19, the last within 24 h, Fig. 3 0.4139 at epoch 19; 0.0567 after all 25 steps, 52 h, 12.6x the legend); plateau not reproduced (3 steps at the top and below 0.5 at step 6, against Fig. 3's 7 and 14)"; REF and L-BFGS on Navier–Stokes (CP4.2b) 2026-12-14, REF "accuracy not judged (CP4.2a's 50 epochs of 500; 1.24x Fig. 3 at epoch 50); no plateau, as Fig. 3", L-BFGS "accuracy not judged (CP4.2a's 60 steps; ahead of Fig. 3 after its plateau); plateau not reproduced (8 steps at the top and below 0.5 at step 16, against Fig. 3's 15 and 30)" |
| D4 | Seeds | P1 one shared initialisation; P2's ablations at that seed; the published setting at seeds 42–44 | – | CP1.1, CP2.1 | signed off 2026-12-03: as recommended |
| D5 | Plateau thresholds and run caps | from the first step with test metric ≤ 1.1 to the first below 0.5; each run capped where its curve ends in their figure, or 24 h | – | CP0.3, CP1.1, CP4.2b | signed off 2026-12-03: as recommended. 2026-12-10 (the author, CP4.2a's Q2): the 24 h cap kept on Navier–Stokes, though it ends TR-GN near step 16–17 of Fig. 3's 146; TR-GN's and LS-GN's D3 accuracy then reads "not reached within the cap", the plateau judged in full |
| D7 | Our Navier–Stokes Gauss–Newton batch | from a memory probe; full batch if it fits | CP4.4 | CP4.4a, CP4.4b | signed off 2026-12-03: as recommended (the batch itself is CP4.4's to propose). The batch signed off 2026-12-18 (the author, CP4.4's Q1): "A, the full batch accumulated over chunks of 50" (the full batch does not fit in one pass: `results/CP4.4.md`); CP4.4 split into CP4.4a (the chunked residual, `GN_CHUNK`) and CP4.4b (the runs). AdamW's length (Q2): "the 500-epoch schedule, stopped at D5's 24 h" |
| D8 | VM priority | P1–P2 before optimisers CO1.4 | – | – | signed off 2026-12-03: as recommended |
| D9 | CP0.2's model library | (design §13's drafting call: DM-Haiku) | CP0.1 | CP0.2 | signed off 2026-12-03: the FNO is a Flax (`flax.linen`) model, run through PETScML's `FlaxModel`, with DM-Haiku's default initialisation reproduced per layer; the parameter count stays asserted at 549,569 (reverses design §13's drafting call). On CP0.2's PR, signed off 2026-12-03: the spectral weights Li's U[0, 1/(c_in c_out)) per part (matches our crate, CONVENTIONS); GELU JAX's default (tanh approximation), recorded as an assumption about their code |
| D10 | P0's gate: corrections and questions (`gates/P0.md` §7) | C1–C3, Q3–Q5 as the report recommends | P0's gate | P0's close | signed off 2026-12-07 (the author), all as recommended: "C1 accept (Appendix A line, no new draft for R5's move to CP4.1). C2 accept (CP4.1's probe records CG iterations per step and projects the full-run cost). C3 accept: proposal draft 0.2 (D3's amendment in §6 and §12, CP1.3 and CP1.4 in §6, an Appendix A line; milestones unchanged). Q3: pass each flaky test to its lane as a follow-up in that objective's progress log. Q4: add CP1.5 in full as you proposed. Q5: yes, inside CP1.5." |
| D11 | The zero-output start (H7 by construction) | add CP2.5 to P2 | – | CP2.5 | signed off 2026-12-08 (the author): "add the zero-output start experiment to the roadmap"; the orchestrator's proposal of 2026-12-07/08: the stall level 1 is the zero prediction's error, so start the solvers with the output near zero and see whether they stall where REF does not |
| D12 | P1's gate: corrections and questions (`gates/P1.md` §7) | C1, Q1, Q3 and Q4 as the report recommends | P1's gate | P1's close | signed off 2026-12-10 (the author, through the orchestrator): "P1's gate signed off; 'go with your recommendations': C1 yes, proposal draft 0.3 as listed. Q1: record it as a measured difference; P2's gate lists it among P3's candidate questions (CG stopping, PETSc 3.21 vs 3.25.6). No run. Q3: no new task. Q4: yes to CP2.8 'The driver's harness' as you scope it (P0's findings 3 and 4 won't-do), but scheduled AFTER CP4.2, not before: CP4.1's driver (#247) is changing now and CP4.2 is the main aim." Recorded as: the proposal at draft 0.3 (C1); the oracle-call excess a measured difference for P2's gate to list (Q1); no multi-seed hybrid (Q3); the driver's harness added as CP4.5, numbered in P4 because it runs after CP4.2 and P2's gate, which CP4.1 needs, cannot wait on it (Q4) |
| D13 | P2's gate: corrections and questions (`gates/P2.md` §7) | C1, Q1–Q6 as the report recommends | P2's gate | P2's close | signed off 2026-12-10 (the author, through the orchestrator): "P2's gate signed off; all as recommended. C1 yes, proposal draft 0.4. Q1 record P3-a, no task now, revisit at CP4.2. Q2 P3 stays open; CP3.1 Needs CP4.2 and CP4.4. Q3 no task. Q4 accept (no CP2.5 seeds step). Q5 add CP4.6 'Our oracle rule and CgStop in one place' (Mac, Rust, no output change, before CP4.4: F1, F3, F2's doc sentence); F4, F5 and P1's F5 into CP4.5. Q6 'ruled out on Burgers', Navier-Stokes pending." Recorded as: the proposal at draft 0.4 (C1); the oracle-call difference P3-a, revisited at CP4.2 (Q1); CP3.1 after CP4.2 and CP4.4 (Q2); no task for our accuracy gap (Q3); CP2.5's seeds step not taken (Q4); CP4.6 added, CP4.5 widened (Q5); H7 ruled out on Burgers, Navier–Stokes pending (Q6) |
| D14 | P5 as a new milestone, or tasks under P4 | D1's milestones extended to P0–P5 with a new milestone P5 (CP5.1–CP5.9), its own gate; the preconditioned loss, if asked, P6 | proposal draft 0.5 | P5 | signed off 2026-12-21 (the author), as recommended |
| D15 | Plain Adam's arm | (a) AdamW at `WEIGHT_DECAY=0`, no code (Burn's AdamW skips a zero decay; its update is Adam's on the same step schedule and budget); (b) CP5.2, `Arm::Adam` in `train_navier_stokes`. Recommended (a) | proposal draft 0.5 | CP5.2, CP5.5 | signed off 2026-12-21 (the author), as recommended |
| D16 | GN-μ0 in H8 | yes, seed 42: the baseline Gauss–Newton at `GN_WEIGHT_DECAY=0`, PETScML's unregularised problem | proposal draft 0.5 | CP5.5 | signed off 2026-12-21 (the author), as recommended |
| D17 | GN-fixed's definition and cost | at batch 200 beside LM-200 (GN-200 at the same cap), both CG ≤ 20: λ fixed at 1e-8 (λ₀ = λ_min = λ_max, `GN_LAMBDA_FIXED`; `GaussNewton` asserts 0 < λ_min), μ 1e-4 kept, all else the baseline's; a rejected step keeps θ, five in a row read as the ceiling; about 81 min a step (the full batch would be about 32 h); κ of G + μI by unpreconditioned `lanczos`; no μ = 0 arm unless GN-fixed shows no ceiling | proposal draft 0.5 | CP5.3, CP5.6 | signed off 2026-12-21 (the author), as recommended |
| D18 | The hybrid | AdamW on its 500-epoch schedule, stopped after epoch 10, for k ∈ {1, 10} epochs, then the baseline Gauss–Newton from its weights (CP5.3's saved weights and start); Adam only if CP5.5 separates them | proposal draft 0.5 | CP5.3, CP5.7 | signed off 2026-12-21 (the author), as recommended |
| D19 | GN-200, and CP4.2c | GN-200 (`GN_BATCH_SIZE=200`, the baseline's `GN_CHUNK`) as the mini-batch Gauss–Newton arm, another only if CP5.1 recommends one; CP4.2c folded in as CP5.9, H5's curvature only | proposal draft 0.5 | CP5.4, CP5.9 | signed off 2026-12-21 (the author), as recommended |
| D20 | AdamW-f16 | AdamW only, after a probe; no Gauss–Newton in f16 | proposal draft 0.5 | CP5.8 | decided 2026-12-21 (the author): f16 and TF32 move to the library's M5 (#320) as cost comparisons; P5 stays on the stall; CP5.8 removed. Gauss–Newton in f16 is a known limit, not a task: it needs an exact forward-mode J v (or a double backward), which Burn 0.23.0-pre.2 lacks; with central differences (step ∛ε, `default_rel_step`) the products' error is about ε^(2/3), about 1e-2 in f16 (about 2e-5 in f32); mixed precision also runs on the plain optimiser path only (`TrainingConfig::validate`) |
| D21 | Seeds, caps and order | seed 42 first for every arm, D5's 24 h; seeds 43–44 only where an arm's stall differs from the baseline's by more than its spread over 42–44; the proposal's §7.1 order, GN-200 and Adam first | proposal draft 0.5 | P5's runs | signed off 2026-12-21 (the author), as recommended |
| D22 | P5's premise | P5's runs start once `results/CP4.4.md` reports CP4.4b; if our Gauss–Newton shows no stall there, the author re-scopes P5 before its runs | proposal draft 0.5 | P5's runs | signed off 2026-12-21 (the author), as recommended |

## P0: Setup

**Gate (closed 2026-12-07):** PETScML's library runs on the VM in f64 (GPU, or CPU recorded as the fallback);
the Burgers driver reproduces §4.1.1's model (549,569 parameters) and writes the shared run
layout for all four solvers; seconds per step measured for each; the plot and plateau
example reads both code bases.

- [x] **CP0.1 Their environment.** (Plan and run record `docs/replication/tasks/CP0.1.md`; `tools/petscml/README.md`.) `tools/petscml/`: a locked environment (D2) with
  PETScML at its latest commit (`gitlab.com/stefanozampini/petscml`, installed, not
  vendored), petsc4py, JAX with CUDA, DM-Haiku, Optax and PyTorch; its own `LICENSE`
  (GPL-3.0) and a `README.md` (versions, setup, how to run), as `tools/parity/`. Installed
  on the VM in its own environment under the home directory, never inside the Spack
  environment that `~/sciml-gpu.sh` activates. *Done when:* a smoke script solves a small
  nonlinear least-squares problem with TAO's trust-region and line-search Newton (with a
  Gauss–Newton Hessian) and L-BFGS through PETScML's `createSolver`, in f64 on the GPU,
  and its result matches the known minimiser; the versions are recorded; the fallback taken,
  if any, is stated. *Needs:* D2. *Machines:* the VM.
- [x] **CP0.2 The Burgers driver.** Done 2026-12-03: `docs/replication/tasks/CP0.2.md`
  (the VM probe in its "Pending runs"). `tools/petscml/burgers_fno.py`, to proposal §2.1: Li
  et al.'s `burgers_data_R10.mat` at s = 128, 1,000 train and 100 test pairs; the FNO in
  Flax, run through PETScML's `FlaxModel`, with DM-Haiku's default initialisation per layer
  (D9) (dense 64, 4 Fourier layers, 16 modes, width 64, dense 128, GELU), its parameter
  count asserted at 549,569; eq. 6's loss, eq. 7's metric; REF (Optax AdamW, weight decay
  1e-4, batch 20, lr 1e-3 halved every 100 epochs) and TR-GN, LS-GN and L-BFGS at §2.1's
  settings, f64, full batch, one shared initialisation from a seed; a monitor writing the
  shared run layout every step, with the output norm ratio ‖ŷ‖ / ‖y‖ on the test set. *Done
  when:* on the VM, 10 steps (REF: 2 epochs) of each solver write complete run
  directories; seconds per step and peak memory per solver are recorded (P0's timing
  probe, proposal R3). *Needs:* CP0.1, D9. *Machines:* the VM.
- [x] **CP0.3 Plots and the plateau statistic.** Done 2026-12-03:
  `docs/replication/results/CP0.3.md`. A Rust example, `replication_plots`, over
  run directories from both code bases (the shared layout, and our existing `metrics.csv`,
  `gn_steps.csv`, `costs.json`): loss and test metric against epochs, optimiser steps,
  oracle calls and wall clock, best so far as PETScML draw it; and a table per run of the
  plateau (D5: steps and seconds from the first step with test metric ≤ 1.1 to the first
  below 0.5, or "none"), best and final test metric, time and memory. Oracle calls for our
  runs by PETScML's rule (objective 1, gradient 2, GN product 2, scaled by batch fraction),
  beside our passes. *Done when:* unit tests of the plateau statistic (a curve that never
  reaches 1.1, one that never falls below 0.5, one that starts below 0.5) and of the
  layout reader on a fixture directory; the table and plots for CO1.3's G0 and A1 runs on
  seed 42 in the PR. *Needs:* CO1.3. *Machines:* the Mac.
- **CP0.4 The initial point.** (Plan `docs/replication/tasks/CP0.4.md`.) `RunCurve` gains
  the run's state before its first step, so D5's plateau can start at step 0: for the
  shared layout from `train_cfg.json`'s `initial` (CP0.2 writes it: train loss, train and
  test metric, ‖ŷ‖ / ‖y‖), drawn at epoch 0, steps 0, oracle calls 0, time 0;
  `replication_plots`' plateau and plots use it. Signed off 2026-12-04 (the author): "yes,
  our runs get the same point, from a pre-training evaluation written to a new, separate
  file (or other additive form you propose), so every existing file and output stays
  byte-identical (constraint 1; prove it with the fno_bit_identity dumps and a metrics.csv
  byte comparison of a short run). RunCurve reads train_cfg.json's 'initial' for the shared
  layout and our new file for our runs; replication_plots' plateau and plots use it." Split
  2026-12-04 by the author's sequencing (`training/` is CM1.7c's until #217 merges):
  - [x] **CP0.4a The reader.** Done 2026-12-04: plan `docs/replication/tasks/CP0.4.md`. `runs/` and `replication_plots`: the initial point from
    `train_cfg.json`'s `initial` (shared layout) and from `initial.json` (ours, new,
    optional; `RunDir::save_initial` writes it). *Done when:* the reader's fixture test with
    and without an initial point; the plateau statistic's test for a run that starts at or
    below 1.1; CP0.3's table unchanged for our runs. *Needs:* CP0.2. *Machines:* the Mac.
  - [x] **CP0.4b The trainer.** Done 2026-12-04: plan `docs/replication/tasks/CP0.4.md`. `train_components` writes `initial.json` (the test metric
    of the initial model, before the first step, on a fresh run) without touching the
    training loader or any existing file. *Done when:* a trainer test of the file and of
    `metrics.csv` unchanged; constraint 1 shown by the `fno_bit_identity` dumps against
    `main` and a short `train_burgers` run's `metrics.csv` against `main`'s (wall times
    aside). *Needs:* CP0.4a, operators CM1.7c (#217) merged. *Machines:* the Mac.
    Signed off 2026-12-04 (the author): "costs.json's training_time_s must keep its
    meaning, so time the pre-training evaluation outside it (record its own duration
    separately if useful, e.g. in initial.json)." Done: `initial.json`'s `eval_time_s`.

## P1: Burgers in their code

**Gate (closed 2026-12-10):** D3's verdict for REF, TR-GN, LS-GN and L-BFGS on Burgers, and LS-H's (CP1.4, D3 as amended 2026-12-04); the plateau seen or
not, measured (D5); the hybrid of Fig. 2 rerun; wall clock and memory for every solver.

- [x] **CP1.1 The four solvers at the published setting.** Each solver once, from one
  shared initialisation (D4), f64, full batch, to the end of its curve in Fig. 1 (REF about
  500 epochs, TR-GN and LS-GN about 500, L-BFGS about 10⁴) or 24 h (D5). *Done when:*
  `docs/replication/results/CP1.1.md`: best and final test metric against proposal §2.2
  (D3's verdict per solver), the plateau statistic, steps, oracle calls, time and memory;
  the four-axis plots; on a miss, data, model and settings checked first and the gap
  reported. *Needs:* CP0.2, CP0.3, D3, D4, D5. *Machines:* the VM. *Sign-off:* D3's verdict
  where a solver misses. D3's verdict signed off 2026-12-04: accuracy reproduced; plateau not
  reproduced from our initialisation (REF, TR-GN and LS-GN; L-BFGS open until its rerun
  without the 4,000-evaluation cap). Done 2026-12-04: `docs/replication/results/CP1.1.md`,
  ticked with L-BFGS capped at 1,918 of 10⁴ steps (the author, 2026-12-04: #220 merges
  now). Follow-up, a small PR of its own: the L-BFGS rerun to 10⁴ steps on GPU 0 (the
  plan's "Pending runs"), which decides L-BFGS's D3 verdict. Rerun 2026-12-07: best test
  metric 7.11e-5 (legend 9.0e-5, within a factor 2), no plateau; D3's verdict signed off
  2026-12-07 (the author): "accuracy reproduced; plateau not reproduced from our
  initialisation", as the other three.
- [x] **CP1.3 A start like Fig. 1's (H6; added on CP1.1's PR, the author, 2026-12-04; runs
  before CP1.2 and before P2).** CP1.1 starts at the zero predictor's level (test metric 1.026, ‖ŷ‖ / ‖y‖
  0.03) and shows no plateau; Fig. 1 starts at about 2.5, a large output. On the Mac, a
  forward-pass survey (no PETSc) of candidate initialisations (for example the spectral
  weights without Li's 1/(c_in c_out) scale, Haiku `VarianceScaling` variants), the one
  whose initial test metric is closest to 2.5 chosen and added to `burgers_fno.py` as an
  option (today's default unchanged); then TR-GN, LS-GN and L-BFGS from it on the VM at
  CP1.1's caps. *Done when:* `docs/replication/results/CP1.3.md`: the survey table, the
  chosen draw, and per solver the plateau statistic, best and final test metric and the
  four axes beside CP1.1's; whether the plateau appears (H6) and at which ‖ŷ‖ / ‖y‖ (H7).
  *Needs:* CP1.1. *Machines:* the Mac, then the VM. Mac part done 2026-12-04 (plan
  `docs/replication/tasks/CP1.3.md`, results `docs/replication/results/CP1.3.md`):
  `--init he` (Haiku `VarianceScaling(2.0)` on the dense kernels), test metric 2.973 at seed
  42. Signed off 2026-12-07 (the author): `--init he` as CP1.3's start. Done 2026-12-07
  (the VM runs, GPU 1): no plateau from `he` for TR-GN, LS-GN or L-BFGS (D5: 1, 1, 3 steps);
  H6 not supported by this draw; H7 not tested (the outputs shrink to the target's scale,
  never near zero).
- [x] **CP1.2 The hybrid.** REF for k epochs, then TR-GN, LS-GN and L-BFGS from REF's
  weights, at the k values of Fig. 2 (read from the figure in the task's plan); LS-H added
  (Fig. 2's LS panel; the author, 2026-12-09). H7 cannot be tested by the hybrid from our
  starts (no plateau at k = 0); it runs as Fig. 2's replication and CP2.3's input (the
  author, 2026-12-09). *Done when:* `docs/replication/results/CP1.2.md`: best test metric
  and plateau per (solver, k) against Fig. 2. *Needs:* CP1.1, CP1.3 (the clause "the hybrid needs a plateau to avoid", the author's of
  2026-12-04, dropped by the author 2026-12-09). *Machines:* the VM. Mac part done 2026-12-09 (plan
  `docs/replication/tasks/CP1.2.md`): Fig. 2 read, k ∈ {0, 1, 10, 20, 80} (k = 0 is CP1.1's,
  the L-BFGS rerun's and CP1.4's run); `burgers_fno.py --save-epochs` (REF writes
  `ref-epoch<K>.npz`) and `--start` (a full-batch solver from such a file), the queue
  `vm_cp1_2.sh`. Its role since CP2.1, CP2.2 and CP2.5 (no plateau from any start of ours):
  Fig. 2's replication (does a short REF warm start help, a long one hurt) and CP2.3's input;
  the hybrid cannot test H7 here, as there is no plateau at k = 0 to remove (signed off by
  the author 2026-12-09, with LS-H added). Done 2026-12-09: `docs/replication/results/CP1.2.md`
  (one REF of 80 epochs, 16 hybrid runs at k = 1, 10, 20, 80, all at their caps): best test
  metric within a factor 2 of Fig. 2 at 15 of 20 (solver, k), the other 5 better by more
  than 2, none worse; no plateau at k ≥ 1 (theirs neither); k = 1 helps LS-GN (0.81 of
  k = 0) and LS-H (0.54) as in Fig. 2; k = 80 does not hurt as in Fig. 2 (only LS-GN, 1.20).
  D3's verdict for the hybrid signed off 2026-12-09 (the author): accuracy reproduced at
  every (solver, k); plateau not applicable at k ≥ 1; the short warm start's gain reproduced
  (LS-GN, LS-H), the long one's loss not (k = 80 hurts only LS-GN, by 20 %).
- [x] **CP1.4 LS with the exact Hessian (LS-H; added on CP1.1's PR, the author,
  2026-12-04).** Fig. 1's cyan curve, the one with the long plateau (about 40–50 epochs).
  A driver option in `tools/petscml/burgers_fno.py` for PETScML's exact-Hessian line
  search (default runs unchanged), a short check on the Mac and the VM, then one run on
  the VM from CP1.1's initialisation at seed 42, capped where its curve ends in Fig. 1
  (D5); the legend value and the cap are read in the task's plan. Independent of CP1.3;
  CP1.2 and P2 do not wait for it. Plan `docs/replication/tasks/CP1.4.md`; the Mac part
  (the `ls-h` option) done 2026-12-04, the VM smoke and the 650-step run 2026-12-07
  (Fig. 1's LS legend: test 1.2e-4, loss 2.8e-10; the curve ends at about 600–630 epochs).
  Done 2026-12-07: `docs/replication/results/CP1.4.md`, best 1.32e-4 (×1.10), no plateau
  (a 4-epoch line-search stall at 0.82, D5's statistic 6 steps); D3's verdict signed off
  2026-12-07 (the author), as CP1.1's: accuracy reproduced, plateau not reproduced. *Done when:* `docs/replication/results/CP1.4.md`: D3's
  verdict (best test metric within a factor 2 of the legend; the plateau statistic) beside
  CP1.1's four solvers. *Needs:* CP1.1. *Machines:* the Mac, then the VM.

- [x] **CP1.5 Tidy `runs/` and the shared layout (P0's gate, D10, Q4–Q5; the author,
  2026-12-07).** Done 2026-12-07: `docs/replication/tasks/CP1.5.md`. No output changes. In `runs/`: one CSV-by-column reader in `runs/csv.rs`
  (CP0.3's `read_columns` in `curve.rs` and `gn_steps::sum_passes` on it; the review's
  blocker B1), and `optional_config` used by `costs()` and `normalizers()`; `initial.json`
  in `artifacts()`; a trailing incomplete epoch of a shared-layout run (a `steps.csv` epoch
  with no `metrics.csv` row) dropped rather than refused, gaps in the middle still an
  error. In `examples/train/common.rs`: an unreadable `initial.json` warns in `run_costs`
  instead of panicking before `costs.json` is written. The layout checked across languages:
  a fixture written by `burgers_fno.py`'s writer (with `initial`), committed under
  `tests/fixtures/replication/`, checked byte for byte by pytest and read by a Rust test in
  CI. This file's layout paragraph corrected (our runs write no `steps.csv`). A Metal check
  of CP0.4b: a 2-epoch `train_burgers --features metal` run against `fe90a72`'s, and
  `cargo test --features metal --test gpu_parity`. Notes, not work: the layout told apart
  only by `steps.csv` (a `RunDir::layout()` or a `"layout"` key), our steps per epoch
  derived twice (`common.rs`, `curve.rs`), `runs/mod.rs` near 1,000 lines; for the next
  task that touches them (the review,
  `docs/code-quality/thermo-nuclear-review-2026-12-07-replication-P0-gate.md`, git-ignored).
  *Done when:* the tests above, the existing `runs/` tests unchanged and passing;
  constraint 1 by the `fno_bit_identity` dumps and CP0.3's table regenerated byte for
  byte; the Metal check reported. *Needs:* P0's gate. *Machines:* the Mac.

## P2: The plateau

**Gate (closed 2026-12-10):** a verdict per hypothesis H1–H7 (proposal §5): cause, contributes, or ruled out,
each from its ablation; our Gauss–Newton set beside theirs on the four axes; the questions
only P3 can answer, listed (or none, and P3 closes empty).

- [x] **CP2.1 Seeds and the zero-output level.** The published setting of TR-GN, LS-GN and
  L-BFGS at seeds 42–44 (D4), with the output norm ratio and the projection layer's weight
  norm per step. *Done when:* the plateau's spread across seeds (H6's initialisation part)
  and whether every plateau sits at ‖ŷ‖ / ‖y‖ near 0 (H7's evidence), in
  `docs/replication/results/CP2.1.md`. LS-H (CP1.4) joins the seeds if CP1.4, done by
  the time CP2.1 runs, shows a plateau. *Needs:* CP1.1, CP1.3. *Machines:* the VM. Done
  2026-12-08: `docs/replication/results/CP2.1.md` (plan `docs/replication/tasks/CP2.1.md`;
  both starts at seeds 42–44, LS-H not joined: CP1.4 no plateau). Plateau (D5) from `haiku`
  TR-GN 3, 3, 3, LS-GN 2, 2, 2, L-BFGS 4, 5, 4 steps; from `he` 0–4; best test metric from
  `haiku` within a factor 1.25 of the legend at every seed. H7 not tested: the outputs start
  near zero (0.03–0.09) with ‖fc2‖ unshrunk (0.81–0.94) and leave in 2–5 steps; CP2.5's
  scaled `fc2` is the state H7 needs. H6's seed part not supported. A100 reruns of seed 42
  differ from step 1–8 on (not deterministic); the plateau statistic repeats.
- [x] **CP2.2 The globalisation ablations (H1–H3).** One factor at a time from the
  published setting, at CP1.1's seed: TR-GN with δ₀ ∈ {0.2, 2, 10} and the radius cap 10
  against 10³; LS-GN with ν₀ ∈ {0.9, 0.1, 0.01}; L-BFGS with history 30 against 5 and the
  initial scaling varied. *Done when:* the plateau statistic per ablation, the per-step
  evidence named in proposal §5 (boundary hits, CG iterations and ν, step lengths), and the
  verdicts H1–H3, in `docs/replication/results/CP2.2.md`. First, TR-GN's radius δ per step
  in `steps.csv`'s `delta` (CP0.2 leaves it empty: petsc4py 3.25.6 has no getter for SNES
  `newtontr`'s radius; CG's stop at the radius and ‖s‖ show boundary steps meanwhile), and
  CG's per-step values made reliable on a TR step taken at the Cauchy point (KSP not
  solved). LS-H's 4-epoch stall (CP1.4: one CG iteration under ν ≈ 0.7–0.8, the line
  search to α ≈ 9e-13 three times) is H2's evidence too: its ν₀ ablation, or a note on why
  that direction does not descend, if the stall matters from CP1.3's start. The A100 runs are
  not deterministic (CP2.1: a rerun of seed 42 differs from steps 1–8 on), so a difference
  between ablations smaller than a rerun's is not read as an effect. *Needs:* CP1.1,
  CP1.3. *Machines:* the VM. Done 2026-12-08: plan `docs/replication/tasks/CP2.2.md`, results
  `docs/replication/results/CP2.2.md`. δ from PETSc's `-info` trial log, CG values per
  accepted trial; 11 ablations at seed 42 (and LS-H from `he`): plateau 2–6 steps in every
  one. H1 ruled out (contributes at most a step: δ₀ 2 or 10 leaves the zero level a step
  sooner, the cap 10 never binds, δ ≤ 2.5); H2 ruled out (LS-GN leaves at step 1 at every ν₀;
  LS-H's stall is independent of ν₀ and absent from `he`, so its ν₀ ablation's condition is
  not met); H3 ruled out (3–4 steps at history 5 and every initial scaling; accuracy ×2–5
  worse, plateau unchanged; curvature pairs not logged, petsc4py has no getter).
- [x] **CP2.3 The saddle and precision (H5–H7).** TR-GN and LS-GN from a larger projection
  scale (skipped, signed off 2026-12-09 by the author: the larger-projection runs skipped, CP2.5 already weakened H7); the curvature at the plateau (the smallest Ritz values of the Gauss–Newton matrix
  at a few steps, by Lanczos on PETScML's operator); TR-GN in f32 (dropped, signed off
  2026-12-09 by the author: "TR-GN in f32 is dropped from CP2.3 (f64 is the paper's setting;
  no stall for precision to explain)"). *Done when:* the
  verdicts H5–H7 with CP1.2's, CP2.1's and CP2.5's evidence, in
  `docs/replication/results/CP2.3.md`. *Needs:* CP1.2, CP2.1, CP2.5. *Machines:* the VM.
  Done 2026-12-09 on Burgers: `docs/replication/results/CP2.3.md` (plan
  `docs/replication/tasks/CP2.3.md`; `tools/petscml/curvature.py`, Lanczos on G and H through
  PETScML's own operator). H5 supported as the mechanism of our 1–3-step plateau: near the
  `haiku` start the gradient lies in G's flat directions (3.6 % of λ_max) and G misjudges
  the curvature along it (H/G 2.18, then 0.25); both end with the plateau, one REF epoch ends
  them (CP1.2), `he` starts without them; negative curvature (16–22 % of λ_max) and small Ritz
  values do not mark the plateau. H6: the start sets the short plateau through H5, f32
  dropped. H7 not supported on Burgers. Navier–Stokes' curvature is CP4.2's (signed off 2026-12-09 by the author: CP2.3's Done-when is met on Burgers; Navier–Stokes' curvature (and F1–F2, the shared PETScML start-up) moved to CP4.2's roadmap line; 2026-12-10, the author: F1–F2 to CP4.5, the curvature to CP4.2b).
- **CP2.4 Ours beside theirs (H4).** Split 2026-12-08 (counting first, then the
  comparison):
  - [x] **CP2.4a Our oracle calls by PETScML's whole rule.** Done 2026-12-08:
    `docs/replication/tasks/CP2.4a.md`, the counts in `progress.md`. Follow-ups (code
    quality review): the pass rule lives in `runs/curve.rs` though `GaussNewton::step`
    makes it; a pure `objective_evaluations` beside the step, its pass costs named once and
    tested against counted Φ evaluations, would keep them in step (F1); a typed
    `gn_steps.csv` row reader in `runs/gn_steps.rs` (F3, with CP1.5's typed-rows note). `RunDir::curve` counts our
    Gauss–Newton steps' objective evaluations (each ρ check and backtracking trial, 1 × B/N;
    signed off 2026-12-03 on CP0.3's PR: our oracle calls counted by PETScML's rule,
    objective evaluations included, folded into CP2.4), recovered from `gn_steps.csv`'s
    pass counts; the fixture test updated. *Done when:* the fixture tests updated and
    passing, the derivation checked against CG's iterate selection on every recorded
    `gn_steps.csv` on the Mac, CO1.3's G0 runs' new oracle counts recorded; no other output
    changed (`fno_bit_identity`, CP0.3's table other than the oracle column of our Gauss–Newton rows). An L-BFGS run
    of ours, if one is set beside theirs, needs its oracle count defined in `RunDir::curve`
    first (CP0.3 refuses them). *Needs:* CP0.3. *Machines:* the Mac.
  - [x] **CP2.4b The comparison and H4's verdict.** Done 2026-12-08:
    `docs/replication/results/CP2.4.md` (plan `docs/replication/tasks/CP2.4b.md`): H4
    ruled out as the plateau's cause, with CP2.1's 18 runs (`runs/1d_burgers_petscml_seeds/`, theirs at
    seeds 42–44) added on the orchestrator's request the same day. Our G0 (CO1.3) re-plotted with theirs
    on the four axes, our λ ramp against their radius ramp, at seeds 42–44 to TR-GN's step
    count in Fig. 1 (about 500 steps), from CO1.3's existing 6T runs of G0 (939, 967 and 926
    steps; signed off 2026-12-08: yes, CP2.4b uses CO1.3's existing G0 runs (seeds 42–44,
    939/967/926 steps, past Fig. 1's ~500); no new VM runs (proposal §5, H4 needs none);
    the original line's "runs of our G0 … where CO1.3's runs stop sooner" corrected by it). *Done when:* the comparison table (plateau, best test metric, steps, time,
    memory, both code bases) and H4's verdict, in `docs/replication/results/CP2.4.md`.
    *Needs:* CP2.4a, CP1.1, CP1.3. *Machines:* the Mac.
- [x] **CP2.5 The zero-output start (H7; added 2026-12-08, the author, D11).** H7 made to
  happen on purpose: TR-GN, LS-GN and L-BFGS at the published setting from starts with the
  output near zero, the last dense layer's (`fc2`'s) initial weights and bias scaled by
  c ∈ {1e-1, 1e-2, 1e-3, 1e-4}, every other layer as `haiku` (c = 0 exactly is excluded: it
  zeroes every inner gradient), at CP1.1's seed; seeds 43–44 at the scale that plateaus
  longest, if any does. REF at the same starts as the control (proposal §5: its noise and
  momentum should pass through). A driver flag for the scale (`--fc2-scale`, default 1,
  the default's hash unchanged), per-step ‖ŷ‖ / ‖y‖ and the `fc1`/`fc2` weight norms from
  CP2.1's columns. *Done when:* the plateau statistic (D5) per (solver, c), the level it
  sits at, and the per-step norms through it, in `docs/replication/results/CP2.5.md`, with
  H7's evidence for CP2.3: a plateau at a test metric near 1 that REF passes and the
  second-order solvers do not supports H7; none at any c weakens it. *Needs:* CP2.1 (the
  columns). *Machines:* the Mac (the flag, its tests), the VM (the runs). Done 2026-12-08:
  `docs/replication/results/CP2.5.md` (plan `docs/replication/tasks/CP2.5.md`). Plateau 1–4
  steps at every c down to 1e-4 (TR-GN 3–4, LS-GN 1–3, L-BFGS 3–4, REF 1 epoch): H7
  weakened. The first step goes almost wholly into `fc2`, whose own Jacobian (the features)
  does not shrink with c; TR-GN's extra step at c ≤ 1e-2 is its δ₀ = 0.2 Cauchy step. The
  seeds step not taken (no stall to test; reasons in the results).
- [x] **CP2.6 Tidy `runs/` (the recorded follow-ups; added 2026-12-08, the author).** Done
  2026-12-08: `docs/replication/tasks/CP2.6.md`. `ObjectiveEvaluations` and `StepPasses`
  beside the step, `gn_steps::read_rows`, const-generic `read_columns`, `bad_row` and
  `invalid_data`, `runs/mod.rs` 937 → 645 lines; `replication_plots` identical on 105 run
  directories, the dumps identical. Follow-up: `CgStop: FromStr` in `cg.rs` with a
  round-trip test over every variant, so a new variant cannot be written and then refused
  by `gn_steps::read_rows` (code-quality F4; outside this task's F1-only reach into
  `optim/gauss_newton/`), for the next task that touches `cg.rs` or `gn_steps.rs`. The
  code-quality follow-ups of CP1.5 (F1–F3: rows as `[Option<T>; N]`, one line-numbered
  error helper, one `InvalidData` helper; `runs/mod.rs` at 937 lines split by concern) and
  CP2.4a (F1: a pure `objective_evaluations` beside `GaussNewton::step`, its pass costs
  named once and tested against counted Φ evaluations, so `runs/curve.rs` stops restating
  the rule; F3: a typed `gn_steps.csv` row reader in `runs/gn_steps.rs`). No behaviour
  change. *Done when:* every reader returns the same values: the existing `runs/` tests
  unchanged and passing, the fixtures unchanged, `replication_plots`' tables on every run
  directory of the main checkout with `gn_steps.csv` or `steps.csv` byte for byte against
  `main`; a test that `objective_evaluations` equals the Φ evaluations counted in real
  `GaussNewton::step`s; constraint 1 by the `fno_bit_identity` dumps; `runs/mod.rs` under
  700 lines. *Needs:* CP1.5, CP2.4a. *Machines:* the Mac.
- [x] **CP2.7 TR with the exact Hessian (TR-H, Fig. 1's pink curve; added 2026-12-09, the
  author).** The only solver in Fig. 1 not yet run, and the paper says the exact-Hessian
  variants of TR and LS stall longest. A `--solver tr-h` option in
  `tools/petscml/burgers_fno.py` (`pasc.py`'s `tr` settings, the exact Hessian product in
  place of Gauss–Newton's, oracle calls by LS-H's rule, the trial log as TR-GN's; default
  runs unchanged), its tests and a few-step CPU smoke on the Mac; then two VM runs at seed
  42, from our default start and from `--init he`, capped where Fig. 1's TR curve ends
  (read in the task's plan; they run after CP4.1's probe, at the author's go). *Done when:*
  `docs/replication/results/CP2.7.md`: per start the best test metric against TR's legend
  (5.3e-5; D3's factor 2) and the plateau statistic (D5), beside CP1.1's and CP1.3's TR-GN
  and CP1.4's LS-H. *Needs:* CP1.4 (the `ls-h` option as the pattern). *Machines:* the
  Mac, then the VM.
  Report: `docs/replication/results/CP2.7.md` (2026-12-09).

## P3: Their solvers in Rust (conditional)

**Gate:** the questions P2's gate listed, answered; or P3 closed empty if there were none.

- [ ] **CP3.1 P3's tasks.** From P2's gate report: either the tasks of P3 (a trust-region
  and a line-search globalisation for our Gauss–Newton step, beside the LM damping, as new
  configuration variants that leave today's path bit for bit identical; their runs) added
  here with *Done when* and *Needs*, or P3 closed with "no open questions". *Done when:*
  this roadmap updated and the author's sign-off. *Needs:* P2's gate (closed 2026-12-10), CP4.2,
  CP4.4 (P2's gate, Q2, the author: on Burgers no candidate needs P3; the one real case is a
  Navier–Stokes stall in their code that ours does not show, `gates/P2.md` §7, P3-e).
  *Machines:* the Mac.
  *Sign-off:* P3's scope.

## P4: Navier–Stokes

**Gate:** D3's verdict for the four solvers on Navier–Stokes; the plateau measured, with
P2's ablations that mattered; our AdamW and Gauss–Newton beside theirs.

- [x] **CP4.1 Navier–Stokes data and their driver.** Done 2026-12-09:
  `docs/replication/tasks/CP4.1.md`. The ν = 1e-3 file
  (`NavierStokes_V1e-3_N5000_T50.mat`) downloaded, its hash recorded; `tools/petscml/
  navier_stokes_fno.py`: 1,000 train and 200 test pairs, 64 × 64, 10 steps in and 40 out,
  Li et al.'s `fourier_3d.py` model through PETScML's PyTorch backend, parameter count
  asserted at 6,558,537, REF at batch 10, the shared run layout. *Done when:* 5 steps of
  each solver on the VM; seconds per step and memory recorded, with CG iterations per step
  for TR-GN and LS-GN and their full-run cost projected from CG's growth (a 10-step probe
  understated a Burgers Gauss–Newton step 4–5×; P0's gate, C2, the author, 2026-12-07). The
  file's MAT version checked: our `MatFileReader` reads v5 only, and a 4.1 GB `u` is likely
  v7.3 (CP4.3's open question 2: an HDF5 path, a sign-off for its dependency, or a one-off
  `.npz` conversion). *Needs:* CP0.2, P2's gate (waived 2026-12-09 by the author: "Burgers'
  accuracy is replicated (D3), its stall is not, and Navier–Stokes is now the main test of the
  stall, since its model is Li et al.'s published fourier_3d.py through PETScML's PyTorch
  backend (PyTorch's default initialisation, no reconstruction); CP2.3 and P2's gate continue
  in parallel"). Probe 2026-12-09: REF 0.37 s a step (44 s an epoch), L-BFGS 30–38 s a
  step, TR-GN and LS-GN out of memory at chunk 50 and about 1,000–1,250 s a step at chunk 20
  (31.4 GiB torch, about 69 GiB on the device; CG 1–4 iterations), so D5's 24 h cap binds for all but REF
  (projection in the plan). Signed off 2026-12-09 (the author): the four unused `BatchNorm3d` removed
  before PETScML sees the model (6,558,377 trained, as CP4.3); no conversion, the N1200 file
  (MAT v5, sha256 `8a2d4f1e…1fa51`) equal to the N5000 file's (MAT v7.3, `78b8d9e8…ee78`)
  first 1,000 and last 200 samples bit for bit, `fourier_3d.py`'s split; REF's DLPack calls
  in the protocol form by the driver's `protocol_dlpack`, PETScML's code not edited.
  *Machines:* the VM.
- [x] **CP4.2a Navier–Stokes in their code: the first runs** (CP4.2 split 2026-12-10 by the
  author). Done 2026-12-10: `docs/replication/tasks/CP4.2.md`,
  `docs/replication/results/CP4.2a.md`. REF 50 epochs (best 0.0284), L-BFGS 60 steps
  (0.1973), TR-GN δ₀ 10 14 steps (0.1264, stopped); the plateau statistic against Fig. 3, H4's
  check (L-BFGS 8 steps at the top against 6 epochs; Fig. 3 re-read 2026-12-10 in
  `tasks/CP4.2b.md`: 15), H1's reading (δ₀ 10 shortens the plateau
  by one step), the cost per step (612 s + 282 s a CG iteration; 3.0 h at step 14, CG 34). No
  code. *Needs:* CP4.1. *Machines:* the VM.
- [x] **CP4.2b Navier–Stokes in their code: to the caps.** Done 2026-12-14:
  `docs/replication/results/CP4.2.md` (plan `tasks/CP4.2b.md`). The four solvers at the published
  setting, to the end of their curves in Fig. 3 (REF about 500 epochs, TR-GN about 150, LS-GN
  about 200, L-BFGS about 5 × 10³) or D5's 24 h, and P2's ablations that mattered. *Done when:*
  `docs/replication/results/CP4.2.md` with D3's verdicts and the plateau statistic.
  Caps (signed off 2026-12-10, the author): D5's 24 h kept for every run; it ends TR-GN near
  step 16–17 (CP4.2a's cost), so TR-GN's and LS-GN's D3 accuracy reads "not reached within the
  cap" with the metric reached, and the plateau is judged in full. Its first runs: TR-GN δ₀ 0.2
  (25 steps, GPU 1) and LS-GN (20 steps, GPU 0), started for CP4.2a on CP4.1's code; it also
  checks whether TR-GN's oracle call stays near 80 s when alone (CP4.1's probe: 192–211 s in
  steps 4–5).
  REF to 500 epochs and L-BFGS to 24 h cancelled 2026-12-11 (the author): REF and L-BFGS rest
  on CP4.2a's 50-epoch and 60-step runs, their D3 accuracy left open, the plateau judged.
  TR-GN and LS-GN at `--chunk 20` (50 runs out of memory).
  `fourier_3d.py`'s four unused `BatchNorm3d(20)` are removed before PETScML sees the model
  (CP4.1's sign-off, 2026-12-09: `TorchModel` cannot handle a parameter without a gradient),
  so no null directions from them (CP4.3's note on 160 null directions superseded).
  The shared harness (CP4.1's F2, CP2.3's F1–F2) is CP4.5's (the author, 2026-12-10).
  Also H5's evidence on Navier–Stokes (CP2.3's follow-up): `curvature.py`'s solver mode on
  their driver through PETScML's `Mat` (the PyTorch path unverified until then), at
  iterations 0–8 of TR-GN and LS-GN.
  Fig. 3 re-read 2026-12-10 (`tasks/CP4.2b.md`): the proposal's §2.1 Navier–Stokes column
  is corrected in its next draft (the author: the plateau at 0.56–0.568, just below the
  initial metric, not at 1.0; 4, 7 and 15 epochs at the top for LS-GN, TR-GN and L-BFGS).
  *Needs:* CP4.2a. *Machines:* the VM. *Sign-off:* D3's verdict where a solver misses:
  signed off (the D3 row; LS-GN 2026-12-11, TR-GN, REF and L-BFGS 2026-12-14). P2's ablations
  and H5's curvature moved to CP4.2c (the author, 2026-12-14).
- [x] **CP4.2c Navier–Stokes: P2's ablations and H5's curvature (parked; added 2026-12-14,
  CP4.2b's Q7, the author).** Folded into P5 as CP5.9 (draft 0.5, 2026-12-21; D19 open): its H1
  ablation answered by CP4.2a's δ₀ 10 and CP4.2's boundary log, its H6 seeds dropped, H5's
  curvature kept; ticked, folded, 2026-12-21 (D19 signed off). P2's ablations that mattered (H1, the trust region's ramp from
  δ₀; H6) and H5's evidence (`curvature.py`'s solver mode on their driver through PETScML's
  `Mat`, at iterations 0–8 of TR-GN and LS-GN) on Navier–Stokes, over TR-GN's plateau (about
  its first 8 steps, about 3–4 h a run at CP4.2's cost). *Done when:* a results file with each
  ablation's plateau against CP4.2's and H5's Ritz values. Parked: no VM runs until the author
  decides the Navier–Stokes stall belongs in the paper. *Needs:* CP4.2b; the author's decision.
  *Machines:* the VM.
- [x] **CP4.3 Navier–Stokes in Rust: data and model.** Done 2026-12-08:
  `docs/replication/tasks/CP4.3.md`. A loader for the Navier–Stokes
  `.mat` (`data/loaders/`, a catalogue entry), normalised as `fourier_3d.py`; the
  space-time model as an `FNO<5>` configuration with its parameter count tested against
  6,558,537 (a gap is a sign-off question, not accepted silently); a
  `train_navier_stokes` example with AdamW at their setting. *Done when:* loader and
  parameter-count tests; a 2-epoch smoke run on the Mac; constraint 1 shown by the
  bit-identity dumps. *Needs:* CP4.1 (waived 2026-12-08 by the author for the Rust code
  only, the loader, the model and the example; CP4.1's download, their driver and the VM
  probe stay behind P2's gate). *Machines:* the Mac. *Sign-off:* any parameter-count
  gap: signed off 2026-12-08 (the author): our 6,558,377 accepted, asserted as 6,558,537 −
  4 · 2 · 20, `fourier_3d.py`'s four `BatchNorm3d(20)` built and counted but never called.
- [x] **CP4.4 Our Navier–Stokes runs.** Done 2026-12-22 (`results/CP4.4.md`). A memory probe of our Gauss–Newton step (D7's
  batch proposed from it; the 1,000 repeated inputs are 6.6 GB in f32, CP4.3), then our AdamW and Gauss–Newton at seeds 42–44, set beside
  CP4.2 on the four axes. *Done when:* `docs/replication/results/CP4.4.md`. *Needs:*
  CP4.2b, CP4.3. *Machines:* the VM. *Sign-off:* D7's batch. Plan `tasks/CP4.4.md`. The probe
  done 2026-12-18 (`results/CP4.4.md`); D7 signed off 2026-12-18 (the full batch accumulated
  over chunks of 50) and CP4.4 split (the author) into:
  - [x] **CP4.4a The chunked Gauss–Newton residual.** The full batch's residual, gradient and
    curvature products accumulated over chunks in `optim/gauss_newton/`, with `GN_CHUNK` in
    the training examples; today's unchunked path bit for bit unchanged. *Done when* (the plan's, under the author's split): tests
    that a chunked step equals the unchunked one on one batch (to f32 summation order) and that
    the unchunked path is unchanged (the Gauss–Newton tests unedited, the `fno_bit_identity`
    dumps); a short Navier–Stokes smoke at `GN_CHUNK=2` on the Mac. *Needs:* D7. *Machines:*
    the Mac. Done 2026-12-18 (`tasks/CP4.4a.md`: `GaussNewton::step_chunked`,
    `GaussNewtonConfig::chunk_size`, `GN_CHUNK`; the chunked step equal to the whole one to
    f32 summation order and in f64 to 1e-9; the dumps identical; the smoke's step identical
    but for ρ, the predicted reduction, the Ritz values and `train_mse` in the 6th–7th
    digit, ‖p‖ in the 9th, CG's relative residual in the 4th).
  - [x] **CP4.4b The runs.** Done 2026-12-22 (`results/CP4.4.md`). AdamW (the 500-epoch schedule, stopped at D5's 24 h; Q2, the
    author, 2026-12-18) and Gauss–Newton (the full batch in chunks of 50, to D5's 24 h) at
    seeds 42–44, set beside CP4.2 on the four axes, in `results/CP4.4.md`. *Needs:* CP4.4a;
    the author's go. *Machines:* the VM. Started 2026-12-19 (the author's go; plan
    `tasks/CP4.4b.md`; a profiling probe asked for 2026-12-18 set aside by the author, its draft
    #313). Our Gauss–Newton stalls at every seed (13 steps within 24 h, all at or above 0.56;
    never below 0.5), so D22's re-scoping condition is not met; AdamW 0.90–1.20× REF over
    epochs 1–50, 0.0171–0.0188 at 24 h.
  - [x] **CP4.4c The profiling probe** (added 2026-12-18, the author's go; run before CP4.4b).
    Where one Navier–Stokes training step's time goes on one A100 at D7's setting (forward,
    backward, the J v forwards, CG's vector work, host overhead), AdamW's time per batch, and
    the speed-up and accuracy cost of TF32 (both) and mixed precision (AdamW), beside
    PETScML's per-pass cost. *Done when:* the results in `results/CP4.4.md` with a
    recommendation to the author: CP4.4b as planned, or a change first (each a decision).
    *Needs:* CP4.4a's code. *Machines:* the VM, about 1–2 h. Plan `tasks/CP4.4c.md`.
    Done 2026-12-22 (`results/CP4.4.md`, "CP4.4c: the profile"): about 90 % of a Gauss–Newton
    step is forward passes, over half of it the finite-difference J v; TF32 and f16 save no
    time, and f16 trains worse; a CG iteration costs 2.2–2.4 times PETScML's. Set aside
    2026-12-19, resumed and run 2026-12-22, after CP4.4b had started, so the recommendation looks
    back: keep its runs.
- [x] **CP4.5 The driver's harness (P1's gate, Q4; added 2026-12-10, the author, as
  "CP2.8").** (Plan and record `docs/replication/tasks/CP4.5.md`;
  implemented 2026-12-14, done 2026-12-16: the Navier–Stokes TR-GN, LS-GN and L-BFGS
  comparison with `main`, which the author kept the task open for on 2026-12-15, ran on the
  VM and was accepted as passed by the author on 2026-12-16.)
  P1's milestone review (`gates/P1.md` §4), no output change: one `--start
  <spec>` in `burgers_fno.py` with `curvature.py`'s spec in place of `--init`, `--fc2-scale`
  and `--start`, run names byte-identical (B1); `tools/petscml/petscml_run.py` (the
  run-layout writer, the monitor, the log parser, the launcher) imported by `burgers_fno.py`,
  `curvature.py` and CP4.1's Navier–Stokes driver, so `navier_stokes_fno.py` imports no JAX
  module (CP4.1's F2 and CP2.3's F1–F2, folded in 2026-12-10 by the author: start, the monitor,
  train, finish, the evaluator, `_versions`, `Run.model`, explicit `build_second_order`
  parameters);
  the solver table with its configure hooks (F4); `vm_env.sh` (F3); F6, F7; and from P2's
  gate (Q5, the author, 2026-12-10) its review's F4 (`curvature.py`'s `--solver` list from
  `SECOND_ORDER`), F5 (`Trial.cauchy` renamed `Trial.no_solve`) and P1's F5 (`parse_args`'
  checks folded into B1's `--start`). P0's findings 3
  and 4 closed as won't-do (no MLflow export of these runs; our Adam epochs have equal
  steps). *Done when:* the writer fixture byte for byte, the default draw's hash and a dry
  run of every queue unchanged. *Needs:* CP4.2b (CP4.1's driver is changing now and CP4.2 is
  the main aim, the author). *Machines:* the Mac.
- [x] **CP4.6 Our oracle rule and `CgStop` in one place (P2's gate, Q5; added 2026-12-10,
  the author).** (Plan and record `docs/replication/tasks/CP4.6.md`; done 2026-12-10.) P2's milestone review (`gates/P2.md` §4), no output change: the rule that
  counts our oracle calls, now split between `runs/curve.rs` and `optim/gauss_newton/step.rs`
  with no test pinning the backward costs, in one place (F1); `CgStop`'s `FromStr` (F3); the
  sentence in `RunCurve`'s docs that names the two `cg_stop` vocabularies (F2). *Done when:*
  CP0.3's table and `replication_plots` on every run directory unchanged byte for byte, and
  the `fno_bit_identity` dumps. *Needs:* nothing; before CP4.4, which compares our oracle
  counts with theirs. *Machines:* the Mac.

## P5: Why the Navier–Stokes stall happens

Added 2026-12-21 (the author's requests; proposal draft 0.5, §5.1 and §7.1; D14–D19, D21 and
D22 signed off 2026-12-21, D20 decided the same day: f16 out of P5).
The baseline is CP4.4b's six runs, AdamW and Gauss–Newton at seeds 42–44 (the author,
2026-12-21). Every arm changes one factor from it, runs at seed 42 first to D5's 24 h (D21),
and is reported on the four axes (epochs, steps, oracle calls, wall clock) with peak memory,
beside the baseline's spread, through `replication_plots` with CP5.10's runtime figure. Set
beside PETScML's runs, wall clock is each code's time to a result, not a controlled
comparison (proposal §4). GPU-hours are on one A100.

**Gate:** a verdict per H8–H12 (proposal §5.1: cause, contributes, or ruled out) for the
Navier–Stokes stall of our Gauss–Newton, each from its arm;
CP5.1's recommendation on stochastic arms; every arm on the four axes beside CP4.4b.

- [ ] **CP5.1 The reading: stochastic against deterministic second-order methods (H12).**
  A references file in the style of `docs/optimisers/references.md` (a key table, the
  version read, anything unchecked marked **not verified**): stochastic and sub-sampled
  Gauss–Newton and Newton methods (sub-sampled curvature with a full or large-batch
  gradient, mini-batch Gauss–Newton, their convergence conditions and batch growth), and
  what they predict for a deterministic full-batch method at a stall. Candidates to check,
  each read before it is cited: Martens (2010, Hessian-free); Byrd, Chin, Neveitt and Nocedal
  (2011, stochastic Hessian information); Roosta-Khorasani and Mahoney (sub-sampled Newton);
  Bollapragada, Byrd and Nocedal (sub-sampled Newton); Gargiani, Zanelli, Diehl and Hutter
  (2020, stochastic generalised Gauss–Newton); Loshchilov and Hutter (decoupled weight decay,
  for H8). *Done when:* `docs/replication/references.md`, ending with a recommendation:
  whether GN-200 (CP5.4) answers H12, or which further stochastic arm belongs in P5, with its
  cost. *Needs:* D14. *Machines:* the Mac (web pages by plain HTTP or archived copies).
- [x] **CP5.10 The runtime figure (added 2026-12-21, the author; numbered last, taken
  before P5's VM runs).** Done 2026-12-27 (`tasks/CP5.10.md`; CP5.4's and CP5.5's reports will add it in
  #337). `examples/predict/replication_plots.rs` (CP0.3) draws today two
  figures beside its table, `<stem>_test.png` and `<stem>_loss.png`, four log–log panels each
  (epochs, optimiser steps, oracle calls, wall clock). It gains a third, `<stem>_time.png`, per
  run set: the best-so-far test metric, and the training loss (eq. 6) for the runs that record
  it, against wall clock in hours on a **linear** axis, the metric on a log axis; each run's
  plateau (D5, in seconds, the table's) marked by its start and end on the curve. Linear, not
  log, because time to a result and the plateau's length then read directly off the axis, and
  the initial point (time 0, CP0.4) can be drawn, which a log axis leaves out; the runs span
  minutes (Burgers, 10–30 min, P1's gate) to days (CP4.2's TR-GN, 52.2 h), and each set is
  drawn on its own axis. Size: about 100 lines in the example, with a unit test of the
  plateau's marks in hours; no crate change. Then regenerated on the Mac for every run set
  already reported, each results file gaining a line naming the figure and Section 4's note
  (wall clock across the two code bases is each code's time to a result, not a controlled
  comparison of the methods: libraries, precision and solver internals differ): `CP0.3.md`,
  `CP1.1.md`, `CP1.2.md`, `CP1.3.md`, `CP1.4.md`, `CP2.1.md`, `CP2.2.md`, `CP2.4.md`,
  `CP2.5.md`, `CP2.7.md`, `CP4.2.md`, and `CP4.4.md` once #319 (CP4.4b) has merged; every P5
  results file uses it. From CP4.4b
  (2026-12-22, the orchestrator's request): one colour family per solver, our runs solid and
  PETScML's dashed, needs a change to the example (it has no style option, and gnuplot's colours
  repeat after eight curves); in the new figure, or in the two existing ones if the author lifts
  their byte-for-byte condition. *Done when:* the unit test; the existing table and the two existing
  PNGs byte for byte against `main`'s on every regenerated run set (constraint 1 for this
  example's outputs); the twelve results files (eleven if CP4.4b has not merged, CP4.4's then
  added by CP4.4b's or the next P5 task) updated. *Needs:* CP0.3 (done), D14. *Machines:* the
  Mac (the run directories in the main checkout's `runs/`).
- [x] **CP5.2 Adam on Navier–Stokes (code; only under D15 (b)).** Closed unneeded 2026-12-21:
  D15 signed off as (a), Adam as AdamW at `WEIGHT_DECAY=0`. `Arm::Adam` in
  `train_navier_stokes`'s `plain_arms` (today `&[Arm::AdamW]`, `examples/train/navier_stokes.rs`),
  run on AdamW's step schedule (the rate halved every `EPOCHS / 5`) and accepting
  `TIME_BUDGET_S`, at weight decay 0; every other example's Adam (the cosine, no budget)
  unchanged. *Done when:* the configs of every existing arm and example equal to `main`'s;
  a 1-epoch smoke on the Mac. Closed unneeded under D15 (a). *Needs:* D15 (b), CP4.4b
  merged (its `TIME_BUDGET_S` for AdamW). *Machines:* the Mac.
- [x] **CP5.3 The fixed damping and the warm start (code).** In `examples/train/common/`:
  `GN_LAMBDA_FIXED=<λ>` sets the Gauss–Newton config's λ₀, λ_min and λ_max to λ (D17: 1e-8;
  `GaussNewton` asserts 0 < λ_min, so no crate change), a rejected step as D17 defines it; `SAVE_EPOCHS=<k,...>` saves a
  run's weights after each named epoch, and `INIT_WEIGHTS=<file>` starts a run from saved
  weights in place of its seed's draw (D18; the existing `OPTIMIZER=hybrid` is Adam at batch 10
  throughout, so it cannot stand in; CP1.2's `--save-epochs` and CP4.5's `--start`, in
  Rust); a Navier–Stokes mode of unpreconditioned `lanczos` (Phase 10 T6's) on G + μI at saved
  weights on a 200-sample batch, for H10's κ. Unset, every run unchanged (constraint 1). *Done when:* tests of each variable; the
  `fno_bit_identity` dumps and a short run's `metrics.csv` against `main`'s; a Navier–Stokes
  smoke of each on the Mac (`GN_CHUNK=2`, as CP4.4a's). *Needs:* D17, D18, CP4.4b merged
  (its `common/` changes; taken before it at the orchestrator's request, 2026-12-21, the PR
  merging `origin/main` once #319 has). *Machines:* the Mac. Done 2026-12-21:
  `docs/replication/tasks/CP5.3.md`. In `examples/train/common/`: `GN_LAMBDA_FIXED`;
  `SAVE_EPOCHS` (`model_weights_epoch<k>.bpk`, k the epochs trained) and `INIT_WEIGHTS` (run
  name `_init`, the source in `init_weights.json`), both read before the run directory is made;
  in `runs/`, additive: `RunDir::save_epoch_weights`, `save_init_weights` / `init_weights` and
  `runs::load_weights`, which refuses a partial load; the example `navier_stokes_conditioning`
  (`<out.md> <run_dir> <weights.bpk> ...`: κ of G + μI by 30 steps of unpreconditioned
  `lanczos` on the first 200 training samples in chunks of 50, μ 1e-4). The dumps identical
  to `main`'s, and AdamW and Gauss–Newton runs with the variables unset equal to `main`'s but
  for wall times; the Mac smokes in the plan. Follow-ups (code-quality review): one public
  damped G v and one Rademacher helper in `optim/gauss_newton/` once CK1.1 and CO6.1 have
  merged, the example's copies then dropped (F2); `RunDir::load_model` on `load_weights`,
  refusing extra tensors, after checking that every existing run still loads (F5); `Session`'s
  `resume` and `init_weights` as one enum (F6); for the next task that touches them.
- [ ] **CP5.4 GN-200: the batch (H11, H12).** The baseline Gauss–Newton at
  `GN_BATCH_SIZE=200` (5 steps an epoch, the baseline's chunk), seed 42, to 24 h; the stall in steps
  and in epochs against the baseline's; the measured cost a step (CP4.4's probe projects
  about 18 min). *Done when:* `docs/replication/results/CP5.4.md` with H11's verdict and
  H12's arm; the stall per epoch on the test metric (5 steps an epoch) and per step on
  `gn_steps.csv`'s batch Φ. *Needs:* CP4.4b, D19, D21, D22. *Machines:* the VM. About 24 GPU-hours (48
  more for seeds 43–44).
- [ ] **CP5.5 Adam and GN-μ0: the problem (H8).** Adam (D15: AdamW at `WEIGHT_DECAY=0`, or
  CP5.2's arm) and the baseline Gauss–Newton at `GN_WEIGHT_DECAY=0` (D16), seed 42, to
  24 h, each beside its baseline arm. *Done when:* `docs/replication/results/CP5.5.md` with
  H8's verdict. *Needs:* CP4.4b, D15 (CP5.2 under (b)), D16, D21, D22. *Machines:* the VM.
  About 48 GPU-hours (96 more for seeds).
- [ ] **CP5.6 GN-fixed: the damping (H10).** GN-fixed and LM-200 (D17: batch 200, CG ≤ 20),
  seed 42, to 24 h each, weights saved at about 3 points for `lanczos`: the steps at the top, then whether its loss stops falling, against κ of
  G + μI by unpreconditioned `lanczos` at a few steps (`gn_steps.csv`'s Ritz extremes are of the
  preconditioned, damped matrix); LM-200 not run if CP5.4's GN-200 never exceeds 20 CG
  iterations (it is then LM-200); the ceiling's statistic fixed in the plan before
  the run. *Done when:* `docs/replication/results/CP5.6.md` with H10's verdict, both
  readings (the ramp, the ceiling). *Needs:* CP5.3, D17, D21, D22. *Machines:* the VM.
  About 54 GPU-hours (96 more for seeds). CP5.4's GN-200 took 48–100 CG iterations after its
  plateau (#337), so LM-200 runs, and its cap of 20 binds (recorded, as D17 asks). With
  CP5.3's code: `GN_LAMBDA_FIXED=1e-8 GN_BATCH_SIZE=200 GN_CG_MAX_ITERS=20 GN_CHUNK=50`,
  `SAVE_EPOCHS` for `lanczos`'s points, κ by `navier_stokes_conditioning` (its defaults: 200
  samples, chunks of 50, CP4.4b's chunk).
- [ ] **CP5.7 The hybrid on Navier–Stokes (H9).** One AdamW run at seed 42 on the
  baseline's 500-epoch schedule (not `EPOCHS=10`, which would halve the rate every 2 epochs),
  saving its weights after epochs 1 and 10 and stopped there (about 10 min an epoch, so about
  2 h), then the baseline
  Gauss–Newton from each to 24 h (Hybrid-1, Hybrid-10; D18). *Done when:*
  `docs/replication/results/CP5.7.md`: the prefix's epochs, oracle calls and seconds counted on the four
  axes; the stall per k against the baseline Gauss–Newton
  (k = 0) and H9's verdict, with CP5.9's curvature (their code's, so by analogy). *Needs:* CP5.3, D18, D21,
  D22. *Machines:* the VM. About 50 GPU-hours (100 more for seeds). With CP5.3's code: the
  prefix at `SAVE_EPOCHS=1,10`, stopped once its log prints "weights after epoch 10 written"
  (the file is then whole) or by `TIME_BUDGET_S` (AdamW's since CP4.4b); a killed run writes
  no `costs.json`, so the prefix is then counted from its `metrics.csv`; the hybrids at
  `INIT_WEIGHTS=<prefix>/model_weights_epoch1.bpk` and `…epoch10.bpk`, each recording its
  source in `init_weights.json`. A run stopped before a named epoch never prints its line, so
  the script also gives up when the run exits (the plan review's advisory).
- [x] **CP5.8 AdamW in f16 (removed 2026-12-21, D20).** f16 and TF32 move to the library's M5
  (#320) as cost comparisons; P5 stays on the stall (the author). Gauss–Newton in f16 is a
  known limit, not a task (D20's row).
- [ ] **CP5.9 Their curvature on Navier–Stokes (H5; CP4.2c folded in, D19).**
  `curvature.py`'s solver mode on their Navier–Stokes driver through PETScML's `Mat` (the
  PyTorch path verified first), at iterations 0–8 of TR-GN and LS-GN, f64: the gradient's
  place in G's spectrum and H/G along it (CP2.3's measures), beside our side's κ from CP5.3's
  unpreconditioned `lanczos` (`gn_steps.csv`'s Ritz values are of the preconditioned, damped
  matrix, so not comparable). *Done when:* `docs/replication/results/CP5.9.md`
  with H5's evidence on Navier–Stokes. *Needs:* CP4.2b, D19. *Machines:* the VM. About 10
  GPU-hours.
