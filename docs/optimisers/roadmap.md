# Optimiser benchmarks roadmap

The tasks of `docs/design/optimisers.md` (draft 0.3), Sections 10 and 14, in the order they are
taken. The proposal is the full record: where a task's *Done when* and the proposal differ,
the proposal wins. Progress is logged in `docs/optimisers/progress.md`; each task's plan is
`docs/optimisers/tasks/<ID>.md`, written when it starts; each milestone's gate report is
`docs/optimisers/gates/<milestone>.md`. Reading notes: `docs/optimisers/references.md`.

Status: **planning.** Draft 0.1 written 2026-11-24, draft 0.2 (the Burgers replication as
O1; the former O1–O4 renumbered O2–O5) the same day, corrected after an independent check
(#128). D0 and D2 signed off 2026-11-24. CO3.1 (2026-11-24, cuda 2026-11-25): `linalg` enabled,
constraint 1 shown, flex, metal and cuda measured; D9 signed off 2026-11-25. Next CO0.1 and
CO0.2 (the VM, running at the author's go, 2026-11-25); D8, D10 and D11 signed off
2026-11-25, so CO3.2 (SOAP) and CO1.1 (the Burgers recipe; after CM0.3, merged) are runnable.
D3, D4, D7, D12 and D13 signed off 2026-11-25: CO1.2 runs after CO1.1, CO3.3 after CO3.2
and CO0.1, CO2.1 after CO1.1 (all three change `training/`, one at a time). CO3.2
(2026-11-25): `optim/soap/`, SOAP as Burn's per-parameter `Optimizer`, the §9 tests
passing; next for O3, CO3.3 (its D7 and D13 now signed off). CO0.2
(2026-11-25): the Gauss–Newton step profile on cuda, `docs/optimisers/results/CO0.2.md`.
CO1.1 done 2026-11-25 (A1 seed 42 inside D10's band); next in O1 CO1.2 (D12 signed off), and
the library's CM0.6 may take `training/` once CO1.1 is merged. CO1.2 done 2026-11-26: every
O1 cell runs from `train_burgers` and `train_darcy` (`EPOCHS` added, the author's choice of
2026-11-26); next CO1.3 on the VM, and `training/` free for CO2.1, CO1.5, CM0.6, CO3.3.
CO0.1 done 2026-11-27 (B = 2,952 s, E = 915; D1 cap 150): at equal time GN200-D at μ = 0
is ahead of Adam on average (6.34e-3 against 1.03e-2, 4 of 5 seeds), at 5,400 s on all
three; next in O0 CO0.3 (the Adam step profile). CO0.4 done 2026-11-27: the
training examples read the commit at the start, and `RunDir::create` never reuses a
directory; its leftovers are CO0.5. CO2.1 done 2026-11-27: the L-BFGS arm
(`OPTIMIZER=lbfgs` in `train_poisson`), resumed bit for bit on flex; next in O2 CO2.2
(the pilot, on the VM; its grid now names `max_eval`), and `training/` free again. CO1.5
done 2026-11-27: `trainer.rs`'s tests in `training/trainer/tests.rs`, the same 26 by name;
`training/` free for CM0.6 and CO3.3 (and the optional CO1.6). CO0.3 done 2026-11-27: Adam's
3.6× is host time issuing tensor work in Burn 0.23 (forward, backward and the update alike;
TF32 not the cause); a fix would be a later task. CO2.2 done 2026-11-29 (VM runs 2026-11-28):
`max_iter` 20 beats 1 and history 100 beats 10 at equal time, every cell about 2× Adam's
error 4 (best 1.85e-2 against 9.64e-3, seed 42); D5 proposed (history 10, `max_iter` 20,
`max_eval` 25), signed off 2026-12-02. CO0.5 done 2026-12-02: a collided run directory is
`<name>_<k>_<secs>`, so it exports with its true start; its part (2) moved to laplace3d's CL4.3. CO3.3's code done
2026-11-27 (draft PR): the SOAP arm (`OPTIMIZER=soap`), resumed bit for bit on flex; its
pilot ran 2026-11-28: lr 3e-3 beat Adam at equal time on seed 42 (error 4 −10 % and −13 %),
both lr 1e-3 cells failed in the first basis's SVD. 2026-12-02: the author's answers taken
(the first basis by host f64 Jacobi, D9 amended; SOAP's `EPOCHS` matched to the budget).
CO3.3 done 2026-12-02: the rerun at `23c787f` completed every cell; lr 1e-3, f = 10 best (error
4 5.36e-3, 44 % below Adam at equal time, seed 42); D6 proposed, signed off 2026-12-02 as
proposed (one seed; margin 11 % to lr 3e-3, f = 10). CO2.3 done 2026-12-02: the L-BFGS resume
test's random failures were its init (Burn's lazy parameters draw from Flex's process-wide
RNG, which parallel tests share), now deterministic weights; `training/` free again (library
CM1.7 next). Next for O4, CO4.1 once D14 is signed off. CO1.3 done 2026-12-03: A1 inside D10's
band (1.05e-3, ratio 0.75); PETScML's gap A1 → G0 is 4.9× at equal time and 5.0× at 6T,
none of it the weight decay (A0 equals A1) and all of it the optimiser; G1 and C1 trapped by
their coupled decay; G0-200 equals G0 at a fifth of the oracle calls. Next in O1 CO1.4 (the
Darcy 2 × 2, the VM). CO1.6 done 2026-12-04: `trainer/tests.rs` split by subject into
`trainer/tests/`, the same 36 tests; `training/` free again. O0 gate closed 2026-12-09 (`docs/optimisers/gates/O0.md`): met;
D1 confirmed; the proposal's O0 corrections applied (draft 0.2); no fix for Burn 0.23's
Adam slowdown before O4; `gn_profile` and `adam_profile` frozen as CO0.2's and CO0.3's
measurement tools; CO0.6 (the tidy) added. O1 gate closed 2026-12-09 (`docs/optimisers/gates/O1.md`): met on
Burgers; CO1.4 (Darcy) moved outside the gate; the verdict worded "the optimiser's, about
5×, not an order of magnitude"; D14 signed off (Burgers in O4, weight decay 0 only); CO1.7
and CO1.8 (the tidies) added. O2 gate closed 2026-12-09 (`docs/optimisers/gates/O2.md`): met;
the proposal's O2 corrections applied; CO2.4 (the flaky strong-Wolfe test) and CO2.5 (the
second-order arms tidy) added; CO4.1 to set D5's literals explicitly. O3 gate closed
2026-12-09 (`docs/optimisers/gates/O3.md`): met; the proposal's O3 corrections applied;
CO3.4 (the SOAP tidy) added; CO4.1's line records what #202 must take in from the four
gates. O0–O3 closed: next for O4, CO2.4, then CO4.1 when the VM is free. CO2.4 done
2026-12-09: the strong-Wolfe test deterministic (shared weights at scale 1, no seed); its
acceptance amended by the author (two pre-existing library flakes left to the library
objective). Next for O4, CO4.1 when the VM is free; in `training/`, CO2.5 (with the `optim/`
copies of the helper, item 7). CO0.6 done 2026-12-10 (Q1 signed off 2026-12-10: (a)): `gn_profile`'s
warm-start rule the library's, `RunDir::start_secs`, `EPOCHS` read in `training_config`
and the commit in `session`; configs byte for byte as `main`'s. Next in the examples, CO1.7
once CO0.6 is merged. CO3.4 done 2026-12-10: a `soap_epoch` bit-identity case,
`log_first_refresh` removed, stale text, the spike's fingerprint deleted, SOAP's Jacobi
limit named; every dump equal to `main`'s. CO1.7 done 2026-12-10: the examples' run lifecycle and the
optimiser (`Arm`) once in `common`, new AdamW runs named `_adamw`, the run scripts' variables
from the sources; its item 4 moved to CO2.5 (Q1 (a)); CO1.9 (the second pass) added. CO2.5
done 2026-12-10: the second-order arms tidy (one enum, one step sink, one metrics forward,
the pass rule once, shared test helpers); `Literals::lbfgs` moved to CO1.9 by the author,
the old pass names kept for CO1.9 and the fixtures wrapper for CO1.8. CO1.9 done 2026-12-10:
`examples/train/common/` in `config.rs` and `run.rs`, a `Session` from `create_run` and
`reopen`, `costs.json` built once, `LbfgsLiterals` (from CO2.5, the author, 2026-12-10), the
one-device assert kept, its body `one_device_only()` (Q1 (a)), the passes through
`StepFilePasses::with_metrics_forwards`; configs and run names equal to `main`'s in 42 cells.
Next in `training/`, CO1.8 after CM1.9b; in the examples, CO1.10. CO1.8 done 2026-12-10: the
training config tidy (one loss match, one per-sample relative L², the decay's owner named, the
Adam path's settings cleared off it, the fixtures wrapper deleted); configs unchanged with no
variable set; every dump equal to `main`'s. Next in the examples, CO1.10. CO1.10 done 2026-12-14:
`hybrid_adam_epochs` in `GnLiterals`; configs and run names equal to `main`'s in 49 cells. The
examples' tidy is done; next for O4, CO4.1 when the VM is free. 2026-12-21: draft 0.3 adds O6
(second-order optimisers across GPUs, the author's request of 2026-12-21; proposal §14):
CO6.1, CO6.2a, CO6.2b, CO6.3, CO6.4; D15–D19 signed off 2026-12-21 (the author), as
recommended, so CO6.1 is runnable; nothing in O0–O5 changes. CO6.1 done 2026-12-21:
`GaussNewton::step_sharded`, a step's products on replicas (one problem and one chunk list
each), a scoped thread per replica, bit for bit `step_chunked` on one chunk per replica on
flex; `step_chunked` unchanged. Next for O6, CO6.2a; CO6.5 (its tail on preconditioning
CK1.1's shared step parts) once CK1.1 merges. CO6.5 done 2026-12-27: one step body over
the products for one device and several; the sharded step keeps refusing the output-space
solve. CO6.2a done 2026-12-27: plain Gauss–Newton
trains on Phase 9 T2's replicas (`train_epoch_gn` with `step_sharded`; the Hybrid arm and
the output-space solve stay one-device), resumed bit for bit on flex. Next for O6, CO6.2b
(the examples' `TRAIN_DEVICES`), then CO6.2c (the per-device plumbing shared).

## How to read this file

- `- [ ]` is open, `- [x]` done. The tick is part of the task's own pull request, so a task
  counts as done once that PR is merged into `main`.
- A task is **runnable** when it is open, has no branch or open PR, and everything in its
  *Needs* is done: the tasks ticked on `main`, the decisions signed off in the table below.
  Every task also needs **D0**.
- `/next-task` (`.claude/skills/next-task`) takes the first runnable task in the order of
  this file unless the author names one; `/milestone-gate` closes a milestone by writing
  its gate report and changing its `**Gate:**` line to `**Gate (closed <YYYY-MM-DD>):**`.
- A task too big for one reviewable PR is split here into lettered sub-tasks (CO3.2a,
  CO3.2b), each with its own *Done when* and *Needs*, before it starts.
- Task IDs are `CO<milestone>.<n>`; milestones are O0–O6. Always name the objective with
  the number in prose elsewhere ("optimisers CO2.1").
- *Needs* may name another objective's task by its ID (`CL4.2` is the 3D objective's); it is
  met when ticked on `main` in that objective's roadmap.
- *Machines* names what a task's runs need besides the Mac. *Sign-off* marks a task whose
  PR ends with questions for the author.
- **Constraint 1** applies to every task: every existing output stays bit for bit identical,
  the Adam and Gauss–Newton paths included (proposal §1.4).

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | Draft 0.2 of the proposal as the plan of record | after the author's review | – | every task | signed off 2026-11-24: draft 0.2, with the corrections of #128, as the plan of record |
| D1 | The reference Gauss–Newton arm | GN200-D at μ = 0; CG cap 50 or 150 from CO0.1 | CO0.1 | CO4.1 | signed off 2026-11-26: cap 150 (CO0.1's proposal; given with stage 3's go, through the coordinating session); confirmed by the author 2026-12-09 at the O0 gate (Q1) |
| D2 | Seeds and budgets | seeds 42–46; equal time (CO0.1's Adam mean) and 5,400 s, every arm at both | – | CO0.1 | signed off 2026-11-24: as recommended (seeds 42–46; equal time and 5,400 s, every arm at both); amended 2026-11-25 by the author: seeds 42–44 at 5,400 s, 42–46 at equal time; 2026-11-25, after Adam measured about 3.6× slower on Burn 0.23 (CO0.1): keep 5,400 s |
| D3 | L-BFGS's objective and weight decay | Φ at μ = 0 | – | CO2.1 | signed off 2026-11-25: Φ, Gauss–Newton's objective, at μ ∈ {0, 1e-4} (widened by D13; ½μ‖θ‖² in the closure) |
| D4 | L-BFGS's batch | one batch of 1,000; accumulation if memory requires | – | CO2.1 | signed off 2026-11-25: as recommended |
| D5 | L-BFGS's settings | strong Wolfe, lr 1; history and `max_iter` from the pilot | CO2.2 | CO4.1 | signed off 2026-12-02: history 10, `max_iter` 20, `max_eval` 25 (H10-I20), strong Wolfe, lr 1, as proposed by the plan's rule, with the one-seed caveat recorded (`docs/optimisers/results/CO2.2.md`); `train_poisson`'s literals (history 100, `max_eval` unset) are CO4.1's to set |
| D6 | SOAP's hyperparameters | lr 1e-3 cosine, wd 1e-4, β (0.95, 0.95), f = 10; pilot lr ∈ {1e-3, 3e-3}, f ∈ {10, 50} | CO3.3 | CO4.1 | signed off 2026-12-02: lr 1e-3 cosine, f = 10, decoupled weight decay 1e-4, β (0.95, 0.95), `EPOCHS` matched to the budget (269 at B = 2,952 s), as proposed in #189 (CO3.3, `docs/optimisers/results/CO3.3.md`); one seed (42), margin 11 % to lr 3e-3, f = 10 |
| D7 | Pass accounting for the new arms | one forward and one backward per SOAP step and per L-BFGS closure evaluation; SOAP's preconditioner work as time | – | CO2.1, CO3.3 | signed off 2026-11-25: as recommended |
| D8 | SOAP's handling of the spectral tensors | one factor per dimension; re and im separate; biases on Adam | – | CO3.2 | signed off 2026-11-25: option A as recommended (one factor per dimension; re and im separate; biases on Adam) |
| D9 | Where SOAP's linear algebra runs | `linalg` enabled; first basis by host `svd`, refreshes by device `qr` if CO3.1 passes, else host | CO3.1 | CO3.2 | signed off 2026-11-25: host `svd` for the first basis and host QR for the refreshes, on every backend (one code path; CO3.1, `spikes/linalg/REPORT.md`); amended 2026-12-02 (CO3.3's question 3): the first basis by a host f64 cyclic Jacobi eigendecomposition, sorted descending, in place of Burn's `svd` (which failed to converge on rank-deficient first factors in CO3.3's pilot); f32 factors with the f64 refresh stand (question 1) |
| D10 | O1's fidelity to PETScML | their data, model (GELU option), loss (eq. 6, squared-loss option for Adam), metric and reference recipe; f32, our Levenberg–Marquardt GN; reproduced if A1's mean is within a factor 2 of 0.0014 | – | CO1.1 | signed off 2026-11-25: as recommended |
| D11 | O1's Adam arms | AdamW, lr 1e-3 halved every 100 epochs, batch 20, 500 epochs, ε 1e-8, weight decay 1e-4 (A1) and 0 (A0); our Adam (coupled L2) at 0 and 1e-4 as two more cells | – | CO1.1 | signed off 2026-11-25: as recommended, the coupled-Adam cells included |
| D12 | O1's Gauss–Newton arm | full batch, CG cap 100, Phase 10's damping, the Hutchinson diagonal (fixed, not D1's), μ = 0 (G0) and 1e-4 (G1); G0-200, G0 at batch 200 | – | CO1.2 | signed off 2026-11-25: as recommended, G0-200 included |
| D13 | Weight decay as a factor in O4 | every arm at weight decay 0 and 1e-4 (D3 and D6 widened); doubles O4's cost | – | CO2.1, CO3.3, CO4.1 | signed off 2026-11-25: every arm at weight decay 0 and 1e-4 |
| D14 | Burgers in O4 | the four arms on O1's Burgers setting, equal time, seeds 42–46 | – | CO4.1 | signed off 2026-12-09 (the O1 gate, Q4): the four arms on O1's Burgers setting at equal time, seeds 42–46, weight decay 0 only (D13 not applied to the Burgers cells; O1 settled the decay there), about 6.7 GPU-h |
| D15 | O6 (draft 0.3) as a milestone of its own | independent of O4 and O5, not under O4 (a faster arm would move O4's one-A100 equal-time comparison); draft 0.3 as O6's plan | – | every O6 task | signed off 2026-12-21 (the author), as recommended |
| D16 | How O6 drives the devices | one host thread per device for each step's products; fallback the training thread in turn | – | CO6.1 | signed off 2026-12-21 (the author), as recommended |
| D17 | What crosses devices in O6 | parameter-sized vectors only; CG, λ, the warm start, the diagonal and the state on the first device; every device a whole copy of the training split | – | CO6.1 | signed off 2026-12-21 (the author), as recommended |
| D18 | L-BFGS and SOAP in O6 | CO6.4 if CO6.3's two-device Poisson Gauss–Newton step at s = 64 is at least 1.2× faster; SOAP out of scope | CO6.3 | CO6.4 | signed off 2026-12-21 (the author), as recommended |
| D19 | O6's measurements | proposal §14.4: Navier–Stokes steps 0–3 and Poisson GN200-D at s = 64 and 128, 20 steps, one and two devices at one commit; speed-up per step and peak memory per process; no O6 number in O4 or O5 | – | CO6.3 | signed off 2026-12-21 (the author), as recommended |

## O0: Re-baseline on Burn 0.23

**Gate (closed 2026-12-09):** the reference arms measured on Burn 0.23 with five seeds; the equal-time budget
set; D1 put to the author; where a Gauss–Newton step's time goes.

- [x] **CO0.1 Reference arms on Burn 0.23.** (`docs/optimisers/results/CO0.1.md`) Adam (Phase 5 settings) on seeds 42–46, 500
  epochs, giving the equal-time budget; Adam at 5,400 s on seeds 42–44; GN200-D at μ = 0
  with CG cap 50 and 150 on seed 42 at both budgets, then the chosen cap on seeds 43–46 at
  equal time and 43–44 at 5,400 s (D2). Timed runs side by side on the two GPUs only after a
  check that the epoch times match a run alone (the step is host-bound, Phase 9 T3). *Done when:* a results table (`docs/optimisers/results/CO0.1.md`) against Phase 10's
  fork-era numbers, and D1 proposed. *Needs:* D2. *Machines:* the VM. *Sign-off:* D1.
- [x] **CO0.2 Cost profile of a Gauss–Newton step.** (`docs/optimisers/results/CO0.2.md`) Time per phase of one GN200-D step
  (the gradient, CG's JVPs and VJPs, backtracking, the Hutchinson refresh), passes per
  second on Burn 0.23 against Phase 10's. *Done when:* the profile table and a short list of
  where passes could be saved (for later work; nothing changed here). *Needs:* –.
  *Machines:* the VM.
- [x] **CO0.3 Cost profile of an Adam step.** Time per phase of one Adam step at batch 20
  (forward, backward, the optimiser update, the loader, the per-epoch evaluation and
  checkpoint) on Burn 0.23 against the fork, to explain why CO0.1's Adam epoch took about
  3.6× the fork's time (3,067 s for 500 epochs against 859.4 s) while a GN200 step slowed
  about 24 %. *Done when:* the profile table and where the extra time goes (nothing changed
  here; a fix, if any, is a later task, since it would move the equal-time budget).
  *Needs:* –. *Machines:* the VM. Done 2026-11-27: `docs/optimisers/results/CO0.3.md`
  (host-bound on both Burns, as far as a profile without device data shows; forward,
  backward, update and evaluation 3.0–4.1× slower on Burn 0.23; TF32 not the cause; candidate fixes listed there, none taken).
- [x] **CO0.4 Run provenance: the commit at the start, one directory per run.** Two
  faults CO0.1 hit. (1) `train_poisson` and `train_burgers` call `git_commit()` (`git
  rev-parse HEAD` in the source checkout) when they write `costs.json` at the end of a run,
  so a checkout moved during a run records the wrong commit (CO0.1's seeds 42 and 44
  recorded CO0.2's): read it once at the start and carry it to `costs.json`. (2)
  `RunDir::create` names a directory `<name>_<unix_secs>` and opens it with
  `create_dir_all`, which reuses an existing one, so two runs of the same name started in
  the same second write into one directory (CO0.1's two long GN runs on seed 42, 2026-11-26,
  both void): create it with `create_dir`, which fails if it exists, and on that failure try
  `<name>_<unix_secs>_<k>`. Names are unchanged unless two collide; no model output moves.
  Follow-ups of CO0.1 (the author, 2026-11-26), outside O0's gate. *Done when:* both
  examples read the commit before training; a test creates two run directories of one name
  in the same second and gets two directories. *Needs:* –. *Machines:* the Mac. Done
  2026-11-27: plan `docs/optimisers/tasks/CO0.4.md`; `train_darcy` fixed with them.
- [x] **CO0.5 Provenance leftovers of CO0.4.** (2026-12-02, `docs/optimisers/tasks/CO0.5.md`) (1) `tracking::builder::start_ms` reads a run
  directory's last `_` segment as its start second, so a collided `<name>_<secs>_<k>`
  exports to MLflow with a start time k s after 1970; `_<k>` cannot be told from a
  stamp by its text. The author chose `<name>_<k>_<secs>` (2026-11-27, CO0.4's PR,
  question 1; the code-quality review's suggestion), so `start_ms` needs no change.
  (2) `train_poisson3d` (laplace3d) still reads the commit when it writes `costs.json`:
  moved to laplace3d's CL4.3 (the author, 2026-12-02, at the L4 gate: `train_poisson3d`
  onto `examples/train/common.rs`, which reads the commit at the start). *Done when:* a
  test exports a collided directory with its true start time. *Needs:* CO0.4.
  *Machines:* the Mac.
- [x] **CO0.6 The O0 tidy.** (2026-12-10, `docs/optimisers/tasks/CO0.6.md`) From the O0 gate's code-quality review (Q4 (b), the author,
  2026-12-09; report `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O0-gate.md`,
  git-ignored). (1) B1: `gn_profile`'s `counts` takes `ObjectiveEvaluations`'s warm-start
  rule (no warm-start product on a `CgStop::ZeroRhs` step) instead of its own. (2) F1:
  `RunDir::start_secs`, so `runs` both writes and reads the `<name>[_<k>]_<secs>` rule and
  `tracking::builder::start_ms` calls it (`create_at` back to private if the test allows).
  (3) F2: `EPOCHS` read once in `common::training_config`, not in each example; `train_poisson`'s
  Gauss–Newton check in its per-optimiser `match`; `poisson.rs`'s doc on `EPOCHS` made
  consistent. (4) F3: the commit read once in `common::session`, not in each example (no
  `build.rs` stamp, Q4 (c)). Otherwise the profilers stay frozen (Q4 (a): their copies of
  library code are kept so CO0.2's and CO0.3's reports stay reproducible, and
  `adam_profile` builds at the fork). Outside O0's gate. *Done when:* the four items, and
  constraint 1 shown as CO0.4 did (`tests/fno_bit_identity.rs`'s dumps equal, configs
  byte for byte with no variable set). *Needs:* no open PR of laplace3d or replication on
  `examples/train/poisson3d.rs` or `examples/train/navier_stokes.rs`. *Machines:* the Mac.
  Done 2026-12-10: the four items; `train_poisson`'s guard in `training_config`'s `hybrid`
  arm only (Q1 of the PR, signed off 2026-12-10: (a), as recommended: the EPOCHS guard stays in the hybrid arm only; plain Gauss-Newton in train_poisson takes EPOCHS as its cap like every other example), so its Gauss–Newton takes `EPOCHS` as its cap, as every other
  example.

## O1: The Burgers replication and the Darcy extension

**Gate (closed 2026-12-09):** PETScML's Burgers reference reproduced (D10's band) or the gap explained; the
2 × 2 {AdamW, Gauss–Newton} × {weight decay 0, 1e-4} on Burgers over five seeds at equal time and
three at the long budget (D2); the verdict on how much of PETScML's gap the
weight decay accounts for. The Darcy 2 × 2 (CO1.4) moved outside the gate (the author,
2026-12-09, O1 gate Q1).

- [x] **CO1.1 The reference recipe.** `OptimizerConfig::AdamW` (Burn's `AdamWConfig`, ε
  1e-8), `TrainingConfig.lr_schedule` (`None` = today's cosine; a step variant halving every
  k epochs), an `FNOConfig` GELU option and a squared relative-L² option for the Adam path (both off by default), `OPTIMIZER=adamw`, `WEIGHT_DECAY` and the subsample rate as variables of
  `train_burgers` with n_train = 1,000 (1,024 today), and `costs.json` for Burgers runs;
  s = 128 and the 1,000/100 split checked against Lu et al. 2022 and PETScML's scripts;
  Burn's `StepLrSchedulerConfig` reused for the step schedule. *Done when:* the O1 tests of proposal
  §9 pass (the parameter count 549,569, AdamW at weight decay 0 equal to Adam at 0 under the
  same schedule, the step schedule's halvings); A1 on seed 42 on flex or metal against
  0.0014; constraint 1 shown (`train_burgers` and `train_darcy` with nothing set unchanged
  bit for bit). *Needs:* D10, D11, the library objective's CM0.3 (`training/` changes are
  serial, the author's sequencing of 2026-11-24). Done 2026-11-25:
  `docs/optimisers/results/CO1.1.md` (A1 seed 42: 7.11e-4, inside D10's band at its lower
  edge); the recipe is the preset `RECIPE=petscml` (the author, 2026-11-25), so
  `train_burgers` with nothing set keeps n_train 1,024 and s = 256.
- [x] **CO1.2 Gauss–Newton on Burgers and Darcy.** `OPTIMIZER=gauss-newton` and the `GN_*`
  variables in `train_burgers` and `train_darcy`, as in `train_poisson`; `FnoResidual` tested
  on a rank-3 batch; `gn_steps.csv` and passes written; `SEED` and `TIME_BUDGET_S` in both
  examples, which CO1.3's cells need (CO1.1 added neither); the examples' `env_var` and
  `RunCosts` assembly, then in three examples, shared rather than copied a third time
  (CO1.1's code-quality review, F5). *Done when:* a flex smoke run of G0
  and G1 on Burgers and of G0 on Darcy, a resume of one; constraint 1 shown. *Needs:*
  CO1.1, D12. Done 2026-11-26: plan `docs/optimisers/tasks/CO1.2.md` (no results file: smoke
  runs only, in the PR and `progress.md`); `examples/train/common.rs` shared by the three
  examples; also `EPOCHS` (AdamW halving every `EPOCHS / 5`, the author, 2026-11-26) and
  `OPTIMIZER=adamw` in `train_darcy` (CO1.4's A cells).
- [x] **CO1.3 The Burgers 2 × 2.** A0, A1, G0, G1 and G0-200 (G0 at batch 200, D12) on seeds 42–46 at A1's mean time and
  42–44 at 6 × it (proposal §3.1, D2); the coupled-Adam cells if D11 keeps them. *Done when:*
  `docs/optimisers/results/CO1.3.md`: test L² per cell (mean and range), against epochs,
  passes, PETScML's oracle calls and time; A1 against D10's band; the verdict on A1 → G0
  split into A1 → A0 (weight decay) and A0 → G0 (the optimiser). *Needs:* CO1.2.
  *Machines:* the VM. From CO1.2: the long budget's A cells are `EPOCHS=3000` (D11: 6 × the
  epochs, not exactly 6 × A1's time); a Gauss–Newton run stops at `EPOCHS` even under
  `TIME_BUDGET_S`, so G0-200 at the long budget needs a large `EPOCHS`; run names do not tell
  the cells apart, so the tables group runs by `train_cfg.json`. The long budget without G1
  and C1 (the author, 2026-12-02; a departure from D2 and §3.1's "every cell at both
  budgets"): both sit on the plateau of their penalised minimiser from half the equal-time
  budget on (G1 1.03e-2 at 0.5T, 1.02e-2 at T). Done 2026-12-03: plan `docs/optimisers/tasks/CO1.3.md`, results
  `docs/optimisers/results/CO1.3.md` (50 runs at `9290193`; T = 1,198.9 s).
- [ ] **CO1.4 The Darcy 2 × 2.** Outside O1's gate (moved 2026-12-09, the O1 gate's Q1):
  runs when the VM is free of the replication objective, at the author's go, stage 0 (the
  memory probe) first; draft #195 holds its plan. The same four cells on Darcy at `train_darcy`'s setting,
  seeds 42–46, equal time only. *Done when:* `docs/optimisers/results/CO1.4.md` and whether
  the Burgers verdict carries over. *Needs:* CO1.3. *Machines:* the VM. From CO1.2: G0 and G1
  at D12's full batch (1,000 samples at 85², padded to 94²) need the whole batch's autodiff
  graph for each VJP; check it fits one A100 before the cells, and if not, the batch is a
  question for the author (a departure from D12). From CO1.3: sample peak memory per process
  (`nvidia-smi --query-compute-apps`), not the whole device, whose readings most likely
  included other processes in 16 of CO1.3's 50 runs.

- [x] **CO1.5 Split `trainer.rs`'s tests.** Move `training/trainer.rs`'s `mod tests`
  (about 1,150 of its 1,950 lines after CO1.1) into a test module of its own, unchanged.
  *Done when:* the same tests, by name and count, pass; no code outside the tests changed.
  *Needs:* CO1.1; no other `training/` task open beside it (CO1.1's code-quality review,
  F6).
  Done 2026-11-27: `docs/optimisers/tasks/CO1.5.md`.
- [x] **CO1.6 Tidy `trainer/tests.rs`.** CO1.5's code-quality review: (F1) its 11 sections,
  named by the phase that added them, become submodules named by what they test, with the
  shared helpers in `trainer/tests/mod.rs`; (F2) `train_built` moves from `trainer.rs`
  into the tests (the test-only `use burn::module::Module` moved there in library CM0.6);
  (F3) the repeated `load_poisson_uniform` closures and temporary-directory setup become
  fixtures. Also from library CM0.6: the training config passed as the data config to
  `save_configs` (CM0.3's F6, four sites), and `train_fno_none_matches_identity_path` named
  for `train`; and, the author's decision of 2026-11-27 (library CM0.6, #180), the
  `M = FNO<R>` default dropped from `TrainingComponents` once `train_built` is in the tests
  (every remaining use then names `FNO<R>`). Also from CO3.3's code-quality review (F8):
  `trainer/tests.rs`, 1,502 lines, split by subject.
  *Done when:* the same tests, by name but for their new module path, and count, pass; no
  code outside `#[cfg(test)]` changed. *Needs:* CO1.5; no other `training/` task open
  beside it. Optional: nothing waits for it.
  Done 2026-12-04: `docs/optimisers/tasks/CO1.6.md`; the tests in `trainer/tests/` (`mod.rs`
  and nine modules beside `incremental`), the same 36.
- [x] **CO1.7 The examples' run lifecycle.** (2026-12-10, `docs/optimisers/tasks/CO1.7.md`) From the O1 gate's code-quality review (Q5 (a)
  and (b), the author, 2026-12-09; report
  `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O1-gate.md`, git-ignored).
  (1) B1: the run lifecycle the five training examples copy (seed tag, `RunDir::create`,
  `save_configs`; the prior time, resumes, timed `build_components` + `train_components`,
  `Measured`; the save tail) into `common` (e.g. `create_run`, `train_and_save`). (2) B2:
  the optimiser parsed once in `common`, `run_costs`, `reopen` and the run-name tag derived
  from it, the counts from the library's `gn_passes`, `lbfgs_passes`, `training_passes`;
  every new run name tagged by its optimiser (`_adamw`, `_lbfgs`, `_soap`, `_gn`, the same
  set in every example, `poisson3d` included; existing directories keep their names). (3)
  F1: `Literals::gn` an `Option`, the allowed optimisers derived from `Literals`. (4) F8:
  moved to CO2.5 (item 8; Q1 (a), the author, 2026-12-10: it is in `training/`). (5) F9: the run scripts
  clear every training variable, not a hand-kept list. (6) From CO0.6's review (F-1):
  `common::Session` a struct with named fields, not a six-element tuple (the run, the
  three configs, the checkpoint, the commit). Outside O1's gate. *Done when:* the
  six items; constraint 1 shown (configs byte for byte with no variable set,
  `tests/fno_bit_identity.rs`'s dumps equal); run names unchanged but for the new tag.
  *Needs:* CO0.6; no open PR of laplace3d or replication on `examples/train/poisson3d.rs` or
  `examples/train/navier_stokes.rs`. *Machines:* the Mac. Done 2026-12-10: configs byte for
  byte and run names equal to `main`'s in 30 cells (every example, every `OPTIMIZER` it
  takes; new AdamW names gain `_adamw`); `fno_bit_identity`'s 8 dumps `cmp`-equal;
  `costs.json` and a resume equal on short Burgers and Poisson runs.
- [x] **CO1.8 The training config tidy.** (2026-12-10, `docs/optimisers/tasks/CO1.8.md`) From the same review (Q5 (c)). (1) F2:
  `TrainLoss::objective`, retiring `TrainingConfig::squared_loss()`'s `bool` into
  `BatchObjective`. (2) F3: the squared-loss path's per-sample relative L² computed once,
  kept only if `tests/fno_bit_identity.rs`'s dumps stay equal, else dropped. (3) F4: one
  owner for the weight decay across `OptimizerConfig`'s variants. (4) F5: `loss` and
  `lr_schedule` documented as the Adam path's, and cleared (not asserted) on the other
  paths, so `train_navier_stokes`'s Gauss–Newton runs keep working. `OPTIMIZER=adamw`'s
  step schedule stays (the PETScML preset, Q5 (d)). Outside O1's gate. *Done when:* the
  four items; constraint 1 shown. *Needs:* no other `training/` task open beside it.
  *Machines:* the Mac. Also, from CO2.5 (Q2 (a), the author, 2026-12-10): every caller of
  `training::fixtures::deterministic_weights` (the training tests,
  `models/fno/tests/grid.rs`, and CM1.9b2's `layers/spectral_convolution/tests.rs`) on
  `optim::gauss_newton::deterministic_weights` with its phase, and the wrapper deleted;
  needs CM1.9b2 merged and `models/fno/`, `layers/` free. Done 2026-12-10:
  `TrainLoss::objective` on `StepLoss`'s one per-sample `rel`; new Gauss–Newton and L-BFGS runs
  record 0 in `weight_decay`, their decay being their config's (Q1 (c), the author,
  2026-12-11); `without_unused_adam_settings()`, applied by the examples' `create_run`;
  `TINY_WEIGHT_PHASE` and the wrapper deleted (CM1.9b3 touched neither caller's file).
  `fno_bit_identity`'s 8 dumps `cmp`-equal to `main`'s.

- [x] **CO1.9 The examples' common, second pass.** (2026-12-10, `docs/optimisers/tasks/CO1.9.md`) From CO1.7's code-quality review
  (`docs/code-quality/thermo-nuclear-review-2026-12-10-optimisers-co1-7.md`, git-ignored).
  (1) F1: `new_run`, `create_run` and `reopen` hand the configs over as a struct, not 4- and
  5-tuples repacked into `Session`. (2) F2: `Measured` retired: `run_costs` split into the
  passes and the initial evaluation's time, `RunCosts` built once in `train_and_save`.
  (3) F5: `common.rs` (about 900 lines) split into `common/{mod,config,run}.rs`, after (1)
  and (2). (4) F3, the author's call: `train_poisson`'s one-device assert (before the data
  loads) kept and derived from `Arm`, or deleted for the trainer's own, which also covers
  mixed precision and the squared loss. (5) From CO2.5 (its item 6, moved here by the
  author, 2026-12-10; the O2 gate review's §4, CO2.1's F10): `Literals::lbfgs` a named
  struct, not `(LbfgsArm, usize)`, the `usize` the training-set size. (6) From CO2.5's
  item 4 (Q1 (a)): `common.rs` on `StepFilePasses` and `with_metrics_forwards`, then
  `runs::GnPasses` and `training::gn::training_passes` deleted. *Done when:* the six items;
  constraint 1 shown as CO1.7 did. *Needs:* CO1.7; CO2.5 (for item 6). *Machines:* the Mac.
  Done 2026-12-10: item 4 by the author's rule: `validate` does not call `one_device_only`
  (only `replicas` and `build_components` do, after the data loads), so the assert stays,
  its body `one_device_only()` (Q1 (a), the author, 2026-12-10: `Arm` does not cover
  incremental training, mixed precision or the squared loss); item 6 after CO2.5 merged;
  configs and run names equal to `main`'s in 42 cells, `costs.json` equal on a Burgers run
  and its resume and on one-epoch L-BFGS, Gauss–Newton and SOAP runs at N = 50.
- [x] **CO1.10 The Gauss–Newton literals.** (2026-12-14, `docs/optimisers/tasks/CO1.10.md`) From CO1.9's code-quality review F2 (CO1.7's
  F4): `Literals::hybrid_adam_epochs` inside the Gauss–Newton literals. *Done when:* that;
  constraint 1 shown as CO1.9 did. *Needs:* CO1.9. *Machines:* the Mac.

## O2: L-BFGS

**Gate (closed 2026-12-09):** an L-BFGS arm trains, resumes exactly and counts its passes; its settings piloted.

- [x] **CO2.1 The L-BFGS arm.** `OptimizerConfig::Lbfgs`, `train_epoch_lbfgs` with the
  closure over Φ on the full batch, passes into `costs.json`, the checkpoint section,
  `OPTIMIZER=lbfgs` in `train_poisson`. *Done when:* tests of proposal §9 pass; a flex smoke
  run and its resume; constraint 1 shown. *Needs:* D3, D4, D7, D13, the library
  objective's CM0.3, and CO1.1 merged (both change `training/`; never at once). Plan and
  results: `docs/optimisers/tasks/CO2.1.md`.
- [x] **CO2.2 L-BFGS pilot.** Seed 42 at the equal-time budget: history ∈ {10, 100},
  `max_iter` ∈ {1, 20}, strong Wolfe. `max_eval` is set with each cell (`LBFGS_MAX_EVAL`):
  Burn's default ⌊1.25 `max_iter`⌋ leaves the line search 0 evaluations at `max_iter` 1
  and 1 at 2, and a run with too few stalls for good (CO2.1's smoke run). Burn's `LBFGS`
  does not expose its inner iterations, so "updates" are not counted (CO2.1): the pilot
  says whether `optimisation_steps` (steps = epochs) and the passes suffice or the count
  is needed. The author (2026-11-27, CO2.1's questions): `max_eval` set explicitly with
  every cell, and the uncounted inner iterations accepted (steps and passes are reported;
  updates can be estimated from closure evaluations if ever needed).
  *Done when:* the pilot table and D5 proposed.
  *Needs:* CO2.1, CO0.1. *Machines:* the VM. *Sign-off:* D5. Plan:
  `docs/optimisers/tasks/CO2.2.md` (`max_eval` 10 at `max_iter` 1, 25 at 20); results
  `docs/optimisers/results/CO2.2.md` (D5 proposed: history 10, `max_iter` 20, `max_eval` 25).
- [x] **CO2.3 A deterministic L-BFGS resume test.** (`docs/optimisers/tasks/CO2.3.md`)
  `training::trainer::tests::lbfgs_smoke_run_resumes_exactly` (CO2.1) failed once in a full
  `cargo test` (CM1.5c's agent, 2026-11-27) and passed alone 3 of 3 and in two later full
  runs: likely Flex's process-wide RNG shared with tests running in parallel, which can
  fail CI at random. Find the cause first (reproduce under `cargo test` with many threads,
  or `--test-threads=1` against the default); then make the test deterministic, e.g. a seeded
  model built without the shared RNG, or a test binary of its own as
  `tests/spectral_init.rs` has. The author asked for it 2026-11-27. *Done when:* the cause
  is stated, and the test passes in 50 consecutive full `cargo test` runs (or the
  reproduction no longer fails). *Needs:* CO2.1; `training/` free (serial with CO3.3).
  *Machines:* the Mac. Done 2026-12-02: the cause is the model's init, not the resume. Burn's
  `Linear` and `Conv1d` initialise lazily at the first forward from Flex's process-wide RNG,
  which parallel tests reseed and draw from, so `build_components`' seed does not fix the
  model; the check that three L-BFGS epochs lower the train L² fails for 9 of 40 inits. The
  test's model now gets deterministic weights (`params`/`with_params`, as `tiny_fno`).
  `models::fno::tests::grid::grid_controls_1d` (seen failing once) seeds the same RNG before
  a lazy init and checks the init's effect, so it likely shares the cause; it is the FNO's,
  left to the library objective.
- [x] **CO2.4 A deterministic strong-Wolfe test.** (`docs/optimisers/tasks/CO2.4.md`) From the O2 gate (Q3, the author,
  2026-12-09; review `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O2-gate.md`,
  F1, git-ignored). `training::lbfgs::tests::strong_wolfe_converges_on_a_small_problem`
  (CO2.1) failed once under parallel load (2026-12-04; passed here by replication's P0 gate,
  D10, Q3). Read as CO2.3's cause: `device.seed(7)`, then lazily initialised parameters
  drawn from Flex's process-wide RNG, which parallel tests reseed. Fix as CO2.3: deterministic
  weights from one shared test helper (the two copies, `trainer/tests/mod.rs` and
  `tests/gauss_newton_common/`, merged where the test binaries allow), no `device.seed`, no
  assertion weakened. Confirm the cause first if it reproduces (forced inits, as CO2.3).
  First among the `training/` tidies. *Done when:* the cause stated; 50 consecutive full
  `cargo test` runs pass. *Needs:* `training/` free. *Machines:* the Mac. Acceptance amended,
  signed off 2026-12-09 by the author: "the strong-Wolfe and L-BFGS tests pass in all 50 full
  runs; the other failures (`mixed_losses_track_f32`, `step_changes_layer_0_only`) are
  pre-existing", citing `main`'s CI runs 48341992158 and 47378672713; a separate library task
  makes those two deterministic. Done 2026-12-09: the cause not reproduced (200 forced inits
  pass); the test fails when five steps reach the tiny model's f32 floor, where no step lowers
  Φ, so it now starts from the shared deterministic weights at scale 1 (from CO2.3's 0.3 it
  reaches the floor every time), no `device.seed`. One in-crate helper,
  `training/fixtures::deterministic_weights`. 50 full runs: the five L-BFGS tests passed in
  all 50; 44 runs clean, 6 failed only the two library tests.
- [x] **CO2.5 The second-order arms tidy.** (`docs/optimisers/tasks/CO2.5.md`) From the same review (Q4 (a)). (1) B1: one enum
  for the second-order arm in `TrainingComponents` and the checkpoint (e.g.
  `SecondOrder::{GaussNewton, Lbfgs}`), in place of two `Option`s in three places; the
  checkpoint bytes unchanged, shown. (2) B2: one `run_loop` over one step sink, retiring the
  pass-through. (3) B3: the per-epoch metrics forward of `gn.rs` and `lbfgs.rs` as one helper
  in `training/step.rs`. (4) F2: the pass counting named for both arms, its rule documented
  once. (5) F3: the two resume tests sharing one driver. (6) F5: D4's full-batch assert in
  `build_components`, before any run file; `train_components`' and `training_loop`'s docs
  name L-BFGS rows; `Literals::lbfgs` a named struct moved to CO1.9 (the author, 2026-12-10:
  this task stays out of `examples/train/`). (7) From CO2.4's review (2.1): the
  deterministic-weights helper's two `optim/` copies (`gauss_newton/step/tests.rs::deterministic`,
  the inline weights in `gauss_newton/products.rs`'s tests) and `training/fixtures`'
  `deterministic_weights` as one `#[cfg(test)]` helper beside `params` / `with_params`, its
  0.3 named. (8) From CO1.7 (its item 4, the O1 gate's F8; Q1 (a), the author,
  2026-12-10): `gn.rs`'s rank-3 and rank-4 half-residual tests through one generic helper,
  and `trainer/tests/optimizers.rs`'s weight comparison through `assert_same_weights` with
  a `tol` argument. Outside O2's gate. *Done when:* the eight
  items; constraint 1 shown (`tests/fno_bit_identity.rs`'s four dumps equal, `lbfgs_epoch`
  included). *Needs:* CO2.4; no other `training/` task open beside it. *Machines:* the Mac.
  Done 2026-12-10: `SecondOrder` and `SecondOrderState` in place of the two `Option`s (the
  tail's layout fixed by a test against Burn's own `LBFGS::into_bytes`); one `StepRow` sink,
  `RunDir::append_step`; `step::batch_metrics`; `StepFilePasses::with_metrics_forwards`; one
  resume driver; D4 asserted in `build_components`; one deterministic-weights helper,
  `TINY_WEIGHT_SCALE`; item 2's remainder after CM1.9b1 (`StepSinks`). Q1 and Q2 (a), the
  author: `GnPasses`, `gn::training_passes` and the fixtures wrapper kept for CO1.9 and
  CO1.8. `fno_bit_identity`'s 8 dumps `cmp`-equal to `main`'s.

## O3: SOAP

**Gate (closed 2026-12-09):** a SOAP optimiser that passes proposal §9's tests trains the FNO; its settings
piloted.

- [x] **CO3.1 Burn linear algebra for SOAP.** (`spikes/linalg/REPORT.md`) Enable `linalg`; `qr` and `svd` at 12, 32,
  128 (and 144) against an f64 host reference on flex, metal and cuda: error and time.
  *Done when:* the table; constraint 1 shown with the feature on; D9 proposed. *Needs:* –.
  *Machines:* the VM (cuda). *Sign-off:* D9.
- [x] **CO3.2 The SOAP optimiser.** (`docs/optimisers/tasks/CO3.2.md`) `optim/soap/`: `SoapConfig`, `Soap` as a Burn
  `Optimizer`, any tensor rank. *Done when:* the SOAP tests of proposal §9 pass (the
  identity-basis reduction to Adam, the quadratic, ranks 1–5, the refresh, record round
  trip). *Needs:* CO3.1, D8, D9.
- [x] **CO3.3 The SOAP arm and pilot.** (`docs/optimisers/results/CO3.3.md`) `OptimizerConfig::Soap`, `OPTIMIZER=soap`; resume
  exact; then the pilot of D6 on seed 42 at the equal-time budget. *Done when:* a flex smoke
  run and its resume, constraint 1 shown, the pilot table, D6 proposed. *Needs:* CO3.2,
  CO0.1, D7, D13, the library objective's CM0.3 (`training/` changes are serial; not at
  once with CO1.1, CO1.2 or CO2.1). *Machines:* the VM. *Sign-off:* D6. From CO3.2's
  questions (the author, 2026-11-25): the resume is checked bit for bit on flex; on the GPU
  the drift of a resumed run from an uninterrupted one is recorded, not asserted zero (metal
  reloads diverge in some processes, CO3.2's plan, Outcome); the pilot logs each factor's
  eigenvalue ratio at the first refresh for one seed, and ratios near 1e7–1e8 bring an f64
  host eigenbasis back to the author as an amendment of D9 (CO3.3 found the early factors
rank-deficient, so the plain ratio is infinite; its question 1 proposes the ratio above
f32's floor). No reference fixtures (proposal
  §9): skipped, unless the pilot shows SOAP misbehaving. From CO2.1's code-quality review,
  for the next change to `trainer.rs` (SOAP rides `ModuleOptimizer`, so none of these blocks
  it; each changes existing code, so each with constraint 1 shown): the Gauss–Newton and
  L-BFGS states as one enum in `TrainingComponents` and `OperatorCheckpoint` (F1); one
  step-row sink, removing `run_loop`'s wrapper over `run_loop_with` (F3, with the one
  existing test that calls `run_loop`); the metrics forward shared by `train_epoch_gn` and
  `train_epoch_lbfgs` (F4); `GnPasses` renamed for both step files; the trainer's tests in
  their own file (F8, `trainer.rs` 2,180 lines). Code done 2026-11-27, plan
  `docs/optimisers/tasks/CO3.3.md`; the pilot pending. From CO3.3's code-quality review
  (each with constraint 1 shown, nothing waits for it): the per-optimiser lists (one device,
  `TIME_BUDGET_S`, the run-name tag, `run_costs`' branches) as methods on
  `OptimizerConfig` before another arm is added (F2), with SOAP's and Adam's cost branches
  merged (F3); `log_first_refresh` removed once D6 and D9 are settled (F4). The pilot ran
  2026-11-28: both lr 1e-3 cells failed in the first basis's `svd`. The author, 2026-12-02:
  question 1 as proposed (the ratio over the eigenvalues above f32's floor, with the count
  below it; f32 factors and the f64 refresh stand); question 2, SOAP's `EPOCHS` matched to
  the budget so its cosine completes at B; question 3, the first basis by host f64 Jacobi (D9
  amended); then all four cells rerun at the fixed commit. Done 2026-12-02 (the rerun at
  `23c787f`): every cell completed its cosine inside B; lr 1e-3, f = 10 best (error 4
  5.364e-3 against Adam's 9.637e-3, seed 42); D6 proposed.
- [x] **CO3.4 The SOAP tidy.** From the O3 gate's code-quality review (Q3, the author,
  2026-12-09; report `docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O3-gate.md`,
  git-ignored). In order: (1) F1: a `soap_epoch` case in `tests/fno_bit_identity.rs`
  (refresh frequency 2), first, so the rest is checked against it; (2) F2:
  `SoapConfig::log_first_refresh`, `SOAP_LOG_FIRST_REFRESH` and `co0_1_runs.sh`'s setting
  removed (O4 logs no spectra, Q3 (b); old `train_cfg.json` files still load); (3) F4: the
  stale text in the optimisers' files (`Cargo.toml`'s `linalg` comment, `spikes/linalg/REPORT.md`'s
  D9 note, `examples/train/poisson.rs`'s "until CO3.3's pilot"); (4) F5:
  `spikes/linalg/src/bin/fingerprint.rs` deleted (superseded by `tests/fno_bit_identity.rs`;
  `linalg_check.rs` and `REPORT.md` kept); (5) F6: the SOAP Jacobi's sweep limit named, its
  behaviour at the limit stated. SOAP's device refusal is settled with CO1.7's one optimiser
  parse (Q3 (d)). Outside O3's gate; nothing waits for it. *Done when:* the five items;
  constraint 1 shown with the new case and the four existing dumps. *Needs:* –. Done
  2026-12-10: plan `docs/optimisers/tasks/CO3.4.md`; all eight dumps of
  `fno_bit_identity` (`soap_epoch` included) `cmp`-equal to `main`'s.
  *Machines:* the Mac.

## O4: The 2D comparison

**Gate:** the four arms compared over five seeds at equal time and three at the long budget;
results written.

- [ ] **CO4.1 The matrix.** Adam, GN (D1), L-BFGS (D5), SOAP (D6), seeds 42–46 at equal
  time and 42–44 at 5,400 s (D2) (reusing CO0.1's Adam and GN runs); `poisson_matrix --by-optimizer` extended to
  the new arms, and its arm labels to the CG cap and the budget (CO0.1 tabulates them by
  separate calls); each arm at weight decay 0 and 1e-4 if D13 is taken, and the four arms on
  Burgers at equal time if D14 is. *Done when:* `docs/optimisers/results/CO4.1.md` with
  error 4 against time and passes per arm, and the equal-time verdict with its spread; with
  D13, whether weight decay's effect splits by whether the arm reaches the penalised
  minimiser (full-batch GN and L-BFGS) or is stochastic first-order (Adam, SOAP); per run a
  stability table as CO0.1's: NaN and inf (non-finite trial losses) reported separately,
  and a step counted wild at |ρ| > 1e3, non-finite ρ included (the author, 2026-11-27,
  CO0.1 audit #179). SOAP's `EPOCHS` set so its cosine completes at the budget (the author,
  2026-12-02, CO3.3's question 2). `train_poisson`'s L-BFGS literals set to D5 explicitly,
  `LBFGS_HISTORY` 10 and `LBFGS_MAX_EVAL` 25, the stale "until CO2.2's pilot" comment
  removed (the O2 gate, Q4 (b)). Before it runs, its draft plan (#202, 2026-12-02) takes in
  the O0–O3 gates (the author, 2026-12-09): O0's cost (about 69 GPU-h with D13, proposal
  §7), D14's Burgers cells (equal time, seeds 42–46, weight decay 0, about 6.7 GPU-h), the
  explicit L-BFGS literals above, and SOAP's `EPOCHS` matched to the budget; no spectra
  logged (O3 gate Q3 (b)). CO2.4 runs before any other `training/` change. *Needs:* CO0.1,
  CO2.2, CO3.3, D1, D5, D6, D13, D14
  (CO1.3 if D14 is taken). *Machines:* the VM.

## O5: The 3D arms

**Gate:** the arms O4 keeps, compared on the 3D Poisson baseline.

- [ ] **CO5.1 3D comparison.** The arms the author keeps after O4, on the 3D objective's
  Poisson baseline, at the protocol of proposal §3 adapted to 3D (budget from its Adam
  baseline). *Done when:* the 3D results table. *Needs:* CO4.1, CL4.2. *Machines:* the VM.

## O6: Second-order optimisers across GPUs

Draft 0.3 (2026-12-21, the author's request of that date; proposal §14). A systems milestone:
no O6 number enters O4's or O5's comparison. Independent of O4 and O5 (D15, signed off 2026-12-21); its runs need
both of the VM's GPUs at once, so not while CO4.1's or replication CP4.4b's runs hold
either.

**Gate:** Gauss–Newton's step measured on one and two A100s on Navier–Stokes and 2D
Poisson, one-device outputs bit for bit unchanged; L-BFGS's closure as well if D18 is taken.

- [x] **CO6.1 The sharded Gauss–Newton step.** (`docs/optimisers/results/CO6.1.md`) In `optim/gauss_newton/` only (generic over
  any Burn `Module`, nothing from `models/` or `training/`): a step over D model replicas,
  each with a shard of the step's chunks (proposal §14.2): per device r_d, J_d v and J_dᵀ u_d
  on a host thread of its own (D16); only parameter-sized vectors between devices, CG, λ,
  backtracking and `GaussNewtonState` on the first (D17); one ε for every device's JVP; the
  Hutchinson probes drawn at the full residual length and split by device. One replica calls
  `step_chunked` unchanged. It takes one chunk list per replica, already split (the trainer
  applies `shard` in CO6.2a); Σ_d J_dᵀ z_d summed before squaring for the Hutchinson diagonal;
  bounds `M: Send`, `P: Sync`, `P::Batch: Send` on the new function only. *Done when:* on
  flex, two replicas naming one device, one chunk each, against `step_chunked` on the two
  chunks: g, J v, every CG iterate and the Hutchinson diagonal bit for bit; Φ, ρ, λ's next
  value and the adjoint error within a stated f32 tolerance (Φ summed per device, proposal
  §9); three chunks on two replicas within f32; the threaded host time of a product against
  the serial one on flex (Burn's autodiff lock, R11);
  constraint 1 shown (`tests/fno_bit_identity.rs`'s dumps `cmp`-equal to `main`'s).
  *Needs:* D15, D16, D17. *Machines:* the Mac. About 500 lines, one module.
- [x] **CO6.2a Gauss–Newton across devices in the trainer.** (`docs/optimisers/tasks/CO6.2a.md`) `training/gn.rs` runs CO6.1's
  step over Phase 9 T2's `Replica`s (`training/data_parallel.rs`; not `Peers`), splitting
  each batch by `shard` and each shard into chunks, each device slicing its shard from its
  own copy of the batch; plain Gauss–Newton leaves `TrainingConfig::one_device_only`, the
  Hybrid arm (`adam_epochs`), L-BFGS and SOAP stay; the trainer's second-order branch takes
  replicas for Gauss–Newton; the metrics forward and evaluation on the first device;
  checkpoints from the first device as Phase 9 T2's; one `GridResidual` per device, its
  decoder on that device (CO6.1's `step_sharded(model, problems, shards, devices)` takes a
  problem per replica and forks the replicas itself). *Done when:* a test that the Hybrid arm
  with replicas is still refused; a flex run with two replicas on one device, resumed, bit
  for bit against the uninterrupted two-replica run; constraint 1 shown (the dumps).
  *Needs:* CO6.1; no other open PR on `training/` (changes there are serial). *Machines:*
  the Mac. About 300 lines, `training/`.
- [ ] **CO6.2c The per-device plumbing shared.** From CO6.2a's code-quality review (F1, F2,
  F4, F6, 2026-12-27): Gauss–Newton's epoch (`training/gn.rs`) repeats Adam's per-device
  bookkeeping in `training/data_parallel.rs` (the decoders moved to each device, the
  replicas' loaders in lockstep, a batch's rows sliced). One type for the devices beyond the
  first (device, loader, decoder, built once per run) used by both, and one batch-rows helper.
  *Done when:* no repeated per-device bookkeeping; the replica tests unedited and passing;
  constraint 1 shown (the dumps). *Needs:* CO6.2a; no other open PR on `training/`.
  *Machines:* the Mac. About 100 lines, `training/`.
- [ ] **CO6.2b `TRAIN_DEVICES` in every training example.** `train_poisson`'s
  `train_devices` moved into `examples/train/common/`, used by all five examples (every
  `common` item is), so `train_navier_stokes` takes Gauss–Newton across devices (and
  `train_burgers`, `train_darcy`, `train_poisson3d` Phase 9 T2's data-parallel Adam). *Done
  when:* with `TRAIN_DEVICES` unset, every example's configs byte for byte and run names as
  `main`'s; on the VM's cuda, a two-device GN200-D first step's Φ and step within f32 of one
  device's (the first step only, R5), and a two-device Navier–Stokes step 0 completes.
  *Needs:* CO6.2a; no open PR of laplace3d or replication on `examples/train/poisson3d.rs` or
  `examples/train/navier_stokes.rs`. *Machines:* the Mac; the VM (cuda check). About 150
  lines, `examples/train/`.
- [ ] **CO6.3 Speed-up and memory.** Proposal §14.4 (D19): Navier–Stokes at replication
  CP4.4b's Gauss–Newton setting (seed 42, full batch, chunks of 50), steps 0–3 on one device
  and on two at one commit; Poisson GN200-D (D1, cap 150, seed 42) at s = 64 and s = 128,
  20 steps on one device and on two. *Done when:* `docs/optimisers/results/CO6.3.md`: per
  step `wall_time_s`, passes, seconds per pass, the speed-up per step and per epoch, peak
  memory per process on each GPU (`nvidia-smi --query-compute-apps` polled, its maximum);
  step 0's Φ after on two devices against one; against Phase 9 T3's 0.44× and 0.61×; an nsys
  trace if Navier–Stokes is below 1.5× (R9); D18 put to the author. *Needs:* CO6.2b, D19,
  both GPUs free. *Machines:* the VM (about 11–13 GPU-h, proposal §7). *Sign-off:* D18.
- [ ] **CO6.4 L-BFGS's closure across devices.** If D18 is taken (proposal §14.3): the
  closure's forward and backward per device on its shard of the 1,000, on a thread each, the
  gradients summed onto the first device's module, ½μ‖θ‖² once, L-BFGS's state on the first
  device; L-BFGS leaves `one_device_only`. *Done when:* flex tests as CO6.1's (two replicas
  on one device against one device); on cuda a two-device closure's loss and gradient within
  f32 of one device's; closure evaluations per second on one device and two on Poisson's
  full batch at s = 64, appended to `docs/optimisers/results/CO6.3.md`; constraint 1 shown.
  *Needs:* CO6.3, D18; no other open PR on `training/`. *Machines:* the Mac; the VM. About
  300 lines, `training/`.
- [x] **CO6.5 The sharded step on the shared step parts.** (`docs/optimisers/tasks/CO6.5.md`) From CO6.1 (2026-12-21):
  `step/sharded.rs` repeats `step_chunked`'s tail (ρ, λ's next value, the report, the state)
  and its preconditioner's staleness rule, as `step_chunked` stayed unchanged; preconditioning
  CK1.1 splits that tail out of `step_chunked` (merged 2026-12-21, #328; `step_sharded` takes
  its `Outcome` since the merge, and refuses `Solve::Dual`). Move `step_sharded` onto those
  parts, the output-space solve sharded too or its refusal kept by the author's choice. *Done
  when:* no repeated tail; CO6.1's tests unedited and passing; constraint 1 shown (the
  dumps). *Needs:* CO6.1, preconditioning CK1.1. *Machines:* the Mac. About 100 lines,
  `optim/gauss_newton/`. Done 2026-12-27: one step body (`step_on`) over the products
  (`StepProducts`: `Chunks` on one device, `Replicas` across devices); the output-space solve
  (and with it the output preconditioners) stays refused by `step_sharded`, as its vectors are
  output-sized (D17; CG's vectors split across devices is §14.6's out of scope); sharding it is
  the author's to reopen as a task of its own.
