# 3D Poisson and Laplace roadmap

The tasks of `docs/design/3d-chebyshev-laplace-fno.md` (draft 0.2), Section 10, in the
order they are taken. The proposal is the full record: where a task's *Done when* and the
proposal differ, the proposal wins. Progress is logged in `docs/laplace3d/progress.md`;
each task's plan is `docs/laplace3d/tasks/<ID>.md`, written when it starts; each
milestone's gate report is `docs/laplace3d/gates/<milestone>.md`.

Status: **L0, L1 and L2 closed 2026-11-25, L3 2026-11-26, L4 2026-12-02 (`gates/L0.md` to `gates/L4.md`).** Draft 0.2 of the proposal
is the plan of record (D0–D3 signed off 2026-11-11, #117). Done: CL0.1 (rank-5 cost on the
Mac and cuda, #123; D5 signed off 2026-11-24, D4 2026-11-25 on the cuda figures), CL0.2
(rank-5 parity on metal), CL1.1–CL1.3 (CONVENTIONS version 3, N-D transfers, norms and
errors, 2D bit for bit unchanged), CL2.1 (A3, `CollocationSolver3d`, f64 floor by n = 33),
CL3.1 (the 3D GRF; D3 confirmed 2026-11-24), CL3.2 (the 3D datasets of D5, n = 33 and 65,
written 2026-11-25; n = 65 generated on the Mac and uploaded to the VM), CL3.3 (the 3D
loader, 2026-11-26; the N-D helpers in `chebyshev/tensor.rs`), CL3.4 (one sidecar writer
for 2D and 3D, 2026-11-26), CL4.1 (`train_poisson3d`, `predict_poisson3d`, `evaluate_3d`,
one per-sample error loop; a two-epoch n = 33 run on the Mac evaluated, 2026-11-26). CL3.5 (the
exact 2D generator oracle, 2026-11-27; its *Needs* CL4.2 waived by the author). CL4.2 (the 3D
baseline at s = 32 and 64, seeds 42–44, 2026-11-28, `docs/laplace3d/results/cl4-2.md`). D8
signed off at the L0 gate; D6 and D7 at the L4 gate. CL3.6a (one generic split, generator,
label check, writer and set type for 2D and 3D, 2026-12-02), CL3.6b (the transfers and CC norms
of any rank under their plain names; 3D naming rule A, 2026-12-02). L4 gate closed 2026-12-02.
CL4.3 (`train_poisson3d` on `examples/train/common.rs`, the commit read first; one
evaluation record; `poisson_matrix` refuses a 3D run; 2026-12-02, `results/cl4-3.md`).
CL5.1a (the Laplace face data on stream 4 and their exact harmonic extension, u = g on ∂Ω to
1.1e-15, harmonic to the D² floor; ε_K of u 2.3e-4 at n = 65; 2026-12-02, `results/cl5-1a.md`).
CL5.1b (`CollocationSolver3d::solve_laplace`, the discrete lifting; the f64 floor from n = 33
for K ≤ (n − 1)/4, 3.2e-8 at n = 65 and the production K = 32; 2026-12-03, `results/cl5-1b.md`).
CL5.1c (the Laplace splits on the one generic split, D6's blend input as `g`, closed-form
labels checked against A3's lifting at 1e-7 from n = 65, `laplace3d_*` names, the Laplace
loader; CONVENTIONS version 4 signed off 2026-12-09; n = 33 and 65 written on the Mac, label
check max 1.6e-8 at n = 65; 2026-12-09, `results/cl5-1c.md`). CL5.1d (`PROBLEM=laplace
train_poisson3d`, `predict_poisson3d` by the run's files; `laplace_errors_nd`, error 5
relative to g on ∂Ω; a 2-epoch n = 33 Mac run evaluated, test L² 0.40, error 5 RMS 0.20;
2026-12-09, `results/cl5-1d.md`). CL5.1e (the n = 65 baseline at s = 32, p = 0, seeds 42–44 on
the VM: error 4 1.92e-2 [1.84e-2–1.99e-2], error 2 1.38e-2 and error 5 3.29e-2, both the
transfer's; 2026-12-11, `results/cl5-1e.md`). CL5.1f (the same at s = 64: error 4 2.55e-2
[2.40e-2–2.69e-2], 1.33× s = 32's, as the model's error 3 doubles while error 2 falls to
1.84e-3; error 5 1.32e-2, 11–14× the transfer floor's, so the "ablation warranted" verdict is
the model's there; 2026-12-19, `results/cl5-1f.md`). Next: the L5 gate, with CL5.1f's
questions (the gate's learning grid; a hard-constraint task).

## How to read this file

- `- [ ]` is open, `- [x]` done. The tick is part of the task's own pull request, so a task
  counts as done once that PR is merged into `main`.
- A task is **runnable** when it is open, has no branch or open PR, and everything in its
  *Needs* is done: the tasks ticked on `main`, the decisions signed off in the table below.
  Every task also needs **D0**.
- `/next-task` (`.claude/skills/next-task`) takes the first runnable task in the order of
  this file unless the author names one; `/milestone-gate` closes a milestone by writing
  its gate report and changing its `**Gate:**` line to `**Gate (closed <YYYY-MM-DD>):**`.
- A task too big for one reviewable PR is split here into lettered sub-tasks (CL2.1a,
  CL2.1b), each with its own *Done when* and *Needs*, before it starts.
- Task IDs are `CL<milestone>.<n>`; milestones are L0–L5. Always name the objective with
  the number in prose elsewhere ("3D CL2.1").
- *Machines* names what a task's runs need besides the Mac. *Sign-off* marks a task whose
  PR ends with questions for the author.
- **Constraint 1** applies to every task: every 2D output stays bit for bit identical
  (proposal §1.4).

## Decisions

The proposal's Section 12. A decision is recorded here when the author takes it:
`signed off <YYYY-MM-DD>: <the answer as given>`.

| ID | Decision | Proposal's recommendation | Prepared by | Needed by | Status |
| --- | --- | --- | --- | --- | --- |
| D0 | Draft 0.2 of the proposal as the plan of record | after the author's review | – | every task | signed off 2026-11-11: draft 0.2 as the plan of record |
| D1 | Generalise the 2D pieces or copy them | generalise, rank 2 routed to the existing code | – | CL1.2 | signed off 2026-11-11: generalise, rank 2 routed to the existing code |
| D2 | What "bit for bit unchanged" covers for 2D, and how it is checked | the numerical outputs (proposal §9), not metadata; in-process old-against-new tests on fixed 2D inputs, plus the whole 2D suite | – | CL1.2 | signed off 2026-11-11: numbers only, in process (the numerical outputs of proposal §9, not metadata; in-process old-against-new tests on fixed 2D inputs, plus the whole 2D suite) |
| D3 | GRF parameters and K in 3D | τ = 3, α = 3, K(n) = (n − 1)/2, ε_K ≤ 5e-3 on f; alternative α = 2 with the tolerance on u | CL3.1 | CL3.2 | signed off 2026-11-11: τ = 3, α = 3; confirmed 2026-11-24 on CL3.1's measured ε_K table (#132), as recommended |
| D4 | Model size and batch at s = 32 and 64 | width 32, 4 layers, modes 8³ unless 12³ fits; batch 20 unless memory says less | CL0.1 | CL4.1 | signed off 2026-11-25: width 32, 4 layers, modes 12³, batch 20 at s = 32 and 64, as proposed and confirmed by the cuda run (#123) |
| D5 | Stages, sizes, names and storage | n = 33 (tests), 65 (training); 129 test-only if needed; 1000/200; `poisson3d_n{n}_K{K}_{split}`; precision and zip64 from CL0.1 | CL0.1 | CL3.2 | signed off 2026-11-24 (#123): n = 33 (tests and Mac runs), 65 (training), 129 test-only if the resolution study needs it; 1000 train / 200 test; `poisson3d_n{n}_K{K}_{split}`; f64, one `.npz` per split (zip64 verified on the Mac) |
| D6 | Laplace input representation | – | L4 gate | CL5.1 | signed off 2026-12-02 (L4 gate): as recommended; one input channel, the linear blend of the six faces' g along each face's normal (exact on ∂Ω since D7's data vanish on the edges), the target u; and the Laplace boundary norm relative to ‖g‖ on ∂Ω (deferred from CL1.1), a CONVENTIONS change in CL5.1 |
| D7 | Laplace boundary data family | face sine series (proposal §3.4) | L4 gate | CL5.1 | signed off 2026-12-02 (L4 gate): as recommended; the face sine series, each face an independent draw with the 2D GRF's spectrum (τ = 3, α = 2, K = (n − 1)/2), ChaCha8 stream 4 |
| D8 | Where runs happen | n = 33 on the Mac, n = 65 generation and training on one A100 80 GB | L0 gate | CL4.2 | signed off 2026-11-25 (L0 gate, Q1): as proposed; n = 33 on the Mac for CL4.1's short runs and tests, any n = 33 baseline over seeds and n = 65 generation and training on one A100 80 GB each |

## L0: Sizing

**Gate (closed 2026-11-25):** the cost model of proposal §7 measured; D4 and D5 put to the
author. Report `docs/laplace3d/gates/L0.md`. Signed off by the author 2026-11-25: the gate,
with corrections C1 (proposal §7's measured figures) and C2 (§8's risk status) applied; Q1
D8 as proposed; Q2 the `gpu_parity.rs` tidy-up a follow-up for the next task that edits it
(CL4.2).

- [x] **CL0.1 Rank-5 FNO cost.** Peak memory and time per epoch of `FNO<5>` on random data
  at s = 32 and 64, modes 8³ and 12³, width 32, on flex, metal and cuda, at the batch sizes
  that fit; a zip64 round trip of an npz above 4 GiB. *Done when:* a table of both, with
  parameter counts and activation memory against §7; the zip64 result; D4 (with the batch)
  and D5 proposed. *Needs:* –.
  *Machines:* the VM (cuda). *Sign-off:* D4, D5.
- [x] **CL0.2 Rank-5 backend parity.** `tests/gpu_parity.rs` cases for the 3D spectral
  layer and the 3D grid channels on metal (the 2D cat and fusion bugs). *Done when:* the
  cases pass, or fail with a recorded Burn bug and a workaround. *Needs:* –.
  Report: `docs/laplace3d/tasks/CL0.2.md` and `progress.md` (2026-11-24); all pass on
  metal, worst rank-5 error 1.5e-6 against 1e-5.

## L1: Conventions and N-D shared pieces

**Gate (closed 2026-11-25):** CONVENTIONS has the 3D additions; the shared pieces take any
rank; 2D unchanged. Report `docs/laplace3d/gates/L1.md`. Signed off by the author
2026-11-25: Q1 "add, no bump, amend §9" (the 3D test names in CONVENTIONS §12
"Verification", and §9's clause that a Verification list changes without a bump); Q2 "keep
in CL4.1"; C4 "fold into CL3.3"; corrections C1, C2, C3 and the 973-line count applied.

- [x] **CL1.1 CONVENTIONS 3D additions.** Proposal §4, with a `CONVENTION_VERSION` bump.
  *Done when:* signed off by the author. *Needs:* –. *Sign-off:* the additions.
  Signed off by the author 2026-11-24 (#122, plan `docs/laplace3d/tasks/CL1.1.md`), with
  the 2D boundary norm recorded in §12 and the 2D-only statements labelled. Deferred to the
  L4 gate (D6, D7): whether the Laplace boundary norm is relative to ‖u‖ (as written) or to
  ‖g‖ on ∂Ω.
- [x] **CL1.2 N-D transfers and quadrature.** `transfer::apply`/`Transfers` and
  `cc_rel_l2_error` for any rank. *Done when:* 3D round-trip and CC-norm tests against
  closed forms; the 2D outputs bit for bit unchanged by D2's test. *Needs:* CL1.1, D1, D2.
  Report: `docs/laplace3d/tasks/CL1.2.md` and `progress.md` (2026-11-24): `apply_nd`,
  `Transfers::{to_uniform_nd, to_cheb_nd, to_uniform_all_nd}`, `cc_norm_sq_nd`,
  `cc_rel_l2_error_nd`, `cc_rel_l2_error_weighted_nd`, rank 2 routed to the 2D functions.
  Follow-ups: the 3D test names go into CONVENTIONS §12 "Verification" with CL1.3's (a
  CONVENTIONS edit, for sign-off); `chebyshev/transfer.rs` is 973 lines, so the next task
  that edits it first moves its tests to `transfer/tests.rs`.
- [x] **CL1.3 N-D errors.** `metrics/poisson` errors 2–5 for any rank, error 5 over six
  faces (proposal §3.5). *Done when:* 3D errors on synthetic fields against direct
  computation; 2D unchanged by D2's test. *Needs:* CL1.2.
  Report: `docs/laplace3d/tasks/CL1.3.md` and `progress.md` (2026-11-24):
  `poisson_errors_nd` for 2D or 3D fields (the ranks CONVENTIONS §12 defines), 2D routed
  to `poisson_errors`; `metrics/poisson` is now a folder, its tests in `poisson/tests.rs`.
  Follow-up: the 3D test names in CONVENTIONS §12 "Verification" (with CL1.2's, for
  sign-off).

## L2: 3D reference solver

**Gate (closed 2026-11-25):** A3 reaches the f64 floor on manufactured and closed-form
solutions. Report `docs/laplace3d/gates/L2.md`. Signed off by the author 2026-11-25: the
gate, with C1 (proposal §7's measured solve time) applied; Q1 "note in CL3.2" (n = 129);
Q2 the 3D label check to CL3.2, the three doc fixes to CL3.3's first commit.

- [x] **CL2.1 Collocation solver A3.** Fast diagonalisation in 3D (proposal §5).
  *Done when:* relative error (max norm and 3D CC norm) at the f64 floor by n = 33 on
  manufactured solutions and on sine-series closed forms (a test-only 3D series
  evaluator, or CL3.1's); time per solve at n = 33 and 65. *Needs:* CL1.1, CL1.2. Report:
  `docs/laplace3d/results/cl2-1.md`.

## L3: 3D GRF and datasets

**Gate (closed 2026-11-26):** the 3D datasets of D5 written, label-checked, loadable.
Report `docs/laplace3d/gates/L3.md`. Signed off by the author 2026-11-26: the gate, with C1
(proposal §7's measured storage and generation time, n = 65 generated on the Mac) applied;
Q1 "two tasks after L4" (CL3.5, CL3.6 below); Q2 "split as proposed" (a 3D round trip and
`Array4` in CL4.2's first commit, the `_nd` and naming cleanup in CL3.6, the sidecar's
dimension key with the first task that reads 3D sidecars).

- [x] **CL3.1 3D GRF.** Separable evaluation (proposal §3.3), nested draws, the 3D S_K;
  ε_K for K = 8, 16, 32. *Done when:* the evaluation matches a direct sum on a small case;
  the ε_K table; D3 re-proposed. *Needs:* CL1.1. *Sign-off:* D3. Report:
  `docs/laplace3d/results/cl3-1.md`.
- [x] **CL3.2 3D dataset generation.** Generation, label check against the closed form,
  catalogue names carrying the dimension; the n = 65 set generated on the VM. Near the
  three-module limit: split into CL3.2a/b when it starts if it exceeds it.
  The 3D label check is a new function on `cc_rel_l2_error_nd`, sharing only
  `LABEL_CHECK_MIN_N`, `LABEL_CHECK_TOL` and `LabelCheckError` with the 2D `label_check`,
  whose body stays as it is (L2 gate Q2). An n = 129 set (D5, only if the resolution study
  needs it) is labelled only after measuring A3's floor there against `grf3d`'s closed form,
  with the label-check tolerance set from that measurement: the n = 33 → 65 trend puts it at
  about 3e-13 to 2.5e-12 (L2 gate Q1).
  *Needs:* CL1.2, CL2.1, CL3.1, D3, D5. *Machines:* the VM (n = 65). The n = 65 set was
  generated on the Mac and uploaded to the VM (the author's choice, 2026-11-25: the VM's
  `datagen` build lacks FFTW). Report: `docs/laplace3d/results/cl3-2.md`.
- [x] **CL3.3 3D loader.** The Poisson loader for 3D splits, T_cu at load time.
  *Done when:* also error 2 of the n = 65 test split at s = 32 and 64, against the 2D floor
  at the same s (proposal §9; L1 gate C3). First commit, no behaviour change (L1 gate C4):
  `chebyshev/tensor.rs` for `apply_nd`, `as_matrix`, `kron`, the rank-2 view and one
  per-axis shape check; `transfer.rs`'s tests to `transfer/tests.rs`; "3D D1, D2" in the
  citations at `transfer.rs:189`, `clencurt.rs:130/147/166`, `metrics/poisson/mod.rs:160`;
  one doc sentence per `_nd` contract (any rank in `chebyshev`, 2D or 3D in `metrics`);
  checked by the D2 tests and the datagen suite (CL2.1 uses `apply_nd`).
  The same first commit fixes three docs in `pde/poisson` (L2 gate Q2): `IMAG_TOL`'s
  "D_xx or D_yy" to "an interior D² block" (`collocation.rs:25–28`), the module doc
  (`mod.rs:1`, 2D only), and the 115-column doc line (`collocation.rs:146`).
  *Needs:* CL1.2, CL3.2, D5. Report: `docs/laplace3d/results/cl3-3.md` (error 2 at n = 65:
  3D 2.08e-5 mean at s = 64, 1.99e-4 at s = 32, against 2D 2.03e-5 and 2.33e-4). The
  "115-column" line is 115 bytes, 87 characters: not edited (plan note).
- [x] **CL3.4 One sidecar constructor for 2D and 3D.** CL3.2 review F1: extract the
  `SidecarRecord` construction into `pde/poisson/dataset.rs`, used by `dataset3d.rs`. (F2,
  a shared label-check rule, is not taken: the L2 gate's Q2 keeps the 2D `label_check`
  body as it is.) *Done when:* `dataset3d.rs` builds no sidecar field by field; the 2D
  exact-bytes sidecar test (`files_round_trip`) passes unedited (constraint 1). Edits a 2D
  function body: the author's go first. *Needs:* CL3.2 The author's go given 2026-11-26.
  Plan `docs/laplace3d/tasks/CL3.4.md` (one `write_sidecar` in `dataset.rs`; no report).

Follow-ups of the L3 gate (Q1), not part of its gate; they run after CL4.2:

- [x] **CL3.5 Exact 2D generator oracle.** L3 gate review finding 4: a test that pins the
  2D `generate()`'s `f` and `u` bit for bit, in process (D2), on a small fixed split, beside
  the exact-bytes `files_round_trip`. Test-only. *Done when:* the test passes on `main`'s
  code and fails on a one-ulp change to a label. *Needs:* CL4.2, waived by the author
  2026-11-27 (CL4.2's s = 64 runs on the VM; CL3.5 touches none of its files or runs).
  Plan `docs/laplace3d/tasks/CL3.5.md` (`generate_is_bit_identical_to_frozen`; no report).
- [x] **CL3.6 One split type for 2D and 3D.** L3 gate review findings 1–3, 5, 7. Edits 2D
  function bodies and revisits the L2 gate's Q2 (the 2D `label_check` body): the author's
  go given 2026-12-02. CL3.5's oracle shares `draw_xi`, `forcing_coeffs`, `evaluate`,
  `solution_coeffs` and `CollocationSolver::solve_full` with `generate()`: CL3.6 leaves
  them untouched, or freezes them in the oracle first (CL3.5 plan review). *Needs:* CL3.5.
  Split when it started (2026-12-02, three modules and two concerns); the split and
  CL3.6b's *Done when* signed off 2026-12-02 by the author: "approves the split into CL3.6a
  and CL3.6b, and CL3.6b may rename call sites in tests, the 2D bodies frozen in the rank-2
  tests as the oracle (the CL4.1 precedent)".
  - [x] **CL3.6a One split type and one set type.** Findings 1–3, 7: one `Split` (generic
    over the dimension), one generator, label check and writer, and one catalogue set type,
    the 2D and 3D names kept as wrappers; `SidecarFacts` deleted. *Done when:* CL3.5's
    oracle, `files_round_trip` and the whole datagen suite pass unedited (constraint 1).
    *Needs:* CL3.5. Plan `docs/laplace3d/tasks/CL3.6a.md` (no report).
  - [x] **CL3.6b The `_nd` twins and the naming pass.** Finding 5 and the naming part of
    finding 6: the 2D/`_nd` twins in `transfer.rs` and the CC norms merged under the plain
    names, the 2D bodies frozen in the rank-2 bit-identity tests (the CL4.1 precedent), and
    one naming pass over the 3D items. Also CL3.6a's review leftovers: the `#[cfg(test)]`
    imports in `dataset.rs` and `dataset3d.rs` moved into their test modules, and
    `split_stem` and `PoissonDim::files` made one route to a file name. *Done when:* CL3.5's oracle and `files_round_trip`
    pass unedited and the rest of the datagen suite passes with only call sites renamed
    (constraint 1). *Needs:* CL3.6a. Naming rule A (the author, 2026-12-02): a 3D type or
    module takes the suffix `3d`, a 3D function or constant `_3d`; only the three 3D loaders
    renamed (`load_poisson_uniform_3d`, `load_poisson_uniform_test_3d`,
    `load_poisson_cheb_field_3d`); data-format names unchanged. Plan
    `docs/laplace3d/tasks/CL3.6b.md` (no report). Left for the objective's repo review: test
    names still ending `_nd` (cited by name in CONVENTIONS §12, so renamed only with a
    CONVENTIONS proposal), `metrics::poisson`'s `poisson_errors_nd` (rule A renames only the
    loaders), and the 2D/3D pairs of `should_panic` tests in `clencurt.rs`.

## L4: 3D Poisson training and evaluation

**Gate (closed 2026-12-02):** a 3D Poisson baseline with errors 2–5 over seeds; D6 and D7 put to the author.
Met (`gates/L4.md`): error 4 mean 9.68e-3 at s = 32 and 64, seeds 42–44. The author signed off
the gate, C1, C2, D6, D7, the boundary norm, s = 32 for L5, CL5.1's split (P) and CL4.3 (R),
all as recommended.

- [x] **CL4.1 3D training and prediction examples.** (Plan `tasks/CL4.1.md`, with its
  short run.) `train_poisson3d` and the 3D predict
  example (`train_poisson` unchanged). *Done when:* a short run at n = 33 on the Mac writes
  a run directory that the 3D predict example evaluates. Near the three-module limit: split
  when it starts if it exceeds it. *Needs:* CL0.2, CL1.3, CL3.3, D4. The 3D `evaluate` and
  errors record reuse the 2D types (no new fields; the author, 2026-11-26, plan Q1). Also one per-sample loop in
  `metrics/poisson` for 2D and 3D, keeping a frozen copy of today's `poisson_errors` as
  the D2 oracle, and passing max |u| to `boundary_errors_nd` (CL1.3 review F1, N2); it
  needs no 3D types (the generic loop already gives the 2D bits, L1 gate Q2), and first
  gains a D2 case with a prediction exactly zero on ∂Ω (a −0.0 sum).
- [x] **CL4.2 3D baseline.** (Plan `tasks/CL4.2.md`, results `results/cl4-2.md`.) Training at n = 65 over seeds. *Done when:* the results table
  with errors 2–5 against the 3D floor, and 2D Phase 5 at the same s as context (the
  input families differ, proposal §3.3). Before its first cuda run, CL0.2's cases run on
  cuda: `cargo test --release --no-default-features --features cuda,flex --test gpu_parity`
  (`flex` for the Flex references).
  First commit (CL4.1 code-quality review F3): a 3D set lookup by n in
  `data/catalogue` (as `stage` for 2D), used by `train_poisson3d` and `predict_poisson3d`
  in place of their two inline `GENERATED_3D` searches.
  Follow-up (L0 gate Q2), for whichever task next edits `tests/gpu_parity.rs`: one gated
  `mod gpu`, one `compare` helper, a named `Side` struct, and the qualified "zeroed entries
  cannot hide" doc comment; test-only, no behaviour change.
  First commit (L3 gate Q2), test and type only: a CI test that writes a 3D split at n = 9
  and loads it back with the 3D loader, and `load_poisson3d_cheb_field` returning `Array4`.
  *Needs:* CL4.1, D8. *Machines:* the VM.

Follow-up of the L4 gate (R), not part of its gate; it runs before CL5.1:

- [x] **CL4.3 3D example cleanup.** (2026-12-02, plan `tasks/CL4.3.md`, runs
  `results/cl4-3.md`) L4 gate review, steps 1–3: `train_poisson3d` onto
  `examples/train/common.rs` (`session`, `run_costs`, `training_config` with `&["adam"]`),
  the commit read at the start of a run (CO0.4; this closes optimisers CO0.5 part (2), which
  CO0.5 (#196) left to this task); one record built in `metrics::poisson`'s
  `evaluate_core`, and `nd_boundary_at_rank_two_matches_2d` made bitwise or deleted;
  `poisson_matrix`, `poisson_plot` and `poisson_resolution` refusing a run whose model is not
  2D. `common.rs`'s Gauss–Newton literals: placeholder values in the 3D example, no 2D example
  edited (the author, 2026-12-02). *Done when:* a two-epoch n = 33 run on the Mac, a resume and
  `predict_poisson3d` pass, `costs.json` matching a run before the change but for the
  commit; the 2D suite unedited (constraint 1). *Needs:* CL4.2. Follow-up (CL4.3 review
  G2): `Literals::gn` as `Option<GnLiterals>`, as `lbfgs` is, dropping the 3D placeholders,
  in the next task of any objective that edits `examples/train/common.rs` (the 2D examples
  wrap their values in `Some`, no output changes).

## L5: 3D Laplace

**Gate:** a 3D Laplace baseline.

CL5.1 (boundary data and lifting), split at the L4 gate (P), in order. Learning grid s = 32
(the L4 gate), s = 64 only if error 2 or error 5 dominates error 4.

- [x] **CL5.1a Face boundary family.** (2026-12-02, plan `tasks/CL5.1a.md`, measurements
  `results/cl5-1a.md`; `pde/poisson/laplace3d`) D7: the face draws, their closed-form harmonic
  extension (proposal §3.4), the ε_K table. *Done when:* the extension is harmonic and
  equals g on ∂Ω to the f64 floor; ε_K measured per K. *Needs:* L4, D7, CL4.3 (the
  author's condition on the L4 gate's sign-off).
- [x] **CL5.1b Discrete-lifting solver.** (2026-12-03, plan `tasks/CL5.1b.md`, measurements
  `results/cl5-1b.md`) A3 with the boundary columns moved to the
  right-hand side. *Done when:* CL5.1a's closed form reached to the f64 floor from n = 33.
  *Needs:* CL5.1a.
- [x] **CL5.1c Laplace datasets and loader.** (2026-12-09, plan `tasks/CL5.1c.md`,
  generation `results/cl5-1c.md`; CONVENTIONS version 4 signed off 2026-12-09) Generation, label check against CL5.1a,
  sidecar, catalogue names `laplace3d_n{n}_K{K}_{split}`, the loader with D6's input; the
  boundary norm relative to ‖g‖ in CONVENTIONS (a version bump, the author's sign-off).
  Built on CL3.6's single split and set types. The same CONVENTIONS change records
  `laplace3d`'s face order and face-major draw order (CL5.1a review F3), now only in its
  doc comments. Labels and their check (CL5.1b Q1): A3 with the lifting is 3.2e-8 from the
  closed form at n = 65, K = 32 (9.7e-9 CC-L², 3.2e-8 max), at the edge of
  Poisson's check (CC-L² ≤ 1e-8 from n = 65). The author, 2026-12-09: the closed form as
  the labels, A3's lifting as the check at 1e-7 relative CC-L² from n = 65. *Needs:* CL5.1b,
  CL3.6, D6.
- [x] **CL5.1d Laplace training and prediction.** (2026-12-09, plan `tasks/CL5.1d.md`,
  run `results/cl5-1d.md`) The Laplace errors with the ‖g‖ boundary
  norm, reusing `train_poisson3d` / `predict_poisson3d`'s bodies (after CL4.3) rather than
  copying them. *Done when:* a short n = 33 run on the Mac is evaluated. *Needs:* CL5.1c,
  CL4.3. With it (CL4.3 review G3): `evaluate_core`'s `error1` and `plot_run_dir` as one
  private 2D/3D (and Laplace) choice, dropping its `too_many_arguments` allow. First commit
  (CL5.1c review F3, F4): `dataset::PoissonDim` renamed `SplitKind` and `PoissonSplit::f`
  `input` (the frozen 2D oracle's destructuring follows the field's name, no logic edited);
  `generate_poisson3d` and `generate_laplace3d` on one shared driver, as
  `examples/train/common.rs`. `laplace_set_3d(n)` (as `set_3d`) when the examples need it
  (they did not: `catalogue::Dataset3d::lookup(Problem3d, n)`). Follow-ups: resuming a run
  whose epochs are all done panics on saving the weights again (`train_poisson3d` on `main`
  too); CONVENTIONS §12's Verification names the Laplace boundary test
  (`laplace_boundary_offset_is_measured`) at its next edit; CL4.3 G2 still open.
- [x] **CL5.1e Laplace baseline.** (2026-12-11, plan `tasks/CL5.1e.md`, results
  `results/cl5-1e.md`; p = 0, signed off 2026-12-10) n = 65, s = 32, seeds 42–44, on the VM.
  *Done when:* the results table with errors 2–5. *Needs:* CL5.1d, D8. *Machines:* the VM.
  Error 2 is 72 % of error 4 and a perfect learner gives 97 % of error 5, so the s = 64 rule
  above applies (CL5.1f), and `predict_poisson3d`'s "ablation warranted" at s = 32 is the
  transfer's.
- [x] **CL5.1f Laplace baseline at s = 64.** (2026-12-19, plan `tasks/CL5.1f.md`, results
  `results/cl5-1f.md`. Proposed 2026-12-11 by CL5.1e, under L5's rule
  "s = 64 only if error 2 or error 5 dominates error 4"; CL5.1e Q2: the author's go
  2026-12-16.)
  n = 65, s = 64, p = 0, seeds 42–44, on the VM (about 8.9 h a run from CL4.2's s = 64
  Poisson runs, about 27 GPU-h). The transfer floor there: error 2 1.84e-3, error 5 1.07e-3
  (CL5.1e). Also `predict_poisson3d` reports a perfect learner's error 5 (R u through P)
  beside the run's, so the boundary verdict separates the model from the transfer.
  *Done when:* the results table with errors 2–5 at s = 64 beside s = 32, and the
  hard-constraint verdict read against the transfer floor. *Needs:* CL5.1e, D8.
  *Machines:* the Mac (the report), the VM (the runs). Result: s = 64 raises error 4 by a
  third (error 3 1.27e-2 to 2.41e-2; train MSE 3.7× higher), while the boundary RMS falls to
  0.40× s = 32's and is 91–93 % the model's. Questions for the L5 gate (CL5.1f's PR): which
  learning grid the gate's baseline is, and whether a hard-constraint task follows. Review
  follow-ups: the third `set.problem` switch in `predict_poisson3d`'s main (F1); the floor
  line's last ratio divides the floor's error 5 by the run's error 4, not the floor's own
  (F2).
