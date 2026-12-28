# NTK preconditioning progress log

Newest entries at the bottom. One entry per task, in that task's pull request, using this
template:

```
## YYYY-MM-DD: <ID> <title>
- Done:
- Tests:
- Checks: ran …; pending …
- Decisions: none, or D… signed off; questions for sign-off …
- Review: plan review (blocking items fixed); code quality APPROVE or BLOCKED → APPROVE (rounds, blockers fixed, findings left as follow-ups)
- Existing outputs: unchanged bit for bit (how shown), or not touched
- Follow-ups:
```

## 2026-12-14: Proposal and roadmap
- Done: `docs/design/ntk-preconditioning.md` draft 0.1 (#285, 2026-12-11), now draft 0.2
  with the sign-offs; this roadmap. D0, D1 and D6 signed off by the author 2026-12-14, as
  recommended.
- Tests: none.
- Checks: none (docs).
- Decisions: D0, D1, D6 signed off; D2–D5 and D7 open (K1, K2).
- Existing outputs: not touched.
- Follow-ups: CK0.1's scope adds the sampling methods of (ii) (the side track's CF0.2,
  question (ii)); the side track's F0 starts when CK0.2 is merged.

## 2026-12-14: CK0.1 Literature check
- Done: a reading note per reference of both proposals (18 notes; 11 main line, 7 side
  track), about 40 further papers, the closest prior work, the answer to the side track's
  CF0.2 question (ii), and twelve corrections for K0's gate, in
  `docs/preconditioning/tasks/CK0.1.md`. Closest prior work: D-NGD (Jnini and Vella, TMLR
  2025) for the main line, a Nyström-preconditioned dual solve on PINNs; Wen, Mishra and
  Zeinhofer (arXiv 2609.36216) for the side track, a multigrid-preconditioned residual loss,
  Adam only. No hierarchical preconditioner of a dual system or of a neural operator's NTK,
  and no hierarchical fit from fixed pairs, was found.
- Tests: none (docs).
- Checks: none run (docs only; CI's `changes` job skips the Rust jobs).
- Decisions: the author, 2026-12-15: yes, CK0.3 also measures κ of K + λI under a Nyström
  preconditioner (reference D-NGD), beside C1, C2 and C3, as an input to D3 (the question
  this task put; CK0.3's roadmap line). D3 stays open.
- Review: plan review PASS, no blocking items (four wording findings fixed); code quality
  not run (docs only).
- Existing outputs: not touched.
- Follow-ups: the corrections into both proposals at K0's gate (roadmap, K0's gate line);
  the side track's CF0.2 question (ii) points at the answer (its roadmap).

## 2026-12-14: CK0.2 The HODLR core
- Done: `src/neural_operators/hmatrix/` behind `datagen` (host f64, ndarray, LAPACK
  `gesvd` and `getrf`/`getrs` through RLST): `ClusterTree` (tensor-grid bisection, uniform
  depth, tree order), `Hodlr` (`from_dense` with a `Truncation`, `from_parts`, `apply`,
  `solve` by recursive Woodbury, `to_dense`; `LowRank`, `OffDiagonal`), `peel` (a symmetric
  matrix from its products, 2(k + p)·levels + leaf size). The API carries the side track's
  CF0.1 fit (a dense fit then `from_dense`; ALS over factors through `from_parts`) without it.
- Tests: 16 in `hmatrix/` (tree structure on 64², 127², 1D; planted HODLR `from_dense` →
  `to_dense` ≤ 1e-12; `apply` ≤ 1e-12 and `solve` ≤ 1e-10 against dense products and LAPACK
  LU, also on 15²; `peel` ≤ 1e-10 at its counted budget, also on 15²; a smooth kernel within
  its truncation bound; zero off-diagonal blocks).
- Checks: ran fmt, clippy (default, examples, all targets, datagen all targets), `cargo
  test`, `cargo test --features datagen`, `cargo doc` (default and datagen); metal not
  applicable (host only).
- Decisions: signed off 2026-12-15 (the author): peel's product count, 2(k + p)·levels + leaf
  size, symmetric matrices only, in place of (k + p)(levels + 1) (one probe set
  per level gives only a block's range; Chen et al., SODA 2025, use two per level); proposal
  §9 and the roadmap's CK0.2 and CK0.3 corrected.
- Review: plan review FAIL (the smooth-kernel bound looser than the plan) → fixed → PASS;
  code quality APPROVE (tree methods, stored inverse, `LowRank` helpers, odd-grid tests).
  Second round 2026-12-15, after the product count's sign-off: code quality APPROVE with one
  bug, `peel` panicking on a zero off-diagonal block, fixed with a test, and its smaller
  findings fixed (`leaves`/`nodes` iterators, index arithmetic by ndarray, large-stack LU in
  the tests). Plan review FAIL on
  the same bug and on CK0.1's note giving `peel` (k + p) products per level → both fixed.
  Left: a shared `gesvd` wrapper with `metrics::pod`, deferred until a third
  caller.
- Existing outputs: not touched (a new module that nothing imports).
- Follow-ups: for CK0.3, the plan's two limits (the 500-product budget counts single-sample
  products, so b samples per probe cost b times `peel`'s count; `peel` is less accurate than
  `from_dense` off the HODLR class). The shared `gesvd` wrapper is a line in the PR.

## 2026-12-15: CK0.3 The NTK study
- Done: the example `ntk_study` (`examples/predict/ntk_study/`, `datagen`, resumable): dense
  Kᵢⱼ = JᵢJⱼᵀ of 4 samples at s = 32 and 64 from three trained runs, and their tables;
  `docs/preconditioning/results/CK0.3.md`. HC1 holds for the ranks (≤ 5 at 1e-2) and fails for
  the spread between samples (0.4 to 4.6 times their own size); the gate's κ bar is not met
  (κ(C1)/κ(C2) ≤ 1.45 in any single case, against 10), nor by the uncompressed mean kernel.
  The cross-sample blocks are as large as the diagonal ones, so every block-diagonal arm is
  limited, and C1 saves CG iterations on 4 samples at λ = 1e-8 only. CK0.2's two limits measured: the 500-product budget fits k = 18 at s = 64 at b = 1,
  k = 4 at b = 3; `peel` is 5–9 times less accurate than `from_dense` at k = p ≥ 8.
- Tests: 8 in the example (the factored Jacobian's Gram against VJP dot products, κ closed
  forms, C1 on a sine-diagonal kernel, Nyström at the rank, the truncation error, resuming, a
  store of other settings refused, the records' round trip). Measured: the sine
  diagonal of K₀ equals Phase 10 T6's to its four printed digits on all three runs.
- Checks: ran fmt, clippy (default, examples, all targets, datagen all targets), `cargo
  test`, `cargo test --features datagen`, `cargo doc`; metal not applicable (Flex and host).
- Decisions: D3 signed off 2026-12-16 (the author), as recommended, option (a): arms C0p, C0d
  and C1; C2 and C3 dropped; C4 (Nyström of the whole batch matrix) only if CK0.4 passes. D4
  signed off 2026-12-16 (the author), as recommended: T ∈ {10, 50}, T = 10 the default; CK1.2
  logs CG iterations against the preconditioner's age, and D4 is revisited then.
- Review: plan review FAIL (four claims of the report's text against its own tables; the code
  and the gate verdict confirmed by an independent recomputation) → fixed → PASS; code quality
  BLOCKED (measurements stored by position, a store that did not know its settings, each arm
  defined twice) → fixed, the stored values reproduced → APPROVE.
- Existing outputs: not touched (`src/` unchanged; one new `[[example]]` in `Cargo.toml`).
- Follow-ups: CK0.4, C4's columns against B, added to the roadmap under K0; K0's gate stays open
  until it is done.

## 2026-12-18: CK0.4 Nyström columns against the batch
- Done: in `examples/predict/ntk_study/`, the batch matrix of 16 samples at s = 32 (`batch-kernels`:
  the cross-sample blocks, Jacobians held 4 at a time, and each run's Gauss–Newton residual) and
  `nystrom`: the B-sample system K + Bλ I in one buffer with its Cholesky factor, C4 (Nyström of
  the whole matrix from ℓ columns), C1 and none, preconditioned CG plain and reorthogonalised,
  κ by Lanczos, the scans of P's shift and of the right-hand side, and the plan's rule
  (`rule.rs`, fixed in 2768263 before any measurement). Measured on the three runs at B = 4, 8,
  16: `docs/preconditioning/results/CK0.4.md`. Verdict by the rule: **serves in part**, at
  λ = 1e-2, not at 1e-5 or 1e-8; on the counts without rounding (a diagnostic): does not serve.
  C4's κ hardly moves from B = 4 to 16; it fails by λ, not by B.
- Tests: the shared buffer against dense products and K⁻¹K; κ and CG counts of none, C1 and C4
  against the dense eigenvalue path and a dense Galerkin count; reorthogonalised CG against exact
  arithmetic; the rule on made-up counts (serves, in part, does not, needs none, each condition
  failing alone). Measured: the rebuilt blocks of samples 0–3 equal CK0.3's bit for bit (Adam
  run); κ at B = 4, c = 100λ equals CK0.3's on all 27 values to 2.3e-5 relative.
- Checks: ran fmt, clippy (default, examples, all targets, datagen all targets), `cargo test`
  (889 passed), `cargo test --features datagen` (1039 passed), `cargo doc`; `src/` unchanged
  against the base. Metal not run (host f64 only).
- Decisions: the verdict "serves in part" put to the author; decided 2026-12-18 (the author): option (c), stop at K0
  (K1–K3 not started; D2, D5 and D7 moot).
- Review: plan review PASS (no blocking items; fourteen findings, the docs' fixed, two code
  notes in the PR); code quality BLOCKED → APPROVE (two rounds; duplicated helpers, round-off in
  the counts, C1's P⁻¹, a missing PCG oracle and smaller items fixed).
- Existing outputs: not touched (`src/` unchanged; CK0.3's commands as they were).
- Follow-ups: K0's gate and the objective's close (roadmap, Next); CG's last iteration at the cap and an
  explicit "C4 fails at the cap" in `rule.rs` (the PR's notes), if the code is reused in K1.

## 2026-12-21: Reopening (proposal draft 0.3)
- Done: the author reopened the objective 2026-12-21 (D8), reversing CK0.4's option (c) of
  2026-12-18. `docs/design/ntk-preconditioning.md` at draft 0.3: Section 0 (K0's findings, the
  reopening), HC4, §2.4 (where the replication's Navier–Stokes stall connects), arms C4–C6
  (C5 a hierarchical matrix of the whole batch kernel over samples and grid points, C6 C4 plus
  a hierarchical remainder), §5.5 (K1 beside CK0.5 with C4, a refresh rule driven by CG's
  counts), K0's gate rewritten. Roadmap: CK0.5 (C5 and C6, Mac), CK1.3 (the first training runs
  with a preconditioner, VM), CK1.4 (C5 and C6 in the trainer, only if CK0.5 passes).
- Tests: none (docs only).
- Checks: none run (docs only; CI's changes job skips the Rust checks). Numbers and file
  references checked against the repository by an independent agent; the amendment reviewed
  against the proposal.
- Decisions: D8 signed off 2026-12-21 (the author). Open for sign-off: D2, D5, D7 (no longer
  moot); D3a, D4a, D6a (D3, D4 and D6 amended); D9–D12.
- Review: fact check (six errors fixed: the Navier–Stokes CG counts, C5's tolerance at batch
  scale, two section references, an arXiv id, peel's count at B = 100) and a review against
  the proposal (no blocking items; ten should-fix fixed: D8's scope against D9, the gate's
  construction term, C5's SPD and its place in the trainer, the refresh rule per λ-decade,
  CK1.3's cap and bound, stale draft-0.2 text, the superseded gate line, the Woodbury side
  on Navier–Stokes). Also `docs/README.md`'s row and notes in CK0.4's results and plan.
- Existing outputs: not touched.
- Follow-ups: CK0.5 and CK1.1 once their decisions are signed off; K0's gate after CK0.5.

## 2026-12-21: Sign-offs to draft 0.3
- Done: D2, D5, D7, D3a, D4a, D6a and D9–D12 signed off 2026-12-21 (the author), as
  recommended; recorded in the roadmap's table and the proposal (§12, revision history).
- Checks: none (docs only).
- Follow-ups: CK0.5 and, beside it, CK1.1 (D9) are runnable once this PR merges.

## 2026-12-21: K3 on Navier–Stokes (addition to draft 0.3)
- Done: the author's request of 2026-12-21 (D13): K3 is a planned milestone, K1's best
  preconditioner on Gauss–Newton on Navier–Stokes against the replication's stall baseline
  (CP4.4b's seeds, P5's GN-200, GN-fixed and hybrid), if K1's gate shows a speed-up on Poisson
  (D14). Proposal §5.6 (what changes from 2D Poisson, the primal form at full batch, the
  construction budget, the arms, the VM cost); roadmap K3 (CK3.1–CK3.3) and K4, the old K3,
  optional (CK4.1).
- Checks: none (docs only); quoted numbers rechecked by an independent agent.
- Decisions: D13 recorded (the author's request); D14–D18 open.
- Sign-offs: D14–D18 signed off 2026-12-21 (the author), as recommended; every decision of
  draft 0.3 is now signed off.

## 2026-12-21: CK1.1 `cg_dual` and the step
- Done: `optim/gauss_newton/dual.rs`: `cg_dual` (CG on flattened `[m]` output tensors, from 0),
  the `OutputPreconditioner` trait (M⁻¹r for a shift c), and the output-space solve, d =
  r − (μ/c)Jθ, (JJᵀ + cI) y = d, p = −Jᵀy − (μ/c)θ (one VJP per candidate `select` tries),
  m(p) − m(0) from one JVP of the judged step. `GaussNewtonConfig::solve: Option<Solve>`
  (`None`, every older config, the primal; `Some(Solve::Dual)`), and
  `GaussNewton::step_chunked_with(…, output)` for the preconditioner. `cg`'s loop is now
  `pcg`, generic over the vector (`CgVector`: `ParamVec`, `Tensor<1>`); `step_chunked`
  shares its tail between the two solves (`Point`, `Candidate`, `Outcome`, `Solved`).
- Tests: with an exact J v (`Linear(3, 2)`, tanh), the dual step equals the primal one at
  m = 6 and 12, λ = 1 and 1e-3, μ = 0 and 0.1, to 8.9e-5 of the step (f32 rounding times κ)
  and ρ, Φ to 4e-6; on the tiny FNO (finite-difference J v) at λ = 1 and 1e-3, μ = 0 and 1e-2,
  to 5.2e-4 of the step and Φ to 7e-4 (the differences' noise, at λ = 1e-3); `cg_dual` against a
  known solution, with Jacobi and the exact inverse (one iteration); the exact-inverse
  preconditioner in the step (one iteration, the same step); the dual's passes against their
  rule; a chunked dual step equals the whole batch's; an old config loads as primal; `None`
  and `Some(Solve::Primal)` the same step; a preconditioner with the primal solve, and the
  Hutchinson diagonal with the dual, panic. All in `step/tests/dual.rs`, on the primal step's
  fixtures.
- Checks: ran `cargo fmt -- --check`, `cargo clippy --no-deps -- -D warnings`, the same with
  `--examples`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (945 passed, 32
  ignored, after the review fixes), `cargo doc --no-deps`: all pass. Not run: the datagen
  clippy and tests (no datagen code changed, and the Mac's disk was at 13–17 GB with four lanes building; CI's
  `run-tests-datagen` runs them) and metal (no backend-specific operation).
- Decisions: none (D2, D9 signed off 2026-12-21). Interpretation: `solve` is an `Option`, as
  Burn's `Config` derive gives no serde default and old configs must load.
- Review: plan review PASS once the dumps matched (no blocking items; its findings fixed: the
  Hutchinson diagonal refused with the dual, the dual's passes and chunks tested, the tried
  steps no longer all kept, doc nits); code quality BLOCKED → APPROVE (two rounds: copied test
  fixtures, and the dual's judged step found by `select`'s evaluation order, fixed by moving
  the tests beside the primal's and by `Selection` carrying the step into an `Outcome`; then
  the tests moved to `step/tests/dual.rs` so `step/tests.rs` stays under 1,000 lines beside
  CO6.1's #326). Left: the `step` ↔ `dual` imports and a shared `solve.rs`, `Point` owning
  μ, λ and Φ, and one `Judged<T>` for `Selection` and `Outcome`, for the CO6.1 fold; products
  as a parameter, CO6.5.
- Existing outputs: unchanged bit for bit: `tests/fno_bit_identity.rs`'s 8 dumps `cmp`-equal to
  877ba10's (debug on both sides, separate target folders), on the first commit and the last;
  every existing test passing unedited.
- Follow-ups: CK1.2's roadmap line (the trainer passes the preconditioner through
  `step_chunked_with`; the dual step's passes need their own rule in the step record and
  `ObjectiveEvaluations` before `RunDir::curve` reads a dual run).

## 2026-12-21: CK1.2a C1, C4 and the refresh rule in the optimiser
- Done: CK1.2 split at its start into CK1.2a (the optimiser) and CK1.2b (the trainer, the run
  files, the Mac runs). `optim/gauss_newton/output.rs`: C1 (`SineDiagonal`: the per-sample 2D
  sine basis, CK0.4's, with the batch's mean sine diagonal from Hutchinson probes in sine
  coordinates) and C4 (`Nystrom`: ℓ sampled columns, W, F, U and Λ as CK0.4's `low_rank`,
  M = UΛUᵀ + cI) as `OutputPreconditioner`s on the device; `Refresh` (D4a's rule, 1.5 and 50,
  or every T) and `RefreshState`; `OutputPreconditionerConfig::build`, `OutputState::prepare`.
  `GaussNewtonConfig::output_preconditioner` and `output_refresh` (the dual solve only); the
  step builds when none is held or one is due, counts the construction's products (a VJP and a
  JVP each) in its passes, and the rule takes each step's λ and CG count;
  `GaussNewton::output_step()` reports age, rebuild and products (`GnStep` unchanged);
  `GaussNewtonState::output` checkpointed as a trailing section only when present.
- Tests: both SPD on random vectors at three shifts; C1 exact on a kernel diagonal in the sine
  basis; C4 equal to K from columns spanning its range, K̂ ≼ K from fewer, and equal to its
  dense C W⁺ Cᵀ on the same columns (3.4e-4 at c = 1e-2, scaling as 1/c: f32); the rule and T
  on scripted counts; a dual step counting its construction for C1 and C4; resume bit for bit
  under D4a's rule for both; a mismatched state refused; old configs load; the refusals.
- Checks: at 46c3c63 (after the review fixes): `cargo fmt -- --check`, `cargo clippy --no-deps
  -- -D warnings`, the same with `--examples`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test` (958 passed, 32 ignored), `cargo doc --no-deps`: all pass. On the final code
  commit 9a447c4: fmt, `cargo test` (959 passed, 0 failed, 32 ignored). After round 2's
  findings (the last commit, dual path and tests only): the three clippys, `cargo doc`, the
  `optim::gauss_newton` tests (54 passed). Not run: datagen and metal (no datagen or
  backend-specific code; CI's `run-tests-datagen` runs datagen).
- Decisions: C4's form, decided 2026-12-21 (the author): CK0.4's M = K̂ + cI, M⁻¹ =
  U(Λ + c)⁻¹Uᵀ + c⁻¹(I − UUᵀ), as implemented; §5.2's Frangella form corrected at K0's gate
  (the roadmap's K0 gate line).
  Noted: C4 costs ℓ batch products per build here (the proposal's (1 + 1/B)ℓ/2 assumes
  single-sample VJPs); C1's grid side comes from the trainer.
- Review: plan review FAIL → fixed (C4 against C W⁺ Cᵀ on the same columns, resume under
  D4a's rule for both kinds, the roadmap line on `GnStep`); code quality BLOCKED → APPROVE
  (round 1: `step.rs` at the 1k-line bar and the preconditioner's lifecycle in the step, fixed
  by `OutputPreconditionerConfig::build` and `OutputState::prepare` in `output.rs`; a state
  resumed under another config, now refused; round 2 APPROVE, its N1 (C4 rebuilt for a batch
  of another size), N2 (crate-private internals), N5 (the refusal test checks its message and
  C1's grid) and N7 done).
- Existing outputs: unchanged bit for bit: `tests/fno_bit_identity.rs`'s 8 dumps `cmp`-equal to
  75ea5af's at f7876f1, 46c3c63 and 9a447c4 (debug, each side its own target folder); every
  existing test passing unedited.
- Follow-ups: CK1.2b (roadmap; whether mini-batch Gauss–Newton refuses C4, which is built on
  one batch's outputs); for the CO6.1 fold, the boxes on `GaussNewton`'s config and
  the held preconditioner could move to the trainer's enum variants; SOAP's `host` helpers
  to a shared `optim/host.rs`; `ntk_study` on the library's C1 and C4.

## 2026-12-22: CK1.2b The trainer, the run files and the Mac runs
- Done: `optim::gauss_newton::dual_oracle_calls`, the output-space step's oracle-call rule
  (stateless; tried + 2·[tried > 0] left after the gradient, Jθ, CG's and the build's products
  and the adjoint check); `gn_steps.csv`'s dual columns (`solve`, `rhs_jvp`, `precond_age`,
  `precond_rebuilt`, `construction_products`, before the wall time; a primal file unchanged)
  from `GnStepRecord::dual`, read by `RunDir::curve` with the dual rule;
  `RunCosts::construction_products` (`gn_construction_products`, `None` for C0d and primal
  runs); `build_components` trains a C4 run at full batch with an unshuffled loader; the
  examples' `GN_SOLVE`, `GN_OUTPUT_PRECONDITIONER`, `GN_PRECOND_PROBES`, `GN_PRECOND_COLUMNS`,
  `GN_PRECOND_REFRESH`, `GnLiterals::grid_side` (C1's s), run names `_dual_c0d|_dual_c1|_dual_c4`.
  Mac runs, one per arm (C0p, C0d, C1, C4), stage 3 at s = 32, N = 100 subset 0, full batch,
  μ = 1e-4, 25 steps: `docs/preconditioning/results/CK1.2b.md`, run folders in the main
  checkout's `runs/2d_poisson_preconditioner_smoke/`.
- Tests: the dual rule against real dual steps (μ = 0 and > 0, C1 and C4 building and reused,
  the adjoint check, rejected steps trying every iterate) and against records it cannot
  explain; the dual file's columns, read-back and sums (C0d no sum); `curve` on a dual row;
  dual runs of C4 (full batch) and C1 (mini-batch) through the trainer resuming bit for bit,
  their first row a build; C4 below the full batch refused; C4's loader in order every epoch.
- Checks: ran `cargo fmt -- --check`, `cargo clippy --no-deps -- -D warnings`, the same with
  `--examples`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (987 passed, 0
  failed), `cargo doc --no-deps` (no warnings after the last fix): all pass. Not run: the
  datagen clippy and tests (no datagen code changed; CI's `run-tests-datagen` runs them) and
  metal (no backend-specific operation).
- Decisions: C4 and the batch, decided 2026-12-21 (the author): (a), a C4 run trains at full
  batch with an unshuffled loader, `build_components` refusing a smaller batch; C1
  unrestricted; existing runs and configs unchanged. For CK1.3: C4 on a fixed sample order,
  C0p and C0d shuffled; at full batch only the summation order differs. (b) and (c) not taken;
  (c), a permutation-aware C4, a possible later task (roadmap, CK1.2b's line).
- Review: plan review FAIL on one item (a clippy lint in a new test) → fixed, its advisory
  taken (`rhs_jvp` as μ ≠ 0, from one method); code quality BLOCKED → APPROVE (two rounds:
  `step.rs` over 1,000 lines through the dual rule, moved to `dual.rs`; C4-only logic in the
  trainer, replaced by `GaussNewtonConfig::needs_fixed_batch` and one full-batch rule; also
  `GaussNewtonConfig::validate`, reached by `TrainingConfig::validate`, and the examples'
  Hutchinson default off under a dual solve). Left as follow-ups: λ's and the other inline
  asserts of `GaussNewton::new` into `validate`; `curve`'s "passes below the rule's" text for a
  dual record one or two above; the curve test's hand-spliced dual columns.
- Existing outputs: unchanged bit for bit: `tests/fno_bit_identity.rs`'s 8 dumps `cmp`-equal to
  99d2077's (debug on both sides, separate target folders); a primal `gn_steps.csv` unchanged
  (the existing round-trip test); existing tests unedited but for the new optional fields in
  four struct literals; new runs' `costs.json` gain `"construction_products": null`.
- Follow-ups: CK1.3's line (C4's fixed sample order); (c) in CK1.2b's line.

## 2026-12-23: Draft 0.4, a 1D Burgers stage in K1
- Done: the author's request of 2026-12-23. Proposal §5.7 (draft 0.4): CK1.5, Gauss–Newton training with
  the output-space preconditioners end to end on the Mac on 1D Burgers (`RECIPE=petscml`, G0),
  to test L² 1e-3; arms A1, C0p, C0d, C1f (C1 in a 1D periodic Fourier form) and C4, C4b
  optional; each preconditioner's build, apply and refresh with its cost in s, B and ℓ; what the
  stage cannot show (the stall, 2D and 3D structure, K1's verdict); reruns and replans: none.
  §7, §10 and Appendix A updated; roadmap CK1.5a–c and D19–D23; the Queue in
  `docs/experiments.md`.
- Checked in the code (no build): `train_burgers` already takes `GN_SOLVE`,
  `GN_OUTPUT_PRECONDITIONER` and `GN_PRECOND_*` through `examples/train/common` (CK1.2b), so
  C0p, C0d and C4 need no code; C1 is refused there (`grid_side` is `None`) and is a 2D Dirichlet
  sine basis, hence C1f; `RECIPE=petscml` fixes N = 1,000 (an `N_TRAIN` override would be
  new). No Mac timing of our Burgers Gauss–Newton exists, so CK1.5a starts with a probe.
- Checks: none (docs only).
- Review: the reviewer against the request: FAIL on one item, C4b's definiteness claimed without
  saying it holds in exact arithmetic only (fixed: each block's eigenvalues clamped, which also
  makes a new shift cheap); advisories fixed (the step-time basis, A1 missing the target, C1f's
  rationale with the coordinate channel, C4's memory, single-sample call overhead, C1f's files,
  K1's gate line, the plateau's attribution, the draft number in `docs/README.md` and
  `CLAUDE.md`).
- Decisions: D19–D23 open, for the author's sign-off.
- Existing outputs: not touched.
- Follow-ups: CK1.5a once D19–D21 are signed off.

## 2026-12-23: Sign-offs to draft 0.4
- Done: D19–D23 signed off 2026-12-23 (the author), as recommended: D19 CK1.5 in K1, on the
  Mac, beside CK1.3, holding neither it nor K1's gate; D20 `RECIPE=petscml`, G0 at D12 with
  μ = 0, target test L² 1e-3 within 100 steps, seed 42 then 43–44 only where arms separate,
  N = 200 if a C0d step exceeds 120 s; D21 C1f, the 1D periodic real-Fourier C1; D22 A1 on the
  Mac to the same target, at most 500 epochs; D23 C4b not now, CK1.5c only on its condition.
  Recorded in the roadmap's table and the proposal (§12, Appendix A).
- Checks: none (docs only).
- Follow-ups: CK1.5a, at the author's go.

## 2026-12-23: D19 changed: CK1.5 before CK1.3
- Done: the author changed D19 on 2026-12-23, after its sign-off: strictly 1D first. CK1.5 runs
  before CK1.3; CK1.3 needs CK1.5b (the comparison done, its report written), and its ℓ,
  refresh rule and CG cap are chosen from CK1.5's results; K1's gate follows CK1.3 as before;
  CK1.5c stays conditional (D23) and holds nothing. Recorded in the roadmap (D19's row,
  CK1.3's *Needs*, CK1.5, the K1 order, the status and Next lines), the proposal (§5.7: the
  order, the delay and its cost, CK1.3's replan; §10; §12; Appendix A) and the Queue.
- The delay to CK1.3: CK1.5a's C1f (about 200 lines) and probe, then CK1.5b's runs: at t s a
  batch product about 6,000 t s a Gauss–Newton arm, so about 1.7 h an arm and 7–10 h for seed
  42 at t = 1 s and N = 1,000, a fifth at N = 200, up to 3× with seeds 43–44. Mac time only.
- Reruns: none. Replanned: CK1.3 (its *Needs* and settings); if its CG cap changes from 50,
  Phase 10 T4's GN-D is a reference rather than a like-for-like arm. Outside the objective
  nothing changes (the replication's P5 continues on the VM).
- Checks: none (docs only).

## 2026-12-23: CK1.5a The timing probe and C1's periodic form
- Done: the probe (3 Gauss–Newton steps each of C0p, C0d, C1f and C4 on 1D Burgers at D20's
  setting, Flex and Metal; table in `tasks/CK1.5a.md`): t ≈ 0.96 s a batch product on Flex and
  0.135 s on Metal, C4's build 0.97 and 0.25 s a product; a 140-product G0 step about 19 s on
  Metal, so CK1.5b runs on Metal at N = 1,000 (D20's fallback not needed). C1f
  (`FourierDiagonal`, `OutputPreconditionerConfig::FourierDiagonal`): each sample's block in the
  orthonormal real Fourier basis of s periodic points, d̂ the batch's mean diagonal from q probes;
  state kind 2; `GnLiterals::periodic_points`, so Burgers' `GN_OUTPUT_PRECONDITIONER=c1` builds
  C1f (run tag `_dual_c1f`).
- Tests: the Fourier basis orthonormal at s = 16 and 7; C1f exact on a kernel diagonal in that
  basis (d̂ to 1e-5, `apply` against the dense (K + cI)⁻¹ to 1e-4); symmetric positive definite on
  random vectors; a run resumed from its state bytes takes the same next step bit for bit.
- Checks: fmt, the three clippys, `cargo test` (994 passed, 33 ignored), `cargo doc`: pass; after
  the review fixes clippy (all targets, examples), `cargo doc` and the Gauss–Newton tests again.
  Not run: datagen (no datagen code; CI runs it).
- Decisions: none (D19–D21 signed off). Interpretation: the probe also ran C1f (3 steps), which
  smoke-tests `c1` on Burgers end to end.
- Review: plan review FAIL on the plan's own text (C1f's test tolerance and sizes as written,
  the grid design, the Flex/Metal explanation; the dumps then pending), fixed in the plan, the
  dumps then identical; code quality APPROVE (findings fixed: docs, a grid of both kinds refused,
  an import; left: C1 and C1f as one preconditioner, and one probe-draw helper, in CK1.5b's line).
- Existing outputs: unchanged bit for bit: `tests/fno_bit_identity.rs`'s 8 dumps `cmp`-equal to
  8abe309's (debug, separate target folders); every existing test passing unedited.
- Follow-ups: CK1.5b on Metal at N = 1,000 (its roadmap line).

## 2026-12-27: CK1.5b The runs
- Done: the 1D Burgers stage at seed 42 on Metal: A1, C0p, C0d, C1f and C4 at D20's setting
  (`RECIPE=petscml`, G0, full batch, CG cap 100, D4a's rule; 100 steps, A1 500 epochs), runs in
  `runs/1d_burgers_ntk_preconditioners/`; `docs/preconditioning/results/CK1.5.md`. C4 and A1
  rerun 2026-12-27 under `caffeinate -i`: their first runs were slowed by the Mac sleeping (kept
  in `excluded/`). Only the primal arms reach test L² 1e-3 (A1 in 86 s, final 7.1e-4; C0p after
  42 steps in 398 s, final 2.6e-4); C4 ends at 2.2e-3, C0d 6.2e-3, C1f 6.9e-3. Cause: the dual CG
  stops on Martens' progress rule (on the dual quadratic) at a relative residual of about 0.3,
  where the iterate p(y) = −Jᵀy raises Φ's model (every rejected dual step has a positive
  predicted reduction); rejections hold λ between 1e-4 and 1e-1 while C0p's falls to 1e-8. C4 halves C0d's
  CG iterations and breaks even in seconds (587 against 554, 10 builds of 200 products); C1f takes
  more iterations than C0d. Measured costs: 0.13 s a batch product; a C4 build 28 s (0.14 s a
  column, about a product), its apply about 0.01 s an iteration; C1f's build 2.6 s, its apply not
  measurable.
- Tests: none (no code changes; C1f did not pay, so the C1/C1f merge is not done).
- Checks: docs only (Markdown links of the changed files resolved); CI's changes job skips the
  Rust checks.
- Decisions: D23's condition not met here (CK1.5c not started). The author's decisions of
  2026-12-28, as proposed: CK1.5d (the dual's progress rule off, `GN_CG_PROGRESS_TOL`, C0d and C4
  rerun at seed 42) before CK1.3, which waits on it; seeds 43–44 after CK1.5d; CK1.3's settings
  (ℓ 200, D4a's rule with T = 10 logged, CG cap 50) confirmed after CK1.5d; D23 judged again
  after CK1.5d (a change from its sign-off).
- Review: plan review, three rounds: FAIL (C4's and A1's first runs slowed by the Mac sleeping;
  a wrong build interval) → both rerun under `caffeinate -i`, the report regenerated from clean
  runs; FAIL (the report claimed C4's rerun matched its first run: it diverges, Metal not
  bit-repeatable) → stated with the spread, advisories fixed (the λ band, applies within noise,
  D23's re-judging a change for sign-off); PASS. Code quality: not run (docs only).
- Existing outputs: not touched (no code changes; runs in `runs/`, git-ignored).
- Follow-ups: CK1.5d (roadmap, proposed); CK1.3's queue line notes it.
