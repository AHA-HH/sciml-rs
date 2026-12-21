# CK1.1 `cg_dual` and the step

Started 2026-12-21 on `preconditioning/ck1-1`. Roadmap: "CK1.1 `cg_dual` and the step.
`optim/gauss_newton/dual.rs` (proposal §4, §6): `cg_dual` and the output-space step behind
`GaussNewtonConfig::solve` (`Primal` by default, `Dual`), an `OutputPreconditioner` trait on
flattened output tensors, so the module still imports no model." Proposal
(`docs/design/ntk-preconditioning.md`, draft 0.3): §10 (K1); §2.1, §4, §6, §9, §1.4; D2, D9.

## Goal

The Gauss–Newton step solved in output space, (JJᵀ + cI) y = r − (μ/c)Jθ and
p = −Jᵀy − (μ/c)θ, as an opt-in of `GaussNewtonConfig`, with a preconditioner hook on
flattened output tensors, the primal step unchanged bit for bit.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "on a small FNO the dual step equals the primal step at full CG convergence, at
μ = 0 and at μ > 0; constraint 1 shown by the `fno_bit_identity` dumps and every existing
test passing unedited."

Proposal §9: "**The dual step:** on a small FNO, it equals the primal step at full CG
convergence, at μ = 0 and at μ > 0; each preconditioner is symmetric positive definite
(checked on random vectors); the construction's products are counted in `costs.json`." The
last two clauses are CK1.2's (no preconditioner is built here). "**Constraint 1:** the FNO
bit-identity dumps, the default `solve` unchanged, every existing test passing unedited."

## Read first

- Proposal §2.1 (the Woodbury form: δ = −Jᵀy − (μ/c)θ, (JJᵀ + cI) y = r − (μ/c)Jθ, c = λ + μ),
  §4 (the dual's size; one extra JVP per step at μ > 0), §5.2 (C4 applied in its own form for
  any c: why the hook takes the shift), §6, §8 risk 2 (finite-difference JVPs in the dual CG).
- `optim/gauss_newton/step.rs` (`GaussNewton::step_chunked`: the gradient, the CG solve,
  `select`, ρ, λ, the report), `cg.rs` (`cg`, `CgIterate`, `CgResult`), `products.rs`
  (`vjp_chunks`, `jvp_chunks`), `state.rs`.
- `tests/gauss_newton_common/` (the tiny FNO, 591 parameters, B = 2, s = 4, m = 32) and
  `tests/fno_bit_identity.rs` (its `gauss_newton_epoch` case).
- Burn 0.23.0-pre.2's `Config` derive (`burn-derive/src/config/analyzer_struct.rs`): the
  serde struct it generates has no `#[serde(default)]`, so a new field loads from an older
  file only if it is an `Option` (as `chunk_size`, CP4.4a).

## Changes

All in `optim/gauss_newton/` (generic over any Burn `Module`; still nothing from `models/`,
`training/` or `hmatrix/`), plus one test appended to `tests/gauss_newton_fno.rs`.

- **`cg.rs`:** the CG loop made generic over the vector (`CgVector`, a crate-private trait
  with `dot`, `axpy`, `zeros_like` and a default `norm` (√dot, as `ParamVec::norm`),
  implemented for `ParamVec` by its own methods and for `Tensor<1>`), with the preconditioner a closure; `cg` keeps its signature, its
  checks and its diagonal preconditioner and calls the generic loop with the same operations
  in the same order. `CgIterate<V = ParamVec>` and `CgResult<V = ParamVec>`: the default
  keeps every existing use.
- **`dual.rs` (new):**
  - `OutputPreconditioner`, a trait: `apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1>`,
    M⁻¹r for M ≈ K + cI on a flattened `[m]` output vector, symmetric positive definite for
    every shift c > 0. The layout ([B, s, s]) is the implementer's (CK1.2's C1, C4).
  - `cg_dual(kernel, shift, b, precond, cfg) -> CgResult<Tensor<1>>`: CG on
    (K + shift·I) y = b with `kernel` computing K v, from 0 (no warm start), preconditioned by
    `precond.apply(·, shift)` or none.
  - The output-space solve of one step: d = r − (μ/c)Jθ (one JVP, only at μ > 0), `cg_dual` on
    v ↦ J(Jᵀv) (a VJP, then a JVP: the primal's cost per iteration), each kept iterate y
    mapped to its step p = −Jᵀy − (μ/c)θ (one VJP) only when `select` tries it, and the
    judged candidate's model reduction m(p) − m(0) = gᵀp + ½‖Jp‖² + ½μ‖p‖², Jp by one JVP
    (the primal reads it from CG's quadratic, which the dual's quadratic does not give).
- **`step.rs`:**
  - `Solve { Primal, Dual }` and `GaussNewtonConfig::solve: Option<Solve>`; `None` (the
    default, and every config saved before it) is the primal solve, so old configs load
    (a new run's `training_config.json` gains `"solve": null`, as `chunk_size` added a key).
  - `GaussNewton::step_chunked_with(model, problem, chunks, output)`: the step with an
    output-space preconditioner; `step_chunked` is it with `None`. It panics if `output` is
    given and the solve is not `Dual`.
  - `step_chunked` split into the shared parts (the gradient, Φ, ρ, λ, the adjoint check, the
    report, the state) and the solve, primal or dual; the primal solve keeps today's
    operations in today's order. `select_among` is `select` over iterates of any vector
    type, each kept with what its evaluation returned beside Φ (the dual's step p(y)), so
    the judged step is never recomputed or looked up; `select` keeps its signature for the
    parameter-space iterates, so its existing tests (`select(&[], …)`, `judged()`) compile
    unedited. A solve returns an `Outcome` (`Accepted(Candidate)` or
    `Rejected(Option<Candidate>)`). `Point::jvp` and `Point::vjp` count their own passes (a
    J v (2, 0), a Jᵀu (1, 1); a CG product is one of each, (3, 1) as before).
  - `GaussNewton::new` refuses the Hutchinson diagonal with the dual solve (it preconditions
    the parameter-space system only), so no run is mislabelled.
  - The dual keeps no warm start: the previous step's y lives on the previous batch's outputs
    (the samples change under GN200), and no y reproduces a primal p outside Jᵀ's range.
    `GaussNewtonState::warm_start` is left as it is.
- **`mod.rs`:** `mod dual;`, re-exports `cg_dual`, `OutputPreconditioner`, `Solve`.
- **`CLAUDE.md`:** the Layout entry of `optim/gauss_newton/`.
- Conventions: none. Dependencies: none.

## Tests that prove it

- **The dual step equals the primal step, exact products** (`step/tests/dual.rs`, a child of the
  primal step's tests, on their fixtures): r = tanh(Wx + b) − y on a `Linear(3, 2)` (8 parameters) with an exact J v (`LeastSquares::jvp`: the forward
  of the tangent model times tanh′), so both systems are consistent to f32 rounding; at
  m = 6 < 8 and m = 12 > 8 outputs, λ = 1 and 1e-3, μ = 0 and μ = 0.1, CG at rel_tol 1e-6
  without the progress rule: both CG stops `Converged`, both accepted, the steps' difference
  within 1e-3 of the step's norm (f32 rounding times κ, which reaches 1e3 at λ = 1e-3 where K
  is singular, m = 12 > 8), ρ and Φ after within 1e-4 relative, λ's next value equal.
- **On a small FNO** (appended to `tests/gauss_newton_fno.rs`, whose binary already includes
  `gauss_newton_common`, so its helpers stay used; the tiny FNO and `RelResidual`, f32,
  finite-difference J v): one step from the same weights, primal and dual, at λ = 1 and 1e-3,
  μ = 0 and μ = 1e-2, CG at rel_tol 1e-6 without the progress rule: both CG stops
  `Converged`, both accepted, the steps' difference and Φ after within 1e-2 (relative to the
  step's norm, and to Φ), λ's next value equal. The tolerance is the finite-difference noise
  amplified by the conditioning: the tiny FNO's J v error is 1.3e-4, and the two solves meet
  it in opposite orders (J then Jᵀ, Jᵀ then J); the exact-product twin above agrees to
  rounding at the same λ, so the gap is the differences', not the formulation's.
- **`cg_dual`** (`step/tests/dual.rs`): on a symmetric matrix of known spectrum, the known solution
  of (K + c I) y = b; a Jacobi `OutputPreconditioner` reaches it too; the exact inverse
  (K + cI)⁻¹ as the preconditioner converges in one iteration; b = 0 gives `ZeroRhs`.
- **The preconditioned dual step** (`step/tests/dual.rs`): with the exact (K + cI)⁻¹ of the linear
  problem (K from the explicit Jacobian) as `OutputPreconditioner`, `step_chunked_with`
  takes one CG iteration, so it passes the step's shift c = λ + μ, and gives the
  unpreconditioned dual step's parameters within 1e-4 of the step's norm.
- **The dual's passes and chunks** (`step/tests/dual.rs`): in the exact-product cases, the passes
  equal the rule (the gradient (1, 1), Jθ (2, 0) at μ > 0, (3, 1) per CG iteration, the
  taken step's VJP (1, 1) and Φ (1, 0), its J p (2, 0)); a dual step over two chunks equals
  the whole batch's (counts equal, the step within 1e-4).
- **Config:** a `GaussNewtonConfig` JSON without `solve` loads with `None`; `Primal` and `None`
  give the same step bit for bit; `step_chunked_with` with an output preconditioner and the
  primal solve panics; `new` with the Hutchinson diagonal and the dual solve panics.
- **Constraint 1:** `cargo test --release --test fno_bit_identity -- --ignored` on `main`
  (877ba10) and on the branch, the dumps `cmp`-identical (its `gauss_newton_epoch` case runs
  the primal step through the trainer); every existing test passing unedited.

## Checks

`/verify` (fmt, clippy default/examples/all targets, `cargo test`, `cargo doc`,
`fno_bit_identity` against `main`). Datagen: no datagen code changes, and the Mac's disk was
short (13–17 GB free with four lanes), so CI's `run-tests-datagen` runs it. Metal: not needed
(no backend-specific operation; Flex only). The dumps were taken in debug on both sides (the
same profile on each; a release build of each side did not fit the disk).

## VM runs

None.

## Constraints and risks

- Constraint 1 (proposal §1.4): the default `solve` is `None`, the primal step; `cg`'s
  generic loop runs the same tensor operations in the same order; checked by the dumps.
- Proposal §8 risk 2: the dual CG on finite-difference J v; the FNO test measures how far
  the dual step is from the primal one on the tiny FNO.
- `ObjectiveEvaluations` (replication CP4.6) recovers a step's oracle calls from the primal
  step's pass rule; a dual step's record has other passes. No dual step is written to
  `gn_steps.csv` before CK1.2 (`GN_SOLVE=dual`), so CK1.2 records the solve with the step
  and gives the dual its rule (a roadmap note in CK1.2).
- A zero dual right-hand side (r = (μ/c)Jθ exactly) yields no candidate, as a zero gradient
  does in the primal; at μ > 0 the exact step there would be −(μ/c)θ. Measure zero; noted in
  the code.
- Shared files: `step.rs`, `cg.rs` and `mod.rs` are also CO6.1's (optimisers, the sharded
  step); conflicts are resolved by merging `origin/main`.

## Pending runs

None.

## Open questions

None yet.
