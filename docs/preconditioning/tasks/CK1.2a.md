# CK1.2a C1, C4 and the refresh rule in the optimiser

Started 2026-12-21 on `preconditioning/ck1-2`, the first half of CK1.2, split at its start
(roadmap: CK1.2a, CK1.2b). Proposal (`docs/design/ntk-preconditioning.md`, draft 0.3): §10
(K1); §5.1 (arms C1, C4), §5.2 (application), §5.5 (the refresh rule), §6, §9, §1.4; D3a,
D4a, D6 (C1 and C4 on the device).

## Goal

C1 and C4 built by `GaussNewton` from its own kernel products, applied as the output-space
solve's preconditioner, rebuilt by D4a's rule or a fixed T, their construction counted and
their state checkpointed; the primal step and every existing output unchanged.

## Acceptance (roadmap *Done when*, verbatim)

"each preconditioner symmetric positive definite on random vectors and equal to its dense
definition on a small kernel; D4a's rule and T on scripted CG counts; a dual step with each
counting its construction's passes; resume equal to the uninterrupted steps; constraint 1
(the dumps, every existing test unedited)."

## Read first

- Proposal §5.1–§5.2, §5.5; CK0.4's definitions, the measured ones:
  `examples/predict/ntk_study/linalg.rs` (`sine_basis_1d`, `sine_diagonal`,
  `nystrom_factor`) and `system.rs` (`Basis::low_rank`, `Basis::power`).
- `optim/gauss_newton/{step.rs, dual.rs, state.rs}` (CK1.1's `Point`, `solve_dual`,
  `OutputPreconditioner`); `optim/soap/mod.rs` (`host::symmetric_eigen`, Jacobi, f64).

## Changes

All in `optim/gauss_newton/` (no model import), plus one visibility in `optim/soap/`.

- **`output.rs` (new):**
  - `OutputPreconditionerConfig` (a Burn `Config` enum): `SineDiagonal { side, probes }` (C1)
    and `Nystrom { columns }` (C4). `Refresh`: `Rule { ratio, max_age }` (D4a; 1.5 and 50) and
    `Every { steps }` (the fixed T).
  - C1: the residual read as `[B, side, side]` (sample-major, as `GridResidual` writes it);
    S = S₁ ⊗ S₁ per sample, S₁ CK0.4's 1D basis (the s − 2 sine modes and the two end points'
    unit vectors, orthogonal and symmetric); d̂ the batch's mean diagonal of SᵀKᵢS, from
    `probes` Rademacher probes z in sine coordinates (d̂ += (Sᵀ K S z) ⊙ z, averaged over probes
    and samples, clamped ≥ 0); M⁻¹r = S₁((S₁ R S₁) / (d̂ + c))S₁ per sample, on the device.
  - C4: ℓ distinct uniform columns K eⱼ = J(Jᵀeⱼ) (ChaCha8, seeded by the config's seed and
    the build's step), W the ℓ × ℓ rows at those columns, F = C U_W diag(w^(−1/2)) (w below
    1e-12 of the largest dropped), then F = U Λ^(1/2) Qᵀ from FᵀF's eigenvectors (CK0.4's
    `Basis::low_rank`); M = UΛUᵀ + cI as CK0.4 measured it, M⁻¹r = U((Λ + c)⁻¹ − c⁻¹)Uᵀr + r/c,
    on the device. Host ℓ × ℓ eigenproblems by SOAP's Jacobi.
  - `RefreshState`: the build's step, D4a's reference count per decade of λ, and whether the
    last step asked for a rebuild. After each step: with `Rule`, the step's decade (⌊log₁₀ λ⌋)
    takes its CG count as the reference if it has none, else the step asks for a rebuild when
    its count exceeds `ratio` × the reference; with either, a rebuild is due at `max_age` (or
    `steps`) steps old. A rebuild clears the references.
- **`step.rs`:** `GaussNewtonConfig::output_preconditioner: Option<OutputPreconditionerConfig>`
  and `output_refresh: Option<Refresh>` (`None`, and every older config: no preconditioner;
  the rule at 1.5 and 50). `GaussNewton::new` refuses a preconditioner without
  `Some(Solve::Dual)`; `step_chunked_with` refuses one given as an argument when the config
  builds one. In the dual step, before CG: build when none is held or a rebuild is due, its
  products counted in the step's passes (C1: one kernel product per probe; C4: one per
  column, each a VJP and a JVP); after it, the rule takes the step's λ and CG count.
  `GaussNewton::output_step()`: the last step's age, whether it rebuilt and the
  construction's products, for CK1.2b's records. `GnStep` is unchanged, so no existing
  struct literal or run file moves.
- **`state.rs`:** `GaussNewtonState::output: Option<OutputState>` (the preconditioner and the
  rule's state), written as a trailing section only when present, so existing states' bytes
  and checkpoints are unchanged; read when bytes remain.
- **`soap/mod.rs`:** `host` and its `read`, `write`, `symmetric_eigen` visible to the crate (no
  other change).
- **`utils/bytes.rs`:** `LeReader::is_empty`, so the state reads its optional trailing section.
- **`mod.rs`**, **`CLAUDE.md`** (Layout).
- Conventions: none. Dependencies: none.

## Tests that prove it

- **SPD on random vectors**: C1 and C4 built from a known small kernel, at shifts 1e-3, 1,
  10: xᵀM⁻¹y = yᵀM⁻¹x (relative 1e-5, f32) and xᵀM⁻¹x > 0 for random x, y.
- **Equal to the dense definition** on a small kernel (B = 2, side 4, m = 32, explicit on the
  host): C1's M⁻¹ against S(diag(d̂) + cI)⁻¹Sᵀ dense, and its estimator exact for a kernel
  diagonal in the sine basis (then (SᵀKSz) ⊙ z is the diagonal for every z); C4's M⁻¹
  against (F Fᵀ + cI)⁻¹ dense, F from CK0.4's formula on the same columns, 1e-3 (the columns
  and the basis are f32 on the device, and M⁻¹ scales them by 1/c: 3.4e-4 measured at
  c = 1e-2); and C4 from columns spanning K's range equal to K, from fewer columns K̂ ≼ K.
- **The rule and T on scripted CG counts** (pure): a new decade sets its reference and does
  not trigger; above 1.5× triggers, exactly 1.5× does not; the age cap; a rebuild clears the
  references; `Every` at T.
- **A dual step counts its construction**: with C1 (p probes) and C4 (ℓ columns) on the
  tiny linear problem, the step's passes are CK1.1's rule plus (3, 1) per probe or column on a
  building step and nothing extra on the next; `output_step()` reports age and rebuild.
- **Resume**: dual steps with C4 and the rule; the state through `to_bytes`/`from_bytes` gives
  the next step equal bit for bit to the uninterrupted one.
- **Config**: an older config loads with no preconditioner; `new` refuses one with the primal
  solve.
- **Constraint 1**: `fno_bit_identity` dumps against 75ea5af; every existing test unedited.

## Checks

`/verify` (fmt, clippy default/examples/all targets, `cargo test`, `cargo doc`, the dumps
against main). Datagen and metal: not needed (no datagen or backend-specific code; CI's
datagen job runs the datagen build).

## VM runs

None (CK1.2b's Mac runs, then CK1.3 on the VM).

## Constraints and risks

- Constraint 1: everything is behind the dual solve, itself opt-in; `GaussNewtonState`'s bytes
  unchanged when no preconditioner is held; `GnStep` and the run files untouched.
- C4's construction costs ℓ batch products here (a column needs a VJP and a JVP over the whole
  batch), against the proposal's (1 + 1/B)ℓ/2 count, which assumes single-sample VJPs; the
  optimiser cannot take one without the problem's layout. Noted for CK1.3's accounting.
- C1 takes the grid side from the trainer (`side`): the optimiser sees only the flattened
  residual, sample-major `[B · side²]`.

## Pending runs

None.

## Open questions

1. C4's form. Answered 2026-12-21 (the author): keep CK0.4's form, M = K̂ + cI, as
   implemented; §5.2 corrected at K0's gate (the roadmap's K0 gate line). The question was: §5.2 writes P⁻¹ = (λ_ℓ + c)U(Λ + c)⁻¹Uᵀ +
   (I − UUᵀ) (Frangella et al.); CK0.4 measured, and D3a names, M = K̂ + cI, M⁻¹ = U(Λ + c)⁻¹Uᵀ
   + c⁻¹(I − UUᵀ). Implemented: CK0.4's; recommended: §5.2 corrected at K0's gate.
