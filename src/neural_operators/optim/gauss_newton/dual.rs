//! The output-space Gauss–Newton step (preconditioning CK1.1; proposal §2.1, §4, §6):
//! [`cg_dual`], conjugate gradients on flattened output vectors, the
//! [`OutputPreconditioner`] it takes, and the solve behind
//! [`Solve::Dual`](super::Solve::Dual).
//!
//! By the Woodbury identity the primal system (JᵀJ + cI) p = −(Jᵀr + μθ), c = λ + μ, has the
//! solution p = −Jᵀy − (μ/c)θ with (JJᵀ + cI) y = r − (μ/c)Jθ. JJᵀ is the empirical neural
//! tangent kernel K on the batch, indexed by the residual's entries (sample, grid point),
//! where a spatial preconditioner applies. A CG iteration costs a VJP and a JVP in either
//! form; the two steps agree when CG converges and differ when it is truncated. The tests are
//! in `step/tests/dual.rs`, on the primal step's test fixtures.

use burn::{module::Module, prelude::*};

use super::{
    CgStop, OutputPreconditionerConfig, Refresh,
    cg::{CgConfig, CgResult, pcg},
    param_vec::ParamVec,
    products::LeastSquares,
    step::{
        ADJOINT_CHECK, CG_PRODUCT, Candidate, Chunks, GaussNewtonConfig, JVP, OBJECTIVE, Point,
        Preconditioner, Solve, Solved, StepOracleCalls, StepPasses, VJP, select_among,
        squared_norm,
    },
};

/// The unbalanced (forward − backward) passes of a candidate the dual step tries: its step's
/// VJP and its Φ ([`dual_oracle_calls`] divides by it).
const TRIED: usize = (VJP.0 + OBJECTIVE.0) - (VJP.1 + OBJECTIVE.1);
const _: () = assert!(TRIED == 1);

/// A preconditioner M ≈ K + cI of the output-space system, K = JJᵀ, on flattened output
/// vectors.
///
/// The optimiser sees only the flattened residual; a preconditioner that needs its layout
/// (samples and grid points, as preconditioning CK1.2's C1 and C4) carries it, so the
/// optimiser still imports no model.
pub trait OutputPreconditioner {
    /// M⁻¹ r for the system's shift c (λ + μ in a step). `r` is `[m]`, the residual's length,
    /// on the model's device without autodiff; the result is `[m]` on the same device. M must
    /// be symmetric positive definite for every c > 0, as preconditioned CG needs.
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1>;
}

/// Solves (K + `shift`·I) y = `b` by preconditioned conjugate gradients from y = 0, with
/// [`cg`](super::cg)'s stopping rules, kept iterates and Ritz values; `kernel` computes K v
/// for a symmetric positive semidefinite K, `[m]` to `[m]`, e.g. J(Jᵀv) from a
/// [`vjp`](super::vjp) and a [`jvp`](super::jvp). `precond` is applied as
/// `precond.apply(r, shift)`; `None` is M = I.
///
/// # Panics
/// If `keep_ratio` ≤ 1, or if `kernel` or `precond` returns a vector of another length.
pub fn cg_dual(
    mut kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    shift: f64,
    b: &Tensor<1>,
    precond: Option<&dyn OutputPreconditioner>,
    cfg: &CgConfig,
) -> CgResult<Tensor<1>> {
    let precondition = |r: &Tensor<1>| match precond {
        Some(m) => m.apply(r, shift),
        None => r.clone(),
    };
    pcg(
        |v: &Tensor<1>| kernel(v) + v.clone().mul_scalar(shift),
        b,
        None,
        precondition,
        cfg,
    )
}

/// The output-space solve of a step at λ = `lambda`: [`cg_dual`] on
/// (JJᵀ + cI) y = r − (μ/c)Jθ (the right-hand side's JVP only at μ ≠ 0), each kept iterate
/// mapped to its step p = −Jᵀy − (μ/c)θ (one VJP) when [`select_among`] tries it (`phi_at`
/// is Φ(θ + p)), and the judged step's m(p) − m(0) = gᵀp + ½‖J p‖² + ½μ‖p‖² from one JVP
/// (CG's quadratic is the dual's, not m's). No warm start: the previous step's y lives on the
/// previous batch's outputs.
pub(super) fn solve_dual<M: Module, P: LeastSquares<M>>(
    cfg: &GaussNewtonConfig,
    lambda: f64,
    at: &Point<'_, Chunks<'_, M, P>>,
    output: Option<&dyn OutputPreconditioner>,
    cg_cfg: &CgConfig,
    phi_at: impl Fn(&ParamVec) -> f64,
) -> Solved {
    let mu = cfg.weight_decay;
    let shift = lambda + mu;
    // shortcut: a zero right-hand side (r = (μ/c)Jθ exactly) yields no candidate, as a zero
    // gradient does in the primal, where the exact step is −(μ/c)θ; measure zero
    let rhs = if !cfg.dual_rhs_jvp() {
        at.r.clone()
    } else {
        at.r.clone() - at.jvp(at.theta).mul_scalar(mu / shift)
    };
    let solve = cg_dual(|v| at.jvp(&at.vjp(v)), shift, &rhs, output, cg_cfg);
    let step_of = |y: &Tensor<1>| at.theta.scale(-mu / shift).axpy(-1.0, &at.vjp(y));
    let choice = select_among(&solve.iterates, at.phi_before, |y| {
        let p = step_of(y);
        (phi_at(&p), p)
    });
    let outcome = choice.outcome(|it, phi, step| {
        let predicted =
            at.g.dot(&step) + 0.5 * squared_norm(&at.jvp(&step)) + 0.5 * mu * step.dot(&step);
        Candidate {
            iteration: it.iteration,
            step,
            phi,
            predicted,
        }
    });
    Solved::new(&solve, outcome)
}

impl GaussNewtonConfig {
    /// The output-space settings' rules (preconditioning CK1.2a, CK1.2b): the Hutchinson
    /// diagonal only with the primal solve, an output preconditioner only with the dual one, a
    /// refresh only with an output preconditioner, and a refresh's ratio ≥ 1 and positive
    /// period. [`GaussNewton::new`](super::GaussNewton::new) panics with the message; `TrainingConfig::validate`
    /// returns it, so an example refuses a config before it loads its data.
    ///
    /// # Errors
    /// The first rule broken, as a message.
    pub fn validate(&self) -> Result<(), String> {
        let dual = self.solve == Some(Solve::Dual);
        let rules = [
            (
                !dual || self.preconditioner == Preconditioner::None,
                "the Hutchinson diagonal preconditions the primal solve only",
            ),
            (
                self.output_preconditioner.is_none() || dual,
                "an output preconditioner needs the dual solve",
            ),
            (
                self.output_refresh.is_none() || self.output_preconditioner.is_some(),
                "an output refresh needs an output preconditioner",
            ),
            (
                match self.output_refresh {
                    Some(Refresh::Rule { ratio, max_age }) => ratio >= 1.0 && max_age > 0,
                    Some(Refresh::Every { steps }) => steps > 0,
                    None => true,
                },
                "the refresh needs a ratio >= 1 and a positive period",
            ),
        ];
        match rules.into_iter().find(|(ok, _)| !ok) {
            Some((_, message)) => Err(message.to_string()),
            None => Ok(()),
        }
    }

    /// Whether the output preconditioner is built from one batch's columns (C4), so the
    /// trainer must give every step the same batch in the same order (the author's decision of
    /// 2026-12-21, preconditioning CK1.2b).
    pub fn needs_fixed_batch(&self) -> bool {
        matches!(
            self.output_preconditioner,
            Some(OutputPreconditionerConfig::Nystrom { .. })
        )
    }

    /// Whether the output-space step takes Jθ for its right-hand side r − (μ/c)Jθ: μ ≠ 0.
    pub fn dual_rhs_jvp(&self) -> bool {
        self.weight_decay != 0.0
    }
}

/// The oracle calls of one output-space step ([`Solve::Dual`]; preconditioning CK1.2b),
/// recovered from its record as [`ObjectiveEvaluations`](super::ObjectiveEvaluations) recovers a primal step's; stateless,
/// as the dual keeps no warm start. `rhs_jvp`: the step took Jθ for its right-hand side
/// (μ ≠ 0); `construction_products`: the kernel products of its output preconditioner's build
/// ([`OutputStep`](super::OutputStep)), 0 if none.
///
/// CG's products are its iterations, one more on a [`CgStop::NegativeCurvature`] stop; each
/// candidate tried costs a VJP and a Φ, and the judged one (there is one when any was tried) a
/// J v. So the forward passes left after the gradient, Jθ, CG's and the build's products and
/// the adjoint check are tried + 2·\[tried > 0\]: the objective (Φ) evaluations are that less 2,
/// or 0 when it is 0. The gradient-like calls are the backward passes less the adjoint check's.
/// `None` for a record this rule cannot explain (forward passes below the count, or one or two
/// above it).
pub fn dual_oracle_calls(
    p: StepPasses,
    rhs_jvp: bool,
    construction_products: usize,
) -> Option<StepOracleCalls> {
    let products = p.cg_iterations + usize::from(p.cg_stop == CgStop::NegativeCurvature);
    let unbalanced = usize::from(rhs_jvp) * (JVP.0 - JVP.1)
        + (products + construction_products) * (CG_PRODUCT.0 - CG_PRODUCT.1)
        + usize::from(p.adjoint_checked) * (ADJOINT_CHECK.0 - ADJOINT_CHECK.1);
    // tried · (a VJP and a Φ: one unbalanced pass, `TRIED`) + the judged step's J p (`JVP`)
    let tried_and_judged = p
        .forward_passes
        .checked_sub(p.backward_passes)?
        .checked_sub(unbalanced)?;
    let judged = JVP.0 - JVP.1;
    let objective = match tried_and_judged {
        0 => 0,
        x if x > judged => (x - judged) / TRIED,
        _ => return None,
    };
    Some(StepOracleCalls {
        objective,
        gradient: p
            .backward_passes
            .checked_sub(usize::from(p.adjoint_checked) * ADJOINT_CHECK.1)?,
    })
}
