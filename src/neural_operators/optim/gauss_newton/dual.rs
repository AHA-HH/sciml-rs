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
//! in `step/tests.rs`, beside the primal step's, whose fixtures they share.

use burn::{module::Module, prelude::*};

use super::{
    cg::{CgConfig, CgResult, pcg},
    param_vec::ParamVec,
    products::LeastSquares,
    step::{Candidate, GaussNewtonConfig, Point, Solved, select_among, squared_norm},
};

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
/// (JJᵀ + cI) y = r − (μ/c)Jθ (the right-hand side's JVP only at μ > 0), each kept iterate
/// mapped to its step p = −Jᵀy − (μ/c)θ (one VJP) when [`select_among`] tries it (`phi_at`
/// is Φ(θ + p)), and the judged step's m(p) − m(0) = gᵀp + ½‖J p‖² + ½μ‖p‖² from one JVP
/// (CG's quadratic is the dual's, not m's). No warm start: the previous step's y lives on the
/// previous batch's outputs.
pub(super) fn solve_dual<M: Module, P: LeastSquares<M>>(
    cfg: &GaussNewtonConfig,
    lambda: f64,
    at: &Point<'_, M, P>,
    output: Option<&dyn OutputPreconditioner>,
    cg_cfg: &CgConfig,
    phi_at: impl Fn(&ParamVec) -> f64,
) -> Solved {
    let mu = cfg.weight_decay;
    let shift = lambda + mu;
    // shortcut: a zero right-hand side (r = (μ/c)Jθ exactly) yields no candidate, as a zero
    // gradient does in the primal, where the exact step is −(μ/c)θ; measure zero
    let rhs = if mu == 0.0 {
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
