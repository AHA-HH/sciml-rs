//! The generic core of a matrix-free Gauss–Newton optimiser (Phase 10, T1; design §13.17).
//!
//! For a least-squares problem Φ(θ) = ½‖r(θ)‖² with Jacobian J = ∂r/∂θ, Gauss–Newton needs
//! the products J v and Jᵀu and the solve of (JᵀJ + λI) p = b, and never the Jacobian
//! itself (2.37M parameters × 4,096 outputs per sample on the Phase 5 baseline). This
//! module gives them for any Burn [`Module`](burn::module::Module):
//!
//! - [`ParamVec`], [`params`] and [`with_params`]: a model's float parameters as one
//!   vector, and back.
//! - [`LeastSquares`]: what a problem supplies, its residual and optionally an exact J v.
//! - [`vjp`] (Jᵀu, one backward), [`jvp`] (J v, exact if the problem has it, else central
//!   finite differences) and [`adjoint_error`], the runtime check of one against the other.
//! - [`cg`]: preconditioned conjugate gradients on an operator given as a closure, with
//!   the Lanczos estimates of its extreme eigenvalues; [`lanczos`] (T6), every Ritz value
//!   with full reorthogonalisation.
//! - [`GaussNewton`] (T2): one damped Gauss–Newton step on a [`LeastSquares`] problem,
//!   with ρ, Levenberg–Marquardt damping, backtracking over CG's iterates, a warm start,
//!   the [`hutchinson_diagonal`] preconditioner, the diagnostics of [`GnStep`], and its
//!   state as a [`GaussNewtonState`] for checkpoints; since optimisers CO6.1
//!   [`GaussNewton::step_sharded`], the step's products on several model replicas at once,
//!   a host thread each.
//! - [`cg_dual`] and [`OutputPreconditioner`] (preconditioning CK1.1): the same step solved
//!   in output space, (JJᵀ + cI) y = r − (μ/c)Jθ, behind [`GaussNewtonConfig::solve`]
//!   ([`Solve`]), with a preconditioner on flattened output vectors.
//!
//! The pinned Burn has first-order reverse-mode autodiff only, so J v cannot come
//! from Burn (phase README, "Facts verified"). Nothing here imports the FNO or the trainer.

mod cg;
mod dual;
mod output;
mod param_vec;
mod products;
mod state;
mod step;

pub use cg::{CgConfig, CgIterate, CgResult, CgStop, cg, lanczos};
pub use dual::{OutputPreconditioner, cg_dual, dual_oracle_calls};
pub use output::{
    FourierDiagonal, Nystrom, OutputFactors, OutputPreconditionerConfig, OutputState, OutputStep,
    Refresh, RefreshState, SineDiagonal,
};
pub use param_vec::{ParamVec, params, with_params};
#[cfg(test)]
pub(crate) use param_vec::{TINY_WEIGHT_PHASE, TINY_WEIGHT_SCALE, deterministic_weights};
pub use products::{LeastSquares, adjoint_error, default_rel_step, jvp, vjp};
pub use state::GaussNewtonState;
pub use step::{
    GaussNewton, GaussNewtonConfig, GnStep, ObjectiveEvaluations, Preconditioner, Solve,
    StepOracleCalls, StepPasses, hutchinson_diagonal,
};
