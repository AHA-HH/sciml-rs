//! [`GaussNewton`]: one damped (Levenberg–Marquardt) Gauss–Newton step on any
//! [`LeastSquares`] problem, with the diagnostics of [`GnStep`] (Phase 10 T2; design
//! §13.17; Martens 2010 for the CG stopping, warm start and backtracking).

use std::cell::Cell;

use burn::{config::Config, module::Module, prelude::*, tensor::TensorData};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

use super::{
    cg::{CgConfig, CgIterate, CgResult, CgStop, cg},
    dual::{OutputPreconditioner, solve_dual},
    output::{OutputPreconditionerConfig, OutputState, OutputStep, Refresh},
    param_vec::{ParamVec, params, replace, with_params},
    products::{
        LeastSquares, adjoint_error_chunks, concat, jvp_chunks, residual_and_gradient_chunks,
        vjp_chunks,
    },
    state::GaussNewtonState,
};
// the tests' (`use super::*`), from before the chunked forms
#[cfg(test)]
use super::products::{jvp, vjp};

/// The preconditioner of the CG solve.
#[derive(Config, Debug, PartialEq)]
pub enum Preconditioner {
    /// None: M = I.
    None,
    /// diag(G) estimated by [`hutchinson_diagonal`] with `probes` Rademacher probes (one
    /// VJP each), applied as M = (diag(G) + λ + μ)^`GaussNewtonConfig::precond_exponent`.
    HutchinsonDiagonal {
        /// Probes per estimate.
        probes: usize,
    },
}

/// Where a step's linear system is solved (preconditioning CK1.1; proposal §2.1, §4, D2).
#[derive(Config, Debug, PartialEq)]
pub enum Solve {
    /// In parameter space: (G + cI) p = −g by [`cg`], c = λ + μ.
    Primal,
    /// In output space: (JJᵀ + cI) y = r − (μ/c)Jθ by [`cg_dual`](super::cg_dual), then
    /// p = −Jᵀy − (μ/c)θ, the primal step at full convergence (Woodbury); preconditioned by
    /// the [`OutputPreconditioner`] given to [`GaussNewton::step_chunked_with`].
    Dual,
}

/// Settings of [`GaussNewton`], saved with a run.
#[derive(Config, Debug)]
pub struct GaussNewtonConfig {
    /// The most CG iterations per step.
    #[config(default = 50)]
    pub cg_max_iters: usize,
    /// CG's relative-residual tolerance.
    #[config(default = 1e-4)]
    pub cg_rel_tol: f64,
    /// Martens' relative-progress tolerance of CG (`CgConfig::progress_tol`); 0 disables.
    #[config(default = 5e-4)]
    pub cg_progress_tol: f64,
    /// The damping λ of the first step.
    #[config(default = 1.0)]
    pub lambda_init: f64,
    /// The smallest λ.
    #[config(default = 1e-8)]
    pub lambda_min: f64,
    /// The largest λ.
    #[config(default = 1e8)]
    pub lambda_max: f64,
    /// λ is multiplied by this when ρ < `rho_low`, or when the step is rejected.
    #[config(default = 1.5)]
    pub lambda_raise: f64,
    /// λ is multiplied by this when ρ > `rho_high`.
    #[config(default = 0.6666666666666666)]
    pub lambda_lower: f64,
    /// Below this ρ, λ is raised.
    #[config(default = 0.25)]
    pub rho_low: f64,
    /// Above this ρ, λ is lowered.
    #[config(default = 0.75)]
    pub rho_high: f64,
    /// Weight decay μ as a Tikhonov term: Φ gains ½μ‖θ‖² and the solve μI (G5).
    #[config(default = 1e-4)]
    pub weight_decay: f64,
    /// The next step's CG starts from this times the previous CG solution.
    #[config(default = 0.95)]
    pub warm_start_decay: f64,
    /// The relative step h of the finite-difference J v ([`jvp`](super::jvp)); `None` takes
    /// [`default_rel_step`](super::default_rel_step) for the parameters' dtype.
    pub jvp_rel_step: Option<f64>,
    /// The CG preconditioner.
    #[config(default = "Preconditioner::None")]
    pub preconditioner: Preconditioner,
    /// The exponent of the diagonal preconditioner (Martens' 0.75).
    #[config(default = 0.75)]
    pub precond_exponent: f64,
    /// The diagonal preconditioner is re-estimated every this many steps (≥ 1).
    #[config(default = 10)]
    pub precond_every: usize,
    /// [`adjoint_error`](super::adjoint_error) is computed every this many steps; 0 never.
    #[config(default = 0)]
    pub adjoint_check_every: usize,
    /// Seed of the Hutchinson probes; probe draws depend on (seed, step) only.
    #[config(default = 0)]
    pub seed: u64,
    /// Samples per chunk (replication CP4.4a, D7): the trainer splits each step's batch into
    /// chunks of this many samples and takes [`GaussNewton::step_chunked`], so one chunk's
    /// graph is held at a time; `None` (the default, and every config saved before it) takes
    /// the batch whole. The optimiser itself takes whatever chunks it is given.
    pub chunk_size: Option<usize>,
    /// Where the step's system is solved (preconditioning CK1.1): `None` (the default, and
    /// every config saved before it) and `Some(Solve::Primal)` in parameter space,
    /// `Some(Solve::Dual)` in output space.
    pub solve: Option<Solve>,
    /// The output-space preconditioner the optimiser builds from its own kernel products and
    /// keeps (preconditioning CK1.2a; the dual solve only): `None` (the default, and every
    /// config saved before it) builds none.
    pub output_preconditioner: Option<OutputPreconditionerConfig>,
    /// When that preconditioner is rebuilt: `None` (the default) is [`Refresh::D4A`].
    pub output_refresh: Option<Refresh>,
}

/// What one [`GaussNewton::step`] did. Φ(θ) = ½‖r(θ)‖² + ½μ‖θ‖², always on the step's
/// batch.
#[derive(Clone, Debug, PartialEq)]
pub struct GnStep {
    /// The step's number, from 0.
    pub step: u64,
    /// Φ at the incoming parameters.
    pub phi_before: f64,
    /// Φ at the outgoing parameters (`phi_before` if the step was rejected).
    pub phi_after: f64,
    /// ‖g‖, g = Jᵀr + μθ.
    pub grad_norm: f64,
    /// ‖p‖ of the judged candidate (the accepted one, else CG's final iterate; 0 if CG
    /// produced none).
    pub step_norm: f64,
    /// m(p) − m(0) of the judged candidate, m the quadratic model of Φ without the damping.
    pub predicted_reduction: f64,
    /// Φ(θ + p) − Φ(θ) of the judged candidate.
    pub actual_reduction: f64,
    /// actual / predicted reduction of the judged candidate (NaN if CG produced none).
    pub rho: f64,
    /// The damping λ this step used.
    pub lambda: f64,
    /// The damping the next step will use.
    pub lambda_next: f64,
    /// Whether the parameters moved.
    pub accepted: bool,
    /// The CG iteration of the accepted iterate.
    pub accepted_iteration: Option<usize>,
    /// CG iterations taken.
    pub cg_iterations: usize,
    /// CG's final relative (recurrence) residual.
    pub cg_rel_residual: f64,
    /// Why CG stopped.
    pub cg_stop: CgStop,
    /// The extreme Ritz values (θ_min, θ_max) of the (preconditioned) damped curvature
    /// G + cI, or of K + cI in the output-space solve.
    pub ritz: Option<(f64, f64)>,
    /// [`adjoint_error`](super::adjoint_error) with u = r and v = g, on the steps it is checked.
    pub adjoint_error: Option<f64>,
    /// Forward passes this step, counting each J v as two (finite differences; a problem
    /// with an exact J v is over-counted).
    pub forward_passes: usize,
    /// Backward passes this step.
    pub backward_passes: usize,
}

/// A damped Gauss–Newton optimiser over the parameters of any [`Module`].
///
/// Each [`step`](Self::step) solves (G + (λ + μ)I) p = −g by [`cg`], with G v = Jᵀ(J v)
/// and g = Jᵀr + μθ, judges the step by ρ on the same batch, backtracks over CG's iterates,
/// and adapts λ from ρ (Levenberg–Marquardt). λ is the only step control: there is no
/// learning rate. With [`Solve::Dual`] the same step is solved in output space.
#[derive(Clone, Debug)]
pub struct GaussNewton {
    /// Boxed (preconditioning CK1.2a): inline, its output-preconditioner fields made the
    /// trainer's `SecondOrder` enum lopsided.
    config: Box<GaussNewtonConfig>,
    state: GaussNewtonState,
    /// What the last step did with the output-space preconditioner ([`output_step`]).
    ///
    /// [`output_step`]: GaussNewton::output_step
    output_step: Option<OutputStep>,
}

/// (forward, backward) passes of the residual and gradient, once per step.
const GRADIENT: (usize, usize) = (1, 1);
/// (forward, backward) passes of one Hutchinson probe (one VJP).
const PROBE: (usize, usize) = (1, 1);
/// (forward, backward) passes of one finite-difference J v: two forwards.
const JVP: (usize, usize) = (2, 0);
/// (forward, backward) passes of one Jᵀu.
const VJP: (usize, usize) = (1, 1);
/// (forward, backward) passes of one CG product G v + (λ + μ) v: a J v and a VJP; the
/// output-space product K v + (λ + μ) v costs the same.
const CG_PRODUCT: (usize, usize) = (JVP.0 + VJP.0, JVP.1 + VJP.1);
/// (forward, backward) passes of one Φ evaluation (the ρ check, a backtracking trial).
const OBJECTIVE: (usize, usize) = (1, 0);
/// (forward, backward) passes of the adjoint check: a J v and a VJP.
const ADJOINT_CHECK: (usize, usize) = (3, 1);

// what `ObjectiveEvaluations` relies on: the gradient and the probes cancel in forward −
// backward, and an objective evaluation is the one pass kind without a backward
const _: () =
    assert!(GRADIENT.0 == GRADIENT.1 && PROBE.0 == PROBE.1 && OBJECTIVE.0 == 1 && OBJECTIVE.1 == 0);
// and every other pass kind the primal step records costs one backward pass, so the backward
// passes count the gradient-like oracle calls and the adjoint check (replication CP4.6, P2's
// gate F1); a lone J v (`JVP`) appears only in the output-space step, outside this rule
const _: () = assert!(GRADIENT.1 == 1 && PROBE.1 == 1 && CG_PRODUCT.1 == 1 && ADJOINT_CHECK.1 == 1);

/// What a step's record says about its passes: the inputs of [`ObjectiveEvaluations`]
/// (replication CP2.6), from a [`GnStep`] or a `gn_steps.csv` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepPasses {
    /// [`GnStep::forward_passes`].
    pub forward_passes: usize,
    /// [`GnStep::backward_passes`].
    pub backward_passes: usize,
    /// [`GnStep::cg_iterations`].
    pub cg_iterations: usize,
    /// [`GnStep::cg_stop`].
    pub cg_stop: CgStop,
    /// The step ran the adjoint check ([`GnStep::adjoint_error`] is recorded).
    pub adjoint_checked: bool,
}

impl From<&GnStep> for StepPasses {
    fn from(s: &GnStep) -> Self {
        StepPasses {
            forward_passes: s.forward_passes,
            backward_passes: s.backward_passes,
            cg_iterations: s.cg_iterations,
            cg_stop: s.cg_stop,
            adjoint_checked: s.adjoint_error.is_some(),
        }
    }
}

/// A step's oracle calls by kind, before PETScML's weights (replication CP4.6): what
/// [`ObjectiveEvaluations::next`] recovers from a step's record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepOracleCalls {
    /// Objective (Φ) evaluations: the ρ check and the backtracking trials.
    pub objective: usize,
    /// Gradient-like calls, one backward pass each: the gradient, the Hutchinson probes and
    /// CG's products G v (the adjoint check is a diagnostic, not counted).
    pub gradient: usize,
}

/// The oracle calls of each step of a run ([`StepOracleCalls`]), recovered from what the
/// steps record (replication CP2.4a, moved beside the step in CP2.6, the gradient-like calls
/// added in CP4.6), for the primal solve ([`Solve::Dual`]'s steps count other passes). The
/// gradient-like calls are the backward passes less the adjoint check's. The objective (Φ)
/// evaluations (the ρ check and backtracking trials) are the forward passes left after the
/// gradient, the Hutchinson probes, CG's products and the adjoint check. CG's products are
/// its iterations, one more for a warm
/// start's residual r₀ = b − A x₀ (none when CG returns at once on [`CgStop::ZeroRhs`]),
/// and one more on a [`CgStop::NegativeCurvature`] stop (its last product is not an
/// iteration). It follows the optimiser's warm start as [`GaussNewton::step`] keeps it: none
/// at step 0 (a fresh optimiser), then held from the first step that stops other than on
/// [`CgStop::ZeroRhs`].
#[derive(Clone, Debug, Default)]
pub struct ObjectiveEvaluations {
    warm: bool,
}

impl ObjectiveEvaluations {
    /// The oracle calls of step `step` (its [`GnStep::step`]), the run's steps taken in
    /// order: its objective evaluations, and its backward passes less the adjoint check's as
    /// the gradient-like calls; `None` if its forward passes are fewer than its other passes
    /// need, or its backward passes fewer than the adjoint check's (a record this rule cannot
    /// explain).
    pub fn next(&mut self, step: u64, p: StepPasses) -> Option<StepOracleCalls> {
        if step == 0 {
            self.warm = false;
        }
        let products = p.cg_iterations
            + usize::from(self.warm && p.cg_stop != CgStop::ZeroRhs)
            + usize::from(p.cg_stop == CgStop::NegativeCurvature);
        let unbalanced = products * (CG_PRODUCT.0 - CG_PRODUCT.1)
            + usize::from(p.adjoint_checked) * (ADJOINT_CHECK.0 - ADJOINT_CHECK.1);
        // `step` keeps its warm start through a ZeroRhs step
        self.warm |= p.cg_stop != CgStop::ZeroRhs;
        Some(StepOracleCalls {
            objective: p
                .forward_passes
                .checked_sub(p.backward_passes)?
                .checked_sub(unbalanced)?,
            gradient: p
                .backward_passes
                .checked_sub(usize::from(p.adjoint_checked) * ADJOINT_CHECK.1)?,
        })
    }
}

/// The oracle calls of one output-space step ([`Solve::Dual`]; preconditioning CK1.2b),
/// recovered from its record as [`ObjectiveEvaluations`] recovers a primal step's; stateless,
/// as the dual keeps no warm start. `rhs_jvp`: the step took Jθ for its right-hand side
/// (μ > 0); `construction_products`: the kernel products of its output preconditioner's build
/// ([`OutputStep`](super::OutputStep)), 0 if none.
///
/// CG's products are its iterations, one more on a [`CgStop::NegativeCurvature`] stop; each
/// candidate tried costs a VJP and a Φ, and the judged one (there is one when any was tried) a
/// J v. So the forward passes left after the gradient, Jθ, CG's and the build's products and
/// the adjoint check are tried + 2·[tried > 0]: the objective (Φ) evaluations are that less 2,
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
    // a tried candidate: its VJP (1, 1) and Φ (1, 0); the judged one's J p (2, 0)
    let tried_and_judged = p
        .forward_passes
        .checked_sub(p.backward_passes)?
        .checked_sub(unbalanced)?;
    let judged = JVP.0 - JVP.1;
    let objective = match tried_and_judged {
        0 => 0,
        x if x > judged => x - judged,
        _ => return None,
    };
    Some(StepOracleCalls {
        objective,
        gradient: p
            .backward_passes
            .checked_sub(usize::from(p.adjoint_checked) * ADJOINT_CHECK.1)?,
    })
}

#[cfg(test)]
thread_local! {
    /// Φ evaluations in the step's `phi_at` on this thread, for the tests of
    /// [`ObjectiveEvaluations`].
    static OBJECTIVES: Cell<usize> = const { Cell::new(0) };
}

/// Counts forward and backward passes inside a step.
#[derive(Default)]
pub(super) struct Passes {
    forward: Cell<usize>,
    backward: Cell<usize>,
}

impl Passes {
    /// Adds `times` passes of the kind costing `(forward, backward)`.
    pub(super) fn add(&self, (forward, backward): (usize, usize), times: usize) {
        self.forward.set(self.forward.get() + times * forward);
        self.backward.set(self.backward.get() + times * backward);
    }
}

/// Which of CG's kept iterates a step takes ([`select`]), each with `S`, what the
/// evaluation gave beside Φ ([`select_among`]: the output-space solve's step p(y)).
#[derive(Debug)]
pub(super) enum Selection<'a, V = ParamVec, S = ()> {
    /// This iterate lowers Φ to `phi`.
    Accepted {
        it: &'a CgIterate<V>,
        phi: f64,
        step: S,
    },
    /// No iterate lowers Φ. `last` is CG's final iterate and Φ there, judged for ρ; `None`
    /// when CG produced no candidate.
    Rejected {
        last: Option<(&'a CgIterate<V>, f64, S)>,
    },
}

impl<'a, V, S> Selection<'a, V, S> {
    /// The candidate ρ judges: the accepted iterate, else CG's final one (the tests' view;
    /// the step takes [`outcome`](Self::outcome)).
    #[cfg(test)]
    pub(super) fn judged(&self) -> Option<(&'a CgIterate<V>, f64)> {
        match self {
            Selection::Accepted { it, phi, .. } => Some((*it, *phi)),
            Selection::Rejected { last } => last.as_ref().map(|(it, phi, _)| (*it, *phi)),
        }
    }

    /// The step's [`Outcome`], the judged iterate made a [`Candidate`] by `candidate` from
    /// the iterate, Φ at its step and its `S`.
    pub(super) fn outcome(
        self,
        candidate: impl FnOnce(&'a CgIterate<V>, f64, S) -> Candidate,
    ) -> Outcome {
        match self {
            Selection::Accepted { it, phi, step } => Outcome::Accepted(candidate(it, phi, step)),
            Selection::Rejected { last } => {
                Outcome::Rejected(last.map(|(it, phi, step)| candidate(it, phi, step)))
            }
        }
    }
}

/// The step's candidate among `iterates` (in CG's order): the last if it lowers Φ below
/// `phi_before`, else the latest earlier one that does, else none. `phi_at` evaluates Φ
/// at θ + p; it is called only as far back as needed, the last iterate first.
// not generic: its tests call it on `&[]`, whose vector type nothing else would fix
fn select<'a>(
    iterates: &'a [CgIterate],
    phi_before: f64,
    mut phi_at: impl FnMut(&ParamVec) -> f64,
) -> Selection<'a> {
    select_among(iterates, phi_before, |p| (phi_at(p), ()))
}

/// [`select`] over iterates of any vector type: `eval` gives Φ at the iterate's step and a
/// value kept with it in the [`Selection`] (the output-space solve's iterates are y, and
/// `eval` returns their step p(y), so the judged step is not recomputed).
pub(super) fn select_among<'a, V, S>(
    iterates: &'a [CgIterate<V>],
    phi_before: f64,
    mut eval: impl FnMut(&V) -> (f64, S),
) -> Selection<'a, V, S> {
    let mut last = None;
    for it in iterates.iter().rev() {
        let (phi, step) = eval(&it.x);
        if phi < phi_before {
            return Selection::Accepted { it, phi, step };
        }
        last.get_or_insert((it, phi, step));
    }
    Selection::Rejected { last }
}

/// The damping after a step that used `lambda`: raised (× `lambda_raise`) if the step was
/// rejected or ρ is NaN or below `rho_low`, lowered (× `lambda_lower`) if ρ is above
/// `rho_high`, else kept; then clamped to [`lambda_min`, `lambda_max`].
fn next_lambda(cfg: &GaussNewtonConfig, lambda: f64, accepted: bool, rho: f64) -> f64 {
    let factor = if !accepted || rho.is_nan() || rho < cfg.rho_low {
        cfg.lambda_raise
    } else if rho > cfg.rho_high {
        cfg.lambda_lower
    } else {
        1.0
    };
    (lambda * factor).clamp(cfg.lambda_min, cfg.lambda_max)
}

/// The point a step solves at, which the primal and the output-space solve share.
pub(super) struct Point<'a, M: Module, P: LeastSquares<M>> {
    pub(super) problem: &'a P,
    /// The model at θ.
    pub(super) model: &'a M,
    /// The step's batch, in chunks.
    pub(super) chunks: &'a [P::Batch],
    pub(super) theta: &'a ParamVec,
    /// r(θ), `[m]`.
    pub(super) r: &'a Tensor<1>,
    /// g = Jᵀr + μθ.
    pub(super) g: &'a ParamVec,
    /// Φ(θ).
    pub(super) phi_before: f64,
    /// [`GaussNewtonConfig::jvp_rel_step`].
    pub(super) rel_step: Option<f64>,
    pub(super) passes: &'a Passes,
}

impl<M: Module, P: LeastSquares<M>> Point<'_, M, P> {
    /// J v over the step's chunks, `[m]`, counted as a J v.
    pub(super) fn jvp(&self, v: &ParamVec) -> Tensor<1> {
        self.passes.add(JVP, 1);
        jvp_chunks(self.problem, self.model, self.chunks, v, self.rel_step)
    }

    /// Jᵀu over the step's chunks, counted as a VJP.
    pub(super) fn vjp(&self, u: &Tensor<1>) -> ParamVec {
        self.passes.add(VJP, 1);
        vjp_chunks(self.problem, self.model, self.chunks, u)
    }
}

/// A solve's candidate step, the one ρ judges.
pub(super) struct Candidate {
    /// The CG iteration it comes from.
    pub(super) iteration: usize,
    /// The step p.
    pub(super) step: ParamVec,
    /// Φ(θ + p).
    pub(super) phi: f64,
    /// m(p) − m(0), m the quadratic model of Φ without the damping.
    pub(super) predicted: f64,
}

/// Which step a solve takes, if any ([`Selection::outcome`]).
pub(super) enum Outcome {
    /// This candidate lowers Φ and is taken.
    Accepted(Candidate),
    /// None lowers Φ: CG's final iterate, judged for ρ; `None` when CG produced none.
    Rejected(Option<Candidate>),
}

impl Outcome {
    /// The candidate ρ judges.
    fn judged(&self) -> Option<&Candidate> {
        match self {
            Outcome::Accepted(c) => Some(c),
            Outcome::Rejected(c) => c.as_ref(),
        }
    }
}

/// What a solve, primal or output-space, gives the rest of the step.
pub(super) struct Solved {
    outcome: Outcome,
    iterations: usize,
    rel_residual: f64,
    stop: CgStop,
    ritz: Option<(f64, f64)>,
}

impl Solved {
    /// CG's result `solve` and the `outcome` of the selection among its iterates.
    pub(super) fn new<V>(solve: &CgResult<V>, outcome: Outcome) -> Self {
        Solved {
            outcome,
            iterations: solve.iterations,
            rel_residual: solve.rel_residual,
            stop: solve.stop,
            ritz: solve.ritz,
        }
    }
}

impl GaussNewton {
    /// A fresh optimiser: λ = `lambda_init`, step 0, no warm start.
    ///
    /// # Panics
    /// If λ's bounds or factors are inconsistent, `precond_every` is 0, `chunk_size` is
    /// `Some(0)`, the Hutchinson diagonal is asked for with the output-space solve (it
    /// preconditions the parameter-space system only), an output preconditioner without it, an
    /// output refresh without an output preconditioner, or a refresh with a ratio below 1 (or
    /// NaN) or a period of 0.
    pub fn new(config: GaussNewtonConfig) -> Self {
        assert!(
            0.0 < config.lambda_min
                && config.lambda_min <= config.lambda_init
                && config.lambda_init <= config.lambda_max,
            "GaussNewton: need 0 < lambda_min <= lambda_init <= lambda_max"
        );
        assert!(
            config.lambda_raise > 1.0 && 0.0 < config.lambda_lower && config.lambda_lower < 1.0,
            "GaussNewton: need lambda_raise > 1 and 0 < lambda_lower < 1"
        );
        assert!(
            config.precond_every >= 1,
            "GaussNewton: precond_every must be >= 1"
        );
        assert!(
            config.chunk_size != Some(0),
            "GaussNewton: chunk_size must be positive"
        );
        assert!(
            config.solve != Some(Solve::Dual) || config.preconditioner == Preconditioner::None,
            "GaussNewton: the Hutchinson diagonal preconditions the primal solve only"
        );
        assert!(
            config.output_preconditioner.is_none() || config.solve == Some(Solve::Dual),
            "GaussNewton: an output preconditioner needs the dual solve"
        );
        assert!(
            config.output_refresh.is_none() || config.output_preconditioner.is_some(),
            "GaussNewton: an output refresh needs an output preconditioner"
        );
        assert!(
            match config.output_refresh {
                Some(Refresh::Rule { ratio, max_age }) => ratio >= 1.0 && max_age > 0,
                Some(Refresh::Every { steps }) => steps > 0,
                None => true,
            },
            "GaussNewton: the refresh needs a ratio >= 1 and a positive period"
        );
        let state = GaussNewtonState {
            lambda: config.lambda_init,
            step: 0,
            warm_start: None,
            diagonal: None,
            output: None,
        };
        Self {
            config: Box::new(config),
            state,
            output_step: None,
        }
    }

    /// An optimiser resumed from `state`, as [`state`](Self::state) gave it: the next step
    /// equals the one the saved optimiser would have taken.
    ///
    /// # Panics
    /// As [`new`](Self::new); if the state's λ is not finite or lies outside the config's
    /// bounds, its diagonal or output preconditioner is dated after its step count, or it holds
    /// an output preconditioner the config does not build (none, or another kind or grid). A
    /// state from another model panics at the next [`step`](Self::step).
    pub fn from_state(config: GaussNewtonConfig, state: GaussNewtonState) -> Self {
        assert!(
            state.lambda.is_finite()
                && (config.lambda_min..=config.lambda_max).contains(&state.lambda),
            "GaussNewton::from_state: lambda {} is not finite or outside the config's bounds",
            state.lambda
        );
        assert!(
            state
                .diagonal
                .as_ref()
                .is_none_or(|(at, _)| *at <= state.step),
            "GaussNewton::from_state: the diagonal is dated after the step count"
        );
        assert!(
            state
                .output
                .as_ref()
                .is_none_or(|o| o.refresh.built_at <= state.step),
            "GaussNewton::from_state: the output preconditioner is dated after the step count"
        );
        assert!(
            match (&config.output_preconditioner, &state.output) {
                (None, held) => held.is_none(),
                (Some(kind), held) => held.as_ref().is_none_or(|o| kind.matches(&o.factors)),
            },
            "GaussNewton::from_state: the state's output preconditioner is not the config's"
        );
        Self {
            state,
            ..Self::new(config)
        }
    }

    /// The settings.
    pub fn config(&self) -> &GaussNewtonConfig {
        &self.config
    }

    /// The state to checkpoint (λ, the step count, the warm start, the diagonal estimate);
    /// [`from_state`](Self::from_state) resumes from it.
    pub fn state(&self) -> &GaussNewtonState {
        &self.state
    }

    /// The damping the next step will use.
    pub fn lambda(&self) -> f64 {
        self.state.lambda
    }

    /// Steps taken (accepted or not).
    pub fn steps(&self) -> u64 {
        self.state.step
    }

    /// What the last step did with the output-space preconditioner the config builds (its
    /// age, whether it was built, the construction's kernel products); `None` before the first
    /// step and for a config that builds none (preconditioning CK1.2a).
    pub fn output_step(&self) -> Option<OutputStep> {
        self.output_step
    }

    /// One Gauss–Newton step on `batch`. Returns the model (with new parameters if the step
    /// was accepted, else `model` itself, bit for bit) and the step's diagnostics.
    ///
    /// The candidates are CG's kept iterates. The last is tried first; if it does not lower
    /// Φ, earlier iterates are tried from the last backwards and the first that lowers Φ
    /// is taken. If none does, the step is rejected.
    ///
    /// ρ is that of the taken candidate (or of CG's final iterate, when rejected). λ is
    /// lowered if ρ > `rho_high`, raised if ρ < `rho_low` or the step is rejected, and
    /// clamped to its bounds.
    ///
    /// Two departures from Martens (2010), who keeps stepping back while an earlier
    /// iterate is better still and takes ρ from CG's final iterate: here the last iterate
    /// is kept whenever it lowers Φ (one forward when it does), and ρ judges the step
    /// actually taken. Martens' rules are recorded as an optional item for later
    /// (`docs/poisson2d/optional/README.md`).
    ///
    /// `model` must be on an autodiff device with parameters that require gradients.
    ///
    /// # Panics
    /// If the residual is not tracked ([`vjp`](super::vjp)), or if the model's parameters no longer
    /// match the warm start's or the diagonal's.
    pub fn step<M: Module, P: LeastSquares<M>>(
        &mut self,
        model: M,
        problem: &P,
        batch: &P::Batch,
    ) -> (M, GnStep) {
        self.step_chunked(model, problem, std::slice::from_ref(batch))
    }

    /// [`step`](Self::step) on the batch given as `chunks`, in order (replication CP4.4a,
    /// D7): the residual is the chunks' residuals concatenated, and every Jacobian product
    /// and Φ evaluation goes chunk by chunk, so one chunk's graph is held at a time. The
    /// step is the whole batch's up to floating-point summation order; the passes count the
    /// whole batch's (a pass over every chunk is one pass). One chunk is [`step`](Self::step).
    ///
    /// The chunks' residuals must be weighted for the whole batch (`problem` knows its size).
    ///
    /// # Panics
    /// If `chunks` is empty, or as [`step`](Self::step).
    pub fn step_chunked<M: Module, P: LeastSquares<M>>(
        &mut self,
        model: M,
        problem: &P,
        chunks: &[P::Batch],
    ) -> (M, GnStep) {
        self.step_chunked_with(model, problem, chunks, None)
    }

    /// [`step_chunked`](Self::step_chunked) with `output`, the preconditioner of the
    /// output-space solve ([`Solve::Dual`], preconditioning CK1.1; `None` is M = I). The dual
    /// step's candidates are CG's kept iterates y mapped to p = −Jᵀy − (μ/c)θ (one VJP each,
    /// only those tried), judged by ρ as the primal's; its CG starts from 0, and the state's
    /// warm start is left as it is. Extra passes: a JVP for Jθ at μ > 0 and one for the
    /// judged step's J p.
    ///
    /// With `output_preconditioner` set (CK1.2a) the optimiser builds its own preconditioner
    /// from the step's kernel products, before CG, when it holds none or one is due by
    /// `output_refresh`; the build's products (a VJP and a JVP each) are counted in the step's
    /// passes, and after CG the rule takes the step's λ and CG count.
    ///
    /// # Panics
    /// If `output` is given and the config's `solve` is not `Some(Solve::Dual)` or the config
    /// builds its own preconditioner, or as [`step_chunked`](Self::step_chunked).
    pub fn step_chunked_with<M: Module, P: LeastSquares<M>>(
        &mut self,
        model: M,
        problem: &P,
        chunks: &[P::Batch],
        output: Option<&dyn OutputPreconditioner>,
    ) -> (M, GnStep) {
        assert!(!chunks.is_empty(), "GaussNewton::step_chunked: no chunks");
        let dual = match self.config.solve {
            None | Some(Solve::Primal) => false,
            Some(Solve::Dual) => true,
        };
        assert!(
            dual || output.is_none(),
            "GaussNewton::step_chunked_with: an output preconditioner needs the dual solve"
        );
        assert!(
            output.is_none() || self.config.output_preconditioner.is_none(),
            "GaussNewton::step_chunked_with: the config builds its own output preconditioner"
        );
        self.output_step = None;
        let passes = Passes::default();
        let (mu, lambda) = (self.config.weight_decay, self.state.lambda);
        let theta = params(&model);

        let (r, jtr) = residual_and_gradient_chunks(problem, &model, chunks);
        passes.add(GRADIENT, 1);
        let phi_before = 0.5 * squared_norm(&r) + 0.5 * mu * theta.dot(&theta);
        let g = jtr.axpy(mu, &theta);

        let cg_cfg = CgConfig {
            max_iters: self.config.cg_max_iters,
            rel_tol: self.config.cg_rel_tol,
            progress_tol: self.config.cg_progress_tol,
            ..CgConfig::default()
        };
        // Φ at θ + p, from one forward with parameters that carry no autodiff.
        let phi_at = |p: &ParamVec| {
            let shifted = theta.axpy(1.0, p);
            let at = replace(model.clone(), &shifted, false);
            let r = concat(
                chunks
                    .iter()
                    .map(|c| problem.residual(&at, c).inner())
                    .collect(),
            );
            passes.add(OBJECTIVE, 1);
            #[cfg(test)]
            OBJECTIVES.with(|c| c.set(c.get() + 1));
            0.5 * squared_norm(&r) + 0.5 * mu * shifted.dot(&shifted)
        };
        let at = Point {
            problem,
            model: &model,
            chunks,
            theta: &theta,
            r: &r,
            g: &g,
            phi_before,
            rel_step: self.config.jvp_rel_step,
            passes: &passes,
        };
        let solved = if dual {
            if let Some(kind) = &self.config.output_preconditioner {
                let (step, refresh) = (self.state.step, self.refresh());
                let seed = self.config.seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let kernel = |v: &Tensor<1>| at.jvp(&at.vjp(v));
                let held = &mut self.state.output;
                let report = OutputState::prepare(held, kind, &refresh, step, seed, at.r, kernel);
                self.output_step = Some(report);
            }
            // the held one only when the config builds it (`from_state` refuses a held one it
            // does not), and then `output` is None (asserted above)
            let own = self.state.output.as_deref().map(|o| &o.factors);
            let output = own.map_or(output, |p| Some(p as &dyn OutputPreconditioner));
            solve_dual(&self.config, lambda, &at, output, &cg_cfg, phi_at)
        } else {
            self.solve_primal(&at, &cg_cfg, phi_at)
        };

        let (step_norm, predicted_reduction, actual_reduction, rho) = match solved.outcome.judged()
        {
            Some(c) => {
                let actual = c.phi - phi_before;
                (c.step.norm(), c.predicted, actual, actual / c.predicted)
            }
            None => (0.0, 0.0, 0.0, f64::NAN),
        };
        let accepted = matches!(solved.outcome, Outcome::Accepted(_));
        let cfg = &self.config;
        let lambda_next = next_lambda(cfg, lambda, accepted, rho);

        let adjoint = (cfg.adjoint_check_every > 0
            && self
                .state
                .step
                .is_multiple_of(cfg.adjoint_check_every as u64))
        .then(|| {
            passes.add(ADJOINT_CHECK, 1);
            adjoint_error_chunks(problem, &model, chunks, &r, &g, cfg.jvp_rel_step)
        });

        let (model, phi_after, accepted_iteration) = match solved.outcome {
            Outcome::Accepted(c) => (
                with_params(model, &theta.axpy(1.0, &c.step)),
                c.phi,
                Some(c.iteration),
            ),
            Outcome::Rejected(_) => (model, phi_before, None),
        };

        let report = GnStep {
            step: self.state.step,
            phi_before,
            phi_after,
            grad_norm: g.norm(),
            step_norm,
            predicted_reduction,
            actual_reduction,
            rho,
            lambda,
            lambda_next,
            accepted,
            accepted_iteration,
            cg_iterations: solved.iterations,
            cg_rel_residual: solved.rel_residual,
            cg_stop: solved.stop,
            ritz: solved.ritz,
            adjoint_error: adjoint,
            forward_passes: passes.forward.get(),
            backward_passes: passes.backward.get(),
        };
        let refresh = self.refresh();
        if let Some(o) = &mut self.state.output {
            o.refresh.record(&refresh, lambda, report.cg_iterations);
        }
        self.state.lambda = lambda_next;
        self.state.step += 1;
        (model, report)
    }

    /// The config's refresh rule ([`Refresh::D4A`] when unset).
    fn refresh(&self) -> Refresh {
        self.config.output_refresh.clone().unwrap_or(Refresh::D4A)
    }

    /// The parameter-space solve of a step: (G + (λ + μ)I) p = −g by [`cg`] from the
    /// decayed warm start, preconditioned by [`preconditioner`](Self::preconditioner);
    /// [`select`] over CG's iterates (`phi_at` is Φ(θ + p)); the judged step's
    /// m(p) − m(0) from CG's quadratic; CG's solution kept as the next warm start.
    fn solve_primal<M: Module, P: LeastSquares<M>>(
        &mut self,
        at: &Point<'_, M, P>,
        cg_cfg: &CgConfig,
        phi_at: impl Fn(&ParamVec) -> f64,
    ) -> Solved {
        let precond =
            self.preconditioner(at.problem, at.model, at.chunks, at.r.dims()[0], at.passes);
        let cfg = &self.config;
        let lambda = self.state.lambda;
        let damping = lambda + cfg.weight_decay;
        let curvature = |v: &ParamVec| at.vjp(&at.jvp(v)).axpy(damping, v);
        let warm = self
            .state
            .warm_start
            .as_ref()
            .map(|w| w.scale(cfg.warm_start_decay));
        let solve = cg(
            curvature,
            &at.g.scale(-1.0),
            warm.as_ref(),
            precond.as_ref(),
            cg_cfg,
        );
        // m(p) − m(0) = q(p) − ½λ‖p‖²: CG's q includes the damping, the model of Φ does not.
        let outcome =
            select(&solve.iterates, at.phi_before, phi_at).outcome(|it, phi, ()| Candidate {
                iteration: it.iteration,
                step: it.x.clone(),
                phi,
                predicted: it.quadratic - 0.5 * lambda * it.x.dot(&it.x),
            });
        let solved = Solved::new(&solve, outcome);
        if solve.stop != CgStop::ZeroRhs {
            self.state.warm_start = Some(solve.x);
        }
        solved
    }

    /// The diagonal preconditioner for this step, or `None` for
    /// [`Preconditioner::None`]: (diag(G) + λ + μ)^`precond_exponent`, re-estimating
    /// diag(G) by [`hutchinson_diagonal`] (residual length `m`, one VJP per probe, counted
    /// in `passes`) when there is none yet or it is `precond_every` steps old.
    fn preconditioner<M: Module, P: LeastSquares<M>>(
        &mut self,
        problem: &P,
        model: &M,
        chunks: &[P::Batch],
        m: usize,
        passes: &Passes,
    ) -> Option<ParamVec> {
        let cfg = &self.config;
        let Preconditioner::HutchinsonDiagonal { probes } = cfg.preconditioner else {
            return None;
        };
        let step = self.state.step;
        let stale = self
            .state
            .diagonal
            .as_ref()
            .is_none_or(|(at, _)| step.saturating_sub(*at) >= cfg.precond_every as u64);
        if stale {
            let seed = cfg.seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let d = hutchinson_chunks(problem, model, chunks, m, probes, seed);
            passes.add(PROBE, probes);
            self.state.diagonal = Some((step, d));
        }
        let (_, d) = self.state.diagonal.as_ref().expect("estimated above");
        let (shift, exponent) = (self.state.lambda + cfg.weight_decay, cfg.precond_exponent);
        Some(d.map(|t| t.add_scalar(shift).powf_scalar(exponent)))
    }
}

/// ‖t‖² of a `[m]` tensor, on the host in f64.
pub(super) fn squared_norm(t: &Tensor<1>) -> f64 {
    t.clone().powf_scalar(2.0).sum().into_scalar::<f64>()
}

/// Hutchinson's estimate of diag(G) = diag(JᵀJ): the mean of (Jᵀz)² over `probes`
/// Rademacher vectors z ∈ {−1, 1}^m, `m` the residual's length, drawn from
/// `ChaCha8Rng::seed_from_u64(seed)`. Unbiased, since E[(Jᵀz)ₖ²] = Σᵢ Jᵢₖ²; each entry's
/// variance is 2[(Σᵢ Jᵢₖ²)² − Σᵢ Jᵢₖ⁴] / probes. One [`vjp`](super::vjp) per probe.
///
/// `model` must be on an autodiff device, as for [`vjp`](super::vjp).
///
/// # Panics
/// If `probes` is 0, or as [`vjp`](super::vjp).
pub fn hutchinson_diagonal<M: Module, P: LeastSquares<M>>(
    problem: &P,
    model: &M,
    batch: &P::Batch,
    m: usize,
    probes: usize,
    seed: u64,
) -> ParamVec {
    hutchinson_chunks(problem, model, std::slice::from_ref(batch), m, probes, seed)
}

/// [`hutchinson_diagonal`] over `chunks` (replication CP4.4a): each z drawn at the full
/// residual length `m`, as for the whole batch, and Jᵀz by [`vjp_chunks`].
fn hutchinson_chunks<M: Module, P: LeastSquares<M>>(
    problem: &P,
    model: &M,
    chunks: &[P::Batch],
    m: usize,
    probes: usize,
    seed: u64,
) -> ParamVec {
    assert!(probes > 0, "hutchinson_diagonal: probes must be positive");
    let template = params(model);
    let device = template.device();
    let dtype = template.dtype().expect("the model has float parameters");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sum = template.zeros_like();
    for _ in 0..probes {
        let z: Vec<f32> = (0..m)
            .map(|_| if rng.next_u32() & 1 == 0 { -1.0 } else { 1.0 })
            .collect();
        let data = TensorData::new(z, [m]).convert_dtype(dtype);
        let z = Tensor::<1>::from_data(data, &device);
        let jtz = vjp_chunks(problem, model, chunks, &z);
        sum = sum.axpy(1.0, &jtz.mul(&jtz));
    }
    sum.scale(1.0 / probes as f64)
}

mod sharded;

#[cfg(test)]
mod tests;
