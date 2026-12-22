//! [`GaussNewton::step_sharded`] (optimisers CO6.1; proposal §14.2, decisions D16 and D17):
//! one Gauss–Newton step whose batch products run on several model replicas at once, each on
//! a host thread of its own, with CG, λ, backtracking and the state on the first replica.
//!
//! Only parameter-sized vectors cross between replicas: θ to each replica at the step's start,
//! v for each product, θ + p for each backtracking trial, and each replica's J_dᵀ(·), summed
//! onto the first in replica order. Residuals stay on their replica; Φ and the adjoint
//! check's inner products come to the host as scalars.

use std::{iter, panic, thread};

use burn::{module::Module, prelude::*, tensor::TensorData};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

use super::super::{
    cg::{CgConfig, CgStop, cg},
    param_vec::{ParamVec, params, replace, with_params},
    products::{
        LeastSquares, adjoint_ratio, concat, fd_step, jvp_chunks_at, residual_and_gradient_chunks,
        vjp_chunks,
    },
};
use super::{
    ADJOINT_CHECK, CG_PRODUCT, Candidate, GRADIENT, GaussNewton, GnStep, OBJECTIVE, Outcome, PROBE,
    Passes, Preconditioner, Solve, next_lambda, select, squared_norm,
};

/// The replicas of a sharded step, in device order: replica d's model, its problem and its
/// chunks. Every replica holds the same parameters, with autodiff leaves of its own (as
/// [`Module::fork`] gives them), so that their graphs and autodiff's locks are apart.
pub(super) struct Replicas<'a, M: Module, P: LeastSquares<M>> {
    models: &'a [M],
    problems: &'a [P],
    shards: &'a [Vec<P::Batch>],
    /// Each replica's device, without autodiff.
    devices: Vec<Device>,
    /// θ, the first replica's parameters.
    theta: ParamVec,
    /// The finite-difference step h, as for [`jvp`](super::super::jvp).
    rel_step: Option<f64>,
}

impl<'a, M, P> Replicas<'a, M, P>
where
    M: Module + Sync,
    P: LeastSquares<M> + Sync,
    P::Batch: Sync,
{
    /// The replicas `models[d]`, `problems[d]` and `shards[d]`; `rel_step` is the
    /// finite-difference step h, as for [`jvp`](super::super::jvp).
    pub(super) fn new(
        models: &'a [M],
        problems: &'a [P],
        shards: &'a [Vec<P::Batch>],
        rel_step: Option<f64>,
    ) -> Self {
        Self {
            models,
            problems,
            shards,
            devices: models.iter().map(|m| params(m).device()).collect(),
            theta: params(&models[0]),
            rel_step,
        }
    }

    /// `f(d)` for every replica d, each on a scoped host thread of its own (D16), the results
    /// in replica order; a thread's panic is resumed on the caller.
    fn each<T: Send>(&self, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let f = &f;
        thread::scope(|s| {
            let threads: Vec<_> = (0..self.models.len())
                .map(|d| s.spawn(move || f(d)))
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().unwrap_or_else(|e| panic::resume_unwind(e)))
                .collect()
        })
    }

    /// Each replica's residual r_d, without autodiff on its device, and Σ_d J_dᵀ r_d on the
    /// first replica: one forward and one backward per chunk.
    pub(super) fn residual_and_gradient(&self) -> (Vec<Tensor<1>>, ParamVec) {
        let (r, jtr) = self
            .each(|d| {
                residual_and_gradient_chunks(&self.problems[d], &self.models[d], &self.shards[d])
            })
            .into_iter()
            .unzip();
        (r, sum_on_first(jtr))
    }

    /// Each replica's J_d v, on its device ([`jvp_on`](Self::jvp_on)).
    // the tests' view of J v: the step consumes it inside `curvature`
    #[cfg(test)]
    pub(super) fn jvp(&self, v: &ParamVec) -> Vec<Tensor<1>> {
        let eps = fd_step(&self.theta, v, self.rel_step);
        self.each(|d| self.jvp_on(d, v, eps))
    }

    /// Replica d's J_d v on its device, v sent there, with `eps` the one step every replica
    /// takes ([`fd_step`] at the first replica's θ).
    fn jvp_on(&self, d: usize, v: &ParamVec, eps: Option<f64>) -> Tensor<1> {
        let v = v.map(|t| t.to_device(&self.devices[d]));
        jvp_chunks_at(&self.problems[d], &self.models[d], &self.shards[d], &v, eps)
    }

    /// Σ_d J_dᵀ(J_d v) on the first replica, each J_d v consumed on its own replica.
    pub(super) fn curvature(&self, v: &ParamVec) -> ParamVec {
        let eps = fd_step(&self.theta, v, self.rel_step);
        sum_on_first(self.each(|d| {
            let jv = self.jvp_on(d, v, eps);
            vjp_chunks(&self.problems[d], &self.models[d], &self.shards[d], &jv)
        }))
    }

    /// [`hutchinson_chunks`](super::hutchinson_chunks) over the replicas, `lengths[d]`
    /// replica d's residual length: each probe z drawn on the host at their sum, as there,
    /// replica d taking its entries in order; Σ_d J_dᵀ z_d summed on the first replica, then
    /// squared (squaring each replica's part would drop the cross terms).
    ///
    /// # Panics
    /// If `probes` is 0.
    pub(super) fn hutchinson(&self, lengths: &[usize], probes: usize, seed: u64) -> ParamVec {
        assert!(probes > 0, "hutchinson_diagonal: probes must be positive");
        let m = lengths.iter().sum();
        let starts: Vec<usize> = lengths
            .iter()
            .scan(0, |next, len| {
                let start = *next;
                *next += len;
                Some(start)
            })
            .collect();
        let dtype = self.theta.dtype().expect("the model has float parameters");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut sum = self.theta.zeros_like();
        for _ in 0..probes {
            let z: Vec<f32> = (0..m)
                .map(|_| if rng.next_u32() & 1 == 0 { -1.0 } else { 1.0 })
                .collect();
            let jtz = sum_on_first(self.each(|d| {
                let part = z[starts[d]..starts[d] + lengths[d]].to_vec();
                let data = TensorData::new(part, [lengths[d]]).convert_dtype(dtype);
                let z = Tensor::<1>::from_data(data, &self.devices[d]);
                vjp_chunks(&self.problems[d], &self.models[d], &self.shards[d], &z)
            }));
            sum = sum.axpy(1.0, &jtz.mul(&jtz));
        }
        sum.scale(1.0 / probes as f64)
    }

    /// ‖r(θ')‖² over every replica's chunks, θ' sent to every replica and no graph recorded:
    /// each replica's sum on the host in f64, then added in replica order.
    fn squared_residual_at(&self, at: &ParamVec) -> f64 {
        self.each(|d| {
            let model = replace(self.models[d].clone(), at, false);
            let r = self.shards[d]
                .iter()
                .map(|c| self.problems[d].residual(&model, c).inner())
                .collect();
            squared_norm(&concat(r))
        })
        .into_iter()
        .sum()
    }

    /// [`adjoint_error`](super::super::adjoint_error) over the replicas, `u[d]` on replica d:
    /// ⟨u_d, J_d v⟩, ‖u_d‖² and ‖J_d v‖² to the host as scalars and added there, Σ_d J_dᵀ u_d
    /// on the first replica.
    fn adjoint_error(&self, u: &[Tensor<1>], v: &ParamVec) -> f64 {
        let eps = fd_step(&self.theta, v, self.rel_step);
        let (jtu, scalars): (Vec<_>, Vec<_>) = self
            .each(|d| {
                let jv = self.jvp_on(d, v, eps);
                let jtu = vjp_chunks(&self.problems[d], &self.models[d], &self.shards[d], &u[d]);
                let u = u[d].clone().inner();
                let scalars = [
                    (u.clone() * jv.clone()).sum(),
                    u.powf_scalar(2.0).sum(),
                    jv.powf_scalar(2.0).sum(),
                ];
                (jtu, scalars.map(|t| t.into_scalar::<f64>()))
            })
            .into_iter()
            .unzip();
        let [lhs, uu, jvjv] = scalars.into_iter().fold([0.0; 3], |acc, s| {
            [acc[0] + s[0], acc[1] + s[1], acc[2] + s[2]]
        });
        adjoint_ratio(lhs, sum_on_first(jtu).dot(v), uu.sqrt() * jvjv.sqrt())
    }
}

/// Σ_d `parts[d]` on the first part's device: each moved there and added in order, as
/// [`vjp_chunks`] adds its chunks' parts.
fn sum_on_first(parts: Vec<ParamVec>) -> ParamVec {
    let first = parts.first().expect("one part per replica").device();
    parts
        .into_iter()
        .reduce(|sum, part| sum.axpy(1.0, &part.map(|t| t.to_device(&first))))
        .expect("one part per replica")
}

impl GaussNewton {
    /// [`step_chunked`](Self::step_chunked) with its products on several devices at once
    /// (optimisers CO6.1; proposal §14.2): `model` and a replica of it forked onto each of
    /// `devices` (the devices after the model's, autodiff devices as the model's), replica d
    /// taking the problem `problems[d]` and the chunks `shards[d]`, the shards together the
    /// step's batch in order. Each product's per-replica work (the residual and gradient,
    /// J_d v then J_dᵀ(J_d v), the Hutchinson probes' J_dᵀ z_d, Φ's trials, the adjoint check)
    /// runs on a host thread of its own (D16); CG, λ, backtracking, the warm start, the
    /// diagonal and the state stay with `model` (D17). The step is the one-device step on all
    /// the chunks up to the order of floating-point sums: Φ is summed per replica, then on the
    /// host. Its report, pass counts (a pass over every chunk of every replica is one pass)
    /// and state are the one-device step's; the model returned is as
    /// [`step_chunked`](Self::step_chunked) returns it.
    ///
    /// With no `devices` this is [`step_chunked`](Self::step_chunked), called unchanged
    /// (§14.5). Each problem decodes on its replica's device. The replicas live for the step:
    /// forked from `model` at its start (θ sent to each device, fresh autodiff leaves, so the
    /// replicas' graphs and autodiff's locks are apart), dropped at its end.
    ///
    /// The parameter-space solve only: the output-space solve ([`Solve::Dual`]) is refused
    /// until it is sharded (optimisers CO6.5).
    ///
    /// # Panics
    /// If the config's `solve` is [`Solve::Dual`], `problems` or `shards` is not one per
    /// replica (one more than `devices`), a replica has no chunks, or as
    /// [`step_chunked`](Self::step_chunked).
    pub fn step_sharded<M, P>(
        &mut self,
        model: M,
        problems: &[P],
        shards: &[Vec<P::Batch>],
        devices: &[Device],
    ) -> (M, GnStep)
    where
        M: Module + Sync,
        P: LeastSquares<M> + Sync,
        P::Batch: Sync,
    {
        assert!(
            self.config.solve != Some(Solve::Dual),
            "GaussNewton::step_sharded: the output-space solve (Solve::Dual) is not sharded"
        );
        assert!(
            problems.len() == devices.len() + 1 && shards.len() == devices.len() + 1,
            "GaussNewton::step_sharded: one problem and one chunk list per replica"
        );
        assert!(
            shards.iter().all(|chunks| !chunks.is_empty()),
            "GaussNewton::step_sharded: a replica has no chunks"
        );
        if devices.is_empty() {
            return self.step_chunked(model, &problems[0], &shards[0]);
        }
        let replicas: Vec<M> = iter::once(model.clone())
            .chain(devices.iter().map(|d| model.clone().fork(d)))
            .collect();
        let on = Replicas::new(&replicas, problems, shards, self.config.jvp_rel_step);

        // From here `step_chunked`'s body with the replicas' products in place of the chunks'
        // (Φ summed per replica, the adjoint check by replica): the body optimisers CO6.5
        // shares with it once preconditioning CK1.1 has split it into parts.
        let passes = Passes::default();
        let (mu, lambda) = (self.config.weight_decay, self.state.lambda);
        let theta = on.theta.clone();

        let (r, jtr) = on.residual_and_gradient();
        passes.add(GRADIENT, 1);
        let phi_before =
            0.5 * r.iter().map(squared_norm).sum::<f64>() + 0.5 * mu * theta.dot(&theta);
        let g = jtr.axpy(mu, &theta);

        let lengths: Vec<usize> = r.iter().map(|r| r.dims()[0]).collect();
        let precond = self.sharded_preconditioner(&on, &lengths, &passes);
        let cfg = &self.config;
        let damping = lambda + mu;
        let curvature = |v: &ParamVec| {
            let jtjv = on.curvature(v);
            passes.add(CG_PRODUCT, 1);
            jtjv.axpy(damping, v)
        };
        let warm = self
            .state
            .warm_start
            .as_ref()
            .map(|w| w.scale(cfg.warm_start_decay));
        let cg_cfg = CgConfig {
            max_iters: cfg.cg_max_iters,
            rel_tol: cfg.cg_rel_tol,
            progress_tol: cfg.cg_progress_tol,
            ..CgConfig::default()
        };
        let solve = cg(
            curvature,
            &g.scale(-1.0),
            warm.as_ref(),
            precond.as_ref(),
            &cg_cfg,
        );

        // Φ at θ + p, from one forward per chunk with parameters that carry no autodiff.
        let choice = select(&solve.iterates, phi_before, |p| {
            let shifted = theta.axpy(1.0, p);
            let squared = on.squared_residual_at(&shifted);
            passes.add(OBJECTIVE, 1);
            0.5 * squared + 0.5 * mu * shifted.dot(&shifted)
        });
        // m(p) − m(0) = q(p) − ½λ‖p‖²: CG's q includes the damping, the model of Φ does not.
        let outcome = choice.outcome(|it, phi, ()| Candidate {
            iteration: it.iteration,
            step: it.x.clone(),
            phi,
            predicted: it.quadratic - 0.5 * lambda * it.x.dot(&it.x),
        });
        let (step_norm, predicted_reduction, actual_reduction, rho) = match outcome.judged() {
            Some(c) => {
                let actual = c.phi - phi_before;
                (c.step.norm(), c.predicted, actual, actual / c.predicted)
            }
            None => (0.0, 0.0, 0.0, f64::NAN),
        };
        let accepted = matches!(outcome, Outcome::Accepted(_));
        let lambda_next = next_lambda(cfg, lambda, accepted, rho);

        let adjoint = (cfg.adjoint_check_every > 0
            && self
                .state
                .step
                .is_multiple_of(cfg.adjoint_check_every as u64))
        .then(|| {
            passes.add(ADJOINT_CHECK, 1);
            on.adjoint_error(&r, &g)
        });

        let (model, phi_after, accepted_iteration) = match outcome {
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
            cg_iterations: solve.iterations,
            cg_rel_residual: solve.rel_residual,
            cg_stop: solve.stop,
            ritz: solve.ritz,
            adjoint_error: adjoint,
            forward_passes: passes.forward.get(),
            backward_passes: passes.backward.get(),
        };
        if solve.stop != CgStop::ZeroRhs {
            self.state.warm_start = Some(solve.x);
        }
        self.state.lambda = lambda_next;
        self.state.step += 1;
        (model, report)
    }

    /// [`preconditioner`](Self::preconditioner) over the replicas, under the same rule and
    /// seed: diag(G) re-estimated by [`Replicas::hutchinson`], the probes split at the
    /// replicas' residual `lengths`.
    fn sharded_preconditioner<M, P>(
        &mut self,
        on: &Replicas<'_, M, P>,
        lengths: &[usize],
        passes: &Passes,
    ) -> Option<ParamVec>
    where
        M: Module + Sync,
        P: LeastSquares<M> + Sync,
        P::Batch: Sync,
    {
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
            let d = on.hutchinson(lengths, probes, seed);
            passes.add(PROBE, probes);
            self.state.diagonal = Some((step, d));
        }
        let (_, d) = self.state.diagonal.as_ref().expect("estimated above");
        let (shift, exponent) = (self.state.lambda + cfg.weight_decay, cfg.precond_exponent);
        Some(d.map(|t| t.add_scalar(shift).powf_scalar(exponent)))
    }
}
