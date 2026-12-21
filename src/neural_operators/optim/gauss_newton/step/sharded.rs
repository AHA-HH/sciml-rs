//! [`GaussNewton::step_sharded`] (optimisers CO6.1; proposal §14.2, decisions D16 and D17):
//! one Gauss–Newton step whose batch products run on several model replicas at once, each on
//! a host thread of its own, with CG, λ, backtracking and the state on the first replica.
//!
//! Only parameter-sized vectors cross between replicas: v for each product, θ + p for each
//! backtracking trial, the accepted θ, and each replica's J_dᵀ(·), summed onto the first in
//! replica order. Residuals stay on their replica; Φ and the adjoint check's inner products
//! come to the host as scalars.

use std::{panic, thread};

use burn::{
    module::Module,
    prelude::*,
    tensor::{DType, TensorData},
};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

use super::super::{
    cg::{CgConfig, CgStop, cg},
    param_vec::{ParamVec, params, replace, with_params},
    products::{LeastSquares, concat, default_rel_step, residual_and_gradient_chunks, vjp_chunks},
};
use super::{
    ADJOINT_CHECK, CG_PRODUCT, GRADIENT, GaussNewton, GnStep, OBJECTIVE, PROBE, Passes,
    Preconditioner, Selection, next_lambda, select, squared_norm,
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
    /// h · max(‖θ‖, 1), the central difference's ε times ‖v‖ ([`jvp`](super::super::jvp)):
    /// one ε for every replica.
    fd_scale: f64,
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
        let theta = params(&models[0]);
        let h = rel_step.unwrap_or_else(|| default_rel_step(theta.dtype().unwrap_or(DType::F32)));
        Self {
            models,
            problems,
            shards,
            devices: models.iter().map(|m| params(m).device()).collect(),
            fd_scale: h * theta.norm().max(1.0),
            theta,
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

    /// The central difference's ε along `v` for every replica, as [`jvp`](super::super::jvp)
    /// computes it; `None` for v = 0.
    fn eps(&self, v: &ParamVec) -> Option<f64> {
        let v_norm = v.norm();
        (v_norm != 0.0).then(|| self.fd_scale / v_norm)
    }

    /// Each replica's J_d v, on its device: v sent to every replica, one ε.
    // the tests' view of J v: the step consumes it inside `curvature`
    #[cfg(test)]
    pub(super) fn jvp(&self, v: &ParamVec) -> Vec<Tensor<1>> {
        let eps = self.eps(v);
        self.each(|d| self.jvp_on(d, v, eps))
    }

    /// Replica d's J_d v: [`jvp_chunks`](super::super::products::jvp_chunks) on its chunks
    /// with the step `eps` given (`None` for v = 0), the same operations in the same order.
    fn jvp_on(&self, d: usize, v: &ParamVec, eps: Option<f64>) -> Tensor<1> {
        let (problem, model, chunks) = (&self.problems[d], &self.models[d], &self.shards[d]);
        let v = v.map(|t| t.to_device(&self.devices[d]));
        if let Some(exact) = chunks
            .iter()
            .map(|c| problem.jvp(model, c, &v).map(|jv| jv.inner()))
            .collect::<Option<Vec<_>>>()
        {
            return concat(exact);
        }
        let theta = params(model);
        let Some(eps) = eps else {
            let at = replace(model.clone(), &theta, false);
            let zeros = chunks
                .iter()
                .map(|c| problem.residual(&at, c).inner().zeros_like());
            return concat(zeros.collect());
        };
        let plus = replace(model.clone(), &theta.axpy(eps, &v), false);
        let minus = replace(model.clone(), &theta.axpy(-eps, &v), false);
        concat(
            chunks
                .iter()
                .map(|c| {
                    let d =
                        problem.residual(&plus, c).inner() - problem.residual(&minus, c).inner();
                    d.div_scalar(2.0 * eps)
                })
                .collect(),
        )
    }

    /// Σ_d J_dᵀ(J_d v) on the first replica, each J_d v consumed on its own replica.
    pub(super) fn curvature(&self, v: &ParamVec) -> ParamVec {
        let eps = self.eps(v);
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
        let eps = self.eps(v);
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
        let rhs = sum_on_first(jtu).dot(v);
        let (diff, denom) = ((lhs - rhs).abs(), uu.sqrt() * jvjv.sqrt());
        if denom > 0.0 {
            diff / denom
        } else if diff == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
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
    /// [`step_chunked`](Self::step_chunked) over several replicas of the model (optimisers
    /// CO6.1; proposal §14.2): `replicas[d]`, its problem `problems[d]` and its chunks
    /// `shards[d]`, in device order, the shards together the step's batch in order. Each
    /// product's per-replica work (the residual and gradient, J_d v then J_dᵀ(J_d v), the
    /// Hutchinson probes' J_dᵀ z_d, Φ's trials, the adjoint check) runs on a host thread of
    /// its own (D16); CG, λ, backtracking, the warm start, the diagonal and the state stay on
    /// the first replica (D17). The step is the one-device step on all the chunks up to the
    /// order of floating-point sums: Φ is summed per replica, then on the host. Its report,
    /// pass counts (a pass over every chunk of every replica is one pass) and state are the
    /// one-device step's. Returns the replicas, every one with the new parameters if the step
    /// was accepted.
    ///
    /// One replica is [`step_chunked`](Self::step_chunked) on its chunks, called unchanged
    /// (§14.5). Each replica's problem decodes on that replica's device; the replicas must
    /// hold the same parameters, with autodiff leaves of their own ([`Module::fork`]): replicas
    /// that share leaves share one autodiff graph and its lock, and their threads serialise.
    ///
    /// # Panics
    /// If there are no replicas, `problems` or `shards` is not one per replica, a replica has
    /// no chunks, or as [`step_chunked`](Self::step_chunked).
    pub fn step_sharded<M, P>(
        &mut self,
        replicas: Vec<M>,
        problems: &[P],
        shards: &[Vec<P::Batch>],
    ) -> (Vec<M>, GnStep)
    where
        M: Module + Sync,
        P: LeastSquares<M> + Sync,
        P::Batch: Sync,
    {
        assert!(
            !replicas.is_empty(),
            "GaussNewton::step_sharded: no replicas"
        );
        assert!(
            problems.len() == replicas.len() && shards.len() == replicas.len(),
            "GaussNewton::step_sharded: one problem and one chunk list per replica"
        );
        assert!(
            shards.iter().all(|chunks| !chunks.is_empty()),
            "GaussNewton::step_sharded: a replica has no chunks"
        );
        if let ([_], [problem], [chunks]) = (replicas.as_slice(), problems, shards) {
            let model = replicas.into_iter().next().expect("one replica");
            let (model, report) = self.step_chunked(model, problem, chunks);
            return (vec![model], report);
        }
        let on = Replicas::new(&replicas, problems, shards, self.config.jvp_rel_step);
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

        let choice = select(&solve.iterates, phi_before, |p| {
            let shifted = theta.axpy(1.0, p);
            let squared = on.squared_residual_at(&shifted);
            passes.add(OBJECTIVE, 1);
            0.5 * squared + 0.5 * mu * shifted.dot(&shifted)
        });

        // From here `step_chunked`'s tail, but for the adjoint check and the replicas'
        // update: the part to share with it once preconditioning CK1.1 splits that tail out.
        let (step_norm, predicted_reduction, actual_reduction, rho) = match choice.judged() {
            Some((it, phi)) => {
                let predicted = it.quadratic - 0.5 * lambda * it.x.dot(&it.x);
                let actual = phi - phi_before;
                (it.x.norm(), predicted, actual, actual / predicted)
            }
            None => (0.0, 0.0, 0.0, f64::NAN),
        };
        let accepted = matches!(choice, Selection::Accepted { .. });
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

        let (replicas, phi_after, accepted_iteration) = match choice {
            Selection::Accepted { it, phi } => {
                let next = theta.axpy(1.0, &it.x);
                let replicas = replicas.into_iter().map(|m| with_params(m, &next));
                (replicas.collect(), phi, Some(it.iteration))
            }
            Selection::Rejected { .. } => (replicas, phi_before, None),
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
        (replicas, report)
    }

    /// [`preconditioner`](Self::preconditioner) over the replicas: diag(G) re-estimated by
    /// [`Replicas::hutchinson`], the probes split at the replicas' residual `lengths`, under
    /// the same rule and seed.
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
