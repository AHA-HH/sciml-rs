//! The batch products of a Gauss–Newton step (optimisers CO6.5): [`StepProducts`], what the
//! step's one body ([`GaussNewton::step_on`](super::GaussNewton)) asks of its batch, and
//! [`Chunks`], one device's chunks of it; the replicas across devices are
//! [`Replicas`](super::sharded).

use burn::{module::Module, prelude::*, tensor::TensorData};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

use super::super::{
    param_vec::{ParamVec, params, replace},
    products::{
        LeastSquares, adjoint_error_chunks, concat, jvp_chunks, residual_and_gradient_chunks,
        vjp_chunks,
    },
};
use super::{JVP, Point, VJP, squared_norm};

/// The batch products a step takes (optimisers CO6.5): one device's chunks ([`Chunks`]), or
/// replicas of the model on several devices (`sharded::Replicas`). The step's body,
/// [`GaussNewton::step_on`](super::GaussNewton), is the same for both.
pub(crate) trait StepProducts {
    /// r(θ) as the products keep it: one `[m]` tensor, or one per replica on its device.
    type Residual;

    /// θ, the parameters the products are taken at.
    fn theta(&self) -> ParamVec;

    /// r(θ), without autodiff, and Jᵀr: one forward and one backward per chunk.
    fn residual_and_gradient(&self) -> (Self::Residual, ParamVec);

    /// ‖r‖².
    fn squared_norm(&self, r: &Self::Residual) -> f64;

    /// JᵀJ v: a J v and a VJP, which the caller counts as a CG product.
    fn curvature(&self, v: &ParamVec) -> ParamVec;

    /// ‖r(θ′)‖² at the parameters `theta`, from forwards that record no graph.
    fn squared_residual_at(&self, theta: &ParamVec) -> f64;

    /// [`hutchinson_diagonal`](super::hutchinson_diagonal)'s estimate of diag(JᵀJ), its probes drawn at r's length.
    fn hutchinson(&self, r: &Self::Residual, probes: usize, seed: u64) -> ParamVec;

    /// [`adjoint_error`](super::adjoint_error) with u = r and v = g.
    fn adjoint_error(&self, r: &Self::Residual, g: &ParamVec) -> f64;
}

/// One device's products: `problem` on `model` over the step's batch in `chunks`.
pub(crate) struct Chunks<'a, M: Module, P: LeastSquares<M>> {
    pub(crate) problem: &'a P,
    /// The model at θ.
    pub(crate) model: &'a M,
    /// The step's batch, in chunks.
    pub(crate) chunks: &'a [P::Batch],
    /// [`GaussNewtonConfig::jvp_rel_step`](super::GaussNewtonConfig::jvp_rel_step).
    pub(crate) rel_step: Option<f64>,
}

impl<M: Module, P: LeastSquares<M>> StepProducts for Chunks<'_, M, P> {
    type Residual = Tensor<1>;

    fn theta(&self) -> ParamVec {
        params(self.model)
    }

    fn residual_and_gradient(&self) -> (Tensor<1>, ParamVec) {
        residual_and_gradient_chunks(self.problem, self.model, self.chunks)
    }

    fn squared_norm(&self, r: &Tensor<1>) -> f64 {
        squared_norm(r)
    }

    fn curvature(&self, v: &ParamVec) -> ParamVec {
        let jv = jvp_chunks(self.problem, self.model, self.chunks, v, self.rel_step);
        vjp_chunks(self.problem, self.model, self.chunks, &jv)
    }

    fn squared_residual_at(&self, theta: &ParamVec) -> f64 {
        let at = replace(self.model.clone(), theta, false);
        let r = self
            .chunks
            .iter()
            .map(|c| self.problem.residual(&at, c).inner())
            .collect();
        squared_norm(&concat(r))
    }

    fn hutchinson(&self, r: &Tensor<1>, probes: usize, seed: u64) -> ParamVec {
        let m = r.dims()[0];
        hutchinson_chunks(self.problem, self.model, self.chunks, m, probes, seed)
    }

    fn adjoint_error(&self, r: &Tensor<1>, g: &ParamVec) -> f64 {
        adjoint_error_chunks(self.problem, self.model, self.chunks, r, g, self.rel_step)
    }
}

impl<M: Module, P: LeastSquares<M>> Point<'_, Chunks<'_, M, P>> {
    /// J v over the step's chunks, `[m]`, counted as a J v.
    pub(crate) fn jvp(&self, v: &ParamVec) -> Tensor<1> {
        self.passes.add(JVP, 1);
        let x = self.products;
        jvp_chunks(x.problem, x.model, x.chunks, v, x.rel_step)
    }

    /// Jᵀu over the step's chunks, counted as a VJP.
    pub(crate) fn vjp(&self, u: &Tensor<1>) -> ParamVec {
        self.passes.add(VJP, 1);
        let x = self.products;
        vjp_chunks(x.problem, x.model, x.chunks, u)
    }
}

/// [`hutchinson_diagonal`](super::hutchinson_diagonal) over `chunks` (replication CP4.4a): each z drawn at the full
/// residual length `m`, as for the whole batch, and Jᵀz by [`vjp_chunks`].
pub(super) fn hutchinson_chunks<M: Module, P: LeastSquares<M>>(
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
