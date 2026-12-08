//! Mixed-precision training (library CM1.7h): 2.0.0's `Trainer(mixed_precision=True)`
//! without torch's autocast, which Burn does not have. Each training batch runs through a
//! copy of the model whose trainable parameters are cast to f16
//! ([`half_forward_model`]); the casts are in the autodiff graph, so the backward reaches
//! the f32 master weights, and the optimiser steps those in f32. The loss is taken in f32
//! on the output cast back. An optional static loss scale multiplies the objective before
//! the backward and divides the gradients after ([`unscale`]): f16 loses the small
//! gradients of the spectral weights without one (`spikes/half/REPORT.md`, finding 4).
//! Evaluation stays in f32, as 2.0.0's `eval_one_batch`.

use burn::{
    module::{ModuleMapper, ModuleVisitor, Param},
    optim::GradientsParams,
    prelude::*,
    tensor::DType,
};

/// [`TrainingConfig::mixed_precision`](super::config::TrainingConfig::mixed_precision):
/// the training forward in f16 on f32 master weights, the loss and the optimiser in f32.
#[derive(Config, Debug)]
pub struct MixedPrecisionConfig {
    /// A static loss scale: the objective is multiplied by it before the backward and the
    /// gradients divided by it after. `None` (the default, signed off 2026-12-07) scales
    /// nothing. There is no dynamic scaler: a scale large enough to overflow f16 gives
    /// infinite gradients, which the optimiser then applies.
    pub loss_scale: Option<f64>,
}

/// Casts each float parameter to `dtype`, inside the autodiff graph.
struct CastParams(DType);

impl ModuleMapper for CastParams {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        // A buffer cannot be cast: `RunningState::map` writes its result through to the
        // buffer the master model shares, and left in f32 it meets the f16 batch.
        assert!(
            param.val().is_require_grad(),
            "mixed precision: a float tensor without a gradient (batch norm's running \
             statistics, or a frozen parameter) is not supported (library CM1.7h)"
        );
        let dtype = self.0;
        param.map(|t| t.cast(dtype))
    }
}

/// A copy of `model` whose float parameters are f16 casts of `model`'s: a backward through
/// its output gives `model`'s own (f32) parameters their gradients, since `Param::map`
/// keeps each cast in the graph under the parameter's id. Its input must be f16 too.
///
/// # Panics
///
/// If a float tensor of `model` does not require a gradient: a buffer (batch norm's running
/// statistics, `NormKind::Batch`), a frozen parameter, or any parameter of a model not on
/// an autodiff device.
pub fn half_forward_model<M: Module>(model: &M) -> M {
    model.clone().map(&mut CastParams(DType::F16))
}

/// Divides each gradient in `grads` of `model`'s parameters by `scale`.
struct Unscale<'a> {
    grads: &'a mut GradientsParams,
    scale: f64,
}

impl ModuleVisitor for Unscale<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(g) = self.grads.remove::<D>(param.id) {
            self.grads.register(param.id, g.div_scalar(self.scale));
        }
    }
}

/// `grads` (of `model`'s parameters, from an objective multiplied by `scale`) divided by
/// `scale`: the gradients of the unscaled objective.
pub fn unscale<M: Module>(mut grads: GradientsParams, model: &M, scale: f64) -> GradientsParams {
    model.visit(&mut Unscale {
        grads: &mut grads,
        scale,
    });
    grads
}
