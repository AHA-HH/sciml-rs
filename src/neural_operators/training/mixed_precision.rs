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

use crate::neural_operators::{
    data::{batcher::Batch, transforms::normalizers::FlatDecoder},
    models::operator::GridOperator,
    training::step::{self, StepLoss},
};

/// [`TrainingConfig::mixed_precision`](super::config::TrainingConfig::mixed_precision):
/// the training forward in f16 on f32 master weights, the loss and the optimiser in f32.
///
/// Only the spectral layer moves its FFTs to f32 for an f16 input: an FNO option with FFTs
/// of its own (`resolution_scaling_factor`'s `resample`, Fourier continuation) runs them in
/// f16, which Burn's GPU FFTs reject (a panic on cuda and Metal; Flex computes in f32 and
/// rounds).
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

/// The training forward and loss of one batch ([`step::forward_loss`]): with `mixed`, the
/// inputs cast to f16 through [`half_forward_model`], the loss in f32 on the output cast
/// back; without, in f32 on `model`.
pub(crate) fn forward_loss<M: GridOperator<R>, const R: usize, const RM1: usize>(
    model: &M,
    batch: Batch<R, RM1>,
    decoder: Option<&FlatDecoder>,
    mixed: Option<&MixedPrecisionConfig>,
) -> StepLoss {
    match mixed {
        None => step::forward_loss(model, batch, decoder),
        Some(_) => {
            let batch = Batch {
                inputs: batch.inputs.cast(DType::F16),
                ..batch
            };
            step::forward_loss(&half_forward_model(model), batch, decoder)
        }
    }
}

/// The gradients of `loss` for `model`'s parameters: with `mixed`'s loss scale, from the
/// scaled loss, then [`unscale`]d.
pub(crate) fn gradients<M: Module>(
    loss: Tensor<1>,
    model: &M,
    mixed: Option<&MixedPrecisionConfig>,
) -> GradientsParams {
    match mixed.and_then(|m| m.loss_scale) {
        None => GradientsParams::from_grads(loss.backward(), model),
        Some(scale) => unscale(
            GradientsParams::from_grads(loss.mul_scalar(scale).backward(), model),
            model,
            scale,
        ),
    }
}
