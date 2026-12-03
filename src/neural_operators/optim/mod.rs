//! Optimisers that Burn does not provide.
//!
//! - [`adamw`]: `neuraloperator` 2.0.0's `AdamW`, as Burn's per-parameter `Optimizer`
//!   (library CM1.7a; its GaLore options CM1.7b).
//! - [`galore`]: Tensor GaLore's gradient projector, `neuraloperator` 2.0.0's
//!   `TensorGaLoreProjector`, for real and complex tensors of any rank (library CM3.6a,
//!   CM3.6b).
//! - [`gauss_newton`]: the generic core of a matrix-free Gauss–Newton optimiser (Phase 10):
//!   parameter vectors, Jacobian products and conjugate gradients, for any Burn
//!   [`Module`](burn::module::Module).
//! - [`soap`]: SOAP, Adam in the eigenbasis of Shampoo's preconditioner, as Burn's
//!   per-parameter `Optimizer` for tensors of any rank (optimisers CO3.2).

use burn::tensor::Tensor;

pub mod adamw;
pub mod galore;
pub mod gauss_newton;
pub mod soap;

/// The QR sweeps allowed to Burn's host `svd` per singular value ([`galore`]; as in CO3.1's
/// spike).
pub(crate) const SVD_SWEEPS: usize = 30;

/// Adam's moving average x β + new (1 − β), in the order SOAP and
/// [`NeuralopAdamW`](adamw::NeuralopAdamW) both write it (library CM1.7b, F1): their first
/// moments, and SOAP's second (2.0.0's second moment is `addcmul`'s (1 − β) g · g, rounded
/// otherwise).
pub(crate) fn ema<const D: usize>(x: Tensor<D>, new: Tensor<D>, beta: f64) -> Tensor<D> {
    x.mul_scalar(beta).add(new.mul_scalar(1.0 - beta))
}

/// Adam's bias corrections at step `step` (from 1): (1 − β₁ᵗ, √(1 − β₂ᵗ)), in the
/// arguments' order. Each optimiser
/// combines them with the learning rate in its reference's order (CM1.7b, F1).
///
/// # Panics
/// Past `i32::MAX` steps.
pub(crate) fn bias_corrections(beta_1: f64, beta_2: f64, step: usize) -> (f64, f64) {
    let t = i32::try_from(step).expect("step count fits in i32");
    (1.0 - beta_1.powi(t), (1.0 - beta_2.powi(t)).sqrt())
}
