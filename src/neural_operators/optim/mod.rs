//! Optimisers that Burn does not provide.
//!
//! - [`adamw`]: `neuraloperator` 2.0.0's `AdamW` without GaLore, as Burn's per-parameter
//!   `Optimizer` (library CM1.7a).
//! - [`galore`]: Tensor GaLore's gradient projector, `neuraloperator` 2.0.0's
//!   `TensorGaLoreProjector`, for real and complex tensors of any rank (library CM3.6a,
//!   CM3.6b).
//! - [`gauss_newton`]: the generic core of a matrix-free Gauss–Newton optimiser (Phase 10):
//!   parameter vectors, Jacobian products and conjugate gradients, for any Burn
//!   [`Module`](burn::module::Module).
//! - [`soap`]: SOAP, Adam in the eigenbasis of Shampoo's preconditioner, as Burn's
//!   per-parameter `Optimizer` for tensors of any rank (optimisers CO3.2).

pub mod adamw;
pub mod galore;
pub mod gauss_newton;
pub mod soap;

/// The QR sweeps allowed to Burn's host `svd` per singular value ([`galore`]; as in CO3.1's
/// spike).
pub(crate) const SVD_SWEEPS: usize = 30;
