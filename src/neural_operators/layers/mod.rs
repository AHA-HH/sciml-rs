//! Neural operator layers
//!
//! Building blocks for spectral architectures: the spectral convolution layer, and the parts
//! of `neuraloperator` 2.0.0's FNO block (channel MLP, skips, AdaIN), its positional embeddings,
//! its `resample`, and its Fourier continuation.

pub mod activation;
pub mod channel_mlp;
pub mod differential_conv;
pub mod disco;
pub(crate) mod domain_padding;
pub mod embedding;
pub mod fourier_continuation;
pub(crate) mod layout;
pub mod norm;
pub(crate) mod pointwise;
pub mod resample;
pub mod skip;
pub mod spectral_convolution;
