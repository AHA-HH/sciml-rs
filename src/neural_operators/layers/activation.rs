//! The nonlinearity of the FNO and of its channel MLP (optimisers CO1.1; library CM1.3b; one
//! type for both since library CM1.9b2): Burn 0.23's `ActivationConfig` has no SiLU or Mish.

use burn::{
    Tensor,
    config::Config,
    tensor::activation::{
        gelu, hard_swish, leaky_relu, mish, relu, selu, sigmoid, silu, softsign, tanh,
    },
};

/// The nonlinearity of the FNO
/// ([`FNOConfig::activation`](crate::neural_operators::models::fno::FNOConfig::activation),
/// optimisers CO1.1) and of [`ChannelMlp`](super::channel_mlp::ChannelMlp).
#[derive(Config, Debug, PartialEq)]
pub enum Activation {
    /// ReLU, the default: `train_burgers`, `train_darcy` and every run before CO1.1.
    Relu,
    /// GELU in its erf form (Burn's `gelu`, PyTorch's default), as in Li et al.'s
    /// `fourier_1d.py` and PETScML's Burgers model (D10).
    Gelu,
    // Library CM1.3b: the other functions 2.0.0's `non_linearity` is commonly given, each
    // Burn's function of the same name; parity with torch in `tests/parity_fno_blocks.rs`.
    /// `torch.tanh`.
    Tanh,
    /// `torch.sigmoid`.
    Sigmoid,
    /// `F.silu` (swish): `x · sigmoid(x)`.
    Silu,
    /// `F.leaky_relu` at torch's default negative slope, 0.01.
    LeakyRelu,
    /// `F.selu`.
    Selu,
    /// `F.mish`: `x · tanh(softplus(x))`.
    Mish,
    /// `F.hardswish`.
    HardSwish,
    /// `F.softsign`: `x / (1 + |x|)`.
    Softsign,
}

impl Activation {
    /// The function applied elementwise to `x`, any shape.
    pub fn apply<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Activation::Relu => relu(x),
            Activation::Gelu => gelu(x),
            Activation::Tanh => tanh(x),
            Activation::Sigmoid => sigmoid(x),
            Activation::Silu => silu(x),
            Activation::LeakyRelu => leaky_relu(x, 0.01),
            Activation::Selu => selu(x),
            Activation::Mish => mish(x),
            Activation::HardSwish => hard_swish(x),
            Activation::Softsign => softsign(x),
        }
    }
}
