//! Li et al.'s `fourier_3d.py` space-time FNO as an `FNO<5>` configuration (replication
//! CP4.3): its parameter count and its output shape. The configuration is
//! `examples/train/navier_stokes.rs`'s literals, repeated here (examples cannot be imported).

use burn::{module::Module, prelude::*, tensor::Device};
use sciml_rs::neural_operators::models::fno::{Activation, FNO, FNOConfig};

/// `fourier_3d.py`'s `FNO3d(8, 8, 8, 20)` (commit `fd7b0ded5370`): 10 input steps as
/// channels, GELU, the 6 time-padding zeros as 3 at each end of time.
fn fourier_3d() -> FNOConfig {
    FNOConfig::new(vec![8, 8, 8], 10, 1)
        .with_hidden_channels(20)
        .with_n_layers(4)
        .with_activation(Some(Activation::Gelu))
        .with_domain_padding(Some(vec![0.0, 0.0, 0.075]))
}

/// `fourier_3d.py`'s published count, 6,558,537, includes `bn0`–`bn3 = BatchNorm3d(20)`,
/// built but never called in its `forward`: 4 × (20 weights + 20 biases) = 160 parameters
/// the model does not use. The rest is fc0 280, spectral 4 · 4 · 20 · 20 · 8³ · 2 =
/// 6,553,600, w 4 · 420, fc1 2,688, fc2 129.
#[test]
fn parameter_count_is_fourier_3d_s_without_its_unused_batch_norms() {
    const PUBLISHED: usize = 6_558_537;
    const UNUSED_BATCH_NORMS: usize = 4 * 2 * 20;
    let model: FNO<5> = fourier_3d().init(&Device::default());
    assert_eq!(model.num_params(), PUBLISHED - UNUSED_BATCH_NORMS);
}

/// The domain padding is cropped back: 40 output times in, 40 out (46 inside the layers).
#[test]
fn forward_keeps_the_space_time_shape() {
    let device = Device::default();
    let model: FNO<5> = fourier_3d().init(&device);
    let x = Tensor::<5>::ones([1, 16, 16, 40, 10], &device);
    assert_eq!(model.forward(x).dims(), [1, 16, 16, 40, 1]);
}
