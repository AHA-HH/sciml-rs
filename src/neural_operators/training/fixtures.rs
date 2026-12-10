//! Tiny datasets and model configs shared by the training tests.

use crate::neural_operators::{
    data::dataset::OperatorDataset,
    models::fno::FNOConfig,
    optim::gauss_newton::{params, with_params},
};
use burn::{module::Module, tensor::Device, tensor::Tensor};

/// `n` Burgers-shaped samples: inputs `[n, 8, 1]`, targets `[n, 8]`,
/// targets nonzero so the relative L2 is well defined.
pub(crate) fn tiny_dataset(n: usize) -> OperatorDataset<f64> {
    let inputs = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[n, 8, 1]), |i| {
        ((i[0] * 8 + i[1]) as f64 * 0.3 + i[2] as f64).sin()
    });
    let targets = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[n, 8]), |i| {
        2.0 + ((i[0] * 8 + i[1]) as f64 * 0.7).cos()
    });
    OperatorDataset::new(inputs, targets)
}

pub(crate) fn tiny_model_cfg() -> FNOConfig {
    FNOConfig::new(vec![2], 1, 1)
        .with_hidden_channels(4)
        .with_n_layers(1)
}

/// `n` Darcy-shaped samples: inputs `[n, 4, 4, 1]`, targets `[n, 4, 4]`.
pub(crate) fn tiny_dataset_2d(n: usize) -> OperatorDataset<f64> {
    let inputs = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[n, 4, 4, 1]), |i| {
        ((i[0] * 16 + i[1] * 4 + i[2]) as f64 * 0.3).sin()
    });
    let targets = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[n, 4, 4]), |i| {
        2.0 + ((i[0] * 16 + i[1] * 4 + i[2]) as f64 * 0.7).cos()
    });
    OperatorDataset::new(inputs, targets)
}

/// `model` with the weights `scale · sin(0.37 i + 0.2)`; at `scale` 0.3 the formula of
/// `tests/gauss_newton_common`'s `tiny_fno` (that test crate cannot see this module).
/// Optimisers CO2.3, CO2.4: Burn initialises parameters lazily, at the first forward, from
/// Flex's process-wide RNG, which tests running in parallel reseed and draw from; so a seed
/// set before `init` does not fix the model, and a test whose assertions depend on the init
/// needs these weights.
pub(crate) fn deterministic_weights<M: Module>(model: M, scale: f64, device: &Device) -> M {
    let p = params(&model);
    let values: Vec<f32> = (0..p.numel())
        .map(|i| (scale * (i as f64 * 0.37 + 0.2).sin()) as f32)
        .collect();
    with_params(
        model,
        &p.from_flat_like(Tensor::from_floats(values.as_slice(), device)),
    )
}
