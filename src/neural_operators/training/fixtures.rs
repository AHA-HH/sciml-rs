//! Tiny datasets and model configs shared by the training tests.

use burn::prelude::*;

use crate::neural_operators::{
    data::dataset::OperatorDataset,
    models::fno::{FNO, FNOConfig},
};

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

/// `model` with the weights `0.3 sin(0.37 i + 0.2)`, as `tests/gauss_newton_common`'s
/// `tiny_fno`. Optimisers CO2.3: Burn initialises parameters lazily, at the first forward,
/// from Flex's process-wide RNG, which tests running in parallel reseed and draw from; so
/// `build_components`' seed does not fix the model, and a test asserting that training
/// makes progress fails for some of the inits it then gets.
pub(crate) fn deterministic_weights<const R: usize>(model: FNO<R>, device: &Device) -> FNO<R> {
    use crate::neural_operators::optim::gauss_newton::{params, with_params};
    let p = params(&model);
    let values: Vec<f32> = (0..p.numel())
        .map(|i| (0.3 * (i as f64 * 0.37 + 0.2).sin()) as f32)
        .collect();
    with_params(
        model,
        &p.from_flat_like(Tensor::from_floats(values.as_slice(), device)),
    )
}
