//! The operator trait (library CM0.3; proposal §6.1, decision D4): what the training
//! stack needs from a model, so that the trainer, evaluation, inference, checkpoints, the
//! run directory and the Gauss–Newton residual work for any operator, not only the
//! [`FNO`].
//!
//! D4 (signed off 2026-11-24): a generic trait with associated config and input types,
//! static dispatch, no trait objects. Saving and loading need nothing here: every Burn
//! [`Module`] saves to Burnpack, and every [`Config`](burn::config::Config) to JSON.

use burn::{module::Module, tensor::Device, tensor::Tensor};
use ndarray::{ArrayD, IxDyn};

use crate::neural_operators::models::{
    fno::{FNO, FNOConfig},
    registry::OperatorConfig,
};

/// A neural operator: a Burn [`Module`] built from its [`Config`](Operator::Config) and
/// run on its [`Input`](Operator::Input).
pub trait Operator: Module {
    /// The hyperparameters, saved as the run directory's `model_cfg.json` with their
    /// [`KIND`](OperatorConfig::KIND).
    type Config: OperatorConfig;
    /// What [`forward`](Operator::forward) takes: `Tensor<R>` for an operator on a grid.
    type Input;
    /// What [`forward`](Operator::forward) returns.
    type Output;

    /// A freshly initialised operator on `device`, drawn from the device's RNG.
    fn init(config: &Self::Config, device: &Device) -> Self;

    /// The operator applied to `x`.
    fn forward(&self, x: Self::Input) -> Self::Output;

    /// The operator with spectral layer `layer` keeping `modes` per spatial axis (counted
    /// as [`FNOConfig::modes`]), the weights unchanged: the incremental mode schedule's hook
    /// (library CM1.7f). `None`, the default, for an operator without spectral layers.
    ///
    /// # Panics
    /// As the implementation, e.g. [`FNO::with_layer_modes`].
    fn try_with_layer_modes(self, layer: usize, modes: &[usize]) -> Option<Self>
    where
        Self: Sized,
    {
        let _ = (layer, modes);
        None
    }

    /// Spectral layer `layer`'s weight on the host, for the incremental gradient criterion
    /// (library CM1.7f): each corner's real part, then each imaginary part, `[in, out,
    /// stored..]` in f32. `None`, the default, for an operator without such a layer, or a
    /// separable one.
    fn layer_spectral_weights(&self, layer: usize) -> Option<Vec<ArrayD<f32>>> {
        let _ = layer;
        None
    }
}

/// An operator on a grid, as the current training stack takes them: channels-last
/// `[B, *spatial, C]` in, `[B, *spatial, C_out]` out, both rank `R` (CONVENTIONS §1).
/// Implemented for every such [`Operator`].
pub trait GridOperator<const R: usize>: Operator<Input = Tensor<R>, Output = Tensor<R>> {}

impl<const R: usize, M: Operator<Input = Tensor<R>, Output = Tensor<R>>> GridOperator<R> for M {}

impl<const R: usize> Operator for FNO<R> {
    type Config = FNOConfig;
    type Input = Tensor<R>;
    type Output = Tensor<R>;

    /// [`FNOConfig::init`].
    ///
    /// # Panics
    /// If `config.modes.len() != R - 2`.
    fn init(config: &FNOConfig, device: &Device) -> Self {
        config.init::<R>(device)
    }

    /// [`FNO::forward`].
    ///
    /// # Panics
    /// As [`FNO::forward`].
    fn forward(&self, x: Tensor<R>) -> Tensor<R> {
        FNO::forward(self, x)
    }

    /// [`FNO::with_layer_modes`].
    fn try_with_layer_modes(self, layer: usize, modes: &[usize]) -> Option<Self> {
        Some(self.with_layer_modes(layer, modes))
    }

    /// Layer `layer`'s corners; `None` for a separable layer.
    ///
    /// # Panics
    /// If there is no Fourier layer `layer`.
    fn layer_spectral_weights(&self, layer: usize) -> Option<Vec<ArrayD<f32>>> {
        let conv = self.layer(layer);
        if conv.is_separable() {
            return None;
        }
        let host = |t: &Tensor<R>| {
            ArrayD::from_shape_vec(IxDyn(&t.dims()), t.to_data().iter::<f32>().collect())
                .expect("a tensor's values fill its shape")
        };
        let corners = conv.corner_weights();
        Some(
            corners
                .iter()
                .map(|(re, _)| host(re))
                .chain(corners.iter().map(|(_, im)| host(im)))
                .collect(),
        )
    }
}

/// A second operator for the tests of the generic stack: one pointwise `Linear` from the
/// data channels to one output channel.
#[cfg(test)]
pub(crate) mod pointwise {
    // see `models/fno/mod.rs`: Burn's `#[derive(Config)]` writes `field: field`
    #![allow(clippy::redundant_field_names)]

    use burn::{
        config::Config,
        module::Module,
        nn::{Linear, LinearConfig},
        tensor::{Device, Tensor},
    };

    use super::Operator;
    use crate::neural_operators::models::registry::OperatorConfig;

    /// [`Pointwise`]'s hyperparameters.
    #[derive(Config, Debug)]
    pub(crate) struct PointwiseConfig {
        /// Input channels.
        pub data_channels: usize,
    }

    /// `y[.., 0] = w · x[.., :] + b` at every grid point.
    #[derive(Module, Debug)]
    pub(crate) struct Pointwise<const R: usize> {
        linear: Linear,
    }

    impl OperatorConfig for PointwiseConfig {
        const KIND: &'static str = "pointwise";
    }

    impl<const R: usize> Operator for Pointwise<R> {
        type Config = PointwiseConfig;
        type Input = Tensor<R>;
        type Output = Tensor<R>;

        fn init(config: &PointwiseConfig, device: &Device) -> Self {
            Self {
                linear: LinearConfig::new(config.data_channels, 1).init(device),
            }
        }

        fn forward(&self, x: Tensor<R>) -> Tensor<R> {
            self.linear.forward(x)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use burn::tensor::TensorData;

    use super::{
        pointwise::{Pointwise, PointwiseConfig},
        *,
    };
    use crate::neural_operators::{
        data::loaders::{base_dataset::DatasetConfig, burgers::BurgersConfig},
        models::predict::predict_host,
        optim::gauss_newton::params,
        runs::RunDir,
        training::{
            config::TrainingConfig,
            fixtures::{tiny_dataset, tiny_model_cfg},
            trainer::{build_components, train_components},
        },
    };

    fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    /// The trait's `forward` is the FNO's own, bit for bit. (Seeded `init` is not compared
    /// here: Flex's RNG is process-wide, so another test drawing in parallel changes the
    /// weights. `tests/fno_bit_identity.rs` shows it: its runs build through `M::init`
    /// and match `main`.)
    /// Library CM1.7f: the incremental hooks are `None` on an operator without spectral
    /// layers; on the FNO they are `with_layer_modes` and the corners, re then im.
    #[test]
    fn spectral_hooks_default_to_none_and_reach_the_fno() {
        let device = Device::default();
        let pointwise = <Pointwise<3> as Operator>::init(&PointwiseConfig::new(1), &device);
        assert!(pointwise.layer_spectral_weights(0).is_none());
        assert!(pointwise.try_with_layer_modes(0, &[1]).is_none());

        let cfg = tiny_model_cfg().with_max_modes(Some(vec![3]));
        let fno = <FNO<3> as Operator>::init(&cfg, &device);
        let parts = fno.layer_spectral_weights(0).expect("an FNO's layer 0");
        let corners = fno.layer(0).corner_weights();
        assert_eq!(parts.len(), 2 * corners.len());
        let host = |t: &Tensor<3>| values(t.clone());
        assert_eq!(
            parts[0].iter().copied().collect::<Vec<_>>(),
            host(&corners[0].0)
        );
        assert_eq!(
            parts[1].iter().copied().collect::<Vec<_>>(),
            host(&corners[0].1)
        );
        let x = Tensor::<3>::from_data(
            TensorData::new((0..16).map(|i| (i as f32 * 0.3).sin()).collect(), [2, 8, 1]),
            &device,
        );
        let hooked = fno.clone().try_with_layer_modes(0, &[3]).unwrap();
        assert_eq!(
            values(hooked.forward(x.clone())),
            values(fno.with_layer_modes(0, &[3]).forward(x))
        );
        let separable = <FNO<3> as Operator>::init(&cfg.with_separable(Some(true)), &device);
        assert!(separable.layer_spectral_weights(0).is_none());
    }

    #[test]
    fn fno_through_the_trait_is_the_fno() {
        let device = Device::default();
        let direct = <FNO<3> as Operator>::init(&tiny_model_cfg(), &device);
        let x = Tensor::<3>::from_data(
            TensorData::new((0..16).map(|i| (i as f32 * 0.3).sin()).collect(), [2, 8, 1]),
            &device,
        );
        assert_eq!(
            values(direct.forward(x.clone())),
            values(Operator::forward(&direct, x))
        );
        assert_eq!(
            <<FNO<3> as Operator>::Config as OperatorConfig>::KIND,
            "fno"
        );
    }

    /// A model that is not the FNO trains through the generic stack, checkpoints, reloads
    /// from its run directory and predicts: the reloaded and checkpointed models are the
    /// trained one.
    #[test]
    fn a_second_operator_trains_checkpoints_and_reloads() {
        let root = std::env::temp_dir().join(format!("sciml_rs_pointwise_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_cfg = PointwiseConfig::new(1);
        let train_cfg = TrainingConfig::new()
            .with_epochs(2)
            .with_batch_size(2)
            .with_test_batch_size(2);
        let device = Device::default().autodiff();
        let components = build_components::<Pointwise<3>, 3, 2, _>(
            &model_cfg,
            &train_cfg,
            tiny_dataset(4),
            tiny_dataset(2),
            &device,
        );
        let run = RunDir::create(&root, "pointwise").unwrap();
        let data_cfg = BurgersConfig::new(
            DatasetConfig {
                n_train: 4,
                n_test: 2,
            },
            1,
        );
        run.save_configs(&model_cfg, &train_cfg, &data_cfg).unwrap();
        let (model, metrics) = train_components(
            components,
            None,
            &train_cfg,
            &device,
            &run,
            Some(1),
            None,
            None,
        );
        assert_eq!(metrics.len(), 2);
        assert!(metrics.iter().all(|m| m.test_l2.is_finite()));
        run.save_weights(&model).unwrap();

        let plain = Device::default();
        let loaded: Pointwise<3> = run.load_model(&plain).unwrap();
        let ck = run.checkpoint_of::<Pointwise<3>>(&plain).unwrap().unwrap();
        assert_eq!(ck.state.next_epoch, 2);
        let trained = values(params(&model).to_flat());
        assert_eq!(trained, values(params(&loaded).to_flat()));
        assert_eq!(trained, values(params(&ck.model).to_flat()));

        let inputs = tiny_dataset(3).inputs().mapv(|v| v as f32);
        let pred = predict_host::<3>(&loaded, inputs.view(), 2, &plain);
        assert_eq!(pred.shape(), &[3, 8]);
        let _ = fs::remove_dir_all(&root);
    }
}
