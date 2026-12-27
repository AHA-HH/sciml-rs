//! The operator trait (library CM0.3; proposal §6.1, decision D4): what the training
//! stack needs from a model, so that the trainer, evaluation, inference, checkpoints, the
//! run directory and the Gauss–Newton residual work for any operator, not only the
//! [`FNO`].
//!
//! D4 (signed off 2026-11-24): a generic trait with associated config and input types,
//! static dispatch, no trait objects. The one exception, since CM0.8: an optional
//! capability (the spectral layers) is returned as `&mut dyn`, so the trait need not grow a
//! type per capability. Saving and loading need nothing here: every Burn [`Module`] saves to
//! Burnpack, and every [`Config`] to JSON.

use burn::{config::Config, module::Module, tensor::Device, tensor::Tensor};
use ndarray::ArrayD;

use crate::neural_operators::models::{
    fno::{FNO, FNOConfig},
    uno::{UNO, UNOConfig},
};

/// The config of an [`Operator`]: its [`KIND`](OperatorConfig::KIND) is the name the
/// registry (`models::registry`, CM0.4) knows it by and the `kind` written to
/// `model_cfg.json`. Here beside the trait since CM0.8.
pub trait OperatorConfig: Config + Clone {
    /// The registry name, one of `registry::KINDS`.
    const KIND: &'static str;
}

impl OperatorConfig for FNOConfig {
    const KIND: &'static str = "fno";
}

impl OperatorConfig for UNOConfig {
    const KIND: &'static str = "uno";
}

/// Spectral layers whose retained modes can change and whose weights can be read, the hooks
/// of 2.0.0's incremental training (`training::incremental`).
pub trait SpectralLayers {
    /// Sets spectral layer `layer` to keep `modes` per spatial axis (counted as
    /// [`FNOConfig::modes`]), the weights unchanged.
    ///
    /// # Panics
    /// As the implementation, e.g. [`FNO::with_layer_modes`].
    fn set_layer_modes(&mut self, layer: usize, modes: &[usize]);

    /// Spectral layer `layer`'s weight on the host, for the incremental gradient criterion:
    /// each corner's real part, then each imaginary part, `[in, out, stored..]` in f32.
    /// `None` for a layer without that layout (the FNO's separable one).
    ///
    /// # Panics
    /// As the implementation, e.g. if there is no layer `layer`.
    fn layer_spectral_weights(&self, layer: usize) -> Option<Vec<ArrayD<f32>>>;
}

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

    /// The operator's spectral layers, for the incremental mode schedule (library CM1.7f;
    /// CM0.8). `None`, the default, for an operator without them.
    fn spectral_layers_mut(&mut self) -> Option<&mut dyn SpectralLayers> {
        None
    }
}

/// An operator on a grid, as the current training stack takes them: channels-last
/// `[B, *spatial, C]` in, `[B, *spatial, C_out]` out, both rank `R` (CONVENTIONS §1).
/// Implemented for every such [`Operator`] that is `Sync` (every model here: optimisers
/// CO6.2a's Gauss–Newton step shares a replica's model with its device's thread).
pub trait GridOperator<const R: usize>:
    Operator<Input = Tensor<R>, Output = Tensor<R>> + Sync
{
}

impl<const R: usize, M: Operator<Input = Tensor<R>, Output = Tensor<R>> + Sync> GridOperator<R>
    for M
{
}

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

    /// The FNO itself.
    fn spectral_layers_mut(&mut self) -> Option<&mut dyn SpectralLayers> {
        Some(self)
    }
}

/// The UNO (library CM2.2d): channels-last in and out, as the FNO; no spectral layers for the
/// incremental schedule (`tasks/CM2.2a.md`, question 5).
impl<const R: usize> Operator for UNO<R> {
    type Config = UNOConfig;
    type Input = Tensor<R>;
    type Output = Tensor<R>;

    fn init(config: &UNOConfig, device: &Device) -> Self {
        config.init::<R>(device)
    }

    fn forward(&self, x: Tensor<R>) -> Tensor<R> {
        UNO::forward(self, x)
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

    use super::{Operator, OperatorConfig};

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
        runs::{EpochMetrics, RunDir},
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
    /// Library CM1.7f, CM0.8: no spectral layers on an operator without them; on the FNO,
    /// `set_layer_modes` is `with_layer_modes` and the weights are the corners, re then im.
    #[test]
    fn spectral_layers_default_to_none_and_reach_the_fno() {
        let device = Device::default();
        let mut pointwise = <Pointwise<3> as Operator>::init(&PointwiseConfig::new(1), &device);
        assert!(pointwise.spectral_layers_mut().is_none());

        let cfg = tiny_model_cfg().with_max_modes(Some(vec![3]));
        let fno = <FNO<3> as Operator>::init(&cfg, &device);
        let mut hooked = fno.clone();
        let layers = hooked
            .spectral_layers_mut()
            .expect("an FNO's spectral layers");
        let parts = layers.layer_spectral_weights(0).expect("an FNO's layer 0");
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
        layers.set_layer_modes(0, &[3]);
        let x = Tensor::<3>::from_data(
            TensorData::new((0..16).map(|i| (i as f32 * 0.3).sin()).collect(), [2, 8, 1]),
            &device,
        );
        assert_eq!(
            values(hooked.forward(x.clone())),
            values(fno.with_layer_modes(0, &[3]).forward(x))
        );
        let mut separable = <FNO<3> as Operator>::init(&cfg.with_separable(Some(true)), &device);
        let layers = separable.spectral_layers_mut().unwrap();
        assert!(layers.layer_spectral_weights(0).is_none());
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
        let (model, metrics) =
            train_components(components, None, &device, &run, Some(1), None, None);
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

    /// CM2.2d: a UNO (with a resolution change, 1D) trains through the generic stack, is killed
    /// in its second epoch, resumes from the checkpoint before it to the end, and reloads from
    /// its run directory: the same weights as an uninterrupted run (to a relative 1e-5 off
    /// flex), and the reloaded and checkpointed models are the trained one. No spectral
    /// layers for the incremental schedule.
    #[test]
    fn a_uno_trains_resumes_and_reloads() {
        let root = std::env::temp_dir().join(format!("sciml_rs_uno_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_cfg = UNOConfig::new(
            1,
            1,
            4,
            vec![4, 4],
            vec![vec![2]; 2],
            vec![vec![0.5], vec![2.0]],
        )
        .with_lifting_channels(8)
        .with_projection_channels(8);
        let train_cfg = TrainingConfig::new()
            .with_epochs(3)
            .with_batch_size(2)
            .with_test_batch_size(2);
        let device = Device::default().autodiff();
        let build = || {
            build_components::<UNO<3>, 3, 2, _>(
                &model_cfg,
                &train_cfg,
                tiny_dataset(4),
                tiny_dataset(2),
                &device,
            )
        };
        let whole = build();
        let mut first = build();
        first.model = whole.model.clone();
        let data_cfg = BurgersConfig::new(
            DatasetConfig {
                n_train: 4,
                n_test: 2,
            },
            1,
        );

        let straight = RunDir::create(&root, "straight").unwrap();
        straight
            .save_configs(&model_cfg, &train_cfg, &data_cfg)
            .unwrap();
        let (straight_model, _) =
            train_components(whole, None, &device, &straight, Some(1), None, None);

        let run = RunDir::create(&root, "resumed").unwrap();
        run.save_configs(&model_cfg, &train_cfg, &data_cfg).unwrap();
        let mut kill = |m: &EpochMetrics, _: &UNO<3>| assert!(m.epoch != 1, "killed in epoch 1");
        let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            train_components(first, None, &device, &run, Some(1), None, Some(&mut kill))
        }));
        assert!(killed.is_err(), "the run was not interrupted");
        let ck = run.checkpoint_of::<UNO<3>>(&device).unwrap().unwrap();
        assert_eq!(ck.state.next_epoch, 1);
        run.truncate_metrics(1).unwrap();
        let (mut model, _) =
            train_components(build(), None, &device, &run, Some(1), Some(ck), None);
        assert_eq!(run.metrics().unwrap().len(), 3);
        run.save_weights(&model).unwrap();

        let (trained, straight) = (
            values(params(&model).to_flat()),
            values(params(&straight_model).to_flat()),
        );
        assert!(
            trained
                .iter()
                .zip(&straight)
                .all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1.0))
        );
        let plain = Device::default();
        let loaded: UNO<3> = run.load_model(&plain).unwrap();
        let ck = run.checkpoint_of::<UNO<3>>(&plain).unwrap().unwrap();
        assert_eq!(ck.state.next_epoch, 3);
        assert_eq!(trained, values(params(&loaded).to_flat()));
        assert_eq!(trained, values(params(&ck.model).to_flat()));
        assert!(model.spectral_layers_mut().is_none());

        let inputs = tiny_dataset(3).inputs().mapv(|v| v as f32);
        let pred = predict_host::<3>(&loaded, inputs.view(), 2, &plain);
        assert_eq!(pred.shape(), &[3, 8]);
        let _ = fs::remove_dir_all(&root);
    }
}
