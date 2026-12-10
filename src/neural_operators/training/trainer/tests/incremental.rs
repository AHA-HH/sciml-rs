//! Library CM1.7f: incremental training in `training_loop`.

use super::*;
use crate::neural_operators::{
    models::fno::SpectralLayers,
    training::{
        config::{IncrementalConfig, IncrementalModesConfig, IncrementalResolutionConfig},
        incremental::{IncrementalAlgorithm, IncrementalModes},
    },
};

/// A 2D FNO whose modes are those of `modes`' schedule, as `train_poisson` builds it.
fn incremental_fno(modes: &IncrementalModesConfig) -> FNOConfig {
    let schedule = modes.schedule();
    let mut cfg = FNOConfig::new(schedule.modes(), 1, 1)
        .with_hidden_channels(4)
        .with_n_layers(2);
    cfg.max_modes = Some(schedule.max_modes());
    cfg
}

fn incremental_cfg(epochs: usize, incremental: IncrementalConfig) -> TrainingConfig {
    TrainingConfig::new()
        .with_epochs(epochs)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(3)
        .with_incremental(Some(incremental))
}

/// `model`'s output on a fixed 4 × 4 input.
fn probe(model: &FNO<4>) -> Vec<f32> {
    let device = model.devices()[0].clone();
    let x = Tensor::<1, Int>::arange(0..32, &device)
        .float()
        .mul_scalar(0.37)
        .sin()
        .reshape([2, 4, 4, 1]);
    model
        .valid()
        .forward(x.inner())
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()
}

/// After each epoch layer 0's modes are those of the schedule driven by hand on the run's
/// `train_l2` and the layer-0 weights the observer sees (the weights the run decided on),
/// for both criteria; the other layers keep theirs.
#[test]
fn incremental_modes_follow_the_schedule() {
    let device = Device::default().autodiff();
    let algorithms = [
        // every epoch after the first grows: |Δloss| ≤ 1e9
        IncrementalAlgorithm::LossGap { eps: 1e9 },
        // rounds of two accumulations then a decision; any finite ratio grows
        IncrementalAlgorithm::Grad {
            eps: 2.0,
            buffer: 1,
            max_iter: 2,
        },
    ];
    let expected_growth = [
        vec![[2, 2], [3, 2], [4, 3], [4, 3]],
        vec![[2, 2], [2, 2], [3, 2], [3, 2], [3, 2], [4, 3]],
    ];
    for (algorithm, growth) in algorithms.into_iter().zip(expected_growth) {
        let modes = IncrementalModesConfig::new(algorithm, vec![2, 2], vec![4, 4]);
        let train_cfg = incremental_cfg(
            growth.len(),
            IncrementalConfig::new().with_modes(Some(modes.clone())),
        );
        let components = build_components::<FNO<4>, 4, 3, _>(
            &incremental_fno(&modes),
            &train_cfg,
            tiny_dataset_2d(5),
            tiny_dataset_2d(3),
            &device,
        );
        let mut by_hand: IncrementalModes = modes.schedule();
        let mut seen = Vec::new();
        training_loop(
            components,
            &train_cfg,
            None,
            &mut |m, model: &FNO<4>| {
                let weights = model.layer_spectral_weights(0).unwrap();
                by_hand.update_host(f64::from(m.train_l2), &weights);
                let want = model
                    .clone()
                    .with_layer_modes(0, &by_hand.modes())
                    .with_layer_modes(1, &modes.schedule().modes());
                assert_eq!(probe(model), probe(&want), "epoch {}", m.epoch);
                seen.push([by_hand.n_modes()[0], by_hand.n_modes()[1]]);
            },
            None,
            None,
        );
        assert_eq!(seen, growth);
    }
}

/// `n` 1D samples subsampled at `rate` along the spatial axis, as `regularize` keeps them.
fn subsampled(data: &OperatorDataset<f64>, rate: usize) -> OperatorDataset<f64> {
    let s = ndarray::Slice::new(0, None, rate as isize);
    OperatorDataset::new(
        data.inputs().slice_axis(ndarray::Axis(1), s).to_owned(),
        data.targets().slice_axis(ndarray::Axis(1), s).to_owned(),
    )
}

/// A run at a constant rate 2 is training on the data subsampled by hand, with the
/// pointwise target normaliser's points subsampled with it: train metrics and weights bit
/// for bit. At rates `[2, 1]` stepping every epoch, epoch 0 is that run's and epoch 1 not.
#[test]
fn incremental_resolution_is_training_on_subsampled_data() {
    let device = Device::default().autodiff();
    let normalizer = UnitGaussianNormalizer::fit(tiny_dataset(5).targets());
    let coarse_normalizer = UnitGaussianNormalizer::fit(subsampled(&tiny_dataset(5), 2).targets());
    // the coarse run's normaliser: the fine one's points 0, 2, 4, 6
    let mut record = normalizer.to_record();
    record.mean = record.mean.into_iter().step_by(2).collect();
    record.std = record.std.into_iter().step_by(2).collect();
    record.shape = coarse_normalizer.to_record().shape;
    let coarse_normalizer = UnitGaussianNormalizer::from_record(&record);

    let plain_cfg = TrainingConfig::new()
        .with_epochs(2)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(3);
    let coarse = build_components::<FNO<3>, 3, 2, _>(
        &tiny_model_cfg(),
        &plain_cfg,
        subsampled(&tiny_dataset(5), 2),
        subsampled(&tiny_dataset(3), 2),
        &device,
    );
    let initial = coarse.model.clone();
    let (coarse_model, coarse_metrics) = train_built(
        coarse,
        Some(&coarse_normalizer),
        &plain_cfg,
        &device,
        &mut |_, _| {},
    );

    let run = |rates: Vec<usize>| {
        let train_cfg =
            plain_cfg
                .clone()
                .with_incremental(Some(IncrementalConfig::new().with_resolution(Some(
                    IncrementalResolutionConfig::new(rates).with_epoch_gap(1),
                ))));
        let mut c = tiny_components(&train_cfg, 5, &device);
        c.model = initial.clone();
        train_built(c, Some(&normalizer), &train_cfg, &device, &mut |_, _| {})
    };
    let train_bits = |m: &[EpochMetrics]| {
        m.iter()
            .map(|m| (m.train_mse.to_bits(), m.train_l2.to_bits()))
            .collect::<Vec<_>>()
    };

    let (model, metrics) = run(vec![2]);
    if exact_backend() {
        assert_eq!(train_bits(&metrics), train_bits(&coarse_metrics));
    }
    assert_same_weights(&model, &coarse_model);

    let (_, stepped) = run(vec![2, 1]);
    if exact_backend() {
        assert_eq!(train_bits(&stepped[..1]), train_bits(&coarse_metrics[..1]));
    }
    assert_ne!(train_bits(&stepped[1..]), train_bits(&coarse_metrics[1..]));
}

/// Both schedules, the gradient criterion resumed inside a round (its accumulator in the
/// checkpoint) and after the rate changed: the resumed run equals the uninterrupted one,
/// metrics and weights, bit for bit on flex; the checkpoint carries the schedules.
#[test]
fn incremental_run_resumes_bit_for_bit() {
    let root = temp_root("incr");
    let modes = IncrementalModesConfig::new(
        IncrementalAlgorithm::Grad {
            eps: 2.0,
            buffer: 1,
            max_iter: 2,
        },
        vec![2, 2],
        vec![4, 4],
    );
    let model_cfg = incremental_fno(&modes);
    let train_cfg = incremental_cfg(
        6,
        IncrementalConfig::new()
            .with_modes(Some(modes))
            .with_resolution(Some(
                IncrementalResolutionConfig::new(vec![2, 1]).with_epoch_gap(1),
            )),
    );
    let device = Device::default().autodiff();
    let build = || {
        build_components::<FNO<4>, 4, 3, _>(
            &model_cfg,
            &train_cfg,
            tiny_dataset_2d(5),
            tiny_dataset_2d(3),
            &device,
        )
    };
    let whole = build();
    let mut first = build();
    first.model = whole.model.clone();

    let straight = RunDir::create(&root, "straight").unwrap();
    let (straight_model, _) = train_components(
        whole,
        None,
        &train_cfg,
        &device,
        &straight,
        Some(2),
        None,
        None,
    );

    let run = RunDir::create(&root, "resumed").unwrap();
    save_tiny_configs(&run, &model_cfg, &train_cfg);
    // killed in epoch 4, resumed after epoch 3: inside the second round (epochs 3, 4, 5)
    interrupt_at(first, &train_cfg, None, &run, 2, 4);
    let ck = run.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 4);
    let schedules = ck.incremental.as_ref().expect("the schedules");
    assert_eq!(schedules.modes.as_ref().unwrap().n_modes(), &[3, 2]);
    assert_eq!(schedules.resolution.as_ref().unwrap().rate(), 1);
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    let (resumed_model, _) = train_components(
        build(),
        None,
        &train_cfg,
        &device,
        &run,
        Some(2),
        Some(ck),
        None,
    );

    assert_same_metrics(&run.metrics().unwrap(), &straight.metrics().unwrap());
    assert_same_weights(&resumed_model, &straight_model);
    // the final modes: the same outputs (to a relative 1e-5 off flex)
    let (a, b) = (probe(&resumed_model), probe(&straight_model));
    let tol = if exact_backend() { 0.0 } else { 1e-5 };
    assert!(
        a.iter()
            .zip(&b)
            .all(|(x, y)| (x - y).abs() <= tol * y.abs().max(1.0))
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
#[should_panic(expected = "needs a model with spectral layers")]
fn incremental_modes_on_a_model_without_spectral_layers_panics() {
    use crate::neural_operators::models::operator::pointwise::{Pointwise, PointwiseConfig};
    let modes = IncrementalModesConfig::new(IncrementalAlgorithm::loss_gap(), vec![2], vec![4]);
    let cfg = incremental_cfg(1, IncrementalConfig::new().with_modes(Some(modes)));
    let _ = build_components::<Pointwise<3>, 3, 2, _>(
        &PointwiseConfig::new(1),
        &cfg,
        tiny_dataset(4),
        tiny_dataset(2),
        &Device::default().autodiff(),
    );
}

/// CM0.8: the gradient criterion on a model without spectral layers names the missing
/// layers (before CM0.8 it named a separable layer 0).
#[test]
#[should_panic(expected = "needs a model with spectral layers")]
fn incremental_grad_criterion_on_a_model_without_spectral_layers_panics() {
    use crate::neural_operators::models::operator::pointwise::{Pointwise, PointwiseConfig};
    let modes = IncrementalModesConfig::new(IncrementalAlgorithm::grad(), vec![2], vec![4]);
    let cfg = incremental_cfg(1, IncrementalConfig::new().with_modes(Some(modes)));
    let _ = build_components::<Pointwise<3>, 3, 2, _>(
        &PointwiseConfig::new(1),
        &cfg,
        tiny_dataset(4),
        tiny_dataset(2),
        &Device::default().autodiff(),
    );
}

#[test]
#[should_panic(expected = "not Gauss-Newton or L-BFGS")]
fn incremental_with_gauss_newton_panics() {
    let cfg = incremental_cfg(
        1,
        IncrementalConfig::new().with_resolution(Some(IncrementalResolutionConfig::new(vec![2]))),
    )
    .with_optimizer(Some(OptimizerConfig::GaussNewton(
        crate::neural_operators::optim::gauss_newton::GaussNewtonConfig::new(),
    )));
    let _ = build_components::<FNO<3>, 3, 2, _>(
        &tiny_model_cfg(),
        &cfg,
        tiny_dataset(4),
        tiny_dataset(2),
        &Device::default().autodiff(),
    );
}

#[test]
#[should_panic(expected = "incremental training runs on one device")]
fn incremental_with_replicas_panics() {
    let cfg = incremental_cfg(
        1,
        IncrementalConfig::new().with_resolution(Some(IncrementalResolutionConfig::new(vec![2]))),
    );
    let _ = data_parallel::replicas::<3, 2, _>(&tiny_dataset(4), &[Device::default()], &cfg);
}
