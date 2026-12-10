//! What `build_components` builds and what it refuses.

use super::*;

#[test]
fn components_take_sample_counts_from_the_datasets() {
    let train_cfg = TrainingConfig::new().with_batch_size(2);
    let c = tiny_components(&train_cfg, 5, &Device::default().autodiff());
    assert_eq!(
        (c.train_loader.num_items(), c.test_loader.num_items()),
        (5, 3)
    );
}

#[test]
fn schedule_and_test_divisor_match_the_data() {
    let (n_train, n_test, epochs) = (5, 3, 2);
    let (lr, min_lr) = (1e-3, 1e-5);
    let train_cfg = TrainingConfig::new()
        .with_epochs(epochs)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_learning_rate(lr)
        .with_min_lr(min_lr);
    let components = build_components::<FNO<3>, 3, 2, _>(
        &tiny_model_cfg(),
        &train_cfg,
        tiny_dataset(n_train),
        tiny_dataset(n_test),
        &Device::default().autodiff(),
    );
    let (model, metrics) = training_loop(components, None, &mut |_, _| {}, None, None);

    // Cosine over N = epochs * ceil(5 / 2) = 6 steps: step k (1-based)
    // gives min + (max - min)(1 + cos((k - 1)π / N)) / 2.
    let n = (epochs * 3) as f64;
    let expected_lr =
        min_lr + 0.5 * (lr - min_lr) * (1.0 + ((n - 1.0) / n * std::f64::consts::PI).cos());
    let last_lr = metrics.last().unwrap().current_lr;
    assert!(
        (last_lr - expected_lr).abs() < 1e-15,
        "{last_lr} != {expected_lr}"
    );

    // test_l2 is the summed relative L2 of the final model over the 3 test
    // samples, divided by 3.
    let loader = DataLoaderBuilder::new(OperatorBatcher::<3, 2>::new())
        .set_device(Device::default())
        .batch_size(2)
        .build(HostItems(tiny_dataset(n_test)));
    let expected = evaluate(&model.valid(), &loader, None);
    let test_l2 = metrics.last().unwrap().test_l2;
    assert!(
        (test_l2 - expected).abs() <= 1e-6 * expected.abs(),
        "{test_l2} != {expected}"
    );
}

#[test]
#[should_panic(expected = "non-empty datasets")]
fn empty_training_set_is_rejected() {
    let _ = tiny_components(&TrainingConfig::new(), 0, &Device::default().autodiff());
}

/// A `train_cfg.json` from before Phase 10 T3 (no `optimizer`) builds Adam components
/// and trains as the same settings given in code, from one initial model.
#[test]
fn old_training_config_trains_as_adam() {
    let old = r#"{"epochs": 2, "batch_size": 2, "test_batch_size": 2,
            "learning_rate": 0.001, "weight_decay": 0.0001, "min_lr": 1e-7, "seed": 42}"#;
    let loaded = TrainingConfig::load_binary(old.as_bytes()).unwrap();
    let given = TrainingConfig::new()
        .with_epochs(2)
        .with_batch_size(2)
        .with_test_batch_size(2);
    let device = Device::default().autodiff();
    let build = |cfg: &TrainingConfig| tiny_components(cfg, 5, &device);
    let a = build(&loaded);
    let mut b = build(&given);
    b.model = a.model.clone();
    assert!(
        a.second_order.is_none(),
        "an old config must train with Adam"
    );
    let (_, a) = train_built(a, None, &device, &mut |_, _| {});
    let (_, b) = train_built(b, None, &device, &mut |_, _| {});
    assert_same_metrics(&a, &b);
}

/// A hybrid run must train both optimisers: `adam_epochs` equal to `epochs` panics.
#[test]
#[should_panic(expected = "0 < adam_epochs < epochs")]
fn hybrid_without_gauss_newton_epochs_panics() {
    use crate::neural_operators::{
        optim::gauss_newton::GaussNewtonConfig, training::config::OptimizerConfig,
    };
    let cfg = TrainingConfig::new()
        .with_epochs(2)
        .with_optimizer(Some(OptimizerConfig::GaussNewton(GaussNewtonConfig::new())))
        .with_adam_epochs(Some(2));
    let _ = tiny_components(&cfg, 5, &Device::default().autodiff());
}

/// Optimisers CO2.5, D4: an L-BFGS config whose batch does not cover the training set is
/// refused when the components are built, before a run writes any file.
#[test]
#[should_panic(expected = "the batch size must cover the training set, got 4 for 5 samples")]
fn lbfgs_mini_batches_panic_at_build() {
    use crate::neural_operators::training::config::{LbfgsArm, OptimizerConfig};
    use burn::optim::LBFGSConfig;
    let cfg = TrainingConfig::new()
        .with_batch_size(4)
        .with_optimizer(Some(OptimizerConfig::Lbfgs(LbfgsArm::new(
            LBFGSConfig::new(),
        ))));
    let _ = tiny_components(&cfg, 5, &Device::default().autodiff());
}

/// Optimisers CO2.5: a resume needs the run's second-order optimiser and its checkpoint's
/// state of one kind, or neither, and names both when they differ.
#[test]
fn resume_second_order_needs_one_kind() {
    use crate::neural_operators::optim::gauss_newton::GaussNewtonConfig;
    use burn::optim::LBFGSConfig;
    let gn = || {
        Some(SecondOrder::GaussNewton(GaussNewton::new(
            GaussNewtonConfig::new(),
        )))
    };
    let lbfgs_state = || {
        Some(SecondOrderState::Lbfgs(
            LBFGSConfig::new().init().to_record(),
        ))
    };
    assert!(resume_second_order(None, None).is_none());
    let resumed = resume_second_order(gn(), gn().map(|g| g.state()));
    assert!(matches!(resumed, Some(SecondOrder::GaussNewton(_))));
    let message = |run: fn() -> Option<SecondOrder>, saved: fn() -> Option<SecondOrderState>| {
        let err = std::panic::catch_unwind(|| {
            resume_second_order(run(), saved());
        })
        .unwrap_err();
        err.downcast_ref::<String>().cloned().unwrap()
    };
    assert_eq!(
        message(gn, lbfgs_state),
        "the run has Gauss-Newton state but its checkpoint has L-BFGS"
    );
    assert_eq!(
        message(gn, || None),
        "the run has Gauss-Newton state but its checkpoint has none"
    );
    assert_eq!(
        message(|| None, lbfgs_state),
        "the run has no second-order state but its checkpoint has L-BFGS"
    );
}
