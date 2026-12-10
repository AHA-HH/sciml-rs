//! Data-parallel training, and the arms that refuse replicas.

use super::*;

/// Two replicas on one device (summed without a collective, so this runs on flex)
/// train as one device does, with a target decoder: every epoch's metrics and the
/// final weights agree to round-off (the gradient sums run in another order).
#[test]
fn two_replicas_train_as_one_device() {
    let train_cfg = TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(9);
    let device = Device::default().autodiff();
    let one = parallel_components(&train_cfg, &device, &[]);
    let mut two = parallel_components(&train_cfg, &device, std::slice::from_ref(&device));
    two.model = one.model.clone();
    let y = UnitGaussianNormalizer::fit(tiny_dataset(7).targets());
    let decoder = FlatDecoder::new(&y, &device);

    let run = |c| training_loop(c, Some(&decoder), &mut |_, _| {}, None, None);
    let ((one_model, one), (two_model, two)) = (run(one), run(two));

    // relative 1e-5, absolute 1e-5 near zero, as `assert_same_weights` on GPU
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-5 * y.abs().max(1.0);
    assert_eq!(one.len(), 3);
    for (a, b) in two.iter().zip(&one) {
        assert_eq!(a.current_lr, b.current_lr);
        for (x, y) in [
            (a.train_mse, b.train_mse),
            (a.train_l2, b.train_l2),
            (a.test_l2, b.test_l2),
        ] {
            assert!(close(x.into(), y.into()), "epoch {}: {x} != {y}", a.epoch);
        }
    }
    for ((name, a), (_, b)) in weights(&two_model).iter().zip(&weights(&one_model)) {
        for (x, y) in a.iter().zip(b) {
            assert!(close((*x).into(), (*y).into()), "{name}: {x} != {y}");
        }
    }
}

/// T1's resume test on a two-replica run: killed in the third epoch and resumed from
/// the first replica's checkpoint, it ends as the uninterrupted two-replica run does,
/// bit for bit on flex.
#[test]
fn resumed_parallel_run_matches_uninterrupted_run() {
    let root = temp_root("parallel_resume");
    let train_cfg = TrainingConfig::new()
        .with_epochs(4)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(5);
    let device = Device::default().autodiff();
    let build = || parallel_components(&train_cfg, &device, std::slice::from_ref(&device));
    let whole = build();
    let mut first = build();
    first.model = whole.model.clone();

    let straight = RunDir::create(&root, "straight").unwrap();
    let (straight_model, _) =
        train_components(whole, None, &device, &straight, Some(2), None, None);

    let run = RunDir::create(&root, "resumed").unwrap();
    save_tiny_configs(&run, &tiny_model_cfg(), &train_cfg);
    interrupt_at(first, None, &run, 2, 2);
    let ck = run.checkpoint_of::<FNO<3>>(&device).unwrap().unwrap();
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    let (resumed_model, _) =
        train_components(build(), None, &device, &run, Some(2), Some(ck), None);

    assert_same_metrics(&run.metrics().unwrap(), &straight.metrics().unwrap());
    assert_same_weights(&resumed_model, &straight_model);
    let _ = fs::remove_dir_all(&root);
}

/// Data-parallel Gauss-Newton is out of scope: replicas with Gauss-Newton panic.
#[test]
#[should_panic(expected = "data-parallel Gauss-Newton is out of scope")]
fn gauss_newton_with_replicas_panics() {
    use crate::neural_operators::{
        optim::gauss_newton::GaussNewtonConfig, training::config::OptimizerConfig,
    };
    let train_cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(2)
        .with_optimizer(Some(OptimizerConfig::GaussNewton(GaussNewtonConfig::new())));
    let device = Device::default().autodiff();
    let c = parallel_components(&train_cfg, &device, std::slice::from_ref(&device));
    let _ = training_loop(c, None, &mut |_, _| {}, None, None);
}

/// Data-parallel L-BFGS is out of scope: replicas with L-BFGS panic.
#[test]
#[should_panic(expected = "data-parallel L-BFGS is out of scope")]
fn lbfgs_with_replicas_panics() {
    use crate::neural_operators::training::config::{LbfgsArm, OptimizerConfig};
    let arm = LbfgsArm::new(burn::optim::LBFGSConfig::new());
    // the full batch of `parallel_components`' 7 samples (D4)
    let train_cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(7)
        .with_optimizer(Some(OptimizerConfig::Lbfgs(arm)));
    let device = Device::default().autodiff();
    let c = parallel_components(&train_cfg, &device, std::slice::from_ref(&device));
    let _ = training_loop(c, None, &mut |_, _| {}, None, None);
}

/// Data-parallel SOAP is untested, so refused: replicas with SOAP panic.
#[test]
#[should_panic(expected = "data-parallel SOAP is out of scope")]
fn soap_with_replicas_panics() {
    let soap = crate::neural_operators::optim::soap::SoapConfig::new();
    let train_cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(2)
        .with_optimizer(Some(OptimizerConfig::Soap(soap)));
    let device = Device::default().autodiff();
    let c = parallel_components(&train_cfg, &device, std::slice::from_ref(&device));
    let _ = training_loop(c, None, &mut |_, _| {}, None, None);
}

/// The squared loss is for the one-device Adam path.
#[test]
#[should_panic(expected = "the squared loss trains on one device")]
fn squared_loss_with_replicas_panics() {
    let train_cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(2)
        .with_loss(Some(TrainLoss::SquaredRelL2));
    let device = Device::default().autodiff();
    let c = parallel_components(&train_cfg, &device, std::slice::from_ref(&device));
    let _ = training_loop(c, None, &mut |_, _| {}, None, None);
}

/// The loop checks the replicas against the components' own config (library CM1.9b4):
/// replicas made under Adam, attached to L-BFGS components, are refused, not trained on
/// one device in silence.
#[test]
#[should_panic(expected = "data-parallel L-BFGS is out of scope")]
fn replicas_of_another_config_are_refused() {
    use crate::neural_operators::training::config::{LbfgsArm, OptimizerConfig};
    let adam = TrainingConfig::new().with_epochs(1).with_batch_size(2);
    let arm = LbfgsArm::new(burn::optim::LBFGSConfig::new());
    let lbfgs = adam
        .clone()
        .with_batch_size(7)
        .with_optimizer(Some(OptimizerConfig::Lbfgs(arm)));
    let device = Device::default().autodiff();
    let mut c = tiny_components(&lbfgs, 7, &device);
    c.replicas = data_parallel::replicas(&tiny_dataset(7), std::slice::from_ref(&device), &adam);
    let _ = training_loop(c, None, &mut |_, _| {}, None, None);
}
