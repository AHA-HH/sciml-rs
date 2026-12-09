//! The optimisers built in Adam's place: AdamW, 2.0.0's AdamW and SOAP.

use super::*;

/// `optimizer` for 3 epochs in batches of 2, the lr halved every epoch.
fn step_schedule_cfg(optimizer: OptimizerConfig, weight_decay: f32) -> TrainingConfig {
    TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(2)
        .with_weight_decay(weight_decay)
        .with_optimizer(Some(optimizer))
        .with_lr_schedule(Some(LrSchedule::Step { every_epochs: 1 }))
}

/// Proposal §9 (O1): AdamW at weight decay 0 is Adam at weight decay 0 under the same
/// schedule, to f32 round-off; at weight decay 0.1 the two differ (coupled against
/// decoupled), so the test sees which optimiser was built.
#[test]
fn adamw_without_weight_decay_equals_adam() {
    let [(adamw, _), (adam, _)] = trained_pair(
        &step_schedule_cfg(OptimizerConfig::AdamW, 0.0),
        &step_schedule_cfg(OptimizerConfig::Adam, 0.0),
        5,
    );
    for ((name, a), (_, b)) in weights(&adamw).iter().zip(&weights(&adam)) {
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() <= 1e-6 * y.abs().max(1.0),
                "{name}: {x} != {y}"
            );
        }
    }
    let [(adamw, _), (adam, _)] = trained_pair(
        &step_schedule_cfg(OptimizerConfig::AdamW, 0.1),
        &step_schedule_cfg(OptimizerConfig::Adam, 0.1),
        5,
    );
    assert!(weights(&adamw) != weights(&adam), "AdamW trained as Adam");
}

/// Library CM1.7a: `OptimizerConfig::NeuralopAdamW` trains as its optimiser installed by
/// hand in an Adam run's components (bit for bit on flex: the trainer built it with the
/// config's settings), and not as Adam.
#[test]
fn neuralop_adamw_trains_as_built() {
    use crate::neural_operators::optim::adamw::NeuralopAdamWConfig;
    let adamw = NeuralopAdamWConfig::new().with_weight_decay(0.1);
    let cfg = step_schedule_cfg(OptimizerConfig::NeuralopAdamW(adamw.clone()), 0.0);
    let adam_cfg = step_schedule_cfg(OptimizerConfig::Adam, 0.0);
    let device = Device::default().autodiff();
    let build = |cfg: &TrainingConfig| {
        let mut c = tiny_components(cfg, 5, &device);
        c.model = deterministic_weights(c.model, 0.3, &device);
        c
    };
    let mut by_hand = build(&adam_cfg);
    by_hand.optim = adamw.init();
    let run = |c, cfg: &TrainingConfig| training_loop(c, cfg, None, &mut |_, _| {}, None, None);
    let (built, metrics) = run(build(&cfg), &cfg);
    let (by_hand, _) = run(by_hand, &adam_cfg);
    let (adam, _) = run(build(&adam_cfg), &adam_cfg);
    assert!(
        metrics.iter().all(|m| m.train_l2.is_finite()),
        "{metrics:?}"
    );
    assert_same_weights(&built, &by_hand);
    assert!(
        weights(&built) != weights(&adam),
        "2.0.0's AdamW trained as Adam"
    );
}

/// Optimisers CO3.3: a SOAP run (f = 2, so bases refresh inside and across epochs) killed
/// in epoch 2 and resumed from epoch 1's checkpoint ends as the uninterrupted run does,
/// bit for bit on flex; and it is not Adam's run.
#[test]
fn soap_run_resumes_exactly() {
    use crate::neural_operators::optim::soap::SoapConfig;
    let root = temp_root("soap");
    let adam_cfg = TrainingConfig::new()
        .with_epochs(4)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(5);
    let soap = SoapConfig::new().with_precondition_frequency(2);
    let train_cfg = adam_cfg
        .clone()
        .with_optimizer(Some(OptimizerConfig::Soap(soap)));
    let device = Device::default().autodiff();
    let build = |cfg: &TrainingConfig| {
        // partial last batch
        tiny_components(cfg, 5, &device)
    };
    // one initial model for every run (the device RNG is shared between parallel tests)
    let whole = build(&train_cfg);
    let mut first = build(&train_cfg);
    first.model = whole.model.clone();
    let mut adam = build(&adam_cfg);
    adam.model = whole.model.clone();

    let straight = RunDir::create(&root, "straight").unwrap();
    let (straight_model, straight_metrics) = train_components(
        whole,
        None,
        &train_cfg,
        &device,
        &straight,
        Some(1),
        None,
        None,
    );
    let adam_run = RunDir::create(&root, "adam").unwrap();
    let (_, adam_metrics) =
        train_components(adam, None, &adam_cfg, &device, &adam_run, None, None, None);
    assert_ne!(metric_bits(&straight_metrics), metric_bits(&adam_metrics));

    let run = RunDir::create(&root, "resumed").unwrap();
    save_tiny_configs(&run, &tiny_model_cfg(), &train_cfg);
    interrupt_at(first, &train_cfg, None, &run, 1, 2);
    let ck = run.checkpoint_of::<FNO<3>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 2);
    assert!(ck.gn.is_none() && ck.lbfgs.is_none());
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    let (resumed_model, _) = train_components(
        build(&train_cfg),
        None,
        &train_cfg,
        &device,
        &run,
        Some(1),
        Some(ck),
        None,
    );
    assert_same_metrics(&run.metrics().unwrap(), &straight.metrics().unwrap());
    assert_same_weights(&resumed_model, &straight_model);
    let _ = fs::remove_dir_all(&root);
}
