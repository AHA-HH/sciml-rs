//! Checkpoint and resume on the plain optimiser path.

use super::*;

/// The brief's resume test: 6 epochs, checkpoints every 2, killed in the third epoch
/// and resumed from the checkpoint after the second. Every `metrics.csv` row (but
/// `epoch_time_s`) and the final weights equal the uninterrupted run's, bit for bit on
/// flex.
#[test]
fn resumed_run_matches_uninterrupted_run() {
    let root = temp_root("resume");
    let train_cfg = TrainingConfig::new()
        .with_epochs(6)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(5);
    let device = Device::default().autodiff();
    let build = || {
        // partial last batch
        tiny_components(&train_cfg, 5, &device)
    };
    // one initial model for both runs (the device RNG is shared between parallel tests)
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
    save_tiny_configs(&run, &tiny_model_cfg(), &train_cfg);
    interrupt_at(first, &train_cfg, None, &run, 2, 2);
    assert_eq!(run.metrics().unwrap().len(), 3);
    let ck = run.checkpoint_of::<FNO<3>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 2);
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

    let (resumed, uninterrupted) = (run.metrics().unwrap(), straight.metrics().unwrap());
    let epochs = |m: &[EpochMetrics]| m.iter().map(|m| m.epoch).collect::<Vec<_>>();
    assert_eq!(epochs(&resumed), [0, 1, 2, 3, 4, 5]);
    // replication CP0.4b: the point is the fresh run's; a resume writes none
    assert!(straight.initial().unwrap().is_some());
    assert!(run.initial().unwrap().is_none());
    assert_same_metrics(&resumed, &uninterrupted);
    assert_same_weights(&resumed_model, &straight_model);
    let last = run.checkpoint_of::<FNO<3>>(&device).unwrap().unwrap();
    assert_eq!(last.state.next_epoch, 6);
    let _ = fs::remove_dir_all(&root);
}

/// A checkpoint carries Adam's moments and the cosine schedule's position: one more
/// epoch from the reloaded state equals one from the live state, and differs without
/// the moments.
#[test]
fn checkpoint_round_trips_adam_moments_and_cosine_position() {
    let root = temp_root("checkpoint_round_trip");
    let train_cfg = TrainingConfig::new().with_epochs(4).with_batch_size(2);
    let device = Device::default().autodiff();
    let build = || tiny_components(&train_cfg, 5, &device);
    let loader = device_loader::<3, 2, _>(&tiny_dataset(5), &device, 2, None);
    let mut live = build();
    let (model, first) = train_epoch(
        live.model,
        &loader,
        &mut live.optim,
        &mut live.scheduler,
        None,
    );

    let run = RunDir::create(&root, "ck").unwrap();
    save_tiny_configs(&run, &tiny_model_cfg(), &train_cfg);
    let state = CheckpointState {
        next_epoch: 1,
        resumes: 3,
        training_time_s: 1.5,
    };
    run.save_checkpoint(&state, &model, &live.optim, &live.scheduler)
        .unwrap();
    let ck = run.checkpoint_of::<FNO<3>>(&device).unwrap().unwrap();
    assert_eq!(ck.state, state);
    assert!(!ck.optim.is_empty(), "no Adam moments in the checkpoint");
    let mut loaded = build();
    loaded.optim = loaded.optim.load_record(ck.optim);
    loaded.scheduler = loaded.scheduler.load_record(ck.scheduler.clone());

    let (a, ma) = train_epoch(
        model.clone(),
        &loader,
        &mut live.optim,
        &mut live.scheduler,
        None,
    );
    let (b, mb) = train_epoch(
        ck.model,
        &loader,
        &mut loaded.optim,
        &mut loaded.scheduler,
        None,
    );
    assert_eq!(ma.last_lr.to_bits(), mb.last_lr.to_bits());
    assert_ne!(ma.last_lr, first.last_lr, "the schedule did not move on");
    assert_same_weights(&a, &b);

    // the same schedule position without the moments steps differently
    let mut fresh = build();
    fresh.scheduler = fresh.scheduler.load_record(ck.scheduler);
    let (c, _) = train_epoch(model, &loader, &mut fresh.optim, &mut fresh.scheduler, None);
    assert_ne!(weights(&c), weights(&a));
    let _ = fs::remove_dir_all(&root);
}
