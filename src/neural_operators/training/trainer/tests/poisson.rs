//! A Poisson run end to end, from `.npz` splits on disk, and its resume.

use super::*;

#[test]
fn train_poisson_smoke() {
    let dir = temp_root("train_poisson_smoke");
    let fixture = PoissonFixture::new(&dir);
    let (train, test, normalizers) = fixture.load();

    let train_cfg = TrainingConfig::new()
        .with_epochs(2)
        .with_batch_size(2)
        .with_test_batch_size(2);
    let (_, metrics) = super::train::<FNO<4>, 4, 3, _>(
        train,
        test,
        Some(&normalizers.y),
        &fixture.model_cfg,
        &train_cfg,
        &Device::default().autodiff(),
        &RunDir::create(&dir, "smoke").unwrap(),
    );

    let finite = |metrics: &[EpochMetrics]| {
        for m in metrics {
            assert!(
                m.train_mse.is_finite() && m.train_l2.is_finite() && m.test_l2.is_finite(),
                "{m:?}"
            );
        }
    };
    assert_eq!(metrics.len(), 2);
    finite(&metrics);

    // Phase 9 T1: stop after epoch 1 (its checkpoint written; epoch 2 killed after its
    // metrics row) and resume to epoch 2 through the checkpoint, as train_poisson does
    let device = Device::default().autodiff();
    let run = RunDir::create(&dir, "smoke_resume").unwrap();
    fixture.save_configs(&run, &train_cfg);
    let build = || fixture.components(&train_cfg, &device);
    let decoder = FlatDecoder::new(&normalizers.y, &device);
    interrupt_at(build(), &train_cfg, Some(&decoder), &run, 1, 1);
    let run = RunDir::open(run.path()).unwrap();
    let ck = run
        .checkpoint_of::<FNO<4>>(&device)
        .unwrap()
        .expect("checkpoint after epoch 1");
    assert_eq!(ck.state.next_epoch, 1);
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    let (_, resumed) = train_components(
        build(),
        Some(&normalizers.y),
        &train_cfg,
        &device,
        &run,
        Some(1),
        Some(ck),
        None,
    );
    assert_eq!(resumed.len(), 1);
    let rows = run.metrics().unwrap();
    assert_eq!(rows.iter().map(|m| m.epoch).collect::<Vec<_>>(), [0, 1]);
    finite(&rows);
    let last = run.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert_eq!(last.state.next_epoch, 2);
    let _ = fs::remove_dir_all(&dir);
}
