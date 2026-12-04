//! `train` and `train_components` against the loop and the paths they replaced; the
//! observer, the wall-clock budget and the initial point.

use super::*;

/// Full `training_loop` with the device-resident loaders against the same
/// components with the host loaders from before commit `40fcfd4` swapped in:
/// every metric of every epoch must be exactly equal (same batches, same
/// order, same kernels), as must the trained model's output on flex.
///
/// On the fused GPU backends the output may differ in the last bits: the
/// fuser can compile the two runs' identical op sequences into different
/// kernels (seen on metal: one value 2 ulp apart, exact with fusion off),
/// so there it is compared to a relative 1e-6.
#[test]
fn device_loaders_train_identically_to_host_loaders() {
    let (n_train, n_test) = (7, 3); // partial last batch in both splits
    let train_cfg = TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(11);
    let device = Device::default().autodiff();
    let build = || {
        build_components::<FNO<3>, 3, 2, _>(
            &tiny_model_cfg(),
            &train_cfg,
            tiny_dataset(n_train),
            tiny_dataset(n_test),
            &device,
        )
    };

    // One initial model for both runs: tests run in parallel and share the
    // device RNG, so a second seeded `init` isn't guaranteed to match.
    let device_run = build();
    let mut host = build();
    host.model = device_run.model.clone();

    let (new_model, new) = training_loop(device_run, &train_cfg, None, &mut |_, _| {}, None, None);

    host.train_loader = DataLoaderBuilder::new(OperatorBatcher::<3, 2>::new())
        .set_device(device.clone())
        .batch_size(train_cfg.batch_size)
        .shuffle(train_cfg.seed)
        .build(HostItems(tiny_dataset(n_train)));
    host.test_loader = DataLoaderBuilder::new(OperatorBatcher::<3, 2>::new())
        .set_device(device.clone().inner())
        .batch_size(train_cfg.test_batch_size)
        .build(HostItems(tiny_dataset(n_test)));
    let (old_model, old) = training_loop(host, &train_cfg, None, &mut |_, _| {}, None, None);

    assert_same_metrics(&new, &old);

    let probe = |m: &FNO<3>| -> Vec<f32> {
        let x = tiny_dataset(1);
        let x = Tensor::<3>::from_data(
            TensorData::new(x.inputs().iter().map(|&v| v as f32).collect(), [1, 8, 1]),
            &device.clone().inner(),
        );
        m.valid().forward(x).into_data().iter::<f32>().collect()
    };
    let (new_out, old_out) = (probe(&new_model), probe(&old_model));

    #[cfg(feature = "flex")]
    let exact = device.clone().inner() == Device::flex();
    #[cfg(not(feature = "flex"))]
    let exact = false;

    if exact {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&new_out), bits(&old_out));
    } else {
        for (i, (n, o)) in new_out.iter().zip(&old_out).enumerate() {
            assert!((n - o).abs() <= 1e-6 * o.abs().max(1.0), "[{i}] {n} != {o}");
        }
    }
}

/// `None` against the old `train_burgers` body: no decoding on either side. Both runs
/// start from one initial model (the device RNG is shared between parallel tests).
#[test]
fn train_none_matches_identity_path() {
    let train_cfg = TrainingConfig::new()
        .with_epochs(2)
        .with_batch_size(2)
        .with_test_batch_size(2);
    let device = Device::default().autodiff();
    let build = || tiny_components(&train_cfg, 5, &device);
    let new = build();
    let mut old = build();
    old.model = new.model.clone();

    let (_, new) = train_built(new, None, &train_cfg, &device, &mut |_, _| {});
    let (_, old) = training_loop(old, &train_cfg, None, &mut |_, _| {}, None, None);

    assert_same_metrics(&new, &old);
}

/// One epoch of `train`'s `Some(y)` path on a physical `y_train` (only the
/// prediction decoded) against the old asymmetric path, inlined here as the oracle:
/// `y_train` encoded at load, prediction and target both decoded in training, the
/// prediction only in evaluation. Same initial model and batches, so the metrics differ
/// only by f32 round-off (the target is no longer encoded and decoded).
#[test]
fn train_loss_matches_old_asymmetric_path() {
    let (n_train, n_test) = (5, 3);
    let train_cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(2)
        .with_test_batch_size(2);
    let model_cfg = FNOConfig::new(vec![2, 2], 1, 1)
        .with_hidden_channels(4)
        .with_n_layers(1);
    let physical = tiny_dataset_2d(n_train);
    let y = UnitGaussianNormalizer::fit(physical.targets());
    let encoded = || {
        OperatorDataset::new(
            physical.inputs().clone(),
            y.encode(physical.targets().clone()),
        )
    };
    let device = Device::default().autodiff();
    let build = |train| {
        build_components::<FNO<4>, 4, 3, _>(
            &model_cfg,
            &train_cfg,
            train,
            tiny_dataset_2d(n_test),
            &device,
        )
    };
    let mut old = build(encoded());
    let new = build(physical);
    old.model = new.model.clone();

    let (_, new) = train_built(new, Some(&y), &train_cfg, &device, &mut |_, _| {});

    // The old path: decode both sides in training.
    let loss = LpLoss::new(2, Reduction::Sum);
    let decoder = FlatDecoder::new(&y, &device);
    let mut model = old.model;
    let (mut mse_sum, mut l2_sum, mut n_batches) = (0.0_f32, 0.0_f32, 0);
    for batch in old.train_loader.iter() {
        let batch = batch.expect("dataset error");
        let (out, target) = flatten_pair::<4, 3>(model.forward(batch.inputs), batch.targets);
        let (out, target) = (decoder.decode(out), decoder.decode(target));
        let l2 = loss.rel(out.clone(), target.clone());
        mse_sum += (out.inner() - target.inner())
            .powf_scalar(2.0)
            .mean()
            .into_scalar::<f32>();
        l2_sum += l2.clone().inner().into_scalar::<f32>();
        n_batches += 1;
        let grads = GradientsParams::from_grads(l2.backward(), &model);
        let lr = old.scheduler.step();
        model = old.optim.step(lr, model, grads);
    }
    // ... and the prediction only in evaluation.
    let eval_decoder = FlatDecoder::new(&y, &device.clone().inner());
    let valid = model.valid();
    let mut test_sum = 0.0_f32;
    for batch in old.test_loader.iter() {
        let batch = batch.expect("dataset error");
        let (out, target) = flatten_pair::<4, 3>(valid.forward(batch.inputs), batch.targets);
        test_sum += loss
            .rel(eval_decoder.decode(out), target)
            .into_scalar::<f32>();
    }

    let close = |name: &str, new: f32, old: f32| {
        assert!(
            (new - old).abs() <= 1e-6 * old.abs(),
            "{name}: {new} != {old}"
        );
    };
    let m = &new[0];
    close("train_mse", m.train_mse, mse_sum / n_batches as f32);
    close("train_l2", m.train_l2, l2_sum / n_train as f32);
    close("test_l2", m.test_l2, test_sum / n_test as f32);
}

/// `train` writes one `metrics.csv` row per epoch through the observer, and the
/// rows read back as exactly the metrics it returns.
#[test]
fn metrics_csv_holds_every_epoch() {
    let root = temp_root("metrics_csv");
    let train_cfg = TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(2)
        .with_test_batch_size(2);
    let run = RunDir::create(&root, "live").unwrap();
    let (_, metrics) = train::<FNO<3>, 3, 2, _>(
        tiny_dataset(5),
        tiny_dataset(3),
        None,
        &tiny_model_cfg(),
        &train_cfg,
        &Device::default().autodiff(),
        &run,
    );
    let written = run.metrics().unwrap();
    let epochs = |m: &[EpochMetrics]| m.iter().map(|m| m.epoch).collect::<Vec<_>>();
    assert_eq!(epochs(&written), [0, 1, 2]);
    assert_eq!(metric_bits(&written), metric_bits(&metrics));
    let _ = fs::remove_dir_all(&root);
}

/// A budget of 0 s stops after the first epoch and checkpoints it as the last; resumed
/// from that checkpoint the run trains nothing more. A budget that is never reached
/// trains every epoch.
#[test]
fn time_budget_stops_after_the_epoch_that_reaches_it() {
    let root = temp_root("time_budget");
    let device = Device::default().autodiff();
    let cfg = |budget: f64| {
        TrainingConfig::new()
            .with_epochs(3)
            .with_batch_size(2)
            .with_test_batch_size(2)
            .with_time_budget_s(Some(budget))
    };
    let build = |train_cfg: &TrainingConfig| tiny_components(train_cfg, 5, &device);
    let run = RunDir::create(&root, "budget").unwrap();
    let stopped = cfg(0.0);
    save_tiny_configs(&run, &tiny_model_cfg(), &stopped);
    let (_, metrics) = training_loop(
        build(&stopped),
        &stopped,
        None,
        &mut |_, _| {},
        Some((&run, 10)),
        None,
    );
    assert_eq!(metrics.len(), 1);
    let ck = run.checkpoint_of::<FNO<3>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 1);

    let (_, resumed) = training_loop(
        build(&stopped),
        &stopped,
        None,
        &mut |_, _| {},
        None,
        Some(ck),
    );
    assert!(resumed.is_empty(), "{resumed:?}");

    let ample = cfg(1e9);
    let (_, all) = training_loop(build(&ample), &ample, None, &mut |_, _| {}, None, None);
    assert_eq!(all.len(), 3);
    let _ = fs::remove_dir_all(&root);
}

/// The console line: the metrics alone, the epoch time among them (since Phase 5 T4;
/// before, a `| total=` suffix repeated it).
#[test]
fn default_observer_prints_the_metrics() {
    let m = EpochMetrics {
        epoch: 4,
        train_mse: 0.5,
        train_l2: 0.25,
        test_l2: 0.125,
        current_lr: 1e-3,
        epoch_time_s: Some(1.234567),
    };
    assert_eq!(
        epoch_line(&m),
        "EpochMetrics { epoch: 4, train_mse: 0.5, train_l2: 0.25, test_l2: 0.125, \
         current_lr: 0.001, epoch_time_s: Some(1.234567) }"
    );
}

/// `train_components` writes `initial.json`: the test metric of the initial model, as
/// `evaluate` gives it, before the first step. Its metrics (returned and in `metrics.csv`)
/// and weights equal a run without the point (`training_loop`) bit for bit: the
/// evaluation touches neither the training loader's shuffle nor any state.
#[test]
fn initial_point_is_written_and_changes_nothing_else() {
    let root = temp_root("initial");
    let train_cfg = TrainingConfig::new()
        .with_epochs(2)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_seed(3);
    let device = Device::default().autodiff();
    let build = || tiny_components(&train_cfg, 5, &device);
    let with = build();
    let mut without = build();
    without.model = with.model.clone();
    let expected = evaluate(&with.model.valid(), &with.test_loader, None);

    let run = RunDir::create(&root, "initial").unwrap();
    let (with_model, with_metrics) =
        train_components(with, None, &train_cfg, &device, &run, None, None, None);
    let (without_model, without_metrics) =
        training_loop(without, &train_cfg, None, &mut |_, _| {}, None, None);

    let initial = run.initial().unwrap().expect("initial.json written");
    let written = run.metrics().unwrap();
    let _ = fs::remove_dir_all(&root);
    // f32 precision: serde_json (no `float_roundtrip`) may read the f64 back an ulp off
    assert_eq!(initial.test_metric as f32, expected);
    assert_eq!(initial.train_loss, None);
    assert!(initial.eval_time_s.is_some_and(|t| t >= 0.0));
    assert_same_metrics(&written, &without_metrics);
    assert_same_metrics(&with_metrics, &without_metrics);
    assert_same_weights(&with_model, &without_model);
}
