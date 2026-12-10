//! Gauss-Newton and the hybrid arm in the trainer: smoke runs and their resume.

use super::*;

/// A Gauss-Newton run of `train_poisson_smoke`'s fixture writes `metrics.csv` and one
/// `gn_steps.csv` row per step, and checkpoints its state; stopped in its second epoch
/// and resumed from the first epoch's checkpoint, it ends as the uninterrupted run
/// does, bit for bit on flex.
#[test]
fn gauss_newton_smoke_run_resumes_exactly() {
    let (_, rows, _) = gn_smoke_run_resumes_exactly(None, "gn_smoke");
    assert_eq!(rows.len(), 7, "a header and six steps");
}

/// A hybrid run (Phase 10 T5) trains its first `adam_epochs` with Adam, as an Adam run of
/// that many epochs does, then Gauss-Newton; killed in its first Gauss-Newton epoch
/// and resumed from the Adam epoch's checkpoint, it ends as the uninterrupted run does.
#[test]
fn hybrid_smoke_run_switches_and_resumes_exactly() {
    let (metrics, rows, init) = gn_smoke_run_resumes_exactly(Some(1), "hybrid_smoke");
    // two Gauss-Newton epochs of two steps, labelled with epochs 1 and 2
    assert_eq!(rows.len(), 5, "a header and four steps");
    assert!(rows[1..].iter().all(|r| !r.starts_with("0,")), "{rows:?}");

    // epoch 0 is an Adam run of one epoch, from the same initial model
    let dir = temp_root("hybrid_adam");
    let fixture = PoissonFixture::new(&dir);
    let adam_cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(2)
        .with_test_batch_size(2);
    let (train, test, normalizers) = fixture.load();
    let device = Device::default().autodiff();
    let mut adam =
        build_components::<FNO<4>, 4, 3, _>(&fixture.model_cfg, &adam_cfg, train, test, &device);
    adam.model = init;
    let (_, adam) = train_built(
        adam,
        Some(&normalizers.y),
        &adam_cfg,
        &device,
        &mut |_, _| {},
    );
    assert_same_metrics(&metrics[..1], &adam);
    let _ = fs::remove_dir_all(&dir);
}

/// A 3-epoch Gauss-Newton run (hybrid with `adam_epochs`) of `train_poisson_smoke`'s
/// fixture, uninterrupted and killed in epoch 1 then resumed from epoch 0's checkpoint:
/// both must agree, bit for bit on flex. Returns the uninterrupted run's metrics, its
/// `gn_steps.csv` lines without the wall times, and its initial model.
fn gn_smoke_run_resumes_exactly(
    adam_epochs: Option<usize>,
    tag: &str,
) -> (Vec<EpochMetrics>, Vec<String>, FNO<4>) {
    use crate::neural_operators::{
        optim::gauss_newton::GaussNewtonConfig, training::config::OptimizerConfig,
    };
    let dir = temp_root(tag);
    let fixture = PoissonFixture::new(&dir);
    let gn = GaussNewtonConfig::new()
        .with_cg_max_iters(5)
        .with_adjoint_check_every(2);
    let train_cfg = TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(2)
        .with_test_batch_size(2)
        .with_optimizer(Some(OptimizerConfig::GaussNewton(gn)))
        .with_adam_epochs(adam_epochs);
    let device = Device::default().autodiff();
    let (_, _, normalizers) = fixture.load();
    let build = || fixture.components(&train_cfg, &device);
    let whole = build();
    let init = whole.model.clone();
    let mut first = build();
    first.model = init.clone();

    let straight = RunDir::create(&dir, "gn_straight").unwrap();
    fixture.save_configs(&straight, &train_cfg);
    let (straight_model, metrics) = train_components(
        whole,
        Some(&normalizers.y),
        &train_cfg,
        &device,
        &straight,
        Some(1),
        None,
        None,
    );
    assert_eq!(metrics.len(), 3);
    for m in &metrics {
        assert!(m.train_l2.is_finite() && m.test_l2.is_finite(), "{m:?}");
        assert!(m.current_lr > 0.0, "the damping λ is reported: {m:?}");
    }
    // the Gauss-Newton epochs, 2 batches each, one step each
    let steps = 2 * (3 - adam_epochs.unwrap_or(0));
    let passes = straight.gn_passes().unwrap().unwrap();
    assert_eq!(passes.steps, steps);
    assert!(passes.backward >= passes.steps, "{passes:?}");
    // one metrics forward per step on top of the optimiser's
    assert_eq!(
        crate::neural_operators::training::gn::training_passes(&passes),
        (passes.forward + steps, passes.backward)
    );
    let ck = straight.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert_eq!(ck.gn.expect("Gauss-Newton state").step as usize, steps);

    let run = RunDir::create(&dir, "gn_resumed").unwrap();
    fixture.save_configs(&run, &train_cfg);
    let decoder = FlatDecoder::new(&normalizers.y, &device);
    // killed in epoch 1 after its metrics row and its steps' rows, before its checkpoint
    let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_loop(
            first,
            &train_cfg,
            Some(&decoder),
            &mut |m, _| {
                run.append_metrics(m).unwrap();
                if m.epoch == 1 {
                    panic!("simulated interruption in epoch 1");
                }
            },
            StepSinks::gn(|r| run.append_gn_step(r).unwrap()),
            Some((&run, 1)),
            None,
        )
    }));
    assert!(killed.is_err(), "the run was not interrupted");
    let ck = run.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 1);
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    run.truncate_gn_steps(ck.state.next_epoch).unwrap();
    let (resumed_model, _) = train_components(
        build(),
        Some(&normalizers.y),
        &train_cfg,
        &device,
        &run,
        Some(1),
        Some(ck),
        None,
    );
    assert_same_metrics(&run.metrics().unwrap(), &straight.metrics().unwrap());
    assert_same_weights(&resumed_model, &straight_model);
    // gn_steps.csv as the uninterrupted run's, but for the wall times
    let rows = |r: &RunDir| -> Vec<String> {
        fs::read_to_string(r.path().join("gn_steps.csv"))
            .unwrap()
            .lines()
            .map(|l| l.rsplit_once(',').unwrap().0.to_string())
            .collect()
    };
    let (resumed_rows, straight_rows) = (rows(&run), rows(&straight));
    assert_eq!(resumed_rows.len(), straight_rows.len());
    if exact_backend() {
        assert_eq!(resumed_rows, straight_rows);
    }
    let _ = fs::remove_dir_all(&dir);
    (metrics, straight_rows, init)
}
