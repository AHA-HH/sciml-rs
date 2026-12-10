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
    let (_, adam) = train_built(adam, Some(&normalizers.y), &device, &mut |_, _| {});
    assert_same_metrics(&metrics[..1], &adam);
    let _ = fs::remove_dir_all(&dir);
}

/// A 3-epoch Gauss-Newton run (hybrid with `adam_epochs`) of `train_poisson_smoke`'s
/// fixture through [`second_order_resumes_exactly`]. Returns the uninterrupted run's
/// metrics, its `gn_steps.csv` lines without the wall times, and its initial model.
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
    let init = fixture.components(&train_cfg, &device).model;

    let straight = second_order_resumes_exactly(&fixture, &dir, &train_cfg, &init, "gn_steps.csv");
    for m in &straight.metrics {
        assert!(m.train_l2.is_finite() && m.test_l2.is_finite(), "{m:?}");
        assert!(m.current_lr > 0.0, "the damping λ is reported: {m:?}");
    }
    // the Gauss-Newton epochs, 2 batches each, one step each
    let steps = 2 * (3 - adam_epochs.unwrap_or(0));
    let passes = straight.run.gn_passes().unwrap().unwrap();
    assert_eq!(passes.steps, steps);
    assert!(passes.backward >= passes.steps, "{passes:?}");
    // one metrics forward per step on top of the optimiser's
    assert_eq!(
        passes.with_metrics_forwards(),
        (passes.forward + steps, passes.backward)
    );
    assert!(straight.run.lbfgs_passes().unwrap().is_none());
    let ck = straight
        .run
        .checkpoint_of::<FNO<4>>(&device)
        .unwrap()
        .unwrap();
    match ck.second_order {
        Some(SecondOrderState::GaussNewton(state)) => assert_eq!(state.step as usize, steps),
        other => panic!("no Gauss-Newton state: {:?}", other.map(|s| s.name())),
    }
    let _ = fs::remove_dir_all(&dir);
    (straight.metrics, straight.step_rows, init)
}
