//! The L-BFGS arm in the trainer: a smoke run and its resume.

use super::*;

/// Optimisers CO2.1: an L-BFGS run of `train_poisson_smoke`'s fixture, full batch,
/// writes `metrics.csv` and one `lbfgs_steps.csv` row per epoch, and checkpoints its
/// state (and no Gauss-Newton state); killed in epoch 1 and resumed from epoch 0's
/// checkpoint, it ends as the uninterrupted run does, bit for bit on flex.
#[test]
fn lbfgs_smoke_run_resumes_exactly() {
    use crate::neural_operators::training::config::{LbfgsArm, OptimizerConfig};
    use burn::optim::{LBFGSConfig, LineSearchFn};
    let dir = temp_root("lbfgs");
    let fixture = PoissonFixture::new(&dir);
    let arm = LbfgsArm::new(
        LBFGSConfig::new()
            .with_max_iter(3)
            .with_history_size(5)
            .with_line_search_fn(LineSearchFn::StrongWolfe),
    );
    let train_cfg = TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(POISSON_N_TRAIN)
        .with_test_batch_size(2)
        .with_optimizer(Some(OptimizerConfig::Lbfgs(arm)));
    let device = Device::default().autodiff();
    let init = deterministic_weights(
        fixture.components(&train_cfg, &device).model,
        TINY_WEIGHT_SCALE,
        TINY_WEIGHT_PHASE,
        &device,
    );

    let straight =
        second_order_resumes_exactly(&fixture, &dir, &train_cfg, &init, "lbfgs_steps.csv");
    let metrics = &straight.metrics;
    assert!(metrics.iter().all(|m| m.current_lr == 1.0), "{metrics:?}");
    assert!(metrics[2].train_l2 < metrics[0].train_l2, "{metrics:?}");
    assert_eq!(straight.step_rows.len(), 4, "a header and three steps");
    let passes = straight.run.lbfgs_passes().unwrap().unwrap();
    assert_eq!(passes.steps, 3);
    assert_eq!(passes.forward, passes.backward);
    assert!(passes.forward >= 2 * 3, "{passes:?}");
    assert!(straight.run.gn_passes().unwrap().is_none());
    let ck = straight
        .run
        .checkpoint_of::<FNO<4>>(&device)
        .unwrap()
        .unwrap();
    assert!(matches!(ck.second_order, Some(SecondOrderState::Lbfgs(_))));
    let _ = fs::remove_dir_all(&dir);
}
