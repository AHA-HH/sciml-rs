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
    let (_, _, normalizers) = fixture.load();
    let build = || {
        let mut c = fixture.components(&train_cfg, &device);
        c.model = deterministic_weights(c.model, 0.3, &device);
        c
    };
    let (whole, first) = (build(), build());

    let straight = RunDir::create(&dir, "lbfgs_straight").unwrap();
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
    assert!(metrics.iter().all(|m| m.current_lr == 1.0), "{metrics:?}");
    assert!(metrics[2].train_l2 < metrics[0].train_l2, "{metrics:?}");
    let passes = straight.lbfgs_passes().unwrap().unwrap();
    assert_eq!(passes.steps, 3);
    assert_eq!(passes.forward, passes.backward);
    assert!(passes.forward >= 2 * 3, "{passes:?}");
    assert!(straight.gn_passes().unwrap().is_none());
    let ck = straight.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert!(ck.gn.is_none() && ck.lbfgs.is_some());

    let run = RunDir::create(&dir, "lbfgs_resumed").unwrap();
    fixture.save_configs(&run, &train_cfg);
    let decoder = FlatDecoder::new(&normalizers.y, &device);
    // killed in epoch 1 after its metrics row and its step's row, before its checkpoint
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
            StepSinks {
                gn: Box::new(|_| panic!("no Gauss-Newton step in an L-BFGS run")),
                lbfgs: Box::new(|r| run.append_lbfgs_step(r).unwrap()),
            },
            Some((&run, 1)),
            None,
        )
    }));
    assert!(killed.is_err(), "the run was not interrupted");
    let ck = run.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 1);
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    run.truncate_lbfgs_steps(ck.state.next_epoch).unwrap();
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
    // lbfgs_steps.csv as the uninterrupted run's, but for the wall times
    let rows = |r: &RunDir| -> Vec<String> {
        fs::read_to_string(r.path().join("lbfgs_steps.csv"))
            .unwrap()
            .lines()
            .map(|l| l.rsplit_once(',').unwrap().0.to_string())
            .collect()
    };
    assert_eq!(rows(&run).len(), 4, "a header and three steps");
    if exact_backend() {
        assert_eq!(rows(&run), rows(&straight));
    }
    let _ = fs::remove_dir_all(&dir);
}
