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

// --- Preconditioning CK1.2b: output-space runs ---

/// A dual Gauss–Newton config building `kind` (CG capped at 5 iterations).
fn dual_config(
    kind: crate::neural_operators::optim::gauss_newton::OutputPreconditionerConfig,
    batch_size: usize,
) -> TrainingConfig {
    use crate::neural_operators::{
        optim::gauss_newton::{GaussNewtonConfig, Solve},
        training::config::OptimizerConfig,
    };
    let gn = GaussNewtonConfig::new()
        .with_cg_max_iters(5)
        .with_solve(Some(Solve::Dual))
        .with_output_preconditioner(Some(kind));
    TrainingConfig::new()
        .with_epochs(3)
        .with_batch_size(batch_size)
        .with_test_batch_size(2)
        .with_optimizer(Some(OptimizerConfig::GaussNewton(gn)))
}

/// Output-space runs of `train_poisson_smoke`'s fixture (4 samples on the 8 × 8 grid): C4 at
/// full batch and C1 in mini-batches write the dual columns, build on the first step, count
/// the builds in `costs.json`'s source, and resume bit for bit on flex.
#[test]
fn dual_runs_record_their_preconditioner_and_resume_exactly() {
    use crate::neural_operators::optim::gauss_newton::OutputPreconditionerConfig as Kind;
    for (tag, kind, batch_size, products) in [
        ("dual_c4", Kind::Nystrom { columns: 5 }, POISSON_N_TRAIN, 5),
        ("dual_c1", Kind::SineDiagonal { side: 8, probes: 3 }, 2, 3),
    ] {
        let dir = temp_root(tag);
        let fixture = PoissonFixture::new(&dir);
        let train_cfg = dual_config(kind, batch_size);
        let device = Device::default().autodiff();
        let init = fixture.components(&train_cfg, &device).model;
        let straight =
            second_order_resumes_exactly(&fixture, &dir, &train_cfg, &init, "gn_steps.csv");
        let header = &straight.step_rows[0];
        assert!(
            header.ends_with("solve,rhs_jvp,precond_age,precond_rebuilt,construction_products"),
            "{tag}: {header}"
        );
        // the first step builds (age 0); the default D4a rule may rebuild later
        let first = &straight.step_rows[1];
        assert!(
            first.ends_with(&format!(",dual,true,0,true,{products}")),
            "{tag}: {first}"
        );
        let built = straight.run.gn_construction_products().unwrap().unwrap();
        assert!(
            built >= products && built.is_multiple_of(products),
            "{tag}: {built}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

/// C4 is built from one batch's columns: a C4 run below the full batch is refused (the
/// author's decision, 2026-12-21).
#[test]
#[should_panic(expected = "a C4 run trains on the full batch")]
fn c4_below_the_full_batch_is_refused() {
    use crate::neural_operators::optim::gauss_newton::OutputPreconditionerConfig as Kind;
    let dir = temp_root("dual_c4_minibatch");
    let fixture = PoissonFixture::new(&dir);
    let device = Device::default().autodiff();
    let _ = fixture.components(&dual_config(Kind::Nystrom { columns: 5 }, 2), &device);
}

/// C4's training loader keeps the samples' order in every epoch; a run without C4 still
/// shuffles.
#[test]
fn c4s_loader_keeps_the_sample_order() {
    use crate::neural_operators::optim::gauss_newton::OutputPreconditionerConfig as Kind;
    let dir = temp_root("dual_c4_order");
    let fixture = PoissonFixture::new(&dir);
    let device = Device::default().autodiff();
    let epochs = |cfg: &TrainingConfig| -> Vec<Vec<f32>> {
        let c = fixture.components(cfg, &device);
        (0..4)
            .map(|_| {
                let batch = c.train_loader.iter().next().unwrap().unwrap();
                batch
                    .inputs
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap()
            })
            .collect()
    };
    let c4 = epochs(&dual_config(Kind::Nystrom { columns: 5 }, POISSON_N_TRAIN));
    assert!(c4.iter().all(|e| e == &c4[0]));
    let (train, _, _) = fixture.load();
    assert_eq!(c4[0], train.inputs().iter().copied().collect::<Vec<f32>>());
    let shuffled = epochs(&dual_config(
        Kind::SineDiagonal { side: 8, probes: 3 },
        POISSON_N_TRAIN,
    ));
    assert!(
        shuffled.iter().any(|e| e != &shuffled[0]),
        "the loader no longer shuffles"
    );
    let _ = fs::remove_dir_all(&dir);
}
