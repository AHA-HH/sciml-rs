//! Phase 10 T1 on a tiny 2D FNO, in the default dtype (f32): the parameter round trip,
//! the explicit-Jacobian oracle for `vjp` and the finite-difference `jvp`, and the
//! adjoint check. The measured errors are printed (`-- --nocapture`) for the phase
//! README's Results row. Preconditioning CK1.1 adds the output-space step against the primal.

mod gauss_newton_common;

use burn::prelude::*;
use gauss_newton_common::*;
use sciml_rs::neural_operators::{
    models::fno::FNO,
    optim::gauss_newton::{LeastSquares, ParamVec, adjoint_error, jvp, params, with_params},
};

#[test]
fn params_round_trip_the_fno_bit_for_bit() {
    let device = Device::default();
    let model = tiny_fno(&device);
    let p = params(&model);
    let bits = |v: &ParamVec| -> Vec<u32> {
        v.to_flat()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    let back = with_params(model.clone(), &p);
    assert_eq!(bits(&params(&back)), bits(&p));
    // the round-tripped model computes exactly what the original does
    let x = batch(&device).inputs;
    assert_eq!(
        back.forward(x.clone()).into_data(),
        model.forward(x).into_data()
    );
}

#[test]
fn vjp_and_finite_difference_jvp_match_the_explicit_jacobian() {
    let device = Device::default().autodiff();
    let model = tiny_fno(&device);
    let errors = oracle_errors(&model, &batch(&device));
    println!(
        "f32 tiny FNO: P = {}, m = {}; vjp vs Jᵀu {:.2e}, finite-difference jvp vs J v {:.2e}",
        errors.n_params,
        B * S * S,
        errors.vjp,
        errors.jvp
    );
    assert!(errors.vjp < 1e-5, "vjp error {}", errors.vjp);
    assert!(errors.jvp < 1e-3, "jvp error {}", errors.jvp);
}

/// `RelResidual` with a sign-flipped "exact" J v.
struct FlippedJvp;

impl LeastSquares<FNO<4>> for FlippedJvp {
    type Batch = Batch;
    fn residual(&self, model: &FNO<4>, batch: &Batch) -> Tensor<1> {
        RelResidual.residual(model, batch)
    }
    fn jvp(&self, model: &FNO<4>, batch: &Batch, v: &ParamVec) -> Option<Tensor<1>> {
        Some(jvp(&RelResidual, model, batch, v, None).neg())
    }
}

#[test]
fn adjoint_error_is_small_and_a_wrong_jvp_is_caught() {
    let device = Device::default().autodiff();
    let model = tiny_fno(&device);
    let data = batch(&device);
    let theta = params(&model);
    let mut worst: f64 = 0.0;
    for k in 0..4 {
        let u = from_host(&wave(B * S * S, 0.4 + k as f64), &device);
        let v = theta.from_flat_like(from_host(&wave(theta.numel(), 2.6 + k as f64), &device));
        worst = worst.max(adjoint_error(&RelResidual, &model, &data, &u, &v, None));
        // The error is normalised by ‖u‖ ‖J v‖, so a flip shows as 2 |cos ∠(u, J v)|: test
        // it with u along J v, where a flipped J v gives about 2.
        let along = jvp(&RelResidual, &model, &data, &v, None);
        let bad = adjoint_error(&FlippedJvp, &model, &data, &along, &v, None);
        assert!(bad > 1.5, "a sign-flipped J v must be caught, got {bad}");
    }
    println!("f32 tiny FNO: worst adjoint error over 4 (u, v) pairs {worst:.2e}");
    assert!(worst < 1e-3, "adjoint error {worst}");
}

// --- Phase 10 T2: Gauss–Newton steps on the tiny FNO ---

use sciml_rs::neural_operators::optim::gauss_newton::{CgStop, GaussNewton, GaussNewtonConfig};

#[test]
fn gauss_newton_never_raises_phi_on_an_accepted_step() {
    let device = Device::default().autodiff();
    let data = batch(&device);
    let mut model = tiny_fno(&device);
    let mut gn = GaussNewton::new(GaussNewtonConfig::new());
    let mut accepted = 0;
    for _ in 0..6 {
        let (next, report) = gn.step(model, &RelResidual, &data);
        model = next;
        if report.accepted {
            accepted += 1;
            assert!(
                report.phi_after < report.phi_before,
                "step {}: Φ {} → {}",
                report.step,
                report.phi_before,
                report.phi_after
            );
        } else {
            assert_eq!(report.phi_after, report.phi_before);
        }
        println!(
            "f32 tiny FNO GN step {}: Φ {:.3e} → {:.3e}, ρ {:.3}, λ {:.1e}, CG {}, passes {}F {}B",
            report.step,
            report.phi_before,
            report.phi_after,
            report.rho,
            report.lambda,
            report.cg_iterations,
            report.forward_passes,
            report.backward_passes
        );
    }
    assert!(accepted >= 3, "only {accepted} of 6 steps accepted");
}

#[test]
fn a_rejected_step_leaves_the_weights_unchanged_and_raises_lambda() {
    let device = Device::default().autodiff();
    let data = batch(&device);
    let model = tiny_fno(&device);
    let before = params(&model).to_flat().into_data();
    // With J v sign-flipped the "curvature" is −JᵀJ: with almost no damping CG meets
    // negative curvature at once and offers no candidate, so the step must be rejected.
    let cfg = GaussNewtonConfig::new()
        .with_lambda_init(1e-8)
        .with_weight_decay(0.0);
    let mut gn = GaussNewton::new(cfg);
    let (model, report) = gn.step(model, &FlippedJvp, &data);
    assert_eq!(report.cg_stop, CgStop::NegativeCurvature);
    assert!(!report.accepted);
    assert_eq!(params(&model).to_flat().into_data(), before);
    assert!(report.lambda_next > report.lambda);
    assert_eq!(gn.lambda(), report.lambda_next);
}

// --- optimisers CO6.1: the sharded step on the FNO ---

use burn::module::Module;
use sciml_rs::neural_operators::{models::fno::FNOConfig, optim::gauss_newton::GnStep};
use std::time::Instant;

/// Samples `start..start + len` of `batch`.
fn samples(batch: &Batch, start: usize, len: usize) -> Batch {
    Batch {
        inputs: batch.inputs.clone().narrow(0, start, len),
        targets: batch.targets.clone().narrow(0, start, len),
    }
}

/// Optimisers CO6.1: two steps of `step_sharded` on `tiny_fno` and a replica on the same
/// device, one sample each, against `step_chunked` on the two samples: θ and the counts bit
/// for bit (the products' own checks are `step`'s tests); `FNO<4>` meets the step's bounds.
#[test]
fn a_sharded_fno_step_equals_the_chunked_step() {
    let device = Device::default().autodiff();
    let data = batch(&device);
    let chunks = [samples(&data, 0, 1), samples(&data, 1, 1)];
    let shards = [vec![samples(&data, 0, 1)], vec![samples(&data, 1, 1)]];
    let cfg = GaussNewtonConfig::new().with_adjoint_check_every(1);
    let (mut one, mut two) = (GaussNewton::new(cfg.clone()), GaussNewton::new(cfg));
    let model = tiny_fno(&device);
    let mut sharded = model.clone().fork(&device);
    let mut model = model.fork(&device);
    for step in 0..2 {
        let (next, a) = one.step_chunked(model, &RelResidual, &chunks);
        let (next_sharded, b) = two.step_sharded(
            sharded,
            &[RelResidual, RelResidual],
            &shards,
            std::slice::from_ref(&device),
        );
        (model, sharded) = (next, next_sharded);
        let counts = |s: &GnStep| {
            (
                s.accepted,
                s.cg_iterations,
                s.grad_norm.to_bits(),
                s.step_norm.to_bits(),
                s.forward_passes,
                s.backward_passes,
            )
        };
        assert_eq!(counts(&a), counts(&b), "step {step}");
        assert_eq!(
            params(&sharded).to_flat().into_data(),
            params(&model).to_flat().into_data(),
            "step {step}"
        );
    }
}

/// Optimisers CO6.1 (R11): the host time of a Gauss–Newton step's products on two replicas,
/// threaded (`step_sharded`, its replica's fork included), against the same chunks in turn
/// on one thread (`step_chunked`), on flex: an FNO of width 32, 4 layers and modes 12 at
/// s = 32, a batch of 16 in two chunks of 8, CG fixed at 10 iterations. Prints the median of
/// three steps of each, from the same weights; no timing is asserted. By hand, in release:
/// `cargo test --release --test gauss_newton_fno -- --ignored --nocapture sharded_step_host_time`.
#[test]
#[ignore = "a timing, run by hand in release"]
fn sharded_step_host_time() {
    let device = Device::default().autodiff();
    let (b, s) = (16, 32);
    let targets: Vec<f64> = wave(b * s * s, 1.1).iter().map(|x| 2.0 + x).collect();
    let data = Batch {
        inputs: from_host(&wave(b * s * s, 0.3), &device).reshape([b, s, s, 1]),
        targets: from_host(&targets, &device).reshape([b, s * s]),
    };
    let chunks = [samples(&data, 0, b / 2), samples(&data, b / 2, b / 2)];
    let shards = [
        vec![samples(&data, 0, b / 2)],
        vec![samples(&data, b / 2, b / 2)],
    ];
    let model = FNOConfig::new(vec![12, 12], 1, 1)
        .with_hidden_channels(32)
        .with_n_layers(4)
        .init::<4>(&device);
    let cfg = || {
        GaussNewtonConfig::new()
            .with_cg_max_iters(10)
            .with_cg_rel_tol(0.0)
            .with_cg_progress_tol(0.0)
    };
    // each step from the same weights with a fresh optimiser: the same work every time
    let time = |sharded: bool| {
        let mut runs: Vec<(f64, GnStep, Vec<f64>)> = (0..4)
            .map(|_| {
                let mut gn = GaussNewton::new(cfg());
                let first = model.clone().fork(&device);
                let start = Instant::now();
                let (next, report) = if sharded {
                    let problems = [RelResidual, RelResidual];
                    gn.step_sharded(first, &problems, &shards, std::slice::from_ref(&device))
                } else {
                    gn.step_chunked(first, &RelResidual, &chunks)
                };
                let theta = params(&next);
                let seconds = start.elapsed().as_secs_f64();
                (seconds, report, to_host(theta.to_flat()))
            })
            .skip(1) // the first warms the allocator and caches
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        runs.swap_remove(1)
    };
    let (serial, serial_report, serial_theta) = time(false);
    let (threaded, threaded_report, threaded_theta) = time(true);
    assert_eq!(serial_theta, threaded_theta);
    let passes = serial_report.forward_passes + serial_report.backward_passes;
    assert_eq!(
        passes,
        threaded_report.forward_passes + threaded_report.backward_passes
    );
    println!(
        "flex, s = {s}, batch {b} in 2 chunks, {} CG iterations, {passes} passes: serial \
         {serial:.3} s ({:.4} s a pass), threaded {threaded:.3} s ({:.4} s a pass), \
         serial / threaded {:.2}",
        serial_report.cg_iterations,
        serial / passes as f64,
        threaded / passes as f64,
        serial / threaded
    );
}
// --- Preconditioning CK1.1: the output-space step on the tiny FNO ---

use sciml_rs::neural_operators::optim::gauss_newton::Solve;

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The dual step equals the primal step at full CG convergence, at μ = 0 and μ > 0, at
/// λ = 1 and λ = 1e-3 (more CG iterations). Both use finite-difference J v (the dual J Jᵀ,
/// the primal Jᵀ J), so they agree to the difference noise amplified by the conditioning
/// (5e-4 measured at λ = 1e-3; the J v error is 1.3e-4 above), not to rounding: the exact-J v
/// twin in `optim/gauss_newton/step/tests/dual.rs` agrees to f32 rounding at the same λ.
#[test]
fn the_dual_step_equals_the_primal_step_at_full_convergence() {
    let device = Device::default().autodiff();
    let data = batch(&device);
    let theta0 = to_host(params(&tiny_fno(&device)).to_flat());
    for (lambda, mu) in [(1.0, 0.0), (1.0, 1e-2), (1e-3, 0.0), (1e-3, 1e-2)] {
        let case = format!("λ = {lambda}, μ = {mu}");
        let cfg = GaussNewtonConfig::new()
            .with_lambda_init(lambda)
            .with_weight_decay(mu)
            .with_cg_rel_tol(1e-6)
            .with_cg_progress_tol(0.0)
            .with_cg_max_iters(200);
        let (primal, p) =
            GaussNewton::new(cfg.clone()).step(tiny_fno(&device), &RelResidual, &data);
        let dual_cfg = cfg.with_solve(Some(Solve::Dual));
        let (dual, d) = GaussNewton::new(dual_cfg).step(tiny_fno(&device), &RelResidual, &data);
        assert_eq!(p.cg_stop, CgStop::Converged, "{case}");
        assert_eq!(d.cg_stop, CgStop::Converged, "{case}");
        let (tp, td) = (
            to_host(params(&primal).to_flat()),
            to_host(params(&dual).to_flat()),
        );
        let gap = distance(&td, &tp) / distance(&tp, &theta0);
        let phi = (d.phi_after - p.phi_after).abs() / p.phi_after;
        println!(
            "f32 tiny FNO, {case}: CG {} (primal) and {} (dual) iterations; step gap {gap:.1e}, \
             Φ after {phi:.1e}, ρ {:.4} and {:.4}",
            p.cg_iterations, d.cg_iterations, p.rho, d.rho
        );
        assert!(p.accepted && d.accepted, "{case}");
        assert!(gap < 1e-2, "{case}: step gap {gap}");
        assert!(phi < 1e-2, "{case}: Φ {} vs {}", d.phi_after, p.phi_after);
        assert_eq!(d.lambda_next, p.lambda_next, "{case}");
    }
}
