//! Tests of [`GaussNewton`](super::GaussNewton) and its helpers (moved from `step.rs` in
//! replication CP2.6).

use super::sharded::Replicas;
use super::*;
use crate::neural_operators::optim::gauss_newton::products::residual_and_gradient;
use crate::neural_operators::optim::gauss_newton::{
    CgResult, TINY_WEIGHT_SCALE, deterministic_weights,
};
use burn::nn::{Linear, LinearConfig};

fn wave(n: usize, phase: f64) -> Vec<f64> {
    (0..n).map(|i| (i as f64 * 0.37 + phase).sin()).collect()
}

fn tensor(values: &[f64], device: &Device) -> Tensor<1> {
    let v: Vec<f32> = values.iter().map(|x| *x as f32).collect();
    Tensor::from_floats(v.as_slice(), device)
}

fn host(t: Tensor<1>) -> Vec<f64> {
    t.into_data().convert::<f64>().try_to_vec::<f64>().unwrap()
}

/// Inputs `[n, d_in]`, targets `[n, d_out]`.
struct Data {
    x: Tensor<2>,
    y: Tensor<2>,
}

fn flatten(t: Tensor<2>) -> Tensor<1> {
    let [n, c] = t.dims();
    t.reshape([n * c])
}

/// r = W x + b − y: linear in θ.
struct LinearFit;

impl LeastSquares<Linear> for LinearFit {
    type Batch = Data;
    fn residual(&self, model: &Linear, batch: &Data) -> Tensor<1> {
        flatten(model.forward(batch.x.clone()) - batch.y.clone())
    }
}

/// r = tanh(W x + b) − y.
struct TanhFit;

impl LeastSquares<Linear> for TanhFit {
    type Batch = Data;
    fn residual(&self, model: &Linear, batch: &Data) -> Tensor<1> {
        flatten(model.forward(batch.x.clone()).tanh() - batch.y.clone())
    }
}

/// Inputs sin(0.61 i² + 0.3): unlike a single sinusoid sampled at a fixed step (whose
/// rows span only sin, cos and the constant), these give a full-rank design matrix.
fn linear_data(n: usize, device: &Device) -> Data {
    let x: Vec<f64> = (0..3 * n)
        .map(|i| ((i * i) as f64 * 0.61 + 0.3).sin())
        .collect();
    Data {
        x: tensor(&x, device).reshape([n, 3]),
        y: tensor(&wave(2 * n, 2.1), device)
            .reshape([n, 2])
            .mul_scalar(0.5),
    }
}

/// J by rows on the host: row i is Jᵀeᵢ.
fn explicit_jacobian<P: LeastSquares<Linear, Batch = Data>>(
    problem: &P,
    model: &Linear,
    data: &Data,
    m: usize,
) -> Vec<Vec<f64>> {
    let device = model.weight.val().device().inner();
    (0..m)
        .map(|i| {
            let mut e = vec![0.0; m];
            e[i] = 1.0;
            host(vjp(problem, model, data, &tensor(&e, &device)).to_flat())
        })
        .collect()
}

/// Solves A x = b by Gaussian elimination with partial pivoting (f64, host).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            let (top, bottom) = a.split_at_mut(row);
            for (x, p) in bottom[0][col..].iter_mut().zip(&top[col][col..]) {
                *x -= f * p;
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    x
}

#[test]
fn one_step_solves_linear_least_squares() {
    let device = Device::default().autodiff();
    let model = deterministic_weights(
        LinearConfig::new(3, 2).init(&device),
        TINY_WEIGHT_SCALE,
        0.2,
        &device,
    );
    let data = linear_data(6, &device);
    let m = 12;

    // the normal-equations solution θ* = θ₀ − (JᵀJ)⁻¹ Jᵀr₀, on the host in f64
    let j = explicit_jacobian(&LinearFit, &model, &data, m);
    let p = j[0].len();
    let r0 = host(LinearFit.residual(&model, &data).inner());
    let jtj: Vec<Vec<f64>> = (0..p)
        .map(|a| {
            (0..p)
                .map(|b| (0..m).map(|i| j[i][a] * j[i][b]).sum())
                .collect()
        })
        .collect();
    let jtr: Vec<f64> = (0..p)
        .map(|a| -(0..m).map(|i| j[i][a] * r0[i]).sum::<f64>())
        .collect();
    let delta = solve(jtj, jtr);
    let theta0 = host(params(&model).to_flat());
    let expected: Vec<f64> = theta0.iter().zip(&delta).map(|(t, d)| t + d).collect();

    let mut gn = GaussNewton::new(
        GaussNewtonConfig::new()
            .with_lambda_init(1e-10)
            .with_lambda_min(1e-12)
            .with_weight_decay(0.0)
            .with_cg_rel_tol(1e-6)
            .with_cg_progress_tol(0.0),
    );
    let (model, report) = gn.step(model, &LinearFit, &data);
    assert!(report.accepted);
    let theta1 = host(params(&model).to_flat());
    let err = theta1
        .iter()
        .zip(&expected)
        .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
    assert!(err < 1e-4, "max |θ₁ − θ*| = {err}");
    assert!((report.rho - 1.0).abs() < 1e-3, "ρ = {}", report.rho);
    assert_eq!(report.lambda_next, 1e-12f64.max(1e-10 * 2.0 / 3.0));
    assert!(report.forward_passes > 0 && report.backward_passes > 0);
}

/// A 1 → 8 → 1 tanh network.
#[derive(Module, Debug)]
struct Mlp {
    a: Linear,
    b: Linear,
}

impl Mlp {
    fn new(device: &Device) -> Self {
        let model = Self {
            a: LinearConfig::new(1, 8).init(device),
            b: LinearConfig::new(8, 1).init(device),
        };
        deterministic_weights(model, 0.5, 0.4, device)
    }
}

struct MlpFit;

impl LeastSquares<Mlp> for MlpFit {
    type Batch = Data;
    fn residual(&self, model: &Mlp, batch: &Data) -> Tensor<1> {
        flatten(model.b.forward(model.a.forward(batch.x.clone()).tanh()) - batch.y.clone())
    }
}

/// y = 0.8 sin(1.5 x) on 16 points in [−2, 2].
fn curve(device: &Device) -> Data {
    let x: Vec<f64> = (0..16).map(|i| -2.0 + 4.0 * i as f64 / 15.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.8 * (1.5 * v).sin()).collect();
    Data {
        x: tensor(&x, device).reshape([16, 1]),
        y: tensor(&y, device).reshape([16, 1]),
    }
}

fn phi(model: &Mlp, data: &Data) -> f64 {
    0.5 * squared_norm(&MlpFit.residual(model, data).inner())
}

/// Steps of gradient descent θ ← θ − η Jᵀr until Φ ≤ `tol` (`None` if not within
/// `max_steps`).
fn gd_steps(eta: f64, tol: f64, max_steps: usize, device: &Device) -> Option<usize> {
    let data = curve(device);
    let mut model = Mlp::new(device);
    for step in 0..max_steps {
        if phi(&model, &data) <= tol {
            return Some(step);
        }
        let (_, g) = residual_and_gradient(&MlpFit, &model, &data);
        let theta = params(&model);
        model = with_params(model, &theta.axpy(-eta, &g));
    }
    None
}

/// Measured once with a 30,000-step cap (Phase 10 README, T2 row): GN reaches
/// Φ ≤ 1e-3 from Φ = 7.5 in 13 steps; gradient descent at its best tested rate
/// (η = 0.01) in 12,458, and not at all at 0.003 or 0.02 (≥ 0.1 diverges). The test
/// keeps a 1,000-step cap on gradient descent to stay fast.
#[test]
fn gauss_newton_beats_gradient_descent_on_a_nonlinear_fit() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let tol = 1e-3;
    let mut model = Mlp::new(&device);
    let mut gn = GaussNewton::new(GaussNewtonConfig::new().with_weight_decay(0.0));
    let mut gn_steps = None;
    for step in 0..20 {
        let (next, report) = gn.step(model, &MlpFit, &data);
        model = next;
        assert!(report.accepted, "step {step} rejected");
        assert!(report.phi_after < report.phi_before);
        // ρ → 1 near the optimum, until f32 rounding of Φ dominates (below ~1e-5)
        if (1e-5..=1e-3).contains(&report.phi_before) {
            assert!(
                (report.rho - 1.0).abs() < 0.2,
                "step {step}: ρ = {}",
                report.rho
            );
        }
        if report.phi_after <= tol && gn_steps.is_none() {
            gn_steps = Some(step + 1);
        }
    }
    let gn_steps = gn_steps.expect("GN reaches the tolerance within 20 steps");
    assert!(gn_steps <= 15, "GN took {gn_steps} steps");
    for eta in [0.003, 0.01, 0.02, 0.03, 0.1] {
        assert_eq!(gd_steps(eta, tol, 1000, &device), None, "η = {eta}");
    }
}

#[test]
fn hutchinson_matches_the_explicit_diagonal_within_sampling_error() {
    let device = Device::default().autodiff();
    let model = deterministic_weights(LinearConfig::new(3, 2).init(&device), 0.4, 0.9, &device);
    let data = linear_data(5, &device);
    let m = 10;
    let probes = 2000;
    let j = explicit_jacobian(&TanhFit, &model, &data, m);
    let estimate = host(hutchinson_diagonal(&TanhFit, &model, &data, m, probes, 7).to_flat());
    for (k, est) in estimate.iter().enumerate() {
        let squares: Vec<f64> = (0..m).map(|i| j[i][k] * j[i][k]).collect();
        let exact: f64 = squares.iter().sum();
        let fourth: f64 = squares.iter().map(|s| s * s).sum();
        let sigma = (2.0 * (exact * exact - fourth) / probes as f64).sqrt();
        assert!(
            (est - exact).abs() <= 5.0 * sigma + 1e-6 * exact.max(1.0),
            "entry {k}: {est} vs {exact} (σ {sigma})"
        );
    }
}

#[test]
fn a_step_after_save_and_load_equals_a_step_without() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let cfg = || {
        GaussNewtonConfig::new()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 })
            .with_precond_every(2)
            .with_adjoint_check_every(2)
    };
    let mut gn = GaussNewton::new(cfg());
    let mut model = Mlp::new(&device);
    // 3 steps with re-estimation every 2: the diagonal saved (from step 2) is the one
    // step 3 uses, so the saved state's copy of it is exercised
    for _ in 0..3 {
        model = gn.step(model, &MlpFit, &data).0;
    }
    let bytes = gn.state().to_bytes();
    let state = GaussNewtonState::from_bytes(&bytes, &device.clone().inner()).unwrap();
    let mut resumed = GaussNewton::from_state(cfg(), state);
    assert_eq!(
        (resumed.lambda(), resumed.steps()),
        (gn.lambda(), gn.steps())
    );

    let (a, report_a) = gn.step(model.clone(), &MlpFit, &data);
    let (b, report_b) = resumed.step(model, &MlpFit, &data);
    assert_eq!(report_a, report_b);
    assert_eq!(
        params(&a).to_flat().into_data(),
        params(&b).to_flat().into_data()
    );
    assert_eq!(gn.state().to_bytes(), resumed.state().to_bytes());
}

/// A problem whose "exact" J v is a quarter of the true one: the curvature is
/// under-estimated 4×, so on a linear residual every CG iterate is 4× its true value.
/// For a CG iterate x, gᵀx = −xᵀG x (Galerkin), so Φ(θ + 4x) − Φ(θ) = 4xᵀG x > 0:
/// every candidate raises Φ.
struct QuarterJvp;

impl LeastSquares<Linear> for QuarterJvp {
    type Batch = Data;
    fn residual(&self, model: &Linear, batch: &Data) -> Tensor<1> {
        LinearFit.residual(model, batch)
    }
    fn jvp(&self, model: &Linear, batch: &Data, v: &ParamVec) -> Option<Tensor<1>> {
        Some(jvp(&LinearFit, model, batch, v, None).mul_scalar(0.25))
    }
}

#[test]
fn a_step_is_rejected_when_no_cg_iterate_lowers_phi() {
    let device = Device::default().autodiff();
    let model = deterministic_weights(
        LinearConfig::new(3, 2).init(&device),
        TINY_WEIGHT_SCALE,
        0.2,
        &device,
    );
    let before = params(&model).to_flat().into_data();
    let mut gn = GaussNewton::new(
        GaussNewtonConfig::new()
            .with_lambda_init(1e-10)
            .with_lambda_min(1e-12)
            .with_weight_decay(0.0)
            .with_cg_progress_tol(0.0),
    );
    let (model, report) = gn.step(model, &QuarterJvp, &linear_data(6, &device));
    assert!(report.cg_iterations > 0);
    assert!(!report.accepted && report.actual_reduction > 0.0);
    assert!(report.rho < 0.0, "ρ = {}", report.rho);
    assert_eq!(params(&model).to_flat().into_data(), before);
    assert!(report.lambda_next > report.lambda);
}

/// Steps `gn` `n` times on `problem`, checking each step's objective evaluations by an
/// [`ObjectiveEvaluations`] fed the reports alone (as `RunDir::curve` is fed `gn_steps.csv`)
/// against the Φ evaluations counted in `select`'s closure, and the warm start it follows
/// against the optimiser's own; returns the reports.
fn check_objective_evaluations<M: Module, P: LeastSquares<M>>(
    gn: &mut GaussNewton,
    mut model: M,
    problem: &P,
    batch: &P::Batch,
    n: usize,
) -> Vec<GnStep> {
    let mut evaluations = ObjectiveEvaluations::default();
    let mut reports = Vec::new();
    for _ in 0..n {
        let warm = gn.state().warm_start.is_some();
        OBJECTIVES.with(|c| c.set(0));
        let (next, s) = gn.step(model, problem, batch);
        model = next;
        let counted = OBJECTIVES.with(Cell::get);
        // the counter's warm start before this step (it resets on step 0 itself)
        assert_eq!(evaluations.warm && s.step > 0, warm, "step {}", s.step);
        let recovered = evaluations.next(s.step, (&s).into());
        // gradient-like calls: one backward pass each, the adjoint check's left out
        let gradient = s.backward_passes - usize::from(s.adjoint_error.is_some());
        assert_eq!(
            recovered,
            Some(StepOracleCalls {
                objective: counted,
                gradient
            }),
            "step {}: {s:?}",
            s.step
        );
        reports.push(s);
    }
    reports
}

// replication CP2.6 (CP2.4a's F1): the rule `RunDir::curve` uses, against real steps
#[test]
fn objective_evaluations_counts_the_steps_phi_evaluations() {
    let device = Device::default().autodiff();
    let mut gn = GaussNewton::new(
        GaussNewtonConfig::new()
            .with_lambda_init(1e-2)
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 3 })
            .with_precond_every(2)
            .with_adjoint_check_every(2),
    );
    let reports =
        check_objective_evaluations(&mut gn, Mlp::new(&device), &MlpFit, &curve(&device), 6);
    // a cold start, then warm ones (step 0 leaves a warm start); the adjoint check on
    // and off
    assert_ne!(reports[0].cg_stop, CgStop::ZeroRhs);
    assert!(reports.iter().any(|s| s.adjoint_error.is_some()));
    assert!(reports.iter().any(|s| s.adjoint_error.is_none()));

    // rejected steps evaluate every kept iterate (more than one evaluation)
    let model = deterministic_weights(
        LinearConfig::new(3, 2).init(&device),
        TINY_WEIGHT_SCALE,
        0.2,
        &device,
    );
    let mut gn = GaussNewton::new(
        GaussNewtonConfig::new()
            .with_lambda_init(1e-10)
            .with_lambda_min(1e-12)
            .with_weight_decay(0.0)
            .with_cg_progress_tol(0.0),
    );
    let rejected =
        check_objective_evaluations(&mut gn, model, &QuarterJvp, &linear_data(6, &device), 2);
    assert!(rejected.iter().all(|s| !s.accepted));
    assert!(rejected.iter().any(|s| s.cg_iterations > 1));
}

// what real steps here do not reach: a ZeroRhs step keeps the warm start, a record with too
// few forward passes, negative curvature with the adjoint check (the restart case is in
// `runs/curve.rs`)
#[test]
fn objective_evaluations_keeps_the_warm_start_through_zero_rhs() {
    let passes = |forward, backward, cg_iterations, cg_stop| StepPasses {
        forward_passes: forward,
        backward_passes: backward,
        cg_iterations,
        cg_stop,
        adjoint_checked: false,
    };
    let calls = |objective, gradient| {
        Some(StepOracleCalls {
            objective,
            gradient,
        })
    };
    let mut e = ObjectiveEvaluations::default();
    // cold: 2 products (3, 1) and 1 evaluation (1, 0), after the gradient (1, 1)
    assert_eq!(e.next(0, passes(8, 3, 2, CgStop::Converged)), calls(1, 3));
    assert_eq!(e.next(1, passes(1, 1, 0, CgStop::ZeroRhs)), calls(0, 1));
    // still warm: 1 iteration and r₀, 2 products
    assert_eq!(e.next(2, passes(8, 3, 1, CgStop::Converged)), calls(1, 3));
    assert_eq!(e.next(3, passes(6, 3, 1, CgStop::Converged)), None);
    // still warm, negative curvature: r₀, 1 iteration and the last product (9, 3); the
    // adjoint check (3, 1) is no oracle call; 1 evaluation; the gradient (1, 1)
    let checked = StepPasses {
        adjoint_checked: true,
        ..passes(14, 5, 1, CgStop::NegativeCurvature)
    };
    assert_eq!(e.next(4, checked), calls(1, 4));
}

#[test]
#[should_panic(expected = "outside the config's bounds")]
fn from_state_rejects_a_bad_lambda() {
    let mut state = GaussNewton::new(GaussNewtonConfig::new()).state().clone();
    state.lambda = f64::NAN;
    let _ = GaussNewton::from_state(GaussNewtonConfig::new(), state);
}

/// Three kept iterates (iterations 1, 2, 3) sharing one vector: `select` sees them only
/// through `phi_at`, which here returns `phis` in call order and counts the calls.
fn select_with(phis: &[f64]) -> (Option<usize>, Option<(usize, f64)>, usize) {
    let x = params(&LinearConfig::new(1, 1).init(&Device::default()));
    let iterates: Vec<CgIterate> = (1..=3)
        .map(|iteration| CgIterate {
            iteration,
            x: x.clone(),
            quadratic: -1.0,
        })
        .collect();
    let mut calls = 0;
    let choice = select(&iterates, 1.0, |_| {
        calls += 1;
        phis[calls - 1]
    });
    let accepted = match choice {
        Selection::Accepted { it, .. } => Some(it.iteration),
        Selection::Rejected { .. } => None,
    };
    let judged = choice.judged().map(|(it, phi)| (it.iteration, phi));
    (accepted, judged, calls)
}

#[test]
fn select_takes_the_last_good_iterate_and_backtracks_only_when_needed() {
    // the last iterate lowers Φ: taken at once, one evaluation
    assert_eq!(select_with(&[0.5]), (Some(3), Some((3, 0.5)), 1));
    // only the second-to-last does: taken after one step back
    assert_eq!(select_with(&[1.2, 0.9]), (Some(2), Some((2, 0.9)), 2));
    // none does: rejected, ρ judged at the last iterate, all three evaluated
    assert_eq!(select_with(&[1.2, 1.1, 1.05]), (None, Some((3, 1.2)), 3));
    // no candidate at all
    let choice = select(&[], 1.0, |_| unreachable!("no iterate to evaluate"));
    assert!(matches!(choice, Selection::Rejected { last: None }));
}

#[test]
fn next_lambda_follows_rho_and_stays_in_bounds() {
    let cfg = GaussNewtonConfig::new()
        .with_lambda_min(0.1)
        .with_lambda_max(10.0);
    let raise = 1.5;
    let lower = cfg.lambda_lower;
    assert_eq!(next_lambda(&cfg, 1.0, false, 0.9), raise); // rejected
    assert_eq!(next_lambda(&cfg, 1.0, true, f64::NAN), raise); // ρ undefined
    assert_eq!(next_lambda(&cfg, 1.0, true, 0.1), raise); // ρ < ¼
    assert_eq!(next_lambda(&cfg, 1.0, true, 0.5), 1.0); // ¼ ≤ ρ ≤ ¾
    assert_eq!(next_lambda(&cfg, 1.0, true, 0.9), lower); // ρ > ¾
    assert_eq!(next_lambda(&cfg, 9.0, false, 0.0), 10.0); // clamped above
    assert_eq!(next_lambda(&cfg, 0.12, true, 0.9), 0.1); // clamped below
}

#[test]
fn state_rejects_bad_bytes() {
    let device = Device::default();
    let bytes = GaussNewton::new(GaussNewtonConfig::new())
        .state()
        .to_bytes();
    assert!(GaussNewtonState::from_bytes(&bytes, &device).is_ok());
    assert!(GaussNewtonState::from_bytes(&bytes[..bytes.len() - 1], &device).is_err());
    let mut long = bytes.clone();
    long.push(0);
    assert!(GaussNewtonState::from_bytes(&long, &device).is_err());
    assert!(GaussNewtonState::from_bytes(b"SCIMLCK1", &device).is_err());
}

/// Rows `start..start + len` of `data`.
fn rows(data: &Data, start: usize, len: usize) -> Data {
    Data {
        x: data.x.clone().narrow(0, start, len),
        y: data.y.clone().narrow(0, start, len),
    }
}

/// `a` and `b` agree to `tol` relative (absolute below 1).
fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

/// Replication CP4.4a: a step over chunks of the batch is the step over the whole batch, up
/// to f32 summation order: every count equal, the values to 1e-4 relative and ρ (a ratio of
/// differences of nearly equal Φ) to 1e-3, for two steps (the second from the first's warm
/// start), with the Hutchinson preconditioner and the adjoint check, on unequal chunks. The
/// same in f64 to round-off: `tests/gauss_newton_chunked_f64.rs`.
#[test]
fn a_chunked_step_equals_the_whole_batch_step() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let chunks = [rows(&data, 0, 7), rows(&data, 7, 5), rows(&data, 12, 4)];
    let cfg = || {
        GaussNewtonConfig::new()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 })
            .with_adjoint_check_every(1)
    };
    let (mut whole, mut chunked) = (GaussNewton::new(cfg()), GaussNewton::new(cfg()));
    let (mut a, mut b) = (Mlp::new(&device), Mlp::new(&device));
    for step in 0..2 {
        let (next_a, ra) = whole.step(a, &MlpFit, &data);
        let (next_b, rb) = chunked.step_chunked(b, &MlpFit, &chunks);
        (a, b) = (next_a, next_b);
        let counts = |r: &GnStep| {
            (
                r.accepted,
                r.accepted_iteration,
                r.cg_iterations,
                r.cg_stop,
                r.forward_passes,
                r.backward_passes,
            )
        };
        assert_eq!(counts(&ra), counts(&rb), "step {step}");
        for (name, x, y) in [
            ("phi_before", ra.phi_before, rb.phi_before),
            ("phi_after", ra.phi_after, rb.phi_after),
            ("grad_norm", ra.grad_norm, rb.grad_norm),
            ("step_norm", ra.step_norm, rb.step_norm),
        ] {
            assert!(close(x, y, 1e-4), "step {step} {name}: {x} vs {y}");
        }
        assert!(
            (ra.rho - rb.rho).abs() <= 1e-3,
            "step {step}: ρ {} vs {}",
            ra.rho,
            rb.rho
        );
        assert_eq!(ra.lambda_next, rb.lambda_next, "step {step}");
        let adjoint = (ra.adjoint_error.unwrap(), rb.adjoint_error.unwrap());
        assert!(adjoint.0 < 1e-3 && adjoint.1 < 1e-3, "{adjoint:?}");
    }
    let (pa, pb) = (host(params(&a).to_flat()), host(params(&b).to_flat()));
    let scale = pa.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for (x, y) in pa.iter().zip(&pb) {
        assert!((x - y).abs() <= 1e-4 * scale, "{x} vs {y}");
    }
}

/// Replication CP4.4a: a config saved before `chunk_size` existed loads unchunked.
#[test]
fn a_config_without_chunk_size_loads() {
    let saved = GaussNewtonConfig::new().with_cg_max_iters(7).to_string();
    let old = saved.replace("\"chunk_size\": null", "\"unused\": null");
    assert_ne!(saved, old, "the saved config names chunk_size: {saved}");
    let cfg = GaussNewtonConfig::load_binary(old.as_bytes()).unwrap();
    assert_eq!((cfg.chunk_size, cfg.cg_max_iters), (None, 7));
}

#[test]
#[should_panic(expected = "chunk_size")]
fn new_rejects_a_chunk_size_of_zero() {
    let _ = GaussNewton::new(GaussNewtonConfig::new().with_chunk_size(Some(0)));
}

// --- optimisers CO6.1: the sharded step ---

/// `Mlp::new`'s weights as `n` models with leaves of their own (`fork`), so that no two
/// share an autodiff graph: the models a sharded step and the one-device step start from, and
/// the replicas [`Replicas`] is checked on.
fn forks(n: usize, device: &Device) -> Vec<Mlp> {
    let model = Mlp::new(device);
    (0..n).map(|_| model.clone().fork(device)).collect()
}

/// A vector's values, compared bit for bit.
fn values(v: &ParamVec) -> TensorData {
    v.to_flat().into_data()
}

/// Optimisers CO6.1 (proposal §9): two replicas on one device, one chunk each, against
/// `step_chunked`'s products on the two chunks: g, J v, the Hutchinson diagonal and every CG
/// iterate bit for bit (every iterate kept: `keep_ratio` 1.01 below 100 iterations).
#[test]
fn sharded_products_equal_the_chunked_ones_bit_for_bit() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let chunks = [rows(&data, 0, 9), rows(&data, 9, 7)];
    let models = forks(3, &device);
    let shards = [vec![rows(&data, 0, 9)], vec![rows(&data, 9, 7)]];
    let on = Replicas::new(&models[1..], &[MlpFit, MlpFit], &shards, None);
    let model = &models[0];

    let (r, g) = residual_and_gradient_chunks(&MlpFit, model, &chunks);
    let (parts, g_sharded) = on.residual_and_gradient();
    assert_eq!(values(&g_sharded), values(&g));
    assert_eq!(concat(parts.clone()).into_data(), r.into_data());

    let v = g.scale(-0.7);
    assert_eq!(
        concat(on.jvp(&v)).into_data(),
        jvp_chunks(&MlpFit, model, &chunks, &v, None).into_data()
    );

    let lengths: Vec<usize> = parts.iter().map(|r| r.dims()[0]).collect();
    assert_eq!(lengths, [9, 7]);
    assert_eq!(
        values(&on.hutchinson(&lengths, 3, 11)),
        values(&hutchinson_chunks(&MlpFit, model, &chunks, 16, 3, 11))
    );

    let cfg = CgConfig {
        max_iters: 30,
        rel_tol: 1e-6,
        progress_tol: 0.0,
        keep_ratio: 1.01,
        ..CgConfig::default()
    };
    let damping = 1e-3;
    let b = g.scale(-1.0);
    let chunked = cg(
        |v| {
            let jv = jvp_chunks(&MlpFit, model, &chunks, v, None);
            vjp_chunks(&MlpFit, model, &chunks, &jv).axpy(damping, v)
        },
        &b,
        None,
        None,
        &cfg,
    );
    let sharded = cg(|v| on.curvature(v).axpy(damping, v), &b, None, None, &cfg);
    assert!(chunked.iterations > 2, "{} iterations", chunked.iterations);
    assert_eq!(
        chunked.iterates.len(),
        chunked.iterations,
        "every iterate kept"
    );
    let summary = |s: &CgResult| {
        (
            s.iterations,
            s.stop,
            s.rel_residual.to_bits(),
            s.ritz.map(|(a, b)| (a.to_bits(), b.to_bits())),
        )
    };
    assert_eq!(summary(&chunked), summary(&sharded));
    assert_eq!(chunked.iterates.len(), sharded.iterates.len());
    for (a, b) in chunked.iterates.iter().zip(&sharded.iterates) {
        assert_eq!(a.iteration, b.iteration);
        assert_eq!(
            a.quadratic.to_bits(),
            b.quadratic.to_bits(),
            "{}",
            a.iteration
        );
        assert_eq!(values(&a.x), values(&b.x), "iteration {}", a.iteration);
    }
}

/// Optimisers CO6.1 (proposal §9): three steps of `step_sharded` on two replicas on one
/// device, one chunk each, against `step_chunked` on the two chunks, with the Hutchinson
/// preconditioner (one estimate reused) and the adjoint check: θ, g's and p's norms, CG's
/// outcome, the passes and the state bit for bit; Φ to 1e-6 relative, ρ to 1e-4 and the
/// adjoint error to 1e-6, as Φ and the adjoint check's inner products are summed per device
/// and then on the host.
#[test]
fn a_sharded_step_equals_the_chunked_step() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let chunks = [rows(&data, 0, 9), rows(&data, 9, 7)];
    let shards = [vec![rows(&data, 0, 9)], vec![rows(&data, 9, 7)]];
    let cfg = || {
        GaussNewtonConfig::new()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 })
            .with_precond_every(2)
            .with_adjoint_check_every(1)
    };
    let (mut one, mut two) = (GaussNewton::new(cfg()), GaussNewton::new(cfg()));
    let [mut model, mut sharded] = forks(2, &device).try_into().unwrap();
    let peers = [device.clone()];
    let (mut phi, mut rho, mut adjoint) = (0.0_f64, 0.0_f64, 0.0_f64);
    for step in 0..3 {
        let (next, a) = one.step_chunked(model, &MlpFit, &chunks);
        let (next_sharded, b) = two.step_sharded(sharded, &[MlpFit, MlpFit], &shards, &peers);
        (model, sharded) = (next, next_sharded);
        assert_eq!(
            values(&params(&sharded)),
            values(&params(&model)),
            "step {step}"
        );
        let exact = |s: &GnStep| {
            (
                s.grad_norm.to_bits(),
                s.step_norm.to_bits(),
                s.predicted_reduction.to_bits(),
                (s.cg_iterations, s.cg_stop, s.cg_rel_residual.to_bits()),
                s.ritz.map(|(a, b)| (a.to_bits(), b.to_bits())),
                (s.accepted, s.accepted_iteration, s.lambda, s.lambda_next),
                (s.forward_passes, s.backward_passes),
            )
        };
        assert_eq!(exact(&a), exact(&b), "step {step}");
        assert_eq!(
            one.state().to_bytes(),
            two.state().to_bytes(),
            "step {step}"
        );
        for (x, y) in [(a.phi_before, b.phi_before), (a.phi_after, b.phi_after)] {
            phi = phi.max((x - y).abs() / x.abs());
        }
        rho = rho.max((a.rho - b.rho).abs());
        adjoint = adjoint.max((a.adjoint_error.unwrap() - b.adjoint_error.unwrap()).abs());
    }
    println!("sharded against chunked: Φ {phi:.1e} relative, ρ {rho:.1e}, adjoint {adjoint:.1e}");
    assert!(phi <= 1e-6, "Φ differs by {phi:e} relative");
    assert!(rho <= 1e-4, "ρ differs by {rho:e}");
    assert!(adjoint <= 1e-6, "the adjoint error differs by {adjoint:e}");
}

/// Optimisers CO6.1: three chunks on two replicas, the second holding two, so the J_dᵀ sum
/// is grouped otherwise than `vjp_chunks`' over the three: two steps against `step_chunked`
/// within f32, at replication CP4.4a's tolerances, the Hutchinson diagonal included. Each
/// step starts both from the chunked run's state (model and optimiser), so that a step's own
/// rounding is measured: chained runs drift apart, as CG carries the grouping's f32
/// rounding into θ (2e-6 after the first step) and ‖g‖ falls tenfold (CI, x86: ‖g‖ 1.3e-4
/// apart at the second step).
#[test]
fn three_chunks_on_two_replicas_match_the_chunked_step() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let chunks = [rows(&data, 0, 7), rows(&data, 7, 5), rows(&data, 12, 4)];
    let shards = [
        vec![rows(&data, 0, 7)],
        vec![rows(&data, 7, 5), rows(&data, 12, 4)],
    ];
    let cfg = || {
        GaussNewtonConfig::new()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 })
            .with_adjoint_check_every(1)
    };
    let mut one = GaussNewton::new(cfg());
    let mut model = Mlp::new(&device);
    let peers = [device.clone()];
    for step in 0..2 {
        let (mut two, sharded) = (one.clone(), model.clone().fork(&device));
        let (next, a) = one.step_chunked(model, &MlpFit, &chunks);
        let (sharded, b) = two.step_sharded(sharded, &[MlpFit, MlpFit], &shards, &peers);
        model = next;
        let counts = |r: &GnStep| {
            (
                r.accepted,
                r.accepted_iteration,
                r.cg_iterations,
                r.cg_stop,
                r.lambda_next,
                r.forward_passes,
                r.backward_passes,
            )
        };
        assert_eq!(counts(&a), counts(&b), "step {step}");
        for (name, x, y) in [
            ("phi_before", a.phi_before, b.phi_before),
            ("phi_after", a.phi_after, b.phi_after),
            ("grad_norm", a.grad_norm, b.grad_norm),
            ("step_norm", a.step_norm, b.step_norm),
        ] {
            assert!(close(x, y, 1e-4), "step {step} {name}: {x} vs {y}");
        }
        assert!(
            (a.rho - b.rho).abs() <= 1e-3,
            "step {step}: ρ {} vs {}",
            a.rho,
            b.rho
        );
        let adjoint = (a.adjoint_error.unwrap(), b.adjoint_error.unwrap());
        assert!(adjoint.0 < 1e-3 && adjoint.1 < 1e-3, "{adjoint:?}");
        let within = |x: Vec<f64>, y: Vec<f64>, what: &str| {
            let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (u, v) in x.iter().zip(&y) {
                assert!(
                    (u - v).abs() <= 1e-4 * scale,
                    "step {step} {what}: {u} vs {v}"
                );
            }
        };
        within(
            host(params(&model).to_flat()),
            host(params(&sharded).to_flat()),
            "θ",
        );
        let diagonal = |gn: &GaussNewton| host(gn.state().diagonal.as_ref().unwrap().1.to_flat());
        within(diagonal(&one), diagonal(&two), "diagonal");
    }
}

/// Optimisers CO6.1 (proposal §14.5): with no other devices `step_sharded` is `step_chunked`,
/// bit for bit.
#[test]
fn one_replica_is_step_chunked() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let chunks = vec![rows(&data, 0, 9), rows(&data, 9, 7)];
    let cfg = || {
        GaussNewtonConfig::new()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 2 })
            .with_adjoint_check_every(1)
    };
    let (mut one, mut two) = (GaussNewton::new(cfg()), GaussNewton::new(cfg()));
    let [a, b] = forks(2, &device).try_into().unwrap();
    let (a, report_a) = one.step_chunked(a, &MlpFit, &chunks);
    let (b, report_b) = two.step_sharded(b, &[MlpFit], &[chunks], &[]);
    assert_eq!(report_a, report_b);
    assert_eq!(values(&params(&a)), values(&params(&b)));
    assert_eq!(one.state().to_bytes(), two.state().to_bytes());
}

#[test]
#[should_panic(expected = "one problem and one chunk list per replica")]
fn step_sharded_needs_a_chunk_list_per_replica() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let mut gn = GaussNewton::new(GaussNewtonConfig::new());
    let _ = gn.step_sharded(
        Mlp::new(&device),
        &[MlpFit, MlpFit],
        &[vec![data]],
        &[device],
    );
}

/// Optimisers CO6.1: the output-space solve is not sharded (until CO6.5), so refused.
#[test]
#[should_panic(expected = "Solve::Dual")]
fn step_sharded_refuses_the_output_space_solve() {
    let device = Device::default().autodiff();
    let data = curve(&device);
    let mut gn = GaussNewton::new(GaussNewtonConfig::new().with_solve(Some(Solve::Dual)));
    let shards = [vec![rows(&data, 0, 9)], vec![rows(&data, 9, 7)]];
    let _ = gn.step_sharded(Mlp::new(&device), &[MlpFit, MlpFit], &shards, &[device]);
}

/// Preconditioning CK1.1: the output-space step.
mod dual;
