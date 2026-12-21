//! Tests of [`GaussNewton`](super::GaussNewton) and its helpers (moved from `step.rs` in
//! replication CP2.6).

use super::*;
use crate::neural_operators::optim::gauss_newton::products::residual_and_gradient;
use crate::neural_operators::optim::gauss_newton::{TINY_WEIGHT_SCALE, deterministic_weights};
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

// --- Preconditioning CK1.1: the output-space step ---

use crate::neural_operators::optim::gauss_newton::cg_dual;

/// `TanhFit` with its exact J v: tanh′(x W + b) times the tangent model's forward
/// x V_W + v_b, so the primal and the output-space system agree to rounding.
struct ExactTanh;

impl LeastSquares<Linear> for ExactTanh {
    type Batch = Data;
    fn residual(&self, model: &Linear, batch: &Data) -> Tensor<1> {
        TanhFit.residual(model, batch)
    }
    fn jvp(&self, model: &Linear, batch: &Data, v: &ParamVec) -> Option<Tensor<1>> {
        let t = model.forward(batch.x.clone()).inner().tanh();
        let tangent = replace(model.clone(), v, false).forward(batch.x.clone());
        Some(flatten(
            (t.clone() * t).neg().add_scalar(1.0) * tangent.inner(),
        ))
    }
}

/// The tiny `Linear(3, 2)` of the tests above, 8 parameters.
fn tiny_linear(device: &Device) -> Linear {
    deterministic_weights(
        LinearConfig::new(3, 2).init(device),
        TINY_WEIGHT_SCALE,
        0.2,
        device,
    )
}

/// CG to a relative residual of 1e-6, without Martens' rule.
fn converged() -> GaussNewtonConfig {
    GaussNewtonConfig::new()
        .with_cg_rel_tol(1e-6)
        .with_cg_progress_tol(0.0)
        .with_cg_max_iters(100)
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// ‖θ_b − θ_a‖ / ‖θ_a − θ₀‖: how far step b lands from step a, relative to a's length.
fn step_gap<M: Module>(theta0: &[f64], a: &M, b: &M) -> f64 {
    let (a, b) = (host(params(a).to_flat()), host(params(b).to_flat()));
    distance(&b, &a) / distance(&a, theta0)
}

/// M = K + cI exactly, for a dense symmetric K on the host: preconditioned CG takes one
/// iteration, and only with the right shift.
struct ExactInverse {
    k: Vec<Vec<f64>>,
}

impl OutputPreconditioner for ExactInverse {
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
        let mut a = self.k.clone();
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += shift;
        }
        tensor(&solve(a, host(r.clone())), &r.device())
    }
}

/// M = diag(K) + cI (Jacobi).
struct Jacobi {
    diagonal: Vec<f64>,
}

impl OutputPreconditioner for Jacobi {
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
        let d: Vec<f64> = self.diagonal.iter().map(|k| k + shift).collect();
        r.clone() / tensor(&d, &r.device())
    }
}

fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(p, q)| p * q).sum())
        .collect()
}

/// K = JJᵀ of `ExactTanh` on `data` (m outputs), on the host.
fn kernel_matrix(model: &Linear, data: &Data, m: usize) -> Vec<Vec<f64>> {
    let j = explicit_jacobian(&ExactTanh, model, data, m);
    j.iter().map(|row| matvec(&j, row)).collect()
}

#[test]
fn cg_dual_solves_the_shifted_system_with_and_without_a_preconditioner() {
    let device = Device::default();
    // K = H diag(1, 2, …, 8) H with the Householder reflection H = I − 2wwᵀ/‖w‖²
    let w: Vec<f64> = (0..8).map(|i| 1.0 + 0.3 * i as f64).collect();
    let ww: f64 = w.iter().map(|x| x * x).sum();
    let h = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * w[i] * w[j] / ww;
    let k: Vec<Vec<f64>> = (0..8)
        .map(|i| {
            (0..8)
                .map(|j| (0..8).map(|l| h(i, l) * (l + 1) as f64 * h(l, j)).sum())
                .collect()
        })
        .collect();
    let shift = 0.5;
    let kernel = |v: &Tensor<1>| tensor(&matvec(&k, &host(v.clone())), &device);
    let y_star = wave(8, 0.4);
    let b: Vec<f64> = matvec(&k, &y_star)
        .iter()
        .zip(&y_star)
        .map(|(ky, y)| ky + shift * y)
        .collect();
    let b = tensor(&b, &device);
    let cfg = CgConfig {
        rel_tol: 1e-6,
        progress_tol: 0.0,
        ..CgConfig::default()
    };
    let error = |y: Tensor<1>| distance(&host(y), &y_star);

    let plain = cg_dual(kernel, shift, &b, None, &cfg);
    assert_eq!(plain.stop, CgStop::Converged);
    assert!(error(plain.x) < 1e-4);
    assert_eq!(plain.iterates.last().unwrap().iteration, plain.iterations);

    let jacobi = Jacobi {
        diagonal: (0..8).map(|i| k[i][i]).collect(),
    };
    let pre = cg_dual(kernel, shift, &b, Some(&jacobi), &cfg);
    assert_eq!(pre.stop, CgStop::Converged);
    assert!(error(pre.x) < 1e-4);

    let exact = ExactInverse { k: k.clone() };
    let one = cg_dual(kernel, shift, &b, Some(&exact), &cfg);
    assert_eq!((one.stop, one.iterations), (CgStop::Converged, 1));
    assert!(error(one.x) < 1e-4);

    let zero = cg_dual(kernel, shift, &b.zeros_like(), None, &cfg);
    assert_eq!((zero.stop, zero.iterations), (CgStop::ZeroRhs, 0));
}

/// The acceptance with exact products: the dual step equals the primal one at full CG
/// convergence, with fewer outputs than parameters (m = 6 < 8) and more (m = 12), at μ = 0
/// and μ > 0, at λ = 1 and 1e-3; and its passes are the rule's.
#[test]
fn the_dual_step_equals_the_primal_step_with_exact_products() {
    let device = Device::default().autodiff();
    let theta0 = host(params(&tiny_linear(&device)).to_flat());
    let cases = [3, 6]
        .into_iter()
        .flat_map(|n| [(1.0, 0.0), (1.0, 0.1), (1e-3, 0.0), (1e-3, 0.1)].map(|(l, mu)| (n, l, mu)));
    for (n, lambda, mu) in cases {
        let data = linear_data(n, &device);
        let cfg = converged().with_lambda_init(lambda).with_weight_decay(mu);
        let (primal, p) =
            GaussNewton::new(cfg.clone()).step(tiny_linear(&device), &ExactTanh, &data);
        let dual_cfg = cfg.with_solve(Some(Solve::Dual));
        let (dual, d) = GaussNewton::new(dual_cfg).step(tiny_linear(&device), &ExactTanh, &data);
        let case = format!("m = {}, λ = {lambda}, μ = {mu}", 2 * n);
        assert_eq!(p.cg_stop, CgStop::Converged, "{case}");
        assert_eq!(d.cg_stop, CgStop::Converged, "{case}");
        assert!(p.accepted && d.accepted, "{case}");
        let gap = step_gap(&theta0, &primal, &dual);
        let rho = (d.rho - p.rho).abs() / p.rho.abs();
        let phi = (d.phi_after - p.phi_after).abs() / p.phi_after;
        println!("{case}: step gap {gap:.1e}, ρ {rho:.1e}, Φ {phi:.1e}");
        // f32 rounding times κ: up to 8.9e-5 at λ = 1e-3, m = 12, where K is singular
        assert!(gap < 1e-3, "{case}: step gap {gap}");
        assert!(rho < 1e-4, "{case}: ρ {} vs {}", d.rho, p.rho);
        assert!(phi < 1e-4, "{case}: Φ {} vs {}", d.phi_after, p.phi_after);
        assert_eq!(d.lambda_next, p.lambda_next, "{case}");
        // the gradient, Jθ at μ > 0, CG's products, the final iterate's step and Φ (it is
        // taken), its J p
        assert_eq!(d.accepted_iteration, Some(d.cg_iterations), "{case}");
        let jtheta = usize::from(mu > 0.0);
        let forward = 1 + 2 * jtheta + 3 * d.cg_iterations + 1 + 1 + 2;
        let passes = (d.forward_passes, d.backward_passes);
        assert_eq!(passes, (forward, 1 + d.cg_iterations + 1), "{case}");
    }
}

/// The output preconditioner reaches the step: with M = K + cI exactly, the dual step takes
/// one CG iteration and equals the unpreconditioned one, so the step passes c.
#[test]
fn a_preconditioned_dual_step_equals_the_unpreconditioned_one() {
    let device = Device::default().autodiff();
    let data = linear_data(6, &device);
    let theta0 = host(params(&tiny_linear(&device)).to_flat());
    let cfg = converged()
        .with_weight_decay(0.1)
        .with_solve(Some(Solve::Dual));
    let (plain, p) = GaussNewton::new(cfg.clone()).step(tiny_linear(&device), &ExactTanh, &data);
    let exact = ExactInverse {
        k: kernel_matrix(&tiny_linear(&device), &data, 12),
    };
    let (pre, e) = GaussNewton::new(cfg).step_chunked_with(
        tiny_linear(&device),
        &ExactTanh,
        std::slice::from_ref(&data),
        Some(&exact),
    );
    assert_eq!((e.cg_stop, e.cg_iterations), (CgStop::Converged, 1));
    assert!(p.cg_iterations > 1, "{}", p.cg_iterations);
    let gap = step_gap(&theta0, &plain, &pre);
    assert!(gap < 1e-4, "step gap {gap}");
}

/// A dual step over chunks is the dual step over the whole batch, up to f32 summation order.
#[test]
fn a_chunked_dual_step_equals_the_whole_batch_step() {
    let device = Device::default().autodiff();
    let data = linear_data(6, &device);
    let chunks = [rows(&data, 0, 2), rows(&data, 2, 4)];
    let theta0 = host(params(&tiny_linear(&device)).to_flat());
    let cfg = converged()
        .with_weight_decay(0.1)
        .with_solve(Some(Solve::Dual));
    let (whole, w) = GaussNewton::new(cfg.clone()).step(tiny_linear(&device), &ExactTanh, &data);
    let (chunked, c) =
        GaussNewton::new(cfg).step_chunked(tiny_linear(&device), &ExactTanh, &chunks);
    let counts = |r: &GnStep| {
        (
            r.accepted,
            r.cg_iterations,
            r.forward_passes,
            r.backward_passes,
        )
    };
    assert_eq!(counts(&w), counts(&c));
    let gap = step_gap(&theta0, &whole, &chunked);
    assert!(gap < 1e-4, "step gap {gap}");
    assert!(close(w.phi_after, c.phi_after, 1e-4) && (w.rho - c.rho).abs() < 1e-3);
}

/// `None` and `Some(Solve::Primal)` are today's step, bit for bit.
#[test]
fn primal_and_none_take_the_same_step() {
    let device = Device::default().autodiff();
    let data = linear_data(6, &device);
    let (a, ra) = GaussNewton::new(converged()).step(tiny_linear(&device), &ExactTanh, &data);
    let primal = converged().with_solve(Some(Solve::Primal));
    let (b, rb) = GaussNewton::new(primal).step(tiny_linear(&device), &ExactTanh, &data);
    assert_eq!(ra, rb);
    assert_eq!(
        params(&a).to_flat().into_data(),
        params(&b).to_flat().into_data()
    );
}

/// A config saved before CK1.1 has no `solve` and loads with the primal solve; the dual one
/// round-trips.
#[test]
fn a_config_without_solve_loads_with_the_primal_solve() {
    let saved = GaussNewtonConfig::new().with_cg_max_iters(7).to_string();
    let old = saved.replace("\"solve\": null", "\"unused\": null");
    assert_ne!(saved, old, "the saved config names solve: {saved}");
    let cfg = GaussNewtonConfig::load_binary(old.as_bytes()).unwrap();
    assert_eq!((cfg.solve, cfg.cg_max_iters), (None, 7));
    let dual = GaussNewtonConfig::new().with_solve(Some(Solve::Dual));
    let back = GaussNewtonConfig::load_binary(dual.to_string().as_bytes()).unwrap();
    assert_eq!(back.solve, Some(Solve::Dual));
}

#[test]
#[should_panic(expected = "needs the dual solve")]
fn an_output_preconditioner_needs_the_dual_solve() {
    let device = Device::default().autodiff();
    let data = linear_data(3, &device);
    let jacobi = Jacobi {
        diagonal: vec![1.0; 6],
    };
    let _ = GaussNewton::new(converged()).step_chunked_with(
        tiny_linear(&device),
        &ExactTanh,
        std::slice::from_ref(&data),
        Some(&jacobi),
    );
}

#[test]
#[should_panic(expected = "primal solve only")]
fn new_rejects_the_hutchinson_diagonal_with_the_dual_solve() {
    let _ = GaussNewton::new(
        GaussNewtonConfig::new()
            .with_solve(Some(Solve::Dual))
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 }),
    );
}
