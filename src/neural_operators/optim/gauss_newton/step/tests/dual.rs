//! Preconditioning CK1.1: the output-space step against the primal one, on the fixtures of
//! the step's tests (`super`).

use super::*;

use crate::neural_operators::optim::gauss_newton::{cg_dual, dual_oracle_calls};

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

/// A dual step over chunks is the dual step over the whole batch, up to f32 summation order,
/// at the default CG tolerance (1e-4), as `a_chunked_step_equals_the_whole_batch_step`: at
/// `converged()`'s 1e-6, the f32 floor, summation order moved CG's last iteration on CI.
#[test]
fn a_chunked_dual_step_equals_the_whole_batch_step() {
    let device = Device::default().autodiff();
    let data = linear_data(6, &device);
    let chunks = [rows(&data, 0, 2), rows(&data, 2, 4)];
    let theta0 = host(params(&tiny_linear(&device)).to_flat());
    let cfg = GaussNewtonConfig::new()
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

// --- Preconditioning CK1.2a: the preconditioners the optimiser builds ---

/// The dual config with the optimiser building `kind` (μ = 0.1, CG to 1e-6).
fn building(kind: OutputPreconditionerConfig) -> GaussNewtonConfig {
    converged()
        .with_weight_decay(0.1)
        .with_solve(Some(Solve::Dual))
        .with_output_preconditioner(Some(kind))
}

/// CK1.1's passes of a dual step at μ > 0 whose final CG iterate is taken, plus `products`
/// kernel products (3, 1) of a build.
fn dual_passes(s: &GnStep, products: usize) -> (usize, usize) {
    assert_eq!(s.accepted_iteration, Some(s.cg_iterations), "{s:?}");
    let forward = 1 + 2 + 3 * s.cg_iterations + 1 + 1 + 2 + 3 * products;
    (forward, 1 + s.cg_iterations + 1 + products)
}

/// C1 (side 3 on 18 outputs: B = 2) and C4: the building step counts its products, the next
/// reuses the preconditioner, and `output_step` reports both.
#[test]
fn a_dual_step_counts_its_preconditioners_construction() {
    let device = Device::default().autodiff();
    let data = linear_data(9, &device);
    for (kind, products) in [
        (
            OutputPreconditionerConfig::SineDiagonal { side: 3, probes: 4 },
            4,
        ),
        (OutputPreconditionerConfig::Nystrom { columns: 5 }, 5),
    ] {
        let mut gn = GaussNewton::new(building(kind.clone()));
        assert_eq!(gn.output_step(), None);
        let (model, first) = gn.step(tiny_linear(&device), &ExactTanh, &data);
        let built = OutputStep {
            age: 0,
            rebuilt: true,
            construction_products: products,
        };
        assert_eq!(gn.output_step(), Some(built), "{kind:?}");
        let passes = (first.forward_passes, first.backward_passes);
        assert_eq!(passes, dual_passes(&first, products), "{kind:?}");
        let (_, second) = gn.step(model, &ExactTanh, &data);
        let reused = OutputStep {
            age: 1,
            rebuilt: false,
            construction_products: 0,
        };
        assert_eq!(gn.output_step(), Some(reused), "{kind:?}");
        let passes = (second.forward_passes, second.backward_passes);
        assert_eq!(passes, dual_passes(&second, 0), "{kind:?}");
        assert!(first.accepted && second.accepted, "{kind:?}");
    }
}

/// A step after the state's round trip through its bytes equals the uninterrupted one, with
/// C1 and with C4 held under D4a's rule (its references are in the state).
#[test]
fn a_step_after_save_and_load_with_an_output_preconditioner_equals_one_without() {
    let device = Device::default().autodiff();
    let data = linear_data(9, &device);
    for kind in [
        OutputPreconditionerConfig::SineDiagonal { side: 3, probes: 4 },
        OutputPreconditionerConfig::Nystrom { columns: 6 },
    ] {
        let mut gn = GaussNewton::new(building(kind.clone()));
        let mut model = tiny_linear(&device);
        for _ in 0..3 {
            model = gn.step(model, &ExactTanh, &data).0;
        }
        let held = gn
            .state()
            .output
            .as_ref()
            .expect("a preconditioner is held");
        assert!(!held.refresh.references.is_empty(), "{kind:?}");
        let bytes = gn.state().to_bytes();
        let state = GaussNewtonState::from_bytes(&bytes, &device.clone().inner()).unwrap();
        assert_eq!(state.to_bytes(), bytes, "{kind:?}");
        let resumed_held = state.output.as_ref().expect("read back");
        assert_eq!(resumed_held.refresh, held.refresh, "{kind:?}");
        let mut resumed = GaussNewton::from_state(building(kind.clone()), state);
        let (a, report_a) = gn.step(model.clone(), &ExactTanh, &data);
        let (b, report_b) = resumed.step(model, &ExactTanh, &data);
        assert_eq!(report_a, report_b, "{kind:?}");
        assert_eq!(gn.output_step(), resumed.output_step(), "{kind:?}");
        assert_eq!(
            params(&a).to_flat().into_data(),
            params(&b).to_flat().into_data(),
            "{kind:?}"
        );
        assert_eq!(
            gn.state().to_bytes(),
            resumed.state().to_bytes(),
            "{kind:?}"
        );
    }
}

/// A state holding C4 does not resume under a config that builds C1 or none, nor one holding
/// C1 on a 3 × 3 grid under C1 on 4 × 4.
#[test]
fn a_state_with_another_output_preconditioner_is_refused() {
    let device = Device::default().autodiff();
    let data = linear_data(9, &device);
    let held = |kind: OutputPreconditionerConfig| {
        let mut gn = GaussNewton::new(building(kind));
        let _ = gn.step(tiny_linear(&device), &ExactTanh, &data);
        gn.state().clone()
    };
    let c4 = held(OutputPreconditionerConfig::Nystrom { columns: 4 });
    let c1 = held(OutputPreconditionerConfig::SineDiagonal { side: 3, probes: 2 });
    let cases = [
        (
            c4.clone(),
            building(OutputPreconditionerConfig::SineDiagonal { side: 3, probes: 2 }),
        ),
        (c4, converged().with_solve(Some(Solve::Dual))),
        (
            c1,
            building(OutputPreconditionerConfig::SineDiagonal { side: 4, probes: 2 }),
        ),
    ];
    for (state, cfg) in cases {
        let refused = std::panic::catch_unwind(move || GaussNewton::from_state(cfg, state))
            .expect_err("refused");
        let message = refused
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| refused.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        assert!(message.contains("is not the config's"), "{message}");
    }
}

/// A held C4 built on a batch of 18 outputs is rebuilt for a batch of 12.
#[test]
fn a_batch_of_another_size_rebuilds_c4() {
    let device = Device::default().autodiff();
    let mut gn = GaussNewton::new(building(OutputPreconditionerConfig::Nystrom { columns: 4 }));
    let model = gn
        .step(tiny_linear(&device), &ExactTanh, &linear_data(9, &device))
        .0;
    let _ = gn.step(model, &ExactTanh, &linear_data(6, &device));
    let rebuilt = gn.output_step().expect("a preconditioner is built");
    assert!(rebuilt.rebuilt && rebuilt.age == 0, "{rebuilt:?}");
}

/// A config saved before CK1.2a builds no preconditioner; the new fields round-trip.
#[test]
fn a_config_without_the_output_preconditioner_loads() {
    let saved = GaussNewtonConfig::new().with_cg_max_iters(7).to_string();
    let old = saved
        .replace("\"output_preconditioner\": null", "\"unused\": null")
        .replace("\"output_refresh\": null", "\"unused2\": null");
    assert!(!old.contains("output_"), "{old}");
    let cfg = GaussNewtonConfig::load_binary(old.as_bytes()).unwrap();
    assert_eq!(
        (cfg.output_preconditioner, cfg.output_refresh),
        (None, None)
    );
    let new = building(OutputPreconditionerConfig::SineDiagonal {
        side: 4,
        probes: 10,
    })
    .with_output_refresh(Some(Refresh::Every { steps: 10 }));
    let back = GaussNewtonConfig::load_binary(new.to_string().as_bytes()).unwrap();
    assert_eq!(back.output_preconditioner, new.output_preconditioner);
    assert_eq!(back.output_refresh, new.output_refresh);
}

#[test]
#[should_panic(expected = "an output preconditioner needs the dual solve")]
fn new_rejects_an_output_preconditioner_with_the_primal_solve() {
    let _ = GaussNewton::new(
        GaussNewtonConfig::new()
            .with_output_preconditioner(Some(OutputPreconditionerConfig::Nystrom { columns: 4 })),
    );
}

#[test]
#[should_panic(expected = "builds its own output preconditioner")]
fn a_given_preconditioner_and_a_built_one_are_refused_together() {
    let device = Device::default().autodiff();
    let data = linear_data(3, &device);
    let jacobi = Jacobi {
        diagonal: vec![1.0; 6],
    };
    let _ = GaussNewton::new(building(OutputPreconditionerConfig::Nystrom { columns: 2 }))
        .step_chunked_with(
            tiny_linear(&device),
            &ExactTanh,
            std::slice::from_ref(&data),
            Some(&jacobi),
        );
}

#[test]
#[should_panic(expected = "an output refresh needs an output preconditioner")]
fn new_rejects_a_refresh_without_an_output_preconditioner() {
    let _ = GaussNewton::new(
        converged()
            .with_solve(Some(Solve::Dual))
            .with_output_refresh(Some(Refresh::Every { steps: 10 })),
    );
}

// --- Preconditioning CK1.2b: the dual step's oracle calls ---

/// Steps `gn` `n` times on `problem`, checking each step's oracle calls by
/// [`dual_oracle_calls`], fed the report and the build's products alone (as `RunDir::curve` is
/// fed `gn_steps.csv`), against the Φ evaluations counted in the step's `phi_at` and the
/// backward passes less the adjoint check's; returns the reports.
fn check_dual_oracle_calls<P: LeastSquares<Linear, Batch = Data>>(
    gn: &mut GaussNewton,
    mut model: Linear,
    problem: &P,
    data: &Data,
    n: usize,
) -> Vec<GnStep> {
    let rhs_jvp = gn.config().dual_rhs_jvp();
    let mut reports = Vec::new();
    for _ in 0..n {
        OBJECTIVES.with(|c| c.set(0));
        let (next, s) = gn.step(model, problem, data);
        model = next;
        let construction = gn.output_step().map_or(0, |o| o.construction_products);
        let expected = StepOracleCalls {
            objective: OBJECTIVES.with(Cell::get),
            gradient: s.backward_passes - usize::from(s.adjoint_error.is_some()),
        };
        let recovered = dual_oracle_calls((&s).into(), rhs_jvp, construction);
        assert_eq!(recovered, Some(expected), "step {}: {s:?}", s.step);
        reports.push(s);
    }
    reports
}

/// The rule against real dual steps: μ = 0 and μ > 0, C1 and C4 building and reused, the
/// adjoint check on and off, and rejected steps that try every kept iterate.
#[test]
fn dual_oracle_calls_counts_the_steps_phi_evaluations() {
    let device = Device::default().autodiff();
    // 18 outputs: B = 2 samples of side 3 for C1
    let data = linear_data(9, &device);
    let dual = || converged().with_solve(Some(Solve::Dual));
    for cfg in [
        dual(),
        dual().with_weight_decay(0.0).with_adjoint_check_every(2),
        building(OutputPreconditionerConfig::Nystrom { columns: 5 }).with_adjoint_check_every(1),
        building(OutputPreconditionerConfig::SineDiagonal { side: 3, probes: 4 }),
    ] {
        let mut gn = GaussNewton::new(cfg);
        let reports = check_dual_oracle_calls(&mut gn, tiny_linear(&device), &ExactTanh, &data, 3);
        assert!(reports.iter().all(|s| s.accepted), "{reports:?}");
    }

    let mut gn = GaussNewton::new(
        dual()
            .with_lambda_init(1e-10)
            .with_lambda_min(1e-12)
            .with_weight_decay(0.0),
    );
    let rejected = check_dual_oracle_calls(
        &mut gn,
        tiny_linear(&device),
        &QuarterJvp,
        &linear_data(6, &device),
        2,
    );
    assert!(rejected.iter().all(|s| !s.accepted), "{rejected:?}");
    assert!(rejected.iter().any(|s| s.cg_iterations > 1), "{rejected:?}");
}

/// Records the rule cannot explain: forward passes one or two above the balanced count, or
/// below it.
#[test]
fn dual_oracle_calls_refuses_records_it_cannot_explain() {
    let passes = |forward, backward| StepPasses {
        forward_passes: forward,
        backward_passes: backward,
        cg_iterations: 2,
        cg_stop: CgStop::Converged,
        adjoint_checked: false,
    };
    // the gradient (1, 1) and 2 products (6, 2): balanced at 7 forward, 3 backward
    assert_eq!(
        dual_oracle_calls(passes(7, 3), false, 0),
        Some(StepOracleCalls {
            objective: 0,
            gradient: 3
        })
    );
    // one tried candidate: its VJP (1, 1), its Φ (1, 0) and the judged J p (2, 0)
    assert_eq!(
        dual_oracle_calls(passes(11, 4), false, 0),
        Some(StepOracleCalls {
            objective: 1,
            gradient: 4
        })
    );
    for forward in [6, 8, 9] {
        assert_eq!(
            dual_oracle_calls(passes(forward, 3), false, 0),
            None,
            "{forward}"
        );
    }
}

/// Preconditioning CK1.5a: C1f (3 periodic points on 18 outputs, B = 6) after the state's
/// round trip through its bytes takes the uninterrupted run's next step, bit for bit.
#[test]
fn a_step_after_save_and_load_with_c1f_equals_one_without() {
    let device = Device::default().autodiff();
    let data = linear_data(9, &device);
    let kind = OutputPreconditionerConfig::FourierDiagonal {
        points: 3,
        probes: 4,
    };
    let mut gn = GaussNewton::new(building(kind.clone()));
    let mut model = tiny_linear(&device);
    for _ in 0..3 {
        model = gn.step(model, &ExactTanh, &data).0;
    }
    let bytes = gn.state().to_bytes();
    let state = GaussNewtonState::from_bytes(&bytes, &device.clone().inner()).unwrap();
    assert_eq!(state.to_bytes(), bytes);
    assert!(matches!(
        state.output.as_deref().map(|o| &o.factors),
        Some(crate::neural_operators::optim::gauss_newton::OutputFactors::FourierDiagonal(_))
    ));
    let mut resumed = GaussNewton::from_state(building(kind), state);
    let (a, report_a) = gn.step(model.clone(), &ExactTanh, &data);
    let (b, report_b) = resumed.step(model, &ExactTanh, &data);
    assert_eq!(report_a, report_b);
    assert_eq!(gn.output_step(), resumed.output_step());
    assert_eq!(
        params(&a).to_flat().into_data(),
        params(&b).to_flat().into_data()
    );
    assert_eq!(gn.state().to_bytes(), resumed.state().to_bytes());
}
