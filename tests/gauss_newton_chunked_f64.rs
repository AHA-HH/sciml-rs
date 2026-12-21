//! Replication CP4.4a in f64 on flex: a Gauss–Newton step over chunks of the batch is the
//! step over the whole batch to round-off. The library's f32 tests
//! (`optim/gauss_newton/step/tests.rs`) can only hold it to f32 summation order. A tanh
//! network, not the FNO: flex's f64 FFT is only f32-accurate (`tests/gauss_newton_f64.rs`).
//!
//! Its own test binary because a device's float dtype can be configured only once, before
//! any tensor is created on it.

#![cfg(feature = "flex")]

mod flex_f64;

use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    prelude::*,
    tensor::DType,
};
use flex_f64::flex_f64;
use sciml_rs::neural_operators::optim::gauss_newton::{
    GaussNewton, GaussNewtonConfig, GnStep, LeastSquares, Preconditioner, params,
};

/// A 1 → 8 → 1 tanh network.
#[derive(Module, Debug)]
struct Mlp {
    a: Linear,
    b: Linear,
}

/// Inputs and targets, `[n, 1]` each.
struct Data {
    x: Tensor<2>,
    y: Tensor<2>,
}

/// r = net(x) − y.
struct Fit;

impl LeastSquares<Mlp> for Fit {
    type Batch = Data;
    fn residual(&self, model: &Mlp, batch: &Data) -> Tensor<1> {
        let out = model.b.forward(model.a.forward(batch.x.clone()).tanh()) - batch.y.clone();
        let [n, c] = out.dims();
        out.reshape([n * c])
    }
}

fn column(values: Vec<f64>, device: &Device) -> Tensor<2> {
    let n = values.len();
    Tensor::<1>::from_data(TensorData::new(values, [n]), device).reshape([n, 1])
}

fn host(t: Tensor<1>) -> Vec<f64> {
    t.into_data().convert::<f64>().try_to_vec::<f64>().unwrap()
}

/// Two steps (the second from the first's warm start) with the Hutchinson preconditioner
/// and the adjoint check, the batch of 16 whole and in chunks of 7, 5 and 4: every count
/// equal, every value to 1e-9 relative and the parameters to 1e-9 of their largest.
#[test]
fn a_chunked_step_equals_the_whole_batch_step_in_f64() {
    let device = flex_f64().autodiff();
    device.seed(5);
    let model = Mlp {
        a: LinearConfig::new(1, 8).init(&device),
        b: LinearConfig::new(8, 1).init(&device),
    };
    assert_eq!(params(&model).dtype(), Some(DType::F64));
    let x: Vec<f64> = (0..16).map(|i| -2.0 + 4.0 * i as f64 / 15.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.8 * (1.5 * v).sin()).collect();
    let data = Data {
        x: column(x, &device),
        y: column(y, &device),
    };
    let rows = |start: usize, len: usize| Data {
        x: data.x.clone().narrow(0, start, len),
        y: data.y.clone().narrow(0, start, len),
    };
    let chunks = [rows(0, 7), rows(7, 5), rows(12, 4)];

    let cfg = || {
        GaussNewtonConfig::new()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 })
            .with_adjoint_check_every(1)
    };
    let (mut whole, mut chunked) = (GaussNewton::new(cfg()), GaussNewton::new(cfg()));
    let (mut a, mut b) = (model.clone(), model);
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1e-12);
    for step in 0..2 {
        let (next_a, ra) = whole.step(a, &Fit, &data);
        let (next_b, rb) = chunked.step_chunked(b, &Fit, &chunks);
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
        assert!(ra.cg_iterations > 1, "step {step}: CG must iterate");
        for (name, x, y) in [
            ("phi_before", ra.phi_before, rb.phi_before),
            ("phi_after", ra.phi_after, rb.phi_after),
            ("grad_norm", ra.grad_norm, rb.grad_norm),
            ("step_norm", ra.step_norm, rb.step_norm),
            ("rho", ra.rho, rb.rho),
            ("lambda_next", ra.lambda_next, rb.lambda_next),
        ] {
            assert!(close(x, y), "step {step} {name}: {x} vs {y}");
        }
    }
    let (pa, pb) = (host(params(&a).to_flat()), host(params(&b).to_flat()));
    let scale = pa.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for (x, y) in pa.iter().zip(&pb) {
        assert!((x - y).abs() <= 1e-9 * scale, "{x} vs {y}");
    }
}
