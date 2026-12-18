//! Replication CP4.4c (`docs/replication/tasks/CP4.4c.md`): the cost of the parts of one
//! Navier–Stokes Gauss–Newton chunk, on `train_navier_stokes`'s model (`fourier_3d`) and data,
//! each part synchronised to the host and timed alone:
//! - `residual`: one forward with the autodiff graph (Φ, the gradient's forward);
//! - `vjp`: Jᵀu, one forward and one backward (the gradient, every CG product's Jᵀ, each
//!   Hutchinson probe);
//! - `jvp`: J v by central differences, two forwards without autodiff (every CG product's J);
//! - `cg_vectors`: CG's vector work on the parameter vector for one iteration, taken as two
//!   dot products, three axpys and one scaling (each dot a host synchronisation).
//!
//! Each part runs once untimed (CubeCL's autotune), then `reps` times; it prints every time
//! and the median. The step's total and its pass counts come from `train_navier_stokes`'s
//! `gn_steps.csv`; the script (`docs/replication/cp4_4c_profile.sh`) sets the two beside
//! each other.
//!
//! Usage: `cargo run --release -p ns-profile-spike --bin ns_profile --features cuda --
//! <ns_file.mat> <chunk> <reps>`; `BURN_DEVICE` picks the backend.

use std::time::Instant;

use burn::prelude::*;
use sciml_rs::neural_operators::data::device_batcher::device_loader;
use sciml_rs::neural_operators::data::loaders::base_dataset::DatasetConfig;
use sciml_rs::neural_operators::data::loaders::navier_stokes::{
    NavierStokesConfig, load_navier_stokes,
};
use sciml_rs::neural_operators::models::fno::FNO;
use sciml_rs::neural_operators::optim::gauss_newton::{LeastSquares, jvp, vjp};
use sciml_rs::neural_operators::training::gn::GridResidual;

#[path = "../../../../examples/train/fourier_3d.rs"]
mod fourier_3d;

/// Runs `f` once untimed, then `reps` times; prints each time (s) and the median.
fn time(name: &str, reps: usize, mut f: impl FnMut()) {
    f();
    let mut secs: Vec<f64> = (0..reps)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .collect();
    let all = secs.iter().map(|s| format!("{s:.3}")).collect::<Vec<_>>();
    secs.sort_by(f64::total_cmp);
    println!("{name},{:.3},{}", secs[reps / 2], all.join(" "));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, file, chunk, reps] = args.as_slice() else {
        panic!("usage: ns_profile <ns_file.mat> <chunk> <reps>");
    };
    let (chunk, reps): (usize, usize) = (chunk.parse().unwrap(), reps.parse().unwrap());
    assert!(reps > 0, "reps must be positive");

    let device = Device::default().autodiff();
    device.seed(42);
    let cfg = NavierStokesConfig::new(
        DatasetConfig {
            n_train: chunk,
            n_test: 2,
        },
        file.clone(),
    );
    let (train, _, _) = load_navier_stokes::<f32>(file, &cfg).expect("the Navier–Stokes file");
    let model: FNO<5> = fourier_3d::fourier_3d(cfg.t_in).init(&device);
    let batch = device_loader::<5, 4, f32>(&train, &device, chunk, None)
        .iter()
        .next()
        .expect("one batch")
        .expect("the batch");
    let residual = GridResidual::<5, 4>::new(None);

    let r = residual.residual(&model, &batch).inner();
    let g = vjp(&residual, &model, &batch, &r);
    println!(
        "# chunk {chunk}, residual length {}, reps {reps}",
        r.dims()[0]
    );
    println!("part,median_s,each_s");
    time("residual", reps, || {
        let r = residual.residual(&model, &batch);
        r.sum().into_scalar::<f32>();
    });
    time("vjp", reps, || {
        vjp(&residual, &model, &batch, &r).norm();
    });
    time("jvp", reps, || {
        jvp(&residual, &model, &batch, &g, None)
            .sum()
            .into_scalar::<f32>();
    });
    time("cg_vectors", reps, || {
        let (a, b) = (g.dot(&g), g.dot(&g.scale(0.5)));
        let x = g.axpy(a / b.max(1e-30), &g).axpy(-1.0, &g).axpy(0.5, &g);
        x.scale(2.0).norm();
    });
}
