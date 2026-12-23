//! Replication CP4.4c (`docs/replication/tasks/CP4.4c.md`): the cost of the parts of one
//! Navier–Stokes Gauss–Newton chunk, on `train_navier_stokes`'s model (`fourier_3d`) and data,
//! each part synchronised to the host and timed alone:
//! - `residual`: one forward with the autodiff graph (the forward inside every Jᵀu); an
//!   untimed backward then frees the graph, which Burn does only in a backward, so one
//!   graph is held at a time, as in training;
//! - `vjp`: Jᵀu, one forward and one backward (the gradient, every CG product's Jᵀ, each
//!   Hutchinson probe);
//! - `jvp`: J v by central differences, two forwards without autodiff (every CG product's J);
//! - `cg_vectors`: CG's vector work on the parameter vector for one iteration, taken as three
//!   dot products, three axpys and two scalings (each dot a host synchronisation).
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
use sciml_rs::neural_operators::data::batcher::Batch;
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

/// Runs `f` once untimed, then `reps` times; prints each time (s) and the median. Each
/// run's result goes to `after`, untimed.
fn time<T>(name: &str, reps: usize, mut f: impl FnMut() -> T, after: impl Fn(T)) {
    after(f());
    let mut secs: Vec<f64> = (0..reps)
        .map(|_| {
            let start = Instant::now();
            let out = f();
            let secs = start.elapsed().as_secs_f64();
            after(out);
            secs
        })
        .collect();
    let all = secs.iter().map(|s| format!("{s:.3}")).collect::<Vec<_>>();
    secs.sort_by(f64::total_cmp);
    println!("{name},{:.3},{}", secs[reps / 2], all.join(" "));
}

/// Times the four parts on one chunk, `batch`, and prints them.
fn profile(model: &FNO<5>, batch: &Batch<5, 4>, reps: usize) {
    let residual = GridResidual::<5, 4>::new(None);
    let device = batch.inputs.device();
    // without autodiff: a tracked forward here would keep its graph through the vjp below
    let r = residual.residual(&model.valid(), batch).inner();
    let g = vjp(&residual, model, batch, &r);
    g.norm(); // run it before the first timed part
    println!(
        "# chunk {}, residual length {}, reps {reps}",
        batch.inputs.dims()[0],
        r.dims()[0]
    );
    println!("part,median_s,each_s");
    time(
        "residual",
        reps,
        || {
            let sum = residual.residual(model, batch).sum();
            sum.clone().into_scalar::<f32>();
            sum
        },
        |sum| {
            drop(sum.backward());
            device.sync().expect("the backward");
        },
    );
    time(
        "vjp",
        reps,
        || vjp(&residual, model, batch, &r).norm(),
        drop,
    );
    time(
        "jvp",
        reps,
        || {
            jvp(&residual, model, batch, &g, None)
                .sum()
                .into_scalar::<f32>()
        },
        drop,
    );
    time(
        "cg_vectors",
        reps,
        || {
            let (a, b) = (g.dot(&g), g.dot(&g.scale(0.5)));
            let x = g.axpy(a / b.max(1e-30), &g).axpy(-1.0, &g).axpy(0.5, &g);
            x.scale(2.0).norm()
        },
        drop,
    );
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
    profile(&model, &batch, reps);
}

#[cfg(test)]
mod tests {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use burn::tensor::Distribution;
    use sciml_rs::neural_operators::models::fno::FNOConfig;

    use super::*;

    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);

    /// The system allocator, counting live bytes: Flex's tensors are host allocations.
    struct Counting;

    // SAFETY: both calls go to `System` unchanged (the default `realloc` calls them).
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(live, Relaxed);
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            LIVE.fetch_sub(layout.size(), Relaxed);
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    /// The peak of the live bytes `f` adds to those before it.
    fn peak_of(f: impl FnOnce()) -> usize {
        let before = LIVE.load(Relaxed);
        PEAK.store(before, Relaxed);
        f();
        PEAK.load(Relaxed) - before
    }

    /// The profile holds one graph at a time, as the training path does: its peak is one
    /// Jᵀu's, whatever `reps` is. (Burn frees a graph only in a backward, so a tracked
    /// forward without one stays allocated: the A100's out of memory of 2026-12-19.)
    #[test]
    fn profile_peaks_at_one_graph() {
        // One thread: each of Flex's keeps matmul scratch, so more make the peak vary by run.
        // SAFETY: the binary's only test, so no other thread reads the environment here.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", "1") };
        let device = Device::flex().autodiff();
        let model = FNOConfig::new(vec![2, 2, 2], 2, 1)
            .with_hidden_channels(4)
            .init::<5>(&device);
        let batch = Batch {
            inputs: Tensor::random([4, 16, 16, 16, 2], Distribution::Default, &device),
            targets: Tensor::random([4, 16, 16, 16], Distribution::Default, &device),
        };
        let residual = GridResidual::<5, 4>::new(None);
        let u = Tensor::ones([4 * 16 * 16 * 16], &device.clone().inner());
        let one_graph = || {
            vjp(&residual, &model, &batch, &u).norm();
        };
        one_graph(); // the first call's lazy statics and FFT plans
        let one = peak_of(one_graph);
        let all = peak_of(|| profile(&model, &batch, 3));
        println!("peak: one Jᵀu {one} B, the profile {all} B");
        assert!(
            4 * all < 5 * one,
            "the profile peaks at {all} B, one Jᵀu at {one} B"
        );
    }
}
