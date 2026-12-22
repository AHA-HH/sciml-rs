//! Preconditioning CK0.3 (docs/preconditioning/tasks/CK0.3.md; proposal
//! docs/design/ntk-preconditioning.md §10): the empirical tangent kernel Kᵢ = JᵢJᵢᵀ of
//! trained Poisson FNOs on single samples: its HODLR ranks, its spread between samples, the
//! cross-sample blocks, and the condition number of K + λI under the candidate
//! preconditioners C1 (sine-diagonal), C2 (one mean HODLR kernel), C3 (a HODLR kernel per
//! sample) and Nyström (column sampling, D-NGD, arXiv:2505.21404).
//!
//! Run with (both in release, `--features datagen`):
//! - `cargo run … --example ntk_study -- kernels <out_dir> <s> <run_dir> ...`: writes the dense
//!   blocks Kᵢⱼ = JᵢJⱼᵀ of the first [`SAMPLES`] samples of Phase 7's subset 0 at grid s, to
//!   `<out_dir>/<run>_s<s>/K<i><j>.npy` (f64, i ≤ j; from s = 64 on only i = j and i = 0).
//!   One VJP per grid point and sample. Needs stage 3 in `datasets/poisson/`.
//! - `cargo run … --example ntk_study -- tables <out.md> <kernel_dir> ...`: the tables.
//!
//! and for CK0.4 (docs/preconditioning/tasks/CK0.4.md), C4, Nyström of the whole B-sample
//! matrix, against its columns as B grows to 16, at s = 32:
//! - `cargo run … --example ntk_study -- batch-kernels <out_dir> <run_dir> ...`: the blocks
//!   between 16 samples (a rerun, or CK0.3's blocks put there, are kept) and the residuals.
//! - `cargo run … --example ntk_study -- nystrom <out.md> <kernel_dir> ...`: the tables and the
//!   verdict. Needs 2.9 GB at B = 16.
//!
//! and for CK0.5 (docs/preconditioning/tasks/CK0.5.md), C5, a HODLR matrix of the whole B-sample
//! matrix, and C6, C4 plus one of the remainder:
//! - `cargo run … --example ntk_study -- hierarchical <out_dir> <kernel_dir> ...`: on the
//!   directories `nystrom` measured, into `<out_dir>/<its name>/` and `<out_dir>/tables.md`.
//!   Resumes. Needs about 5 GB at B = 16.
//!
//! K is the f64 Gram of the f32 gradients, not a sequence of products J(Jᵀv): the
//! finite-difference J v's error, times the largest eigenvalue, would hide the small ones.

mod batch_tree;
mod columns;
mod hierarchical;
mod kernels;
mod linalg;
mod measure;
mod rule;
mod system;
mod tables;

use std::path::{Path, PathBuf};

use burn::prelude::*;

/// Samples per run, the first of Phase 7's subset 0 of 100 (Phase 10 T4's training set).
const SAMPLES: usize = 4;
/// From this grid on, only the cross-sample blocks with sample 0 are formed.
const FEW_CROSS_FROM: usize = 64;
/// The batch size B of the Gauss–Newton step (D5's full batch on N = 100): the batch's block
/// is Kᵢ/B, so λ acts on Kᵢ as the shift Bλ.
const B: f64 = 100.0;
/// The damping λ: about the last of T4's run, an intermediate one, and GN200-D's last.
const LAMBDAS: [f64; 3] = [1e-2, 1e-5, 1e-8];
/// The gate's budget, in single-sample products.
const BUDGET: usize = 500;
/// Points per leaf of the cluster tree.
const LEAF: usize = 64;
/// The ranks of the `peel` against `from_dense` table, at p =
/// [`SWEEP_OVERSAMPLING`] and at p = k.
const SWEEP: [usize; 4] = [4, 8, 16, 32];
const SWEEP_OVERSAMPLING: usize = 8;
/// The relative residual and the cap of the CG iteration counts.
const CG_TOL: f64 = 1e-2;
const CG_CAP: usize = 5000;
/// The tolerances of the rank tables (HC1).
const TOLERANCES: [f64; 2] = [1e-1, 1e-2];
/// Seed of the probes and of the Nyström columns.
const SEED: u64 = 0;

/// The threads of a Gram or a matrix-vector product: ndarray's run on one here.
const THREADS: usize = 4;

/// CK0.4: the batch sizes, nested, and their grid.
const BATCHES: [usize; 3] = [4, 8, 16];
const BATCH_GRID: usize = 32;

/// Bλ for each of [`LAMBDAS`].
fn shifts() -> Vec<f64> {
    LAMBDAS.iter().map(|l| B * l).collect()
}

/// The cross-sample blocks (i, j), i < j, formed at grid s between `samples` samples.
fn cross_pairs(s: usize, samples: usize) -> Vec<(usize, usize)> {
    (1..samples)
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .filter(|&(i, _)| i == 0 || s < FEW_CROSS_FROM)
        .collect()
}

fn main() {
    let usage = "usage: ntk_study kernels <out_dir> <s> <run_dir> ... | tables <out.md> <kernel_dir> ... \
         | batch-kernels <out_dir> <run_dir> ... | nystrom <out.md> <kernel_dir> ... \
         | hierarchical <out_dir> <kernel_dir> ...";
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["kernels", out, s, ref runs @ ..] if !runs.is_empty() => {
            let s = s.parse().expect("s is a grid size");
            let device = Device::default().autodiff();
            println!("device {device:?}");
            for run in runs {
                kernels::kernels(Path::new(out), s, SAMPLES, Path::new(run), &device);
            }
        }
        ["batch-kernels", out, ref runs @ ..] if !runs.is_empty() => {
            let device = Device::default().autodiff();
            println!("device {device:?}");
            for run in runs {
                let (out, run) = (Path::new(out), Path::new(run));
                kernels::residuals(out, BATCH_GRID, BATCHES[BATCHES.len() - 1], run, &device);
                kernels::kernels(out, BATCH_GRID, BATCHES[BATCHES.len() - 1], run, &device);
            }
        }
        ["tables", out, ref dirs @ ..] if !dirs.is_empty() => {
            let dirs: Vec<PathBuf> = dirs.iter().map(PathBuf::from).collect();
            tables::tables(Path::new(out), &dirs);
        }
        ["nystrom", out, ref dirs @ ..] if !dirs.is_empty() => {
            let dirs: Vec<PathBuf> = dirs.iter().map(PathBuf::from).collect();
            columns::nystrom(Path::new(out), &dirs);
        }
        ["hierarchical", out, ref dirs @ ..] if !dirs.is_empty() => {
            let dirs: Vec<PathBuf> = dirs.iter().map(PathBuf::from).collect();
            hierarchical::hierarchical(Path::new(out), &dirs);
        }
        _ => panic!("{usage}"),
    }
}
