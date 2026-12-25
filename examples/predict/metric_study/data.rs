//! The stored kernels, the runs' errors and their training pairs.

use std::path::Path;

use burn::prelude::*;
use ndarray::{Array2, ArrayD, ArrayView2, Axis, ShapeBuilder, s};
use ndarray_npy::read_npy;
use sciml_rs::neural_operators::{
    chebyshev::Transfers,
    data::{
        catalogue::stage,
        dataset::OperatorDataset,
        device_batcher::device_loader,
        loaders::poisson::{
            PoissonConfig, PoissonField, load_poisson_cheb_field, load_poisson_uniform,
            subset_indices,
        },
        transforms::normalizers::FlatDecoder,
    },
    hmatrix::Hodlr,
    models::fno::FNO,
    optim::gauss_newton::LeastSquares,
    runs::RunDir,
    training::gn::GridResidual,
};

use super::linalg::fortran;

/// Samples with kernels, the first of Phase 7's subset 0 of 100.
pub const SAMPLES: usize = 4;
const POPULATION: usize = 1000;
const SUBSET_SIZE: usize = 100;

/// Forcings and labels on the learning grid, `[s², count]`, a pair per column.
pub struct Pairs {
    pub f: Array2<f64>,
    pub u: Array2<f64>,
}

impl Pairs {
    /// The rows `rows`, or the first [`POPULATION`], of the split at `path` on the n × n grid.
    fn load(path: &Path, n: usize, s: usize, rows: Option<&[usize]>) -> Self {
        let transfers = Transfers::with_s(n, s);
        let load = |field| {
            let a = load_poisson_cheb_field(path, field, n, POPULATION)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let a = match rows {
                Some(rows) => a.select(Axis(0), rows),
                None => a,
            };
            let a = transfers.to_uniform_all(a.view());
            let a = a.to_shape((a.dim().0, s * s)).expect("s² points a sample");
            fortran(a.t())
        };
        Self {
            f: load(PoissonField::F),
            u: load(PoissonField::U),
        }
    }

    /// The first `count` pairs and the others.
    pub fn split(&self, count: usize) -> (Self, Self) {
        let part = |a: ArrayView2<f64>, b: ArrayView2<f64>| Self {
            f: fortran(a),
            u: fortran(b),
        };
        let ((fa, fb), (ua, ub)) = (
            self.f.view().split_at(Axis(1), count),
            self.u.view().split_at(Axis(1), count),
        );
        (part(fa, ua), part(fb, ub))
    }

    /// The mean over the pairs of ‖ĝ f − u‖ / ‖u‖.
    pub fn mean_error(&self, g: &Hodlr) -> f64 {
        let e = g.apply(self.f.view()) - &self.u;
        let pairs = e.columns().into_iter().zip(self.u.columns());
        let each = pairs.map(|(e, u)| (e.dot(&e) / u.dot(&u)).sqrt());
        each.sum::<f64>() / self.u.ncols() as f64
    }
}

/// The samples of each matrix at grid `s`: all of them, or pairs with sample 0 where CK0.3 formed
/// only those cross blocks.
pub fn matrices(s: usize) -> Vec<Vec<usize>> {
    if s < 64 {
        vec![(0..SAMPLES).collect()]
    } else {
        (1..SAMPLES).map(|j| vec![0, j]).collect()
    }
}

/// The samples of a matrix as one word.
pub fn id(samples: &[usize]) -> String {
    samples.iter().map(usize::to_string).collect()
}

/// The matrix [K_ij] of `samples` (ascending), column-major.
pub fn kernel(dir: &Path, samples: &[usize], n: usize) -> Array2<f64> {
    let mut k = Array2::zeros((samples.len() * n, samples.len() * n).f());
    let range = |i: usize| i * n..(i + 1) * n;
    for (b, j) in samples.iter().enumerate() {
        for (a, i) in samples[..=b].iter().enumerate() {
            let path = dir.join(format!("K{i}{j}.npy"));
            let block: Array2<f64> =
                read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            k.slice_mut(s![range(a), range(b)]).assign(&block);
            k.slice_mut(s![range(b), range(a)]).assign(&block.t());
        }
    }
    k
}

/// The run's relative errors e on the kernels' samples at grid `s`, `[SAMPLES, s²]`, and its
/// training pairs.
pub fn load(dir: &Path, s: usize) -> (Array2<f64>, Pairs) {
    let run = RunDir::open(dir).unwrap_or_else(|e| panic!("open {}: {e}", dir.display()));
    let config: PoissonConfig = run.data_config().expect("the run's data config");
    let config = config.with_s(Some(s));
    let set = stage(config.n).unwrap_or_else(|e| panic!("{e}"));
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson");
    let (train, _, normalizers) = load_poisson_uniform::<f32>(
        datasets.join(set.npz("train")),
        datasets.join(set.npz("test")),
        &config,
    )
    .unwrap_or_else(|e| panic!("load stage {} at s = {s}: {e}", config.n));
    // The run's rows of the split, and the kernels' samples among them.
    let trained: Option<Vec<usize>> = config.subset.as_ref().map(|subset| {
        assert!(subset.seed == 0 && subset.population == POPULATION);
        let rows = subset.rows(config.base.n_train).expect("the run's subset");
        assert_eq!(rows.len(), SUBSET_SIZE);
        rows
    });
    let picked = match &trained {
        Some(_) => (0..SAMPLES).collect(),
        None => subset_indices(POPULATION, SUBSET_SIZE, 0)[..SAMPLES].to_vec(),
    };

    let device = Device::default();
    let model: FNO<4> = run
        .load_model(&device)
        .unwrap_or_else(|e| panic!("load the model: {e}"));
    let decoder = FlatDecoder::new(&normalizers.y, &device);
    let problem = GridResidual::<4, 3>::new(Some(&decoder));
    let pick = |a: &ArrayD<f32>| a.select(Axis(0), &picked);
    let data = OperatorDataset::new(pick(train.inputs()), pick(train.targets()));
    let batches = device_loader::<4, 3, f32>(&data, &device, 1, None);
    let errors: Vec<f64> = batches
        .iter()
        .flat_map(|batch| {
            let batch = batch.unwrap_or_else(|e| panic!("batch a sample: {e}"));
            let e = problem.residual(&model, &batch).into_data();
            e.try_to_vec::<f32>().expect("f32 residuals")
        })
        .map(f64::from)
        .collect();
    let errors = Array2::from_shape_vec((SAMPLES, s * s), errors).expect("[SAMPLES, s²]");
    let pairs = Pairs::load(
        &datasets.join(set.npz("train")),
        set.n,
        s,
        trained.as_deref(),
    );
    (errors, pairs)
}
