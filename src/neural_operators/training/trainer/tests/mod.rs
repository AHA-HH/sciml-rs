//! The trainer's tests, by subject; the helpers and fixtures they share are here.

use super::*;
use crate::neural_operators::data::host_oracle::{HostItems, OperatorBatcher};
use crate::neural_operators::models::fno::{FNO, FNOConfig};
use crate::neural_operators::optim::gauss_newton::{
    TINY_WEIGHT_PHASE, TINY_WEIGHT_SCALE, deterministic_weights,
};
use crate::neural_operators::training::config::{LrSchedule, OptimizerConfig, TrainLoss};
use crate::neural_operators::training::fixtures::{tiny_dataset, tiny_dataset_2d, tiny_model_cfg};
use crate::neural_operators::{
    chebyshev::nodes,
    data::loaders::{
        base_dataset::DatasetConfig,
        common::Normalizers,
        poisson::{PoissonConfig, load_poisson_uniform},
    },
    losses::data_losses::{LpLoss, Reduction},
    training::{
        data_parallel,
        step::{flatten_pair, forward_loss},
    },
};
use burn::data::dataloader::DataLoaderBuilder;
use burn::module::Module;
use burn::optim::GradientsParams;
use burn::store::ModuleSnapshot;
use ndarray::{Array1, Array3, ArrayD};
use ndarray_npy::NpzWriter;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

mod components;
mod gauss_newton;
mod incremental;
mod lbfgs;
mod mixed_precision;
mod optimizers;
mod poisson;
mod replicas;
mod resume;
mod schedule_and_loss;
mod train_paths;

/// [`train`] after the build, for the FNO: builds the decoder for `y_norm` and runs the
/// loop. Split out so tests can give two runs the same initial model.
fn train_built<const R: usize, const RM1: usize>(
    components: TrainingComponents<FNO<R>, R, RM1>,
    y_norm: Option<&UnitGaussianNormalizer>,
    device: &Device,
    on_epoch: &mut EpochObserver<'_, FNO<R>>,
) -> (FNO<R>, Vec<EpochMetrics>) {
    let decoder = y_norm.map(|y| FlatDecoder::new(y, device));
    training_loop(components, decoder.as_ref(), on_epoch, None, None)
}

/// `sciml_rs_<tag>_<pid>` in the temporary directory, emptied and created.
fn temp_root(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sciml_rs_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The components of `tiny_model_cfg` on `n_train` tiny Burgers-shaped training samples
/// and 3 test samples.
fn tiny_components(
    train_cfg: &TrainingConfig,
    n_train: usize,
    device: &Device,
) -> TrainingComponents<FNO<3>, 3, 2> {
    build_components::<FNO<3>, 3, 2, _>(
        &tiny_model_cfg(),
        train_cfg,
        tiny_dataset(n_train),
        tiny_dataset(3),
        device,
    )
}

/// `run`'s configs for a run of `tiny_dataset`s, which the checkpoint reader needs
/// (`model_cfg.json`); the data config's sizes are nominal, and nothing reads it.
fn save_tiny_configs(run: &RunDir, model_cfg: &FNOConfig, train_cfg: &TrainingConfig) {
    let data = DatasetConfig {
        n_train: 5,
        n_test: 3,
    };
    run.save_configs(model_cfg, train_cfg, &data).unwrap();
}

/// Every metric of every epoch, as bits.
fn metric_bits(metrics: &[EpochMetrics]) -> Vec<(u32, u32, u32, u64)> {
    metrics
        .iter()
        .map(|m| {
            (
                m.train_mse.to_bits(),
                m.train_l2.to_bits(),
                m.test_l2.to_bits(),
                m.current_lr.to_bits(),
            )
        })
        .collect()
}

const POISSON_N: usize = 9;
const POISSON_N_TRAIN: usize = 4;
const POISSON_N_TEST: usize = 2;

/// Writes `count` samples of `f` = c_i · p(x, y) and `u` = −2 f on the n = 9 CGL
/// grid to `dir/name`, as the generator lays them out. c_i differs per sample so the
/// pointwise std is nonzero.
fn write_poisson_split(dir: &Path, name: &str, count: usize, offset: f64) -> PathBuf {
    let x: Array1<f64> = nodes(POISSON_N);
    let f: ArrayD<f64> = Array3::from_shape_fn((count, POISSON_N, POISSON_N), |(i, a, b)| {
        (1.0 + i as f64 + offset) * (1.0 + x[a] - 2.0 * x[a].powi(3)) * (x[b] * x[b] - 0.3)
    })
    .into_dyn();
    let path = dir.join(name);
    let mut npz = NpzWriter::new(File::create(&path).unwrap());
    npz.add_array("f", &f).unwrap();
    npz.add_array("u", &(&f * -2.0)).unwrap();
    npz.add_array("x", &x).unwrap();
    npz.add_array("y", &x).unwrap();
    npz.finish().unwrap();
    path
}

/// The tiny Poisson problem of `train_poisson_smoke`: its train and test files in a
/// directory, the data config and the tiny model's config.
struct PoissonFixture {
    train_path: PathBuf,
    test_path: PathBuf,
    cfg: PoissonConfig,
    model_cfg: FNOConfig,
}

impl PoissonFixture {
    /// Writes the splits into `dir`.
    fn new(dir: &Path) -> Self {
        let train_path = write_poisson_split(dir, "train.npz", POISSON_N_TRAIN, 0.0);
        let test_path = write_poisson_split(dir, "test.npz", POISSON_N_TEST, 0.5);
        let cfg = PoissonConfig::new(
            DatasetConfig {
                n_train: POISSON_N_TRAIN,
                n_test: POISSON_N_TEST,
            },
            POISSON_N,
        );
        let model_cfg = FNOConfig::new(vec![2, 2], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(2);
        Self {
            train_path,
            test_path,
            cfg,
            model_cfg,
        }
    }

    /// The splits on the uniform grid and their normalisers.
    fn load(&self) -> (OperatorDataset<f32>, OperatorDataset<f32>, Normalizers) {
        load_poisson_uniform::<f32>(&self.train_path, &self.test_path, &self.cfg).unwrap()
    }

    /// The components of a run of `train_cfg` on freshly loaded splits.
    fn components(
        &self,
        train_cfg: &TrainingConfig,
        device: &Device,
    ) -> TrainingComponents<FNO<4>, 4, 3> {
        let (train, test, _) = self.load();
        build_components::<FNO<4>, 4, 3, _>(&self.model_cfg, train_cfg, train, test, device)
    }

    /// `run`'s configs: the model's, `train_cfg` and the data config.
    fn save_configs(&self, run: &RunDir, train_cfg: &TrainingConfig) {
        run.save_configs(&self.model_cfg, train_cfg, &self.cfg)
            .unwrap();
    }
}

/// Runs `components` as a checkpointed run (every `every` epochs) that is killed in
/// epoch `stop`, after its `metrics.csv` row (and its step rows, for a second-order run)
/// and before its checkpoint: the observer panics there.
fn interrupt_at<const R: usize, const RM1: usize>(
    components: TrainingComponents<FNO<R>, R, RM1>,
    decoder: Option<&FlatDecoder>,
    run: &RunDir,
    every: usize,
    stop: usize,
) {
    let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_loop(
            components,
            decoder,
            &mut |m, _| {
                run.append_metrics(m).unwrap();
                if m.epoch == stop {
                    panic!("simulated interruption in epoch {stop}");
                }
            },
            &mut |row| run.append_step(row).unwrap(),
            Some((run, every)),
            None,
        )
    }));
    assert!(killed.is_err(), "the run was not interrupted");
}

/// The uninterrupted run of [`second_order_resumes_exactly`]: its directory, metrics and
/// step-file lines without the wall times.
struct StraightRun {
    run: RunDir,
    metrics: Vec<EpochMetrics>,
    step_rows: Vec<String>,
}

/// Optimisers CO2.5: the resume check of the second-order arms. A 3-epoch run of `train_cfg`
/// on `fixture` from `init`, uninterrupted and killed in epoch 1 then resumed from epoch 0's
/// checkpoint (both checkpointing every epoch, in `dir`), must agree: metrics and weights
/// bit for bit on flex, and `step_file` but for its last column, the wall times.
fn second_order_resumes_exactly(
    fixture: &PoissonFixture,
    dir: &Path,
    train_cfg: &TrainingConfig,
    init: &FNO<4>,
    step_file: &str,
) -> StraightRun {
    assert_eq!(train_cfg.epochs, 3);
    let device = Device::default().autodiff();
    let (_, _, normalizers) = fixture.load();
    let build = || {
        let mut c = fixture.components(train_cfg, &device);
        c.model = init.clone();
        c
    };

    let straight = RunDir::create(dir, "straight").unwrap();
    fixture.save_configs(&straight, train_cfg);
    let (straight_model, metrics) = train_components(
        build(),
        Some(&normalizers.y),
        &device,
        &straight,
        Some(1),
        None,
        None,
    );
    assert_eq!(metrics.len(), 3);

    let run = RunDir::create(dir, "resumed").unwrap();
    fixture.save_configs(&run, train_cfg);
    let decoder = FlatDecoder::new(&normalizers.y, &device);
    interrupt_at(build(), Some(&decoder), &run, 1, 1);
    let ck = run.checkpoint_of::<FNO<4>>(&device).unwrap().unwrap();
    assert_eq!(ck.state.next_epoch, 1);
    run.truncate_metrics(ck.state.next_epoch).unwrap();
    run.truncate_gn_steps(ck.state.next_epoch).unwrap();
    run.truncate_lbfgs_steps(ck.state.next_epoch).unwrap();
    let (resumed_model, _) = train_components(
        build(),
        Some(&normalizers.y),
        &device,
        &run,
        Some(1),
        Some(ck),
        None,
    );
    assert_same_metrics(&run.metrics().unwrap(), &straight.metrics().unwrap());
    assert_same_weights(&resumed_model, &straight_model);
    let rows = |r: &RunDir| -> Vec<String> {
        fs::read_to_string(r.path().join(step_file))
            .unwrap()
            .lines()
            .map(|l| l.rsplit_once(',').unwrap().0.to_string())
            .collect()
    };
    let (resumed_rows, step_rows) = (rows(&run), rows(&straight));
    assert_eq!(resumed_rows.len(), step_rows.len());
    if exact_backend() {
        assert_eq!(resumed_rows, step_rows);
    }
    StraightRun {
        run: straight,
        metrics,
        step_rows,
    }
}

/// Every parameter's values, by name.
fn weights<const R: usize>(model: &FNO<R>) -> Vec<(String, Vec<f32>)> {
    model
        .collect(None, None, false)
        .iter()
        .map(|t| {
            let data = TensorData::from_bytes(t.to_bytes().unwrap(), t.shape.clone(), t.dtype);
            (t.name.clone(), data.iter::<f32>().collect())
        })
        .collect()
}

/// Whether runs on the default device are reproducible bit for bit: flex only. The GPU
/// backends' reductions may sum in a different order from run to run (Phase 9 P3).
fn exact_backend() -> bool {
    #[cfg(feature = "flex")]
    let exact = Device::default() == Device::flex();
    #[cfg(not(feature = "flex"))]
    let exact = false;
    exact
}

/// The losses of two runs' epochs: bit for bit on flex, to a relative 1e-5 on the GPU
/// backends, as [`assert_same_weights`]. The learning rate is computed on the host
/// from the scheduler, so it is compared bit for bit everywhere.
fn assert_same_metrics(a: &[EpochMetrics], b: &[EpochMetrics]) {
    if exact_backend() {
        assert_eq!(metric_bits(a), metric_bits(b));
        return;
    }
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.epoch, b.epoch);
        assert_eq!(
            a.current_lr.to_bits(),
            b.current_lr.to_bits(),
            "epoch {}",
            a.epoch
        );
        for (name, x, y) in [
            ("train_mse", a.train_mse, b.train_mse),
            ("train_l2", a.train_l2, b.train_l2),
            ("test_l2", a.test_l2, b.test_l2),
        ] {
            assert!(
                (x - y).abs() <= 1e-5 * y.abs().max(1.0),
                "epoch {} {name}: {x} != {y}",
                a.epoch
            );
        }
    }
}

/// Bit for bit on flex; on the fused GPU backends to a relative 1e-5 (see
/// `device_loaders_train_identically_to_host_loaders`), [`assert_weights_within`].
fn assert_same_weights<const R: usize>(a: &FNO<R>, b: &FNO<R>) {
    if !exact_backend() {
        assert_weights_within(a, b, 1e-5);
        return;
    }
    let (a, b) = (weights(a), weights(b));
    assert_eq!(a.len(), b.len());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for ((name, a), (_, b)) in a.iter().zip(&b) {
        assert_eq!(bits(a), bits(b), "{name}");
    }
}

/// Every weight of `a` within `tol` of `b`'s, relative to the larger of |b| and 1, on any
/// backend (optimisers CO2.5: the one comparison loop of the trainer tests).
fn assert_weights_within<const R: usize>(a: &FNO<R>, b: &FNO<R>, tol: f32) {
    let (a, b) = (weights(a), weights(b));
    assert_eq!(a.len(), b.len());
    for ((name, a), (_, b)) in a.iter().zip(&b) {
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() <= tol * y.abs().max(1.0),
                "{name}: {x} != {y}"
            );
        }
    }
}

/// Components for `tiny_dataset(7)` (a partial last batch of one sample: the second
/// replica's shard is empty) with one replica per device of `extra`.
fn parallel_components(
    train_cfg: &TrainingConfig,
    device: &Device,
    extra: &[Device],
) -> TrainingComponents<FNO<3>, 3, 2> {
    let mut c = tiny_components(train_cfg, 7, device);
    c.replicas = data_parallel::replicas(&tiny_dataset(7), extra, train_cfg);
    c
}

/// `a` and `b` on `n_train` tiny Burgers-shaped training samples from one
/// initial model: two builds draw different weights while tests share Flex's RNG.
fn trained_pair(
    a: &TrainingConfig,
    b: &TrainingConfig,
    n_train: usize,
) -> [(FNO<3>, Vec<EpochMetrics>); 2] {
    let device = Device::default().autodiff();
    let build = |cfg: &TrainingConfig| tiny_components(cfg, n_train, &device);
    let ca = build(a);
    let mut cb = build(b);
    cb.model = ca.model.clone();
    [
        training_loop(ca, None, &mut |_, _| {}, None, None),
        training_loop(cb, None, &mut |_, _| {}, None, None),
    ]
}
