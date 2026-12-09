//! The trainer's tests, by subject; the helpers and fixtures they share are here.

use super::*;
use crate::neural_operators::data::host_oracle::{HostItems, OperatorBatcher};
use crate::neural_operators::models::fno::{FNO, FNOConfig};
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
    components: TrainingComponents<R, RM1, FNO<R>>,
    y_norm: Option<&UnitGaussianNormalizer>,
    train_cfg: &TrainingConfig,
    device: &Device,
    on_epoch: &mut EpochObserver<'_, FNO<R>>,
) -> (FNO<R>, Vec<EpochMetrics>) {
    let decoder = y_norm.map(|y| FlatDecoder::new(y, device));
    training_loop(
        components,
        train_cfg,
        decoder.as_ref(),
        on_epoch,
        None,
        None,
    )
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
) -> TrainingComponents<3, 2, FNO<3>> {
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
    ) -> TrainingComponents<4, 3, FNO<4>> {
        let (train, test, _) = self.load();
        build_components::<FNO<4>, 4, 3, _>(&self.model_cfg, train_cfg, train, test, device)
    }

    /// `run`'s configs: the model's, `train_cfg` and the data config.
    fn save_configs(&self, run: &RunDir, train_cfg: &TrainingConfig) {
        run.save_configs(&self.model_cfg, train_cfg, &self.cfg)
            .unwrap();
    }
}

/// `model` with the weights `0.3 sin(0.37 i + 0.2)`, as `tests/gauss_newton_common`'s
/// `tiny_fno`. Optimisers CO2.3: Burn initialises parameters lazily, at the first forward,
/// from Flex's process-wide RNG, which tests running in parallel reseed and draw from; so
/// `build_components`' seed does not fix the model, and a test asserting that training
/// makes progress fails for some of the inits it then gets. Library CM1.9c: also used by
/// `incremental::tests`.
pub(in crate::neural_operators::training) fn deterministic_weights<const R: usize>(
    model: FNO<R>,
    device: &Device,
) -> FNO<R> {
    use crate::neural_operators::optim::gauss_newton::{params, with_params};
    let p = params(&model);
    let values: Vec<f32> = (0..p.numel())
        .map(|i| (0.3 * (i as f64 * 0.37 + 0.2).sin()) as f32)
        .collect();
    with_params(
        model,
        &p.from_flat_like(Tensor::from_floats(values.as_slice(), device)),
    )
}

/// Runs `components` as a checkpointed run (every `every` epochs) that is killed in
/// epoch `stop`, after its `metrics.csv` row and before its checkpoint: the observer
/// panics there.
fn interrupt_at<const R: usize, const RM1: usize>(
    components: TrainingComponents<R, RM1, FNO<R>>,
    train_cfg: &TrainingConfig,
    decoder: Option<&FlatDecoder>,
    run: &RunDir,
    every: usize,
    stop: usize,
) {
    let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        training_loop(
            components,
            train_cfg,
            decoder,
            &mut |m, _| {
                run.append_metrics(m).unwrap();
                if m.epoch == stop {
                    panic!("simulated interruption in epoch {stop}");
                }
            },
            Some((run, every)),
            None,
        )
    }));
    assert!(killed.is_err(), "the run was not interrupted");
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
/// `device_loaders_train_identically_to_host_loaders`).
fn assert_same_weights<const R: usize>(a: &FNO<R>, b: &FNO<R>) {
    let exact = exact_backend();
    let (a, b) = (weights(a), weights(b));
    assert_eq!(a.len(), b.len());
    for ((name, a), (_, b)) in a.iter().zip(&b) {
        if exact {
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(a), bits(b), "{name}");
        } else {
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= 1e-5 * y.abs().max(1.0),
                    "{name}: {x} != {y}"
                );
            }
        }
    }
}

/// Components for `tiny_dataset(7)` (a partial last batch of one sample: the second
/// replica's shard is empty) with one replica per device of `extra`.
fn parallel_components(
    train_cfg: &TrainingConfig,
    device: &Device,
    extra: &[Device],
) -> TrainingComponents<3, 2, FNO<3>> {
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
        training_loop(ca, a, None, &mut |_, _| {}, None, None),
        training_loop(cb, b, None, &mut |_, _| {}, None, None),
    ]
}
