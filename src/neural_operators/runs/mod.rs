//! Run directories: the one owner of what a training run writes and a predict example
//! reads.
//!
//! A run directory `<root>/<name>_<unix_secs>/` (`<name>_<k>_<unix_secs>` when runs of one
//! name collide in a second; [`RunDir::create`]) holds:
//! - `model_cfg.json`, `train_cfg.json`, `data_cfg.json`: the three configs;
//! - `metrics.csv` (one row per epoch) and `plots.png` (only if gnuplot is installed);
//! - `x_normalizer.json`, `y_normalizer.json`: Darcy and Poisson runs only;
//! - `model_weights.bpk`: the model;
//! - `model_weights_epoch<k>.bpk`: the model after k epochs, for each k a training example's
//!   `SAVE_EPOCHS` names (replication CP5.3; [`RunDir::save_epoch_weights`], read by
//!   [`load_weights`]);
//! - `init_weights.json`: the weights file a run started from in place of its seed's draw, a
//!   training example's `INIT_WEIGHTS` (replication CP5.3; [`RunDir::save_init_weights`]);
//!   such runs only;
//! - `costs.json` ([`RunCosts`]): Poisson runs since Phase 5 T4;
//! - `checkpoint.bin` ([`OperatorCheckpoint`]): the latest checkpoint, Poisson runs since Phase 9
//!   T1, replaced every k epochs and after the last;
//! - `gn_steps.csv` ([`GnStepRecord`]): one row per Gauss–Newton step, Gauss–Newton runs
//!   only (Phase 10 T3);
//! - `lbfgs_steps.csv` ([`LbfgsStepRecord`]): one row per L-BFGS step (epoch), L-BFGS runs
//!   only (optimisers CO2.1);
//! - `steps.csv`: one row per optimiser step, in the layout shared with `tools/petscml/`
//!   (replication CP0.3), which only [`RunDir::curve`] reads;
//! - `initial.json` ([`InitialPoint`]): the test metric before the first step, runs since
//!   replication CP0.4 ([`RunDir::save_initial`]), read by [`RunDir::curve`].
//!
//! [`RunDir`] writes these and reads them back. File names live only here. Runs written
//! since Phase 3 open, including Learner runs from before Phase 4s T2, which lack
//! `data_cfg.json` and `metrics.csv`: [`RunDir::open`] requires only the directory, and
//! each reader fails when its own file is missing (or returns `None`, for the normalizers
//! and the costs).
//!
//! `RunDir`'s methods sit with the file family they read or write (replication CP2.6): the
//! configs, weights and normalizers in `model`, `metrics.csv` in `csv`, the step files in
//! `gn_steps` and `lbfgs_steps`, `costs.json` in `costs`, `checkpoint.bin` in `checkpoint`,
//! the curve and `initial.json` in `curve`; this file keeps the names, creation, opening
//! and `artifacts`.
//!
//! Errors: writers return [`io::Result`]; readers that parse a file (configs,
//! normalizers, weights) return `Box<dyn Error>`, since Burn's config, record and store
//! errors have no common type.

mod checkpoint;
mod costs;
mod csv;
mod curve;
mod gn_steps;
mod lbfgs_steps;
mod model;
mod plots;

pub(crate) use checkpoint::paired;
pub use checkpoint::{CheckpointExtras, CheckpointState, OperatorCheckpoint, SecondOrderState};
pub use costs::RunCosts;
pub use csv::StepFilePasses;
pub use curve::{CurvePoint, InitialPoint, RunCurve};
pub use gn_steps::{DualStepRecord, GnStepRecord};
pub use lbfgs_steps::LbfgsStepRecord;
pub use model::load_weights;

/// One row of a second-order run's step file (optimisers CO2.5): what the training loop
/// hands its one step sink.
#[derive(Clone, Copy, Debug)]
pub enum StepRow<'a> {
    /// A Gauss–Newton step's row, for `gn_steps.csv`.
    GaussNewton(&'a GnStepRecord),
    /// An L-BFGS epoch's row, for `lbfgs_steps.csv`.
    Lbfgs(&'a LbfgsStepRecord),
}

impl StepRow<'_> {
    /// The row and its file, for messages: `"step 3 to gn_steps.csv"`,
    /// `"epoch 2 to lbfgs_steps.csv"`.
    pub fn describe(&self) -> String {
        match self {
            Self::GaussNewton(r) => format!("step {} to {GN_STEPS_CSV}", r.step.step),
            Self::Lbfgs(r) => format!("epoch {} to {LBFGS_STEPS_CSV}", r.epoch),
        }
    }
}

use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::config::Config;

use crate::neural_operators::metrics::poisson::ERRORS_JSON;

const MODEL_CFG: &str = "model_cfg.json";
const TRAIN_CFG: &str = "train_cfg.json";
const DATA_CFG: &str = "data_cfg.json";
const METRICS_CSV: &str = "metrics.csv";
const GN_STEPS_CSV: &str = "gn_steps.csv";
const LBFGS_STEPS_CSV: &str = "lbfgs_steps.csv";
const STEPS_CSV: &str = "steps.csv";
const INITIAL_JSON: &str = "initial.json";
const INIT_WEIGHTS_JSON: &str = "init_weights.json";
const PLOTS_PNG: &str = "plots.png";
const X_NORMALIZER: &str = "x_normalizer.json";
const Y_NORMALIZER: &str = "y_normalizer.json";
const COSTS: &str = "costs.json";
const CHECKPOINT: &str = "checkpoint.bin";
/// Written first, then renamed over `checkpoint.bin`, so a crash mid-write leaves the
/// previous checkpoint intact.
const CHECKPOINT_TMP: &str = "checkpoint.bin.tmp";
/// Burn's `BurnpackStore` appends `.bpk` to an extensionless path on save and load
/// alike, so both use this stem and the file is `model_weights.bpk`.
const WEIGHTS_STEM: &str = "model_weights";

/// Snapshot of training/eval state after one epoch; one row of `metrics.csv`.
///
/// `train_mse` is averaged over batches (the MSE is already a per-batch mean);
/// `train_l2` and `test_l2` are averaged over samples (LpLoss sums per batch).
/// `current_lr` is the rate after the epoch's final step.
#[derive(Debug, Clone)]
pub struct EpochMetrics {
    /// Zero-based epoch index.
    pub epoch: usize,
    /// Mean training MSE over the epoch's batches.
    pub train_mse: f32,
    /// Mean training relative L² per sample.
    pub train_l2: f32,
    /// Mean test relative L² per sample.
    pub test_l2: f32,
    /// Learning rate after the epoch's final step. For a Gauss–Newton run (Phase 10 T3), which has no learning rate, the damping λ the
    /// next step will use.
    pub current_lr: f64,
    /// Wall-clock seconds of the epoch, training and evaluation; `None` in `metrics.csv`
    /// files written before Phase 5 T4, which have no such column.
    pub epoch_time_s: Option<f64>,
}

/// A training run's directory. See the [module docs](self) for its files.
#[derive(Debug, Clone)]
pub struct RunDir {
    path: PathBuf,
    name: String,
}

impl RunDir {
    /// Creates `root/<name>_<unix_secs>/` (and `root` if needed), a new directory: if
    /// another run of `name` took that second, `root/<name>_<k>_<unix_secs>/` with the
    /// first free k = 1, 2, …, so the last `_` segment is always the start second
    /// ([`start_secs`](Self::start_secs) reads it). `name` is also the title of the metrics plot.
    ///
    /// Examples pass `Path::new(env!("CARGO_MANIFEST_DIR")).join("runs")` as `root`.
    ///
    /// # Errors
    /// If the clock is before 1970 or the directory can't be created.
    pub fn create(root: &Path, name: &str) -> io::Result<Self> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_secs();
        Self::create_at(root, name, stamp)
    }

    /// [`create`](Self::create) at the second `stamp`; tests fix it.
    fn create_at(root: &Path, name: &str, stamp: u64) -> io::Result<Self> {
        std::fs::create_dir_all(root)?;
        let mut path = root.join(format!("{name}_{stamp}"));
        let mut k = 0;
        // `create_dir` fails on an existing directory, so two runs never share one
        while let Err(e) = std::fs::create_dir(&path) {
            if e.kind() != io::ErrorKind::AlreadyExists {
                return Err(e);
            }
            k += 1;
            path = root.join(format!("{name}_{k}_{stamp}"));
        }
        Ok(Self {
            path,
            name: name.to_string(),
        })
    }

    /// The second the run started, the last `_` segment of its directory's name as
    /// [`create`](Self::create) writes it; `None` if that segment is not a number (a
    /// directory named otherwise).
    pub fn start_secs(&self) -> Option<u64> {
        self.path
            .file_name()?
            .to_str()?
            .rsplit_once('_')?
            .1
            .parse()
            .ok()
    }

    /// Opens an existing run directory. Requires only that `dir` is a directory; each
    /// reader checks its own file.
    ///
    /// # Errors
    /// [`io::ErrorKind::NotFound`] if `dir` is not a directory.
    pub fn open(dir: impl Into<PathBuf>) -> io::Result<Self> {
        let path = dir.into();
        if !path.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no run directory at {}", path.display()),
            ));
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Self { path, name })
    }

    /// The run directory itself.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Draws `plots.png` (loss curves and learning rate) from `metrics`, titled with the
    /// run's name: an end-of-run action. A missing gnuplot only skips the plot, with a
    /// warning on stderr.
    pub fn save_plot(&self, metrics: &[EpochMetrics]) {
        if let Err(e) = plots::plot_metrics(self.path.join(PLOTS_PNG), metrics, &self.name) {
            eprintln!("warning: skipping {PLOTS_PNG} ({e})");
        }
    }

    fn load_config<C: Config>(&self, file: &str) -> Result<C, Box<dyn Error>> {
        let path = self.path.join(file);
        C::load(&path).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The config file `name`, or `None` if the run has none.
    fn optional_config<C: Config>(&self, name: &str) -> Result<Option<C>, Box<dyn Error>> {
        if self.path.join(name).exists() {
            self.load_config(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Drops the rows of the step file `name` for epochs `next_epoch` and later; nothing to
    /// do without the file.
    fn truncate_steps(&self, name: &str, next_epoch: usize) -> io::Result<()> {
        let path = self.path.join(name);
        if !path.exists() {
            return Ok(());
        }
        // its first column is the epoch, as in metrics.csv
        csv::truncate_metrics_csv(path, next_epoch)
    }

    /// Appends `row` to its step file ([`append_gn_step`](Self::append_gn_step),
    /// [`append_lbfgs_step`](Self::append_lbfgs_step)).
    ///
    /// # Errors
    /// As those.
    pub fn append_step(&self, row: StepRow<'_>) -> io::Result<()> {
        match row {
            StepRow::GaussNewton(r) => self.append_gn_step(r),
            StepRow::Lbfgs(r) => self.append_lbfgs_step(r),
        }
    }

    /// The passes summed over the step file `name`, `None` without the file.
    fn step_passes(&self, name: &str) -> io::Result<Option<StepFilePasses>> {
        let path = self.path.join(name);
        if !path.exists() {
            return Ok(None);
        }
        csv::sum_passes(path).map(Some)
    }

    /// The run's files worth viewing beside its metrics, those present, sorted by name:
    /// the three configs, `costs.json`, `errors.json` ([`ERRORS_JSON`]), `initial.json`
    /// (replication CP1.5), `gn_steps.csv`
    /// (Gauss–Newton runs), `lbfgs_steps.csv` (L-BFGS runs) and every `.png`
    /// (`plots.png`, `prediction_<k>.png`). Not the weights, checkpoint, normalizers or
    /// `metrics.csv`, and no symbolic link, so nothing outside the directory is picked up.
    /// The MLflow exporter (Phase 8 T1) uploads these.
    ///
    /// # Errors
    /// If the directory can't be listed.
    pub fn artifacts(&self) -> io::Result<Vec<PathBuf>> {
        let named = [
            MODEL_CFG,
            TRAIN_CFG,
            DATA_CFG,
            COSTS,
            ERRORS_JSON,
            INITIAL_JSON,
            GN_STEPS_CSV,
            LBFGS_STEPS_CSV,
        ];
        let mut files = Vec::new();
        for entry in std::fs::read_dir(&self.path)? {
            let entry = entry?;
            // `DirEntry::file_type` does not follow symbolic links, so links are skipped
            let is_file = entry.file_type()?.is_file();
            let path = entry.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if is_file && (named.contains(&&*name) || name.ends_with(".png")) {
                files.push(path);
            }
        }
        files.sort();
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::{
        data::{
            loaders::{base_dataset::DatasetConfig, common::Normalizers, darcy::DarcyConfig},
            transforms::normalizers::UnitGaussianNormalizer,
        },
        models::{
            fno::{FNO, FNOConfig},
            predict::predict_host,
            registry::ModelConfig,
        },
        training::config::TrainingConfig,
    };
    use burn::{config::Config, optim::ModuleOptimizer, tensor::Device};
    use ndarray::{Array4, ArrayD, IxDyn};

    fn model_config() -> FNOConfig {
        FNOConfig::new(vec![3, 3], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1)
            .with_padding(Some(2))
    }

    fn data_config() -> DarcyConfig {
        DarcyConfig::new(
            DatasetConfig {
                n_train: 2,
                n_test: 1,
            },
            5,
        )
    }

    /// A fresh, empty root under the system temp dir, unique to `test` and this process.
    fn fresh_root(test: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("sciml_rs_runs_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    fn metrics() -> Vec<EpochMetrics> {
        vec![
            EpochMetrics {
                epoch: 0,
                train_mse: 0.5,
                train_l2: 0.3,
                test_l2: 0.4,
                current_lr: 1e-3,
                epoch_time_s: Some(2.5),
            },
            EpochMetrics {
                epoch: 1,
                train_mse: 0.25,
                train_l2: 0.15,
                test_l2: 0.2,
                current_lr: 5e-4,
                epoch_time_s: Some(2.25),
            },
        ]
    }

    #[test]
    fn create_twice_in_one_second_gives_two_directories() {
        let root = fresh_root("create_twice");
        let dirs: Vec<PathBuf> = (0..3)
            .map(|_| RunDir::create_at(&root, "run", 100).unwrap().path)
            .collect();
        let names: Vec<_> = dirs
            .iter()
            .map(|d| d.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(names, ["run_100", "run_1_100", "run_2_100"]);
        assert!(dirs.iter().all(|d| d.is_dir()));
        assert!(
            dirs.iter()
                .all(|d| RunDir::open(d).unwrap().start_secs() == Some(100))
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn start_secs_is_none_without_a_stamp() {
        let root = fresh_root("no_stamp");
        let dir = root.join("learner_run");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(RunDir::open(&dir).unwrap().start_secs(), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn save_open_load_fno_round_trips_bit_identically() {
        let device = Device::default();
        let root = fresh_root("round_trip");
        let run = RunDir::create(&root, "test_fno").unwrap();
        assert!(run.path().starts_with(&root));
        let model: FNO<4> = model_config().init::<4>(&device);
        run.save_configs(&model_config(), &TrainingConfig::new(), &data_config())
            .unwrap();
        run.save_weights(&model).unwrap();
        assert!(run.path().join("model_weights.bpk").exists());

        let opened = RunDir::open(run.path()).unwrap();
        let loaded: FNO<4> = opened.load_model(&device).unwrap();
        let x = Array4::from_shape_fn((2, 8, 8, 1), |(k, i, j, _)| {
            ((k * 64 + i * 8 + j) as f32 * 0.37).sin()
        });
        let saved_out = predict_host(&model, x.view().into_dyn(), 2, &device);
        let loaded_out = predict_host(&loaded, x.view().into_dyn(), 2, &device);
        assert_eq!(saved_out, loaded_out);

        let data: DarcyConfig = opened.data_config().unwrap();
        assert_eq!(data.s(), data_config().s());
        assert_eq!(
            opened.model_config::<FNOConfig>().unwrap().modes,
            model_config().modes
        );
        assert_eq!(
            opened.training_config().unwrap().seed,
            TrainingConfig::new().seed
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// An epoch's weights go to `model_weights_epoch<k>.bpk` beside the final weights and
    /// [`load_weights`] reads them back bit for bit into a model drawn apart (replication
    /// CP5.3, `SAVE_EPOCHS` and `INIT_WEIGHTS`); a file of another architecture, with a
    /// tensor more or one fewer, is refused rather than loaded in part.
    #[test]
    fn epoch_weights_round_trip_bit_identically() {
        let device = Device::default();
        let root = fresh_root("epoch_weights");
        let run = RunDir::create(&root, "test_fno").unwrap();
        let model: FNO<4> = model_config().init::<4>(&device);
        let path = run.save_epoch_weights(3, &model).unwrap();
        assert_eq!(path, run.path().join("model_weights_epoch3.bpk"));
        assert!(path.exists() && !run.path().join("model_weights.bpk").exists());

        let drawn: FNO<4> = model_config().init::<4>(&device);
        let x = Array4::from_shape_fn((2, 8, 8, 1), |(k, i, j, _)| {
            ((k * 64 + i * 8 + j) as f32 * 0.37).sin()
        });
        let out = |m: &FNO<4>| predict_host(m, x.view().into_dyn(), 2, &device);
        assert_ne!(out(&drawn), out(&model), "a fresh draw differs");
        let loaded = load_weights(drawn, &path).unwrap();
        assert_eq!(out(&loaded), out(&model));

        let deeper = model_config().with_n_layers(2);
        let deeper_path = run
            .save_epoch_weights(4, &deeper.init::<4>(&device))
            .unwrap();
        assert!(load_weights(model_config().init::<4>(&device), &deeper_path).is_err());
        assert!(load_weights(deeper.init::<4>(&device), &path).is_err());

        // a resumed run re-trains the epochs after its checkpoint: the file is replaced
        let retrained: FNO<4> = model_config().init::<4>(&device);
        assert_eq!(run.save_epoch_weights(3, &retrained).unwrap(), path);
        let reloaded = load_weights(model_config().init::<4>(&device), &path).unwrap();
        assert_eq!(out(&reloaded), out(&retrained));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `init_weights.json` holds the source as given, only for a run started from it.
    #[test]
    fn init_weights_round_trip() {
        let root = fresh_root("init_weights");
        let run = RunDir::create(&root, "test_fno").unwrap();
        assert_eq!(run.init_weights().unwrap(), None);
        let source = Path::new("runs/prefix_1/model_weights_epoch10.bpk");
        run.save_init_weights(source).unwrap();
        assert_eq!(run.init_weights().unwrap().as_deref(), Some(source));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn metrics_and_normalizers_round_trip() {
        let root = fresh_root("metrics_normalizers");
        let run = RunDir::create(&root, "test_fno").unwrap();
        assert!(
            run.normalizers().unwrap().is_none(),
            "no normalizer files yet"
        );

        for m in &metrics() {
            run.append_metrics(m).unwrap();
        }
        let read = run.metrics().unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[1].epoch, 1);
        assert_eq!(read[0].train_mse, 0.5);
        assert_eq!(read[1].current_lr, 5e-4);
        assert_eq!(read[1].epoch_time_s, Some(2.25));

        let field = |seed: f64| {
            ArrayD::from_shape_fn(IxDyn(&[3, 2, 2]), |i| {
                (i[0] * 4 + i[1] * 2 + i[2]) as f64 + seed
            })
        };
        let saved = Normalizers {
            x: UnitGaussianNormalizer::fit(&field(0.0)),
            y: UnitGaussianNormalizer::fit(&field(1.0).mapv(|v| v * v)),
        };
        run.save_normalizers(&saved).unwrap();
        let loaded = run.normalizers().unwrap().expect("normalizers were saved");
        assert_eq!(loaded.x.mean(), saved.x.mean());
        assert_eq!(loaded.x.std(), saved.x.std());
        assert_eq!(loaded.y.mean(), saved.y.mean());
        assert_eq!(loaded.y.std(), saved.y.std());

        // predict needs both: a missing x normalizer names the run and the file
        std::fs::remove_file(run.path().join(X_NORMALIZER)).unwrap();
        let err = run
            .normalizers()
            .err()
            .expect("x_normalizer.json is missing");
        let msg = err.to_string();
        assert!(msg.contains(&run.path().display().to_string()), "{msg}");
        assert!(msg.contains("x_normalizer.json"), "{msg}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn costs_round_trip() {
        let root = fresh_root("costs");
        let run = RunDir::create(&root, "test_fno").unwrap();
        assert!(run.costs().unwrap().is_none(), "no costs.json yet");

        let mut costs = RunCosts {
            dataset_train_wall_time_s: Some(1.1),
            dataset_test_wall_time_s: Some(0.2),
            load_time_s: 3.5,
            training_time_s: 120.25,
            inference_time_s: None,
            host_to_device_bytes_train: 1000 * 64 * 64 * 2 * 4,
            host_to_device_bytes_test: 200 * 64 * 64 * 2 * 4,
            peak_gpu_memory: "unavailable".to_string(),
            backend_features: vec!["flex".to_string()],
            device: "Flex(Cpu)".to_string(),
            git_commit: "abc123".to_string(),
            num_params: 1_188_353,
            optimisation_steps: Some(500 * 50),
            resumes: Some(1),
            forward_passes: Some(500 * 50),
            backward_passes: Some(500 * 50),
            construction_products: None,
        };
        run.save_costs(&costs).unwrap();
        // predict completes the file written by training
        let mut read = run.costs().unwrap().expect("costs were saved");
        assert_eq!(read.inference_time_s, None);
        read.inference_time_s = Some(0.75);
        run.save_costs(&read).unwrap();
        costs.inference_time_s = Some(0.75);
        let read = run.costs().unwrap().expect("costs were saved");
        assert_eq!(
            burn::config::config_to_json(&read),
            burn::config::config_to_json(&costs)
        );

        // a costs.json as Phase 5 runs wrote it, before optimisation_steps
        let phase5 = r#"{"dataset_train_wall_time_s": 1.1, "dataset_test_wall_time_s": 0.2,
            "load_time_s": 3.5, "training_time_s": 120.25, "inference_time_s": null,
            "host_to_device_bytes_train": 8, "host_to_device_bytes_test": 4,
            "peak_gpu_memory": "unavailable", "backend_features": ["cuda"],
            "device": "Cuda(0)", "git_commit": "abc123", "num_params": 2368001}"#;
        std::fs::write(run.path().join(COSTS), phase5).unwrap();
        let read = run.costs().unwrap().expect("costs were saved");
        assert_eq!(read.optimisation_steps, None);
        assert_eq!(read.resumes, None);
        assert_eq!((read.forward_passes, read.backward_passes), (None, None));

        std::fs::write(run.path().join(COSTS), "{").unwrap();
        let msg = run.costs().expect_err("a broken costs.json").to_string();
        assert!(msg.contains("costs.json"), "{msg}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// No `checkpoint.bin` reads as `None`; a truncated, overlong or foreign one is an
    /// error naming the file, not a panic.
    #[test]
    fn missing_or_broken_checkpoint() {
        use burn::{lr_scheduler::cosine::CosineAnnealingLrSchedulerConfig, optim::AdamConfig};
        let device = Device::default();
        let root = fresh_root("checkpoint");
        let run = RunDir::create(&root, "test_fno").unwrap();
        run.save_configs(&model_config(), &TrainingConfig::new(), &data_config())
            .unwrap();
        assert!(run.checkpoint_of::<FNO<4>>(&device).unwrap().is_none());

        let model: FNO<4> = model_config().init::<4>(&device);
        let optim: ModuleOptimizer = AdamConfig::new().init();
        let scheduler = CosineAnnealingLrSchedulerConfig::new(1e-3, 10)
            .init()
            .unwrap();
        let state = CheckpointState {
            next_epoch: 25,
            resumes: 0,
            training_time_s: 12.5,
        };
        run.save_checkpoint(&state, &model, &optim, &scheduler)
            .unwrap();
        assert!(!run.path().join(CHECKPOINT_TMP).exists());
        let read = run
            .checkpoint_of::<FNO<4>>(&device)
            .unwrap()
            .expect("saved");
        assert_eq!(read.state, state);

        let path = run.path().join(CHECKPOINT);
        let bytes = std::fs::read(&path).unwrap();
        let longer = [bytes.as_slice(), b"x"].concat();
        for broken in [
            &bytes[..bytes.len() / 2],
            &bytes[..12],
            &longer[..],
            &b"not a checkpoint at all"[..],
        ] {
            std::fs::write(&path, broken).unwrap();
            let msg = run
                .checkpoint_of::<FNO<4>>(&device)
                .err()
                .expect("a broken checkpoint")
                .to_string();
            assert!(msg.contains("checkpoint.bin"), "{msg}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn open_needs_only_the_directory() {
        // a pre-T2 Learner run: no data_cfg.json, no metrics.csv, no normalizers
        let root = fresh_root("open_partial");
        std::fs::create_dir_all(&root).unwrap();
        let run = RunDir::open(&root).unwrap();
        assert!(run.normalizers().unwrap().is_none());
        assert!(run.costs().unwrap().is_none());
        assert!(run.data_config::<DarcyConfig>().is_err());
        assert_eq!(run.metrics().unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(run.load_model::<FNO<4>>(&Device::default()).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn open_reports_a_missing_run() {
        let err = RunDir::open(std::env::temp_dir().join("sciml_rs_no_such_run")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[cfg(unix)]
    #[test]
    fn artifacts_skip_symbolic_links() {
        let root = fresh_root("artifacts_symlink");
        let run = RunDir::create(&root, "test_fno").unwrap();
        std::fs::write(run.path().join("plots.png"), b"x").unwrap();
        std::fs::write(root.join("outside.png"), b"x").unwrap();
        std::os::unix::fs::symlink(root.join("outside.png"), run.path().join("linked.png"))
            .unwrap();
        assert_eq!(run.artifacts().unwrap(), vec![run.path().join("plots.png")]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    // replication CP1.5: the MLflow export uploads the initial point too
    #[test]
    fn artifacts_include_initial_json() {
        let root = fresh_root("artifacts_initial");
        let run = RunDir::create(&root, "test_fno").unwrap();
        run.save_initial(&InitialPoint::new(0.75)).unwrap();
        assert_eq!(
            run.artifacts().unwrap(),
            vec![run.path().join(INITIAL_JSON)]
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A run directory as written before CM0.4: `model_cfg.json` without `kind`.
    fn pre_registry_run(test: &str) -> (PathBuf, RunDir, FNO<4>) {
        let device = Device::default();
        let root = fresh_root(test);
        let run = RunDir::create(&root, "test_fno").unwrap();
        run.save_configs(&model_config(), &TrainingConfig::new(), &data_config())
            .unwrap();
        model_config().save(run.path().join(MODEL_CFG)).unwrap();
        let model: FNO<4> = model_config().init::<4>(&device);
        run.save_weights(&model).unwrap();
        (root, run, model)
    }

    #[test]
    fn a_run_without_kind_loads_as_the_fno_bit_identically() {
        let device = Device::default();
        let (root, run, model) = pre_registry_run("no_kind");
        let json = std::fs::read_to_string(run.path().join(MODEL_CFG)).unwrap();
        assert!(!json.contains("kind"));

        let opened = RunDir::open(run.path()).unwrap();
        assert_eq!(opened.model_config::<FNOConfig>().unwrap().padding, Some(2));
        let Ok(ModelConfig::Fno(any)) = opened.any_model_config() else {
            panic!("not the FNO")
        };
        assert_eq!(any.modes, model_config().modes);
        let loaded: FNO<4> = opened.load_model(&device).unwrap();
        let x = Array4::from_shape_fn((2, 8, 8, 1), |(k, i, j, _)| {
            ((k * 64 + i * 8 + j) as f32 * 0.37).sin()
        });
        assert_eq!(
            predict_host(&model, x.view().into_dyn(), 2, &device),
            predict_host(&loaded, x.view().into_dyn(), 2, &device)
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_new_run_writes_kind_and_reads_as_a_plain_config() {
        let root = fresh_root("writes_kind");
        let run = RunDir::create(&root, "test_fno").unwrap();
        run.save_configs(&model_config(), &TrainingConfig::new(), &data_config())
            .unwrap();
        let path = run.path().join(MODEL_CFG);
        let json = std::fs::read_to_string(&path).unwrap();
        assert!(json.starts_with("{\n  \"kind\": \"fno\",\n"), "{json}");
        // what a reader built before CM0.4 does
        let plain = FNOConfig::load(&path).unwrap();
        assert_eq!(
            burn::config::config_to_json(&plain),
            burn::config::config_to_json(&model_config())
        );
        assert_eq!(run.any_model_config().unwrap().kind(), "fno");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_run_of_another_kind_is_an_error_naming_it() {
        let device = Device::default();
        let (root, run, _) = pre_registry_run("other_kind");
        let path = run.path().join(MODEL_CFG);
        let json = std::fs::read_to_string(&path).unwrap();

        std::fs::write(&path, json.replacen('{', "{\"kind\": \"pointwise\",", 1)).unwrap();
        let err = run.model_config::<FNOConfig>().unwrap_err().to_string();
        assert!(
            err.ends_with("a model of kind `pointwise`, not `fno`"),
            "{err}"
        );
        let err = run.load_model::<FNO<4>>(&device).unwrap_err().to_string();
        assert!(
            err.ends_with("a model of kind `pointwise`, not `fno`"),
            "{err}"
        );
        let err = run.any_model_config().unwrap_err().to_string();
        assert!(
            err.ends_with("unknown model kind `pointwise`; registered: fno, uno"),
            "{err}"
        );

        std::fs::write(&path, json.replacen('{', "{\"kind\": \"fno\",", 1)).unwrap();
        assert!(run.load_model::<FNO<4>>(&device).is_ok());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
