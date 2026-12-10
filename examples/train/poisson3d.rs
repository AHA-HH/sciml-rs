//! FNO on 3D Poisson on the Chebyshev grid (3D CL4.1): `FNO<5>` on the 3D splits of
//! `generate_poisson3d`, n nodes per axis, s on the model grid (default s = n − 1); n = 65
//! by default.
//!
//! Run with: cargo run --release --example train_poisson3d [-- [<padding>] [<n>] [<s>] [<seed>]]
//! (CPU by default; add `--features metal` or, with `--no-default-features`,
//! `--features cuda` for a GPU). n is one of `catalogue::GENERATED_3D` (33 for tests and
//! Mac runs, 65 for training, D5, D8); the modes are min(12, s/2) per axis (D4). `EPOCHS`
//! overrides the epochs, for a short run (CL4.1's, on the Mac):
//! EPOCHS=2 cargo run --release --features metal --example train_poisson3d -- 4 33
//!
//! A run writes a checkpoint every `CHECKPOINT_EVERY` epochs and after the last; `--resume`
//! continues an interrupted run from it with the configs the run saved, truncating
//! `metrics.csv` to the checkpoint's epoch:
//! cargo run --release --example train_poisson3d -- --resume runs/<run_dir>
//!
//! `train_poisson` for 3D (proposal §6: a separate example, `train_poisson` unchanged),
//! with its Adam path and literals and D4's model and batch. Not here (proposal §1.3, or
//! not needed for 3D yet): Gauss–Newton, `TRAIN_DEVICES`, training subsets, MLflow. The
//! loader transfers every sample from the CGL grid to the uniform grid along each axis
//! (CONVENTIONS §12); `data_cfg.json` is the 2D `PoissonConfig`, with the 3D split files.
//! The run records `costs.json` as `train_poisson` does, through `examples/train/common.rs`
//! (3D CL4.3): `OPTIMIZER` takes only `adam`, `WEIGHT_DECAY` overrides Adam's.
//! `predict_poisson3d` evaluates the run. Needs the chosen set's dataset: see datasets/README.md.
//!
//! `PROBLEM=laplace` trains a new run on the 3D Laplace splits of `generate_laplace3d` (3D
//! CL5.1d; `catalogue::GENERATED_LAPLACE_3D`): the input D6's blend of the face data g, the
//! target the harmonic u, run name `laplace3d_fno_…`; unset or `poisson`, the 3D Poisson
//! splits. A resumed run keeps the problem its data config names:
//! PROBLEM=laplace EPOCHS=2 cargo run --release --features metal --example train_poisson3d -- 4 33

mod common;

use burn::{config::Config, tensor::Device};
use common::{Arm, Data, Literals};
use sciml_rs::neural_operators::{
    chebyshev::TRANSFER_DEGREE,
    data::{
        catalogue::{Dataset3d, Problem3d},
        loaders::{
            base_dataset::DatasetConfig,
            poisson::{
                DatasetSource, PoissonConfig, SidecarRecord, SplitSource, load_laplace_uniform_3d,
                load_poisson_uniform_3d,
            },
        },
    },
    models::fno::{FNO, FNOConfig},
    runs::RunDir,
    training::config::TrainingConfig,
};
use std::path::{Path, PathBuf};

/// The set used when no n is given: the training set (D5).
const DEFAULT_N: usize = 65;
const N_TRAIN: usize = 1000;
/// The whole test split.
const N_TEST: usize = 200;

// D4: width 32, 4 layers, modes 12³, batch 20 at s = 32 and 64; the rest as train_poisson
/// Fourier modes per axis at large s; m = min(MAX_MODES, s/2).
const MAX_MODES: usize = 12;
const WIDTH: usize = 32;
const N_LAYERS: usize = 4;
const EPOCHS: usize = 500;
const BATCH_SIZE: usize = 20;
const LEARNING_RATE: f64 = 1e-3;
const WEIGHT_DECAY: f32 = 1e-4;
const MIN_LR: f64 = 1e-5;
/// Zero cells appended to each spatial axis (CONVENTIONS §3), 2D Phase 4's choice.
const PADDING: usize = 4;

/// The `i`-th command-line argument as a number, or `default` when it is absent.
///
/// # Panics
/// If the argument does not parse, naming it `name`.
fn arg<T: std::str::FromStr>(i: usize, name: &str, default: T) -> T
where
    T::Err: std::fmt::Display,
{
    match std::env::args().nth(i) {
        Some(arg) => arg
            .parse()
            .unwrap_or_else(|e| panic!("{name} argument must be an integer, got {arg:?}: {e}")),
        None => default,
    }
}

/// `datasets/poisson/` in the repository.
fn datasets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson")
}

/// The sidecar of one split of `set`.
///
/// # Panics
/// If it can't be read.
fn sidecar(set: Dataset3d, split: &str) -> SidecarRecord {
    let path = datasets().join(set.json(split));
    SidecarRecord::load(&path)
        .unwrap_or_else(|e| panic!("could not read the sidecar {}: {e}", path.display()))
}

/// A new run from the command-line arguments and the literals above: creates its
/// directory and saves its configs there before training, so `--resume` can read them.
fn new_run(device: &Device) -> (RunDir, FNOConfig, TrainingConfig, PoissonConfig) {
    let padding = arg(1, "padding", PADDING);
    let n = arg(2, "n", DEFAULT_N);
    let problem = common::env_var("PROBLEM").unwrap_or(Problem3d::Poisson);
    let set = Dataset3d::lookup(problem, n).unwrap_or_else(|e| panic!("{e}"));
    let s = arg(3, "s", n - 1);
    let seed = arg(4, "seed", TrainingConfig::new().seed);
    let lit = Literals {
        epochs: EPOCHS,
        batch_size: BATCH_SIZE,
        learning_rate: LEARNING_RATE,
        weight_decay: WEIGHT_DECAY,
        min_lr: MIN_LR,
        // OPTIMIZER takes only adam here (the author, 2026-12-02)
        plain_arms: &[Arm::Adam],
        gn: None,
        hybrid_adam_epochs: None,
        lbfgs: None,
        soap: None,
    };
    let train_cfg = common::training_config(seed, &lit);
    let epochs = train_cfg.epochs;
    let modes = MAX_MODES.min(s / 2);

    println!(
        "device: {device:?}, problem: {}, padding: {padding}, n: {n}, s: {s}, modes: {modes}³, \
         K: {}, seed: {seed}, epochs: {epochs}",
        problem.name(),
        set.k
    );

    let (train_sidecar, test_sidecar) = (sidecar(set, "train"), sidecar(set, "test"));
    let split = |split: &str, sidecar: &SidecarRecord| {
        SplitSource::new(set.npz(split), sidecar.git_commit.clone())
    };
    let dataset_cfg = PoissonConfig::new(
        DatasetConfig {
            n_train: N_TRAIN,
            n_test: N_TEST,
        },
        n,
    )
    .with_s(Some(s))
    .with_source(Some(DatasetSource::new(
        set.k,
        TRANSFER_DEGREE,
        split("train", &train_sidecar),
        split("test", &test_sidecar),
    )));

    let model_cfg = FNOConfig::new(vec![modes; 3], 1, 1)
        .with_hidden_channels(WIDTH)
        .with_n_layers(N_LAYERS)
        .with_padding(Some(padding));
    let (train_cfg, model_cfg) = common::incremental(train_cfg, model_cfg);
    let stem = format!("{}_fno_n{n}_s{s}_p{padding}", problem.prefix());
    let run = common::create_run(&stem, "", &model_cfg, &train_cfg, &dataset_cfg);
    (run, model_cfg, train_cfg, dataset_cfg)
}

fn main() {
    let device = Device::default().autodiff();
    let session = common::session::<FNO<5>, PoissonConfig>(&device, || new_run(&device));
    let set = session.data_cfg.set_3d().unwrap_or_else(|e| panic!("{e}"));

    let train_path = datasets().join(set.npz("train"));
    let test_path = datasets().join(set.npz("test"));
    for p in [&train_path, &test_path] {
        assert!(
            p.exists(),
            "3D dataset not found at {}\nSee datasets/README.md",
            p.display()
        );
    }
    let (train_sidecar, test_sidecar) = (sidecar(set, "train"), sidecar(set, "test"));

    let data = Data::load(|| {
        let loaded = match set.problem {
            Problem3d::Poisson => {
                load_poisson_uniform_3d::<f32>(&train_path, &test_path, &session.data_cfg)
            }
            Problem3d::Laplace => {
                load_laplace_uniform_3d::<f32>(&train_path, &test_path, &session.data_cfg)
            }
        };
        let (train, test, normalizers) =
            loaded.unwrap_or_else(|e| panic!("could not load the 3D data: {e}"));
        (train, test, Some(normalizers))
    });
    let data = Data {
        dataset_wall_time_s: Some((train_sidecar.wall_time_s, test_sidecar.wall_time_s)),
        ..data
    };
    println!(
        "{}: {} train / {} test, n={} -> s={}",
        set.npz("train"),
        data.train.inputs().shape()[0],
        data.test.inputs().shape()[0],
        session.data_cfg.n,
        data.train.inputs().shape()[1]
    );

    // as train_poisson: the y normalizer decodes predictions and targets during training,
    // predictions only during evaluation
    common::train_and_save::<FNO<5>, 5, 4, _>(session, data, &device, &[], None);
}
