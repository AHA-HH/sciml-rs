//! FNO on 2D Darcy flow
//!
//! Run with: cargo run --release --example train_darcy
//! (CPU by default; add `--features metal` or `--features cuda` for a GPU -
//! see "Backends" in the README).
//!
//! Structurally identical to `examples/train/burgers.rs` - see that file for the
//! fully annotated version. The differences: `modes` has two entries instead of
//! one and the targets are normalized which the trainer has to undo before
//! computing the loss.
//!
//! Environment variables (optimisers CO1.2, for O1's Darcy cells; unset, the run is as
//! before): `OPTIMIZER` (`adam`, `adamw` or `gauss-newton`), `WEIGHT_DECAY`, the `GN_*`
//! variables, `SEED`, `EPOCHS` and `TIME_BUDGET_S`, as in `train_burgers`; Gauss–Newton
//! defaults to O1's arm (D12: full batch, CG cap 100, the Hutchinson diagonal, μ = 1e-4).
//! A run checkpoints every 25 epochs and after the last, and resumes with
//! `-- --resume runs/<run_dir>`; it writes `costs.json` and, with Gauss–Newton,
//! `gn_steps.csv`.

mod common;

use burn::tensor::Device;
use common::{Arm, Data, GnLiterals, Literals};
use sciml_rs::neural_operators::data::catalogue::DarcyFiles;
use sciml_rs::neural_operators::{
    data::loaders::{
        base_dataset::DatasetConfig,
        darcy::{DarcyConfig, load_darcy_uniform},
    },
    models::fno::{FNO, FNOConfig},
    runs::RunDir,
    training::config::TrainingConfig,
};
use std::path::Path;

/// A new run from the literals below and the environment: creates its directory and saves
/// its configs there before training, so `--resume` can read them.
fn new_run() -> (RunDir, FNOConfig, TrainingConfig, DarcyConfig) {
    let data_cfg = DatasetConfig {
        n_train: 1000,
        n_test: 100,
    };

    // subsample rate is 5 -> s = (421-1)/5 + 1 = 85 grid points per axis,
    // the paper's setting. Non-power-of-two sizes are fine: the FFT falls
    // back to Bluestein's algorithm.
    let dataset_cfg = DarcyConfig::new(data_cfg.clone(), 5);

    let model_cfg = FNOConfig::new(
        // Two entries so a 2D FNO model. Same code path as Burgers' vec![16]
        vec![12, 12],
        1,
        1,
    )
    .with_hidden_channels(32)
    .with_n_layers(4)
    // None keeps the Li et al. U(0, 1/(I·O)) spectral init; the zero-mean
    // alternatives are SpectralInit::Normal and SpectralInit::SymmetricUniform
    .with_spectral_init(None)
    // Darcy is non-periodic, so pad the domain with 9 zero cells at the end
    // of each axis before the spectral layers (cropped after), as Li et al.'s
    // fourier_2d.py does. The padded 94 x 94 grid is not a power of two
    .with_padding(Some(9));

    let seed = common::env_var("SEED").unwrap_or(TrainingConfig::new().seed);
    let lit = Literals {
        epochs: 500,
        batch_size: 20,
        learning_rate: 1e-3,
        weight_decay: 1e-4,
        min_lr: 1e-5,
        plain_arms: &[Arm::Adam, Arm::AdamW],
        // O1's Gauss-Newton arm (D12), as train_burgers
        gn: Some(GnLiterals {
            // the full batch
            batch_size: data_cfg.n_train,
            cg_max_iters: 100,
            lambda_init: 1.0,
            weight_decay: 1e-4,
            hutchinson: true,
            hutchinson_probes: 10,
            adjoint_check_every: 10,
        }),
        hybrid_adam_epochs: None,
        lbfgs: None,
        soap: None,
    };
    let train_cfg = common::training_config(seed, &lit);
    let (train_cfg, model_cfg) = common::incremental(train_cfg, model_cfg);

    // Writes configs, metrics, checkpoints, normalizers and weights to
    // runs/<name>_<timestamp>/
    let run = common::create_run("darcy_fno", "", &model_cfg, &train_cfg, &dataset_cfg);
    (run, model_cfg, train_cfg, dataset_cfg)
}

fn main() {
    let device = Device::default().autodiff();
    println!("device: {device:?}");

    let session = common::session::<FNO<4>, DarcyConfig>(&device, new_run);

    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets");
    let train_path = datasets.join(DarcyFiles::TRAIN);
    let test_path = datasets.join(DarcyFiles::TEST);
    for p in [&train_path, &test_path] {
        assert!(
            p.exists(),
            "Darcy dataset not found at {}\nSee datasets/README.md",
            p.display()
        );
    }

    let data = Data::load(|| {
        let (train, test, normalizers) =
            load_darcy_uniform::<f32>(&train_path, &test_path, &session.data_cfg)
                .unwrap_or_else(|e| panic!("could not load Darcy data: {e}"));
        (train, test, Some(normalizers))
    });
    println!(
        "darcy: {} train / {} test at s={}",
        data.train.inputs().shape()[0],
        data.test.inputs().shape()[0],
        data.train.inputs().shape()[1]
    );

    // y_normalizer is fitted on y_train during loading. The trainer uses it
    // to decode both prediction and target during training, but only the
    // prediction during evaluation - y_test was never encoded
    common::train_and_save::<FNO<4>, 4, 3, _>(session, data, &device, &[], None);
}
