//! FNO on 2D Navier–Stokes as a space-time problem (replication CP4.3)
//!
//! Li et al.'s `fourier_3d.py` (commit `fd7b0ded5370`, 2021-08-16) at PETScML's reference
//! setting (Zampini et al. 2024, §4.1.2; proposal `docs/design/petscml-replication.md`
//! §2.1): the vorticity's first 10 steps on 64 × 64 map to the next 40, 1,000 train and 200
//! test samples, an `FNO<5>` with 8 modes per axis and width 20; AdamW, weight decay 1e-4,
//! batch 10, lr 1e-3 halved every `EPOCHS / 5` epochs (100 at 500), the mean squared
//! relative L² (eq. 6). Structurally `examples/train/darcy.rs`; see `train_burgers` for the
//! annotated version.
//!
//! Run with (the optimiser is named: this example has no Adam default):
//! OPTIMIZER=adamw cargo run --release --example train_navier_stokes
//! (Flex on the Mac: Metal's GPU watchdog killed the first epoch of the smoke run.)
//!
//! Environment variables:
//! - `OPTIMIZER`: `adamw` (PETScML's reference) or `gauss-newton` (O1's arm, for CP4.4).
//! - `NS_FILE`: the data file under `datasets/` (default `ns_V1e-3_N1200_T50.mat`; the
//!   proposal's `NavierStokes_V1e-3_N5000_T50.mat` has the same layout but is likely MAT
//!   v7.3, which the reader does not take yet: CP4.3's plan, open question 2). The test set is the file's
//!   last `N_TEST` samples, so the two files score on different test sets; the run's
//!   `data_cfg.json` names the file.
//! - `N_TRAIN`, `N_TEST` (defaults 1,000 and 200): fewer for a smoke run. At 1,000 the
//!   repeated inputs `[1000, 64, 64, 40, 10]` are 6.6 GB in f32, uploaded once to the device.
//! - `SEED`, `EPOCHS` (default 500), `WEIGHT_DECAY`, `LEARNING_RATE`, the `GN_*` variables
//!   and `TIME_BUDGET_S` (AdamW and Gauss–Newton; replication CP4.4b) as in `train_burgers`.
//!   Gauss–Newton's full batch of 1,000 does not fit on an A100 in one pass: `GN_CHUNK=50`
//!   takes it in chunks (D7, replication CP4.4a; `docs/replication/results/CP4.4.md`).
//! - P5's arms (replication CP5.3; `common`'s docs): `GN_LAMBDA_FIXED=1e-8` (GN-fixed, D17),
//!   `SAVE_EPOCHS` and `INIT_WEIGHTS` (the hybrid, D18); `navier_stokes_conditioning`
//!   measures κ of G + μI at saved weights.
//!
//! A run checkpoints every 25 epochs (`CHECKPOINT_EVERY`) and after the last, and resumes with
//! `-- --resume runs/<run_dir>`; it writes `costs.json` and its normalisers.

mod common;
mod fourier_3d;

use burn::tensor::Device;
use common::{Arm, Data, GnLiterals, Literals};
use sciml_rs::neural_operators::{
    data::{
        catalogue::NavierStokesFiles,
        loaders::{
            base_dataset::DatasetConfig,
            navier_stokes::{NavierStokesConfig, load_navier_stokes},
        },
    },
    models::fno::FNO,
    training::config::{TrainLoss, TrainingConfig},
};
use std::path::Path;

/// A new run from the literals below and the environment: creates its directory and saves
/// its configs there before training, so `--resume` can read them.
fn new_run() -> common::Session<FNO<5>, NavierStokesConfig> {
    let data_cfg = DatasetConfig {
        n_train: common::env_var("N_TRAIN").unwrap_or(1000),
        n_test: common::env_var("N_TEST").unwrap_or(200),
    };
    let file =
        std::env::var("NS_FILE").unwrap_or_else(|_| NavierStokesFiles::V1E3_N1200.to_string());
    // fourier_3d.py's T_in = 10 steps in, T = 40 out (the config's defaults)
    let dataset_cfg = NavierStokesConfig::new(data_cfg.clone(), file);

    let model_cfg = fourier_3d::fourier_3d(dataset_cfg.t_in);

    let seed = common::env_var("SEED").unwrap_or(TrainingConfig::new().seed);
    let lit = Literals {
        epochs: 500,
        batch_size: 10,
        learning_rate: 1e-3,
        weight_decay: 1e-4,
        // the cosine's floor; AdamW's step schedule does not use it
        min_lr: 1e-5,
        // no Adam: the optimiser is named
        plain_arms: &[Arm::AdamW],
        // O1's Gauss-Newton arm (D12) for CP4.4, whose batch is D7's to propose
        gn: Some(GnLiterals {
            batch_size: data_cfg.n_train,
            cg_max_iters: 100,
            lambda_init: 1.0,
            weight_decay: 1e-4,
            hutchinson: true,
            hutchinson_probes: 10,
            adjoint_check_every: 10,
            hybrid_adam_epochs: None,
            grid_side: None,
            periodic_points: None,
        }),
        lbfgs: None,
        soap: None,
    };
    // PETScML's eq. 6 on the Adam path
    let train_cfg = common::training_config(seed, &lit).with_loss(Some(TrainLoss::SquaredRelL2));
    let (train_cfg, model_cfg) = common::incremental(train_cfg, model_cfg);

    common::create_run("navier_stokes_fno", "", model_cfg, train_cfg, dataset_cfg)
}

fn main() {
    let device = Device::default().autodiff();
    println!("device: {device:?}");

    let session = common::session::<FNO<5>, NavierStokesConfig>(&device, new_run);

    let data_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("datasets")
        .join(&session.data_cfg.file);
    assert!(
        data_path.exists(),
        "Navier–Stokes data not found at {}\nLi et al.'s ν = 1e-3 file (replication CP4.1)",
        data_path.display()
    );

    let data = Data::load(|| {
        let (train, test, normalizers) = load_navier_stokes::<f32>(&data_path, &session.data_cfg)
            .unwrap_or_else(|e| panic!("could not load Navier–Stokes data: {e}"));
        (train, test, Some(normalizers))
    });
    println!(
        "navier-stokes ({}): {} train / {} test, inputs {:?}",
        session.data_cfg.file,
        data.train.len(),
        data.test.len(),
        &data.train.inputs().shape()[1..]
    );

    // The trainer decodes predictions with y before the loss; targets stay physical
    common::train_and_save::<FNO<5>, 5, 4, _>(session, data, &device, &[], None);
}
