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
//!   proposal's `NavierStokes_V1e-3_N5000_T50.mat` also loads). The test set is the file's
//!   last `N_TEST` samples, so the two files score on different test sets; the run's
//!   `data_cfg.json` names the file.
//! - `N_TRAIN`, `N_TEST` (defaults 1,000 and 200): fewer for a smoke run. At 1,000 the
//!   repeated inputs `[1000, 64, 64, 40, 10]` are 6.6 GB in f32, uploaded once to the device.
//! - `SEED`, `EPOCHS` (default 500), `WEIGHT_DECAY`, `LEARNING_RATE`, the `GN_*` variables
//!   and `TIME_BUDGET_S` (Gauss–Newton) as in `train_burgers`.
//!
//! A run checkpoints every 25 epochs and after the last, and resumes with
//! `-- --resume runs/<run_dir>`; it writes `costs.json` and its normalisers.

mod common;

use burn::{module::Module, tensor::Device};
use common::{CHECKPOINT_EVERY, GnLiterals, Literals, Measured};
use sciml_rs::neural_operators::{
    data::{
        catalogue::NavierStokesFiles,
        dataset::OperatorDataset,
        loaders::{
            base_dataset::DatasetConfig,
            navier_stokes::{NavierStokesConfig, load_navier_stokes},
        },
    },
    models::fno::{Activation, FNO, FNOConfig},
    runs::RunDir,
    training::{
        config::{TrainLoss, TrainingConfig},
        trainer::{build_components, train_components},
    },
};
use std::path::Path;
use std::time::Instant;

/// A new run from the literals below and the environment: creates its directory and saves
/// its configs there before training, so `--resume` can read them.
fn new_run() -> (RunDir, FNOConfig, TrainingConfig, NavierStokesConfig) {
    let data_cfg = DatasetConfig {
        n_train: common::env_var("N_TRAIN").unwrap_or(1000),
        n_test: common::env_var("N_TEST").unwrap_or(200),
    };
    let file =
        std::env::var("NS_FILE").unwrap_or_else(|_| NavierStokesFiles::V1E3_N1200.to_string());
    // fourier_3d.py's T_in = 10 steps in, T = 40 out (the config's defaults)
    let dataset_cfg = NavierStokesConfig::new(data_cfg.clone(), file);

    // fourier_3d.py's FNO3d(8, 8, 8, 20); tests/navier_stokes_fno.rs repeats it
    let model_cfg = FNOConfig::new(
        // (x, y, t): three spatial axes, FNO<5>
        vec![8, 8, 8],
        // the 10 input steps are channels; the model appends the 3 grid channels (fc0 13 → 20)
        dataset_cfg.t_in,
        1,
    )
    .with_hidden_channels(20)
    .with_n_layers(4)
    .with_spectral_init(None)
    .with_activation(Some(Activation::Gelu))
    // fourier_3d.py pads 6 zeros at the end of time only; 3 at each end is the same function
    // (every layer is shift-equivariant on the padded grid, CONVENTIONS §3), and
    // round(0.075 · 40) = 3. CONVENTIONS §3's `padding` would pad every axis.
    .with_domain_padding(Some(vec![0.0, 0.0, 0.075]));

    let default_seed = TrainingConfig::new().seed;
    let seed = common::env_var("SEED").unwrap_or(default_seed);
    let lit = Literals {
        epochs: common::env_var("EPOCHS").unwrap_or(500),
        batch_size: 10,
        learning_rate: 1e-3,
        weight_decay: 1e-4,
        // the cosine's floor; AdamW's step schedule does not use it
        min_lr: 1e-5,
        // O1's Gauss-Newton arm (D12) for CP4.4, whose batch is D7's to propose
        gn: GnLiterals {
            batch_size: data_cfg.n_train,
            cg_max_iters: 100,
            lambda_init: 1.0,
            weight_decay: 1e-4,
            hutchinson: true,
            hutchinson_probes: 10,
            adjoint_check_every: 10,
        },
        hybrid_adam_epochs: None,
        lbfgs: None,
        soap: None,
    };
    // PETScML's eq. 6 on the Adam path
    let train_cfg = common::training_config(&["adamw", "gauss-newton"], seed, &lit)
        .with_loss(Some(TrainLoss::SquaredRelL2));
    let (train_cfg, model_cfg) = common::incremental(train_cfg, model_cfg);

    let seed_tag = if seed == default_seed {
        String::new()
    } else {
        format!("_seed{seed}")
    };
    let gn_tag = if train_cfg.gauss_newton().is_some() {
        "_gn"
    } else {
        ""
    };
    let run = RunDir::create(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("runs"),
        &format!(
            "navier_stokes_fno{seed_tag}{gn_tag}{}",
            common::incremental_tag(&train_cfg)
        ),
    )
    .unwrap_or_else(|e| panic!("could not create the run directory: {e}"));
    run.save_configs(&model_cfg, &train_cfg, &dataset_cfg)
        .expect("could not save configs");
    (run, model_cfg, train_cfg, dataset_cfg)
}

fn main() {
    // the commit at the start: the checkout may move during the run (CO0.4)
    let git_commit = sciml_rs::neural_operators::utils::backend::git_commit();
    let device = Device::default().autodiff();
    println!("device: {device:?}");

    let (run, model_cfg, train_cfg, dataset_cfg, resume) =
        common::session::<5, NavierStokesConfig>(&device, new_run);

    let data_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("datasets")
        .join(&dataset_cfg.file);
    assert!(
        data_path.exists(),
        "Navier–Stokes data not found at {}\nLi et al.'s ν = 1e-3 file (replication CP4.1)",
        data_path.display()
    );

    let load_start = Instant::now();
    let (train_data, test_data, normalizers) = load_navier_stokes::<f32>(&data_path, &dataset_cfg)
        .unwrap_or_else(|e| panic!("could not load Navier–Stokes data: {e}"));
    let load_time_s = load_start.elapsed().as_secs_f64();
    // what device_loader uploads: inputs and targets as stored
    let bytes =
        |d: &OperatorDataset<f32>| (d.inputs().len() + d.targets().len()) * size_of::<f32>();
    let (train_bytes, test_bytes) = (bytes(&train_data), bytes(&test_data));
    let n_train = train_data.len();
    println!(
        "navier-stokes ({}): {} train / {} test, inputs {:?}",
        dataset_cfg.file,
        n_train,
        test_data.len(),
        &train_data.inputs().shape()[1..]
    );

    // The trainer decodes predictions with y before the loss; targets stay physical
    // After a resume the recorded time adds the earlier sessions' up to the checkpoint
    let (prior_time_s, resumes) = resume
        .as_ref()
        .map_or((0.0, 0), |ck| (ck.state.training_time_s, ck.state.resumes));
    let train_start = Instant::now();
    let components =
        build_components::<FNO<5>, 5, 4, _>(&model_cfg, &train_cfg, train_data, test_data, &device);
    let (model, _) = train_components(
        components,
        Some(&normalizers.y),
        &train_cfg,
        &device,
        &run,
        Some(CHECKPOINT_EVERY),
        resume,
        None,
    );
    let training_time_s = prior_time_s + train_start.elapsed().as_secs_f64();

    let costs = common::run_costs(
        &run,
        &train_cfg,
        n_train,
        Measured {
            load_time_s,
            training_time_s,
            host_to_device_bytes_train: train_bytes,
            host_to_device_bytes_test: test_bytes,
            device: format!("{device:?}"),
            num_params: model.num_params(),
            resumes,
            git_commit,
        },
    );

    // every epoch's metrics, the earlier sessions' included
    let metrics = run.metrics().expect("could not read metrics.csv");
    run.save_plot(&metrics);
    run.save_normalizers(&normalizers)
        .expect("could not save normalizers");
    run.save_weights(&model)
        .unwrap_or_else(|e| panic!("could not save model weights: {e}"));
    run.save_costs(&costs).expect("could not save costs.json");

    println!("run written to {}", run.path().display());
}
