//! FNO on 2D Poisson on the Chebyshev grid (n nodes per axis, s on the model grid, by
//! default s = n − 1); stage 2 (n = 65) by default
//!
//! Run with: cargo run --release --example train_poisson [-- [<padding>] [<n>] [<s>] [<seed>] [<N> <subset_seed>]]
//! (CPU by default; add `--features metal` or `--features cuda` for a GPU -
//! see "Backends" in the README).
//!
//! An optional first argument overrides `PADDING`, so the padding sweep of
//! docs/poisson2d/phase3/T2-train-poisson.md needs no edits:
//! cargo run --release --example train_poisson -- 8
//! An optional second argument picks the stage by n, one of `catalogue::STAGES`
//! (design §5.3):
//! cargo run --release --example train_poisson -- 4 129
//! An optional third argument sets the learning grid s (CONVENTIONS §12), from the same
//! dataset files; the modes follow it (design §12, decision 30, D2):
//! cargo run --release --example train_poisson -- 0 129 32
//! An optional fourth argument sets `TrainingConfig::seed` (default 42; weight
//! initialisation and the shuffle), named in the run when not 42:
//! cargo run --release --example train_poisson -- 0 129 32 7
//! Optional fifth and sixth arguments train on N samples of the train split, the seeded
//! nested subset `subset_seed` (`SubsetConfig`, design §13.5; Phase 7), with the
//! normalizers fitted on those N; both are given together, and the run name carries them:
//! cargo run --release --example train_poisson -- 0 129 64 42 25 0
//!
//! A run writes a checkpoint every `CHECKPOINT_EVERY` epochs and after the last (Phase 9
//! T1). `--resume` continues an interrupted run from it, with the configs the run saved
//! (not the literals below), truncating `metrics.csv` to the checkpoint's epoch:
//! cargo run --release --example train_poisson -- --resume runs/<run_dir>
//!
//! `TRAIN_DEVICES`, a comma-separated list of cuda device indices, trains one run
//! data-parallel on those devices (Phase 9 T2): each batch of `BATCH_SIZE` is split across
//! them, with the schedule and the number of steps of a one-device run. Unset, the run
//! trains on the one default device, as before. New runs and `--resume` both take it:
//! TRAIN_DEVICES=0,1 cargo run --release --no-default-features --features cuda \
//!     --example train_poisson -- 0 129 64
//!
//! `OPTIMIZER=gauss-newton` trains a new run with damped Gauss–Newton (Phase 10 T3) with
//! the `GN_*` literals below instead of Adam, on one device, and the run name gains `_gn`;
//! unset or `adam`, the run trains with Adam as before. `--resume` takes the optimiser from
//! the run's saved config, not from `OPTIMIZER`. A Gauss–Newton run also writes
//! `gn_steps.csv`, one row per step:
//! OPTIMIZER=gauss-newton cargo run --release --no-default-features --features cuda \
//!     --example train_poisson -- 0 129 64 42 100 0
//!
//! `OPTIMIZER=lbfgs` (optimisers CO2.1) trains with Burn's L-BFGS on Gauss–Newton's
//! objective Φ, one step per epoch on the full batch of N, with the `LBFGS_*` literals below
//! (`LBFGS_HISTORY`, `LBFGS_MAX_ITER`, `LBFGS_MAX_EVAL`, `LBFGS_WEIGHT_DECAY` override them), on one
//! device; the run name gains `_lbfgs`, `TIME_BUDGET_S` stops it, `EPOCHS` caps it, and it
//! writes `lbfgs_steps.csv`, one row per step.
//!
//! `OPTIMIZER=soap` (optimisers CO3.3) trains with SOAP in place of Adam, on Adam's batch
//! and cosine, with the `SOAP_*` literals below (D6, signed off 2026-12-02); `LEARNING_RATE`,
//! `WEIGHT_DECAY` (SOAP's decoupled decay) and `SOAP_FREQUENCY` override them. One device;
//! the run name gains `_soap`, `TIME_BUDGET_S` stops it (the equal-time budget) and `EPOCHS`
//! sets its cosine, which the comparison sets so the schedule completes at the budget (the
//! author, 2026-12-02):
//! OPTIMIZER=soap TIME_BUDGET_S=2952 EPOCHS=269 cargo run --release --no-default-features \
//!     --features cuda --example train_poisson -- 0 129 64 42
//!
//! `OPTIMIZER=neuralop-adamw` (library CM1.8a) trains with `neuraloperator` 2.0.0's AdamW
//! (`NeuralopAdamW`, its defaults, `WEIGHT_DECAY` its decoupled decay) in place of Adam, on
//! Adam's batch and cosine; the run name gains `_nadamw`. `FNO_PRESET=neuralop` builds a new
//! run's FNO with 2.0.0's `FNO` defaults (`FNOConfig::with_neuralop_defaults`) on top of the
//! literals below, its spectral weights drawn as 2.0.0's (`SpectralInit::NeuralopAuto` since
//! library CM1.8c; earlier `_neuralop` runs used Li's); the run name gains `_neuralop`.
//! `FNO_PRESET=tfno` (library CM2.1b) builds 2.0.0's `TFNO` instead
//! (`FNOConfig::with_tfno_defaults`: those defaults with Tucker spectral weights of rank
//! 0.1); the run name gains `_tfno`. `--resume` takes both from the run's
//! saved configs, not from the environment. Together they are CM1.8's arm B:
//! FNO_PRESET=neuralop OPTIMIZER=neuralop-adamw cargo run --release --no-default-features \
//!     --features cuda --example train_poisson -- 0 129 64 42
//!
//! `OPTIMIZER=hybrid` (Phase 10 T5's Hybrid arm) is Gauss–Newton whose first
//! `HYBRID_ADAM_EPOCHS` epochs train with Adam (`TrainingConfig::adam_epochs`), the
//! cosine schedule spanning those epochs; the run name gains `_hybrid`. Everything below
//! for Gauss–Newton applies to it too.
//!
//! `GN_PRECONDITIONER=hutchinson` picks the Hutchinson diagonal (`GN_HUTCHINSON_PROBES`
//! probes) over the literal `GN_HUTCHINSON`, `none` keeps it (T4's choice, T5's GN20-D).
//! `GN_WEIGHT_DECAY` and `GN_CG_MAX_ITERS` override the literals of those names (Phase 10
//! follow-ups: μ = 0, a higher CG cap). `WEIGHT_DECAY` overrides Adam's literal of that
//! name (Phase 10 follow-up: Adam at μ = 0, the control for GN at μ = 0).
//!
//! `EPOCHS` overrides the literal of that name (`examples/train/common/` says what each arm
//! does with it; not with `hybrid`). For Adam the cosine schedule spans the new count: Adam
//! at a longer budget is Adam given more epochs, since a time budget would stop it partway
//! down its schedule (optimisers CO0.1). Saved in `train_cfg.json`, so `--resume` keeps it:
//! EPOCHS=3142 cargo run --release --no-default-features --features cuda \
//!     --example train_poisson -- 0 129 64 43
//!
//! With Gauss–Newton, `GN_BATCH_SIZE` overrides the literal of that name (T4's full batch
//! is the subset's N), and `TIME_BUDGET_S` stops the run after the first epoch that ends
//! at or over that many seconds of training (`TrainingConfig::time_budget_s`; G4's equal
//! wall-clock, `EPOCHS` the cap, but not for hybrid). Both are saved in `train_cfg.json`, so
//! `--resume` keeps them. Phase 10 T4, against Phase 7's Adam run of N = 100, subset 0,
//! seed 42 (`training_time_s` 132.5):
//! OPTIMIZER=gauss-newton GN_BATCH_SIZE=100 TIME_BUDGET_S=132.5 cargo run --release \
//!     --no-default-features --features cuda --example train_poisson -- 0 129 64 42 100 0
//!
//! Built with `--features mlflow` and run with `MLFLOW_EXPERIMENT_NAME` set, the run is
//! also logged live to MLflow (`MLFLOW_TRACKING_URI`, default `http://127.0.0.1:5001`;
//! Phase 8 T1): the configs as it starts, each epoch's metrics, and at the end the costs,
//! artifacts and `FINISHED`. Best-effort: a failed request turns it off with a warning,
//! and training goes on. A `--resume` continues the same MLflow run, so epochs trained
//! again after the checkpoint appear twice in its curves; `mlflow_export --replace` gives
//! the clean record:
//! MLFLOW_EXPERIMENT_NAME=scratch cargo run --release --features mlflow \
//!     --example train_poisson -- 0 129 64
//!
//! `MODEL=uno` (library CM2.2d) trains a new run's model as `neuraloperator` main's UNO
//! Darcy example (`examples/models/plot_UNO_darcy.py` at `a6648ee`; the `UNO_*` literals): its
//! layers halve the resolution and double it back, so in 2D it trains on Flex only until
//! CM2.2f (Burn's GPU backends have no bicubic interpolation backward). It takes no cell
//! padding (the first argument must be 0), nor `FNO_PRESET` or the incremental mode schedule;
//! the run name starts `poisson_uno`. `--resume` takes the model from the run:
//! MODEL=uno cargo run --release --example train_poisson -- 0 65 64 42
//!
//! Besides the configs, metrics, normalizers and weights, the run records `costs.json`
//! (`RunCosts`, design §13.9): the dataset's generation time from its sidecars, the load,
//! transfer and training times, host-to-device bytes, the parameter count, the
//! optimisation steps, the forward and backward passes, the resumes, backend, device and
//! commit. `data_cfg.json` records n,
//! K, s, d, both split files with their generating commits and, with N, the subset's seed,
//! population and index hash.
//!
//! Structurally identical to `examples/train/darcy.rs`, with the Darcy model and
//! training hyperparameters (design §7). The loader transfers every sample from the
//! CGL grid to the uniform grid (CONVENTIONS §12); the targets are normalized, which
//! the trainer undoes before computing the loss. Needs the chosen stage's dataset: see
//! datasets/README.md.

mod common;

use burn::{
    config::Config,
    optim::{LBFGSConfig, LineSearchFn},
    tensor::Device,
};
use common::{Arm, Data, GnLiterals, LbfgsLiterals, Literals};
use sciml_rs::neural_operators::{
    data::{
        catalogue::{PoissonSet, stage},
        loaders::{
            base_dataset::DatasetConfig,
            poisson::{PoissonConfig, SidecarRecord, SubsetConfig, load_poisson_uniform},
        },
    },
    models::{
        fno::{FNO, FNOConfig},
        operator::{GridOperator, Operator, OperatorConfig},
        uno::{UNO, UNOConfig},
    },
    optim::soap::SoapConfig,
    runs::RunDir,
    training::config::{LbfgsArm, TrainingConfig},
};
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// The stage used when no n is given: stage 2.
const DEFAULT_N: usize = 65;
const N_TRAIN: usize = 1000;
/// The whole test split of each stage.
const N_TEST: usize = 200;

/// Fourier modes per axis at large s; m = min(MAX_MODES, s/2) (design §12, decision 30, D2).
const MAX_MODES: usize = 12;
const WIDTH: usize = 32;
const N_LAYERS: usize = 4;
const EPOCHS: usize = 500;
const BATCH_SIZE: usize = 20;
const LEARNING_RATE: f64 = 1e-3;
const WEIGHT_DECAY: f32 = 1e-4;
const MIN_LR: f64 = 1e-5;
/// Zero cells appended to each spatial axis (CONVENTIONS §3). Chosen by the full-length
/// sweep over {0, 4, 8, 16}: p = 8 scored lowest and p = 4 lies within 2% of it, so the
/// smaller p wins (design §12, decision 16; Phase 4 T2).
const PADDING: usize = 4;

// Gauss–Newton (`OPTIMIZER=gauss-newton`, Phase 10 T3); the other `GaussNewtonConfig`
// settings keep their defaults
/// Samples per Gauss–Newton step: gradient, curvature and ρ on one batch (G3: 20 or 200;
/// T4's full batch is the subset's N). Replaces `BATCH_SIZE` for a Gauss–Newton run.
const GN_BATCH_SIZE: usize = 20;
/// The most CG iterations per step.
const GN_CG_MAX_ITERS: usize = 50;
/// The damping λ of the first step.
const GN_LAMBDA_INIT: f64 = 1.0;
/// Weight decay μ as a Tikhonov term, Adam's for parity (G5).
const GN_WEIGHT_DECAY: f64 = 1e-4;
/// Whether CG uses the Hutchinson diagonal (T4 picked between it and none; none here);
/// `GN_PRECONDITIONER` overrides it.
const GN_HUTCHINSON: bool = false;
/// Probes per Hutchinson estimate (`GN_PRECONDITIONER=hutchinson`), re-estimated every
/// `GaussNewtonConfig::precond_every` steps.
const GN_HUTCHINSON_PROBES: usize = 10;
/// A hybrid run's Adam epochs: half of `EPOCHS`, so half of the Adam reruns' training time
/// (the budget, G4) at the same batch, since an Adam epoch costs the same in either run.
const HYBRID_ADAM_EPOCHS: usize = EPOCHS / 2;
/// The adjoint check, every this many steps (`gn_steps.csv`'s `adjoint_error`).
const GN_ADJOINT_CHECK_EVERY: usize = 10;

// L-BFGS (`OPTIMIZER=lbfgs`, optimisers CO2.1): full batch (D4), strong Wolfe, lr 1 (D5's
// recommendation; history and max_iter until CO2.2's pilot); `LBFGS_*` override these
/// Curvature pairs kept.
const LBFGS_HISTORY: usize = 100;
/// Inner iterations per step (per epoch).
const LBFGS_MAX_ITER: usize = 20;
/// Closure evaluations per step, the line search's included; `None` is Burn's
/// ⌊1.25 `LBFGS_MAX_ITER`⌋, which leaves a strong Wolfe search at `max_iter` 1 or 2 too few
/// to move (CO2.1's smoke run).
const LBFGS_MAX_EVAL: Option<usize> = None;
/// μ in the closure's Φ + ½μ‖θ‖² (D3, D13: 0 or 1e-4).
const LBFGS_WEIGHT_DECAY: f64 = 0.0;

// SOAP (`OPTIMIZER=soap`, optimisers CO3.3): D6 (signed off 2026-12-02), lr `LEARNING_RATE`
// on the cosine and decoupled weight decay `WEIGHT_DECAY`
/// Adam's β₁ and β₂ in SOAP's bases, and the factors' rate (the reference's defaults).
const SOAP_BETAS: (f32, f32) = (0.95, 0.95);
/// Steps between basis refreshes, f (`SOAP_FREQUENCY`).
const SOAP_FREQUENCY: usize = 10;

/// The UNO's hidden width, after the lifting (main's Darcy example).
const UNO_HIDDEN: usize = 64;
/// The UNO's projection MLP width (main's Darcy example; its lifting keeps main's 256).
const UNO_PROJECTION: usize = 64;
/// Each UNO layer's output width (main's `uno_out_channels`).
const UNO_WIDTHS: [usize; 5] = [32, 64, 64, 64, 32];
/// Each UNO layer's modes on the two axes, counted as `FNOConfig::modes`: main's
/// `uno_n_modes` [8, 8], [8, 8], [4, 4], [8, 8], [8, 8] count both signs on the first axis
/// (K − K/2 here) and keep K/2 + 1 on the last.
const UNO_MODES: [[usize; 2]; 5] = [[4, 5], [4, 5], [2, 3], [4, 5], [4, 5]];
/// Each UNO layer's scaling factor, the same on both axes (main's `uno_scalings`).
const UNO_SCALINGS: [f64; 5] = [1.0, 0.5, 1.0, 2.0, 1.0];

/// The `i`-th command-line argument parsed as `T`, or `default` when it is absent.
///
/// # Panics
/// If the argument does not parse, naming it `name`.
fn arg<T: FromStr>(i: usize, name: &str, default: T) -> T
where
    T::Err: Display,
{
    match std::env::args().nth(i) {
        Some(arg) => arg
            .parse()
            .unwrap_or_else(|e| panic!("{name} argument must be an integer, got {arg:?}: {e}")),
        None => default,
    }
}

/// The training devices, autodiff: the cuda devices `TRAIN_DEVICES` lists (Phase 9 T2),
/// or the one default device when it is unset.
///
/// # Panics
/// If an index does not parse, or if `TRAIN_DEVICES` is set without the cuda feature.
fn train_devices() -> Vec<Device> {
    let Ok(list) = std::env::var("TRAIN_DEVICES") else {
        return vec![Device::default().autodiff()];
    };
    #[cfg(feature = "cuda")]
    {
        list.split(',')
            .map(|i| {
                let i: usize = i.trim().parse().unwrap_or_else(|e| {
                    panic!("TRAIN_DEVICES must list cuda indices, got {list:?}: {e}")
                });
                Device::cuda(i).autodiff()
            })
            .collect()
    }
    // cubecl implements the all_reduce data-parallel training needs on cuda only
    #[cfg(not(feature = "cuda"))]
    panic!("TRAIN_DEVICES={list} needs the cuda feature")
}

/// `datasets/poisson/` in the repository.
fn datasets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson")
}

/// The sidecar of one split of `set`.
///
/// # Panics
/// If it can't be read.
fn sidecar(set: &PoissonSet, split: &str) -> SidecarRecord {
    let path = datasets().join(set.json(split));
    SidecarRecord::load(&path)
        .unwrap_or_else(|e| panic!("could not read the sidecar {}: {e}", path.display()))
}

/// What a model kind adds to a new run: from the modes per axis, the padding and the training
/// config, its config, the training config (the incremental schedule may change it), the run
/// name's padding part and the preset tag.
type NewModel<M> = fn(
    usize,
    usize,
    TrainingConfig,
) -> (
    <M as Operator>::Config,
    TrainingConfig,
    String,
    &'static str,
);

/// The FNO of the literals above; `FNO_PRESET` and the `INCREMENTAL*` variables apply.
fn fno_model(
    modes: usize,
    padding: usize,
    train_cfg: TrainingConfig,
) -> (FNOConfig, TrainingConfig, String, &'static str) {
    let model_cfg = FNOConfig::new(vec![modes; 2], 1, 1)
        .with_hidden_channels(WIDTH)
        .with_n_layers(N_LAYERS)
        // None keeps the Li et al. U(0, 1/(I·O)) spectral init
        .with_spectral_init(None)
        // Poisson is non-periodic: pad each axis with zero cells before the
        // spectral layers (cropped after). Some(0) means no padding
        .with_padding(Some(padding));
    let (model_cfg, preset_tag) = match std::env::var("FNO_PRESET").as_deref() {
        Err(_) => (model_cfg, ""),
        Ok("neuralop") => (model_cfg.with_neuralop_defaults(), "_neuralop"),
        Ok("tfno") => (model_cfg.with_tfno_defaults(), "_tfno"),
        Ok(other) => panic!("FNO_PRESET must be neuralop or tfno, got {other:?}"),
    };
    let (train_cfg, model_cfg) = common::incremental(train_cfg, model_cfg);
    (model_cfg, train_cfg, format!("_p{padding}"), preset_tag)
}

/// Main's UNO Darcy example (the `UNO_*` literals; the FNO's modes unused).
///
/// # Panics
/// For a padding other than 0, `FNO_PRESET` or `INCREMENTAL` set.
fn uno_model(
    _modes: usize,
    padding: usize,
    train_cfg: TrainingConfig,
) -> (UNOConfig, TrainingConfig, String, &'static str) {
    assert_eq!(
        padding, 0,
        "a UNO takes no cell padding: give 0 as the first argument"
    );
    for var in ["FNO_PRESET", "INCREMENTAL"] {
        assert!(std::env::var(var).is_err(), "a UNO takes no {var}");
    }
    let model_cfg = UNOConfig::new(
        1,
        1,
        UNO_HIDDEN,
        UNO_WIDTHS.to_vec(),
        UNO_MODES.iter().map(|m| m.to_vec()).collect(),
        UNO_SCALINGS.iter().map(|&r| vec![r; 2]).collect(),
    )
    .with_projection_channels(UNO_PROJECTION);
    (model_cfg, train_cfg, String::new(), "")
}

/// A new run from the command-line arguments and the literals above, its model by `model`:
/// creates its directory and saves its configs there before training, so `--resume` can
/// read them.
fn new_run<M: GridOperator<4>>(
    device: &Device,
    model: NewModel<M>,
) -> common::Session<M, PoissonConfig> {
    let padding = arg(1, "padding", PADDING);
    let n = arg(2, "n", DEFAULT_N);
    let set = stage(n).unwrap_or_else(|e| panic!("{e}"));
    let k = set.k;
    let s = arg(3, "s", n - 1);
    let seed = arg(4, "seed", TrainingConfig::new().seed);
    // N and the subset seed come as a pair: a default seed would hide which subset a run
    // used
    let (n_train, subset_seed) = match (std::env::args().nth(5), std::env::args().nth(6)) {
        (None, _) => (N_TRAIN, None),
        (Some(_), None) => panic!("N needs a subset_seed argument after it"),
        (Some(_), Some(_)) => (arg(5, "N", N_TRAIN), Some(arg(6, "subset_seed", 0u64))),
    };
    let modes = MAX_MODES.min(s / 2);

    println!(
        "device: {device:?}, padding: {padding}, n: {n}, s: {s}, modes: {modes}, K: {k}, \
         seed: {seed}, N: {n_train}, subset seed: {subset_seed:?}"
    );

    let (train_sidecar, test_sidecar) = (sidecar(&set, "train"), sidecar(&set, "test"));
    let subset = subset_seed.map(|seed| SubsetConfig::draw(seed, train_sidecar.count, n_train));
    let dataset_cfg = PoissonConfig::for_stage(
        DatasetConfig {
            n_train,
            n_test: N_TEST,
        },
        s,
        |split| set.npz(split),
        &train_sidecar,
        &test_sidecar,
    )
    .with_subset(subset);

    let lit = Literals {
        epochs: EPOCHS,
        batch_size: BATCH_SIZE,
        learning_rate: LEARNING_RATE,
        weight_decay: WEIGHT_DECAY,
        min_lr: MIN_LR,
        plain_arms: &[Arm::Adam, Arm::NeuralopAdamW],
        gn: Some(GnLiterals {
            batch_size: GN_BATCH_SIZE,
            cg_max_iters: GN_CG_MAX_ITERS,
            lambda_init: GN_LAMBDA_INIT,
            weight_decay: GN_WEIGHT_DECAY,
            hutchinson: GN_HUTCHINSON,
            hutchinson_probes: GN_HUTCHINSON_PROBES,
            adjoint_check_every: GN_ADJOINT_CHECK_EVERY,
            hybrid_adam_epochs: Some(HYBRID_ADAM_EPOCHS),
            grid_side: Some(s),
            periodic_points: None,
        }),
        lbfgs: Some(LbfgsLiterals {
            arm: LbfgsArm::new(
                LBFGSConfig::new()
                    .with_history_size(LBFGS_HISTORY)
                    .with_max_iter(LBFGS_MAX_ITER)
                    .with_max_eval(LBFGS_MAX_EVAL)
                    .with_line_search_fn(LineSearchFn::StrongWolfe),
            )
            .with_weight_decay(LBFGS_WEIGHT_DECAY),
            batch_size: n_train,
        }),
        soap: Some(
            SoapConfig::new()
                .with_beta_1(SOAP_BETAS.0)
                .with_beta_2(SOAP_BETAS.1)
                .with_precondition_frequency(SOAP_FREQUENCY),
        ),
    };
    let train_cfg = common::training_config(seed, &lit);
    let (model_cfg, train_cfg, padding_tag, preset_tag) = model(modes, padding, train_cfg);

    // Stage 2 at s = n − 1 keeps its run name; other stages carry n, other s carry n and s,
    // then a subset its N and seed, and a seed other than the default is appended
    let grid = match (n, s == n - 1) {
        (DEFAULT_N, true) => String::new(),
        (_, true) => format!("_n{n}"),
        (_, false) => format!("_n{n}_s{s}"),
    };
    let subset_tag = match subset_seed {
        Some(sub) => format!("_N{n_train}_sub{sub}"),
        None => String::new(),
    };
    // Writes configs, metrics, checkpoints, normalizers and weights to
    // runs/<name>_<timestamp>/; the seed, preset, optimiser and option tags follow the stem
    let kind = <M::Config as OperatorConfig>::KIND;
    let stem = format!("poisson_{kind}{grid}{padding_tag}{subset_tag}");
    common::create_run(&stem, preset_tag, model_cfg, train_cfg, dataset_cfg)
}

/// The model's kind: the run's with `--resume <dir>`, otherwise `MODEL` (default the FNO).
///
/// # Panics
/// If the run's model config cannot be read.
fn model_kind() -> String {
    // the same `--resume <dir>` parse as `common::session`'s, which then reopens the run
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some("--resume") {
        let dir = args.next().expect("--resume needs a run directory");
        let run = RunDir::open(&dir).unwrap_or_else(|e| panic!("could not open the run: {e}"));
        let config = run.any_model_config().unwrap_or_else(|e| panic!("{e}"));
        return config.kind().to_string();
    }
    std::env::var("MODEL").unwrap_or_else(|_| FNOConfig::KIND.to_string())
}

fn main() {
    let devices = train_devices();
    match model_kind().as_str() {
        FNOConfig::KIND => train::<FNO<4>>(&devices, fno_model),
        UNOConfig::KIND => train::<UNO<4>>(&devices, uno_model),
        other => panic!("MODEL must be fno or uno, got {other:?}"),
    }
}

/// Trains the session's run of an `M`, a new one built by `model` or one resumed.
fn train<M: GridOperator<4>>(devices: &[Device], model: NewModel<M>) {
    let device = devices[0].clone();
    let session = common::session::<M, PoissonConfig>(&device, || new_run(&device, model));
    // the trainer's own rule, checked before the data loads (CO1.9 Q1; `replicas` checks it
    // again after)
    if let Some(why) = session.train_cfg.one_device_only() {
        assert!(devices.len() == 1, "{why}: unset TRAIN_DEVICES");
    }
    let set = stage(session.data_cfg.n).unwrap_or_else(|e| panic!("{e}"));

    let train_path = datasets().join(set.npz("train"));
    let test_path = datasets().join(set.npz("test"));
    for p in [&train_path, &test_path] {
        assert!(
            p.exists(),
            "Poisson dataset not found at {}\nSee datasets/README.md",
            p.display()
        );
    }
    let (train_sidecar, test_sidecar) = (sidecar(&set, "train"), sidecar(&set, "test"));

    let data = Data::load(|| {
        let (train, test, normalizers) =
            load_poisson_uniform::<f32>(&train_path, &test_path, &session.data_cfg)
                .unwrap_or_else(|e| panic!("could not load Poisson data: {e}"));
        (train, test, Some(normalizers))
    });
    let data = Data {
        dataset_wall_time_s: Some((train_sidecar.wall_time_s, test_sidecar.wall_time_s)),
        ..data
    };
    println!(
        "poisson: {} train / {} test, n={} -> s={}",
        data.train.inputs().shape()[0],
        data.test.inputs().shape()[0],
        session.data_cfg.n,
        data.train.inputs().shape()[1]
    );

    // opt-in live MLflow logging (Phase 8 T1, Q7): only built with `--features mlflow`,
    // only on with MLFLOW_EXPERIMENT_NAME set; started before the training clock
    #[cfg(feature = "mlflow")]
    let mut live = sciml_rs::neural_operators::tracking::MlflowObserver::from_env(&session.run);
    #[cfg(feature = "mlflow")]
    let mut live_epoch = |m: &sciml_rs::neural_operators::runs::EpochMetrics, _: &_| {
        if let Some(o) = live.as_mut() {
            o.on_epoch(m);
        }
    };
    #[cfg(feature = "mlflow")]
    let also: Option<&mut sciml_rs::neural_operators::training::trainer::EpochObserver<'_, M>> =
        Some(&mut live_epoch);
    #[cfg(not(feature = "mlflow"))]
    let also = None;
    // y_normalizer is fitted on y_train during loading. The trainer uses it
    // to decode both prediction and target during training, but only the
    // prediction during evaluation - y_test was never encoded
    common::train_and_save::<M, 4, 3, _>(session, data, &device, &devices[1..], also);
    #[cfg(feature = "mlflow")]
    if let Some(o) = live.as_mut() {
        o.finish();
    }
}
