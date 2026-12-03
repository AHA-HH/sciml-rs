//! Training parity on the 2D Poisson baseline (library CM1.8): the data `neuraloperator`
//! 2.0.0 trains on, and the scoring of its predictions with this crate's `poisson_errors`.
//!
//! - `export <out.npz>`: what the crate's trainer sees on the Phase 5 baseline (stage 3,
//!   n = 129, K = 64, s = 64, the whole splits), from `load_poisson_uniform`: the encoded
//!   inputs `x_train` `[1000, 64, 64]` and `x_test` `[200, 64, 64]` and the physical targets
//!   `y_train`, `y_test` (f32, as the device gets them), and the target normaliser's
//!   `y_mean`, `y_std` (`[64, 64]`) and `y_eps` (`[1]`), f64 (CONVENTIONS §10).
//! - `predict <run_dir>`: a crate run's decoded test predictions as `predictions.npz`
//!   (`predictions`, `[200, 64, 64]`, f64), as `predict_poisson` computes them.
//! - `score <run_dir>`: `predictions.npz` scored by `poisson_errors` and `evaluate`, as
//!   `predict_poisson` does from the decode on, against the run's `metrics.csv` (the
//!   crate's columns); writes `errors.json`. The record's `device` is the run's
//!   `config.json` `device` if it has one, else `predictions.npz`; its backend features
//!   are empty.
//!
//! `predict` then `score` on a crate run gives `predict_poisson`'s `errors.json` but for
//! those two fields (CM1.8a's check that both libraries are scored by one path).
//!
//! Run with: cargo run --release --example poisson_parity -- export runs/cm1-8_data.npz
//! Needs stage 3 in `datasets/poisson/`: see datasets/README.md.

use std::fs::File;
use std::path::{Path, PathBuf};

use burn::{config::Config, tensor::Device};
use ndarray::{Array1, ArrayD, Axis, Ix3};
use ndarray_npy::{NpzReader, NpzWriter};
use sciml_rs::neural_operators::{
    chebyshev::{TRANSFER_DEGREE, Transfers},
    data::{
        catalogue::stage,
        loaders::{
            base_dataset::DatasetConfig,
            poisson::{
                DatasetSource, PoissonConfig, PoissonField, SidecarRecord, SplitSource,
                load_poisson_cheb_field, load_poisson_uniform, load_poisson_uniform_test,
            },
        },
    },
    metrics::poisson::{ERRORS_JSON, evaluate, poisson_errors},
    models::{fno::FNO, predict::predict_host},
    runs::RunDir,
};

/// The Phase 5 baseline's stage and learning grid (`train_poisson -- 0 129 64`).
const N: usize = 129;
const S: usize = 64;
const N_TRAIN: usize = 1000;
const N_TEST: usize = 200;
const BATCH_SIZE: usize = 20;
const PREDICTIONS: &str = "predictions.npz";

fn datasets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson")
}

fn sidecar(path: PathBuf) -> SidecarRecord {
    SidecarRecord::load(&path)
        .unwrap_or_else(|e| panic!("could not read the sidecar {}: {e}", path.display()))
}

/// The baseline's dataset config, as `train_poisson -- 0 129 64` builds it.
fn baseline_config() -> PoissonConfig {
    let set = stage(N).unwrap_or_else(|e| panic!("{e}"));
    let split = |split: &str| {
        let commit = sidecar(datasets().join(set.json(split))).git_commit;
        SplitSource::new(set.npz(split), commit)
    };
    PoissonConfig::new(
        DatasetConfig {
            n_train: N_TRAIN,
            n_test: N_TEST,
        },
        N,
    )
    .with_s(Some(S))
    .with_source(Some(DatasetSource::new(
        set.k,
        TRANSFER_DEGREE,
        split("train"),
        split("test"),
    )))
}

/// `[N, s, s, 1]` inputs without their channel axis.
fn squeeze(a: &ArrayD<f32>) -> ArrayD<f32> {
    a.index_axis(Axis(3), 0).to_owned()
}

fn export(out: &Path) {
    let set = stage(N).unwrap_or_else(|e| panic!("{e}"));
    let (train, test, normalizers) = load_poisson_uniform::<f32>(
        datasets().join(set.npz("train")),
        datasets().join(set.npz("test")),
        &baseline_config(),
    )
    .unwrap_or_else(|e| panic!("could not load Poisson data: {e}"));
    let y = &normalizers.y;
    let mut npz = NpzWriter::new(File::create(out).expect("create the data file"));
    for (name, a) in [
        ("x_train", squeeze(train.inputs())),
        ("y_train", train.targets().clone()),
        ("x_test", squeeze(test.inputs())),
        ("y_test", test.targets().clone()),
    ] {
        npz.add_array(name, &a).expect("write the data file");
    }
    npz.add_array("y_mean", y.mean()).expect("write y_mean");
    npz.add_array("y_std", y.std()).expect("write y_std");
    npz.add_array("y_eps", &Array1::from_elem(1, y.eps()))
        .expect("write y_eps");
    npz.finish().expect("write the data file");
    println!("wrote {}", out.display());
}

fn predict(run: &RunDir) {
    let device = Device::default();
    let model = run
        .load_model::<FNO<4>>(&device)
        .unwrap_or_else(|e| panic!("load the model: {e}"));
    let cfg = run
        .data_config::<PoissonConfig>()
        .unwrap_or_else(|e| panic!("load the dataset config: {e}"));
    let set = stage(cfg.n).unwrap_or_else(|e| panic!("{e}"));
    let normalizers = run
        .normalizers()
        .unwrap_or_else(|e| panic!("load the normalizers: {e}"))
        .expect("the run has its normalizers");
    let test =
        load_poisson_uniform_test::<f32>(datasets().join(set.npz("test")), &cfg, &normalizers)
            .unwrap_or_else(|e| panic!("could not load Poisson data: {e}"));
    let pred = predict_host(&model, test.inputs().view(), BATCH_SIZE, &device);
    let pred = normalizers.y.decode(pred.into_dyn());
    let out = run.path().join(PREDICTIONS);
    let mut npz = NpzWriter::new(File::create(&out).expect("create predictions.npz"));
    npz.add_array("predictions", &pred)
        .expect("write predictions.npz");
    npz.finish().expect("write predictions.npz");
    println!("wrote {}", out.display());
}

/// The `device` of the run's `config.json` (a 2.0.0 run's), if any.
fn recorded_device(run: &RunDir) -> Option<String> {
    let text = std::fs::read_to_string(run.path().join("config.json")).ok()?;
    let key = "\"device\": \"";
    let start = text.find(key)? + key.len();
    Some(text[start..].split('"').next()?.to_string())
}

fn score(run: &RunDir) {
    let path = run.path().join(PREDICTIONS);
    let mut npz = NpzReader::new(
        File::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display())),
    )
    .expect("read predictions.npz");
    let pred: ndarray::Array<f64, Ix3> = npz
        .by_name("predictions")
        .expect("predictions.npz holds `predictions`, [N, s, s] f64");
    let n_test = pred.len_of(Axis(0));
    let set = stage(N).unwrap_or_else(|e| panic!("{e}"));
    let u = load_poisson_cheb_field(datasets().join(set.npz("test")), PoissonField::U, N, n_test)
        .unwrap_or_else(|e| panic!("could not load the CGL solutions: {e}"));
    let transfers = Transfers::with_s(N, pred.len_of(Axis(1)));
    let errors = poisson_errors(pred.view(), u.view(), &transfers);
    let metrics = run.metrics().expect("read metrics.csv");
    let eval = evaluate(
        &errors,
        &transfers,
        &sidecar(datasets().join(set.json("test"))),
        metrics.last().expect("metrics.csv has epochs"),
        recorded_device(run).unwrap_or_else(|| PREDICTIONS.to_string()),
        Vec::new(),
        run.path(),
    );
    println!("\n{eval}");
    let out = run.path().join(ERRORS_JSON);
    eval.record.save(&out).expect("write errors.json");
    println!("wrote {}", out.display());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: poisson_parity export <out.npz> | predict <run_dir> | score <run_dir>";
    let (command, path) = match args.as_slice() {
        [_, command, path] => (command.as_str(), path),
        _ => panic!("{usage}"),
    };
    let run = || RunDir::open(path).unwrap_or_else(|e| panic!("open the run: {e}"));
    match command {
        "export" => export(Path::new(path)),
        "predict" => predict(&run()),
        "score" => score(&run()),
        _ => panic!("{usage}"),
    }
}
