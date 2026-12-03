//! The scoring tail `predict_poisson` and `poisson_parity score` share (library CM1.8a):
//! decoded test predictions to `errors.json`. Included as `#[path] mod`; not an example.

use std::path::Path;

use burn::config::Config;
use ndarray::ArrayView3;
use sciml_rs::neural_operators::{
    chebyshev::Transfers,
    data::{
        catalogue::stage,
        loaders::poisson::{PoissonField, SidecarRecord, load_poisson_cheb_field},
    },
    metrics::poisson::{ERRORS_JSON, evaluate, poisson_errors},
    runs::RunDir,
};

/// Scores `pred` (`[N, s, s]`, decoded, physical) of a run on stage `n`'s first N test
/// samples with `poisson_errors` and `evaluate` against the run's last `metrics.csv` row,
/// prints the report and writes `errors.json` into the run. Returns whether both
/// cross-checks passed.
///
/// # Panics
/// If the dataset, its sidecar or `metrics.csv` can't be read, or `errors.json` written.
pub fn score(
    run: &RunDir,
    pred: ArrayView3<f64>,
    n: usize,
    device: String,
    backend_features: Vec<String>,
) -> bool {
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson");
    let set = stage(n).unwrap_or_else(|e| panic!("the run's stage: {e}"));
    let n_test = pred.len_of(ndarray::Axis(0));
    let u = load_poisson_cheb_field(datasets.join(set.npz("test")), PoissonField::U, n, n_test)
        .unwrap_or_else(|e| panic!("could not load the CGL solutions: {e}"));
    let transfers = Transfers::with_s(n, pred.len_of(ndarray::Axis(1)));
    let errors = poisson_errors(pred, u.view(), &transfers);
    let sidecar =
        SidecarRecord::load(datasets.join(set.json("test"))).expect("load the test sidecar");
    let metrics = run.metrics().expect("read metrics.csv");
    let eval = evaluate(
        &errors,
        &transfers,
        &sidecar,
        metrics.last().expect("metrics.csv has epochs"),
        device,
        backend_features,
        run.path(),
    );
    println!("\n{eval}");

    let out = run.path().join(ERRORS_JSON);
    eval.record.save(&out).expect("write errors.json");
    println!("wrote {}", out.display());
    eval.record.cross_checks_passed
}
