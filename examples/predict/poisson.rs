//! Evaluates a saved Poisson run on its stage's test split: the five errors of design §7,
//! on the Chebyshev grid, and the boundary verdict (design §12, decision 16), at the
//! run's learning grid s: error 2 is then the transfer-only floor, error 3 the coarse error
//! and error 4 the fine-grid error (design §13.3).
//!
//! Run with: cargo run --release --example predict_poisson -- runs/poisson_fno_p<p>_<timestamp>
//! (add `--features metal` for the GPU).
//!
//! The run's model kind picks the model: an FNO or, since library CM2.2d, a UNO.
//!
//! Loads the model, both normalizers and the dataset config from the run directory
//! (`RunDir`), as `predict_darcy` does; the config's n picks the stage
//! (`catalogue::stage`). The test inputs come from `load_poisson_uniform_test`,
//! encoded with the run's x normalizer (the train split is not read), the raw CGL
//! solutions from `load_poisson_cheb_field`;
//! predictions are decoded with the y normalizer and copied to the host as f64. Error 1
//! needs the `datagen` feature and is quoted from Phase 1. `metrics::poisson::evaluate`
//! cross-checks error 2 against the test split's `.json` sidecar (only at s = n − 1, the
//! sidecar's s) and the mean error 3 against the run's last test_l2, gives the boundary
//! verdict and the correlation of error 4 with ‖u‖ (decision 22); this prints its report
//! and writes its record as errors.json into the run directory, with the index of the
//! sample with the max error 4, the one to plot with `poisson_plot`. The prediction runs
//! twice and the second, warm pass is timed; a run with `costs.json` (since Phase 5 T4)
//! gets that time as its `inference_time_s`. Exits 1 if a cross-check failed.
//! Needs the run's stage dataset: see datasets/README.md.

use std::path::Path;
use std::time::Instant;

#[path = "poisson_score.rs"]
mod poisson_score;

use burn::tensor::Device;
use ndarray::Axis;
use sciml_rs::neural_operators::{
    data::{
        catalogue::stage,
        loaders::poisson::{PoissonConfig, load_poisson_uniform_test},
    },
    models::{
        fno::{FNO, FNOConfig},
        operator::{GridOperator, OperatorConfig},
        predict::predict_host,
        uno::{UNO, UNOConfig},
    },
    runs::RunDir,
    utils::backend::backend_features,
};

const BATCH_SIZE: usize = 20;

fn main() {
    let run = RunDir::open(
        std::env::args()
            .nth(1)
            .expect("usage: predict_poisson <run_dir>"),
    )
    .unwrap_or_else(|e| panic!("open the run: {e}"));
    // the run's kind picks the model (library CM2.2d)
    let kind = run
        .any_model_config()
        .unwrap_or_else(|e| panic!("{e}"))
        .kind();
    match kind {
        FNOConfig::KIND => predict::<FNO<4>>(&run),
        UNOConfig::KIND => predict::<UNO<4>>(&run),
        other => panic!("predict_poisson takes an FNO or a UNO run, not a {other}"),
    }
}

/// Scores the run's `M` on its test split, records the inference time, and exits non-zero if
/// a cross-check failed.
fn predict<M: GridOperator<4>>(run: &RunDir) {
    let dir = run.path();
    // Inference only: no autodiff, so forward passes record no backward graph.
    let device = Device::default();

    let model = run
        .load_model::<M>(&device)
        .unwrap_or_else(|e| panic!("load the model: {e}"));

    let dataset_cfg = run
        .data_config::<PoissonConfig>()
        .unwrap_or_else(|e| panic!("load dataset config: {e}"));
    let n = dataset_cfg.n;
    let set = stage(n).unwrap_or_else(|e| panic!("the run's stage: {e}"));
    let n_test = dataset_cfg.base.n_test;

    // The statistics the model was trained with: x encodes the inputs, y decodes
    let normalizers = run
        .normalizers()
        .unwrap_or_else(|e| panic!("load the normalizers: {e}"))
        .unwrap_or_else(|| panic!("{}/y_normalizer.json not found", dir.display()));
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson");
    let test_data = load_poisson_uniform_test::<f32>(
        datasets.join(set.npz("test")),
        &dataset_cfg,
        &normalizers,
    )
    .unwrap_or_else(|e| panic!("could not load Poisson data: {e}"));

    // Forward pass in batches, in sample order; outputs are normalized [N, s, s]. The
    // first pass warms the backend up; the second is timed
    predict_host(&model, test_data.inputs().view(), BATCH_SIZE, &device);
    let start = Instant::now();
    let pred = predict_host(&model, test_data.inputs().view(), BATCH_SIZE, &device);
    let inference_time_s = start.elapsed().as_secs_f64();
    println!("inference on {n_test} test samples (warm): {inference_time_s:.3} s");
    // Decode to physical scale in f64; the test targets were never encoded
    let pred = normalizers.y.decode(pred.into_dyn());
    let pred = pred
        .into_dimensionality::<ndarray::Ix3>()
        .expect("decoded predictions are [N, s, s]");
    assert_eq!(pred.len_of(Axis(0)), n_test);

    let passed = poisson_score::score(
        run,
        pred.view(),
        n,
        format!("{device:?}"),
        backend_features().into_iter().map(String::from).collect(),
    );

    match run.costs() {
        Ok(Some(mut costs)) => {
            costs.inference_time_s = Some(inference_time_s);
            run.save_costs(&costs).expect("write costs.json");
            println!("recorded the inference time in costs.json");
        }
        Ok(None) => {
            println!("no costs.json (a run before phase 5 T4): inference time not recorded")
        }
        Err(e) => panic!("read costs.json: {e}"),
    }

    if !passed {
        eprintln!("a cross-check failed; see above");
        std::process::exit(1);
    }
}
