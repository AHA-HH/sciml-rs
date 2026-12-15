//! The GaLore parity checks against `neuraloperator` main (library CM2.0e), shared by the f32
//! and f64 binaries: `tools/parity/generate_galore_main.py`'s cases of main's
//! `TensorGRaDProjector` (`galore_main_*`) and of its `AdamW` with GaLore
//! (`adamw_galore_main_*`), the factors refreshed every gap, warm-started, at most 10 sweeps.

use burn::{optim::Optimizer, prelude::*};
use ndarray::Axis;
use sciml_rs::neural_operators::optim::{
    adamw::{AdamWGaLoreConfig, NeuralopAdamWConfig},
    galore::{GaLoreRank, GaLoreTensor, TensorGaLoreConfig},
};

use crate::parity_common::{Fixture, Precision, rel_max_error};
use crate::parity_galore_common::Field;

/// The generator's `GAP`, `ITERS`, `ADAMW_GAP`, `LR` and `WEIGHT_DECAY`.
const GAP: usize = 5;
const ITERS: [usize; 4] = [3, 4, 5, 10];
const ADAMW_GAP: usize = 2;
const LR: f64 = 1e-2;
const WEIGHT_DECAY: f64 = 0.1;
/// Main's `tucker_n_iter_max`.
const MAIN_SWEEPS: usize = 10;

/// The rank and scale of `case`, as the generator's `CASES`.
fn case_config(case: &str) -> (GaLoreRank, f64) {
    match case {
        "matrix" => (GaLoreRank::Uniform(3), 1.0),
        "tensor4" | "complex_parts" => (GaLoreRank::PerMode(vec![3, 2, 3, 2]), 0.25),
        "fraction" => (GaLoreRank::Fraction(0.5), 1.0),
        _ => panic!("no case {case}"),
    }
}

/// The largest error of [`TensorGaLoreConfig`]'s projector (refresh on, the given warm start
/// and sweep cap) on `case`'s gradients, against main's `mode` run (`"warm"` or `"fresh"`):
/// every factor, `project` and `project_back` at each of `ITERS`, each within `tol`.
pub fn projector_error<const D: usize, T>(
    fixture: &str,
    case: &str,
    mode: &str,
    (warm, sweeps): (bool, Option<usize>),
    tol: f64,
    device: &Device,
) -> f64
where
    T: GaLoreTensor<D> + Field<D>,
    T::Factor: Field<2>,
{
    let mut fx = Fixture::open(fixture);
    let (rank, scale) = case_config(case);
    let mut projector = TensorGaLoreConfig::new(rank)
        .with_update_proj_gap(GAP)
        .with_scale(scale)
        .with_refresh(true)
        .with_warm_restart(Some(warm))
        .with_tucker_n_iter_max(sweeps)
        .init::<D, T>();
    let mut worst = 0.0_f64;
    for (i, iter) in ITERS.into_iter().enumerate() {
        let key = |k: &str| format!("{case}.{mode}.{i}.{k}");
        let grad = T::load(&mut fx, &format!("{case}.grad{i}"), device);
        let low = projector.project(grad, iter);
        for (k, f) in projector.factors().unwrap().clone().into_iter().enumerate() {
            worst = worst.max(f.check(&mut fx, &key(&format!("factor{k}")), tol));
        }
        let back = projector.project_back(low.clone());
        worst = worst.max(low.check(&mut fx, &key("low"), tol));
        worst = worst.max(back.check(&mut fx, &key("back"), tol));
    }
    println!("{fixture} {case} {mode}, sweeps {sweeps:?}: relative max error {worst:.3e}");
    worst
}

/// Main's projector on `case`, with and without the warm start, within D3; and the comparison
/// can fail: the warm run misses without the sweep cap, and without the warm start.
pub fn run<const D: usize, T>(fixture: &str, precision: Precision, case: &str, device: &Device)
where
    T: GaLoreTensor<D> + Field<D>,
    T::Factor: Field<2>,
{
    let error =
        |mode, options, tol| projector_error::<D, T>(fixture, case, mode, options, tol, device);
    error("warm", (true, Some(MAIN_SWEEPS)), precision.d3());
    error("fresh", (false, Some(MAIN_SWEEPS)), precision.d3());
    let uncapped = error("warm", (true, None), f64::INFINITY);
    let cold = error("warm", (false, Some(MAIN_SWEEPS)), f64::INFINITY);
    assert!(
        uncapped > 1e-3,
        "{case}: the cap does not show: {uncapped:.3e}"
    );
    assert!(
        cold > 1e-3,
        "{case}: the warm start does not show: {cold:.3e}"
    );
}

/// The largest error over the steps of the crate's `NeuralopAdamW` with main's GaLore options
/// on a real parameter (`param0`, `grads` steps first) against `expected` (steps first).
fn adamw_error<const D: usize, const E: usize>(
    case: &str,
    param0: Tensor<D>,
    grads: Tensor<E>,
    expected: &ndarray::ArrayD<f64>,
) -> f64 {
    let (rank, scale) = case_config(case);
    let galore = AdamWGaLoreConfig::new(vec![])
        .with_rank(rank)
        .with_scale(scale)
        .with_update_proj_gap(ADAMW_GAP)
        .with_refresh(true)
        .with_warm_restart(Some(true))
        .with_tucker_n_iter_max(Some(MAIN_SWEEPS));
    let adamw = NeuralopAdamWConfig::new()
        .with_weight_decay(WEIGHT_DECAY)
        .with_galore(Some(galore))
        .build_galore();
    let (mut param, mut state) = (param0, None);
    let mut worst = 0.0_f64;
    for i in 0..grads.dims()[0] {
        let grad = grads.clone().narrow(0, i, 1).squeeze_dim::<D>(0);
        (param, state) = adamw.step(LR, param, grad, state);
        let want = expected.index_axis(Axis(0), i).to_owned();
        worst = worst.max(rel_max_error(param.clone(), &want));
    }
    worst
}

/// Main's `AdamW` with GaLore on the real `case`, over three gaps: every step within D3. `D`
/// is the parameter's rank, `E` = `D + 1`.
pub fn run_adamw<const D: usize, const E: usize>(
    precision: Precision,
    case: &str,
    device: &Device,
) {
    let mut fx = Fixture::open_as("adamw_galore_main", precision);
    let param0 = fx.tensor::<D>(&format!("{case}.param0"), device);
    let grads = fx.tensor::<E>(&format!("{case}.grads"), device);
    let expected = fx.array(&format!("{case}.params"));
    let err = adamw_error(case, param0, grads, &expected);
    println!("adamw_galore_main_{} {case}: {err:.3e}", precision.suffix());
    assert!(err <= precision.d3(), "{case}: {err:.3e}");
}

/// As [`run_adamw`] (f32), on a complex weight's real and imaginary parts as two real
/// parameters, the crate's layout.
pub fn run_adamw_complex_parts(device: &Device) {
    use crate::parity_common::{Take, take};
    let mut fx = Fixture::open_as("adamw_galore_main", Precision::F32);
    let case = "complex_parts";
    let (re, im) = fx.complex_tensor::<4>(&format!("{case}.param0"), device);
    let (g_re, g_im) = fx.complex_tensor::<5>(&format!("{case}.grads"), device);
    let expected = fx.array(&format!("{case}.params"));
    for (part, param0, grads) in [(Take::Re, re, g_re), (Take::Im, im, g_im)] {
        let err = adamw_error(case, param0, grads, &take(expected.clone(), part));
        println!("adamw_galore_main_f32 {case}: {err:.3e}");
        assert!(err <= Precision::F32.d3(), "{case}: {err:.3e}");
    }
}
