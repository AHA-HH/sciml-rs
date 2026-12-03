//! The AdamW parity checks (library CM1.7a), shared by the f32 and f64 binaries: each case of
//! `tools/parity/generate_adamw.py`, its gradients fed to [`NeuralopAdamW`] through Burn's
//! `Optimizer::step`, every step's parameter against 2.0.0's `AdamW`; with GaLore (CM1.7b)
//! against `adamw_galore_*`.
//!
//! [`NeuralopAdamW`]: sciml_rs::neural_operators::optim::adamw::NeuralopAdamW

use burn::{optim::Optimizer, prelude::*};
use ndarray::Axis;
use sciml_rs::neural_operators::optim::{
    adamw::{AdamWGaLoreConfig, NeuralopAdamW, NeuralopAdamWConfig},
    galore::GaLoreRank,
};

use crate::parity_common::{Fixture, Precision, assert_parity};

/// The fixture's learning rate and weight decay (`generate_adamw.py`'s `LR`, `WEIGHT_DECAY`).
const LR: f64 = 1e-2;
const WEIGHT_DECAY: f64 = 0.1;

/// Runs `case` of `adamw_<precision>` on `device` with `correct_bias` on and off; asserts
/// every step within D3 and prints the largest error. `D` is the parameter's rank, `E` =
/// `D + 1` the gradients' (steps first).
///
/// # Panics
/// If a step is outside D3, or the fixture lacks the case.
pub fn run<const D: usize, const E: usize>(precision: Precision, case: &str, device: &Device) {
    worst_error::<D, E>(precision, case, device, precision.d3());
}

/// As [`run`], each step asserted within `tol`; the largest error.
pub fn worst_error<const D: usize, const E: usize>(
    precision: Precision,
    case: &str,
    device: &Device,
    tol: f64,
) -> f64 {
    let mut fx = Fixture::open_as("adamw", precision);
    let param0 = fx.tensor::<D>(&format!("{case}.param0"), device);
    let grads = fx.tensor::<E>(&format!("{case}.grads"), device);
    let steps = grads.dims()[0];
    let mut worst = 0.0_f64;
    for (flag, correct_bias) in [("bias_on", true), ("bias_off", false)] {
        let adamw = NeuralopAdamWConfig::new()
            .with_weight_decay(WEIGHT_DECAY)
            .with_correct_bias(correct_bias)
            .build();
        let expected = fx.array(&format!("{case}.{flag}.params"));
        let (mut param, mut state) = (param0.clone(), None);
        for i in 0..steps {
            let grad = grads.clone().narrow(0, i, 1).squeeze_dim::<D>(0);
            (param, state) = adamw.step(LR, param, grad, state);
            let want = expected.index_axis(Axis(0), i).to_owned();
            let what = format!("{case}.{flag} step {}", i + 1);
            worst = worst.max(assert_parity(param.clone(), &want, tol, &what));
        }
    }
    println!(
        "adamw_{} {case}: relative max error {worst:.3e}",
        precision.suffix()
    );
    worst
}

/// The GaLore settings of `case` (`generate_adamw.py`'s `GALORE_CASES`).
fn galore_case(case: &str) -> (GaLoreRank, f64) {
    match case {
        "matrix" => (GaLoreRank::Uniform(2), 0.25),
        "tensor4" => (GaLoreRank::PerMode(vec![3, 2, 3, 2]), 1.0),
        "fraction" => (GaLoreRank::Fraction(0.5), 1.0),
        "complex" => (GaLoreRank::PerMode(vec![3, 3, 3, 3]), 1.0),
        _ => panic!("no GaLore case {case}"),
    }
}

/// [`NeuralopAdamW`]'s GaLore optimiser for `case` (`correct_bias` on, decay 0.1).
///
/// [`NeuralopAdamW`]: sciml_rs::neural_operators::optim::adamw::NeuralopAdamW
fn galore_adamw(case: &str) -> NeuralopAdamW {
    let (rank, scale) = galore_case(case);
    // `params` names nothing: stepped by hand, every parameter gets GaLore
    let galore = AdamWGaLoreConfig::new(vec![])
        .with_rank(rank)
        .with_scale(scale);
    NeuralopAdamWConfig::new()
        .with_weight_decay(WEIGHT_DECAY)
        .with_galore(Some(galore))
        .build_galore()
}

/// `param0` stepped by `adamw` through `grads` (steps first); the parameter after each step.
fn trajectory<const D: usize, const E: usize>(
    adamw: &NeuralopAdamW,
    param0: Tensor<D>,
    grads: Tensor<E>,
) -> Vec<Tensor<D>> {
    let (mut param, mut state) = (param0, None);
    (0..grads.dims()[0])
        .map(|i| {
            let grad = grads.clone().narrow(0, i, 1).squeeze_dim::<D>(0);
            (param, state) = adamw.step(LR, param.clone(), grad, state.clone());
            param.clone()
        })
        .collect()
}

/// Runs the real GaLore `case` of `adamw_galore_<precision>` on `device`; asserts every step
/// within D3 and prints the largest error. `D` is the parameter's rank, `E` = `D + 1`.
///
/// # Panics
/// If a step is outside D3, or the fixture lacks the case.
pub fn run_galore<const D: usize, const E: usize>(
    precision: Precision,
    case: &str,
    device: &Device,
) {
    let mut fx = Fixture::open_as("adamw_galore", precision);
    let param0 = fx.tensor::<D>(&format!("{case}.param0"), device);
    let grads = fx.tensor::<E>(&format!("{case}.grads"), device);
    let expected = fx.array(&format!("{case}.params"));
    let mut worst = 0.0_f64;
    for (i, param) in trajectory(&galore_adamw(case), param0, grads)
        .into_iter()
        .enumerate()
    {
        let want = expected.index_axis(Axis(0), i).to_owned();
        let what = format!("{case} step {}", i + 1);
        worst = worst.max(assert_parity(param, &want, precision.d3(), &what));
    }
    println!(
        "adamw_galore_{} {case}: relative max error {worst:.3e}",
        precision.suffix()
    );
}

/// The f32 fixture's complex weight with its real and imaginary parts as two real GaLore
/// parameters (this crate's `weights_re`, `weights_im`): the worst relative error of every
/// step against `key`'s parameters, `complex_parts` (2.0.0 on the two parts, which this
/// matches) or `complex` (2.0.0's complex projector, which it does not).
pub fn complex_parts_error(key: &str, device: &Device) -> f64 {
    let mut fx = Fixture::open_as("adamw_galore", Precision::F32);
    let (re0, im0) = fx.complex_tensor::<4>("complex.param0", device);
    let (gre, gim) = fx.complex_tensor::<5>("complex.grads", device);
    let adamw = galore_adamw("complex");
    let parts = [trajectory(&adamw, re0, gre), trajectory(&adamw, im0, gim)];
    let expected = fx.array(&format!("{key}.params"));
    let mut worst = 0.0_f64;
    let [re, im] = parts;
    for (i, (re, im)) in re.into_iter().zip(im).enumerate() {
        let ours = Tensor::stack::<5>(vec![re, im], 4);
        let want = expected.index_axis(Axis(0), i).to_owned();
        worst = worst.max(assert_parity(ours, &want, f64::INFINITY, key));
    }
    worst
}

/// The real GaLore `case` run on the f32 fixture's inputs (the f64 fixture's, cast: they are
/// drawn in f32) on `device`: its worst relative error per step against 2.0.0's f64 run, and
/// 2.0.0's own f32 run's against that same f64 run.
pub fn galore_f32_against_f64<const D: usize, const E: usize>(
    case: &str,
    device: &Device,
) -> (f64, f64) {
    let mut f32_fx = Fixture::open_as("adamw_galore", Precision::F32);
    let mut f64_fx = Fixture::open_as("adamw_galore", Precision::F64);
    let param0 = f32_fx.tensor::<D>(&format!("{case}.param0"), device);
    let grads = f32_fx.tensor::<E>(&format!("{case}.grads"), device);
    let truth = f64_fx.array(&format!("{case}.params"));
    let theirs = f32_fx.array(&format!("{case}.params"));
    let (mut ours_err, mut theirs_err) = (0.0_f64, 0.0_f64);
    for (i, param) in trajectory(&galore_adamw(case), param0, grads)
        .into_iter()
        .enumerate()
    {
        let want = truth.index_axis(Axis(0), i).to_owned();
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let t = theirs.index_axis(Axis(0), i);
        let e = t
            .iter()
            .zip(want.iter())
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        theirs_err = theirs_err.max(e / scale);
        ours_err = ours_err.max(assert_parity(param, &want, f64::INFINITY, case));
    }
    (ours_err, theirs_err)
}
