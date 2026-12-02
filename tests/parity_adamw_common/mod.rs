//! The AdamW parity checks (library CM1.7a), shared by the f32 and f64 binaries: each case of
//! `tools/parity/generate_adamw.py`, its gradients fed to [`NeuralopAdamW`] through Burn's
//! `Optimizer::step`, every step's parameter against 2.0.0's `AdamW`.
//!
//! [`NeuralopAdamW`]: sciml_rs::neural_operators::optim::adamw::NeuralopAdamW

use burn::{optim::Optimizer, prelude::*};
use ndarray::Axis;
use sciml_rs::neural_operators::optim::adamw::NeuralopAdamWConfig;

use crate::parity_common::{Fixture, Precision, assert_parity};

/// The fixture's learning rate and weight decay (`generate_adamw.py`'s `LR`, `WEIGHT_DECAY`).
const LR: f64 = 1e-2;
const WEIGHT_DECAY: f64 = 0.1;

/// Runs `case` of `adamw_<precision>` on `device` with `correct_bias` on and off; asserts
/// every step within D3 and returns the largest error. `D` is the parameter's rank, `E` =
/// `D + 1` the gradients' (steps first).
///
/// # Panics
/// If a step is outside D3, or the fixture lacks the case.
pub fn run<const D: usize, const E: usize>(
    precision: Precision,
    case: &str,
    device: &Device,
) -> f64 {
    worst_error::<D, E>(precision, case, device, precision.d3())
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
