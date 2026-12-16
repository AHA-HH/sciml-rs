//! Library CM1.6a–c, CM2.5, CM2.4a, CM2.4b and CM2.0f in f32: `parity_losses_common` on the f32 fixtures (D3: 1e-5). The f64
//! fixtures are `tests/parity_losses_f64.rs`.

pub mod parity_common;
pub mod parity_losses_common;

use burn::prelude::*;
use parity_common::{Fixture, rel_max_error};
use parity_losses_common::{
    FC_DIFF_BOUND, run, run_equation, run_fourier, run_fourier_continuation, run_fourier_options,
    run_ic2d, run_meta, run_non_uniform,
};
use sciml_rs::neural_operators::layers::fourier_continuation::FourierContinuation;
use sciml_rs::neural_operators::losses::{
    differentiation::{FiniteDiff, FourierDiff, GridDiff},
    equation_losses::{BurgersEqnLoss, ic_loss},
};

#[test]
fn losses1d_f32_match_2_0_0() {
    run::<1, 3, 4, 2>("losses1d_f32", &Device::default());
}

#[test]
fn losses2d_f32_match_2_0_0() {
    run::<2, 4, 5, 3>("losses2d_f32", &Device::default());
}

#[test]
fn losses3d_f32_match_2_0_0() {
    run::<3, 5, 6, 4>("losses3d_f32", &Device::default());
}

/// The comparison can fail: dx and dy swapped on the non-square 2D grid.
#[test]
fn swapped_axes_fail_parity() {
    let device = Device::default();
    let mut fx = Fixture::open("losses2d_f32");
    let x: Tensor<4> = fx.tensor("x", &device);
    // Equal steps, so only the axis differs.
    let fd = FiniteDiff {
        h: [0.1, 0.1],
        periodic: [true, true],
    };
    let err = rel_max_error(fd.partial(x, 1, 1), &fx.array("fd.dx1.per"));
    assert!(err > 1e-1, "a swapped axis went unnoticed: {err:.3e}");
}

/// CM1.6b: the aggregators against `meta_losses_f32`.
#[test]
fn meta_losses_f32_match_2_0_0() {
    run_meta("meta_losses_f32", &Device::default());
}

/// CM2.5: the equation losses against `equation_losses_f32`.
#[test]
fn equation_losses_f32_match_2_0_0() {
    run_equation("equation_losses_f32", &Device::default());
}

/// CM2.0f: `ic_loss` against main's `ICLoss` (#683) on 3 channels and a 2D grid.
#[test]
fn ic_loss2d_f32_matches_main() {
    run_ic2d("ic_loss2d_f32", &Device::default());
}

/// The comparison can fail: 2.0.0's `ICLoss` took the first channel only.
#[test]
fn ic_loss2d_first_channel_fails_parity() {
    let device = Device::default();
    let mut fx = Fixture::open("ic_loss2d_f32");
    let y_pred: Tensor<5> = fx.tensor("y_pred", &device);
    let y: Tensor<5> = fx.tensor("y", &device);
    let out = ic_loss(y_pred.narrow(1, 0, 1), y.narrow(1, 0, 1));
    let err = rel_max_error(out, &fx.array("ic"));
    assert!(err > 1e-2, "a dropped channel went unnoticed: {err:.3e}");
}

/// The comparison can fail: the Burgers loss with t and x swapped on the non-square grid.
#[test]
fn burgers_swapped_axes_fail_parity() {
    let device = Device::default();
    let mut fx = Fixture::open("equation_losses_f32");
    let u: Tensor<4> = fx.tensor("u", &device);
    let out = BurgersEqnLoss::default().loss(u.swap_dims(2, 3));
    let err = rel_max_error(out, &fx.array("burgers.default"));
    assert!(err > 1e-1, "a swapped axis went unnoticed: {err:.3e}");
}

/// CM1.6c: `FourierDiff` in 1D–3D against `derivatives_f32`.
#[test]
fn fourier_diff_f32_match_2_0_0() {
    let device = Device::default();
    run_fourier::<1, 3, 4, 2>("derivatives_f32", &device);
    run_fourier::<2, 4, 5, 3>("derivatives_f32", &device);
    run_fourier::<3, 5, 6, 4>("derivatives_f32", &device);
}

/// The comparison can fail: the Fourier derivative along y against 2.0.0's dx on the 16 × 15
/// grid (equal lengths, so only the axis differs).
#[test]
fn fourier_swapped_axes_fail_parity() {
    let device = Device::default();
    let mut fx = Fixture::open("derivatives_f32");
    let u: Tensor<4> = fx.tensor("u2", &device);
    let fd = FourierDiff::new([2.0, 2.0]);
    let err = rel_max_error(fd.partial(u, 1, 1), &fx.array("fourier2.dx1"));
    assert!(err > 1e-1, "a swapped axis went unnoticed: {err:.3e}");
}

/// CM1.6c: `non_uniform_fd` against `derivatives_f32`.
#[test]
fn non_uniform_fd_f32_match_2_0_0() {
    run_non_uniform("derivatives_f32", "derivatives_f64", &Device::default());
}

/// CM2.4a: `FCLegendre` and `FCGram` against `fourier_continuation_f32`.
#[test]
fn fourier_continuation_f32_match_2_0_0() {
    run_fourier_continuation("fourier_continuation_f32", &Device::default());
}

/// The comparison can fail: Legendre continuation with d = 4 against 2.0.0's d = 5.
#[test]
fn fourier_continuation_wrong_degree_fails_parity() {
    let device = Device::default();
    let mut fx = Fixture::open("fourier_continuation_f32");
    let x: Tensor<3> = fx.tensor("x1", &device);
    let out = FourierContinuation::legendre(4, 50).extend(x, &[2]);
    let err = rel_max_error(out, &fx.array("legendre.extend.x1"));
    assert!(err > 1e-2, "a wrong degree went unnoticed: {err:.3e}");
}

/// CM2.4b: `FourierDiff`'s `fc`, low-pass filter and mixed derivatives in 1D–3D against
/// `fourier_diff_options_f32`.
#[test]
fn fourier_diff_options_f32_match_2_0_0() {
    let device = Device::default();
    let name = "fourier_diff_options_f32";
    run_fourier_options::<1, 3>(name, [2], &[[1], [2], [3]], &device);
    run_fourier_options::<2, 4>(name, [1, 1], &[[1, 0], [0, 2], [1, 1]], &device);
    run_fourier_options::<3, 5>(name, [1, 0, 2], &[[1, 0, 0], [0, 1, 1], [0, 0, 2]], &device);
}

/// The bound on Fourier continuation can fail: the 1D Legendre derivative on a domain scaled
/// by n + 51 points where 2.0.0 scales by n + 50.
#[test]
fn fourier_fc_domain_scale_fails_parity() {
    let device = Device::default();
    let mut fx = Fixture::open("fourier_diff_options_f32");
    let u: Tensor<3> = fx.tensor("u1", &device);
    let n = u.dims()[2] as f64;
    let fd = FourierDiff {
        fc: Some(FourierContinuation::legendre(4, 50)),
        ..FourierDiff::new([2.0 * (n + 51.0) / (n + 50.0)])
    };
    let err = rel_max_error(fd.partial(u, 0, 1), &fx.array("legendre1.dx1"));
    assert!(
        err > FC_DIFF_BOUND,
        "a mis-scaled domain went unnoticed: {err:.3e}"
    );
}
