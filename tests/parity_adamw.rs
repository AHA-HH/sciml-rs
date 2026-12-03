//! Library CM1.7a in f32: `parity_adamw_common` on the f32 fixture (D3: 1e-5). The f64
//! fixture is `tests/parity_adamw_f64.rs`.

// Each test binary uses part of the shared harness.
#[allow(dead_code)]
mod parity_adamw_common;
#[allow(dead_code)]
mod parity_common;

use burn::prelude::*;
use parity_adamw_common::{run, worst_error};
use parity_common::Precision::F32;

#[test]
fn matrix_f32_matches_2_0_0() {
    run::<2, 3>(F32, "matrix", &Device::default());
}

#[test]
fn bias_f32_matches_2_0_0() {
    run::<1, 2>(F32, "bias", &Device::default());
}

/// |g| near ε: where 2.0.0's ε (added to the uncorrected √v) and Burn's differ most.
#[test]
fn small_gradients_f32_match_2_0_0() {
    run::<1, 2>(F32, "small", &Device::default());
}

#[test]
fn weight4_f32_matches_2_0_0() {
    run::<4, 5>(F32, "weight4", &Device::default());
}

/// A complex weight as its (re, im) pairs, one real parameter: each part its own second
/// moment, as this crate's `weights_re` and `weights_im` (2.0.0 shares |g|², the `complex`
/// case, which this does not match).
#[test]
fn complex_split_f32_matches_2_0_0() {
    run::<5, 6>(F32, "complex_split", &Device::default());
}

/// The comparison can fail: 2.0.0 on the complex weight shares |g|² between its parts, so
/// the per-part moments miss it by far more than D3 (rel. max 5.6e-2 over the 5 steps,
/// `correct_bias` on and off).
#[test]
fn complex_weight_with_shared_moment_fails_parity() {
    let err = worst_error::<5, 6>(F32, "complex", &Device::default(), f64::INFINITY);
    assert!(err > 1e-3, "error {err:.3e}");
}
