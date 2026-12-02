//! Library CM1.7a in f64: `parity_adamw_common` on the f64 fixture (D3: 1e-12). Its own test
//! binary because it configures Flex's process-wide float dtype to f64. No FFT is involved,
//! so the tests run.

#[cfg(feature = "flex")]
mod flex_f64;
// Each test binary uses part of the shared harness.
#[cfg(feature = "flex")]
mod parity_adamw_common;
#[cfg(feature = "flex")]
#[allow(dead_code)]
mod parity_common;

#[cfg(feature = "flex")]
use flex_f64::flex_f64;
#[cfg(feature = "flex")]
use parity_adamw_common::run;
#[cfg(feature = "flex")]
use parity_common::Precision::F64;

#[cfg(feature = "flex")]
#[test]
fn matrix_f64_matches_2_0_0() {
    run::<2, 3>(F64, "matrix", &flex_f64());
}

#[cfg(feature = "flex")]
#[test]
fn bias_f64_matches_2_0_0() {
    run::<1, 2>(F64, "bias", &flex_f64());
}

#[cfg(feature = "flex")]
#[test]
fn small_gradients_f64_match_2_0_0() {
    run::<1, 2>(F64, "small", &flex_f64());
}

#[cfg(feature = "flex")]
#[test]
fn weight4_f64_matches_2_0_0() {
    run::<4, 5>(F64, "weight4", &flex_f64());
}

#[cfg(feature = "flex")]
#[test]
fn complex_split_f64_matches_2_0_0() {
    run::<5, 6>(F64, "complex_split", &flex_f64());
}
