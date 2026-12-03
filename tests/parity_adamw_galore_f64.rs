//! Library CM1.7b in f64: 2.0.0's `AdamW` with GaLore on the f64 fixture (D3: 1e-12; real
//! cases only, 2.0.0's projector fails on `cdouble`). Its own test binary because it
//! configures Flex's process-wide float dtype to f64. No FFT is involved, so the tests run.
#![cfg(feature = "flex")]

mod flex_f64;
// Each test binary uses part of the shared harness.
#[allow(dead_code)]
mod parity_adamw_common;
#[allow(dead_code)]
mod parity_common;

use flex_f64::flex_f64;
use parity_adamw_common::run_galore;
use parity_common::Precision::F64;

#[test]
fn matrix_galore_f64_matches_2_0_0() {
    run_galore::<2, 3>(F64, "matrix", &flex_f64());
}

#[test]
fn tensor4_galore_f64_matches_2_0_0() {
    run_galore::<4, 5>(F64, "tensor4", &flex_f64());
}

#[test]
fn fraction_galore_f64_matches_2_0_0() {
    run_galore::<3, 4>(F64, "fraction", &flex_f64());
}
