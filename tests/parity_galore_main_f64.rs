//! Library CM2.0e in f64: GaLore against `neuraloperator` main on the f64 fixtures (D3: 1e-12;
//! complex: main's projector with its `cfloat` cast lifted, since main fails on `cdouble`). Its own test binary because it configures Flex's
//! process-wide float dtype to f64. No FFT is involved, so the tests run.
#![cfg(feature = "flex")]

pub mod flex_f64;
pub mod parity_common;
pub mod parity_galore_common;
pub mod parity_galore_main_common;

use burn::prelude::*;
use flex_f64::flex_f64;
use parity_common::Precision::F64;
use parity_galore_main_common::{run, run_adamw};
use sciml_rs::neural_operators::utils::complex::ComplexTensor;

#[test]
fn matrix_f64_matches_main() {
    run::<2, Tensor<2>>("galore_main_f64", F64, "matrix", &flex_f64());
}

#[test]
fn tensor4_f64_matches_main() {
    run::<4, Tensor<4>>("galore_main_f64", F64, "tensor4", &flex_f64());
}

#[test]
fn fraction_f64_matches_main() {
    run::<3, Tensor<3>>("galore_main_f64", F64, "fraction", &flex_f64());
}

#[test]
fn complex_tensor4_f64_matches_main() {
    run::<4, ComplexTensor<4>>("galore_main_complex_f64", F64, "tensor4", &flex_f64());
}

#[test]
fn complex_fraction_f64_matches_main() {
    run::<3, ComplexTensor<3>>("galore_main_complex_f64", F64, "fraction", &flex_f64());
}

#[test]
fn adamw_matrix_f64_matches_main() {
    run_adamw::<2, 3>(F64, "matrix", &flex_f64());
}

#[test]
fn adamw_tensor4_f64_matches_main() {
    run_adamw::<4, 5>(F64, "tensor4", &flex_f64());
}

#[test]
fn adamw_fraction_f64_matches_main() {
    run_adamw::<3, 4>(F64, "fraction", &flex_f64());
}
