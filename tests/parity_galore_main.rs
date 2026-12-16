//! Library CM2.0e in f32: GaLore against `neuraloperator` main, `parity_galore_main_common` on
//! the f32 fixtures, real and complex (D3: 1e-5). The f64 fixtures are
//! `tests/parity_galore_main_f64.rs`; 2.0.0's behaviour, the default, `tests/parity_galore*.rs`
//! and `tests/parity_adamw_galore*.rs`.

pub mod parity_common;
pub mod parity_galore_common;
pub mod parity_galore_main_common;

use burn::prelude::*;
use parity_common::Precision::F32;
use parity_galore_main_common::{run, run_adamw, run_adamw_complex_parts};
use sciml_rs::neural_operators::utils::complex::ComplexTensor;

#[test]
fn matrix_f32_matches_main() {
    run::<2, Tensor<2>>("galore_main_f32", F32, "matrix", &Device::default());
}

#[test]
fn tensor4_f32_matches_main() {
    run::<4, Tensor<4>>("galore_main_f32", F32, "tensor4", &Device::default());
}

#[test]
fn fraction_f32_matches_main() {
    run::<3, Tensor<3>>("galore_main_f32", F32, "fraction", &Device::default());
}

#[test]
fn complex_tensor4_f32_matches_main() {
    let fixture = "galore_main_complex_f32";
    run::<4, ComplexTensor<4>>(fixture, F32, "tensor4", &Device::default());
}

#[test]
fn complex_fraction_f32_matches_main() {
    let fixture = "galore_main_complex_f32";
    run::<3, ComplexTensor<3>>(fixture, F32, "fraction", &Device::default());
}

#[test]
fn adamw_tensor4_f32_matches_main() {
    run_adamw::<4, 5>(F32, "tensor4", &Device::default());
}

#[test]
fn adamw_fraction_f32_matches_main() {
    run_adamw::<3, 4>(F32, "fraction", &Device::default());
}

#[test]
fn adamw_complex_weight_by_parts_f32_matches_main() {
    run_adamw_complex_parts(&Device::default());
}
