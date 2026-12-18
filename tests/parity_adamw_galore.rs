//! Library CM1.7b in f32: 2.0.0's `AdamW` with GaLore, `parity_adamw_common` on the f32
//! fixture (D3: 1e-5). The f64 fixture is `tests/parity_adamw_galore_f64.rs`.

pub mod parity_adamw_common;
pub mod parity_common;

use burn::prelude::*;
use parity_adamw_common::{complex_parts_error, galore_f32_against_f64, run_galore};
use parity_common::Precision::F32;

/// Against 2.0.0's f64 run (same inputs: the f64 fixture casts the f32 draws), no further
/// from it than 2.0.0's own f32 run is (CM1.7b's question 2: D3 cannot hold here in f32).
/// For a matrix the factors are the first gradient's singular vectors, so step 1's projected
/// gradient is diagonal up to round-off, and Adam's m / (√v + ε) blows that round-off near ε
/// up to O(0.1) steps: 2.0.0's own f32 run is 1.4e-5 from its f64 run, ours 8.3e-6 on flex.
/// On metal ours is 1.316e-5 or 1.604e-5, by the kernels CubeCL's autotuner times and keeps in
/// `target/environment/` (with that cache deleted before each run, 1.604e-5 in 8 of 9), so a
/// GPU backend is allowed twice the reference's own f32 error (CM2.0g's question 1, signed off
/// 2026-12-16). The higher-order cases' cores are not diagonal (≤ 1.2e-7, D3).
#[test]
fn matrix_galore_f32_matches_2_0_0_f64() {
    let device = Device::default();
    let (ours, theirs) = galore_f32_against_f64::<2, 3>("matrix", &device);
    let factor = if device == Device::flex() { 1.0 } else { 2.0 };
    println!("matrix f32 against 2.0.0's f64: ours {ours:.3e}, 2.0.0's f32 {theirs:.3e}");
    assert!(
        ours <= factor * theirs,
        "relative max error {ours:.3e} > {factor} × 2.0.0's own f32 run's {theirs:.3e}"
    );
}

#[test]
fn tensor4_galore_f32_matches_2_0_0() {
    run_galore::<4, 5>(F32, "tensor4", &Device::default());
}

#[test]
fn fraction_galore_f32_matches_2_0_0() {
    run_galore::<3, 4>(F32, "fraction", &Device::default());
}

/// A complex weight as this crate holds it, two real parameters each with its own
/// projector (CM1.7b's question 1): 2.0.0 run on the two parts, within D3.
#[test]
fn complex_weight_by_parts_f32_matches_2_0_0_on_parts() {
    let err = complex_parts_error("complex_parts", &Device::default());
    assert!(err <= 1e-5, "error {err:.3e}");
}

/// The comparison can fail: 2.0.0's complex projector on the same weight is a different
/// subspace, by far more than D3 (rel. max 1.6e-2 over the 5 steps).
#[test]
fn complex_weight_by_parts_misses_2_0_0_complex_projector() {
    let err = complex_parts_error("complex", &Device::default());
    println!("complex projector against parts: relative max error {err:.3e}");
    assert!(err > 1e-3, "error {err:.3e}");
}
