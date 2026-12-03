//! Library CM1.7d in f32: `parity_patching_common` on the f32 fixture, bit for bit. The f64
//! fixture is `tests/parity_patching_f64.rs`.

// Each test binary uses part of the shared harness.
#[allow(dead_code)]
mod parity_common;
mod parity_patching_common;

use burn::prelude::*;
use parity_common::Precision::F32;

#[test]
fn patching_f32_matches_2_0_0() {
    parity_patching_common::run(F32, &Device::default());
}
