//! Library CM2.3a: the local convolutions against main in f32 (D3: relative max error ≤ 1e-5).
//! The f64 fixtures are `tests/parity_local_conv_f64.rs`.

pub mod parity_common;
pub mod parity_local_conv_common;

use burn::prelude::*;
use parity_common::Precision::F32;

#[test]
fn local_convs_f32_match_main() {
    parity_local_conv_common::run_all(F32, &Device::default());
}
