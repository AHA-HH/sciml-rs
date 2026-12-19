//! Library CM2.3a in f64: the local convolutions within D3's f64 bound (relative max error
//! ≤ 1e-12); no FFT, so Flex's f32 `rfft` twiddles do not enter. Its own test binary because it
//! configures Flex's process-wide float dtype to f64.
#![cfg(feature = "flex")]

pub mod flex_f64;
pub mod parity_common;
pub mod parity_local_conv_common;

use flex_f64::flex_f64;
use parity_common::Precision::F64;

#[test]
fn local_convs_f64_match_main() {
    parity_local_conv_common::run_all(F64, &flex_f64());
}
