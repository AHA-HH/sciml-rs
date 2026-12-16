//! Library CM1.7d in f64: `parity_patching_common` on the f64 fixture, bit for bit. Its own
//! test binary because it configures Flex's process-wide float dtype to f64.
#![cfg(feature = "flex")]

pub mod flex_f64;
pub mod parity_common;
pub mod parity_patching_common;

use flex_f64::flex_f64;
use parity_common::Precision::F64;

#[test]
fn patching_f64_matches_2_0_0() {
    parity_patching_common::run(F64, &flex_f64());
}
