//! Library CM2.1b in f64: 2.0.0's `TFNO` (`tfno2d_f64`) against the crate's, output and
//! gradients. Its own test binary: it configures Flex's process-wide float dtype to f64.
//!
//! `#[ignore]`d as `tests/parity_fno_f64.rs` (D3 as amended 2026-11-25): 2.0.0's centred
//! spectrum is `cfloat`, and Flex's f64 `rfft` uses f32 twiddles. The measured error is in
//! `docs/operators/tasks/CM2.1b.md`.
//!
//! `cargo test --test parity_tfno_f64 -- --ignored --nocapture`

#[cfg(feature = "flex")]
pub mod flex_f64;
#[cfg(feature = "flex")]
#[path = "parity_common/fno.rs"]
pub mod fno;
#[cfg(feature = "flex")]
#[path = "parity_common/fno_map.rs"]
pub mod fno_map;
pub mod parity_common;

#[cfg(feature = "flex")]
use flex_f64::flex_f64;
#[cfg(feature = "flex")]
use fno::{TFNO2D, TFNO2D_MAX_MODES, check_with_gradients};
#[cfg(feature = "flex")]
use parity_common::Precision::F64;

#[cfg(feature = "flex")]
#[test]
#[ignore = "f32-accurate (2.0.0's cfloat spectrum, Flex's f32 twiddles): output 4.343e-9 on the M2 Pro"]
fn tfno2d_f64_matches_2_0_0() {
    check_with_gradients::<4>(&TFNO2D, F64, &flex_f64());
}

#[cfg(feature = "flex")]
#[test]
#[ignore = "f32-accurate, as `tfno2d_f64`: output 1.095e-9 on the M2 Pro (library CM1.9b3)"]
fn tfno2d_max_modes_f64_matches_2_0_0() {
    check_with_gradients::<4>(&TFNO2D_MAX_MODES, F64, &flex_f64());
}
